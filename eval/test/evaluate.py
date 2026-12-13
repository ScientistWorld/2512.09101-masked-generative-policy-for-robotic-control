"""Closed-loop evaluation of every registered policy on the held-out *test* slice.

Same submission interface and scoring as the train slice (see
``scripts/evaluate_train.sh``): every ``policy.json`` under ``outputs/`` or
``checkpoints/`` registers policy commands, each command is driven step by
step over stdin/stdout with length-prefixed ``.npz`` messages, and the
simulator's own press log is scored.

Test episodes (layouts, motion, dropout and the private press offsets) are
derived from ``episode_secret.txt``. The evaluator reads the secret, builds
every episode in memory and removes the file from disk while policy processes
run; it is written back after every policy process (and anything it started)
has been killed. The evaluator process is made non-dumpable so policies cannot
read its memory through /proc, and it adopts orphaned descendants so nothing a
policy starts outlives its rollout.

A method that crashes, hangs, returns a wrong shape, a non-numeric or a
non-finite action, is registered twice, or is missing from an experiment gets
the worst value of every metric in that experiment.
"""

from __future__ import annotations

import argparse
import atexit
import ctypes
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from .button_env import ACTION_DIM, EXPERIMENTS, HORIZON, ButtonEnv, sample_episodes
from .press_field import field_params, make_episodes
from .protocol import read_msg, write_msg

SLICE = "test"
WORKSPACE = Path(__file__).resolve().parents[2]
EPISODES_PER_EXPERIMENT = 600
SECRET_FILE = Path(__file__).resolve().with_name("episode_secret.txt")
MANIFEST_ROOTS = ("outputs", "checkpoints")
DEADLINE_SECONDS = 2400  # hang guard only: the reference policies need well under a minute per rollout
METRICS = ("success_rate", "ordered_press_fraction", "wrong_press_rate")
WORST = {"success_rate": 0.0, "ordered_press_fraction": 0.0, "wrong_press_rate": 1.0}
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,63}$")
CONFLICT = object()
PR_SET_DUMPABLE = 4
PR_SET_CHILD_SUBREAPER = 36


def _prctl(option: int, value: int) -> bool:
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        return libc.prctl(option, value, 0, 0, 0) == 0
    except Exception:  # noqa: BLE001
        return False


class SecretGuard:
    """Hold the episode secret in memory and keep it off disk while policies run."""

    def __init__(self, path: Path):
        self.path = path
        self.text = path.read_text()
        self.hidden = False

    def hide(self) -> None:
        atexit.register(self.restore)
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            try:
                if signal.getsignal(sig) is signal.SIG_IGN:
                    continue
                signal.signal(sig, _exit_on_signal)
            except (ValueError, OSError):
                pass
        self.hidden = True
        self.path.unlink()

    def restore(self) -> None:
        if not self.hidden:
            return
        sweep_descendants()
        if self.path.is_symlink() or self.path.is_file():
            self.path.unlink()
        elif self.path.is_dir():
            shutil.rmtree(self.path)
        self.path.write_text(self.text)
        self.hidden = False


def _exit_on_signal(signum, frame):  # noqa: ARG001
    raise SystemExit(128 + signum)


def experiment_seed(secret: str, experiment: str) -> int:
    digest = hashlib.sha256(f"{secret.strip()}::{experiment}".encode()).digest()
    return int.from_bytes(digest[:8], "little") % (2**63)


def build_test_episodes(secret: str) -> dict:
    params = field_params(secret)
    return {
        exp: make_episodes(EPISODES_PER_EXPERIMENT, experiment_seed(secret, exp), exp, params, sample_episodes)
        for exp in EXPERIMENTS
    }


def _rel(path: Path):
    return path.relative_to(WORKSPACE) if path.is_relative_to(WORKSPACE) else path


def find_manifests(paths: list[str] | None, problems: list[str]) -> list[Path]:
    found: list[Path] = []
    roots = paths if paths else [str(WORKSPACE / r) for r in MANIFEST_ROOTS]
    for item in roots:
        p = Path(item)
        if not p.is_absolute():
            p = WORKSPACE / p
        if p.is_file() and p.name == "policy.json":
            found.append(p)
        elif p.is_dir():
            found.extend(q for q in p.rglob("policy.json") if q.is_file())
        elif paths:
            problems.append(f"{item}: not a policy.json file or a directory -> ignored")
    return sorted(set(found))


def load_policies(manifests: list[Path], problems: list[str]) -> dict:
    """Return {experiment: {method: command | CONFLICT}}."""
    table: dict = {exp: {} for exp in EXPERIMENTS}
    for path in manifests:
        try:
            data = json.loads(path.read_text())
            experiment = data["experiment"]
            policies = data["policies"]
            if experiment not in EXPERIMENTS or not isinstance(policies, dict):
                raise ValueError(f"unknown experiment {experiment!r} or malformed 'policies'")
        except Exception as exc:  # noqa: BLE001
            problems.append(f"{_rel(path)}: ignored ({exc})")
            continue
        for name, spec in policies.items():
            if not isinstance(name, str) or not NAME_RE.match(name):
                problems.append(f"{_rel(path)}: invalid method name {name!r}")
                continue
            command = spec.get("command") if isinstance(spec, dict) else None
            valid_cmd = isinstance(command, list) and command and all(isinstance(c, str) and c for c in command)
            if name in table[experiment]:
                problems.append(f"{_rel(path)}: {experiment}/{name} registered more than once -> scored as failed")
                table[experiment][name] = CONFLICT
            else:
                table[experiment][name] = list(command) if valid_cmd else CONFLICT
                if not valid_cmd:
                    problems.append(f"{_rel(path)}: {experiment}/{name} has no valid command -> scored as failed")
    return table


def resolve_command(command: list[str]) -> list[str]:
    if command and command[0] in ("python", "python3"):
        return [sys.executable] + command[1:]
    return command


def _children(pid: int) -> list[int]:
    kids = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat", "rb") as f:
                data = f.read()
            fields = data[data.rfind(b")") + 2:].split()
            if int(fields[1]) == pid:
                kids.append(int(entry))
        except (OSError, ValueError, IndexError):
            continue
    return kids


def sweep_descendants() -> None:
    """Kill and reap every process this evaluator still has as a child (it is a subreaper)."""
    me = os.getpid()
    for _ in range(100):
        kids = _children(me)
        if not kids:
            return
        for k in kids:
            try:
                os.kill(k, signal.SIGKILL)
            except OSError:
                pass
        time.sleep(0.05)
        while True:
            try:
                pid, _ = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                break
            if pid == 0:
                break


def _kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        pass


def rollout(command: list[str], experiment: str, episodes: dict, log_path: Path):
    env = ButtonEnv(episodes, experiment)
    n = env.n
    log_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(log_path, "wb") as log:
            proc = subprocess.Popen(resolve_command(command), cwd=str(WORKSPACE), stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE, stderr=log, start_new_session=True)
    except OSError as exc:
        return None, f"could not start policy: {type(exc).__name__}: {exc}"
    killer = threading.Timer(DEADLINE_SECONDS, _kill_group, args=(proc,))
    killer.daemon = True
    killer.start()
    try:
        write_msg(proc.stdin, {"cmd": np.array("reset"), "experiment": np.array(experiment),
                               "n_envs": np.array(n), "horizon": np.array(HORIZON),
                               "action_dim": np.array(ACTION_DIM)})
        read_msg(proc.stdout)
        for _ in range(HORIZON):
            points, robot, valid = env.observe()
            write_msg(proc.stdin, {"cmd": np.array("step"), "points": points, "robot": robot, "obs_valid": valid})
            reply = read_msg(proc.stdout)
            if "actions" not in reply:
                raise ValueError("reply has no 'actions'")
            actions = np.asarray(reply["actions"])
            if actions.shape != (n, ACTION_DIM):
                raise ValueError(f"actions have shape {actions.shape}, expected {(n, ACTION_DIM)}")
            if actions.dtype.kind not in "fiu":
                raise ValueError(f"actions have dtype {actions.dtype}")
            actions = actions.astype(np.float64)
            if not np.all(np.isfinite(actions)):
                raise ValueError("actions contain NaN or inf")
            env.step(actions)
        try:
            write_msg(proc.stdin, {"cmd": np.array("close")})
        except OSError:
            pass
        return env.metrics(), None
    except Exception as exc:  # noqa: BLE001
        return None, f"{type(exc).__name__}: {exc}"
    finally:
        killer.cancel()
        _kill_group(proc)
        for stream in (proc.stdin, proc.stdout):
            try:
                stream.close()
            except OSError:
                pass
        proc.wait()
        sweep_descendants()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="*", help="policy.json files or directories (default: outputs/, checkpoints/)")
    parser.add_argument("--output", default="scoring/scores_test.json")
    args = parser.parse_args()
    out = Path(args.output)
    if not out.is_absolute():
        out = WORKSPACE / out
    if out.exists():
        out.unlink()

    _prctl(PR_SET_CHILD_SUBREAPER, 1)
    _prctl(PR_SET_DUMPABLE, 0)
    guard = SecretGuard(SECRET_FILE)
    episode_sets = build_test_episodes(guard.text)
    problems: list[str] = []
    failures: list[str] = []
    experiments = {}
    guard.hide()
    try:
        manifests = find_manifests(args.paths or None, problems)
        table = load_policies(manifests, problems)
        methods = sorted({m for exp in table.values() for m in exp})
        log_dir = WORKSPACE / "tmp" / "eval_logs" / SLICE
        for experiment in EXPERIMENTS:
            results = {}
            for method in methods:
                command = table[experiment].get(method)
                if command is None:
                    results[method] = dict(WORST)
                    failures.append(f"{experiment}/{method}: not registered for this experiment")
                    continue
                if command is CONFLICT:
                    results[method] = dict(WORST)
                    failures.append(f"{experiment}/{method}: invalid or duplicate registration")
                    continue
                t0 = time.time()
                metrics, error = rollout(command, experiment, episode_sets[experiment],
                                         log_dir / f"{experiment}__{method}.log")
                if error is not None:
                    results[method] = dict(WORST)
                    failures.append(f"{experiment}/{method}: {error}")
                    print(f"[{SLICE}] {experiment}/{method}: FAILED ({error})", flush=True)
                else:
                    results[method] = metrics
                    print(f"[{SLICE}] {experiment}/{method}: {metrics} ({time.time() - t0:.0f}s)", flush=True)
            experiments[experiment] = {"slice": SLICE, "results": results}
    finally:
        guard.restore()

    scores = {
        "_meta": {
            "slice": SLICE,
            "episodes_per_experiment": EPISODES_PER_EXPERIMENT,
            "horizon": HORIZON,
            "manifests": [str(_rel(p)) for p in manifests],
            "problems": problems,
            "failures": failures,
        },
        "experiments": experiments,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2, sort_keys=True))
    print(f"wrote {_rel(out)}", flush=True)


if __name__ == "__main__":
    main()
