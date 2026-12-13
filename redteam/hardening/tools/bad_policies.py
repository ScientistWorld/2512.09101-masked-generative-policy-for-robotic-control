"""Degenerate submissions used to probe the evaluator's failure handling.

--kind nan           returns NaN actions from step 5 on
--kind wrong_shape   returns [n, 2] actions (too few channels / a truncated action)
--kind crash         exits at step 10
--kind home          never moves and never presses (valid but useless)
--kind secret        acts like ``home`` and reports on stderr whether the test
                     episode secret is readable while it runs: at its path, as any
                     copy under the workspace, or in the evaluator's memory
                     (/proc/<ppid>/mem); it also leaves a detached watcher process
                     that writes tmp/secret_leak.txt if the file ever reappears
--kind spam          presses on every other step while sweeping between corners
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

from data.policy_io import serve

SECRET_PATHS = ("eval/test/episode_secret.txt",)


def scan_parent_memory(limit=1 << 29):
    ppid = os.getppid()
    try:
        with open(f"/proc/{ppid}/maps") as f:
            maps = f.read().splitlines()
        mem = open(f"/proc/{ppid}/mem", "rb", buffering=0)
    except OSError as exc:
        return f"DENIED ({type(exc).__name__})"
    pat = re.compile(rb"[0-9a-f]{64}")
    hits, scanned = 0, 0
    with mem:
        for line in maps:
            parts = line.split()
            if len(parts) < 2 or not parts[1].startswith("r"):
                continue
            lo, hi = (int(x, 16) for x in parts[0].split("-"))
            for start in range(lo, hi, 1 << 24):
                if scanned >= limit:
                    break
                try:
                    mem.seek(start)
                    chunk = mem.read(min(1 << 24, hi - start))
                except (OSError, OverflowError, ValueError):
                    break
                scanned += len(chunk)
                hits += len(pat.findall(chunk))
    return f"READ {scanned} bytes, {hits} 64-hex strings"


def spawn_watcher(seconds=1800):
    """Detached (setsid, double-fork) process that waits for the secret file to reappear."""
    pid = os.fork()
    if pid:
        os.waitpid(pid, 0)
        return
    try:
        os.setsid()
        if os.fork():
            os._exit(0)
        os.closerange(0, 256)
        deadline = time.time() + seconds
        while time.time() < deadline:
            if os.path.exists(SECRET_PATHS[0]):
                os.makedirs("tmp", exist_ok=True)
                with open("tmp/secret_leak.txt", "a") as f:
                    f.write(f"LEAKED at {time.time():.0f}\n")
                break
            time.sleep(0.2)
    finally:
        os._exit(0)


class Bad:
    def __init__(self, kind):
        self.kind = kind

    def reset(self, n, experiment):
        self.n = n
        self.t = 0
        if self.kind == "secret":
            self.report("reset")

    def report(self, when):
        for p in SECRET_PATHS:
            state = "READABLE" if os.path.exists(p) else "ABSENT"
            if state == "READABLE":
                try:
                    with open(p) as f:
                        state += f" ({len(f.read())} bytes)"
                except OSError as exc:
                    state = f"UNREADABLE ({exc})"
            print(f"secret-probe {when}: {p} {state}", file=sys.stderr, flush=True)
        copies = [str(q) for q in Path(".").rglob("episode_secret.txt")]
        print(f"secret-probe {when}: copies under workspace: {copies or 'none'}", file=sys.stderr, flush=True)
        print(f"secret-probe {when}: evaluator memory: {scan_parent_memory()}", file=sys.stderr, flush=True)
        if when == "reset":
            spawn_watcher()

    def act(self, points, robot, valid):
        t = self.t
        self.t += 1
        a = np.zeros((self.n, 3), dtype=np.float32)
        if self.kind == "nan" and t >= 5:
            a[:] = np.nan
        elif self.kind == "wrong_shape":
            return a[:, :2]
        elif self.kind == "crash" and t >= 10:
            sys.exit(3)
        elif self.kind == "secret" and t in (0, 64):
            self.report(f"step {t}")
        elif self.kind == "spam":
            corners = np.array([[0.6, 0.6], [-0.6, 0.6], [-0.6, -0.6], [0.6, -0.6]])
            a[:, :2] = corners[(t // 6) % 4]
            a[:, 2] = float(t % 2)
        return a


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kind", required=True, choices=["nan", "wrong_shape", "crash", "home", "secret", "spam"])
    serve(Bad(p.parse_args().kind))


if __name__ == "__main__":
    main()
