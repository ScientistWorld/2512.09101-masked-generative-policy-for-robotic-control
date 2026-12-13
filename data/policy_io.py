"""Policy side of the closed-loop evaluation protocol.

The evaluator starts a policy command as a subprocess and exchanges messages
over the process's stdin/stdout. Every message is an uncompressed ``.npz``
archive preceded by its length as an unsigned 64-bit little-endian integer;
archives are read with ``allow_pickle=False``.

Evaluator -> policy
    {"cmd": "reset", "experiment": str, "n_envs": int, "horizon": int, "action_dim": int}
    {"cmd": "step", "points": f32[n, M, 6], "robot": f32[n, 3], "obs_valid": bool[n]}
    {"cmd": "close"}
Policy -> evaluator
    after "reset": any archive (e.g. {"ok": 1})
    after "step":  {"actions": float[n, 3]}   absolute EE target x, y and press command

``serve(policy)`` runs the loop for an object with ``reset(n_envs, experiment)``
and ``act(points, robot, obs_valid) -> actions`` methods. Anything a policy
prints goes to stderr, never to the protocol stream.
"""

from __future__ import annotations

import io
import os
import struct
import sys

import numpy as np

MAX_MESSAGE_BYTES = 1 << 31


def encode(arrays: dict) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **{key: np.asarray(val) for key, val in arrays.items()})
    payload = buf.getvalue()
    return struct.pack("<Q", len(payload)) + payload


def write_msg(stream, arrays: dict) -> None:
    stream.write(encode(arrays))
    stream.flush()


def _read_exact(stream, n: int) -> bytes:
    chunks = []
    remaining = n
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            raise EOFError("peer closed the stream")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def read_msg(stream) -> dict:
    (n,) = struct.unpack("<Q", _read_exact(stream, 8))
    if n > MAX_MESSAGE_BYTES:
        raise ValueError(f"message of {n} bytes exceeds the limit")
    with np.load(io.BytesIO(_read_exact(stream, n)), allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


_CHANNEL = None


def open_channel():
    """Return (reader, writer) for the protocol and route fd 1 to stderr.

    Idempotent. Call it first thing in a policy's ``main`` so that nothing
    printed while loading (library banners, warnings) reaches the protocol
    stream; ``serve`` calls it too.
    """
    global _CHANNEL
    if _CHANNEL is None:
        sys.stdout.flush()
        proto_fd = os.dup(1)
        os.dup2(2, 1)
        sys.stdout = sys.stderr
        _CHANNEL = (sys.stdin.buffer, os.fdopen(proto_fd, "wb"))
    return _CHANNEL


def serve(policy) -> None:
    reader, writer = open_channel()
    while True:
        try:
            msg = read_msg(reader)
        except EOFError:
            return
        cmd = str(msg["cmd"])
        if cmd == "reset":
            policy.reset(int(msg["n_envs"]), str(msg["experiment"]))
            write_msg(writer, {"ok": np.array(1)})
        elif cmd == "step":
            actions = policy.act(msg["points"], msg["robot"], msg["obs_valid"].astype(bool))
            write_msg(writer, {"actions": np.asarray(actions, dtype=np.float32)})
        elif cmd == "close":
            return
        else:
            raise ValueError(f"unknown command {cmd!r}")
