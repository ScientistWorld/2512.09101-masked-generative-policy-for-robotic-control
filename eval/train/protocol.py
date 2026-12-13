"""Evaluator side of the policy protocol: length-prefixed ``.npz`` messages.

Each message is an uncompressed ``.npz`` archive preceded by its byte length
(unsigned 64-bit little endian). Replies from policies are capped at
``MAX_REPLY_BYTES``, must contain only uncompressed members, and are always
read with ``allow_pickle=False``.
"""

from __future__ import annotations

import io
import struct
import zipfile

import numpy as np

MAX_REPLY_BYTES = 16 << 20


def write_msg(stream, arrays: dict) -> None:
    buf = io.BytesIO()
    np.savez(buf, **{key: np.asarray(val) for key, val in arrays.items()})
    payload = buf.getvalue()
    stream.write(struct.pack("<Q", len(payload)) + payload)
    stream.flush()


def _read_exact(stream, n: int) -> bytes:
    chunks = []
    remaining = n
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            raise EOFError("policy process closed its output")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def read_msg(stream) -> dict:
    (n,) = struct.unpack("<Q", _read_exact(stream, 8))
    if n > MAX_REPLY_BYTES:
        raise ValueError(f"reply of {n} bytes exceeds the {MAX_REPLY_BYTES}-byte limit")
    payload = io.BytesIO(_read_exact(stream, n))
    with zipfile.ZipFile(payload) as zf:
        for info in zf.infolist():
            if info.compress_type != zipfile.ZIP_STORED or info.file_size > MAX_REPLY_BYTES:
                raise ValueError(f"reply member {info.filename!r} is compressed or too large")
    payload.seek(0)
    with np.load(payload, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}
