#!/usr/bin/env python3
# SPDX-License-Identifier: OSL-3.0
"""Convert a safetensors file into speki's flat weight file.

The runtime is freestanding: no libc, no JSON parser, and no second copy of
270 MB of weights in RAM. safetensors is a good interchange format and a bad
runtime format, so the rewrite happens here once, on the host. The layout this
writes is documented in runtime/runtime/weights.h, and the reader that parses
it is runtime/runtime/weights.h too.

    python3 tools/convert/safetensors_to_speki.py model.safetensors model.spekiw
    python3 tools/convert/safetensors_to_speki.py --f32 big.safetensors out.spekiw
    python3 tools/convert/safetensors_to_speki.py --self-test

Needs numpy; the runtime does not. numpy is a convenience for this tool only.
"""

import argparse
import json
import os
import struct
import sys
import tempfile

import numpy as np

MAGIC = b"SPEKIW01"
VERSION = 1
HEADER_BYTES = 24
ENTRY_BYTES = 96
NAME_BYTES = 64
MAX_DIMS = 4
ALIGN = 32
DT_F32, DT_F16 = 0, 1


def _read_header(path):
    """Read the safetensors header and return (json, absolute data start)."""
    with open(path, "rb") as f:
        head = f.read(8)
        if len(head) < 8:
            raise SystemExit(f"{path}: too short for a safetensors header")
        n = struct.unpack("<Q", head)[0]
        blob = f.read(n)
    if len(blob) != n:
        raise SystemExit(f"{path}: header is truncated")
    try:
        hdr = json.loads(blob)
    except ValueError as e:
        raise SystemExit(f"{path}: header is not JSON: {e}")
    if not isinstance(hdr, dict):
        raise SystemExit(f"{path}: header is not an object")
    return hdr, 8 + n


def _view(path, data_start, entry):
    """Map one tensor's bytes as a read-only numpy array."""
    dtype = entry["dtype"]
    shape = tuple(int(d) for d in entry["shape"])
    np_dt = {"F32": "<f4", "F16": "<f2", "BF16": "<u2"}.get(dtype)
    if np_dt is None:
        raise SystemExit(f"unsupported dtype {dtype!r}")

    start, end = (int(x) for x in entry["data_offsets"])
    count = 1
    for d in shape:
        count *= d
    want = count * np.dtype(np_dt).itemsize
    # A length that disagrees with the shape means the file is truncated or the
    # header lies. Either way the reader would run off the end of the mapping.
    if end - start != want:
        raise SystemExit(
            f"tensor data is {end - start} bytes, shape {shape} needs {want}")
    return dtype, shape, np.memmap(path, dtype=np_dt, mode="r",
                                   offset=data_start + start, shape=(count,))


def _to_f16(dtype, a):
    """Any source dtype to fp16. BF16 is the top half of an fp32, so a shift
    is the whole conversion -- no rounding step to get wrong."""
    if dtype == "BF16":
        return (a.astype(np.uint32) << 16).view(np.float32).astype("<f2")
    return a.astype("<f2")


def _to_f32(dtype, a):
    if dtype == "BF16":
        return (a.astype(np.uint32) << 16).view(np.float32)
    return a.astype("<f4")


def convert(src, dst, force_f32=False):
    """Rewrite src (safetensors) as dst (speki). Returns (tensors, params, bytes)."""
    hdr, data_start = _read_header(src)
    names = [k for k in hdr if k != "__metadata__"]
    if not names:
        raise SystemExit(f"{src}: no tensors")

    items = []
    off = 0
    params = 0
    for name in names:
        if len(name.encode()) > NAME_BYTES - 1:
            raise SystemExit(f"name too long for {NAME_BYTES} bytes: {name!r}")
        dtype, shape, a = _view(src, data_start, hdr[name])
        if len(shape) > MAX_DIMS:
            raise SystemExit(f"{name}: rank {len(shape)} > {MAX_DIMS}")

        if force_f32:
            arr = np.ascontiguousarray(_to_f32(dtype, a).reshape(shape))
            dt = DT_F32
        else:
            arr = np.ascontiguousarray(_to_f16(dtype, a).reshape(shape))
            dt = DT_F16

        size = arr.size * (4 if dt == DT_F32 else 2)
        items.append((name, dt, shape, arr, off))
        off += (size + ALIGN - 1) // ALIGN * ALIGN
        params += arr.size

    data_off = HEADER_BYTES + ENTRY_BYTES * len(items)
    data_off = (data_off + ALIGN - 1) // ALIGN * ALIGN

    with open(dst, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<II", VERSION, len(items)))
        f.write(struct.pack("<Q", data_off))

        for name, dt, shape, arr, tensor_off in items:
            dims = list(shape) + [0] * (MAX_DIMS - len(shape))
            f.write(struct.pack("<QI4I", tensor_off, arr.size, *dims))
            f.write(struct.pack("<BB2x", len(shape), dt))
            f.write(name.encode().ljust(NAME_BYTES, b"\0"))

        f.write(b"\0" * (data_off - f.tell()))

        written = data_off
        for _, dt, _, arr, _ in items:
            raw = arr.tobytes()
            pad = (-len(raw)) % ALIGN
            f.write(raw)
            f.write(b"\0" * pad)
            written += len(raw) + pad

    return len(items), params, written


def read_speki(path):
    """Read a speki weight file back as {name: (dtype, shape, array)}."""
    with open(path, "rb") as f:
        raw = f.read()
    if raw[:8] != MAGIC:
        raise SystemExit("not a speki weight file")
    version, n = struct.unpack("<II", raw[8:16])
    if version != VERSION:
        raise SystemExit(f"version {version}, expected {VERSION}")
    data_off = struct.unpack("<Q", raw[16:24])[0]

    out = {}
    for i in range(n):
        e = HEADER_BYTES + i * ENTRY_BYTES
        tensor_off, n_elems = struct.unpack("<QI", raw[e:e + 12])
        dims = struct.unpack("<4I", raw[e + 12:e + 28])
        ndim, dt = raw[e + 28], raw[e + 29]
        name = raw[e + 32:e + 96].split(b"\0", 1)[0].decode()
        np_dt = "<f4" if dt == DT_F32 else "<f2"
        arr = np.frombuffer(raw, dtype=np_dt, count=n_elems,
                            offset=data_off + tensor_off)
        # Reshape: the file stores a flat run, and a caller comparing against
        # the original tensors needs the same shape back. Comparing a (12,)
        # array with a (3, 4) one fails for every value, which is what the
        # first version of this function did.
        out[name] = (dt, tuple(dims[:ndim]), arr.reshape(tuple(dims[:ndim])))
    return out


# ─── self-test ─────────────────────────────────────────────────────────────

def _write_safetensors(path, tensors, dtype="F32"):
    """Write a minimal safetensors file, so the self-test needs no download."""
    hdr = {"__metadata__": {"format": "pt"}}
    off = 0
    blobs = []
    for name, a in tensors.items():
        a = np.ascontiguousarray(a, dtype=np.float32)
        raw = a.tobytes()
        hdr[name] = {"dtype": dtype, "shape": list(a.shape),
                     "data_offsets": [off, off + len(raw)]}
        off += len(raw)
        blobs.append(raw)

    js = json.dumps(hdr).encode()
    js += b" " * (-len(js) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(js)))
        f.write(js)
        for b in blobs:
            f.write(b)


def self_test():
    failures = 0

    def check(name, cond, extra=""):
        nonlocal failures
        print(f"  {'PASS' if cond else 'FAIL'}  {name:<34}{extra}")
        if not cond:
            failures += 1

    d = tempfile.mkdtemp(prefix="speki_conv_")
    try:
        src = os.path.join(d, "tiny.safetensors")
        dst = os.path.join(d, "tiny.spekiw")

        tensors = {
            "model.norm.weight": np.linspace(-1.0, 1.0, 7, dtype=np.float32),
            "model.layers.0.self_attn.q_proj.weight":
                np.arange(12, dtype=np.float32).reshape(3, 4) * 0.25 - 1.0,
            "cube": np.full((2, 2, 2), -3.5, dtype=np.float32),
        }
        _write_safetensors(src, tensors)

        n, params, size = convert(src, dst)
        check("tensor_count", n == len(tensors), str(n))
        check("param_count", params == sum(a.size for a in tensors.values()),
              str(params))
        check("file_size", size == os.path.getsize(dst), f"{size} bytes")

        got = read_speki(dst)
        check("names", set(got) == set(tensors))
        for name, a in tensors.items():
            dt, shape, arr = got[name]
            check(f"dtype {name}", dt == DT_F16)
            check(f"shape {name}", shape == tuple(a.shape), str(shape))
            check(f"value {name}", np.array_equal(arr, a.astype(np.float16)))

        # Layout facts the C reader asserts too, so a change on either side
        # shows up as a failure here rather than as a wrong logit later.
        with open(dst, "rb") as f:
            raw = f.read()
        check("magic", raw[:8] == MAGIC)
        check("version", struct.unpack("<I", raw[8:12])[0] == VERSION)
        data_off = struct.unpack("<Q", raw[16:24])[0]
        check("data_off_aligned", data_off % ALIGN == 0, str(data_off))
        offs = [struct.unpack("<Q", raw[24 + i * 96:32 + i * 96])[0]
                for i in range(n)]
        check("tensor_offsets_aligned", all(o % ALIGN == 0 for o in offs),
              str(offs))

        # BF16: one shift, no rounding step.
        v = np.array([1.0, -2.0, 0.1, 3.14159], dtype=np.float32)
        bf = (v.view(np.uint32) >> 16).astype(np.uint16)
        want = (bf.astype(np.uint32) << 16).view(np.float32).astype(np.float16)
        check("bf16_shift", np.array_equal(_to_f16("BF16", bf), want))

        # A bad shape must be refused, not truncated silently.
        with open(src, "rb") as f:
            pass
        bad = {"short": np.zeros(5, dtype=np.float32)}
        bad_src = os.path.join(d, "bad.safetensors")
        _write_safetensors(bad_src, bad)
        with open(bad_src, "rb") as f:
            b = bytearray(f.read())
        # Rewrite the JSON length so the header claims 6 elements, not 5.
        hdr_len = struct.unpack("<Q", bytes(b[:8]))[0]
        hdr = json.loads(bytes(b[8:8 + hdr_len]))
        hdr["short"]["data_offsets"] = [0, 6 * 4]
        js = json.dumps(hdr).encode()
        js += b" " * (-len(js) % 8)
        with open(os.path.join(d, "bad2.safetensors"), "wb") as f:
            f.write(struct.pack("<Q", len(js)))
            f.write(js)
        try:
            convert(os.path.join(d, "bad2.safetensors"),
                    os.path.join(d, "bad.spekiw"))
            check("reject_shape_mismatch", False, "converted anyway")
        except SystemExit:
            check("reject_shape_mismatch", True)
    finally:
        for stem in os.listdir(d):
            os.unlink(os.path.join(d, stem))
        os.rmdir(d)

    print(f"\n{0 if failures else 'all'} checks: {failures} failures")
    return 1 if failures else 0


def main(argv):
    if "--self-test" in argv:
        return self_test()

    ap = argparse.ArgumentParser(
        description="Convert safetensors to speki's flat weight file.")
    ap.add_argument("src", help="input .safetensors")
    ap.add_argument("dst", help="output .spekiw")
    ap.add_argument("--f32", action="store_true",
                    help="keep FP32 instead of converting to FP16")
    ns = ap.parse_args(argv)

    n, params, size = convert(ns.src, ns.dst, ns.f32)
    mib = size / (1024 * 1024)
    print(f"{ns.dst}: {n} tensors, {params / 1e6:.1f}M params, {mib:.1f} MiB, "
          f"{'fp32' if ns.f32 else 'fp16'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
