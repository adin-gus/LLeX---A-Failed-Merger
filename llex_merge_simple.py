#!/usr/bin/env python3
"""
llex_merge_simple.py — Simple Same-Family GGUF Merge

Weighted average of two GGUF models from the same architecture family.
No probe/solve, no G matrix, no interpolation modes.

W_out = (1 - alpha) * W_base + alpha * W_donor

For same-family merges (same architecture, same hidden dimension) this
works because the weight spaces are compatible.

Do not use for cross-architecture merges. See README.md for why.

USAGE
  python llex_merge_simple.py --donor donor.gguf --base base.gguf --out merged.gguf --alpha 0.5

FLAGS
  --donor   str    Donor GGUF
  --base    str    Base GGUF
  --out     str    Output GGUF
  --alpha   float  0=pure base, 1=pure donor (default: 0.5)
  --layers  str    Comma-separated layer indices to blend (default: all)
  --threads int    CPU thread cap (default: 4)
"""

import os, sys, re, struct, argparse
import numpy as np
from pathlib import Path
from typing import Optional

try:
    from gguf import GGUFReader
except ImportError:
    print("[ERROR] pip install gguf"); sys.exit(1)

VERSION  = "1.0.0"
EPS      = 1e-8
BLOCK_RE = re.compile(r"blk\.(\d+)\.")

GGML_TYPE_Q3_K = 11
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q5_K = 13
GGML_TYPE_Q6_K = 14
GGML_TYPE_Q8_0 = 8

SUPERBLOCK_SIZES = {
    GGML_TYPE_Q3_K: 110,
    GGML_TYPE_Q4_K: 144,
    GGML_TYPE_Q5_K: 176,
    GGML_TYPE_Q6_K: 210,
    GGML_TYPE_Q8_0: 34,
}


def _u6(a, c=16):
    o = np.zeros((a.shape[0], c), dtype=np.uint8)
    for i in range(c):
        bp=i*6; bi=bp//8; bo=bp%8
        if bo+6<=8:
            o[:,i]=(a[:,bi]>>bo)&0x3F
        else:
            lo=8-bo
            o[:,i]=((a[:,bi]>>bo)&((1<<lo)-1))|((a[:,bi+1]&((1<<(6-lo))-1))<<lo)
    return o


def dequant(data: bytes, ttype: int) -> Optional[np.ndarray]:
    sb = SUPERBLOCK_SIZES.get(ttype)
    if not sb: return None
    n = len(data) // sb
    if not n: return None
    arr = np.frombuffer(data[:n*sb], dtype=np.uint8).reshape(n, sb)
    try:
        if ttype == GGML_TYPE_Q4_K:
            d    = arr[:,0:2].copy().view(np.float16).reshape(n).astype(np.float32)
            dmin = arr[:,2:4].copy().view(np.float16).reshape(n).astype(np.float32)
            d    = np.where(np.isfinite(d), d, 0.0)
            dmin = np.where(np.isfinite(dmin), dmin, 0.0)
            sc_r = _u6(arr[:,4:16], 16)
            sc   = sc_r[:,:8].astype(np.float32) * (d[:,None] / 63.0)
            mn   = sc_r[:,8:16].astype(np.float32) * (dmin[:,None] / 63.0)
            qb   = arr[:,16:144]
            q    = np.empty((n,256), dtype=np.float32)
            q[:,0::2] = (qb & 0x0F).astype(np.float32)
            q[:,1::2] = ((qb>>4) & 0x0F).astype(np.float32)
            return (sc[:,:,None]*q.reshape(n,8,32)-mn[:,:,None]).reshape(n,256)
        elif ttype == GGML_TYPE_Q6_K:
            d  = arr[:,208:210].copy().view(np.float16).reshape(n).astype(np.float32)
            d  = np.where(np.isfinite(d), d, 0.0)
            sc = arr[:,192:208].copy().view(np.int8).astype(np.float32)*(d[:,None]/32.0)
            ql = arr[:,0:128]; qh = arr[:,128:192]
            lo = (ql&0x0F).astype(np.int16); hi = ((ql>>4)&0x0F).astype(np.int16)
            qhe = np.repeat(qh,2,axis=1).astype(np.int16)
            ev  = np.arange(128)%2==0
            lo |= ((qhe>>np.where(ev,0,4))&0x3)<<4
            hi |= ((qhe>>np.where(ev,2,6))&0x3)<<4
            q   = np.empty((n,256), dtype=np.float32)
            q[:,0::2] = (lo-32).astype(np.float32)
            q[:,1::2] = (hi-32).astype(np.float32)
            return (sc[:,:,None]*q.reshape(n,16,16)).reshape(n,256)
        elif ttype == GGML_TYPE_Q8_0:
            d = arr[:,0:2].copy().view(np.float16).reshape(n).astype(np.float32)
            d = np.where(np.isfinite(d), d, 0.0)
            q = arr[:,2:34].copy().view(np.int8).astype(np.float32)
            return d[:,None]*q
        elif ttype == GGML_TYPE_Q5_K:
            d    = arr[:,0:2].copy().view(np.float16).reshape(n).astype(np.float32)
            dmin = arr[:,2:4].copy().view(np.float16).reshape(n).astype(np.float32)
            d    = np.where(np.isfinite(d), d, 0.0)
            dmin = np.where(np.isfinite(dmin), dmin, 0.0)
            sc_r = _u6(arr[:,4:16], 16)
            sc   = sc_r[:,:8].astype(np.float32) * (d[:,None] / 63.0)
            mn   = sc_r[:,8:16].astype(np.float32) * (dmin[:,None] / 63.0)
            qh   = arr[:,16:48]; qs = arr[:,48:176]
            q    = np.empty((n, 256), dtype=np.uint8)
            q[:,0::2] = qs & 0x0F
            q[:,1::2] = (qs >> 4) & 0x0F
            hb   = np.unpackbits(qh, axis=1, bitorder='little')
            q[:,0::2] |= (hb[:,0:128] & 1) << 4
            q[:,1::2] |= (hb[:,128:256] & 1) << 4
            return (sc[:,:,None]*q.astype(np.float32).reshape(n,8,32)-mn[:,:,None]).reshape(n,256)
        elif ttype == GGML_TYPE_Q3_K:
            d    = arr[:,108:110].copy().view(np.float16).reshape(n).astype(np.float32)
            d    = np.where(np.isfinite(d), d, 0.0)
            sc_r = _u6(arr[:,96:108], 16)
            sc   = sc_r.astype(np.float32) * (d[:,None] / 63.0)
            hm   = arr[:,0:32]; qs = arr[:,32:96]
            q2   = np.empty((n, 256), dtype=np.int16)
            for sh in range(4):
                q2[:,sh::4] = (qs >> (2*sh)) & 0x3
            hb   = np.unpackbits(hm, axis=1, bitorder='little')
            q    = (q2 | (hb.astype(np.int16) << 2)) - 4
            return (sc[:,:,None]*q.astype(np.float32).reshape(n,16,16)).reshape(n,256)
    except Exception:
        pass
    return None


def requant(W: np.ndarray, template: bytes, ttype: int) -> Optional[bytes]:
    sb = SUPERBLOCK_SIZES.get(ttype)
    if not sb: return None
    n   = len(template) // sb
    arr = np.frombuffer(template[:n*sb], dtype=np.uint8).reshape(n, sb).copy()
    n2  = min(n, W.shape[0])
    try:
        if ttype == GGML_TYPE_Q4_K:
            for i in range(n2):
                row = W[i]
                d   = float(np.max(np.abs(row))) / 7.5 or EPS
                q   = np.clip(np.round(row/d+8), 0, 15).astype(np.uint8)
                arr[i,0:2]    = np.float16(d).tobytes()
                arr[i,2:4]    = np.float16(0).tobytes()
                arr[i,4:16]   = 0
                arr[i,16:144] = ((q[1::2]<<4)|q[0::2]).tobytes()
        elif ttype == GGML_TYPE_Q6_K:
            for i in range(n2):
                row = W[i]
                d   = float(np.max(np.abs(row))) / 31.0 or EPS
                q   = np.clip(np.round(row/d).astype(int)+32, 0, 63).astype(np.uint8)
                arr[i,0:128]   = ((q[0::2]&0x0F)|((q[1::2]&0x0F)<<4)).tobytes()
                arr[i,128:208] = 0
                arr[i,208:210] = np.float16(d).tobytes()
        elif ttype == GGML_TYPE_Q8_0:
            for i in range(n2):
                row = W[i]
                d   = float(np.max(np.abs(row))) / 127.0 or EPS
                q   = np.clip(np.round(row/d), -128, 127).astype(np.int8)
                arr[i,0:2]  = np.float16(d).tobytes()
                arr[i,2:34] = q.tobytes()
        elif ttype == GGML_TYPE_Q5_K:
            for i in range(n2):
                row = W[i]
                d   = float(np.max(np.abs(row))) / 15.0 or EPS
                q   = np.clip(np.round(row/d), 0, 31).astype(np.uint8)
                arr[i,0:2]    = np.float16(d).tobytes()
                arr[i,2:4]    = np.float16(0).tobytes()
                arr[i,4:16]   = 0
                qs = np.zeros(128, dtype=np.uint8)
                qs  = (q[0::2] & 0x0F) | ((q[1::2] & 0x0F) << 4)
                arr[i,48:176] = qs.tobytes()
                arr[i,16:48]  = 0
        elif ttype == GGML_TYPE_Q3_K:
            for i in range(n2):
                row = W[i]
                d   = float(np.max(np.abs(row))) / 3.0 or EPS
                q   = np.clip(np.round(row/d).astype(int) + 4, 0, 7).astype(np.uint8)
                qs  = np.zeros(64, dtype=np.uint8)
                for sh in range(4):
                    qs |= ((q[sh::4] & 0x3) << (2*sh)).astype(np.uint8)
                arr[i,32:96]    = qs.tobytes()
                arr[i,108:110]  = np.float16(d).tobytes()
                arr[i,0:32]     = 0
                arr[i,96:108]   = 0
        else:
            return None
        return arr.tobytes()
    except Exception:
        return None


def merge(donor_path, base_path, out_path, alpha=0.5, layers=None, threads=4):
    if threads > 0:
        os.environ.setdefault("OMP_NUM_THREADS", str(threads))
        os.environ.setdefault("OPENBLAS_NUM_THREADS", str(threads))

    print(f"\n{'='*60}")
    print(f"  llex_merge_simple v{VERSION}")
    print(f"  Donor : {Path(donor_path).name}")
    print(f"  Base  : {Path(base_path).name}")
    print(f"  Out   : {Path(out_path).name}")
    print(f"  Alpha : {alpha}  (0=base, 1=donor)")
    if layers: print(f"  Layers: {sorted(layers)}")
    print(f"{'='*60}\n")

    reader_d = GGUFReader(donor_path)
    reader_b = GGUFReader(base_path)
    map_d    = {t.name: t for t in reader_d.tensors}

    base_sorted = sorted(reader_b.tensors,
                         key=lambda t: t.data_offset if hasattr(t,'data_offset') else 0)
    header_size = base_sorted[0].data_offset
    with open(base_path,'rb') as f:
        header_block = bytearray(f.read(header_size))

    ALIGN = 32; tensor_data = bytearray(); tensor_offsets = {}
    n_merged = n_skipped = n_copied = 0
    total = len(list(reader_b.tensors))
    print(f"  Processing {total} tensors...")

    for tensor_b in reader_b.tensors:
        name  = tensor_b.name
        ttype = int(tensor_b.tensor_type)
        pad   = (ALIGN - len(tensor_data) % ALIGN) % ALIGN
        tensor_data.extend(b'\x00' * pad)
        tensor_offsets[name] = len(tensor_data)

        m        = BLOCK_RE.match(name)
        tensor_d = map_d.get(name)

        if (m and tensor_d is not None and ttype in SUPERBLOCK_SIZES):
            d_ttype = int(tensor_d.tensor_type)
            bl = int(m.group(1))
            if layers is not None and bl not in layers:
                tensor_data.extend(bytes(tensor_b.data))
                n_skipped += 1
                continue
            try:
                W_b = dequant(bytes(tensor_b.data), ttype)
                W_d = dequant(bytes(tensor_d.data), d_ttype)
                if W_b is not None and W_d is not None:
                    n     = min(W_b.shape[0], W_d.shape[0])
                    W_out = (1.0 - alpha) * W_b[:n] + alpha * W_d[:n]
                    out_b = requant(W_out, bytes(tensor_b.data), ttype)
                    if out_b and len(out_b) == len(bytes(tensor_b.data)):
                        tensor_data.extend(out_b)
                        n_merged += 1
                        continue
            except Exception:
                pass

        tensor_data.extend(bytes(tensor_b.data))
        n_copied += 1

    patched = 0
    for tensor in reader_b.tensors:
        nb  = tensor.name.encode('utf-8')
        nlb = struct.pack('<Q', len(nb))
        pos = header_block.find(nlb + nb)
        if pos == -1: continue
        nd  = len(tuple(int(x) for x in tensor.shape))
        op  = pos + 8 + len(nb) + 4 + nd*8 + 4
        if op + 8 <= len(header_block):
            struct.pack_into('<Q', header_block, op, tensor_offsets[tensor.name])
            patched += 1

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    CHUNK = 256 * 1024 * 1024
    with open(out_path,'wb') as f:
        f.write(header_block)
        mv = memoryview(tensor_data); pos = 0; tot = len(tensor_data)
        while pos < tot:
            end = min(pos+CHUNK, tot); f.write(mv[pos:end]); pos = end

    size_gb = os.path.getsize(out_path) / 1024**3
    print(f"\n{'='*60}")
    print(f"  DONE")
    print(f"  Merged:  {n_merged}  Skipped: {n_skipped}  Copied: {n_copied}")
    print(f"  Output:  {out_path} ({size_gb:.2f} GB)")
    print(f"{'='*60}\n")


def main():
    p = argparse.ArgumentParser(description=f"llex_merge_simple v{VERSION}")
    p.add_argument("--donor",   required=True)
    p.add_argument("--base",    required=True)
    p.add_argument("--out",     required=True)
    p.add_argument("--alpha",   type=float, default=0.5)
    p.add_argument("--layers",  default=None)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()

    layer_set = None
    if args.layers:
        layer_set = {int(x.strip()) for x in args.layers.split(',')}

    merge(args.donor, args.base, args.out, args.alpha, layer_set, args.threads)


if __name__ == "__main__":
    main()