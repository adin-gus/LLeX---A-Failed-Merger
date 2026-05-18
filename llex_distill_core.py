#!/usr/bin/env python3
"""
llex_distill_core.py — GGUF Behavior Distillation (Core)
=========================================================

The essential probe/solve distillation pipeline, stripped of experimental
interpolation modes and physics experiments.

For the full research artifact (with Maxwell's equations, Schwarzschild
radii, and 25 interpolation modes), see llex_ring_write_g2.py.

WHAT THIS DOES
──────────────
Transfers behavioral patterns from a donor GGUF model into a base GGUF
model by blending their hidden state activations rather than their weights
directly.

Pipeline per tensor:
  1. Compute G matrix — pairwise cosine similarity between donor and base
     superblock scale factors
  2. SVD of G → probe directions (top-k left singular vectors)
  3. Analytical forward pass: H = probe @ W (no inference required)
  4. Interpolate: H_blend = (1-t)*H_base + t*H_donor (lerp or slerp)
  5. Least-squares solve: find W_out such that probe @ W_out ≈ H_blend
  6. Requantize W_out into base model's superblock structure

LAYER BLEND CURVES
──────────────────
--curve gaussian  peaks in middle layers (reasoning region), tapers at edges
--curve fibonacci fibonacci-mirrored weights, peaks in middle
none (default)    flat t across all layers

THE HAYSTACK PRINCIPLE
──────────────────────
Superblock scale factors carry more semantic information than quantized
integers. The G matrix cosine similarity between scale factors measures
how compatible two models' weight geometries are at each superblock.

merged_scale = base_scale × sqrt(Q1 × Q2) / Q2

At Q1 = Q2: ratio = 1.0, identity preserved.

IMPORTANT CAVEAT
────────────────
This pipeline works for same-architecture merges where the donor and base
share compatible weight space geometry. For cross-architecture merges
(different hidden dimensions, different attention configurations), the
activation spaces are orthogonal and no weight arithmetic bridges them.

See README.md for the full findings including beacon drift measurements
and output.weight cosine similarity results.

USAGE
─────
  # Basic blend
  python llex_distill_core.py distill ^
      --donor  donor.gguf ^
      --base   base.gguf ^
      --out    merged.gguf ^
      --t 0.15

  # Gaussian curve (recommended — concentrates blend in reasoning layers)
  python llex_distill_core.py distill ^
      --donor  donor.gguf ^
      --base   base.gguf ^
      --out    merged.gguf ^
      --t 0.15 --interp lerp --curve gaussian --curve-sigma 0.4

  # Logit inspection — run before and after any merge
  python -c "
  from llama_cpp import Llama
  llm = Llama('merged.gguf', n_ctx=64, logits_all=True, verbose=False)
  out = llm('Hello, how are you?', max_tokens=1, logprobs=5)
  print(out['choices'][0]['logprobs']['top_logprobs'])
  "

FLAGS
─────
  --donor      str    Donor GGUF path
  --base       str    Base GGUF path
  --out        str    Output GGUF path
  --t          float  Blend ratio. 0=pure base, 1=pure donor. [0, 1]
  --interp     str    lerp (default) or slerp
  --curve      str    none (default), gaussian, fibonacci
  --curve-sigma float Gaussian spread as fraction of layer count (default 0.20)
  --threads    int    CPU thread cap (default 4)
"""

import os
import sys
import re
import struct
import argparse
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    from gguf import GGUFReader
except ImportError:
    print("[ERROR] pip install gguf"); sys.exit(1)

VERSION = "1.0.0"
EPS     = 1e-8
BLOCK_RE = re.compile(r"blk\.(\d+)\.")

# ── Quant constants ───────────────────────────────────────────────────────────
GGML_TYPE_F32  = 0
GGML_TYPE_F16  = 1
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

QUANT_BITS = {
    GGML_TYPE_Q3_K: 3.0,
    GGML_TYPE_Q4_K: 4.0,
    GGML_TYPE_Q5_K: 5.0,
    GGML_TYPE_Q6_K: 6.0,
    GGML_TYPE_Q8_0: 8.0,
}


def get_quant_bits(ttype: int) -> float:
    return QUANT_BITS.get(ttype, 4.0)


# ── Dequantization ────────────────────────────────────────────────────────────

def _unpack_6bit(arr: np.ndarray, count: int = 16) -> np.ndarray:
    n   = arr.shape[0]
    out = np.zeros((n, count), dtype=np.uint8)
    for i in range(count):
        bp = i * 6; bi = bp // 8; bo = bp % 8
        if bo + 6 <= 8:
            out[:, i] = (arr[:, bi] >> bo) & 0x3F
        else:
            lo = 8 - bo
            out[:, i] = ((arr[:, bi] >> bo) & ((1 << lo) - 1)) | \
                        ((arr[:, bi + 1] & ((1 << (6 - lo)) - 1)) << lo)
    return out


def dequant_batch(data: bytes, ttype: int) -> Optional[np.ndarray]:
    """Dequantize all superblocks → float32 [n_sb, weights_per_sb]."""
    sb = SUPERBLOCK_SIZES.get(ttype)
    if sb is None: return None
    n   = len(data) // sb
    if n == 0: return None
    arr = np.frombuffer(data[:n * sb], dtype=np.uint8).reshape(n, sb)
    try:
        if ttype == GGML_TYPE_Q4_K:
            d    = arr[:, 0:2].copy().view(np.float16).reshape(n).astype(np.float32)
            dmin = arr[:, 2:4].copy().view(np.float16).reshape(n).astype(np.float32)
            d    = np.where(np.isfinite(d), d, 0.0)
            dmin = np.where(np.isfinite(dmin), dmin, 0.0)
            sc_r = _unpack_6bit(arr[:, 4:16], 16)
            sc   = sc_r[:, :8].astype(np.float32) * (d[:, None] / 63.0)
            mn   = sc_r[:, 8:16].astype(np.float32) * (dmin[:, None] / 63.0)
            qb   = arr[:, 16:144]
            q    = np.empty((n, 256), dtype=np.float32)
            q[:, 0::2] = (qb & 0x0F).astype(np.float32)
            q[:, 1::2] = ((qb >> 4) & 0x0F).astype(np.float32)
            return (sc[:, :, None] * q.reshape(n, 8, 32) - mn[:, :, None]).reshape(n, 256)
        elif ttype == GGML_TYPE_Q6_K:
            d  = arr[:, 208:210].copy().view(np.float16).reshape(n).astype(np.float32)
            d  = np.where(np.isfinite(d), d, 0.0)
            sc = arr[:, 192:208].copy().view(np.int8).astype(np.float32) * (d[:, None] / 32.0)
            ql = arr[:, 0:128]; qh = arr[:, 128:192]
            lo = (ql & 0x0F).astype(np.int16); hi = ((ql >> 4) & 0x0F).astype(np.int16)
            qhe = np.repeat(qh, 2, axis=1).astype(np.int16)
            ev  = np.arange(128) % 2 == 0
            lo |= ((qhe >> np.where(ev, 0, 4)) & 0x3) << 4
            hi |= ((qhe >> np.where(ev, 2, 6)) & 0x3) << 4
            q   = np.empty((n, 256), dtype=np.float32)
            q[:, 0::2] = (lo - 32).astype(np.float32)
            q[:, 1::2] = (hi - 32).astype(np.float32)
            return (sc[:, :, None] * q.reshape(n, 16, 16)).reshape(n, 256)
        elif ttype == GGML_TYPE_Q8_0:
            d = arr[:, 0:2].copy().view(np.float16).reshape(n).astype(np.float32)
            d = np.where(np.isfinite(d), d, 0.0)
            q = arr[:, 2:34].copy().view(np.int8).astype(np.float32)
            return (d[:, None] * q)
        elif ttype == GGML_TYPE_Q5_K:
            d    = arr[:, 0:2].copy().view(np.float16).reshape(n).astype(np.float32)
            dmin = arr[:, 2:4].copy().view(np.float16).reshape(n).astype(np.float32)
            d    = np.where(np.isfinite(d), d, 0.0)
            dmin = np.where(np.isfinite(dmin), dmin, 0.0)
            sc_r = _unpack_6bit(arr[:, 4:16], 16)
            sc   = sc_r[:, :8].astype(np.float32) * (d[:, None] / 63.0)
            mn   = sc_r[:, 8:16].astype(np.float32) * (dmin[:, None] / 63.0)
            qh   = arr[:, 16:48]; qs = arr[:, 48:176]
            q    = np.empty((n, 256), dtype=np.uint8)
            q[:, 0::2] = qs & 0x0F
            q[:, 1::2] = (qs >> 4) & 0x0F
            hb   = np.unpackbits(qh, axis=1, bitorder='little')
            q[:, 0::2] |= (hb[:, 0:128] & 1) << 4
            q[:, 1::2] |= (hb[:, 128:256] & 1) << 4
            return (sc[:,:,None]*q.astype(np.float32).reshape(n,8,32)-mn[:,:,None]).reshape(n,256)
        elif ttype == GGML_TYPE_Q3_K:
            d    = arr[:, 108:110].copy().view(np.float16).reshape(n).astype(np.float32)
            d    = np.where(np.isfinite(d), d, 0.0)
            sc_r = _unpack_6bit(arr[:, 96:108], 16)
            sc   = sc_r.astype(np.float32) * (d[:, None] / 63.0)
            hm   = arr[:, 0:32]; qs = arr[:, 32:96]
            q2   = np.empty((n, 256), dtype=np.int16)
            for sh in range(4):
                q2[:, sh::4] = (qs >> (2*sh)) & 0x3
            hb   = np.unpackbits(hm, axis=1, bitorder='little')
            q    = (q2 | (hb.astype(np.int16) << 2)) - 4
            return (sc[:,:,None]*q.astype(np.float32).reshape(n,16,16)).reshape(n,256)
        return None
    except Exception:
        return None


def requant_batch(W_new: np.ndarray, template: bytes, ttype: int) -> Optional[bytes]:
    """Requantize float32 superblock matrix back into original superblock format."""
    sb = SUPERBLOCK_SIZES.get(ttype)
    if sb is None: return None
    n   = len(template) // sb
    arr = np.frombuffer(template[:n * sb], dtype=np.uint8).reshape(n, sb).copy()
    try:
        if ttype == GGML_TYPE_Q4_K:
            n2 = min(n, W_new.shape[0])
            for i in range(n2):
                row  = W_new[i]
                d    = float(np.max(np.abs(row))) / 7.5
                if d < EPS: d = EPS
                q    = np.clip(np.round(row / d + 8), 0, 15).astype(np.uint8)
                packed = (q[1::2] << 4) | q[0::2]
                arr[i, 0:2]   = np.float16(d).tobytes()
                arr[i, 2:4]   = np.float16(0).tobytes()
                arr[i, 4:16]  = np.zeros(12, dtype=np.uint8)
                arr[i, 16:144] = packed
            return arr.tobytes()
        elif ttype == GGML_TYPE_Q6_K:
            n2 = min(n, W_new.shape[0])
            for i in range(n2):
                row = W_new[i]
                d   = float(np.max(np.abs(row))) / 31.0
                if d < EPS: d = EPS
                q   = np.clip(np.round(row / d).astype(int) + 32, 0, 63).astype(np.uint8)
                arr[i, 0:128]   = (q[0::2] & 0x0F) | ((q[1::2] & 0x0F) << 4)
                arr[i, 128:192] = 0
                arr[i, 192:208] = 0
                arr[i, 208:210] = np.float16(d).tobytes()
            return arr.tobytes()
        elif ttype == GGML_TYPE_Q8_0:
            n2 = min(n, W_new.shape[0])
            for i in range(n2):
                row = W_new[i]
                d   = float(np.max(np.abs(row))) / 127.0
                if d < EPS: d = EPS
                q   = np.clip(np.round(row / d), -128, 127).astype(np.int8)
                arr[i, 0:2]  = np.float16(d).tobytes()
                arr[i, 2:34] = q.tobytes()
            return arr.tobytes()
        return None
    except Exception:
        return None


# ── G matrix ──────────────────────────────────────────────────────────────────

def compute_G_matrix(W_donor: np.ndarray, W_base: np.ndarray,
                     max_sb: int = 512) -> np.ndarray:
    """
    Compute per-superblock cosine similarity between donor and base.
    Returns [m, k] float32 where rows=donor samples, cols=base samples.
    """
    rng = np.random.RandomState(42)
    n_d = W_donor.shape[0]; n_b = W_base.shape[0]
    Wd  = W_donor[rng.choice(n_d, min(n_d, max_sb), replace=False)].astype(np.float32)
    Wb  = W_base[rng.choice(n_b, min(n_b, max_sb), replace=False)].astype(np.float32)

    nd = np.linalg.norm(Wd, axis=1, keepdims=True) + EPS
    nb = np.linalg.norm(Wb, axis=1, keepdims=True) + EPS
    G  = (Wd / nd) @ (Wb / nb).T
    return np.clip(G, -1.0, 1.0).astype(np.float32)


# ── Interpolation ─────────────────────────────────────────────────────────────

def interpolate(H_base: np.ndarray, H_donor: np.ndarray,
                t: float, mode: str = "lerp") -> np.ndarray:
    if mode == "slerp":
        nb = np.linalg.norm(H_base,  axis=1, keepdims=True) + EPS
        nd = np.linalg.norm(H_donor, axis=1, keepdims=True) + EPS
        Hn_b = H_base  / nb
        Hn_d = H_donor / nd
        dot  = np.clip(np.sum(Hn_b * Hn_d, axis=1, keepdims=True), -1.0, 1.0)
        omega = np.arccos(np.abs(dot))
        sin_omega = np.sin(omega)
        mask = sin_omega.ravel() > EPS
        result = np.zeros_like(H_base)
        if mask.any():
            w_b = np.sin((1 - t) * omega[mask]) / sin_omega[mask]
            w_d = np.sin(t       * omega[mask]) / sin_omega[mask]
            result[mask] = w_b * H_base[mask] + w_d * H_donor[mask]
        result[~mask] = (1 - t) * H_base[~mask] + t * H_donor[~mask]
        return result.astype(H_base.dtype)
    # Default: lerp
    return ((1 - t) * H_base + t * H_donor).astype(H_base.dtype)


# ── Per-layer t from curve ────────────────────────────────────────────────────

def make_layer_t_fn(t: float, curve: str, n_layers: int, curve_sigma: float):
    """Return a function bl -> effective_t for the given curve."""
    fib_w = None
    if curve == "fibonacci":
        fibs = [1, 1]
        while len(fibs) < n_layers: fibs.append(fibs[-1] + fibs[-2])
        fibs = np.array(fibs[:n_layers], dtype=np.float32)
        half = fibs[:n_layers // 2]
        fib_w = np.concatenate([half, half[::-1]]) if n_layers % 2 == 0 \
            else np.concatenate([half, [fibs[n_layers // 2]], half[::-1]])
        fib_w /= (fib_w.max() + EPS)

    def _lt(bl: int) -> float:
        if curve == "gaussian":
            center = n_layers / 2.0
            sigma  = n_layers * curve_sigma if curve_sigma != 0 else 1.0
            return float(t * np.exp(-0.5 * ((bl - center) / sigma) ** 2))
        if curve == "fibonacci" and fib_w is not None:
            return float(t * fib_w[min(bl, len(fib_w) - 1)])
        return t

    return _lt


# ── Core distillation ─────────────────────────────────────────────────────────

def distill(donor_path: str, base_path: str, out_path: str,
            t: float = 0.15,
            interp: str = "lerp",
            curve: str = "none",
            curve_sigma: float = 0.20,
            threads: int = 4) -> None:
    """
    Core probe/solve distillation pipeline.
    Transfers behavioral patterns from donor into base model weight space.
    """
    if threads > 0:
        os.environ.setdefault("OMP_NUM_THREADS", str(threads))
        os.environ.setdefault("OPENBLAS_NUM_THREADS", str(threads))

    print(f"\n{'='*60}")
    print(f"  llex_distill_core v{VERSION}")
    print(f"  Donor : {Path(donor_path).name}")
    print(f"  Base  : {Path(base_path).name}")
    print(f"  Out   : {Path(out_path).name}")
    print(f"  t={t}  interp={interp}  curve={curve}  sigma={curve_sigma}")
    print(f"{'='*60}\n")

    reader_d = GGUFReader(donor_path)
    reader_b = GGUFReader(base_path)
    map_d    = {t_.name: t_ for t_ in reader_d.tensors}

    # Count layers
    n_b = sum(1 for t_ in reader_b.tensors
              if BLOCK_RE.match(t_.name) and 'attn_q' in t_.name)
    print(f"  Donor layers: {sum(1 for t_ in reader_d.tensors if BLOCK_RE.match(t_.name) and 'attn_q' in t_.name)}")
    print(f"  Base layers:  {n_b}")

    _lt = make_layer_t_fn(t, curve, n_b, curve_sigma)

    # Build header from base
    base_sorted = sorted(reader_b.tensors,
                         key=lambda t_: t_.data_offset if hasattr(t_, 'data_offset') else 0)
    header_size = base_sorted[0].data_offset
    with open(base_path, 'rb') as f:
        header_block = bytearray(f.read(header_size))

    ALIGN = 32; tensor_data = bytearray(); tensor_offsets = {}
    n_blended = 0; n_copied = 0
    total = len(list(reader_b.tensors))

    print(f"\n  Processing {total} tensors...")

    for i, tensor_b in enumerate(reader_b.tensors):
        name  = tensor_b.name
        ttype = int(tensor_b.tensor_type)

        pad = (ALIGN - len(tensor_data) % ALIGN) % ALIGN
        tensor_data.extend(b'\x00' * pad)
        tensor_offsets[name] = len(tensor_data)

        m = BLOCK_RE.match(name)
        if not m or ttype not in SUPERBLOCK_SIZES:
            tensor_data.extend(bytes(tensor_b.data))
            n_copied += 1
            continue

        bl       = int(m.group(1))
        t_eff    = _lt(bl)
        tensor_d = map_d.get(name)

        if tensor_d is None or abs(t_eff) < 0.02:
            tensor_data.extend(bytes(tensor_b.data))
            n_copied += 1
            continue

        try:
            d_ttype = int(tensor_d.tensor_type)
            W_b = dequant_batch(bytes(tensor_b.data), ttype)
            W_d = dequant_batch(bytes(tensor_d.data), d_ttype)

            if W_b is None or W_d is None:
                raise ValueError("dequant failed")

            n = min(W_b.shape[0], W_d.shape[0])
            Wb = W_b[:n]; Wd = W_d[:n]

            # G matrix and SVD probe directions
            G  = compute_G_matrix(Wd, Wb)
            fidelity = float(np.mean(G))

            U, S, Vt = np.linalg.svd(G, full_matrices=False)
            n_probes = min(max(5, int(np.sum(S > 0.01))), 50)
            probes   = U[:, :n_probes].T   # [n_probes, n_sb_donor_sample]

            # Analytical forward pass
            # Use min superblock count for probe dimensions
            p_len = min(probes.shape[1], Wb.shape[0], Wd.shape[0])
            P     = probes[:, :p_len]
            H_b   = P @ Wb[:p_len]    # [n_probes, 256]
            H_d   = P @ Wd[:p_len]    # [n_probes, 256]

            # Blend hidden states
            H_blend = interpolate(H_b, H_d, t_eff, mode=interp)

            # Least-squares solve
            W_raw, _, _, _ = np.linalg.lstsq(P, H_blend, rcond=None)

            # Scale correction (Haystack principle)
            Q1 = get_quant_bits(d_ttype)
            Q2 = get_quant_bits(ttype)
            proj = float(np.sqrt(Q1 * Q2)) / (Q2 + EPS)
            W_solved = W_raw * proj

            # Requantize
            out_bytes = requant_batch(W_solved, bytes(tensor_b.data), ttype)
            if out_bytes and len(out_bytes) == len(bytes(tensor_b.data)):
                tensor_data.extend(out_bytes)
                n_blended += 1
                if (i + 1) % 50 == 0:
                    print(f"  [{i+1:3d}/{total}] {name:<45} F={fidelity:.3f} t={t_eff:.3f}")
                continue

        except Exception as e:
            pass   # fall through to copy base

        tensor_data.extend(bytes(tensor_b.data))
        n_copied += 1

    # Patch tensor offsets in header
    patched = 0
    for tensor in reader_b.tensors:
        name_b     = tensor.name.encode('utf-8')
        name_len_b = struct.pack('<Q', len(name_b))
        pos        = header_block.find(name_len_b + name_b)
        if pos == -1: continue
        n_dims     = len(tuple(int(x) for x in tensor.shape))
        offset_pos = pos + 8 + len(name_b) + 4 + n_dims * 8 + 4
        if offset_pos + 8 <= len(header_block):
            struct.pack_into('<Q', header_block, offset_pos, tensor_offsets[tensor.name])
            patched += 1

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    CHUNK = 256 * 1024 * 1024
    with open(out_path, 'wb') as f:
        f.write(header_block)
        mv = memoryview(tensor_data); pos = 0; tot = len(tensor_data)
        while pos < tot:
            end = min(pos + CHUNK, tot); f.write(mv[pos:end]); pos = end

    size_gb = os.path.getsize(out_path) / 1024**3
    print(f"\n{'='*60}")
    print(f"  DONE")
    print(f"  Blended: {n_blended}  Copied: {n_copied}")
    print(f"  Output : {out_path} ({size_gb:.2f} GB)")
    print(f"{'='*60}\n")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(
        description=f"llex_distill_core v{VERSION} — GGUF behavior distillation"
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    pd = sub.add_parser("distill", help="Distill donor behavior into base model")
    pd.add_argument("--donor",        required=True)
    pd.add_argument("--base",         required=True)
    pd.add_argument("--out",          required=True)
    pd.add_argument("--t",            type=float, default=0.15,
                    help="Blend ratio 0=base, 1=donor (default: 0.15)")
    pd.add_argument("--interp",       default="lerp", choices=["lerp", "slerp"],
                    help="Interpolation mode (default: lerp)")
    pd.add_argument("--curve",        default="none",
                    choices=["none", "gaussian", "fibonacci"],
                    help="Layer blend curve (default: none)")
    pd.add_argument("--curve-sigma",  type=float, default=0.20,
                    help="Gaussian spread as fraction of layer count (default: 0.20)")
    pd.add_argument("--threads",      type=int, default=4)

    args = p.parse_args()
    if args.cmd == "distill":
        distill(
            donor_path  = args.donor,
            base_path   = args.base,
            out_path    = args.out,
            t           = args.t,
            interp      = args.interp,
            curve       = args.curve,
            curve_sigma = args.curve_sigma,
            threads     = args.threads,
        )


if __name__ == "__main__":
    main()