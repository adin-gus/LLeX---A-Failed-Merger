#!/usr/bin/env python3
"""
llex_offset_scan.py — Orthogonal Offset Scanner
=================================================

HYPOTHESIS
──────────
Donor and base output.weight matrices show near-zero cosine similarity
(-0.0002) even for exact token string matches. This could mean:

  a) The spaces are genuinely unrelated (current conclusion)
  b) The spaces are the same geometry but systematically SHIFTED —
     donor row N corresponds to base row N+k for some constant offset k

If (b), then vocabulary string alignment was looking in the wrong place.
The real correspondence isn't token_string → same_row, it's
token_string → row + offset.

This script tests that hypothesis by scanning a range of offsets and
measuring mean cosine similarity at each offset. A peak in the
cross-correlation would indicate a systematic shift exists.

USAGE
─────
  python llex_offset_scan.py ^
      --donor  donor.gguf ^
      --base   base.gguf ^
      --range  2000 ^
      --sample 5000 ^
      --out    offset_scan.json
"""

import os
import sys
import json
import argparse
import numpy as np
from pathlib import Path
from typing import Optional

try:
    from gguf import GGUFReader
except ImportError:
    print("[ERROR] pip install gguf"); sys.exit(1)

VERSION = "1.0.0"
EPS     = 1e-8

GGML_TYPE_F32  = 0
GGML_TYPE_F16  = 1
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q5_K = 13
GGML_TYPE_Q6_K = 14
GGML_TYPE_Q8_0 = 8

SUPERBLOCK_SIZES = {
    GGML_TYPE_Q4_K: 144,
    GGML_TYPE_Q5_K: 176,
    GGML_TYPE_Q6_K: 210,
    GGML_TYPE_Q8_0: 34,
}


def dequant_output_weight(tensor) -> Optional[np.ndarray]:
    """Dequantize output.weight → float32 [vocab, d_model]."""
    ttype = int(tensor.tensor_type)
    shape = tuple(int(x) for x in tensor.shape)
    data  = bytes(tensor.data)

    if ttype == GGML_TYPE_F32:
        W = np.frombuffer(data, dtype='<f4').reshape(shape)
    elif ttype == GGML_TYPE_F16:
        W = np.frombuffer(data, dtype='<f2').astype(np.float32).reshape(shape)
    else:
        sb = SUPERBLOCK_SIZES.get(ttype)
        if sb is None: return None
        n   = len(data) // sb
        arr = np.frombuffer(data[:n*sb], dtype=np.uint8).reshape(n, sb)

        try:
            if ttype == GGML_TYPE_Q4_K:
                d    = arr[:,0:2].copy().view('<f2').reshape(n).astype(np.float32)
                d    = np.where(np.isfinite(d), d, 0.0)
                qb   = arr[:,16:144]
                q    = np.empty((n,256), dtype=np.float32)
                q[:,0::2] = (qb & 0x0F).astype(np.float32) - 8.0
                q[:,1::2] = ((qb>>4) & 0x0F).astype(np.float32) - 8.0
                W = (d[:,None] * q).reshape(n*256)
            elif ttype == GGML_TYPE_Q6_K:
                d  = arr[:,208:210].copy().view('<f2').reshape(n).astype(np.float32)
                d  = np.where(np.isfinite(d), d, 0.0)
                sc = arr[:,192:208].copy().view(np.int8).astype(np.float32) * (d[:,None] / 32.0)
                ql = arr[:,0:128]; qh = arr[:,128:192]
                lo = (ql & 0x0F).astype(np.int16)
                hi = ((ql>>4) & 0x0F).astype(np.int16)
                qhe = np.repeat(qh, 2, axis=1).astype(np.int16)
                ev  = np.arange(128) % 2 == 0
                lo |= ((qhe >> np.where(ev,0,4)) & 0x3) << 4
                hi |= ((qhe >> np.where(ev,2,6)) & 0x3) << 4
                q   = np.empty((n,256), dtype=np.float32)
                q[:,0::2] = (lo-32).astype(np.float32)
                q[:,1::2] = (hi-32).astype(np.float32)
                W = (sc[:,:,None] * q.reshape(n,16,16)).reshape(n*256)
            elif ttype == GGML_TYPE_Q8_0:
                d = arr[:,0:2].copy().view('<f2').reshape(n).astype(np.float32)
                d = np.where(np.isfinite(d), d, 0.0)
                q = arr[:,2:34].copy().view(np.int8).astype(np.float32)
                W = (d[:,None] * q).reshape(n*32)
            else:
                return None

            n_elem = shape[0] * shape[1]
            W = W[:n_elem].reshape(shape).astype(np.float32)
        except Exception as e:
            print(f"  [WARN] dequant failed: {e}")
            return None

    # Ensure [vocab, d_model]
    if W.shape[0] < W.shape[1]:
        return W.T.copy().astype(np.float32)
    return W.copy().astype(np.float32)


def batch_cosine_sim(A: np.ndarray, B: np.ndarray) -> float:
    """Mean cosine similarity between paired rows of A and B."""
    an = np.linalg.norm(A, axis=1, keepdims=True) + EPS
    bn = np.linalg.norm(B, axis=1, keepdims=True) + EPS
    return float(np.mean(np.sum((A/an) * (B/bn), axis=1)))


def main():
    p = argparse.ArgumentParser(
        description=f"llex_offset_scan v{VERSION} — orthogonal offset scanner"
    )
    p.add_argument("--donor",  required=True, help="Donor GGUF")
    p.add_argument("--base",   required=True, help="Base GGUF")
    p.add_argument("--range",  type=int, default=2000,
                   help="Scan offsets -range to +range (default: 2000)")
    p.add_argument("--step",   type=int, default=1,
                   help="Step size between offsets (default: 1). "
                        "Use 10 for a fast coarse scan first.")
    p.add_argument("--sample", type=int, default=5000,
                   help="Number of rows to sample for speed (default: 5000)")
    p.add_argument("--out",    default=None,
                   help="Output JSON (default: offset_scan.json)")
    p.add_argument("--coarse", action="store_true",
                   help="Quick coarse scan (step=50) then refine around peak")
    args = p.parse_args()

    print(f"\n{'='*60}")
    print(f"  llex_offset_scan v{VERSION} — orthogonal offset scanner")
    print(f"  Donor : {Path(args.donor).name}")
    print(f"  Base  : {Path(args.base).name}")
    print(f"  Range : ±{args.range}  Step: {args.step}  Sample: {args.sample}")
    print(f"{'='*60}\n")

    # Load output weights
    print(f"  Loading donor output.weight...")
    dr = GGUFReader(args.donor)
    dt = next((t for t in dr.tensors if t.name == "output.weight"), None)
    if dt is None:
        print("[ERROR] output.weight not found in donor"); sys.exit(1)
    W_donor = dequant_output_weight(dt)
    del dr
    if W_donor is None:
        print("[ERROR] Could not dequantize donor output.weight"); sys.exit(1)
    print(f"  Donor OW: {W_donor.shape}")

    print(f"  Loading base output.weight...")
    br = GGUFReader(args.base)
    bt = next((t for t in br.tensors if t.name == "output.weight"), None)
    if bt is None:
        print("[ERROR] output.weight not found in base"); sys.exit(1)
    W_base = dequant_output_weight(bt)
    del br
    if W_base is None:
        print("[ERROR] Could not dequantize base output.weight"); sys.exit(1)
    print(f"  Base OW:  {W_base.shape}")

    # Use shared dimension
    d_shared = min(W_donor.shape[1], W_base.shape[1])
    Wd = W_donor[:, :d_shared].astype(np.float32)
    Wb = W_base[:,  :d_shared].astype(np.float32)

    vocab_d = Wd.shape[0]
    vocab_b = Wb.shape[0]
    vocab_shared = min(vocab_d, vocab_b)

    # Sample rows for speed
    n_sample = min(args.sample, vocab_shared)
    rng      = np.random.RandomState(42)
    sample_idx = rng.choice(vocab_shared, n_sample, replace=False)
    sample_idx.sort()

    Wb_sample = Wb[sample_idx]   # [n_sample, d_shared] — fixed

    print(f"\n  Scanning offsets ±{args.range} (step={args.step})...")
    print(f"  Using {n_sample} sampled rows, d_shared={d_shared}")
    print(f"  Baseline (offset=0): ", end='', flush=True)

    # Baseline
    Wd_sample  = Wd[sample_idx % vocab_d]
    baseline   = batch_cosine_sim(Wd_sample, Wb_sample)
    print(f"{baseline:.6f}")

    # Coarse scan
    step = 50 if args.coarse else args.step
    offsets = list(range(-args.range, args.range + 1, step))
    scores  = {}
    scores[0] = baseline

    best_score  = baseline
    best_offset = 0
    chunk_size  = 100

    for i, k in enumerate(offsets):
        if k == 0:
            continue
        # Shift donor rows by offset k
        shifted_idx = (sample_idx + k) % vocab_d
        Wd_shifted  = Wd[shifted_idx]
        score       = batch_cosine_sim(Wd_shifted, Wb_sample)
        scores[k]   = score

        if score > best_score:
            best_score  = score
            best_offset = k

        if (i + 1) % chunk_size == 0:
            pct = (i + 1) / len(offsets) * 100
            print(f"  [{pct:5.1f}%] offset={k:+6d}  "
                  f"score={score:.6f}  "
                  f"best={best_score:.6f} @ {best_offset:+d}")

    # If coarse scan found something, refine around the peak
    if args.coarse and best_offset != 0:
        print(f"\n  Refining around peak offset {best_offset:+d}...")
        refine_range = min(step * 2, 100)
        for k in range(best_offset - refine_range, best_offset + refine_range + 1):
            if k in scores: continue
            shifted_idx = (sample_idx + k) % vocab_d
            score       = batch_cosine_sim(Wd[shifted_idx], Wb_sample)
            scores[k]   = score
            if score > best_score:
                best_score  = score
                best_offset = k
        print(f"  Refined best: offset={best_offset:+d}  score={best_score:.6f}")

    # Sort and report
    sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    print(f"\n{'='*60}")
    print(f"  OFFSET SCAN RESULTS")
    print(f"  Baseline (offset=0): {baseline:.6f}")
    print(f"  Best offset:         {best_offset:+d}")
    print(f"  Best score:          {best_score:.6f}")
    print(f"  Improvement:         {best_score - baseline:+.6f}")
    print(f"\n  Top 10 offsets:")
    for k, s in sorted_scores[:10]:
        bar = '█' * int(max(0, s + 1) * 20)
        print(f"    offset={k:+6d}  score={s:+.6f}  {bar}")

    if best_score > baseline + 0.01:
        print(f"\n  *** SIGNIFICANT OFFSET FOUND ***")
        print(f"  The models may share geometric structure shifted by {best_offset} rows.")
        print(f"  Try merging with donor output.weight rolled by {best_offset} before TIES.")
    elif best_score > baseline + 0.001:
        print(f"\n  Marginal improvement at offset {best_offset}.")
        print(f"  Weak signal — spaces may be genuinely orthogonal.")
    else:
        print(f"\n  No significant offset found.")
        print(f"  Spaces appear genuinely orthogonal at all offsets tested.")

    # Save results
    out_path = args.out or "offset_scan.json"
    result = {
        "version":      VERSION,
        "donor":        str(args.donor),
        "base":         str(args.base),
        "range":        args.range,
        "step":         step,
        "n_sample":     n_sample,
        "d_shared":     d_shared,
        "baseline":     baseline,
        "best_offset":  best_offset,
        "best_score":   best_score,
        "improvement":  best_score - baseline,
        "top_offsets":  sorted_scores[:20],
        "all_scores":   sorted_scores,
    }
    with open(out_path, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"\n  Saved: {out_path}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
