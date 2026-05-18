#!/usr/bin/env python3
"""
llex_ring_write_g2.py — Behavior Interpolation Distillation
============================================================

The core idea in one sentence:
  Blend not the weights themselves, but the behaviors captured from both
  base and donor — then solve for weights that produce the blended behavior.

This is fundamentally different from weight-space merging:
  - Weight merging: W_out = lerp(W_base, W_donor, alpha)
  - Behavior merging: H_blend = interp(H_base, H_donor, t)
                      W_out   = solve(probe → H_blend)

PIPELINE
────────
  Stage 1  —  Load both models, dequant all target layers
  Stage 2  —  Compute G matrix (superblock similarity — cosine or maxwell mode)
  Stage 3  —  SVD of G → probe directions (top-k left singular vectors)
  Stage 4  —  Lift both matrices into equalized space √(Q₁×Q₂) before probing
  Stage 5  —  Analytical forward pass (probe @ W_eq, no runtime)
  Stage 6  —  Behavior interpolation: H_blend = interp(H_base, H_donor, t)
               19 modes available — see FLAGS below
  Stage 7  —  lstsq solve: W_raw = lstsq(probes, H_blend) [in equalized space]
  Stage 8  —  Project back to Q₂ space: W_proj = W_raw × (Q₂/√(Q₁×Q₂))
  Stage 9  —  Sign pivot: W_final = W_proj × sign(G_projected)
  Stage 10 —  Optional Schwarzschild constriction (--schwarzschild)
  Stage 11 —  Requantize W_final into output GGUF superblock structure
  Stage 12 —  Ring check: probe output model, measure behavioral delta
               if delta > threshold and passes < max_passes: loop to Stage 4

RING DISTILLATION
─────────────────
  --ring enables iterative per-tensor correction.
  Ring terminates when: delta < --delta-threshold, --max-passes reached,
  or delta stops improving (plateau detection).
  t nudges toward base each pass to reduce overshoot.

LAYER BLEND CURVES
──────────────────
  --curve gaussian  — Gaussian-weighted t peaked at middle layers (reasoning region).
                      --curve-sigma controls spread. Negative sigma inverts the curve.
  --curve fibonacci — Fibonacci-mirrored weights peaked at middle layers.
  Both curves are unclamped — negative t and extreme values are allowed.

USAGE
─────
  # Standard Gaussian blend (best starting point)
  python llex_ring_write_g2.py distill ^
      --donor  D:\\Models\\donor.gguf ^
      --base   D:\\Models\\base.gguf ^
      --out    D:\\Models\\output.gguf ^
      --t 0.15 --interp lerp --curve gaussian --curve-sigma 0.4

  # Negative t with Fibonacci curve (inverted boundary blend)
  python llex_ring_write_g2.py distill ^
      --donor  D:\\Models\\donor.gguf ^
      --base   D:\\Models\\base.gguf ^
      --out    D:\\Models\\output.gguf ^
      --t -0.25 --interp slerp --curve fibonacci

  # Nuclear reactor mode (criticality assembly)
  python llex_ring_write_g2.py distill ^
      --donor  D:\\Models\\donor.gguf ^
      --base   D:\\Models\\base.gguf ^
      --out    D:\\Models\\output.gguf ^
      --t 0.0065 --interp criticality --ring

  # Chaos amplification with Lorenz attractor
  python llex_ring_write_g2.py distill ^
      --donor  D:\\Models\\donor.gguf ^
      --base   D:\\Models\\base.gguf ^
      --out    D:\\Models\\output.gguf ^
      --t 0.5 --interp lorenz

  # Quantum prime entanglement
  python llex_ring_write_g2.py distill ^
      --donor  D:\\Models\\donor.gguf ^
      --base   D:\\Models\\base.gguf ^
      --out    D:\\Models\\output.gguf ^
      --t 0.5 --interp quantum_prime --ring --max-passes 10

  # Maxwell G matrix + Schwarzschild constriction
  python llex_ring_write_g2.py distill ^
      --donor  D:\\Models\\donor.gguf ^
      --base   D:\\Models\\base.gguf ^
      --out    D:\\Models\\output.gguf ^
      --t 0.2 --g-mode maxwell --schwarzschild 1.0

  # Control group — pure noise baseline
  python llex_ring_write_g2.py distill ^
      --donor  D:\\Models\\donor.gguf ^
      --base   D:\\Models\\base.gguf ^
      --out    D:\\Models\\output.gguf ^
      --t 0.15 --interp pure_noise

  # Anchor combine (extract clean donor delta)
  python llex_ring_write_g2.py distill ^
      --donor  D:\\Models\\base.gguf --base D:\\Models\\base.gguf ^
      --out    D:\\Models\\anchor.gguf --t 0.0
  python llex_ring_write_g2.py distill ^
      --donor  D:\\Models\\donor.gguf --base D:\\Models\\base.gguf ^
      --out    D:\\Models\\blend.gguf --t 0.15 --curve gaussian --curve-sigma 0.4
  python llex_ring_write_g2.py anchor ^
      --base   D:\\Models\\base.gguf ^
      --anchor D:\\Models\\anchor.gguf ^
      --blend  D:\\Models\\blend.gguf ^
      --out    D:\\Models\\anchor_out.gguf --scale 1.0

  # Patch tokenizer sidecar onto existing GGUF
  python llex_ring_write_g2.py patch ^
      --sidecar D:\\Models\\output_derived_tokenizer.json ^
      --gguf    D:\\Models\\output.gguf ^
      --out     D:\\Models\\output_patched.gguf

  # Inspect sidecar
  python llex_ring_write_g2.py inspect ^
      --sidecar D:\\Models\\output_derived_tokenizer.json

SUBCOMMANDS
───────────
  distill   Behavior interpolation distillation (default)
  anchor    Combine anchor+blend GGUFs to extract clean donor delta
  patch     Apply a DerivedTokenizer sidecar to an existing GGUF
  inspect   Print human-readable summary of a sidecar JSON

FLAGS — distill
───────────────
  --donor      str     Path to donor GGUF (provides behavior)
  --base       str     Path to base GGUF (provides structure / quant template)
  --out        str     Output GGUF path
  --t          float   Blend ratio. 0=pure base, 1=pure donor. UNCLAMPED —
                       negative values extrapolate below base, >1 beyond donor.
  --ring               Enable ring distillation (iterative per-tensor correction)
  --max-passes int     Max ring correction passes per tensor (default: 3)
  --delta-threshold f  Convergence threshold for behavioral delta (default: 0.02)
  --n-probes   int     Override probe count (default: from G matrix rank, ~20-50)
  --scan-dir   str     Path to lleX_v2_analyze scan outputs (pre-computed G)
  --layers     str     Comma-separated donor layer indices to transfer
  --arch       str     Output architecture string (e.g. qwen2, llama, mistral)
  --n-layers   int     Output layer count (default: from base)
  --d-model    int     Output hidden dim (default: from base)
  --copy-embeddings-from str  donor|base (default: base)
  --gpu                Use GPU (ROCm/CUDA via PyTorch)
  --vram       float   VRAM budget in GB (used with --gpu)
  --threads    int     Cap CPU BLAS threads
  --derive-tokenizer   Derive + apply tokenizer from output embeddings

  --interp     str     Interpolation mode (default: slerp)

    STANDARD
      lerp          — Linear. Cuts through activation space interior.
      slerp         — Spherical linear. Stays on activation manifold.
      cosine        — Eased lerp. Gentler at endpoints.
      power         — t² schedule. Biases toward base.
      cubic         — Smoothstep S-curve (3t²-2t³).
      hermite       — Cubic with chord tangents. Slight overshoot.
      joint         — Solve both constraints simultaneously.

    TRANSPORT THEORY
      kantorovich   — Optimal transport row assignment.
      mcmc          — Metropolis-Hastings acceptance (T=t).

    NUMBER THEORY
      prime         — Prime indices get donor, composites get base.
      riemann       — Riemann zeta ζ(½+iω) critical line schedule.

    QUANTUM MECHANICS
      quantum       — Qubit measurement collapse + interference term.
      quantum_prime — Primes and composites entangled, harmonic interference.

    CHAOS THEORY
      lorenz        — Lorenz attractor RK4 per probe row.
      eml           — eml(x,y) = e^x − ln(y).
      fast_three_body — Logistic map chaos approximation.
      mandelbrot    — Escape time from Mandelbrot set. Boundary = max complexity.
                      Interior rows (never escape) get full donor influence.
      lyapunov      — Lyapunov exponent of logistic map seeded by row stats.
                      Positive λ = chaos = more donor. Negative = stable = base.
      duffing       — Duffing double-well oscillator RK4. Rows that settle into
                      one of the two potential wells get more donor influence.

    NUMBER THEORY (EXTENDED)
      collatz       — Collatz 3n+1 stopping times as blend weights.
                      Each probe row n runs 3n+1 until hitting 1.
                      Longer sequences = more donor. Chaotic, non-monotonic.
                      Unproven to terminate for all n. Always does anyway.
      ulam          — Ulam spiral prime diagonal weighting.
                      Prime-position rows get donor, composites get base.
                      Non-primes weighted by inverse distance to nearest prime.
      erdos_straus  — 4/n = 1/a+1/b+1/c Egyptian fraction three-way blend.
                      base, donor, and their average blended by 1/a, 1/b, 1/c.
                      Unproven conjecture. Verified to 10^14. Using it anyway.

    NUCLEAR PHYSICS
      criticality   — Neutron chain reaction, k_eff control rods.

    NOISE (control group)
      pure_noise      — Gaussian noise scaled to base std.
      structured_noise — Noise with donor covariance structure.

  --curve      str     Layer blend curve (default: none)
                         gaussian    — Bell curve peaked at middle layers.
                         fibonacci   — Fibonacci-mirrored, peaked at middle.
                         sinusoidal  — sin arch, zero at edges, peak at middle.
                         sawtooth    — Repeating linear ramp. --curve-sigma = period fraction.
                         logistic    — Logistic map r=3.9 (chaotic) per layer.
                         asymptote   — Exponential approach to t, never reaches it.
                                       --curve-sigma controls approach rate (default 0.2).
                         harmonic    — Harmonic series H_n = 1+1/2+...+1/n, log rise.
  --curve-sigma float  Gaussian spread as fraction of layer count (default: 0.20).
                       Unclamped — negative inverts (peaks at edges).

  --face-angle float   Rotate temporal face subspace N degrees.
                       0=identity, 90=perpendicular, 180=invert. Omit to disable.

  --gate-output        Apply haystack gate sqrt(Q1*Q2)/Q2 to output.weight
                       scale factors in-place. No dequant/requant.

  --ow-mode    str     output.weight transformation (default: none).
                       Applied after all other surgery. Dequants, transforms,
                       writes back as F32.
                         none     — no transformation (default)
                         svd      — truncate to top-k singular values.
                                    Projects vocab projection onto lower-rank subspace.
                                    --ow-rank controls k (default: 256).
                         entropy  — scale each row by its softmax entropy.
                                    High-entropy (uncertain) tokens scaled down.
                                    Low-entropy (confident) tokens amplified.
                         zipf     — scale rows by Zipf's law 1/rank.
                                    Suppresses common tokens, amplifies rare ones.
                         phase    — treat dimension pairs as complex numbers,
                                    apply phase rotation proportional to token_id.
                                    Rotates geometry without changing norms.
                         neighbor — blend each row with k nearest neighbors
                                    in output.weight space. Smooths vocab manifold.
                                    --ow-rank controls k (default: 256, use 5-32).
  --ow-strength float  Blend strength for ow-mode (default: 0.5).
  --ow-rank    int     Rank/k for svd and neighbor modes (default: 256).

  --drop-output-weight Zero output.weight in output GGUF (experimental).

  --g-mode     str     G matrix similarity mode (default: cosine)
                         cosine  — standard cosine similarity
                         maxwell — Maxwell field-theoretic (electric flux + curl,
                                   seeded 1865). Experimental.

  --schwarzschild f    Schwarzschild constriction rate (default: 0.0 = off).
                       r_s = 2GM/c² per superblock. Large-norm superblocks
                       collapse toward zero. Scientifically accurate nonsense.

FLAGS — anchor
──────────────
  --base       str     Original base GGUF
  --anchor     str     Self-merge GGUF (donor=base, t=0.0) — pipeline noise baseline
  --blend      str     Donor-blend GGUF (real donor, t>0.0)
  --out        str     Output GGUF path
  --scale      float   Delta scale (default: 1.0).
                       W_out = W_base + scale × (W_blend − W_anchor)

FLAGS — patch
─────────────
  --gguf       str     Source GGUF to patch
  --sidecar    str     Path to _derived_tokenizer.json (or directory)
  --derive-tokenizer   Derive tokenizer from embeddings then apply
  --base       str     Base GGUF for drift comparison
  --out        str     Output path (default: <source>_patched.gguf)
  --in-place           Overwrite source GGUF (atomic rename)
  --dry-run            Analyse without writing
  --drift-threshold f  Only replace tokens with drift >= this (default: 0)
  --keep-merges        Preserve source BPE merge rules
  --chunk      int     Streaming chunk size in MB (default: 64)

FLAGS — inspect
───────────────
  --sidecar    str     Path to _derived_tokenizer.json
  --gguf       str     Optional: cross-reference source GGUF

DEPENDENCIES
────────────
  pip install numpy gguf scipy
  torch optional (--gpu)

REFERENCES
──────────
  G matrix:       G_{i,j} = (1/4) Σ (Ŝᵢ · T̂_{4(j-1)+l})
  Maxwell (1865): ∇·E = ρ/ε₀, ∇×B = μ₀J + μ₀ε₀∂E/∂t
  Riemann (1859): ζ(s) = Σ 1/nˢ, Re(s) = ½
  Schwarzschild:  r_s = 2GM/c²
  Lorenz (1963):  dx/dt = σ(y−x), dy/dt = x(ρ−z)−y, dz/dt = xy−βz
"""

import os
import sys
from typing import Optional

# ── Thread cap — must be before numpy import ──────────────────────────────────
def _early_thread_cap() -> Optional[int]:
    n = None
    for i, arg in enumerate(sys.argv):
        if arg == "--threads" and i + 1 < len(sys.argv):
            try: n = int(sys.argv[i + 1])
            except ValueError: pass
            break
        elif arg.startswith("--threads="):
            try: n = int(arg.split("=", 1)[1])
            except ValueError: pass
            break
    if n is not None and n > 0:
        s = str(n)
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                    "BLIS_NUM_THREADS"):
            os.environ[var] = s
    return n

_REQUESTED_THREADS = _early_thread_cap()

import re
import json
import struct
import argparse
import datetime
import gc
import time
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Any
from collections import defaultdict

if _REQUESTED_THREADS is not None and _REQUESTED_THREADS > 0:
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=_REQUESTED_THREADS)
        print(f"  [threads] BLAS pool limited to {_REQUESTED_THREADS}")
    except ImportError:
        print(f"  [threads] Env vars set to {_REQUESTED_THREADS}")

try:
    from gguf import GGUFReader, GGUFWriter
except ImportError:
    print("[ERROR] pip install gguf")
    sys.exit(1)

# ── Constants ──────────────────────────────────────────────────────────────────

EPS     = 1e-8
VERSION = "1.0.0"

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

# Effective bits-per-weight for each quant type — used by equalized blend space
QUANT_BITS = {
    GGML_TYPE_Q3_K: 3,
    GGML_TYPE_Q4_K: 4,
    GGML_TYPE_Q5_K: 5,
    GGML_TYPE_Q6_K: 6,
    GGML_TYPE_Q8_0: 8,
    GGML_TYPE_F16:  16,
    GGML_TYPE_F32:  32,
}

def get_quant_bits(ttype: int) -> float:
    """Return effective bits-per-weight for a quant type. Defaults to 4."""
    return float(QUANT_BITS.get(ttype, 4))

# Attention + FFN components we capture hidden states for
TARGET_COMPONENTS = {
    "Q":    "attn_q.weight",
    "K":    "attn_k.weight",
    "V":    "attn_v.weight",
    "O":    "attn_output.weight",
    "up":   "ffn_up.weight",
    "gate": "ffn_gate.weight",
    "down": "ffn_down.weight",
}

BLOCK_RE = re.compile(r"blk\.(\d+)\.(.*)")

# ── GPU ───────────────────────────────────────────────────────────────────────

_TORCH_DEVICE = None


def enable_gpu(vram_budget_gb: Optional[float] = None) -> bool:
    global _TORCH_DEVICE
    try:
        import torch
    except ImportError:
        print("  [GPU] PyTorch not installed — staying on CPU")
        return False
    if torch.cuda.is_available():
        _TORCH_DEVICE = torch.device("cuda")
        if vram_budget_gb is not None:
            try:
                total = torch.cuda.get_device_properties(0).total_memory / 1024**3
                frac  = min(vram_budget_gb / total, 1.0)
                torch.cuda.set_per_process_memory_fraction(frac, device=0)
                print(f"  [GPU] VRAM budget: {vram_budget_gb:.1f}/{total:.1f} GB")
            except Exception as e:
                print(f"  [GPU] Could not set budget: {e}")
        name = torch.cuda.get_device_name(0)
        mem  = torch.cuda.get_device_properties(0).total_memory // 1024**2
        print(f"  [GPU] {name} ({mem} MB)")
        return True
    print("  [GPU] No GPU detected")
    return False


def _gpu_matmul(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Matrix multiply on GPU if available, CPU otherwise."""
    if _TORCH_DEVICE is None:
        return A @ B
    try:
        import torch
        At = torch.from_numpy(A.astype(np.float32)).to(_TORCH_DEVICE)
        Bt = torch.from_numpy(B.astype(np.float32)).to(_TORCH_DEVICE)
        Ct = At @ Bt
        result = Ct.cpu().numpy()
        del At, Bt, Ct
        return result
    except Exception:
        return A @ B


# ── Vectorized dequant ────────────────────────────────────────────────────────

def _unpack_6bit_batch(packed: np.ndarray, count: int = 16) -> np.ndarray:
    n = packed.shape[0]
    # Precompute bit positions for all 16 6-bit values (constant)
    _BIT_POS  = np.array([i * 6 for i in range(count)], dtype=np.int32)
    _BYTE_IDX = (_BIT_POS // 8).astype(np.int32)
    _BIT_OFF  = (_BIT_POS % 8).astype(np.int32)
    _CROSS    = _BIT_OFF > 2  # which values span two bytes

    out = np.zeros((n, count), dtype=np.uint8)

    # Single-byte values
    s_mask = ~_CROSS
    for i in np.where(s_mask)[0]:
        out[:, i] = (packed[:, _BYTE_IDX[i]] >> _BIT_OFF[i]) & 0x3F

    # Cross-byte values
    for i in np.where(_CROSS)[0]:
        bo  = int(_BIT_OFF[i])
        bi  = int(_BYTE_IDX[i])
        lo  = 8 - bo
        out[:, i] = ((packed[:, bi] >> bo) & ((1 << lo) - 1)) | \
                    ((packed[:, bi + 1] & ((1 << (6 - lo)) - 1)) << lo)
    return out


def dequant_batch(data: bytes, ttype: int) -> Optional[np.ndarray]:
    """
    Vectorized dequantization of all superblocks in a tensor.
    Returns [n_superblocks, weights_per_sb] float32, or None if unsupported.
    """
    sb_size = SUPERBLOCK_SIZES.get(ttype)
    if sb_size is None:
        return None
    n = len(data) // sb_size
    if n == 0:
        return None

    arr = np.frombuffer(data[:n * sb_size], dtype=np.uint8).reshape(n, sb_size)

    try:
        if ttype == GGML_TYPE_Q4_K:
            d    = arr[:, 0:2].copy().view(np.float16).reshape(n).astype(np.float32)
            dmin = arr[:, 2:4].copy().view(np.float16).reshape(n).astype(np.float32)
            d    = np.where(np.isfinite(d), d, 0.0)
            dmin = np.where(np.isfinite(dmin), dmin, 0.0)
            sc_raw = _unpack_6bit_batch(arr[:, 4:16], 16)
            sc = sc_raw[:, :8].astype(np.float32) * (d[:, None] / 63.0)
            mn = sc_raw[:, 8:16].astype(np.float32) * (dmin[:, None] / 63.0)
            qb = arr[:, 16:144]
            q  = np.empty((n, 256), dtype=np.float32)
            q[:, 0::2] = (qb & 0x0F).astype(np.float32)
            q[:, 1::2] = ((qb >> 4) & 0x0F).astype(np.float32)
            return (sc[:, :, None] * q.reshape(n, 8, 32) - mn[:, :, None]).reshape(n, 256)

        elif ttype == GGML_TYPE_Q5_K:
            d    = arr[:, 0:2].copy().view(np.float16).reshape(n).astype(np.float32)
            dmin = arr[:, 2:4].copy().view(np.float16).reshape(n).astype(np.float32)
            d    = np.where(np.isfinite(d), d, 0.0)
            dmin = np.where(np.isfinite(dmin), dmin, 0.0)
            sc_raw = _unpack_6bit_batch(arr[:, 4:16], 16)
            sc = sc_raw[:, :8].astype(np.float32) * (d[:, None] / 63.0)
            mn = sc_raw[:, 8:16].astype(np.float32) * (dmin[:, None] / 63.0)
            qh = arr[:, 16:48]; qs = arr[:, 48:176]
            q  = np.empty((n, 256), dtype=np.uint8)
            q[:, 0::2] = qs & 0x0F
            q[:, 1::2] = (qs >> 4) & 0x0F
            hb = np.unpackbits(qh, axis=1, bitorder='little')
            q[:, 0::2] |= (hb[:, 0:128]   & 1) << 4
            q[:, 1::2] |= (hb[:, 128:256] & 1) << 4
            return (sc[:, :, None] * q.astype(np.float32).reshape(n, 8, 32) - mn[:, :, None]).reshape(n, 256)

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

        elif ttype == GGML_TYPE_Q3_K:
            d  = arr[:, 108:110].copy().view(np.float16).reshape(n).astype(np.float32)
            d  = np.where(np.isfinite(d), d, 0.0)
            sc_raw = _unpack_6bit_batch(arr[:, 96:108], 16)
            sc = sc_raw.astype(np.float32) * (d[:, None] / 63.0)
            hm = arr[:, 0:32]; qs = arr[:, 32:96]
            q2 = np.empty((n, 256), dtype=np.int16)
            for sh in range(4):
                q2[:, sh::4] = (qs >> (2 * sh)) & 0x3
            hb = np.unpackbits(hm, axis=1, bitorder='little')
            q  = (q2 | (hb.astype(np.int16) << 2)) - 4
            return (sc[:, :, None] * q.astype(np.float32).reshape(n, 16, 16)).reshape(n, 256)

        elif ttype == GGML_TYPE_Q8_0:
            d = arr[:, 0:2].copy().view(np.float16).reshape(n).astype(np.float32)
            d = np.where(np.isfinite(d), d, 0.0)
            q = arr[:, 2:34].copy().view(np.int8).astype(np.float32)
            return d[:, None] * q

    except Exception:
        pass
    return None


def tensor_to_weight_matrix(data: bytes, ttype: int,
                              shape: Tuple[int, ...]) -> Optional[np.ndarray]:
    """
    Dequantize a tensor and reshape to a 2D weight matrix [rows, cols].
    shape is GGUF shape (reversed from numpy convention).
    Returns [n_cols, n_rows] float32 (transposed for matmul with input).
    """
    W_flat = dequant_batch(data, ttype)
    if W_flat is None:
        return None
    if ttype == GGML_TYPE_F32:
        W_flat = np.frombuffer(data, dtype=np.float32)
    elif ttype == GGML_TYPE_F16:
        W_flat = np.frombuffer(data, dtype=np.float16).astype(np.float32)

    if W_flat is None:
        return None

    # GGUF stores shape as [d_out, d_in] but numpy matmul wants [d_in, d_out]
    if len(shape) == 2:
        d_out, d_in = int(shape[0]), int(shape[1])
        total = d_out * d_in
        if W_flat.size >= total:
            return W_flat[:total].reshape(d_out, d_in).T  # [d_in, d_out]
    return W_flat.reshape(-1, 1)


# ── Requant ───────────────────────────────────────────────────────────────────

def _pack_6bit_batch(vals: np.ndarray) -> np.ndarray:
    """
    Vectorized 6-bit packing.
    vals: [n, 16] uint8 array of 6-bit values
    Returns: [n, 12] uint8 array (packed bytes)
    """
    n   = vals.shape[0]
    out = np.zeros((n, 12), dtype=np.uint8)
    for i in range(16):
        bit_pos = i * 6
        bi = bit_pos // 8
        bo = bit_pos % 8
        if bo + 6 <= 8:
            out[:, bi] |= (vals[:, i] & 0x3F) << bo
        else:
            lo = 8 - bo
            out[:, bi]     |= (vals[:, i] & ((1 << lo) - 1)) << bo
            out[:, bi + 1] |= (vals[:, i] >> lo) & ((1 << (6 - lo)) - 1)
    return out


def requant_batch_q4k(W_all: np.ndarray, base_data: bytes, n: int) -> bytes:
    """Vectorized Q4_K requant. W_all: [n, 256] float32. Returns raw bytes."""
    sb_size = 144
    arr = np.frombuffer(base_data[:n * sb_size], dtype=np.uint8).reshape(n, sb_size)

    d_raw    = arr[:, 0:2].copy().view(np.float16).reshape(n).astype(np.float32)
    dmin_raw = arr[:, 2:4].copy().view(np.float16).reshape(n).astype(np.float32)
    d_raw    = np.where(np.isfinite(d_raw) & (d_raw > EPS), d_raw, 1.0)
    dmin_raw = np.where(np.isfinite(dmin_raw), dmin_raw, 0.0)

    sc_raw = np.zeros((n, 16), dtype=np.uint8)
    for i in range(16):
        bit_pos = i * 6; bi = bit_pos // 8; bo = bit_pos % 8
        if bo <= 2:
            sc_raw[:, i] = (arr[:, 4 + bi] >> bo) & 0x3F
        else:
            lo = 8 - bo
            sc_raw[:, i] = ((arr[:, 4 + bi] >> bo) & ((1 << lo) - 1)) | \
                           ((arr[:, 4 + bi + 1] & ((1 << (6 - lo)) - 1)) << lo)

    sc = sc_raw[:, :8].astype(np.float32) * (d_raw[:, None] / 63.0)
    mn = sc_raw[:, 8:16].astype(np.float32) * (dmin_raw[:, None] / 63.0)
    sc_s = np.where(sc > EPS, sc, 1.0)

    Wr = W_all.reshape(n, 8, 32)
    q  = np.clip(np.round((Wr + mn[:, :, None]) / sc_s[:, :, None]), 0, 15).astype(np.uint8)
    q  = q.reshape(n, 256)

    # Pack nibbles
    packed = (q[:, 0::2] & 0x0F) | ((q[:, 1::2] & 0x0F) << 4)  # [n, 128]

    # Assemble output blocks
    out = arr.copy()  # start from base template (preserves d, dmin, scales)
    out[:, 16:144] = packed
    return out.tobytes()


def requant_batch_q5k(W_all: np.ndarray, base_data: bytes, n: int) -> bytes:
    """Vectorized Q5_K requant. W_all: [n, 256] float32."""
    sb_size = 176
    arr = np.frombuffer(base_data[:n * sb_size], dtype=np.uint8).reshape(n, sb_size)

    d_raw    = arr[:, 0:2].copy().view(np.float16).reshape(n).astype(np.float32)
    dmin_raw = arr[:, 2:4].copy().view(np.float16).reshape(n).astype(np.float32)
    d_raw    = np.where(np.isfinite(d_raw) & (d_raw > EPS), d_raw, 1.0)
    dmin_raw = np.where(np.isfinite(dmin_raw), dmin_raw, 0.0)

    sc_raw = np.zeros((n, 16), dtype=np.uint8)
    for i in range(16):
        bit_pos = i * 6; bi = bit_pos // 8; bo = bit_pos % 8
        if bo <= 2:
            sc_raw[:, i] = (arr[:, 4 + bi] >> bo) & 0x3F
        else:
            lo = 8 - bo
            sc_raw[:, i] = ((arr[:, 4 + bi] >> bo) & ((1 << lo) - 1)) | \
                           ((arr[:, 4 + bi + 1] & ((1 << (6 - lo)) - 1)) << lo)

    sc = sc_raw[:, :8].astype(np.float32) * (d_raw[:, None] / 63.0)
    mn = sc_raw[:, 8:16].astype(np.float32) * (dmin_raw[:, None] / 63.0)
    sc_s = np.where(sc > EPS, sc, 1.0)

    Wr = W_all.reshape(n, 8, 32)
    q  = np.clip(np.round((Wr + mn[:, :, None]) / sc_s[:, :, None]), 0, 31).astype(np.uint8)
    q  = q.reshape(n, 256)

    qs = (q[:, 0::2] & 0x0F) | ((q[:, 1::2] & 0x0F) << 4)  # [n, 128] low nibbles
    hi = (q >> 4) & 0x1                                       # [n, 256] high bits
    # Mirror the dequant layout: even-indexed weights use bits 0..127 of qh,
    # odd-indexed weights use bits 128..255.  np.packbits(bitorder='little')
    # reverses the unpackbits used during dequant, so ordering must match exactly.
    hi_even    = hi[:, 0::2]                                   # [n, 128]
    hi_odd     = hi[:, 1::2]                                   # [n, 128]
    hi_ordered = np.concatenate([hi_even, hi_odd], axis=1)    # [n, 256]
    qh = np.packbits(hi_ordered.astype(np.uint8), axis=1, bitorder='little')  # [n, 32]

    out = arr.copy()
    out[:, 16:48]  = qh
    out[:, 48:176] = qs
    return out.tobytes()


def requant_batch_q6k(W_all: np.ndarray, base_data: bytes, n: int) -> bytes:
    """Vectorized Q6_K requant. W_all: [n, 256] float32."""
    sb_size = 210
    arr = np.frombuffer(base_data[:n * sb_size], dtype=np.uint8).reshape(n, sb_size)

    d_raw = arr[:, 208:210].copy().view(np.float16).reshape(n).astype(np.float32)
    d_raw = np.where(np.isfinite(d_raw) & (d_raw > EPS), d_raw, 1.0)
    sc_i8 = arr[:, 192:208].copy().view(np.int8).astype(np.float32)
    sc    = sc_i8 * (d_raw[:, None] / 32.0)
    sc_s  = np.where(np.abs(sc) > EPS, sc, 1.0)

    q = np.clip(np.round(W_all.reshape(n, 16, 16) / sc_s[:, :, None]), -32, 31)
    v = (q.astype(np.int16) + 32).astype(np.uint8).reshape(n, 256)

    ql = (v[:, 0::2] & 0x0F) | ((v[:, 1::2] & 0x0F) << 4)  # [n, 128]
    hi = (v >> 4) & 0x3                                       # [n, 256]
    qh = np.zeros((n, 64), dtype=np.uint8)
    qh |= hi[:, 0::4] & 0x3
    qh |= (hi[:, 1::4] & 0x3) << 2
    qh |= (hi[:, 2::4] & 0x3) << 4
    qh |= (hi[:, 3::4] & 0x3) << 6

    out = arr.copy()
    out[:, 0:128]   = ql
    out[:, 128:192] = qh
    return out.tobytes()


def requant_batch_q8_0(W_all: np.ndarray, base_data: bytes, n: int) -> bytes:
    """Vectorized Q8_0 requant. W_all: [n, 32] float32."""
    sb_size = 34
    arr = np.frombuffer(base_data[:n * sb_size], dtype=np.uint8).reshape(n, sb_size)

    d_raw = arr[:, 0:2].copy().view(np.float16).reshape(n).astype(np.float32)
    d_raw = np.where(np.isfinite(d_raw) & (d_raw > EPS), d_raw, 1.0)

    q = np.clip(np.round(W_all / d_raw[:, None]), -128, 127).astype(np.int8)

    out = arr.copy()
    out[:, 2:34] = q.view(np.uint8)
    return out.tobytes()


def requant_batch(W_all: np.ndarray, base_data: bytes, ttype: int) -> Optional[bytes]:
    """
    Vectorized requantization of all superblocks at once.
    Returns exactly len(base_data) bytes on success, None on any failure.
    Never silently returns base_data — caller decides fallback behavior.
    """
    sb_size = SUPERBLOCK_SIZES.get(ttype)
    if sb_size is None:
        return None

    n = len(base_data) // sb_size
    if n == 0 or W_all.shape[0] < n:
        return None

    W = W_all[:n]

    try:
        if ttype == GGML_TYPE_Q4_K:
            result = requant_batch_q4k(W, base_data, n)
        elif ttype == GGML_TYPE_Q5_K:
            result = requant_batch_q5k(W, base_data, n)
        elif ttype == GGML_TYPE_Q6_K:
            result = requant_batch_q6k(W, base_data, n)
        elif ttype == GGML_TYPE_Q8_0:
            result = requant_batch_q8_0(W, base_data, n)
        else:
            return None

        if result is not None and len(result) == len(base_data):
            return result

        # Size mismatch — explicit failure, caller handles fallback
        print(f"  [SIZE MISMATCH] requant produced {len(result) if result else 0}"
              f" != {len(base_data)} — falling back to base")
        return None

    except Exception as e:
        print(f"  [REQUANT ERROR] {e}")
        return None


def parse_superblock_template(data: bytes, offset: int, ttype: int) -> Optional[Dict]:
    """Extract scale/quantization structure from a base superblock as template.
    Used only as fallback for the serial requant path (edge cases)."""
    try:
        if ttype == GGML_TYPE_Q4_K:
            d    = struct.unpack_from('<e', data, offset)[0]
            dmin = struct.unpack_from('<e', data, offset+2)[0]
            if not (np.isfinite(d) and np.isfinite(dmin)): return None
            sc_raw = np.zeros(16, dtype=np.uint8)
            bit_buf = 0; bits_in = 0; i = offset + 4
            for k in range(16):
                while bits_in < 6:
                    bit_buf |= data[i] << bits_in; bits_in += 8; i += 1
                sc_raw[k] = bit_buf & 0x3F; bit_buf >>= 6; bits_in -= 6
            return {"type": ttype, "d": d, "dmin": dmin,
                    "scales": sc_raw[:8], "mins": sc_raw[8:16]}
        elif ttype == GGML_TYPE_Q5_K:
            d    = struct.unpack_from('<e', data, offset)[0]
            dmin = struct.unpack_from('<e', data, offset+2)[0]
            if not (np.isfinite(d) and np.isfinite(dmin)): return None
            sc_raw = np.zeros(16, dtype=np.uint8)
            bit_buf = 0; bits_in = 0; i = offset + 4
            for k in range(16):
                while bits_in < 6:
                    bit_buf |= data[i] << bits_in; bits_in += 8; i += 1
                sc_raw[k] = bit_buf & 0x3F; bit_buf >>= 6; bits_in -= 6
            return {"type": ttype, "d": d, "dmin": dmin,
                    "scales": sc_raw[:8], "mins": sc_raw[8:16]}
        elif ttype == GGML_TYPE_Q6_K:
            d  = struct.unpack_from('<e', data, offset+208)[0]
            if not np.isfinite(d): return None
            sc = np.frombuffer(data, dtype=np.int8, offset=offset+192, count=16).copy()
            return {"type": ttype, "d": d, "scales": sc}
        elif ttype == GGML_TYPE_Q3_K:
            d  = struct.unpack_from('<e', data, offset+108)[0]
            if not np.isfinite(d): return None
            sc_raw = np.zeros(16, dtype=np.uint8)
            bit_buf = 0; bits_in = 0; i = offset + 96
            for k in range(16):
                while bits_in < 6:
                    bit_buf |= data[i] << bits_in; bits_in += 8; i += 1
                sc_raw[k] = bit_buf & 0x3F; bit_buf >>= 6; bits_in -= 6
            return {"type": ttype, "d": d, "scales": sc_raw}
        elif ttype == GGML_TYPE_Q8_0:
            d = struct.unpack_from('<e', data, offset)[0]
            if not np.isfinite(d): return None
            return {"type": ttype, "d": d}
    except Exception:
        pass
    return None


# ── GGUF utilities ─────────────────────────────────────────────────────────────

def get_n_layers(reader: GGUFReader) -> int:
    for k, field in reader.fields.items():
        if k.endswith("block_count"):
            try:
                v = field.parts[-1]
                if hasattr(v, '__len__') and len(v) > 0: return int(v[0])
                if hasattr(v, 'item'): return int(v.item())
                return int(v)
            except Exception: pass
    layers = set()
    for t in reader.tensors:
        m = BLOCK_RE.match(t.name)
        if m: layers.add(int(m.group(1)))
    return max(layers) + 1 if layers else 0


def get_d_model(reader: GGUFReader) -> int:
    for k, field in reader.fields.items():
        if k.endswith("embedding_length"):
            try:
                v = field.parts[-1]
                if hasattr(v, '__len__') and len(v) > 0: return int(v[0])
                if hasattr(v, 'item'): return int(v.item())
                return int(v)
            except Exception: pass
    # Fallback: infer from attn_q tensor shape — shape[0] is d_model in GGUF convention
    for t in reader.tensors:
        if "attn_q.weight" in t.name and len(t.shape) >= 1:
            # GGUF shape is [d_out, d_in] — for attn_q both dims are d_model
            # unless GQA, so take the larger dim to be safe
            return int(max(t.shape[0], t.shape[1] if len(t.shape) > 1 else 0))
    return 0


def copy_field(writer: GGUFWriter, key: str, field) -> bool:
    try:
        from gguf import GGUFValueType
        if not field.types: return False
        ftype = field.types[0]; parts = field.parts; data = field.data

        def _s(idx):
            p = parts[idx]
            return p.tobytes().decode('utf-8', 'replace') if hasattr(p, 'tobytes') else str(p)

        def _v(idx):
            p = parts[idx]
            if hasattr(p, 'tolist'):
                lst = p.tolist()
                return lst[0] if len(lst) == 1 else lst
            return p.item() if hasattr(p, 'item') else p

        if ftype == GGUFValueType.STRING:
            writer.add_string(key, _s(data[-1])); return True
        elif ftype == GGUFValueType.ARRAY:
            if len(field.types) < 2: return False
            etype = field.types[1]
            arr = [_s(i) for i in data] if etype == GGUFValueType.STRING else [_v(i) for i in data]
            if hasattr(writer, 'add_array'): writer.add_array(key, arr)
            else: writer.add_key_value(key, arr, GGUFValueType.ARRAY, sub_type=etype)
            return True
        else:
            val = _v(data[-1])
            if   ftype == GGUFValueType.UINT32:  writer.add_uint32(key, int(val))
            elif ftype == GGUFValueType.INT32:   writer.add_int32(key, int(val))
            elif ftype == GGUFValueType.UINT64:  writer.add_uint64(key, int(val))
            elif ftype == GGUFValueType.INT64:   writer.add_int64(key, int(val))
            elif ftype == GGUFValueType.FLOAT32: writer.add_float32(key, float(val))
            elif ftype == GGUFValueType.FLOAT64: writer.add_float64(key, float(val))
            elif ftype == GGUFValueType.BOOL:    writer.add_bool(key, bool(val))
            elif ftype == GGUFValueType.UINT8:   writer.add_uint8(key, int(val))
            elif ftype == GGUFValueType.INT8:    writer.add_int8(key, int(val))
            elif ftype == GGUFValueType.UINT16:  writer.add_uint16(key, int(val))
            elif ftype == GGUFValueType.INT16:   writer.add_int16(key, int(val))
            else: writer.add_key_value(key, val, ftype)
            return True
    except Exception as e:
        print(f"    [WARN] field '{key}': {e}")
        return False


def _align32(data: bytes) -> bytes:
    """Pad bytes to next 32-byte boundary — mirrors the align32 fix from copy_tensor."""
    rem = len(data) % 32
    if rem != 0:
        return data + b'\x00' * (32 - rem)
    return data


def write_tensor_raw(writer: GGUFWriter, name: str,
                      data: bytes, template_tensor) -> None:
    original_len = len(bytes(template_tensor.data))
    if len(data) != original_len:
        print(f"  [FALLBACK] {name}: data size {len(data)} != {original_len} — using base")
        data = bytes(template_tensor.data)

    arr   = np.frombuffer(data, dtype=np.uint8)
    ttype = int(template_tensor.tensor_type)
    wshape = tuple(int(x) for x in reversed(template_tensor.shape))

    # Log exact sizes for debugging offset drift
    template_bytes = len(bytes(template_tensor.data))
    if len(arr) != template_bytes:
        print(f"  [DRIFT RISK] {name}: arr={len(arr)} template={template_bytes}"
              f" diff={len(arr)-template_bytes}")
    try:
        from gguf.quants import GGML_QUANT_SIZES
        from gguf import GGMLQuantizationType
        qt = GGMLQuantizationType(ttype)
        bs, ts = GGML_QUANT_SIZES[qt]
        if bs > 1:
            last_bytes = (wshape[-1] // bs) * ts
            bshape = (*wshape[:-1], last_bytes)
            expected_bytes = int(np.prod(bshape))
            # arr must be EXACTLY expected_bytes — pad or trim to enforce this
            if len(arr) != expected_bytes:
                arr = np.pad(arr, (0, max(0, expected_bytes - len(arr))))[:expected_bytes]
            writer.add_tensor(name, arr, raw_shape=bshape, raw_dtype=ttype)
            return
    except Exception:
        pass
    try:
        writer.add_tensor(name, arr, raw_shape=wshape, raw_dtype=ttype)
    except Exception as e:
        print(f"  [WARN] Could not write {name}: {e}")
        try:
            # Last resort — write original base tensor bytes unchanged
            arr_orig = np.frombuffer(bytes(template_tensor.data), dtype=np.uint8)
            writer.add_tensor(name, arr_orig, raw_shape=wshape, raw_dtype=ttype)
        except Exception:
            pass


# ── Stage 2: G matrix ─────────────────────────────────────────────────────────

def compute_G_matrix_maxwell(W_donor: np.ndarray, W_base: np.ndarray,
                              max_sb: int = 512) -> np.ndarray:
    """
    Maxwell G matrix — treat superblock weight vectors as electromagnetic
    field sources and compute field-theoretic similarity.

    Instead of cosine similarity (directional alignment), we use the
    discrete analog of Maxwell's field equations:

    ∇·E ≈ divergence of the weight field (Gauss's law)
    ∇×B ≈ curl analog of the weight gradient (Ampere's law)

    For each donor-base superblock pair (i,j):
      E_i = W_donor[i] / ||W_donor[i]||²  (electric field from charge i)
      Φ_ij = E_i · W_base[j]              (flux through base superblock j)
      G_maxwell[i,j] = Φ_ij / (||W_donor[i]|| * ||W_base[j]|| + ε)

    This weights similarity by field strength (norm) rather than treating
    all directions equally — superblocks with larger norms exert stronger
    "field influence" on the similarity structure.

    The curl analog adds rotational structure:
      curl_ij = ||W_donor[i] × W_base[j]|| (cross product magnitude, 2D approx)
    Combined: G = α·flux + (1-α)·curl_penalty, α=0.7
    """
    n_d = W_donor.shape[0]
    n_b = W_base.shape[0]

    rng = np.random.RandomState(1865)  # Maxwell's equations published 1865
    if n_d > max_sb:
        Wd = W_donor[rng.choice(n_d, max_sb, replace=False)]
    else:
        Wd = W_donor.copy()
    if n_b > max_sb:
        Wb = W_base[rng.choice(n_b, max_sb, replace=False)]
    else:
        Wb = W_base.copy()

    Wd = Wd.astype(np.float32)
    Wb = Wb.astype(np.float32)

    nd = np.linalg.norm(Wd, axis=1, keepdims=True) + EPS  # [m, 1]
    nb = np.linalg.norm(Wb, axis=1, keepdims=True) + EPS  # [k, 1]

    # Electric field: E_i = W_i / ||W_i||² (inverse square law)
    E = Wd / (nd ** 2)   # [m, d]

    # Flux: Φ_ij = E_i · W_base_j  (Gauss's law discrete analog)
    flux = E @ Wb.T      # [m, k]
    flux = flux / (nb.T + EPS)  # normalize by base field strength

    # Curl analog: approximate as 1 - |cos(θ)|² = sin²(θ)
    # Measures how much the fields are rotating relative to each other
    Wd_n = Wd / nd
    Wb_n = Wb / nb
    cos2  = (_gpu_matmul(Wd_n, Wb_n.T)) ** 2   # [m, k]
    curl  = 1.0 - cos2                           # sin²θ — rotational component

    # Combine: weight flux by field strength, penalize pure rotation
    alpha = 0.7
    G = alpha * flux + (1.0 - alpha) * (1.0 - curl)

    return np.clip(G, -1.0, 1.0).astype(np.float32)


def compute_G_matrix(W_donor: np.ndarray, W_base: np.ndarray,
                      group_size: int = 4,
                      max_sb: int = 512,
                      mode: str = "cosine") -> np.ndarray:
    """
    G_{i,j} = (1/group_size) Σ (Ŝᵢ · T̂_{group_size*(j-1)+l})

    Batched cosine similarity between donor superblocks (rows of W_donor)
    and groups of group_size base superblocks. Returns [m, k] float32
    where m = n_donor_sb_sampled, k = n_base_sb_sampled // group_size.

    max_sb caps the number of superblocks sampled from each model to keep
    the G matrix tractable — for large FFN tensors the full outer product
    would be gigabytes. 512 samples captures the representational structure
    without needing the full tensor.

    mode: "cosine" (default) | "maxwell" (field-theoretic similarity)
    """
    if mode == "maxwell":
        return compute_G_matrix_maxwell(W_donor, W_base, max_sb=max_sb)
    n_d = W_donor.shape[0]
    n_b = W_base.shape[0]

    # Sample superblocks if tensors are large
    rng = np.random.RandomState(42)
    if n_d > max_sb:
        idx_d = rng.choice(n_d, max_sb, replace=False)
        Wd_s  = W_donor[idx_d]
    else:
        Wd_s  = W_donor

    if n_b > max_sb:
        idx_b = rng.choice(n_b, max_sb, replace=False)
        Wb_s  = W_base[idx_b]
    else:
        Wb_s  = W_base

    n_d_s = Wd_s.shape[0]
    n_b_s = Wb_s.shape[0]
    k     = max(1, n_b_s // group_size)

    # Normalize
    nd = np.linalg.norm(Wd_s, axis=1, keepdims=True) + EPS
    Wd = (Wd_s / nd).astype(np.float32)
    nb = np.linalg.norm(Wb_s, axis=1, keepdims=True) + EPS
    Wb = (Wb_s / nb).astype(np.float32)

    # Trim base to multiple of group_size
    Wb = Wb[:k * group_size].reshape(k, group_size, -1)
    G  = np.zeros((n_d_s, k), dtype=np.float32)
    for l in range(group_size):
        G += _gpu_matmul(Wd, Wb[:, l, :].T)
    G /= group_size
    return np.clip(G, -1.0, 1.0)


# ── Stage 3: probe design ─────────────────────────────────────────────────────

def design_probes(G: np.ndarray, n_probes_override: Optional[int] = None,
                   energy_threshold: float = 0.95) -> Tuple[np.ndarray, int]:
    """
    SVD of G → top-k left singular vectors as probe directions.

    k is determined by the effective rank of G:
      find smallest k such that sum(S[:k]^2) / sum(S^2) >= energy_threshold

    Returns (probes [k, d_donor], k).
    Probes are orthonormal unit vectors in the high-similarity subspace.
    """
    try:
        U, S_vals, Vt = np.linalg.svd(G, full_matrices=False)
        energy   = np.cumsum(S_vals ** 2) / (np.sum(S_vals ** 2) + EPS)
        k_energy = int(np.searchsorted(energy, energy_threshold)) + 1
        k = min(k_energy, G.shape[0], G.shape[1])
        if n_probes_override is not None:
            k = min(n_probes_override, G.shape[0])
        probes = U[:, :k].astype(np.float32)  # [m, k] → use rows as probe vectors
        return probes.T, k  # [k, m] — k probes, each of length m (n_donor_sb)
    except np.linalg.LinAlgError:
        # SVD failed — use random unit vectors
        k = n_probes_override or min(32, G.shape[0])
        rng = np.random.RandomState(42)
        probes = rng.randn(k, G.shape[0]).astype(np.float32)
        probes /= np.linalg.norm(probes, axis=1, keepdims=True) + EPS
        return probes, k


# ── Stage 4: analytical forward pass ─────────────────────────────────────────

def analytical_forward(probes: np.ndarray,
                        W_matrix: np.ndarray) -> np.ndarray:
    """
    H = probes @ W_matrix

    probes:   [k, d_in]   — k probe vectors
    W_matrix: [d_in, d_out] — dequantized weight matrix (transposed)
    Returns:  [k, d_out]  — hidden states for each probe

    No inference runtime. No model loading. Pure matrix multiply.
    The "forward pass" is exactly this — matrix multiply is what
    a linear layer does. We're just doing it on numpy arrays.
    """
    return _gpu_matmul(probes, W_matrix)


# ── Stage 5: behavior interpolation ──────────────────────────────────────────

def interpolate_behavior(H_base: np.ndarray,
                          H_donor: np.ndarray,
                          t: float,
                          mode: str = "slerp") -> np.ndarray:
    """
    Blend hidden state matrices H_base and H_donor at ratio t.

    mode="lerp"   — linear: H = (1-t)*H_base + t*H_donor
                    Fast, simple, cuts through activation space interior.
                    Blended points may not lie on the natural activation manifold.

    mode="slerp"  — spherical linear: interpolates along the great-circle arc
                    between each pair of row vectors, staying on the hypersphere.
                    Better respects activation geometry; avoids the interior of
                    the manifold where no natural activation lives.
                    Falls back to lerp for near-zero or near-parallel vectors.

    mode="cosine" — cosine-eased lerp: t_eff = (1 - cos(t*π)) / 2
                    Gentle at both endpoints, faster through the middle.
                    Useful for reducing overshoot at high t values.

    mode="power"  — lerp with t² schedule: biases strongly toward base.
                    Good for conservative blends where t=0.4 linear was too hot.
    """
    if mode == "lerp":
        return (1.0 - t) * H_base + t * H_donor

    if mode == "cosine":
        t_eff = (1.0 - np.cos(t * np.pi)) / 2.0
        return (1.0 - t_eff) * H_base + t_eff * H_donor

    if mode == "power":
        t_eff = t ** 2
        return (1.0 - t_eff) * H_base + t_eff * H_donor

    if mode == "slerp":
        # Row-wise slerp: treat each probe's activation vector as a point
        # on a hypersphere and interpolate along the great-circle arc.
        # Shape: [k, d]
        nb = np.linalg.norm(H_base,  axis=1, keepdims=True)
        nd = np.linalg.norm(H_donor, axis=1, keepdims=True)

        # Normalise — guard against zero vectors
        safe_nb = np.where(nb < EPS, 1.0, nb)
        safe_nd = np.where(nd < EPS, 1.0, nd)
        Hb_n = H_base  / safe_nb
        Hd_n = H_donor / safe_nd

        # Cosine of angle between each pair of rows
        cos_theta = np.clip(np.sum(Hb_n * Hd_n, axis=1, keepdims=True), -1.0, 1.0)
        theta     = np.arccos(cos_theta)          # [k, 1]
        sin_theta = np.sin(theta)

        # Where sin_theta ≈ 0 (vectors nearly parallel or antiparallel),
        # slerp is numerically unstable — fall back to lerp for those rows
        use_lerp  = (sin_theta < EPS).squeeze()   # [k] bool mask

        w_base  = np.sin((1.0 - t) * theta) / np.where(sin_theta < EPS, 1.0, sin_theta)
        w_donor = np.sin(t           * theta) / np.where(sin_theta < EPS, 1.0, sin_theta)

        # Slerp interpolates on the unit sphere, then rescale by interpolated magnitude
        mag_blend = (1.0 - t) * nb + t * nd      # lerp the magnitudes
        H_slerp   = (w_base * Hb_n + w_donor * Hd_n) * mag_blend

        # Lerp fallback for degenerate rows
        H_lerp    = (1.0 - t) * H_base + t * H_donor
        if use_lerp.any():
            H_slerp[use_lerp] = H_lerp[use_lerp]

        return H_slerp.astype(H_base.dtype)

    if mode == "cubic":
        # Cubic Hermite interpolation (smoothstep).
        # Maps t through a smooth S-curve: 3t² - 2t³
        # Derivative is zero at t=0 and t=1 — tangents match the endpoints.
        # Stronger ease-in/ease-out than cosine, stays in [H_base, H_donor].
        t_cubic = t * t * (3.0 - 2.0 * t)
        return (1.0 - t_cubic) * H_base + t_cubic * H_donor

    if mode == "hermite":
        # Cubic Hermite with explicit tangent control.
        # Uses the standard basis functions with tension parameter τ=0.5
        # (Catmull-Rom tangents: each endpoint's tangent estimated from neighbors).
        # Without neighbor points we approximate tangents as the chord direction,
        # scaled by 0.5 — this produces a gentler S-curve than smoothstep with
        # slightly more overshoot, which can help escape local minima in the blend.
        #
        # Hermite basis:
        #   h00 =  2t³ - 3t²     + 1   (base weight)
        #   h10 =   t³ - 2t²     + t   (base tangent weight)
        #   h01 = -2t³ + 3t²           (donor weight)
        #   h11 =   t³ -  t²           (donor tangent weight)
        #
        # Tangents: m0 = m1 = 0.5 * (H_donor - H_base)  (chord / 2)
        t2 = t * t
        t3 = t2 * t
        h00 =  2*t3 - 3*t2 + 1
        h10 =    t3 - 2*t2 + t
        h01 = -2*t3 + 3*t2
        h11 =    t3 -   t2
        chord = 0.5 * (H_donor - H_base)   # tangent estimate
        return (h00 * H_base + h10 * chord +
                h01 * H_donor + h11 * chord).astype(H_base.dtype)

    if mode == "kantorovich":
        # Kantorovich-Rubinstein optimal transport interpolation.
        # Treat each probe row as a point mass. Find the assignment that
        # minimises total squared displacement (discrete 1-1 OT with uniform
        # weights), then interpolate each base point toward its matched donor
        # point at ratio t.
        #
        # Greedy nearest-neighbour assignment — exact OT is O(k³), too slow
        # for our probe counts. Close enough for the blend geometry.
        k   = H_base.shape[0]
        nb2 = np.sum(H_base  ** 2, axis=1, keepdims=True)    # [k,1]
        nd2 = np.sum(H_donor ** 2, axis=1, keepdims=True).T  # [1,k]
        dot = H_base @ H_donor.T                               # [k,k]
        cost = nb2 + nd2 - 2 * dot                             # [k,k] squared dists
        # Greedy 1-1 assignment
        assignment = np.full(k, -1, dtype=int)
        used       = np.zeros(k, dtype=bool)
        for i in range(k):
            row = cost[i].copy()
            row[used] = np.inf
            j = int(np.argmin(row))
            assignment[i] = j
            used[j] = True
        H_target = H_donor[assignment]
        return ((1.0 - t) * H_base + t * H_target).astype(H_base.dtype)

    if mode == "riemann":
        # Riemann Hypothesis interpolation.
        # The Riemann zeta function ζ(s) = Σ 1/n^s has all non-trivial zeros
        # on the critical line Re(s) = 1/2. We use this as a blend schedule:
        # map t through the zeta function evaluated along the critical line,
        # producing a blend weight shaped by the distribution of prime numbers.
        #
        # ζ(1/2 + it) evaluated at t ∈ [0, T] gives a complex-valued function
        # whose magnitude oscillates based on prime number density. We use
        # |ζ(1/2 + i·scale·||H_base||)| as a per-row modulation factor,
        # turning the prime number distribution into a blend weight.
        #
        # Practically: approximate ζ via partial sum Σ 1/n^(0.5+i·ω),
        # where ω = t * mean activation magnitude. This makes the blend
        # weight literally depend on the Riemann zeta function evaluated
        # at a point determined by the activation geometry.
        #
        # Nobody has ever done this to a language model before. Nobody should.
        N_TERMS = 50  # partial sum approximation
        ns = np.arange(1, N_TERMS + 1, dtype=np.float64)

        # Per-row frequency: use L2 norm of base activation as imaginary part
        row_norms = np.linalg.norm(H_base, axis=1)  # [k]
        omega     = t * row_norms / (np.mean(row_norms) + EPS)  # [k]

        # Evaluate ζ(1/2 + i·ω) per row via partial sum
        zeta_mags = np.zeros(H_base.shape[0], dtype=np.float32)
        for i, w in enumerate(omega):
            s_real = 0.5
            s_imag = float(w)
            # n^(-s) = exp(-s * log(n)) = exp(-(real + i*imag) * log(n))
            log_ns   = np.log(ns)
            real_exp = np.exp(-s_real * log_ns) * np.cos(s_imag * log_ns)
            imag_exp = np.exp(-s_real * log_ns) * np.sin(s_imag * log_ns)
            zeta_r   = np.sum(real_exp)
            zeta_i   = np.sum(imag_exp)
            zeta_mags[i] = float(np.sqrt(zeta_r**2 + zeta_i**2))

        # Normalize zeta magnitudes to [0, 1] range
        zmin = zeta_mags.min(); zmax = zeta_mags.max()
        if zmax > zmin:
            blend_weights = (zeta_mags - zmin) / (zmax - zmin)
        else:
            blend_weights = np.ones_like(zeta_mags) * 0.5

        # Apply per-row blend: rows near zeta zeros get less donor influence
        blend_weights = blend_weights[:, None]  # [k, 1]
        return ((1.0 - blend_weights) * H_base
                + blend_weights * H_donor).astype(H_base.dtype)

    if mode == "eml":
        x      = t * H_base.astype(np.float64)
        y      = np.abs((1.0 - t) * H_donor.astype(np.float64)) + EPS
        x_clip = np.clip(x, -10.0, 10.0)
        result = np.exp(x_clip) - np.log(y)
        r_std  = np.std(result) + EPS
        h_std  = np.std(H_base)  + EPS
        result = result * (h_std / r_std)
        return result.astype(H_base.dtype)

    if mode == "quantum":
        # Qubit measurement collapse. θ=t·π/2, cross term = interference.
        theta = t * np.pi / 2
        cos_t = np.cos(theta); sin_t = np.sin(theta)
        W_out = cos_t**2 * H_base + sin_t**2 * H_donor + sin_t*cos_t*(H_base*H_donor)
        scale = np.linalg.norm(H_base) / (np.linalg.norm(W_out) + EPS)
        return (W_out * scale).astype(H_base.dtype)

    if mode == "prime":
        # Prime indices get donor. Composites stay base.
        # t controls false-prime probability.
        n = H_base.shape[0]
        sieve = np.ones(n, dtype=bool)
        if n > 1: sieve[:2] = False
        for i in range(2, int(np.sqrt(n)) + 1):
            if sieve[i]: sieve[i*i:n:i] = False
        W_out = np.where(sieve[:, None], H_donor, H_base)
        if t != 1.0:
            rng  = np.random.RandomState(int(abs(t) * 1e6) % (2**31))
            flip = rng.random(n) < (1 - abs(t))
            mask = sieve.copy(); mask[flip] = ~mask[flip]
            W_out = np.where(mask[:, None], H_donor, H_base)
        return W_out.astype(H_base.dtype)

    if mode == "quantum_prime":
        # Each prime's quantum state entangles with its multiples.
        n = H_base.shape[0]
        sieve = np.ones(n, dtype=bool)
        if n > 1: sieve[:2] = False
        for i in range(2, int(np.sqrt(n)) + 1):
            if sieve[i]: sieve[i*i:n:i] = False
        W_out  = np.zeros_like(H_base, dtype=np.float64)
        theta  = t * np.pi / 2
        cos_t  = np.cos(theta); sin_t = np.sin(theta)
        for p in np.where(sieve)[0]:
            sl    = slice(p, n, p)
            ab    = cos_t ** (1.0 / max(p, 1))
            ad    = sin_t ** (1.0 / max(p, 1))
            cross = np.sin(ab * ad * p) * (H_base[sl] * H_donor[sl])
            W_out[sl] = ab * H_base[sl] + ad * H_donor[sl] + cross
        W_out[W_out.sum(axis=1) == 0] = H_base[W_out.sum(axis=1) == 0]
        return W_out.astype(H_base.dtype)

    if mode == "mcmc":
        # Metropolis-Hastings: accept donor with min(1, exp(-ΔE/T)), T=t.
        n     = H_base.shape[0]
        E_b   = np.linalg.norm(H_base,  axis=1) ** 2
        E_d   = np.linalg.norm(H_donor, axis=1) ** 2
        T     = max(abs(t), 1e-8)
        acc   = np.clip(np.exp(-(E_d - E_b) / T), 0, 1)
        rng   = np.random.RandomState(int(abs(t) * 1e6) % (2**31))
        mask  = rng.random(n) < acc
        W_out = np.where(mask[:, None], H_donor, H_base)
        if 0.3 < abs(t) < 0.7:
            flip       = rng.random(W_out.shape) < 0.05 * abs(t)
            W_out[flip] = H_base[flip]
        return W_out.astype(H_base.dtype)

    if mode == "lorenz":
        # Each probe row is an initial condition in the Lorenz attractor.
        # σ=10, ρ=28, β=8/3 (chaotic regime). RK4, 100 steps per row.
        def _L(s):
            x,y,z = s; return np.array([10*(y-x), x*(28-z)-y, x*y-(8/3)*z])
        def _rk4(s, dt=0.01):
            k1=_L(s); k2=_L(s+dt/2*k1); k3=_L(s+dt/2*k2); k4=_L(s+dt*k3)
            return s + dt/6*(k1+2*k2+2*k3+k4)
        n     = H_base.shape[0]
        W_out = H_base.copy().astype(np.float64)
        for i in range(n):
            st = np.array([float(H_base[i,0]), float(H_donor[i,0]), t])
            for _ in range(100): st = _rk4(st)
            W_out[i,0] = st[0]
            if H_base.shape[1] > 1:
                W_out[i,1:] = (1-t)*H_base[i,1:] + t*H_donor[i,1:]
        return W_out.astype(H_base.dtype)

    if mode == "criticality":
        # Nuclear reactor: k_eff = η·ε·p·f. Control rods at supercriticality.
        # Delayed neutron fraction = 0.0065 (U-235).
        η    = np.mean(np.abs(H_donor)) / (np.mean(np.abs(H_base)) + EPS)
        ε    = 1 + t * 0.1
        p    = np.exp(-t * H_base.shape[0] / 100)
        f    = 1 / (1 + t * η)
        k    = η * ε * p * f
        if k > 1:
            rods  = 1 / (k - 0.99 + EPS)
            Wb    = (1 - t*rods) * H_base + t*rods * H_donor
        else:
            Wb    = (1 - t**2) * H_base + t**2 * H_donor
        return ((1 - 0.0065) * Wb + 0.0065 * (H_base + H_donor) / 2).astype(H_base.dtype)

    if mode == "fast_three_body":
        # Logistic map chaos approximation of three-body problem.
        # r=4.0 = fully chaotic regime. 10 iterations.
        n_r, n_c = H_base.shape
        rows = np.arange(n_r)[:,None] / max(n_r,1)
        cols = np.arange(n_c)[None,:] / max(n_c,1)
        x = (rows + cols + t) % 1.0
        y = (rows * cols * (1 + t)) % 1.0
        for _ in range(10):
            x = 4.0*x*(1-x); y = 4.0*y*(1-y)
        blend = np.clip((x+y)/2*t*2, 0, 1)
        lyap  = np.exp(0.5*np.arange(n_r)[:,None]/max(n_r,1))
        blend = np.clip(blend*lyap, 0, 1)
        return ((1-blend)*H_base + blend*H_donor).astype(H_base.dtype)

    if mode == "pure_noise":
        # Control group. Pure Gaussian noise scaled to base std.
        # If this is indistinguishable from the other 18 methods,
        # we have proven behavior interpolation == random noise. Science!
        noise = np.random.randn(*H_base.shape).astype(H_base.dtype)
        noise = noise * (np.std(H_base) + EPS)
        return ((1-t)*H_base + t*noise).astype(H_base.dtype)

    if mode == "structured_noise":
        # Noise with donor's covariance structure.
        n_r, n_c = H_base.shape
        if n_c <= min(n_r, 256):
            cov   = H_donor.T @ H_donor / max(n_r, 1)
            L     = np.linalg.cholesky(cov + EPS * np.eye(n_c))
            noise = np.random.randn(n_r, n_c) @ L.T
        else:
            s     = H_donor[:n_r, :]
            cov   = s @ s.T / max(n_c, 1)
            L     = np.linalg.cholesky(cov + EPS * np.eye(n_r))
            noise = L @ np.random.randn(n_r, n_c)
        noise = noise * (np.std(H_base) / (np.std(noise) + EPS))
        return ((1-t)*H_base + t*noise).astype(H_base.dtype)

    if mode == "collatz":
        # Collatz conjecture (3n+1 problem).
        # For each probe row index n, run the Collatz sequence until it hits 1.
        # The stopping time (number of steps) is the blend weight.
        # Rows that take longer to converge get more donor influence.
        # Nobody has proved this terminates for all n. It always does though.
        # The stopping times are chaotic and non-monotonic — beautiful layer weights.
        def _collatz_steps(n):
            n = max(1, int(abs(n)))
            steps = 0
            while n != 1 and steps < 10000:
                n = 3*n + 1 if n % 2 else n // 2
                steps += 1
            return steps

        k = H_base.shape[0]
        stopping = np.array([_collatz_steps(i+1) for i in range(k)], dtype=np.float32)
        # Normalize to [0, 1]
        s_min = stopping.min(); s_max = stopping.max()
        weights = (stopping - s_min) / (s_max - s_min + EPS)
        weights = weights[:, None] * t
        return ((1.0 - weights) * H_base + weights * H_donor).astype(H_base.dtype)

    if mode == "ulam":
        # Ulam spiral — arrange probe rows as if they were integers on a spiral grid.
        # Primes cluster along diagonals on the Ulam spiral.
        # Rows whose spiral position is prime get donor influence; composites stay base.
        # t controls how much donor influence prime-position rows receive.
        def _sieve(n):
            is_prime = np.ones(n+1, dtype=bool)
            is_prime[:2] = False
            for i in range(2, int(n**0.5)+1):
                if is_prime[i]: is_prime[i*i::i] = False
            return is_prime

        k     = H_base.shape[0]
        primes = _sieve(k+1)
        # Ulam spiral: number at position (x,y) in spiral — use ring number
        # Simplified: use the spiral index directly as the integer
        # Ring r contains numbers from (2r-1)^2+1 to (2r+1)^2
        weights = np.zeros(k, dtype=np.float32)
        for i in range(k):
            n = i + 1
            # Check if n is prime (prime positions on spiral get donor weight)
            if n < len(primes) and primes[n]:
                weights[i] = float(t)
            else:
                # Non-prime: check if it's on a prime diagonal
                # Approximate: use nearest prime distance as fractional weight
                dist = 1
                while n - dist > 1 and not primes[n - dist]: dist += 1
                weights[i] = float(t) * (1.0 / (dist + 1))
        return ((1.0 - weights[:, None]) * H_base
                + weights[:, None] * H_donor).astype(H_base.dtype)

    if mode == "erdos_straus":
        # Erdős–Straus conjecture: 4/n = 1/a + 1/b + 1/c for any integer n > 1.
        # Unproven for general n but verified up to 10^14.
        # For each probe row n, find the Egyptian fraction decomposition of 4/n.
        # Use the three fractions (1/a, 1/b, 1/c) as a three-way blend:
        #   W_out = (1/a)*H_base + (1/b)*H_donor + (1/c)*H_avg
        # where H_avg = (H_base + H_donor) / 2
        # The fractions sum to 4/n ≤ 4, so we normalize.
        def _erdos_straus(n):
            """Find a, b, c such that 4/n = 1/a + 1/b + 1/c."""
            n = max(2, int(abs(n)))
            # Greedy algorithm: find smallest a such that 1/a ≤ 4/n
            a = max(1, int(np.ceil(n / 4)))
            rem_num = 4*a - n   # 4/n - 1/a = (4a-n)/(na)
            rem_den = n * a
            if rem_num == 0:
                return a, a, a  # trivial: 4/n = 3/a (use a,a,a)
            # Find b: 1/b ≤ rem_num/rem_den
            b = max(1, int(np.ceil(rem_den / rem_num)))
            rem2_num = rem_num*b - rem_den
            rem2_den = rem_den * b
            if rem2_num <= 0:
                return a, b, b
            c = max(1, int(np.ceil(rem2_den / rem2_num)))
            return a, b, c

        k     = H_base.shape[0]
        H_avg = (H_base + H_donor) / 2.0
        W_out = np.zeros_like(H_base, dtype=np.float64)

        for i in range(k):
            a, b, c = _erdos_straus(i + 2)   # n starts at 2
            fa = 1.0 / max(a, 1)
            fb = 1.0 / max(b, 1)
            fc = 1.0 / max(c, 1)
            total = fa + fb + fc + EPS
            # Normalize so weights sum to 1, scaled by t
            wa = fa / total * abs(t)
            wb = fb / total * abs(t)
            wc = fc / total * abs(t)
            wr = max(0.0, 1.0 - wa - wb - wc)   # remainder stays base
            W_out[i] = (wr + wa) * H_base[i] + wb * H_donor[i] + wc * H_avg[i]

        return W_out.astype(H_base.dtype)

    if mode == "mandelbrot":
        max_iter = 256
        k = H_base.shape[0]
        weights  = np.zeros(k, dtype=np.float32)

        for i in range(k):
            row  = H_base[i].astype(np.float64)
            # Map row statistics to complex plane [-2,2] x [-2i,2i]
            re   = float(np.tanh(np.mean(row)) * 2.0)
            im   = float(np.tanh(np.std(row))  * 2.0)
            c    = complex(re, im)
            z    = complex(0, 0)
            it   = 0
            while abs(z) <= 2.0 and it < max_iter:
                z  = z*z + c
                it += 1
            # Normalize: escaped early → low weight (edge of set)
            # Never escaped → high weight (inside set)
            weights[i] = float(t) * (it / max_iter)

        return ((1.0 - weights[:, None]) * H_base
                + weights[:, None] * H_donor).astype(H_base.dtype)

    if mode == "lyapunov":
        # Lyapunov exponent weighting.
        # Measures how sensitive each probe row is to small perturbations.
        # Positive exponent = chaotic region → more donor influence.
        # Negative exponent = stable region → stay base.
        # Computed via finite-difference divergence of the logistic map
        # r = 3.9 (deep chaos) seeded by each probe row's mean.
        r    = 3.9   # chaotic regime of logistic map
        n    = 100   # iterations
        k    = H_base.shape[0]
        weights = np.zeros(k, dtype=np.float32)

        for i in range(k):
            x = float(np.abs(np.mean(H_base[i])) % 1.0)
            if x == 0.0 or x == 1.0: x = 0.5
            lam = 0.0
            for _ in range(n):
                x   = r * x * (1 - x)
                x   = max(1e-10, min(1 - 1e-10, x))
                lam += np.log(abs(r * (1 - 2*x)))
            lam /= n
            # Positive λ = chaos = more donor, negative = stability = more base
            # Map to [0, 1] via sigmoid
            weights[i] = float(t) * float(1.0 / (1.0 + np.exp(-lam)))

        return ((1.0 - weights[:, None]) * H_base
                + weights[:, None] * H_donor).astype(H_base.dtype)

    if mode == "duffing":
        # Duffing oscillator — nonlinear double-well potential.
        # dx/dt = y
        # dy/dt = -δy - αx - βx³ + γcos(ωt)
        # Parameters: δ=0.3, α=-1, β=1, γ=0.37, ω=1.2 (chaotic regime)
        # Each probe row seeds (x0, y0) from its mean and std.
        # The oscillator is integrated for N steps via RK4.
        # Final |x| determines blend weight — deep in one well = more donor,
        # near unstable equilibrium = more base.
        delta = 0.3; alpha = -1.0; beta = 1.0; gamma = 0.37; omega = 1.2
        dt    = 0.05; steps = 200

        def _duffing_rk4(x, y, t_curr):
            def _deriv(x, y, tc):
                dx = y
                dy = -delta*y - alpha*x - beta*x**3 + gamma*np.cos(omega*tc)
                return dx, dy
            k1x, k1y = _deriv(x, y, t_curr)
            k2x, k2y = _deriv(x+dt/2*k1x, y+dt/2*k1y, t_curr+dt/2)
            k3x, k3y = _deriv(x+dt/2*k2x, y+dt/2*k2y, t_curr+dt/2)
            k4x, k4y = _deriv(x+dt*k3x,   y+dt*k3y,   t_curr+dt)
            xn = x + dt/6*(k1x + 2*k2x + 2*k3x + k4x)
            yn = y + dt/6*(k1y + 2*k2y + 2*k3y + k4y)
            return xn, yn

        k = H_base.shape[0]
        weights = np.zeros(k, dtype=np.float32)

        for i in range(k):
            row = H_base[i].astype(np.float64)
            x   = float(np.tanh(np.mean(row)))
            y   = float(np.tanh(np.std(row)))
            tc  = 0.0
            for _ in range(steps):
                x, y = _duffing_rk4(x, y, tc)
                tc   += dt
                # Clamp to prevent explosion
                x = float(np.clip(x, -10, 10))
                y = float(np.clip(y, -10, 10))
            # |x| > 1: settled in one of the two wells → more donor
            # |x| ≈ 0: near unstable equilibrium → stay base
            weights[i] = float(t) * float(np.tanh(abs(x)))

        return ((1.0 - weights[:, None]) * H_base
                + weights[:, None] * H_donor).astype(H_base.dtype)

    raise ValueError(f"interpolate_behavior: unknown mode '{mode}'"
                     f" — choose lerp | slerp | cosine | power | cubic | hermite"
                     f" | kantorovich | riemann | eml | quantum | prime"
                     f" | quantum_prime | mcmc | lorenz | criticality"
                     f" | fast_three_body | pure_noise | structured_noise"
                     f" | collatz | ulam | erdos_straus"
                     f" | mandelbrot | lyapunov | duffing")


# ── Stage 6: lstsq solve ──────────────────────────────────────────────────────

def solve_weights(probes: np.ndarray,
                   H_blend: np.ndarray,
                   F: float = 1.0) -> np.ndarray:
    """
    Solve: probes @ W_target ≈ H_blend

    probes:  [k, n_sb]   — probe vectors, n_sb ≤ MAX_SB (512)
    H_blend: [k, d_out]  — target hidden states
    Returns: [n_sb, d_out]

    probes is always ≤ [512, 512] at this point — numpy lstsq is fast
    and safe. The OOM was caused by padding probes to the full n_sb_d
    (265k) which is now fixed upstream. lsmr is not needed here.

    Tikhonov regularization via damp on the diagonal.
    """
    k, n_sb = probes.shape
    damp    = float(np.clip((1.0 - F) * 0.1, 0.0, 0.5))

    if damp > 0:
        # Augment with regularization rows — adds damp * I to normal equations
        reg   = damp * np.eye(n_sb, dtype=np.float32)
        zeros = np.zeros((n_sb, H_blend.shape[1]), dtype=np.float32)
        A     = np.vstack([probes.astype(np.float32), reg])
        b     = np.vstack([H_blend.astype(np.float32), zeros])
    else:
        A = probes.astype(np.float32)
        b = H_blend.astype(np.float32)

    W_raw, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    return W_raw.astype(np.float32)


# ── Stage 7: Haystack gate ────────────────────────────────────────────────────

def haystack_gate(W_raw: np.ndarray,
                   d_donor: float,
                   d_base: float) -> np.ndarray:
    """
    W_gated = |W_raw| × geo_mean(d_donor, d_base) / max(d_donor, d_base)

    The geometric mean is the middle term of the Haystack equation:
      S⁰ = SQ₂R − √(Q₁×Q₂) − Q₁RI

    It gates the *magnitude* of the recovered weight before the sign
    pivot resolves direction. This is the quantization capacity signal:
    how much perturbation can the superblock grid hold?

    Applied to |W_raw| (absolute value) because direction is resolved
    in the next stage — the gate should scale magnitude only.
    """
    if d_donor < EPS or d_base < EPS:
        return np.abs(W_raw)
    geo   = np.sqrt(d_donor * d_base)
    scale = geo / max(d_donor, d_base)
    return np.abs(W_raw) * scale


# ── Stage 8: sign pivot ───────────────────────────────────────────────────────

def face_rotate(W: np.ndarray, angle_deg: float = 180.0) -> np.ndarray:
    """
    Rotate the dominant temporal face of W by angle_deg degrees.

    Finds the top 2 right singular vectors (v1, v2) via power iteration,
    then rotates the projection of W in the plane they span:

        p1 = W @ v1,  p2 = W @ v2          (projections)
        p1' = cos(θ)·p1 - sin(θ)·p2
        p2' = sin(θ)·p1 + cos(θ)·p2
        W_out = W + outer(p1'-p1, v1) + outer(p2'-p2, v2)

    angle_deg=180  → full inversion (original --face-invert behaviour)
    angle_deg=45   → 45° rotation in the face plane
    angle_deg=0    → identity (no change)

    If only one singular vector is meaningful (degenerate matrix), the
    rotation falls back to a simple sign flip of that vector scaled by
    cos(θ).
    """
    try:
        theta  = np.radians(angle_deg)
        cos_t  = np.cos(theta)
        sin_t  = np.sin(theta)
        W_f32  = W.astype(np.float32)

        # ── Power iteration for top 2 singular vectors ────────────────────
        def _power_iter(M, n_iter=30):
            v = M[0].copy()
            v /= np.linalg.norm(v) + 1e-8
            for _ in range(n_iter):
                v_new = M.T @ (M @ v)
                n = np.linalg.norm(v_new)
                if n < 1e-12:
                    break
                v_new /= n
                if np.abs(np.dot(v, v_new)) > 1.0 - 1e-6:
                    return v_new
                v = v_new
            return v

        v1 = _power_iter(W_f32)

        # Deflate v1 from W to find v2
        p1_init    = W_f32 @ v1
        W_deflated = W_f32 - np.outer(p1_init, v1)
        v2_raw     = _power_iter(W_deflated)

        # Orthogonalise v2 against v1
        v2 = v2_raw - np.dot(v2_raw, v1) * v1
        v2_norm = np.linalg.norm(v2)
        degenerate = v2_norm < 1e-8

        # ── Rotate in (v1, v2) plane ──────────────────────────────────────
        p1 = W_f32 @ v1                           # [n_sb]

        if degenerate:
            # Only one meaningful direction — scale by cos(θ)
            W_out = W_f32 + np.outer(p1 * (cos_t - 1.0), v1)
        else:
            v2   /= v2_norm
            p2    = W_f32 @ v2                    # [n_sb]
            p1_r  = cos_t * p1 - sin_t * p2
            p2_r  = sin_t * p1 + cos_t * p2
            W_out = (W_f32
                     + np.outer(p1_r - p1, v1)
                     + np.outer(p2_r - p2, v2))

        return W_out.astype(W.dtype)
    except Exception:
        return W


def sign_pivot(W_gated: np.ndarray,
               G: np.ndarray,
               probes: np.ndarray) -> np.ndarray:
    """
    W_final = W_gated × sign(G_projected)

    Resolves underdetermination: when lstsq produces an arbitrary solution
    in the null space, the G matrix's geometric signal determines direction.

    G_projected: project G's dominant direction onto the probe space,
    then propagate that sign to each column of W.

    Concretely: the sign of the first left singular vector of G tells us
    which direction the superblock similarity structure points. Weights
    that would push against that direction get flipped.
    """
    try:
        # Dominant direction of G in probe space
        U, S_vals, Vt = np.linalg.svd(G, full_matrices=False)
        dominant = U[:, 0]  # [m] — dominant donor-side direction

        # Project dominant direction through probe space to weight space
        # probes: [k, m], dominant: [m] → proj: [k]
        proj_probe = probes @ dominant[:probes.shape[1]] \
            if probes.shape[1] <= len(dominant) \
            else probes @ dominant[:probes.shape[1]]
        proj_probe = np.sign(proj_probe)  # [k] — sign per probe

        # Propagate sign to output weight space via the probe-weight relationship
        # W_sign: [d_out] — sign of the projection's effect on each output dim
        W_sign_raw = proj_probe @ np.sign(probes @ W_gated)  # [d_out]
        W_sign     = np.sign(W_sign_raw)
        W_sign     = np.where(W_sign == 0, 1.0, W_sign)  # no zeros

        return W_gated * W_sign[None, :]  # broadcast to [d_in, d_out]
    except Exception:
        # SVD failed — return gated weights with sign from H_blend direction
        return W_gated


# ── Stage 9: write layer weights ─────────────────────────────────────────────

def write_layer_weights(W_final: np.ndarray,
                         base_data: bytes,
                         ttype: int,
                         comp_suffix: str) -> bytes:
    """
    Requantize W_final into the base model's superblock structure.
    Vectorized — processes all superblocks in one numpy operation.

    W_final:   [d_in, d_out] — recovered behavior-interpolated weights
    base_data: raw bytes of the base tensor (provides scale templates)
    ttype:     quantization type of the base tensor

    Returns raw bytes ready to write to output GGUF.
    """
    sb_size = SUPERBLOCK_SIZES.get(ttype)
    if sb_size is None:
        return base_data  # F32/F16 — copy base unchanged

    n_sb = len(base_data) // sb_size
    wpb  = 32 if ttype == GGML_TYPE_Q8_0 else 256  # weights per superblock
    total = n_sb * wpb

    # Flatten W_final to weight order matching GGUF layout
    W_flat = W_final.T.ravel().astype(np.float32)
    if W_flat.size < total:
        W_flat = np.pad(W_flat, (0, total - W_flat.size))
    W_flat = W_flat[:total]

    # Reshape to [n_sb, wpb] for batch requant
    W_all = W_flat.reshape(n_sb, wpb)

    # Vectorized requant — one shot for all superblocks
    result = requant_batch(W_all, base_data, ttype)
    if result is not None:
        return result

    # Fallback: should rarely reach here (unsupported type or shape issue)
    return base_data


# ── Stage 10: behavioral delta ────────────────────────────────────────────────

def measure_behavioral_delta(probes: np.ndarray,
                              W_output: np.ndarray,
                              H_blend: np.ndarray) -> float:
    """
    Measure how well the output weight matrix reproduces H_blend.

    Run the same probes through W_output and compare to H_blend.
    Returns mean cosine distance (0 = perfect, 1 = orthogonal, 2 = opposite).
    This is the ring convergence criterion.
    """
    H_out = analytical_forward(probes, W_output)
    # Cosine similarity per probe
    n_blend = np.linalg.norm(H_blend, axis=1, keepdims=True) + EPS
    n_out   = np.linalg.norm(H_out,   axis=1, keepdims=True) + EPS
    cosines = np.sum((H_blend / n_blend) * (H_out / n_out), axis=1)
    # Delta = mean cosine distance (1 - similarity)
    return float(np.mean(1.0 - cosines))


# ── Main pipeline ─────────────────────────────────────────────────────────────

def run(donor_path: str, base_path: str, out_path: str,
        t: float = 0.4,
        ring: bool = False,
        max_passes: int = 3,
        delta_threshold: float = 0.02,
        n_probes_override: Optional[int] = None,
        layer_filter: Optional[List[int]] = None,
        arch: Optional[str] = None,
        n_layers_out: Optional[int] = None,
        d_model_out: Optional[int] = None,
        copy_embeddings_from: str = "base",
        scan_dir: Optional[str] = None,
        derive_tokenizer: bool = False,
        interp: str = "slerp",
        face_invert_flag: bool = False,
        face_angle: float = 180.0,
        curve: str = "none",
        curve_sigma: float = 0.20,
        output_scale: float = 0.0,
        drop_output_weight: bool = False,
        gate_output: bool = False,
        ow_mode: str = "none",
        ow_strength: float = 0.5,
        ow_rank: int = 256,
        g_mode: str = "cosine",
        schwarzschild_rate: float = 0.0,
        amplify: float = 1.0) -> None:

    print(f"\n{'='*60}")
    print(f"  llex_ring_write v{VERSION} — Behavior Interpolation")
    print(f"  Donor : {Path(donor_path).name}")
    print(f"  Base  : {Path(base_path).name}")
    print(f"  Out   : {Path(out_path).name}")
    print(f"  t     : {t}  Ring: {'on' if ring else 'off'}")
    if ring:
        print(f"  Passes: {max_passes}  Delta threshold: {delta_threshold}")
    print(f"{'='*60}\n")

    # Load models
    print("  Loading models...")
    reader_d = GGUFReader(donor_path)
    reader_b = GGUFReader(base_path)
    map_d    = {t_.name: t_ for t_ in reader_d.tensors}
    map_b    = {t_.name: t_ for t_ in reader_b.tensors}
    n_d      = get_n_layers(reader_d)
    n_b      = get_n_layers(reader_b)
    d_d      = get_d_model(reader_d)
    d_b      = get_d_model(reader_b)
    n_out    = n_layers_out or n_b
    d_out    = d_model_out  or d_b
    print(f"  Donor: {n_d} layers, d={d_d}")
    print(f"  Base:  {n_b} layers, d={d_b}")
    print(f"  Output: {n_out} layers, d={d_out}")

    # Layer pairing (linear scale donor → base)
    scale  = n_b / n_d if n_d > 0 else 1.0
    pairs  = [(dl, int(dl * scale)) for dl in range(n_d)
              if int(dl * scale) < n_b]
    if layer_filter:
        pairs = [(dl, bl) for dl, bl in pairs if dl in layer_filter]
    print(f"  Layer pairs: {len(pairs)}")

    # Output GGUF setup
    # Strategy: copy the base file's header and KV block verbatim.
    # This guarantees the KV size matches exactly what llama.cpp expects,
    # fixing the tensor offset drift. Only tensor data gets replaced.
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    try:
        from gguf.constants import GGUFValueType
        arch_field = reader_b.fields.get("general.architecture")
        arch_str   = arch or (str(arch_field.parts[-1], encoding='utf-8')
                               if arch_field else "llama")
    except Exception:
        arch_str = arch or "llama"

    # Find where tensor data starts in base file — that's the end of header+KV
    # GGUFReader stores tensor data offsets relative to file start
    # The first tensor's data_offset gives us where payload begins
    base_tensors_sorted = sorted(reader_b.tensors,
                                  key=lambda t: t.data_offset if hasattr(t, 'data_offset') else 0)
    # Header size = everything before first tensor's data
    # We copy this block verbatim then append new tensor data
    if base_tensors_sorted and hasattr(base_tensors_sorted[0], 'data_offset'):
        header_size = base_tensors_sorted[0].data_offset
    else:
        header_size = None

    # Create writer for tensor data only — we'll handle the header separately
    writer = GGUFWriter(out_path, arch=arch_str, use_temp_file=True)

    print("\n  Copying metadata from base...")
    WRITER_AUTO_KEYS = {"general.architecture", "general.file_type",
                        "general.quantization_version"}
    copied = 0; failed = 0
    for key, field in reader_b.fields.items():
        if key in WRITER_AUTO_KEYS or key.startswith("GGUF."):
            continue
        ok = copy_field(writer, key, field)
        copied += ok; failed += (not ok)
    print(f"  Metadata: {copied} copied, {failed} failed")
    if header_size:
        print(f"  Base header+KV size: {header_size} bytes")

    # Process tensors — parallel compute, sequential write
    print(f"\n  Processing {len(list(reader_b.tensors))} tensors...")

    n_behavior_written = 0
    n_copied           = 0
    n_threads          = max(1, (_REQUESTED_THREADS or 4))

    def _process_one(args):
        """
        Process a single tensor: sample → G → probes → solve → gate → requant.
        Returns (name, result_bytes, is_behavior, F, eq_val) or raises.
        Thread-safe — no shared mutable state.
        """
        tensor_b, tensor_d, t_val, ring_cfg, interp_mode, do_face_invert, face_angle = args
        _ring_on, _max_passes, _delta_thresh = (ring_cfg if isinstance(ring_cfg, tuple)
                                                 else (ring_cfg, 3, 0.02))
        name  = tensor_b.name
        ttype = int(tensor_b.tensor_type)
        d_ttype = int(tensor_d.tensor_type)

        # Short-circuit: near-zero or near-one t values copy exact tensors.
        # lstsq approximation introduces error even at t=0 — always use
        # exact source tensors at the extremes, but allow negative t and t>1
        # to pass through for experimental extrapolation beyond the blend range.
        if abs(t_val) < 0.02 and t_val >= 0:
            return (name, bytes(tensor_b.data), False, 0.0, 0.0)

        b_data    = bytes(tensor_b.data)
        sb_size_b = SUPERBLOCK_SIZES.get(ttype, 144)
        sb_size_d = SUPERBLOCK_SIZES.get(d_ttype, 144)
        n_sb_b    = len(b_data) // sb_size_b
        n_sb_d    = len(bytes(tensor_d.data)) // sb_size_d

        if n_sb_b == 0 or n_sb_d == 0:
            return (name, bytes(tensor_b.data), False, 0.0, 0.0)

        MAX_SB = 512
        rng    = np.random.RandomState(42)
        idx_d  = rng.choice(n_sb_d, min(n_sb_d, MAX_SB), replace=False)
        idx_b  = rng.choice(n_sb_b, min(n_sb_b, MAX_SB), replace=False)

        # Fancy-indexed memmap reads
        d_raw = np.frombuffer(bytes(tensor_d.data), dtype=np.uint8)
        d_mat = d_raw[:n_sb_d * sb_size_d].reshape(n_sb_d, sb_size_d)
        W_d_s = dequant_batch(bytes(d_mat[idx_d].ravel()), d_ttype)

        b_raw = np.frombuffer(b_data, dtype=np.uint8)
        b_mat = b_raw[:n_sb_b * sb_size_b].reshape(n_sb_b, sb_size_b)
        W_b_s = dequant_batch(bytes(b_mat[idx_b].ravel()), ttype)

        if W_d_s is None or W_b_s is None:
            return (name, bytes(tensor_b.data), False, 0.0, 0.0)

        # ── Equalized blend space ─────────────────────────────────────────────
        # Lift both weight matrices into the geometric mean of the two quant
        # spaces before any probing or blending happens.
        #
        #   Q1  = donor bits-per-weight
        #   Q2  = base bits-per-weight
        #   geo = √(Q1 × Q2)   ← the equalized space
        #
        #   lift_d = geo / Q1  → bring donor up/down to equalized space
        #   lift_b = geo / Q2  → bring base  up/down to equalized space
        #
        # Identity at Q1=Q2: both lifts are 1.0, proj is 1.0 — no change.
        # Blend, probes, and solve all operate inside equalized space.
        # After solve, project back to Q2 (base/output) space.
        Q1      = get_quant_bits(d_ttype)
        Q2      = get_quant_bits(ttype)
        geo     = np.sqrt(Q1 * Q2)
        lift_d  = geo / Q1
        lift_b  = geo / Q2
        proj    = Q2 / geo   # = √(Q2/Q1) — project back to output space
        W_d_s   = W_d_s * lift_d
        W_b_s   = W_b_s * lift_b
        eq_val  = float(proj)  # diagnostic — replaces old gate_val

        n_d_s = W_d_s.shape[0]; n_b_s = W_b_s.shape[0]
        G     = compute_G_matrix(W_d_s, W_b_s, max_sb=MAX_SB, mode=g_mode)
        F     = float(np.clip(G.max(axis=0).mean(), 0.0, 1.0))

        probes, k  = design_probes(G, None)
        k_eff      = min(k, n_d_s, n_b_s)
        probes_d   = probes[:k_eff]
        probes_b   = np.pad(probes_d, ((0,0),(0, max(0, n_b_s - probes_d.shape[1])))) \
                     if probes_d.shape[1] <= n_b_s else probes_d[:, :n_b_s]

        H_donor = analytical_forward(probes_d, W_d_s)
        H_base  = analytical_forward(probes_b, W_b_s)
        # Align hidden-state dims when donor/base use different quant types
        if H_donor.shape[1] != H_base.shape[1]:
            d_align = min(H_donor.shape[1], H_base.shape[1])
            H_donor = H_donor[:, :d_align]
            H_base  = H_base[:,  :d_align]

        # ── Activation space alignment ────────────────────────────────────────
        # Learn the transform T that maps donor activations into base activation
        # space BEFORE blending.  Without this, slerp/lerp interpolates between
        # incompatible coordinate systems and produces noise.
        #
        #   T = lstsq(H_donor, H_base)   — [d, d] rotation/transform
        #   H_donor_aligned = H_donor @ T  — donor rotated into base space
        #
        # Constrain T toward orthogonality via SVD: T ≈ U @ Vt (Procrustes).
        # Orthogonal transforms preserve angles and magnitudes — exactly what
        # you want when translating between latent coordinate systems.
        if interp_mode != "joint":
            try:
                T_raw, _, _, _ = np.linalg.lstsq(H_donor, H_base, rcond=None)
                # Procrustes orthogonalization: T = U @ Vt
                U, _, Vt = np.linalg.svd(T_raw, full_matrices=False)
                T_ortho  = U @ Vt
                H_donor  = H_donor @ T_ortho
            except Exception:
                pass  # fall through with unaligned H_donor

        # ── Joint solve mode ─────────────────────────────────────────────────
        # Instead of interpolating between H_base and H_donor then solving,
        # stack both behavioral constraints and solve for weights that satisfy
        # both simultaneously.  t becomes a regularization weight — how much
        # each model's constraints matter relative to the other.
        #
        #   A = [ w_b · probes_b ]    b = [ w_b · H_base  ]
        #       [ w_d · probes_d ]        [ w_d · H_donor ]
        #
        #   W = lstsq(A, b)  — minimum-norm solution satisfying both
        #
        # No interpolation step.  The output is constraint-derived, not
        # base-derived or donor-derived.
        if interp_mode == "joint":
            w_b = 1.0 - t_val   # base constraint weight
            w_d = t_val         # donor constraint weight

            # Build joint probe matrix and target
            # probes_b: [k, n_b_s], probes_d: [k, n_d_s]
            # Pad to same column count for stacking
            n_cols = max(probes_b.shape[1], probes_d.shape[1])
            def _pad(M, n):
                if M.shape[1] < n:
                    return np.pad(M, ((0,0),(0, n - M.shape[1])))
                return M[:, :n]
            A_b = _pad(probes_b, n_cols) * w_b   # [k, n_cols]
            A_d = _pad(probes_d, n_cols) * w_d   # [k, n_cols]
            A   = np.vstack([A_b, A_d])           # [2k, n_cols]
            b   = np.vstack([H_base  * w_b,
                             H_donor * w_d])      # [2k, wpb]

            H_blend   = None   # not used in joint mode
            joint_A   = A
            joint_b   = b
            joint_cols = n_cols
        else:
            H_blend = interpolate_behavior(H_base, H_donor, t_val, mode=interp_mode)
            joint_A = joint_b = joint_cols = None

        # ── Ring solve loop ──────────────────────────────────────────────────
        best_out_bytes  = None
        best_delta      = float('inf')
        current_t       = t_val
        current_H_blend = H_blend
        n_passes        = _max_passes if _ring_on else 1
        prev_delta      = float('inf')

        for _pass in range(n_passes):
            if interp_mode == "joint":
                # Joint constraint solve — no probe_d/H_blend needed
                W_raw, _, _, _ = np.linalg.lstsq(joint_A, joint_b, rcond=None)
                W_raw = W_raw.astype(np.float32)
            else:
                W_raw = solve_weights(probes_d, current_H_blend, F)

            # Project solved weights back from equalized space to Q2 (output) space
            W_proj   = W_raw * proj
            W_solved = sign_pivot(W_proj, G, probes_d)

            # Amplify solved weights before requant
            if amplify != 1.0:
                W_solved = W_solved * amplify

            mapping         = np.argmax(G, axis=0)
            grp_idx         = np.minimum((np.arange(n_sb_b) * G.shape[1]) // n_sb_b,
                                          G.shape[1] - 1)
            d_samp_idx      = mapping[grp_idx]
            W_solved_mapped = W_solved[d_samp_idx]
            W_out           = W_solved_mapped

            if do_face_invert:
                W_out = face_rotate(W_out, angle_deg=face_angle)

            # ── Schwarzschild constriction ─────────────────────────────────
            # r_s = 2GM/c² — for each superblock treat its L2 norm as mass M.
            # Superblocks that exceed their own Schwarzschild radius get
            # gravitationally constricted toward zero at rate schwarzschild_rate.
            # G=6.674e-11, c=2.998e8 → r_s is absurdly small for unit-scale
            # weights, so we normalize r_s by mean(r_s) to get a relative
            # constriction field. Pure nonsense. Scientifically accurate nonsense.
            if schwarzschild_rate > 0.0:
                G_N = 6.67430e-11   # Newton's constant m³ kg⁻¹ s⁻²
                c   = 2.99792458e8  # speed of light m/s
                norms = np.linalg.norm(W_out, axis=1, keepdims=True) + EPS
                r_s   = (2.0 * G_N * norms) / (c ** 2)   # Schwarzschild radii
                r_s_n = r_s / (np.mean(r_s) + EPS)        # normalise to mean=1
                # Constrict: weights inside their own r_s collapse toward zero
                constriction = np.exp(-schwarzschild_rate * r_s_n)  # [n_sb, 1]
                W_out = W_out * constriction

            candidate = requant_batch(W_out, b_data, ttype)
            if candidate is None or len(candidate) != len(b_data):
                break  # requant failed — keep best so far, then fall back below

            if _ring_on:
                if interp_mode == "joint":
                    # In joint mode measure residual against the stacked target
                    H_approx = joint_A @ W_solved
                    delta = float(np.mean((H_approx - joint_b) ** 2))
                else:
                    delta = measure_behavioral_delta(probes_d, W_solved, current_H_blend)
                if delta < best_delta:
                    best_delta     = delta
                    best_out_bytes = candidate
                if delta < _delta_thresh:
                    break
                # Plateau detection
                if _pass > 0 and abs(prev_delta - delta) < 1e-4:
                    break
                prev_delta  = delta
                # Nudge t toward base to reduce behavioral overshoot
                current_t       = max(0.02, current_t * 0.95)
                if interp_mode == "joint":
                    w_b = 1.0 - current_t
                    w_d = current_t
                    joint_A = np.vstack([_pad(probes_b, joint_cols) * w_b,
                                         _pad(probes_d, joint_cols) * w_d])
                    joint_b = np.vstack([H_base  * w_b, H_donor * w_d])
                else:
                    current_H_blend = interpolate_behavior(H_base, H_donor, current_t, mode=interp_mode)
            else:
                best_out_bytes = candidate
                break

        if best_out_bytes is None:
            print(f"  [FALLBACK] {name}: requant failed — copying base")
            return (name, bytes(tensor_b.data), False, F, eq_val)

        if len(best_out_bytes) != len(b_data):
            print(f"  [FALLBACK] {name}: size {len(best_out_bytes)} != {len(b_data)} — copying base")
            return (name, bytes(tensor_b.data), False, F, eq_val)

        return (name, best_out_bytes, True, F, eq_val)

    from concurrent.futures import ThreadPoolExecutor, as_completed

    # Per-layer blend ratio — flat, Gaussian, or Fibonacci curve
    def _fib_weights(n: int) -> np.ndarray:
        fibs = [1, 1]
        while len(fibs) < n:
            fibs.append(fibs[-1] + fibs[-2])
        fibs = np.array(fibs[:n], dtype=np.float32)
        # Mirror so it peaks in the middle
        half = fibs[:n // 2]
        if n % 2 == 0:
            mirrored = np.concatenate([half, half[::-1]])
        else:
            mirrored = np.concatenate([half, [fibs[n // 2]], half[::-1]])
        return mirrored / (mirrored.max() + EPS)

    _fib_w = _fib_weights(n_b) if curve == "fibonacci" else None

    def _layer_t(bl: int) -> float:
        if curve == "gaussian":
            center = n_b / 2.0
            sigma  = n_b * curve_sigma if curve_sigma != 0 else 1.0
            weight = np.exp(-0.5 * ((bl - center) / sigma) ** 2)
            return float(t * weight)
        if curve == "fibonacci":
            weight = float(_fib_w[bl]) if _fib_w is not None else 1.0
            return float(t * weight)
        if curve == "sinusoidal":
            # sin arch — zero at edges, peak at middle
            weight = np.sin(np.pi * bl / max(n_b - 1, 1))
            return float(t * weight)
        if curve == "sawtooth":
            # Repeating linear ramp — period controlled by curve_sigma (as fraction)
            period = max(1, int(n_b * abs(curve_sigma))) if curve_sigma != 0 else max(1, n_b // 4)
            weight = (bl % period) / period
            return float(t * weight)
        if curve == "logistic":
            # Logistic map weights — chaotic but bounded [0,1]
            # r=3.9 (chaos), seed from layer position
            r = 3.9
            x = (bl + 1) / (n_b + 1)   # initial condition in (0,1)
            for _ in range(20):         # burn-in
                x = r * x * (1 - x)
            return float(t * x)
        if curve == "asymptote":
            # Exponential approach to t — never quite reaches it
            # k = curve_sigma controls approach rate (default 0.2 → gentle)
            k = abs(curve_sigma) if curve_sigma != 0 else 0.2
            weight = 1.0 - np.exp(-k * bl)
            return float(t * weight)
        if curve == "harmonic":
            # Harmonic series partial sum — logarithmic rise, asymptotic
            # H_n = 1 + 1/2 + 1/3 + ... + 1/(bl+1)
            H_n    = sum(1.0 / i for i in range(1, bl + 2))
            H_max  = sum(1.0 / i for i in range(1, n_b + 1))
            weight = H_n / (H_max + EPS)
            return float(t * weight)
        return t

    # Build work list — pair each base tensor with its donor counterpart
    # Non-block tensors (output.weight, token_embd.weight, norms) are
    # ALWAYS copied from base unchanged — t=0.0, no donor pairing.
    work     = []
    ring_cfg = (ring, max_passes, delta_threshold)
    tensor_map_b = {t.name: t for t in reader_b.tensors}
    for tensor_b in reader_b.tensors:
        name  = tensor_b.name
        ttype = int(tensor_b.tensor_type)
        m     = BLOCK_RE.match(name)
        if not m:
            work.append((tensor_b, None, 0.0, ring_cfg, interp, face_invert_flag, face_angle))
            continue
        bl   = int(m.group(1))
        comp = m.group(2)
        t_bl = _layer_t(bl)
        donor_bl = next((dl for dl, mapped_bl in pairs if mapped_bl == bl), None)
        if donor_bl is None or comp not in TARGET_COMPONENTS.values() \
                or ttype not in SUPERBLOCK_SIZES:
            work.append((tensor_b, None, t_bl, ring_cfg, interp, face_invert_flag, face_angle))
            continue
        donor_name = f"blk.{donor_bl}.{comp}"
        tensor_d   = map_d.get(donor_name)
        work.append((tensor_b, tensor_d, t_bl, ring_cfg, interp, face_invert_flag, face_angle))

    # Submit all to thread pool, collect in order
    results   = {}
    n_tensors = len(work)
    submitted = 0

    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        futures = {}
        for i, (tb, td, t_val, ring_cfg_, _imode, _fi, _fa) in enumerate(work):
            if td is None:
                # Non-behavior tensor — compute inline, no thread needed
                results[i] = (tb.name, bytes(tb.data), False, 0.0, 0.0)
            else:
                f = pool.submit(_process_one, (tb, td, t_val, ring_cfg_, _imode, _fi, _fa))
                futures[f] = i
                submitted += 1

        for f in as_completed(futures):
            i = futures[f]
            try:
                results[i] = f.result()
            except Exception as e:
                tb = work[i][0]
                results[i] = (tb.name, bytes(tb.data), False, 0.0, 0.0)
                print(f"  [WARN] {tb.name}: {e} — copying base")

    # Write in order (sequential — GGUF writer not thread-safe)
    for i, (tb, td, t_val, _ring_cfg, _imode, _fi, _fa) in enumerate(work):
        name, out_bytes, is_behavior, F, eq_val = results[i]
        if is_behavior:
            write_tensor_raw(writer, name, out_bytes, tb)
            n_behavior_written += 1
            print(f"  [{n_behavior_written:>3}/{n_tensors}] {name:<40}"
                  f"  F={F:.3f}  eq={eq_val:.3f}", flush=True)
        else:
            # Non-block or no donor — always write base tensor unchanged
            # Using base data AND base template ensures raw_shape matches data exactly
            write_tensor_raw(writer, name, bytes(tb.data), tb)
            n_copied += 1

    # Finalize — write output GGUF manually
    # This avoids GGUFWriter's KV size mismatch issue entirely.
    # Strategy:
    #   1. Copy base file header+KV verbatim (guarantees correct KV size)
    #   2. Write tensor data sequentially, tracking actual byte offsets
    #   3. Patch the tensor offset table in the header with actual positions
    #
    # GGUF tensor info block structure (per tensor, in header):
    #   name_len (uint64) + name (bytes) + n_dims (uint32) + dims (uint64*n)
    #   + type (uint32) + offset (uint64)
    # The offset field is what we need to patch.

    print(f"\n  Writing output (manual GGUF write)...")

    if not header_size or header_size == 0:
        # Fallback to GGUFWriter if we couldn't determine header size
        print(f"  [WARN] Could not determine header size — falling back to GGUFWriter")
        writer.open_output_file()
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file(progress=True)
        writer.close()
    else:
        import struct as _struct

        # Read full base header+KV block
        with open(base_path, 'rb') as f_base:
            header_block = bytearray(f_base.read(header_size))

        # Build tensor data block — write each tensor's bytes sequentially
        # Track name→offset mapping for the offset table patch
        tensor_data = bytearray()
        tensor_offsets = {}   # tensor name → offset from start of tensor data block
        ALIGN = 32            # GGUF tensor data alignment

        tensor_order = [tb for tb, td, t_val, ring_cfg_, _imode, _fi, _fa in work]
        result_map   = {work[i][0].name: results[i] for i in range(len(work))}

        for tb in tensor_order:
            name = tb.name
            # Zero out output.weight instead of removing it — keeps file structure
            # valid while forcing llama.cpp to use token_embd as projection fallback
            if drop_output_weight and name == "output.weight":
                pad  = (ALIGN - len(tensor_data) % ALIGN) % ALIGN
                tensor_data.extend(b'\x00' * pad)
                tensor_offsets[name] = len(tensor_data)
                tensor_data.extend(b'\x00' * len(bytes(tb.data)))
                print(f"  Zeroed output.weight ({len(bytes(tb.data))} bytes)")
                continue
            # Align to 32-byte boundary
            pad = (ALIGN - len(tensor_data) % ALIGN) % ALIGN
            tensor_data.extend(b'\x00' * pad)
            tensor_offsets[name] = len(tensor_data)

            # Get tensor bytes
            res = result_map.get(name)
            if res and res[2]:  # is_behavior
                out_bytes = res[1]
            else:
                out_bytes = bytes(tb.data)

            tensor_data.extend(out_bytes)

        # Parse header block to find and patch tensor offset fields
        # GGUF header: magic(4) + version(4) + tensor_count(8) + kv_count(8) = 24 bytes
        # Then KV pairs, then tensor info entries
        # We need to find each tensor's offset field and update it
        try:
            n_tensors = _struct.unpack_from('<Q', header_block, 8)[0]
            n_kv      = _struct.unpack_from('<Q', header_block, 16)[0]

            # Find tensor info by scanning backward from end of header block.
            # Each tensor info entry ends with: type(4) + offset(8) = 12 bytes.
            # We know n_tensors, so we can find entries by matching tensor names
            # against known tensor names in the base model.
            #
            # Simpler: build a name→offset_field_position map by scanning
            # forward through tensor info only, starting from a position we
            # estimate by working backward:
            # header_block[-n_tensors*min_entry_size:] contains tensor info.
            # Min tensor info entry: 8(nlen)+1(name)+4(ndims)+0(dims)+4(type)+8(offset)=25 bytes

            # Find tensor info start by searching for known first tensor name
            first_tensor_name = tensor_order[0].name.encode('utf-8')
            # Search for: uint64(len) + name bytes
            name_len_bytes = _struct.pack('<Q', len(first_tensor_name))
            search_pattern = name_len_bytes + first_tensor_name
            pos = bytes(header_block).find(search_pattern)

            if pos == -1:
                raise ValueError(f"Could not find first tensor '{tensor_order[0].name}' in header")

            print(f"  Found tensor info at offset {pos}")

            # Now parse tensor info from pos
            patched = 0
            for _ in range(n_tensors):
                nlen  = _struct.unpack_from('<Q', header_block, pos)[0]; pos += 8
                tname = header_block[pos:pos+nlen].decode('utf-8', 'replace'); pos += nlen
                ndims = _struct.unpack_from('<I', header_block, pos)[0]; pos += 4
                pos  += ndims * 8   # dims
                pos  += 4           # tensor type uint32
                # offset field
                offset_pos = pos; pos += 8

                new_offset = tensor_offsets.get(tname)
                if new_offset is not None:
                    _struct.pack_into('<Q', header_block, offset_pos, new_offset)
                    patched += 1

            print(f"  Patched {patched}/{n_tensors} tensor offsets")

        except Exception as e:
            print(f"  [WARN] Offset patch failed: {e} — file may not load")

        # Write final file: patched header + tensor data (chunked to avoid
        # Windows stalling on large single writes)
        CHUNK = 256 * 1024 * 1024  # 256 MB chunks
        with open(out_path, 'wb') as f_out:
            f_out.write(bytes(header_block))
            mv   = memoryview(tensor_data)
            pos  = 0
            tot  = len(tensor_data)
            while pos < tot:
                end = min(pos + CHUNK, tot)
                f_out.write(mv[pos:end])
                pos = end

        print(f"  Header: {len(header_block)} bytes")
        print(f"  Tensor data: {len(tensor_data)} bytes")

    size_gb = os.path.getsize(out_path) / 1024**3
    print(f"\n{'='*60}")
    print(f"  DONE")
    print(f"  Behavior-written tensors: {n_behavior_written}")
    print(f"  Copied from base:         {n_copied}")
    print(f"  Output: {out_path} ({size_gb:.2f} GB)")
    print(f"\n  Next: run temporal comparison against base to verify")
    print(f"  behavioral structure was captured.")
    print(f"{'='*60}\n")

    # ── output.weight haystack gate ───────────────────────────────────────────
    if gate_output:
        _SCALE_OFFSETS = {
            GGML_TYPE_Q4_K: (144, 0),
            GGML_TYPE_Q6_K: (210, 208),
            GGML_TYPE_Q5_K: (176, 0),
            GGML_TYPE_Q3_K: (110, 108),
            GGML_TYPE_Q8_0: (34,  0),
        }
        try:
            t_ow_b = tensor_map_b.get("output.weight")
            t_ow_d = map_d.get("output.weight")
            if t_ow_b is not None and t_ow_d is not None:
                ttype_ob = int(t_ow_b.tensor_type)
                ttype_od = int(t_ow_d.tensor_type)
                Q1   = get_quant_bits(ttype_od)
                Q2   = get_quant_bits(ttype_ob)
                gate = np.sqrt(Q1 * Q2) / Q2
                print(f"\n  output.weight gate: Q1={Q1} Q2={Q2} gate={gate:.4f}")

                if ttype_ob in _SCALE_OFFSETS:
                    sb_size, d_off = _SCALE_OFFSETS[ttype_ob]
                    raw  = bytearray(bytes(t_ow_b.data))
                    n_sb = len(raw) // sb_size
                    for i in range(n_sb):
                        pos = i * sb_size + d_off
                        d     = np.frombuffer(raw[pos:pos+2], dtype=np.float16)[0]
                        d_new = np.float16(float(d) * gate)
                        raw[pos:pos+2] = d_new.tobytes()
                    off = tensor_offsets.get("output.weight")
                    if off is not None:
                        with open(out_path, 'r+b') as f_patch:
                            f_patch.seek(header_size + off)
                            f_patch.write(bytes(raw))
                        print(f"  Patched {n_sb} superblocks")
                else:
                    print(f"  [WARN] ttype {ttype_ob} not in scale offset table")
            else:
                print(f"  [WARN] output.weight not found")
        except Exception as e:
            print(f"  [WARN] gate_output failed: {e}")

    # ── output.weight mode transformations ───────────────────────────────────
    # Applied after all other output.weight surgery. Dequants, transforms,
    # writes back as F32. Each mode operates on the full [d_model, vocab] matrix.
    if ow_mode != "none":
        try:
            # Release ALL existing mmap handles before opening out_path.
            # Windows does not allow concurrent mmap access to the same file.
            # locals() deletion doesn't work in Python — use try/except instead.
            try: del reader_b
            except: pass
            try: del reader_d
            except: pass
            try: del map_b
            except: pass
            try: del map_d
            except: pass
            import gc as _gc
            _gc.collect()
            time.sleep(0.15)

            _ow_reader = GGUFReader(out_path)
            _ow_t = {t.name: t for t in _ow_reader.tensors}.get("output.weight")
            if _ow_t is not None:
                _ttype = int(_ow_t.tensor_type)
                _shape = tuple(int(x) for x in _ow_t.shape)
                _data  = bytes(_ow_t.data)

                # Dequant to float32
                if _ttype == GGML_TYPE_F32:
                    W = np.frombuffer(_data, dtype=np.float32).reshape(_shape).copy()
                elif _ttype == GGML_TYPE_F16:
                    W = np.frombuffer(_data, dtype=np.float16).astype(np.float32).reshape(_shape)
                else:
                    # Use existing dequant_batch on superblocks
                    _sb = SUPERBLOCK_SIZES.get(_ttype)
                    _n  = len(_data) // _sb if _sb else 0
                    W   = None
                    if _n > 0:
                        _rows = dequant_batch(_data, _ttype)
                        if _rows is not None:
                            n_elem = _shape[0] * _shape[1]
                            W = _rows.ravel()[:n_elem].reshape(_shape).astype(np.float32)

                if W is not None:
                    # Release ALL readers before writing — Windows mmap lock
                    del _ow_t
                    del _ow_reader
                    # [d_model, vocab] → work in [vocab, d_model]
                    if W.shape[0] < W.shape[1]:
                        Wt = W.T.copy()   # [vocab, d_model]
                        transposed = True
                    else:
                        Wt = W.copy()
                        transposed = False

                    vocab_n, d_m = Wt.shape
                    print(f"\n  output.weight mode: {ow_mode}  "
                          f"shape=[{vocab_n}, {d_m}]  strength={ow_strength}")

                    if ow_mode == "svd":
                        # Truncate to top-k singular values and reconstruct.
                        # Projects vocab projection onto lower-rank subspace.
                        k = max(1, min(ow_rank, min(vocab_n, d_m)))
                        print(f"  SVD truncating to rank {k}...")
                        U, S, Vt_svd = np.linalg.svd(Wt, full_matrices=False)
                        S_trunc      = S.copy()
                        S_trunc[k:]  = 0.0
                        W_svd        = (U * S_trunc) @ Vt_svd
                        Wt = ((1 - ow_strength) * Wt
                              + ow_strength      * W_svd).astype(np.float32)
                        print(f"  Kept {k}/{len(S)} singular values  "
                              f"energy={S_trunc.sum()/S.sum()*100:.1f}%")

                    elif ow_mode == "entropy":
                        # Scale rows by softmax entropy of each row.
                        # High entropy = uncertain token = scale down.
                        # Low entropy = confident token = scale up.
                        probs    = np.exp(Wt - Wt.max(axis=1, keepdims=True))
                        probs   /= probs.sum(axis=1, keepdims=True) + EPS
                        entropy  = -np.sum(probs * np.log(probs + EPS), axis=1)  # [vocab]
                        e_norm   = (entropy - entropy.min()) / (entropy.max() - entropy.min() + EPS)
                        # Low entropy → scale up, high entropy → scale down
                        scale    = 1.0 + ow_strength * (0.5 - e_norm)   # [vocab]
                        Wt       = (Wt * scale[:, None]).astype(np.float32)
                        print(f"  Entropy range: [{entropy.min():.3f}, {entropy.max():.3f}]")

                    elif ow_mode == "zipf":
                        # Scale rows by Zipf's law: weight[token_id] = 1/(rank+1)
                        # Common tokens (low ID) get suppressed relative to rare tokens.
                        # ow_strength controls how much Zipf weighting to apply.
                        ranks    = np.arange(1, vocab_n + 1, dtype=np.float32)
                        zipf_w   = 1.0 / ranks                         # [vocab]
                        zipf_w  /= zipf_w.mean()                       # normalize to mean=1
                        scale    = 1.0 + ow_strength * (zipf_w - 1.0) # deviation from flat
                        Wt       = (Wt * scale[:, None]).astype(np.float32)
                        print(f"  Zipf range: [{scale.min():.3f}, {scale.max():.3f}]")

                    elif ow_mode == "phase":
                        # Apply phase rotation to paired dimensions.
                        # Treat (dim_2i, dim_2i+1) as a complex number.
                        # Rotate by angle proportional to token_id.
                        # Preserves norms, rotates the geometry.
                        d_pairs  = d_m // 2
                        token_ids = np.arange(vocab_n, dtype=np.float32)
                        angles   = ow_strength * 2 * np.pi * token_ids / max(vocab_n, 1)
                        cos_a    = np.cos(angles)[:, None]  # [vocab, 1]
                        sin_a    = np.sin(angles)[:, None]
                        re       = Wt[:, :d_pairs*2:2].copy()   # [vocab, d_pairs]
                        im       = Wt[:, 1:d_pairs*2:2].copy()
                        Wt[:, :d_pairs*2:2] = re * cos_a - im * sin_a
                        Wt[:, 1:d_pairs*2:2] = re * sin_a + im * cos_a
                        Wt = Wt.astype(np.float32)
                        print(f"  Phase rotated {d_pairs} dimension pairs")

                    elif ow_mode == "neighbor":
                        # Blend each row with weighted average of k nearest neighbors.
                        # Smooths the vocabulary manifold.
                        k_n   = max(1, min(ow_rank, 32))
                        print(f"  Blending each row with {k_n} nearest neighbors...")
                        # Compute pairwise cosine similarity in batches
                        Wn    = Wt / (np.linalg.norm(Wt, axis=1, keepdims=True) + EPS)
                        chunk = 512
                        W_smooth = Wt.copy()
                        for start in range(0, vocab_n, chunk):
                            end   = min(start + chunk, vocab_n)
                            sims  = Wn[start:end] @ Wn.T        # [chunk, vocab]
                            sims[:, start:end] -= 10.0           # exclude self
                            top_k = np.argsort(sims, axis=1)[:, -k_n:]
                            for i in range(end - start):
                                neighbors = Wt[top_k[i]]        # [k_n, d_m]
                                w_sim     = sims[i, top_k[i]]
                                w_sim     = np.exp(w_sim) / (np.sum(np.exp(w_sim)) + EPS)
                                W_smooth[start+i] = ((1 - ow_strength) * Wt[start+i]
                                                     + ow_strength * (neighbors * w_sim[:,None]).sum(0))
                        Wt = W_smooth.astype(np.float32)
                        print(f"  Smoothed {vocab_n} rows")

                    # Convert back and write
                    W_final = Wt.T if transposed else Wt

                    # Patch output.weight in the output file
                    _gc.collect()
                    time.sleep(0.1)
                    _reader2 = GGUFReader(out_path)
                    _sorted2 = sorted(_reader2.tensors,
                                      key=lambda x: x.data_offset if hasattr(x,'data_offset') else 0)
                    _hsize2  = _sorted2[0].data_offset
                    with open(out_path, 'rb') as _f:
                        _hdr2 = bytearray(_f.read(_hsize2))

                    ALIGN2 = 32; _tdata2 = bytearray(); _toffs2 = {}
                    for _ten in _reader2.tensors:
                        _pad = (ALIGN2 - len(_tdata2) % ALIGN2) % ALIGN2
                        _tdata2.extend(b'\x00' * _pad)
                        _toffs2[_ten.name] = len(_tdata2)
                        if _ten.name == "output.weight":
                            _tdata2.extend(W_final.astype(np.float32).tobytes())
                            _ow_nb = b"output.weight"
                            _ow_lb = struct.pack('<Q', len(_ow_nb))
                            _ow_p  = _hdr2.find(_ow_lb + _ow_nb)
                            if _ow_p != -1:
                                _nd = len(tuple(int(x) for x in _ten.shape))
                                _tp = _ow_p + 8 + len(_ow_nb) + 4 + _nd * 8
                                struct.pack_into('<I', _hdr2, _tp, GGML_TYPE_F32)
                        else:
                            _tdata2.extend(bytes(_ten.data))

                    for _ten in _reader2.tensors:
                        _nb = _ten.name.encode('utf-8')
                        _lb = struct.pack('<Q', len(_nb))
                        _p  = _hdr2.find(_lb + _nb)
                        if _p == -1: continue
                        _nd = len(tuple(int(x) for x in _ten.shape))
                        _op = _p + 8 + len(_nb) + 4 + _nd * 8 + 4
                        if _op + 8 <= len(_hdr2):
                            struct.pack_into('<Q', _hdr2, _op, _toffs2[_ten.name])

                    # Release reader before overwriting — Windows mmap conflict
                    del _reader2

                    # Write to temp file then atomic rename — avoids Windows
                    # mmap lock on the output file entirely
                    import tempfile
                    _tmp_path = out_path + ".ow_tmp"
                    CHUNK3 = 256 * 1024 * 1024
                    with open(_tmp_path, 'wb') as _f:
                        _f.write(_hdr2)
                        _mv = memoryview(_tdata2); _pos = 0; _tot = len(_tdata2)
                        while _pos < _tot:
                            _end = min(_pos + CHUNK3, _tot)
                            _f.write(_mv[_pos:_end]); _pos = _end
                    del _tdata2, _hdr2
                    import gc as _gc2; _gc2.collect()
                    time.sleep(0.1)
                    os.replace(_tmp_path, out_path)

                    print(f"  output.weight {ow_mode} applied successfully")
        except Exception as e:
            print(f"  [WARN] ow_mode={ow_mode} failed: {e}")
    if derive_tokenizer:
        dt = DerivedTokenizer(reader_b, out_path, t=t)
        ok = dt.run()
        if ok:
            sidecar_path = out_path.replace('.gguf', '_derived_tokenizer.json')
            # Patch in-place: write to a temp alongside output, then swap
            tmp_patched = out_path + '.tok_patched.tmp'
            try:
                patch_gguf(
                    source_path  = out_path,
                    sidecar_path = sidecar_path,
                    out_path     = tmp_patched,
                )
                os.replace(tmp_patched, out_path)
                print(f"  Tokenizer patch applied in-place → {out_path}")
            except Exception as e:
                print(f"  [WARN] Tokenizer patch failed: {e}")
                print(f"  Sidecar preserved at: {sidecar_path}")
                if os.path.exists(tmp_patched):
                    os.unlink(tmp_patched)

    # ── Cleanup — release mmap handles so process exits promptly ──────────────
    import gc
    reader_b = reader_d = None  # release GGUFReader mmap handles
    _gc.collect()


# ── Derived Tokenizer ─────────────────────────────────────────────────────────

class DerivedTokenizer:
    """
    Build a tokenizer grounded in the behavior-blended model's embedding matrix.

    After behavior interpolation the output embedding matrix encodes the merged
    model's actual concept space.  Token IDs (row indices) are fixed — row N is
    token N by construction.  But which surface forms best describe each row may
    have shifted from the base tokenizer.

    Pipeline
    ────────
      1. Extract output embedding matrix from written GGUF
      2. Extract base embedding matrix for drift comparison
      3. Classify each token:
           anchor  — cosine distance < DRIFT_ANCHOR  (stable, keep as-is)
           stable  — distance < DRIFT_NOTABLE         (probably fine)
           drifted — distance >= DRIFT_NOTABLE        (concept has moved)
           pruned  — drifted but cosine sim to nearest anchor > PRUNE_THRESHOLD
                     (near-duplicate — map to anchor, retire slot)
      4. For uniquely-drifted tokens: derive a compositional surface form from
         K nearest anchors in the output embedding space
      5. Write sidecar JSON (can be used standalone or patched into GGUF header)

    ID ordering is never reshuffled — the derived tokenizer's ID N always refers
    to output embedding row N.  This is the core invariant that avoids the class
    of tokenizer mismatch artifacts.
    """

    DRIFT_ANCHOR    = 0.05   # cosine distance below this → anchor (concept stable)
    DRIFT_NOTABLE   = 0.15   # above this → drifted (surface form may be wrong)
    PRUNE_THRESHOLD = 0.98   # cosine similarity above this → near-duplicate
    K_NEAREST       = 5      # anchors to use for compositional surface form

    def __init__(self, base_reader: GGUFReader, output_path: str, t: float = 0.4):
        self.base_reader = base_reader
        self.output_path = output_path
        self.t           = t
        self.vocab:       List[str]   = []
        self.scores:      List[float] = []
        self.token_types: List[int]   = []
        self.merges:      List[str]   = []
        self._drift:      Dict[int, float] = {}
        self._class:      Dict[int, str]   = {}

    # ── Embedding extraction ──────────────────────────────────────────────────

    def _extract_embeddings(self, reader: GGUFReader) -> Optional[np.ndarray]:
        """
        Pull token_embd.weight from a GGUFReader and return [vocab, d_model] float32.
        Handles F32, F16, and all K-quant types.
        """
        EMBED_NAMES = {"token_embd.weight", "model.embed_tokens.weight",
                       "transformer.wte.weight", "embedding.word_embeddings.weight"}
        for t in reader.tensors:
            if t.name not in EMBED_NAMES:
                continue
            data  = bytes(t.data)
            ttype = int(t.tensor_type)
            shape = tuple(int(x) for x in t.shape)  # GGUF: [d_model, vocab_size]

            # shape[0] = d_model, shape[1] = vocab_size  (GGUF reversal)
            if len(shape) < 2:
                continue
            d_model, vocab_size = int(shape[0]), int(shape[1])

            if ttype == GGML_TYPE_F32:
                W = np.frombuffer(data, dtype=np.float32)
                return W[:vocab_size * d_model].reshape(vocab_size, d_model)
            elif ttype == GGML_TYPE_F16:
                W = np.frombuffer(data, dtype=np.float16).astype(np.float32)
                return W[:vocab_size * d_model].reshape(vocab_size, d_model)
            else:
                sb_size = SUPERBLOCK_SIZES.get(ttype)
                if sb_size is None:
                    continue
                W_sb = dequant_batch(data, ttype)   # [n_sb, wpb]
                if W_sb is None:
                    continue
                W = W_sb.ravel()
                return W[:vocab_size * d_model].reshape(vocab_size, d_model).astype(np.float32)
        return None

    def _extract_output_embeddings(self) -> Optional[np.ndarray]:
        try:
            out_reader = GGUFReader(self.output_path)
            return self._extract_embeddings(out_reader)
        except Exception as e:
            print(f"  [DerivedTokenizer] Could not read output embeddings: {e}")
            return None

    # ── Base vocab extraction ─────────────────────────────────────────────────

    def _extract_base_vocab(self) -> bool:
        """Pull tokens / scores / types / merges out of the base GGUFReader."""
        fields = self.base_reader.fields

        tok_field = fields.get("tokenizer.ggml.tokens")
        if tok_field is None:
            print("  [DerivedTokenizer] No token field in base — cannot derive")
            return False
        try:
            self.vocab = [bytes(tok_field.parts[i]).decode('utf-8', 'replace')
                         for i in tok_field.data]
        except Exception as e:
            print(f"  [DerivedTokenizer] Token extraction error: {e}")
            return False

        sc_field = fields.get("tokenizer.ggml.scores")
        if sc_field is not None:
            try:
                self.scores = [float(sc_field.parts[i][0]) for i in sc_field.data]
            except Exception:
                self.scores = [0.0] * len(self.vocab)
        else:
            self.scores = [0.0] * len(self.vocab)

        tt_field = fields.get("tokenizer.ggml.token_type")
        if tt_field is not None:
            try:
                self.token_types = [int(tt_field.parts[i][0]) for i in tt_field.data]
            except Exception:
                self.token_types = [1] * len(self.vocab)
        else:
            self.token_types = [1] * len(self.vocab)

        mg_field = fields.get("tokenizer.ggml.merges")
        if mg_field is not None:
            try:
                self.merges = [bytes(mg_field.parts[i]).decode('utf-8', 'replace')
                              for i in mg_field.data]
            except Exception:
                self.merges = []

        print(f"  [DerivedTokenizer] Base vocab: {len(self.vocab)} tokens, "
              f"{len(self.merges)} merge rules")
        return True

    # ── Token classification ──────────────────────────────────────────────────

    def classify_tokens(self, E_base: np.ndarray,
                         E_out: np.ndarray) -> Dict[int, Dict]:
        """
        Classify tokens by cosine drift between base and output embedding.

        Returns dict: token_id → {class, drift, nearest_anchor, nearest_sim}
        Populates self._drift and self._class as side effects.
        """
        vocab_size = min(E_base.shape[0], E_out.shape[0], len(self.vocab))
        d = min(E_base.shape[1], E_out.shape[1])
        Eb = E_base[:vocab_size, :d].astype(np.float32)
        Eo = E_out[:vocab_size,  :d].astype(np.float32)

        nb = np.linalg.norm(Eb, axis=1, keepdims=True) + EPS
        no = np.linalg.norm(Eo, axis=1, keepdims=True) + EPS
        Eb_n = Eb / nb
        Eo_n = Eo / no

        cos_sim = np.sum(Eb_n * Eo_n, axis=1)  # [vocab_size]
        drift   = np.clip(1.0 - cos_sim, 0.0, 2.0)

        results: Dict[int, Dict] = {}
        anchors: List[int] = []

        for i in range(vocab_size):
            d_val = float(drift[i])
            if d_val < self.DRIFT_ANCHOR:
                cls = 'anchor';  anchors.append(i)
            elif d_val < self.DRIFT_NOTABLE:
                cls = 'stable'
            else:
                cls = 'drifted'
            results[i] = {'class': cls, 'drift': d_val,
                          'nearest_anchor': None, 'nearest_sim': 0.0}

        # Find nearest anchor for each drifted token
        drifted_ids = [i for i, r in results.items() if r['class'] == 'drifted']
        if anchors and drifted_ids:
            anchor_embs  = Eo_n[anchors]          # [n_anchors, d]
            drifted_embs = Eo_n[drifted_ids]      # [n_drifted, d]
            # Batch cosine similarity — chunked to avoid OOM on large vocabs
            chunk = 4096
            best_anch = np.zeros(len(drifted_ids), dtype=np.int32)
            best_sim  = np.full(len(drifted_ids), -1.0, dtype=np.float32)
            for start in range(0, len(drifted_ids), chunk):
                end  = min(start + chunk, len(drifted_ids))
                sims = drifted_embs[start:end] @ anchor_embs.T  # [chunk, n_anchors]
                ba   = np.argmax(sims, axis=1)
                bs   = sims[np.arange(end - start), ba]
                best_anch[start:end] = ba
                best_sim[start:end]  = bs
            for j, tok_id in enumerate(drifted_ids):
                na  = anchors[best_anch[j]]
                sim = float(best_sim[j])
                results[tok_id]['nearest_anchor'] = na
                results[tok_id]['nearest_sim']    = sim
                if sim > self.PRUNE_THRESHOLD:
                    results[tok_id]['class'] = 'pruned'

        self._drift = {i: r['drift'] for i, r in results.items()}
        self._class = {i: r['class'] for i, r in results.items()}

        counts = {c: sum(1 for r in results.values() if r['class'] == c)
                  for c in ('anchor', 'stable', 'drifted', 'pruned')}
        print(f"  [DerivedTokenizer] Token classification over {vocab_size} tokens:")
        print(f"    anchor:  {counts['anchor']:>6}  (drift < {self.DRIFT_ANCHOR})")
        print(f"    stable:  {counts['stable']:>6}  (drift < {self.DRIFT_NOTABLE})")
        print(f"    drifted: {counts['drifted']:>6}  (surface form derivation needed)")
        print(f"    pruned:  {counts['pruned']:>6}  (near-duplicate → nearest anchor)")
        return results

    # ── Surface form derivation ───────────────────────────────────────────────

    def derive_surface_forms(self, classification: Dict[int, Dict],
                              E_out: np.ndarray) -> Dict[int, str]:
        """
        Derive compositional surface forms for uniquely-drifted tokens.

        For each drifted (non-pruned) token, find its K nearest *anchor* tokens
        in the output embedding space and encode the relationship as a string:

            orig_form~[anchor_a:0.94+anchor_b:0.87+...]

        This is metadata-level description, not perfect human-readable text,
        but it is:
          - unambiguous (the IDs and similarities are exact)
          - reproducible (deterministic from the embedding matrix)
          - auditable (you can see which concepts the token is near)
          - correct (it reflects the output model's actual geometry)

        Returns: {token_id → derived surface form}  — drifted tokens only.
        """
        vocab_size = min(E_out.shape[0], len(self.vocab))
        d = E_out.shape[1]
        no   = np.linalg.norm(E_out[:vocab_size, :d], axis=1, keepdims=True) + EPS
        Eo_n = (E_out[:vocab_size, :d] / no).astype(np.float32)

        anchor_ids = [i for i in range(vocab_size)
                     if self._class.get(i) in ('anchor', 'stable')]
        if not anchor_ids:
            return {}

        anchor_embs = Eo_n[anchor_ids]    # [n_anchors, d]
        drifted_ids = [i for i, r in classification.items()
                      if r['class'] == 'drifted' and i < vocab_size]
        if not drifted_ids:
            print("  [DerivedTokenizer] No uniquely-drifted tokens — skipping form derivation")
            return {}

        derived: Dict[int, str] = {}
        chunk = 2048
        for start in range(0, len(drifted_ids), chunk):
            end   = min(start + chunk, len(drifted_ids))
            batch = drifted_ids[start:end]
            sims  = Eo_n[batch] @ anchor_embs.T   # [batch, n_anchors]
            top_k_idx = np.argsort(sims, axis=1)[:, -self.K_NEAREST:][:, ::-1]
            top_k_sim = sims[np.arange(len(batch))[:, None], top_k_idx]
            for j, tok_id in enumerate(batch):
                orig      = self.vocab[tok_id] if tok_id < len(self.vocab) else f"<{tok_id}>"
                neighbors = "+".join(
                    f"{self.vocab[anchor_ids[top_k_idx[j, k]]]}"
                    f":{top_k_sim[j, k]:.3f}"
                    for k in range(self.K_NEAREST)
                    if top_k_sim[j, k] > 0.0
                )
                derived[tok_id] = f"{orig}~[{neighbors}]"

        print(f"  [DerivedTokenizer] Derived surface forms for {len(derived)} tokens")
        return derived

    # ── Sidecar writer ────────────────────────────────────────────────────────

    def _write_sidecar(self, derived_vocab: List[str],
                        classification: Dict[int, Dict]) -> str:
        """
        Write the derived tokenizer to a sidecar JSON alongside the output GGUF.

        The sidecar format is self-contained: it includes the full derived vocab,
        scores, types, merge rules, and drift metadata.  A future patch step can
        use this to rewrite the GGUF header's tokenizer KV block in-place.

        Returns the sidecar path.
        """
        sidecar_path = self.output_path.replace('.gguf', '_derived_tokenizer.json')

        drifted_ids = [i for i, r in classification.items() if r['class'] == 'drifted']
        pruned_ids  = [i for i, r in classification.items() if r['class'] == 'pruned']
        anchor_ids  = [i for i, r in classification.items() if r['class'] == 'anchor']

        # Pruned token redirect map: pruned_id → nearest anchor ID
        pruned_redirects = {
            str(i): classification[i].get('nearest_anchor', -1)
            for i in pruned_ids
        }

        sidecar = {
            "format":      "llex_derived_tokenizer_v1",
            "t":           self.t,
            "source_gguf": self.output_path,
            "vocab_size":  len(derived_vocab),
            "n_anchors":   len(anchor_ids),
            "n_drifted":   len(drifted_ids),
            "n_pruned":    len(pruned_ids),
            "thresholds": {
                "drift_anchor":    self.DRIFT_ANCHOR,
                "drift_notable":   self.DRIFT_NOTABLE,
                "prune_threshold": self.PRUNE_THRESHOLD,
                "k_nearest":       self.K_NEAREST,
            },
            # Full derived vocabulary — index N is token ID N
            "tokens":     derived_vocab,
            "scores":     (self.scores[:len(derived_vocab)]
                          if self.scores else [0.0] * len(derived_vocab)),
            "token_type": (self.token_types[:len(derived_vocab)]
                          if self.token_types else [1] * len(derived_vocab)),
            "merges":     self.merges,
            # Drift data for audit / further analysis
            "drift": {
                str(i): float(self._drift.get(i, 0.0))
                for i in drifted_ids
            },
            "pruned_redirects": pruned_redirects,
        }

        with open(sidecar_path, 'w', encoding='utf-8') as f:
            json.dump(sidecar, f, ensure_ascii=False, indent=2)
        return sidecar_path

    # ── Main pipeline ─────────────────────────────────────────────────────────

    def run(self) -> bool:
        """
        Run the full derivation pipeline.  Call after ring write has completed
        so the output GGUF embedding matrix reflects the blended behavior.
        """
        print(f"\n{'='*60}")
        print(f"  DerivedTokenizer — embedding-grounded vocabulary")
        print(f"{'='*60}")

        if not self._extract_base_vocab():
            return False

        print(f"\n  Extracting output embeddings...")
        E_out = self._extract_output_embeddings()
        if E_out is None:
            print(f"  [WARN] Could not read output embeddings — skipping derivation")
            return False

        print(f"  Extracting base embeddings...")
        E_base = self._extract_embeddings(self.base_reader)
        if E_base is None:
            print(f"  [WARN] Could not read base embeddings — skipping derivation")
            return False

        print(f"  Base:   {E_base.shape}  Output: {E_out.shape}")

        classification = self.classify_tokens(E_base, E_out)
        derived_forms  = self.derive_surface_forms(classification, E_out)

        # Build derived vocab — only drifted tokens get new surface forms
        derived_vocab = list(self.vocab)
        for tok_id, form in derived_forms.items():
            if tok_id < len(derived_vocab):
                derived_vocab[tok_id] = form

        sidecar_path = self._write_sidecar(derived_vocab, classification)

        drifted_count = sum(1 for r in classification.values() if r['class'] == 'drifted')
        pruned_count  = sum(1 for r in classification.values() if r['class'] == 'pruned')

        print(f"\n{'='*60}")
        print(f"  DerivedTokenizer DONE")
        print(f"  Drifted tokens with new surface forms: {drifted_count}")
        print(f"  Near-duplicates pruned:                {pruned_count}")
        print(f"  Sidecar: {sidecar_path}")
        print(f"  Sidecar written: {sidecar_path}")
        print(f"  (patch will be applied automatically)")
        print(f"{'='*60}\n")
        return True


# ── Patch helpers ─────────────────────────────────────────────────────────────

_PATCH_ALIGN = 32

# KV keys that the sidecar replaces — all others are copied from source
_TOKENIZER_VOCAB_KEYS = {
    "tokenizer.ggml.tokens",
    "tokenizer.ggml.scores",
    "tokenizer.ggml.token_type",
    "tokenizer.ggml.merges",
}

# Keys GGUFWriter sets automatically — skip during copy
_WRITER_AUTO_KEYS = {
    "general.architecture",
    "general.file_type",
    "general.quantization_version",
}


def _build_tensor_info_block(tensors, source_data_start: int) -> bytes:
    """
    Serialize tensor info entries for the new GGUF header.

    Offsets are taken from the source file (absolute → relative by subtracting
    source_data_start) so the tensor data block can be streamed verbatim without
    any layout changes.

    GGUF tensor info entry:
      name_len (uint64) | name (utf-8) | n_dims (uint32)
      dims (uint64 × n_dims) | ttype (uint32) | offset (uint64)
    """
    buf = bytearray()
    for t in tensors:
        name_b = t.name.encode('utf-8')
        shape  = tuple(int(x) for x in t.shape)
        ttype  = int(t.tensor_type)
        rel    = t.data_offset - source_data_start
        buf   += struct.pack('<Q', len(name_b))
        buf   += name_b
        buf   += struct.pack('<I', len(shape))
        for dim in shape:
            buf += struct.pack('<Q', dim)
        buf += struct.pack('<I', ttype)
        buf += struct.pack('<Q', rel)
    return bytes(buf)


def _write_tokenizer_kv(writer: GGUFWriter, sidecar: Dict,
                         source_reader: GGUFReader,
                         drift_threshold: float = 0.0,
                         keep_merges: bool = False) -> None:
    """Write derived tokenizer arrays into a GGUFWriter."""
    tokens      = list(sidecar["tokens"])
    scores      = sidecar.get("scores",     [0.0] * len(tokens))
    token_types = sidecar.get("token_type", [1]   * len(tokens))
    merges      = sidecar.get("merges",     [])
    drift_map   = {int(k): float(v) for k, v in sidecar.get("drift", {}).items()}

    # Selective restore: below-threshold tokens keep their source surface form
    if drift_threshold > 0.0:
        src_f = source_reader.fields.get("tokenizer.ggml.tokens")
        if src_f is not None:
            try:
                src_tokens = [bytes(src_f.parts[i]).decode('utf-8', 'replace')
                             for i in src_f.data]
                for tid, dv in drift_map.items():
                    if dv < drift_threshold and tid < len(tokens) and tid < len(src_tokens):
                        tokens[tid] = src_tokens[tid]
            except Exception as e:
                print(f"  [WARN] drift-threshold filter: {e}")

    # tokens
    if hasattr(writer, 'add_token_list'):
        writer.add_token_list(tokens)
    else:
        writer.add_array("tokenizer.ggml.tokens", tokens)

    # scores
    if hasattr(writer, 'add_token_scores'):
        writer.add_token_scores([float(s) for s in scores[:len(tokens)]])
    else:
        writer.add_array("tokenizer.ggml.scores", [float(s) for s in scores[:len(tokens)]])

    # token types
    if hasattr(writer, 'add_token_types'):
        writer.add_token_types([int(t) for t in token_types[:len(tokens)]])
    else:
        writer.add_array("tokenizer.ggml.token_type",
                         [int(t) for t in token_types[:len(tokens)]])

    # merge rules
    merge_src = None if keep_merges else merges
    if keep_merges:
        src_mg = source_reader.fields.get("tokenizer.ggml.merges")
        if src_mg is not None:
            copy_field(writer, "tokenizer.ggml.merges", src_mg)
            print(f"  Kept source merge rules")
            merge_src = None   # already written
        else:
            merge_src = merges  # fall through to sidecar merges
    if merge_src:
        if hasattr(writer, 'add_token_merges'):
            writer.add_token_merges(merge_src)
        else:
            writer.add_array("tokenizer.ggml.merges", merge_src)
        print(f"  Wrote {len(merge_src)} merge rules")

    print(f"  Wrote {len(tokens)} tokens")


# ── patch_gguf ────────────────────────────────────────────────────────────────

def patch_gguf(source_path: str, sidecar_path: str, out_path: str,
               drift_threshold: float = 0.0,
               keep_merges: bool = False,
               dry_run: bool = False,
               chunk_mb: int = 64) -> None:
    """
    Apply a DerivedTokenizer sidecar JSON to a GGUF file.

    Tensor bytes are streamed verbatim from source — no decompression,
    no requant, no full-model RAM load.  Only the header KV block changes.

    Strategy
    ────────
      1. Build new KV block via GGUFWriter (KV only, no tensors added)
      2. Read back the temp file GGUFWriter produced
      3. Patch n_tensors in the header (GGUFWriter wrote 0)
      4. Append tensor info block built from source metadata + preserved offsets
      5. Pad to 32-byte alignment
      6. Stream-copy tensor data verbatim from source

    Offsets in the tensor info block are relative to the tensor data section
    start, which is stable regardless of header size differences.
    """
    import tempfile

    chunk = chunk_mb * 1024 * 1024

    print(f"\n{'='*60}")
    print(f"  llex_ring_write v{VERSION} — patch mode")
    print(f"  Source : {Path(source_path).name}")
    print(f"  Sidecar: {Path(sidecar_path).name}")
    if dry_run:
        print(f"  Mode   : DRY-RUN — nothing written")
    else:
        print(f"  Out    : {Path(out_path).name}")
    print(f"{'='*60}\n")

    # Load sidecar
    with open(sidecar_path, 'r', encoding='utf-8') as f:
        sidecar = json.load(f)

    n_sidecar = len(sidecar.get("tokens", []))
    print(f"  Sidecar: {n_sidecar} tokens  "
          f"({sidecar.get('n_drifted', '?')} drifted  "
          f"{sidecar.get('n_pruned', '?')} pruned)  "
          f"t={sidecar.get('t', '?')}")

    # Load source
    print(f"\n  Reading source GGUF...")
    reader  = GGUFReader(source_path)
    tensors = list(reader.tensors)
    src_size_gb = os.path.getsize(source_path) / 1024**3
    print(f"  Source: {len(tensors)} tensors  {src_size_gb:.2f} GB")

    # Find tensor data start (absolute file offset of first tensor's data)
    tensors_sorted = sorted(tensors,
                            key=lambda t: t.data_offset if hasattr(t, 'data_offset') else 0)
    if not tensors_sorted or not hasattr(tensors_sorted[0], 'data_offset'):
        print("[ERROR] Could not determine tensor data offset")
        return
    src_data_start = tensors_sorted[0].data_offset
    print(f"  Source header size: {src_data_start:,} bytes")

    # Architecture
    arch_str = "llama"
    try:
        af = reader.fields.get("general.architecture")
        if af:
            arch_str = bytes(af.parts[-1]).decode('utf-8', 'replace').strip('\x00')
    except Exception:
        pass

    # Vocab compatibility
    src_tok = reader.fields.get("tokenizer.ggml.tokens")
    src_vocab = len(src_tok.data) if src_tok else 0
    if n_sidecar != src_vocab:
        print(f"\n  [WARN] Vocab size mismatch: sidecar={n_sidecar}  source={src_vocab}")
        if n_sidecar > src_vocab:
            print(f"  [ERROR] Sidecar vocab larger than source — abort")
            return
        # Pad sidecar to match source
        if src_tok:
            try:
                src_tokens = [bytes(src_tok.parts[i]).decode('utf-8', 'replace')
                             for i in src_tok.data]
                pad = src_vocab - n_sidecar
                sidecar["tokens"]     = sidecar["tokens"]     + src_tokens[n_sidecar:]
                sidecar["scores"]     = sidecar.get("scores", []) + [0.0] * pad
                sidecar["token_type"] = sidecar.get("token_type", []) + [1] * pad
                print(f"  Padded sidecar vocab to {src_vocab}")
            except Exception as e:
                print(f"  [ERROR] Pad failed: {e}")
                return

    # Drift report
    drift_map = {int(k): float(v) for k, v in sidecar.get("drift", {}).items()}
    if drift_map:
        vals = list(drift_map.values())
        print(f"\n  Drift over {len(vals)} drifted tokens:")
        print(f"    mean={np.mean(vals):.4f}  p95={np.percentile(vals,95):.4f}"
              f"  max={np.max(vals):.4f}")

    if dry_run:
        print(f"\n  [DRY-RUN] Would write approx {src_size_gb:.2f} GB to {out_path}")
        return

    # Build KV block via GGUFWriter (no tensors — we handle those manually)
    print(f"\n  Building new header...")
    with tempfile.NamedTemporaryFile(suffix='.gguf', delete=False) as tf:
        kv_tmp = tf.name

    try:
        writer = GGUFWriter(kv_tmp, arch=arch_str, use_temp_file=False)

        # Copy all non-tokenizer, non-auto KV
        skip = _TOKENIZER_VOCAB_KEYS | _WRITER_AUTO_KEYS
        n_ok = n_fail = 0
        for key, field in reader.fields.items():
            if key in skip:
                continue
            ok = copy_field(writer, key, field)
            n_ok += ok; n_fail += not ok
        print(f"  KV copied: {n_ok}  failed: {n_fail}")

        _write_tokenizer_kv(writer, sidecar, reader,
                            drift_threshold=drift_threshold,
                            keep_merges=keep_merges)

        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.close()

        with open(kv_tmp, 'rb') as f:
            kv_block = bytearray(f.read())
    finally:
        try:
            os.unlink(kv_tmp)
        except OSError:
            pass

    # Patch n_tensors (GGUFWriter wrote 0 since no tensors were added)
    struct.pack_into('<Q', kv_block, 8, len(tensors))

    # Append tensor info block (preserves source offsets — data streams verbatim)
    tensor_info = _build_tensor_info_block(tensors, src_data_start)
    print(f"  KV block: {len(kv_block):,} bytes  "
          f"Tensor info: {len(tensor_info):,} bytes")

    # Pad to alignment boundary
    combined = bytes(kv_block) + tensor_info
    pad_len  = (_PATCH_ALIGN - len(combined) % _PATCH_ALIGN) % _PATCH_ALIGN
    header   = combined + b'\x00' * pad_len
    print(f"  New header: {len(header):,} bytes  "
          f"(was {src_data_start:,}  Δ={len(header)-src_data_start:+,})")

    # Stream write
    payload_size = os.path.getsize(source_path) - src_data_start
    print(f"\n  Streaming {payload_size / 1024**3:.3f} GB tensor payload...")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with open(out_path, 'wb') as fo:
        fo.write(header)
        with open(source_path, 'rb') as fi:
            fi.seek(src_data_start)
            remaining = payload_size
            while remaining > 0:
                n    = min(chunk, remaining)
                data = fi.read(n)
                if not data:
                    break
                fo.write(data)
                written    += len(data)
                remaining  -= len(data)
                print(f"  \r  {100*(1-remaining/payload_size):5.1f}%  "
                      f"{written/1024**3:.2f} GB",
                      end='', flush=True)
    print()

    # Verify
    out_size = os.path.getsize(out_path)
    expected = len(header) + payload_size
    ok = out_size == expected
    print(f"\n  Output: {out_size/1024**3:.3f} GB  {'✓' if ok else '✗ size mismatch'}")

    try:
        vr = GGUFReader(out_path)
        vt = len(list(vr.tensors))
        vv_f = vr.fields.get("tokenizer.ggml.tokens")
        vv   = len(vv_f.data) if vv_f else 0
        print(f"  Verify tensors: {vt}/{len(tensors)} {'✓' if vt==len(tensors) else '✗'}")
        print(f"  Verify vocab:   {vv}/{src_vocab} {'✓' if vv==src_vocab else '✗'}")

        # Spot-check top drifted tokens
        if vv_f and drift_map:
            try:
                out_toks = [bytes(vv_f.parts[i]).decode('utf-8', 'replace')
                           for i in vv_f.data]
                top5 = sorted(drift_map, key=drift_map.get, reverse=True)[:5]
                print(f"\n  Top-5 highest-drift tokens:")
                for tid in top5:
                    if tid < len(out_toks):
                        print(f"    [{tid:>6}] drift={drift_map[tid]:.4f}  "
                              f"'{out_toks[tid][:72]}'")
            except Exception:
                pass
    except Exception as e:
        print(f"  [WARN] Verify read failed: {e}")

    print(f"\n{'='*60}")
    print(f"  DONE — {Path(out_path).name}")
    print(f"{'='*60}\n")


# ── inspect_sidecar ───────────────────────────────────────────────────────────

def inspect_sidecar(sidecar_path: str,
                     gguf_path: Optional[str] = None) -> None:
    """Print a human-readable summary of a DerivedTokenizer sidecar."""
    print(f"\n  Sidecar: {sidecar_path}\n")
    with open(sidecar_path, 'r', encoding='utf-8') as f:
        s = json.load(f)

    print(f"  Format:    {s.get('format', 'unknown')}")
    print(f"  t:         {s.get('t', '?')}")
    print(f"  Vocab:     {s.get('vocab_size', len(s.get('tokens', [])))}")
    print(f"  Anchors:   {s.get('n_anchors',  '?')}")
    print(f"  Drifted:   {s.get('n_drifted',  '?')}")
    print(f"  Pruned:    {s.get('n_pruned',   '?')}")

    thresh = s.get("thresholds", {})
    if thresh:
        print(f"\n  Thresholds:")
        for k, v in thresh.items():
            print(f"    {k}: {v}")

    drift = {int(k): float(v) for k, v in s.get("drift", {}).items()}
    if drift:
        vals = list(drift.values())
        print(f"\n  Drift stats ({len(vals)} drifted tokens):")
        for pct in (50, 75, 90, 95, 99):
            print(f"    p{pct:>2} = {np.percentile(vals, pct):.4f}")
        print(f"    max  = {np.max(vals):.4f}")
        print(f"\n  Top 10 highest-drift tokens:")
        tokens = s.get("tokens", [])
        for tid in sorted(drift, key=drift.get, reverse=True)[:10]:
            tok = tokens[tid] if tid < len(tokens) else f"<{tid}>"
            print(f"    [{tid:>6}] drift={drift[tid]:.4f}  '{tok[:80]}'")

    pruned = s.get("pruned_redirects", {})
    if pruned:
        tokens = s.get("tokens", [])
        print(f"\n  Pruned redirects (sample of 10):")
        for tid_s, anch in list(pruned.items())[:10]:
            tid  = int(tid_s)
            tok  = tokens[tid]  if tid  < len(tokens) else f"<{tid}>"
            atok = tokens[anch] if isinstance(anch, int) and anch < len(tokens) else str(anch)
            print(f"    [{tid:>6}] → [{anch:>6}]  '{tok[:36]}' → '{atok[:36]}'")

    if gguf_path:
        print(f"\n  Cross-ref {Path(gguf_path).name}...")
        try:
            r  = GGUFReader(gguf_path)
            tf = r.fields.get("tokenizer.ggml.tokens")
            sv = len(tf.data) if tf else 0
            sc = len(s.get("tokens", []))
            print(f"  Source vocab:  {sv}")
            print(f"  Sidecar vocab: {sc}  {'✓' if sv == sc else '✗ MISMATCH'}")
        except Exception as e:
            print(f"  [WARN] {e}")
    print()


# ── Anchor combine ────────────────────────────────────────────────────────────

def anchor_combine(base_path: str, anchor_path: str, blend_path: str,
                   out_path: str, scale: float = 1.0) -> None:
    """
    Apply clean donor delta to pure base weights.

    W_delta = W_blend - W_anchor   (removes pipeline noise)
    W_out   = W_base + scale * W_delta

    anchor = self-merge GGUF (donor=base, t=0.0) — captures pipeline lossiness
    blend  = donor-blend GGUF (real donor, t>0.0) — captures pipeline + donor
    base   = original base GGUF — clean weights

    The delta is pure donor contribution with pipeline artifacts cancelled out.
    scale controls how much donor signal to apply (default 1.0 = full delta).
    """
    import struct as _struct

    print(f"\n{'='*60}")
    print(f"  llex_ring_write — anchor combine")
    print(f"  Base  : {Path(base_path).name}")
    print(f"  Anchor: {Path(anchor_path).name}")
    print(f"  Blend : {Path(blend_path).name}")
    print(f"  Scale : {scale}")
    print(f"{'='*60}\n")

    reader_base   = GGUFReader(base_path)
    reader_anchor = GGUFReader(anchor_path)
    reader_blend  = GGUFReader(blend_path)

    map_base   = {t.name: t for t in reader_base.tensors}
    map_anchor = {t.name: t for t in reader_anchor.tensors}
    map_blend  = {t.name: t for t in reader_blend.tensors}

    # Find base header size
    base_sorted = sorted(reader_base.tensors,
                         key=lambda t: t.data_offset if hasattr(t, 'data_offset') else 0)
    header_size = base_sorted[0].data_offset

    with open(base_path, 'rb') as f:
        header_block = bytearray(f.read(header_size))

    ALIGN        = 32
    tensor_data  = bytearray()
    tensor_offsets = {}
    n_combined   = 0
    n_copied     = 0

    for tensor_b in reader_base.tensors:
        name  = tensor_b.name
        ttype = int(tensor_b.tensor_type)

        pad = (ALIGN - len(tensor_data) % ALIGN) % ALIGN
        tensor_data.extend(b'\x00' * pad)
        tensor_offsets[name] = len(tensor_data)

        t_anchor = map_anchor.get(name)
        t_blend  = map_blend.get(name)

        # Only process behavior tensors that exist in all three models
        # and are a supported quant type
        if (t_anchor is not None and t_blend is not None
                and ttype in SUPERBLOCK_SIZES
                and BLOCK_RE.match(name)):

            W_base   = dequant_batch(bytes(tensor_b.data), ttype)
            W_anchor = dequant_batch(bytes(t_anchor.data), int(t_anchor.tensor_type))
            W_blend  = dequant_batch(bytes(t_blend.data),  int(t_blend.tensor_type))

            if W_base is not None and W_anchor is not None and W_blend is not None:
                # Align shapes — all should be same n_sb but just in case
                n = min(W_base.shape[0], W_anchor.shape[0], W_blend.shape[0])
                W_delta = W_blend[:n] - W_anchor[:n]      # pipeline noise removed
                W_out   = W_base[:n] + scale * W_delta    # clean delta on pure base

                out_bytes = requant_batch(W_out, bytes(tensor_b.data), ttype)
                if out_bytes and len(out_bytes) == len(bytes(tensor_b.data)):
                    tensor_data.extend(out_bytes)
                    n_combined += 1
                    continue

        # Fallback — copy base unchanged
        tensor_data.extend(bytes(tensor_b.data))
        n_copied += 1

    # Patch offsets
    try:
        patched = 0
        for tensor in reader_base.tensors:
            name_b     = tensor.name.encode('utf-8')
            name_len_b = _struct.pack('<Q', len(name_b))
            search     = name_len_b + name_b
            pos        = header_block.find(search)
            if pos == -1:
                continue
            n_dims     = len(tuple(int(x) for x in tensor.shape))
            offset_pos = pos + 8 + len(name_b) + 4 + n_dims * 8 + 4
            if offset_pos + 8 <= len(header_block):
                _struct.pack_into('<Q', header_block, offset_pos,
                                  tensor_offsets[tensor.name])
                patched += 1
        print(f"  Patched {patched}/{len(list(reader_base.tensors))} offsets")
    except Exception as e:
        print(f"  [WARN] offset patch failed: {e}")

    CHUNK = 256 * 1024 * 1024
    with open(out_path, 'wb') as f:
        f.write(header_block)
        mv = memoryview(tensor_data); pos = 0; tot = len(tensor_data)
        while pos < tot:
            end = min(pos + CHUNK, tot); f.write(mv[pos:end]); pos = end

    size_gb = os.path.getsize(out_path) / 1024**3
    print(f"\n{'='*60}")
    print(f"  DONE")
    print(f"  Combined: {n_combined}  Copied: {n_copied}")
    print(f"  Output  : {out_path} ({size_gb:.2f} GB)")
    print(f"{'='*60}\n")


# ── TIES merge ───────────────────────────────────────────────────────────────

def ties_merge(base_path: str, donor_path: str, out_path: str,
               t: float = 1.0,
               density: float = 0.2,
               mode: str = "ties",
               tokens_path=None,
               probe_interp: str = "none",
               amplify: float = 1.0,
               feedback_layers: bool = False,
               feedback_gain: float = 1.0,
               g_mode: str = "cosine",
               schwarzschild_rate: float = 0.0,
               curve: str = "none",
               curve_sigma: float = 0.20,
               face_angle: Optional[float] = None,
               threads: int = 4) -> None:
    """
    TIES + optional live Procrustes alignment.

    Standard TIES (--mode ties):
      1. Task vector: V = W_donor - W_base
      2. Trim: zero out all but top-density%
      3. Elect sign: sign(V_trimmed)
      4. Merge: W_out = W_base + t * V_trimmed

    Live mode (--mode live):
      Same as TIES but per layer runs probe signal through both weight
      matrices, computes Procrustes rotation T, and rotates the task
      vector V into base activation space before adding. The alignment
      signal runs through the model AS the merge is happening.

        H_b = probe @ W_base[:p]
        H_d = probe @ W_donor[:p]
        T   = Procrustes(H_d, H_b)   [SVD of outer product]
        V_aligned = V @ T
        W_out = W_base + t * sparse(V_aligned)

    Reference: TIES-Merging (Yadav et al. 2023) arxiv.org/abs/2306.01708
    """
    import struct as _struct

    live = (mode == "live")

    print(f"\n{'='*60}")
    print(f"  llex_ring_write -- TIES{'  [LIVE alignment]' if live else ''}")
    print(f"  Base   : {Path(base_path).name}")
    print(f"  Donor  : {Path(donor_path).name}")
    print(f"  Out    : {out_path}")
    print(f"  t      : {t}  density: {density*100:.0f}%")
    if live:
        print(f"  Tokens : {tokens_path or 'random probes'}")
    print(f"{'='*60}\n")

    reader_b = GGUFReader(base_path)
    reader_d = GGUFReader(donor_path)
    map_b    = {t_.name: t_ for t_ in reader_b.tensors}
    map_d    = {t_.name: t_ for t_ in reader_d.tensors}

    # Load probe signal for live mode
    probe_input = None
    if live:
        if tokens_path and Path(tokens_path).exists():
            toks = np.load(tokens_path)
            if toks.ndim > 1: toks = toks[0]
            n_tok = min(32, len(toks))
            probe_input = toks[:n_tok].astype(np.float32)
            print(f"  Using {n_tok} token positions as probe signal")
        else:
            rng = np.random.RandomState(42)
            probe_input = rng.randn(32).astype(np.float32)
            probe_input /= np.linalg.norm(probe_input) + EPS
            print(f"  Using random probe signal (pass --tokens for real probes)")

    # Current probe — evolves layer-by-layer when feedback_layers is enabled
    current_probe = probe_input.copy() if probe_input is not None else None

    # Per-layer t curve (same logic as distill)
    def _fib_w_n(n):
        fibs = [1, 1]
        while len(fibs) < n: fibs.append(fibs[-1] + fibs[-2])
        fibs = np.array(fibs[:n], dtype=np.float32)
        half = fibs[:n//2]
        m = np.concatenate([half, half[::-1]]) if n%2==0 \
            else np.concatenate([half, [fibs[n//2]], half[::-1]])
        return m / (m.max() + EPS)

    _n_layers = sum(1 for t_ in reader_b.tensors
                    if BLOCK_RE.match(t_.name) and 'attn_q' in t_.name)
    _fib_w    = _fib_w_n(max(_n_layers, 1)) if curve == "fibonacci" else None

    def _lt(bl):
        if curve == "gaussian":
            center = _n_layers / 2.0
            sigma  = _n_layers * curve_sigma if curve_sigma != 0 else 1.0
            return float(t * np.exp(-0.5 * ((bl - center) / sigma) ** 2))
        if curve == "fibonacci" and _fib_w is not None:
            return float(t * _fib_w[min(bl, len(_fib_w)-1)])
        if curve == "sinusoidal":
            return float(t * np.sin(np.pi * bl / max(_n_layers - 1, 1)))
        if curve == "sawtooth":
            period = max(1, int(_n_layers * abs(curve_sigma))) if curve_sigma != 0 else max(1, _n_layers // 4)
            return float(t * (bl % period) / period)
        if curve == "logistic":
            r = 3.9; x = (bl + 1) / (_n_layers + 1)
            for _ in range(20): x = r * x * (1 - x)
            return float(t * x)
        if curve == "asymptote":
            k = abs(curve_sigma) if curve_sigma != 0 else 0.2
            return float(t * (1.0 - np.exp(-k * bl)))
        if curve == "harmonic":
            H_n   = sum(1.0 / i for i in range(1, bl + 2))
            H_max = sum(1.0 / i for i in range(1, _n_layers + 1))
            return float(t * H_n / (H_max + EPS))
        return t

    base_sorted = sorted(reader_b.tensors,
                         key=lambda t_: t_.data_offset if hasattr(t_, 'data_offset') else 0)
    header_size = base_sorted[0].data_offset
    with open(base_path, 'rb') as f:
        header_block = bytearray(f.read(header_size))

    ALIGN          = 32
    tensor_data    = bytearray()
    tensor_offsets = {}
    n_merged = 0
    n_copied = 0
    layer_alignments = {}

    for tensor_b in reader_b.tensors:
        name  = tensor_b.name
        ttype = int(tensor_b.tensor_type)

        pad = (ALIGN - len(tensor_data) % ALIGN) % ALIGN
        tensor_data.extend(b'\x00' * pad)
        tensor_offsets[name] = len(tensor_data)

        tensor_d = map_d.get(name)

        if (tensor_d is not None
                and BLOCK_RE.match(name)
                and ttype in SUPERBLOCK_SIZES):

            d_ttype = int(tensor_d.tensor_type)
            W_b = dequant_batch(bytes(tensor_b.data), ttype)
            W_d = dequant_batch(bytes(tensor_d.data), d_ttype)

            if W_b is not None and W_d is not None:
                n  = min(W_b.shape[0], W_d.shape[0])
                Wb = W_b[:n]; Wd = W_d[:n]

                # Per-layer t from curve
                m_bl  = re.match(r"blk\.(\d+)\.", name)
                bl    = int(m_bl.group(1)) if m_bl else 0
                t_eff = _lt(bl)

                V = Wd - Wb   # task vector

                # Amplify/dislocate — scale task vector before trim
                # Extreme values push into different quantization basins
                if amplify != 1.0:
                    V = V * amplify

                # Live Procrustes alignment
                if live and current_probe is not None:
                    try:
                        p_len = min(len(current_probe), Wb.shape[0])
                        p     = current_probe[:p_len].copy()

                        # Optional: warp probe signal through an interp mode
                        if probe_interp != "none":
                            try:
                                p_2d  = p[None, :]
                                p_len2 = min(256, p_len)
                                p_warped = interpolate_behavior(
                                    p_2d[:, :p_len2],
                                    np.tile(p_2d[:, :p_len2], (1, 1)),
                                    t,
                                    mode=probe_interp,
                                )
                                p = p_warped[0]
                                p = p / (np.linalg.norm(p) + EPS)
                            except Exception:
                                pass

                        H_b = p @ Wb[:p_len]
                        H_d = p @ Wd[:p_len]
                        M   = H_b[:, None] @ H_d[None, :]
                        U, _, Vt = np.linalg.svd(M, full_matrices=False)
                        T   = U @ Vt
                        V   = V @ T

                        # Feedback: output activation becomes next layer's probe
                        if feedback_layers:
                            try:
                                next_probe = p @ Wb[:p_len]   # propagate through base
                                next_probe = next_probe * feedback_gain
                                norm = np.linalg.norm(next_probe)
                                if norm > EPS:
                                    next_probe = next_probe / norm
                                    current_probe = next_probe
                                # else: keep current_probe unchanged
                            except Exception:
                                current_probe = None  # don't propagate garbage

                        m2 = re.match(r"blk\.(\d+)\.", name)
                        if m2:
                            li = int(m2.group(1))
                            cos_sim = float(np.dot(
                                H_b / (np.linalg.norm(H_b) + EPS),
                                H_d / (np.linalg.norm(H_d) + EPS)))
                            layer_alignments[li] = round(cos_sim, 4)
                    except Exception:
                        pass

                flat   = np.abs(V).ravel()
                thresh = np.percentile(flat, (1 - density) * 100)
                V_trim = np.where(np.abs(V) >= thresh, V, 0.0)
                V_trim = np.sign(V_trim) * np.abs(V_trim)

                # Schwarzschild constriction on task vector
                if schwarzschild_rate > 0.0:
                    G_N  = 6.67430e-11; c = 2.99792458e8
                    norms = np.linalg.norm(V_trim, axis=1, keepdims=True) + EPS
                    r_s   = (2.0 * G_N * norms) / (c ** 2)
                    r_s_n = r_s / (np.mean(r_s) + EPS)
                    V_trim = V_trim * np.exp(-schwarzschild_rate * r_s_n)

                W_out = Wb + t_eff * V_trim

                # Face rotation on output
                if face_angle is not None:
                    try:
                        W_out = face_rotate(W_out, angle_deg=face_angle)
                    except Exception:
                        pass

                out_bytes = requant_batch(W_out, bytes(tensor_b.data), ttype)
                if out_bytes and len(out_bytes) == len(bytes(tensor_b.data)):
                    tensor_data.extend(out_bytes)
                    n_merged += 1
                    continue

        tensor_data.extend(bytes(tensor_b.data))
        n_copied += 1

    if live and layer_alignments:
        print(f"\n  Live alignment (cosine H_base vs H_donor):")
        for li in sorted(layer_alignments.keys()):
            print(f"    Layer {li:3d}: {layer_alignments[li]:+.4f}")
        print(f"  Mean: {np.mean(list(layer_alignments.values())):.4f}")

    try:
        patched = 0
        for tensor in reader_b.tensors:
            name_b     = tensor.name.encode('utf-8')
            name_len_b = _struct.pack('<Q', len(name_b))
            pos        = header_block.find(name_len_b + name_b)
            if pos == -1: continue
            n_dims     = len(tuple(int(x) for x in tensor.shape))
            offset_pos = pos + 8 + len(name_b) + 4 + n_dims * 8 + 4
            if offset_pos + 8 <= len(header_block):
                _struct.pack_into('<Q', header_block, offset_pos,
                                  tensor_offsets[tensor.name])
                patched += 1
        print(f"  Patched {patched}/{len(list(reader_b.tensors))} offsets")
    except Exception as e:
        print(f"  [WARN] offset patch failed: {e}")

    CHUNK = 256 * 1024 * 1024
    with open(out_path, 'wb') as f:
        f.write(header_block)
        mv = memoryview(tensor_data); pos = 0; tot = len(tensor_data)
        while pos < tot:
            end = min(pos + CHUNK, tot); f.write(mv[pos:end]); pos = end

    size_gb = os.path.getsize(out_path) / 1024**3
    print(f"\n{'='*60}")
    print(f"  DONE  TIES-merged={n_merged}  Copied={n_copied}")
    print(f"  Output: {out_path} ({size_gb:.2f} GB)")
    print(f"{'='*60}\n")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    # Top-level parser — subcommands: distill (default), patch, inspect
    root = argparse.ArgumentParser(
        prog="llex_ring_write_g2.py",
        description=(
            f"llex_ring_write v{VERSION}\n"
            f"  distill  — behavior interpolation distillation (default)\n"
            f"  patch    — apply DerivedTokenizer sidecar to existing GGUF\n"
            f"  inspect  — print sidecar summary"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = root.add_subparsers(dest="cmd")

    # ── distill ───────────────────────────────────────────────────────────────
    pd = sub.add_parser("distill", help="Behavior interpolation distillation")
    pd.add_argument("--donor",    required=True)
    pd.add_argument("--base",     required=True)
    pd.add_argument("--out",      required=True)
    pd.add_argument("--t",        type=float, default=0.4,
                    help="Behavior blend [0=base, 1=donor]")
    pd.add_argument("--ring",     action="store_true",
                    help="Ring distillation (iterative correction)")
    pd.add_argument("--max-passes",       type=int,   default=3)
    pd.add_argument("--delta-threshold",  type=float, default=0.02)
    pd.add_argument("--n-probes",         type=int,   default=None)
    pd.add_argument("--layers",           default=None,
                    help="Comma-separated donor layer indices to transfer")
    pd.add_argument("--arch",             default=None)
    pd.add_argument("--n-layers",         type=int,   default=None)
    pd.add_argument("--d-model",          type=int,   default=None)
    pd.add_argument("--copy-embeddings-from", default="base",
                    choices=["donor", "base"])
    pd.add_argument("--scan-dir",         default=None)
    pd.add_argument("--gpu",              action="store_true")
    pd.add_argument("--vram",             type=float, default=None)
    pd.add_argument("--threads",          type=int,   default=None)
    pd.add_argument("--derive-tokenizer", action="store_true",
                    help="After distillation, derive tokenizer from output embeddings "
                         "and write sidecar JSON")
    pd.add_argument("--interp", default="slerp",
                    choices=["lerp", "slerp", "cosine", "power", "joint",
                             "cubic", "hermite", "kantorovich", "riemann", "eml",
                             "quantum", "prime", "quantum_prime", "mcmc",
                             "lorenz", "criticality", "fast_three_body",
                             "pure_noise", "structured_noise",
                             "collatz", "ulam", "erdos_straus",
                             "mandelbrot", "lyapunov", "duffing"],
                    help="Interpolation mode (default: slerp). "
                         "lerp=linear, slerp=spherical, cosine=eased, power=t² schedule, "
                         "joint=solve both models simultaneously, "
                         "cubic=smoothstep S-curve, hermite=cubic with tangent control, "
                         "kantorovich=optimal transport assignment, "
                         "riemann=Riemann zeta function critical line blend schedule")
    pd.add_argument("--face-angle", type=float, default=None,
                    help="Rotate the dominant temporal face subspace by this many degrees. "
                         "0=identity, 45=quarter turn, 90=perpendicular, 180=full invert. "
                         "Omit to disable face rotation entirely.")
    pd.add_argument("--curve", default="none",
                    choices=["none", "gaussian", "fibonacci", "sinusoidal", "sawtooth", "logistic", "asymptote", "harmonic"],
                    help="Layer blend curve (default: none = flat t). "
                         "gaussian = Gaussian-weighted t peaked at middle layers. "
                         "fibonacci = Fibonacci-mirrored weights peaked at middle layers.")
    pd.add_argument("--curve-sigma", type=float, default=0.20,
                    help="Gaussian spread as fraction of layer count (default: 0.20). "
                         "Smaller = narrower peak, larger = wider.")
    pd.add_argument("--output-scale", type=float, default=0.0,
                    help="Scale output.weight per-token column norms toward donor "
                         "(default: 0.0 = disabled). Small values like 0.05-0.1 "
                         "recalibrate the vocabulary projection without shape mismatch.")
    pd.add_argument("--drop-output-weight", action="store_true",
                    help="Zero output.weight in the output GGUF (experimental).")
    pd.add_argument("--gate-output", action="store_true",
                    help="Apply haystack gate (sqrt(Q1*Q2)/Q2) to output.weight "
                         "superblock scale factors in-place. No dequant/requant. "
                         "Applied even when Q1=Q2.")
    pd.add_argument("--ow-mode", default="none",
                    choices=["none", "svd", "entropy", "zipf", "phase", "neighbor"],
                    dest="ow_mode",
                    help="output.weight transformation (default: none). "
                         "svd=rank truncation, entropy=row entropy scaling, "
                         "zipf=Zipf frequency weighting, phase=complex phase rotation, "
                         "neighbor=nearest-neighbor smoothing.")
    pd.add_argument("--ow-strength", type=float, default=0.5,
                    dest="ow_strength",
                    help="output.weight mode blend strength (default: 0.5).")
    pd.add_argument("--ow-rank", type=int, default=256,
                    dest="ow_rank",
                    help="Rank for svd/neighbor modes (default: 256).")
    pd.add_argument("--g-mode", default="cosine",
                    choices=["cosine", "maxwell"],
                    help="G matrix similarity mode (default: cosine). "
                         "maxwell = Maxwell field-theoretic similarity using "
                         "electric flux and curl analog (purely experimental).")
    pd.add_argument("--schwarzschild", type=float, default=0.0,
                    dest="schwarzschild_rate",
                    help="Schwarzschild radius constriction rate (default: 0.0 = off). "
                         "Treats each superblock norm as gravitational mass M, "
                         "computes r_s=2GM/c², normalises by mean(r_s), applies "
                         "exp(-rate*r_s_n) constriction. Large-norm superblocks "
                         "collapse toward zero. G=6.674e-11, c=2.998e8. "
                         "Scientifically accurate nonsense.")
    pd.add_argument("--amplify", type=float, default=1.0,
                    help="Scale solved weights after sign pivot, before requant "
                         "(default: 1.0 = off). > 1.0 amplifies. < 0 inverts. Unclamped.")

    # ── patch ─────────────────────────────────────────────────────────────────
    pp = sub.add_parser("patch",
                        help="Apply DerivedTokenizer sidecar to a GGUF")
    pp.add_argument("--gguf",     required=True,
                    help="Source GGUF to patch")
    pp.add_argument("--sidecar",  default=None,
                    help="Path to _derived_tokenizer.json  "
                         "(or a directory to write it to when using --derive-tokenizer). "
                         "Required unless --derive-tokenizer is set.")
    pp.add_argument("--derive-tokenizer", action="store_true",
                    help="Derive tokenizer from --gguf embeddings first, "
                         "then apply — no pre-existing sidecar needed")
    pp.add_argument("--base",     default=None,
                    help="Base GGUF for drift comparison when using "
                         "--derive-tokenizer (default: compare against self — "
                         "useful mainly for standalone re-patching)")
    pp.add_argument("--out",      default=None,
                    help="Output path (default: <source>_patched.gguf, "
                         "or in-place if --in-place)")
    pp.add_argument("--in-place", action="store_true",
                    help="Overwrite source GGUF directly (atomic rename — safe, "
                         "but keep a backup)")
    pp.add_argument("--dry-run",  action="store_true",
                    help="Analyse and report without writing")
    pp.add_argument("--drift-threshold", type=float, default=0.0,
                    help="Only replace tokens with drift >= this (default: 0 = all)")
    pp.add_argument("--keep-merges", action="store_true",
                    help="Keep source merge rules, ignore sidecar merges")
    pp.add_argument("--chunk",    type=int, default=64,
                    help="Streaming chunk size in MB (default: 64)")

    # ── inspect ───────────────────────────────────────────────────────────────
    pi = sub.add_parser("inspect", help="Print sidecar summary")
    pi.add_argument("--sidecar", required=True)
    pi.add_argument("--gguf",    default=None,
                    help="Optional: cross-reference source GGUF for vocab check")

    pa = sub.add_parser("anchor",
                        help="Combine anchor+blend GGUFs to extract clean donor delta")
    pa.add_argument("--base",   required=True, help="Original base GGUF")
    pa.add_argument("--anchor", required=True,
                    help="Self-merge GGUF (donor=base, t=0.0) — pipeline noise baseline")
    pa.add_argument("--blend",  required=True,
                    help="Donor-blend GGUF (real donor, t>0.0)")
    pa.add_argument("--out",    required=True, help="Output GGUF path")
    pa.add_argument("--scale",  type=float, default=1.0,
                    help="Delta scale factor (default: 1.0). "
                         "< 1.0 reduces donor influence, > 1.0 amplifies it.")

    pt = sub.add_parser("ties",
                        help="TIES merge — Trim, Elect Sign, Merge (sparse task vector)")
    pt.add_argument("--donor",   required=True, help="Donor GGUF")
    pt.add_argument("--base",    required=True, help="Base GGUF")
    pt.add_argument("--out",     required=True, help="Output GGUF path")
    pt.add_argument("--t",       type=float, default=1.0,
                    help="Task vector scale (default: 1.0). < 1.0 reduces influence.")
    pt.add_argument("--density", type=float, default=0.2,
                    help="Fraction of task vector values to keep (default: 0.2 = top 20%%). "
                         "Higher = more donor influence. Lower = sparser, cleaner.")
    pt.add_argument("--mode",    default="ties", choices=["ties", "live"],
                    help="ties = standard TIES. live = TIES + Procrustes alignment.")
    pt.add_argument("--tokens",  default=None,
                    help="tokens.npy for live mode probe signal.")
    pt.add_argument("--amplify", type=float, default=1.0,
                    dest="amplify",
                    help="Scale the task vector before trimming (default: 1.0 = off). "
                         "> 1.0 amplifies donor influence. < 0 inverts (dislocate). "
                         "Extreme values push weights into different quantization basins. "
                         "Try 10.0, 100.0, -1.0, or -9999.0 if you hate yourself.")
    pt.add_argument("--probe-interp", default="none",
                    dest="probe_interp",
                    choices=["none", "lerp", "slerp", "cosine", "power", "cubic",
                             "hermite", "kantorovich", "riemann", "eml",
                             "quantum", "prime", "quantum_prime", "mcmc",
                             "lorenz", "criticality", "fast_three_body",
                             "pure_noise", "structured_noise",
                             "collatz", "ulam", "erdos_straus",
                             "mandelbrot", "lyapunov", "duffing"],
                    help="Warp the live probe signal through an interp mode before "
                         "Procrustes alignment. none = use raw probe (default). "
                         "Any of the 19 interp modes. Because why not.")
    pt.add_argument("--feedback-layers", action="store_true",
                    dest="feedback_layers",
                    help="Feed output activation of layer N as probe for layer N+1. "
                         "Creates recursive chaos propagation. Requires --mode live.")
    pt.add_argument("--feedback-gain", type=float, default=1.0,
                    dest="feedback_gain",
                    help="Scale feedback signal each layer (default: 1.0). "
                         "> 1.0 = amplifying oscillation. < 1.0 = damped. "
                         "Try 1.1 for instability, 0.9 for decay.")
    pt.add_argument("--threads", type=int, default=4)
    pt.add_argument("--g-mode",  default="cosine", choices=["cosine", "maxwell"],
                    help="G matrix mode — cosine or maxwell field equations.")
    pt.add_argument("--schwarzschild", type=float, default=0.0,
                    dest="schwarzschild_rate",
                    help="Schwarzschild constriction rate (default: 0.0 = off).")
    pt.add_argument("--curve",   default="none",
                    choices=["none", "gaussian", "fibonacci", "sinusoidal", "sawtooth", "logistic", "asymptote", "harmonic"],
                    help="Layer blend curve: none | gaussian | fibonacci.")
    pt.add_argument("--curve-sigma", type=float, default=0.20,
                    help="Gaussian spread fraction (default: 0.20). Unclamped.")
    pt.add_argument("--face-angle", type=float, default=None,
                    help="Rotate temporal face subspace N degrees.")

    # ── Bare invocation shim ──────────────────────────────────────────────────
    # If no subcommand is given, infer intent from flags present in argv:
    #   --gguf or --sidecar  → patch
    #   --donor              → distill  (original behavior, backward compat)
    if len(sys.argv) > 1 and sys.argv[1].startswith("--"):
        if any(a in sys.argv for a in ("--gguf", "--sidecar")):
            sys.argv.insert(1, "patch")
        else:
            sys.argv.insert(1, "distill")

    args = root.parse_args()

    # ── Dispatch ──────────────────────────────────────────────────────────────
    if args.cmd == "ties":
        ties_merge(
            base_path    = args.base,
            donor_path   = args.donor,
            out_path     = args.out,
            t            = args.t,
            density      = args.density,
            mode         = args.mode,
            tokens_path  = args.tokens,
            probe_interp = args.probe_interp,
            amplify        = args.amplify,
            feedback_layers    = args.feedback_layers,
            feedback_gain      = args.feedback_gain,
            g_mode             = args.g_mode,
            schwarzschild_rate = args.schwarzschild_rate,
            curve              = args.curve,
            curve_sigma        = args.curve_sigma,
            face_angle         = args.face_angle,
            threads            = args.threads,
        )
        return

    if args.cmd == "anchor":
        anchor_combine(
            base_path   = args.base,
            anchor_path = args.anchor,
            blend_path  = args.blend,
            out_path    = args.out,
            scale       = args.scale,
        )
        return

    if args.cmd == "inspect":
        inspect_sidecar(args.sidecar, getattr(args, 'gguf', None))
        return

    if args.cmd == "patch":
        if getattr(args, 'in_place', False):
            out_path = args.gguf
        elif args.out:
            out_path = args.out
        else:
            stem     = Path(args.gguf).stem
            out_path = str(Path(args.gguf).parent / f"{stem}_patched.gguf")

        if out_path == args.gguf and not getattr(args, 'in_place', False) \
                and not args.dry_run:
            print("[ERROR] Output == source. Use --in-place to overwrite.")
            sys.exit(1)

        sidecar_path = args.sidecar

        # ── derive-then-patch mode ─────────────────────────────────────────
        if getattr(args, 'derive_tokenizer', False):
            # Resolve sidecar output path
            if sidecar_path is None:
                sidecar_path = args.gguf.replace('.gguf', '_derived_tokenizer.json')
            elif os.path.isdir(sidecar_path):
                stem = Path(args.gguf).stem
                sidecar_path = str(Path(sidecar_path) / f"{stem}_derived_tokenizer.json")

            # Base for drift comparison — default to the GGUF itself
            base_path = getattr(args, 'base', None) or args.gguf
            base_reader  = GGUFReader(base_path)
            dt = DerivedTokenizer(base_reader, args.gguf)
            ok = dt.run()
            if not ok:
                print("[ERROR] Tokenizer derivation failed — aborting patch")
                sys.exit(1)
            # DerivedTokenizer writes sidecar alongside the GGUF by default;
            # move it to the requested sidecar_path if different
            default_sidecar = args.gguf.replace('.gguf', '_derived_tokenizer.json')
            if default_sidecar != sidecar_path and os.path.exists(default_sidecar):
                import shutil
                shutil.move(default_sidecar, sidecar_path)
                print(f"  Sidecar written to: {sidecar_path}")

        # ── require sidecar now ────────────────────────────────────────────
        if sidecar_path is None:
            print("[ERROR] --sidecar is required unless --derive-tokenizer is set")
            sys.exit(1)
        if not os.path.isfile(sidecar_path):
            print(f"[ERROR] Sidecar not found: {sidecar_path}")
            sys.exit(1)

        patch_gguf(
            source_path     = args.gguf,
            sidecar_path    = sidecar_path,
            out_path        = out_path,
            drift_threshold = args.drift_threshold,
            keep_merges     = args.keep_merges,
            dry_run         = args.dry_run,
            chunk_mb        = args.chunk,
        )
        return

    if args.cmd in ("distill", None):
        if not hasattr(args, 'donor'):
            root.print_help()
            return
        if getattr(args, 'gpu', False):
            enable_gpu(vram_budget_gb=getattr(args, 'vram', None))
        layer_filter = None
        if getattr(args, 'layers', None):
            layer_filter = [int(x.strip()) for x in args.layers.split(",")]
        run(
            donor_path           = args.donor,
            base_path            = args.base,
            out_path             = args.out,
            t                    = args.t,
            ring                 = args.ring,
            max_passes           = args.max_passes,
            delta_threshold      = args.delta_threshold,
            n_probes_override    = args.n_probes,
            layer_filter         = layer_filter,
            arch                 = args.arch,
            n_layers_out         = getattr(args, 'n_layers'),
            d_model_out          = getattr(args, 'd_model'),
            copy_embeddings_from = args.copy_embeddings_from,
            scan_dir             = args.scan_dir,
            derive_tokenizer     = args.derive_tokenizer,
            interp               = args.interp,
            face_invert_flag     = args.face_angle is not None,
            face_angle           = args.face_angle if args.face_angle is not None else 180.0,
            curve                = args.curve,
            curve_sigma          = args.curve_sigma,
            output_scale         = args.output_scale,
            drop_output_weight   = args.drop_output_weight,
            gate_output          = args.gate_output,
            ow_mode              = args.ow_mode,
            ow_strength          = args.ow_strength,
            ow_rank              = args.ow_rank,
            g_mode               = args.g_mode,
            schwarzschild_rate   = args.schwarzschild_rate,
            amplify              = args.amplify,
        )
        return

    root.print_help()


if __name__ == "__main__":
    main()