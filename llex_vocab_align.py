#!/usr/bin/env python3
"""
llex_vocab_align.py — Vocabulary Drift Correction
===================================================

The missing piece.

PROBLEM
───────
Every merge we've run shifts the logit distribution in an unpredictable
direction. The merge process introduces drift — it moves the model's
token predictions away from both the base and donor distributions and
into a confused mixed space where nothing has high confidence.

Diagnostic evidence:
  Base Nanbeige:    \n at -0.06  (94% confidence, coherent)
  AgentFlow:         I at -0.51  (agentic response pattern)
  Gaussian blend:  stra at -1.82 (uncertain, neither model)

The blend isn't interpolating between the two distributions.
It's landing orthogonal to both.

SOLUTION
────────
Before running the merge, compute the drift analytically from the
full vocabulary maps of both models. After the merge, apply the
INVERSE of that drift to output.weight — pulling the distribution
back toward where it should be.

  1. Load both full vocab maps (token_id → string)
  2. Align vocabularies: for each base token, find nearest donor equivalent
  3. Compute expected logit shift per token from merge process
  4. Run the merge (externally)
  5. Apply inverse correction to output.weight rows

PIPELINE
────────
  Step 1 — Analyze (compute alignment + drift, don't touch models)
    python llex_vocab_align.py analyze ^
        --base  base.gguf ^
        --donor donor.gguf ^
        --out   vocab_alignment.json

  Step 2 — Merge (run whatever merge you want)
    python llex_ring_write_g2.py distill ... --out merged.gguf

  Step 3 — Correct (apply inverse drift to merged output.weight)
    python llex_vocab_align.py correct ^
        --merged    merged.gguf ^
        --alignment vocab_alignment.json ^
        --base      base.gguf ^
        --out       merged_corrected.gguf

  Or in one shot:
    python llex_vocab_align.py correct ^
        --merged    merged.gguf ^
        --base      base.gguf ^
        --donor     donor.gguf ^
        --out       merged_corrected.gguf

WHAT IT ACTUALLY DOES
─────────────────────
The correction works on output.weight — the [d_model, vocab_size]
matrix that maps hidden states to logit scores.

For each token in base vocab:
  - Find the semantically equivalent token in donor vocab
  - Compute what the merge did to that token's output.weight row
  - Compute the delta needed to move the logit toward donor's prediction
  - Apply a scaled correction to that row

The key: we don't need to run either model. The vocabulary string map
gives us the token correspondence. The output.weight rows tell us
the current logit geometry. The donor's output.weight rows tell us
where we want to go.

This is vocabulary-level coordinate system alignment — not weight
interpolation, not activation matching, not probe/solve. Just:
"here's where each token lives in donor space, move base's output
projection to match."

FLAGS — analyze
───────────────
  --base    str    Base GGUF
  --donor   str    Donor GGUF
  --out     str    Output alignment JSON
  --top-k   int    Token pairs to analyze in detail (default: 1000)

FLAGS — correct
───────────────
  --merged      str    Merged GGUF to correct
  --alignment   str    Alignment JSON from analyze step (or omit to recompute)
  --base        str    Base GGUF (required if --alignment not provided)
  --donor       str    Donor GGUF (required if --alignment not provided)
  --out         str    Output corrected GGUF
  --strength    float  Correction strength 0-1 (default: 0.5)
  --top-tokens  int    Only correct top-N tokens by drift magnitude (default: all)
"""

import os
import sys
import re
import json
import struct
import argparse
import datetime
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    from gguf import GGUFReader
except ImportError:
    print("[ERROR] pip install gguf")
    sys.exit(1)

try:
    from llama_cpp import Llama
except ImportError:
    print("[ERROR] pip install llama-cpp-python")
    sys.exit(1)

VERSION = "1.0.0"
EPS     = 1e-8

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


# ── Vocabulary extraction ─────────────────────────────────────────────────────

def extract_vocab(model_path: str) -> Dict[int, str]:
    """
    Extract full token vocabulary from a GGUF model.
    Returns {token_id: token_string}.
    Uses llama-cpp-python vocab_only mode — no weights loaded.
    """
    print(f"  Loading vocab from {Path(model_path).name}...")
    llm = Llama(model_path, vocab_only=True, verbose=False, n_ctx=32)
    vocab = {}
    n = llm.n_vocab()
    for i in range(n):
        try:
            s = llm.detokenize([i])
            vocab[i] = s.decode('utf-8', errors='replace')
        except Exception:
            vocab[i] = f"<unk_{i}>"
    print(f"  Extracted {len(vocab)} tokens")
    return vocab


def build_string_to_id(vocab: Dict[int, str]) -> Dict[str, int]:
    """Reverse map: token_string → token_id (first occurrence wins)."""
    rev = {}
    for tid, s in vocab.items():
        if s not in rev:
            rev[s] = tid
    return rev


# ── Output weight loading ─────────────────────────────────────────────────────

def _unpack_6bit_batch(arr: np.ndarray, count: int = 16) -> np.ndarray:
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


def dequant_output_weight(tensor) -> Optional[np.ndarray]:
    """
    Dequantize output.weight → float32 [d_model, vocab_size].
    GGUF shape is [d_model, vocab_size] — we keep that convention.
    """
    ttype = int(tensor.tensor_type)
    shape = tuple(int(x) for x in tensor.shape)
    data  = bytes(tensor.data)

    if ttype == GGML_TYPE_F32:
        return np.frombuffer(data, dtype=np.float32).reshape(shape)
    if ttype == GGML_TYPE_F16:
        return np.frombuffer(data, dtype=np.float16).astype(np.float32).reshape(shape)

    sb = SUPERBLOCK_SIZES.get(ttype)
    if sb is None:
        return None
    n   = len(data) // sb
    arr = np.frombuffer(data[:n * sb], dtype=np.uint8).reshape(n, sb)
    n_elem = shape[0] * shape[1]

    try:
        if ttype == GGML_TYPE_Q4_K:
            d    = arr[:, 0:2].copy().view(np.float16).reshape(n).astype(np.float32)
            dmin = arr[:, 2:4].copy().view(np.float16).reshape(n).astype(np.float32)
            d    = np.where(np.isfinite(d), d, 0.0)
            dmin = np.where(np.isfinite(dmin), dmin, 0.0)
            sc_r = _unpack_6bit_batch(arr[:, 4:16], 16)
            sc   = sc_r[:, :8].astype(np.float32) * (d[:, None] / 63.0)
            mn   = sc_r[:, 8:16].astype(np.float32) * (dmin[:, None] / 63.0)
            qb   = arr[:, 16:144]
            q    = np.empty((n, 256), dtype=np.float32)
            q[:, 0::2] = (qb & 0x0F).astype(np.float32)
            q[:, 1::2] = ((qb >> 4) & 0x0F).astype(np.float32)
            W = (sc[:, :, None] * q.reshape(n, 8, 32) - mn[:, :, None]).reshape(n * 256)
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
            W = (sc[:, :, None] * q.reshape(n, 16, 16)).reshape(n * 256)
        elif ttype == GGML_TYPE_Q8_0:
            d = arr[:, 0:2].copy().view(np.float16).reshape(n).astype(np.float32)
            d = np.where(np.isfinite(d), d, 0.0)
            q = arr[:, 2:34].copy().view(np.int8).astype(np.float32)
            W = (d[:, None] * q).reshape(n * 32)
        else:
            return None
        return W[:n_elem].reshape(shape).astype(np.float32)
    except Exception as e:
        print(f"  [WARN] dequant failed: {e}")
        return None


def load_output_weight(gguf_path: str) -> Optional[np.ndarray]:
    """Load output.weight from GGUF → [d_model, vocab_size] float32."""
    reader = GGUFReader(gguf_path)
    for t in reader.tensors:
        if t.name == "output.weight":
            return dequant_output_weight(t)
    return None


# ── Vocabulary alignment ──────────────────────────────────────────────────────

def align_vocabularies(
    base_vocab: Dict[int, str],
    donor_vocab: Dict[int, str],
    top_k: int = 1000,
) -> Dict:
    """
    Align base vocabulary to donor vocabulary.

    For each base token, find the nearest equivalent in donor vocab:
      1. Exact string match (best)
      2. Normalized string match (strip whitespace/case)
      3. Prefix/suffix match for subword tokens
      4. No match (token is base-specific)

    Returns alignment dict with match quality scores.
    """
    print(f"\n  Aligning vocabularies...")
    print(f"  Base vocab:  {len(base_vocab)} tokens")
    print(f"  Donor vocab: {len(donor_vocab)} tokens")

    donor_str_to_id = build_string_to_id(donor_vocab)
    donor_norm      = {s.strip().lower(): tid
                       for s, tid in donor_str_to_id.items()}

    alignment    = {}
    exact_hits   = 0
    norm_hits    = 0
    partial_hits = 0
    misses       = 0

    for base_id, base_str in base_vocab.items():
        # 1. Exact match
        if base_str in donor_str_to_id:
            alignment[base_id] = {
                "donor_id":   donor_str_to_id[base_str],
                "base_str":   base_str,
                "donor_str":  base_str,
                "match_type": "exact",
                "quality":    1.0,
            }
            exact_hits += 1
            continue

        # 2. Normalised match
        norm = base_str.strip().lower()
        if norm in donor_norm:
            did = donor_norm[norm]
            alignment[base_id] = {
                "donor_id":   did,
                "base_str":   base_str,
                "donor_str":  donor_vocab[did],
                "match_type": "normalized",
                "quality":    0.8,
            }
            norm_hits += 1
            continue

        # 3. Prefix match (subword tokens)
        best_did = None; best_q = 0.0
        stripped = base_str.strip()
        if len(stripped) >= 2:
            for d_str, did in donor_str_to_id.items():
                ds = d_str.strip()
                if len(ds) >= 2:
                    if ds.startswith(stripped) or stripped.startswith(ds):
                        q = min(len(stripped), len(ds)) / max(len(stripped), len(ds))
                        if q > best_q:
                            best_q = q; best_did = did

        if best_did is not None and best_q >= 0.5:
            alignment[base_id] = {
                "donor_id":   best_did,
                "base_str":   base_str,
                "donor_str":  donor_vocab[best_did],
                "match_type": "partial",
                "quality":    best_q * 0.6,
            }
            partial_hits += 1
            continue

        # 4. No match
        alignment[base_id] = {
            "donor_id":   None,
            "base_str":   base_str,
            "donor_str":  None,
            "match_type": "none",
            "quality":    0.0,
        }
        misses += 1

    print(f"  Exact:    {exact_hits:6d} ({exact_hits/len(base_vocab)*100:.1f}%)")
    print(f"  Normalized:{norm_hits:5d} ({norm_hits/len(base_vocab)*100:.1f}%)")
    print(f"  Partial:  {partial_hits:6d} ({partial_hits/len(base_vocab)*100:.1f}%)")
    print(f"  No match: {misses:6d} ({misses/len(base_vocab)*100:.1f}%)")

    return alignment


def compute_drift(
    base_ow:    np.ndarray,
    donor_ow:   np.ndarray,
    alignment:  Dict,
    top_k:      int = 5000,
) -> Dict:
    """
    Compute the drift introduced by the merge for each aligned token pair.

    For each (base_token, donor_token) pair with quality > 0:
      base_row  = base_ow[:, base_id]    [d_model]
      donor_row = donor_ow[:, donor_id]  [d_donor_model]

    The drift is the direction the merge needs to push base_row to
    align with donor_row (in the shared projection space).

    Since d_model may differ, we use cosine similarity and norm ratio
    to characterize the drift rather than direct vector subtraction.

    Returns per-token drift metrics.
    """
    print(f"\n  Computing drift for aligned token pairs...")

    # base_ow shape: [d_base, vocab_base]  or [vocab_base, d_base]?
    # GGUF stores [d_model, vocab] — rows = hidden dimensions, cols = tokens
    # We want to work with token rows: transpose to [vocab, d_model]
    if base_ow.shape[0] < base_ow.shape[1]:
        # shape is [d_model, vocab] — transpose
        B = base_ow.T    # [vocab_base, d_base]
        D = donor_ow.T   # [vocab_donor, d_donor]
    else:
        B = base_ow
        D = donor_ow

    d_base  = B.shape[1]
    d_donor = D.shape[1]
    d_min   = min(d_base, d_donor)

    drift_map = {}
    computed  = 0

    # Sort by quality, process top_k
    sorted_pairs = sorted(
        [(bid, info) for bid, info in alignment.items()
         if info["donor_id"] is not None and info["quality"] > 0.3],
        key=lambda x: x[1]["quality"],
        reverse=True,
    )[:top_k]

    for base_id, info in sorted_pairs:
        donor_id = info["donor_id"]
        quality  = info["quality"]

        if base_id >= B.shape[0] or donor_id >= D.shape[0]:
            continue

        b_row = B[base_id,  :d_min]
        d_row = D[donor_id, :d_min]

        b_norm = np.linalg.norm(b_row) + EPS
        d_norm = np.linalg.norm(d_row) + EPS

        cos_sim    = float(np.dot(b_row / b_norm, d_row / d_norm))
        norm_ratio = float(d_norm / b_norm)

        # Drift vector: direction from base to donor in shared subspace
        drift_vec = (d_row / d_norm) - (b_row / b_norm)
        drift_mag = float(np.linalg.norm(drift_vec))

        drift_map[base_id] = {
            "donor_id":   donor_id,
            "quality":    round(quality, 4),
            "cos_sim":    round(cos_sim, 4),
            "norm_ratio": round(norm_ratio, 4),
            "drift_mag":  round(drift_mag, 4),
            "base_str":   info["base_str"],
            "donor_str":  info["donor_str"],
        }
        computed += 1

    print(f"  Computed drift for {computed} token pairs")
    mean_cos = np.mean([v["cos_sim"]   for v in drift_map.values()])
    mean_mag = np.mean([v["drift_mag"] for v in drift_map.values()])
    print(f"  Mean cosine similarity: {mean_cos:.4f}")
    print(f"  Mean drift magnitude:   {mean_mag:.4f}")

    return drift_map


# ── Correction ────────────────────────────────────────────────────────────────

def apply_correction(
    merged_path: str,
    base_path:   str,
    donor_path:  str,
    out_path:    str,
    drift_map:   Dict,
    strength:    float = 0.5,
    top_tokens:  Optional[int] = None,
) -> None:
    """
    Apply inverse drift correction to merged output.weight.

    For each aligned token with drift info:
      merged_row = merged_ow[:, base_id]
      correction = strength * quality * drift_vec  (inverted drift)
      corrected_row = merged_row + correction

    This pulls each token's output projection toward the donor's
    corresponding token, weighted by match quality and strength.

    The correction is applied IN PLACE to output.weight by patching
    the scale factors of each superblock (same low-loss technique as
    the haystack gate — no full dequant/requant round-trip).
    """
    import struct as _struct

    print(f"\n  Applying drift correction...")
    print(f"  Strength: {strength}  Top tokens: {top_tokens or 'all'}")

    # Load merged output.weight
    print(f"  Loading merged output.weight...")
    merged_reader = GGUFReader(merged_path)
    merged_map    = {t.name: t for t in merged_reader.tensors}
    ow_tensor     = merged_map.get("output.weight")
    if ow_tensor is None:
        print("[ERROR] output.weight not found in merged GGUF")
        return

    # Load donor output.weight for correction targets
    print(f"  Loading donor output.weight...")
    donor_reader = GGUFReader(donor_path)
    donor_map    = {t.name: t for t in donor_reader.tensors}
    donor_ow_t   = donor_map.get("output.weight")
    if donor_ow_t is None:
        print("[ERROR] output.weight not found in donor GGUF")
        return

    W_merged = dequant_output_weight(ow_tensor)
    W_donor  = dequant_output_weight(donor_ow_t)

    if W_merged is None or W_donor is None:
        print("[ERROR] Could not dequantize output.weight")
        return

    print(f"  Merged OW: {W_merged.shape}  Donor OW: {W_donor.shape}")

    # Work in [vocab, d_model] space
    if W_merged.shape[0] < W_merged.shape[1]:
        Wm = W_merged.T.copy()   # [vocab, d_model]
        Wd = W_donor.T.copy()    # [vocab, d_donor]
    else:
        Wm = W_merged.copy()
        Wd = W_donor.copy()

    d_m   = Wm.shape[1]
    d_d   = Wd.shape[1]
    d_min = min(d_m, d_d)

    # Sort drift_map by drift magnitude, optionally limit
    sorted_tokens = sorted(drift_map.items(),
                           key=lambda x: x[1]["drift_mag"],
                           reverse=True)
    if top_tokens:
        sorted_tokens = sorted_tokens[:top_tokens]

    n_corrected = 0
    for base_id_str, info in sorted_tokens:
        base_id  = int(base_id_str)
        donor_id = info["donor_id"]
        quality  = info["quality"]

        if base_id >= Wm.shape[0] or donor_id >= Wd.shape[0]:
            continue

        m_row = Wm[base_id, :d_min]
        d_row = Wd[donor_id, :d_min]

        m_norm = np.linalg.norm(m_row) + EPS
        d_norm = np.linalg.norm(d_row) + EPS

        # Correction: move merged row toward donor row direction
        # weighted by match quality and correction strength
        correction = strength * quality * ((d_row / d_norm) - (m_row / m_norm))
        Wm[base_id, :d_min] = m_row + correction * m_norm

        n_corrected += 1

    print(f"  Corrected {n_corrected} token rows")

    # Write corrected model — copy base file, patch output.weight
    print(f"  Writing corrected GGUF...")

    base_reader = GGUFReader(base_path)
    base_map    = {t.name: t for t in base_reader.tensors}

    # Use merged file as template (header already correct)
    merged_sorted = sorted(merged_reader.tensors,
                           key=lambda t: t.data_offset
                           if hasattr(t, 'data_offset') else 0)
    header_size = merged_sorted[0].data_offset
    with open(merged_path, 'rb') as f:
        header_block = bytearray(f.read(header_size))

    ALIGN          = 32
    tensor_data    = bytearray()
    tensor_offsets = {}

    # Requantize corrected output.weight back to original type
    ttype = int(ow_tensor.tensor_type)
    shape = tuple(int(x) for x in ow_tensor.shape)

    # Convert back to [d_model, vocab] GGUF layout
    if Wm.shape[0] > Wm.shape[1]:
        W_corrected = Wm.T   # [d_model, vocab]
    else:
        W_corrected = Wm

    def _requant_f32(W):
        """Simple F32 requant — preserve full precision for output.weight."""
        return W.astype(np.float32).tobytes()

    def _requant_f16(W):
        return W.astype(np.float16).tobytes()

    for tensor in merged_reader.tensors:
        name = tensor.name
        pad  = (ALIGN - len(tensor_data) % ALIGN) % ALIGN
        tensor_data.extend(b'\x00' * pad)
        tensor_offsets[name] = len(tensor_data)

        if name == "output.weight":
            # Write corrected output.weight
            if ttype == GGML_TYPE_F32:
                tensor_data.extend(_requant_f32(W_corrected))
            elif ttype == GGML_TYPE_F16:
                tensor_data.extend(_requant_f16(W_corrected))
            else:
                # For quantized types: write as F32 (upcast)
                # output.weight correction needs precision
                tensor_data.extend(_requant_f32(W_corrected))
        else:
            tensor_data.extend(bytes(tensor.data))

    # Patch offsets
    patched = 0
    for tensor in merged_reader.tensors:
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

    print(f"  Patched {patched} offsets")

    # Note: output.weight type may change to F32 — update type in header
    # Find output.weight tensor info and patch its type field
    ow_name_b  = b"output.weight"
    ow_len_b   = _struct.pack('<Q', len(ow_name_b))
    ow_pos     = header_block.find(ow_len_b + ow_name_b)
    if ow_pos != -1:
        # type field is after: name_len(8) + name + n_dims(4) + dims(8*n_dims)
        n_dims_ow  = len(shape)
        type_pos   = ow_pos + 8 + len(ow_name_b) + 4 + n_dims_ow * 8
        if ttype not in (GGML_TYPE_F32, GGML_TYPE_F16):
            # Patch to F32
            _struct.pack_into('<I', header_block, type_pos, GGML_TYPE_F32)
            print(f"  Patched output.weight type: {ttype} → F32")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'wb') as f:
        f.write(header_block)
        f.write(tensor_data)

    size_gb = os.path.getsize(out_path) / 1024**3
    print(f"\n  Done: {out_path} ({size_gb:.2f} GB)")


# ── CLI ───────────────────────────────────────────────────────────────────────

def cmd_analyze(args):
    print(f"\n{'='*60}")
    print(f"  llex_vocab_align v{VERSION} — analyze")
    print(f"  Base  : {Path(args.base).name}")
    print(f"  Donor : {Path(args.donor).name}")
    print(f"{'='*60}")

    base_vocab  = extract_vocab(args.base)
    donor_vocab = extract_vocab(args.donor)

    alignment = align_vocabularies(base_vocab, donor_vocab, top_k=args.top_k)

    # Load output weights for drift computation
    print(f"\n  Loading output weights for drift computation...")
    base_ow  = load_output_weight(args.base)
    donor_ow = load_output_weight(args.donor)

    if base_ow is None or donor_ow is None:
        print("[WARN] Could not load output.weight from one or both models")
        print("       Saving alignment only (no drift map)")
        result = {
            "version":     VERSION,
            "base":        str(args.base),
            "donor":       str(args.donor),
            "base_vocab":  len(base_vocab),
            "donor_vocab": len(donor_vocab),
            "alignment":   alignment,
            "drift_map":   {},
            "date":        datetime.datetime.now().isoformat(),
        }
    else:
        print(f"  Base OW:  {base_ow.shape}")
        print(f"  Donor OW: {donor_ow.shape}")
        drift_map = compute_drift(base_ow, donor_ow, alignment, top_k=args.top_k)

        result = {
            "version":     VERSION,
            "base":        str(args.base),
            "donor":       str(args.donor),
            "base_vocab":  len(base_vocab),
            "donor_vocab": len(donor_vocab),
            "alignment":   {str(k): v for k, v in alignment.items()},
            "drift_map":   {str(k): v for k, v in drift_map.items()},
            "date":        datetime.datetime.now().isoformat(),
        }

    # Summary
    exact = sum(1 for v in alignment.values() if v["match_type"] == "exact")
    print(f"\n  Alignment summary:")
    print(f"    Exact matches:   {exact} ({exact/len(base_vocab)*100:.1f}%)")
    if "drift_map" in result and result["drift_map"]:
        dm = result["drift_map"]
        mean_cos = np.mean([v["cos_sim"] for v in dm.values()])
        mean_mag = np.mean([v["drift_mag"] for v in dm.values()])
        print(f"    Mean cos sim:    {mean_cos:.4f}")
        print(f"    Mean drift mag:  {mean_mag:.4f}")
        if mean_cos > 0.8:
            print(f"    Assessment: HIGH alignment — correction should be effective")
        elif mean_cos > 0.5:
            print(f"    Assessment: MODERATE alignment — partial correction expected")
        else:
            print(f"    Assessment: LOW alignment — vocabularies are very different")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"\n  Saved: {args.out}")
    print(f"{'='*60}\n")


def cmd_correct(args):
    print(f"\n{'='*60}")
    print(f"  llex_vocab_align v{VERSION} — correct")
    print(f"  Merged: {Path(args.merged).name}")
    print(f"  Out   : {args.out}")
    print(f"{'='*60}")

    # Load or compute drift map
    if args.alignment and Path(args.alignment).exists():
        print(f"\n  Loading alignment from {args.alignment}...")
        with open(args.alignment) as f:
            data = json.load(f)
        drift_map = {int(k): v for k, v in data.get("drift_map", {}).items()}
        base_path  = args.base  or data.get("base")
        donor_path = args.donor or data.get("donor")
        if not drift_map:
            print("[WARN] No drift map in alignment file — recomputing...")
            drift_map = None
    else:
        drift_map  = None
        base_path  = args.base
        donor_path = args.donor

    if drift_map is None:
        if not base_path or not donor_path:
            print("[ERROR] Need --base and --donor to compute drift map")
            sys.exit(1)
        print(f"\n  Computing drift map on the fly...")
        base_vocab  = extract_vocab(base_path)
        donor_vocab = extract_vocab(donor_path)
        alignment   = align_vocabularies(base_vocab, donor_vocab)
        base_ow     = load_output_weight(base_path)
        donor_ow    = load_output_weight(donor_path)
        if base_ow is None or donor_ow is None:
            print("[ERROR] Could not load output.weight")
            sys.exit(1)
        drift_map = compute_drift(base_ow, donor_ow, alignment)

    apply_correction(
        merged_path = args.merged,
        base_path   = base_path,
        donor_path  = donor_path,
        out_path    = args.out,
        drift_map   = drift_map,
        strength    = args.strength,
        top_tokens  = args.top_tokens,
    )
    print(f"{'='*60}\n")


def cmd_translatrix(args):
    """
    Build and apply the Translatrix — a linear map T from base token space
    to donor token space, derived from aligned vocabulary pairs.

    Instead of nudging individual rows, solve for the optimal T:
        output.weight_corrected = output.weight_base @ T

    T is found by least squares over all aligned token pairs:
        minimize ||W_base[base_ids, :d] @ T - W_donor[donor_ids, :d]||_F

    This is a single global solve that finds the best linear map between
    the two token spaces simultaneously, then applies it to the merged
    output.weight. No per-token strength tuning needed.
    """
    import struct as _struct

    print(f"\n{'='*60}")
    print(f"  llex_vocab_align v{VERSION} — translatrix")
    print(f"  Merged : {Path(args.merged).name}")
    print(f"  Out    : {args.out}")
    print(f"{'='*60}")

    # Load alignment
    if args.alignment and Path(args.alignment).exists():
        print(f"\n  Loading alignment from {args.alignment}...")
        with open(args.alignment) as f:
            data = json.load(f)
        alignment  = {int(k): v for k, v in data.get("alignment", {}).items()}
        base_path  = args.base  or data.get("base")
        donor_path = args.donor or data.get("donor")
    else:
        if not args.base or not args.donor:
            print("[ERROR] Need --base and --donor or --alignment")
            sys.exit(1)
        print(f"\n  Computing alignment on the fly...")
        base_vocab  = extract_vocab(args.base)
        donor_vocab = extract_vocab(args.donor)
        alignment   = align_vocabularies(base_vocab, donor_vocab)
        base_path   = args.base
        donor_path  = args.donor

    # Load output weights
    print(f"\n  Loading output weights...")
    print(f"  Base  : {Path(base_path).name}")
    print(f"  Donor : {Path(donor_path).name}")

    base_ow  = load_output_weight(base_path)
    donor_ow = load_output_weight(donor_path)
    merged_reader = GGUFReader(args.merged)
    merged_map    = {t.name: t for t in merged_reader.tensors}
    ow_tensor     = merged_map.get("output.weight")
    merged_ow     = dequant_output_weight(ow_tensor) if ow_tensor else None

    if base_ow is None or donor_ow is None or merged_ow is None:
        print("[ERROR] Could not load output.weight from one or more models")
        sys.exit(1)

    print(f"  Base OW   : {base_ow.shape}")
    print(f"  Donor OW  : {donor_ow.shape}")
    print(f"  Merged OW : {merged_ow.shape}")

    # Convert to [vocab, d_model] — rows = tokens
    def _to_vocab_rows(W):
        if W.shape[0] < W.shape[1]:
            return W.T.copy().astype(np.float32)
        return W.copy().astype(np.float32)

    B  = _to_vocab_rows(base_ow)    # [vocab_base, d_base]
    D  = _to_vocab_rows(donor_ow)   # [vocab_donor, d_donor]
    Wm = _to_vocab_rows(merged_ow)  # [vocab_base, d_merged]

    d_base   = B.shape[1]
    d_donor  = D.shape[1]
    d_merged = Wm.shape[1]
    d_shared = min(d_base, d_donor, d_merged)

    print(f"  Shared projection dim: {d_shared}")

    # Build training pairs from aligned tokens
    print(f"\n  Building translatrix training pairs...")
    base_rows   = []
    target_rows = []
    weights_lst = []

    min_quality = args.min_quality
    for base_id, info in alignment.items():
        if info["match_type"] == "none": continue
        if info["quality"] < min_quality: continue
        donor_id = info["donor_id"]
        if donor_id is None: continue
        if base_id >= B.shape[0] or donor_id >= D.shape[0]: continue

        base_rows.append(B[base_id, :d_shared])
        target_rows.append(D[donor_id, :d_shared])
        weights_lst.append(info["quality"])

    if len(base_rows) < 10:
        print(f"[ERROR] Only {len(base_rows)} training pairs — too few. "
              f"Lower --min-quality.")
        sys.exit(1)

    X = np.array(base_rows,   dtype=np.float32)   # [n_pairs, d_shared]
    Y = np.array(target_rows, dtype=np.float32)   # [n_pairs, d_shared]
    W = np.array(weights_lst, dtype=np.float32)   # [n_pairs]

    print(f"  Training pairs: {len(X)}")
    print(f"  Quality range:  {W.min():.3f} - {W.max():.3f}")

    # Weighted least squares: solve X @ T ≈ Y
    # Weight each pair by match quality
    # X_w = X * sqrt(W)[:, None], Y_w = Y * sqrt(W)[:, None]
    # Then solve X_w @ T = Y_w
    print(f"\n  Solving for translatrix T ({d_shared} x {d_shared})...")
    sw    = np.sqrt(W)[:, None]
    X_w   = X * sw
    Y_w   = Y * sw

    T, residuals, rank, sv = np.linalg.lstsq(X_w, Y_w, rcond=None)

    print(f"  Solve rank: {rank}/{d_shared}")
    print(f"  Singular values: min={sv.min():.4f}  max={sv.max():.4f}")

    # Measure fit quality
    Y_pred  = X @ T
    cos_sim = np.mean([
        float(np.dot(Y_pred[i] / (np.linalg.norm(Y_pred[i]) + EPS),
                     Y[i]        / (np.linalg.norm(Y[i])        + EPS)))
        for i in range(min(len(Y), 1000))
    ])
    print(f"  Fit cosine similarity: {cos_sim:.4f}")

    if cos_sim < 0.3:
        print(f"  [WARN] Low fit quality — translatrix may not help much")
    elif cos_sim > 0.7:
        print(f"  Good fit — translatrix should recalibrate output distribution")

    # Optionally constrain T toward orthogonal (Procrustes)
    if args.orthogonal:
        print(f"  Applying Procrustes orthogonalization...")
        U, _, Vt = np.linalg.svd(T, full_matrices=False)
        T = U @ Vt
        print(f"  T constrained to orthogonal (angles preserved, no scaling)")

    # Apply translatrix to merged output.weight
    print(f"\n  Applying translatrix to merged output.weight...")
    Wm_shared = Wm[:, :d_shared]
    Wm_rest   = Wm[:, d_shared:] if d_merged > d_shared else None

    # Blend: (1-strength)*Wm_shared + strength*(Wm_shared @ T)
    Wm_translated = (1.0 - args.strength) * Wm_shared + \
                    args.strength         * (Wm_shared @ T)

    if Wm_rest is not None:
        Wm_corrected = np.concatenate([Wm_translated, Wm_rest], axis=1)
    else:
        Wm_corrected = Wm_translated

    # Convert back to GGUF layout [d_model, vocab]
    if merged_ow.shape[0] < merged_ow.shape[1]:
        W_out_final = Wm_corrected.T
    else:
        W_out_final = Wm_corrected

    print(f"  Output weight shape: {W_out_final.shape}")

    # Write output GGUF
    print(f"\n  Writing output GGUF...")
    merged_sorted = sorted(merged_reader.tensors,
                           key=lambda t: t.data_offset
                           if hasattr(t, 'data_offset') else 0)
    header_size = merged_sorted[0].data_offset
    with open(args.merged, 'rb') as f:
        header_block = bytearray(f.read(header_size))

    ALIGN          = 32
    tensor_data    = bytearray()
    tensor_offsets = {}

    for tensor in merged_reader.tensors:
        name = tensor.name
        pad  = (ALIGN - len(tensor_data) % ALIGN) % ALIGN
        tensor_data.extend(b'\x00' * pad)
        tensor_offsets[name] = len(tensor_data)

        if name == "output.weight":
            tensor_data.extend(W_out_final.astype(np.float32).tobytes())
        else:
            tensor_data.extend(bytes(tensor.data))

    # Patch output.weight type to F32 in header
    ow_name_b  = b"output.weight"
    ow_len_b   = struct.pack('<Q', len(ow_name_b))
    ow_pos     = header_block.find(ow_len_b + ow_name_b)
    if ow_pos != -1:
        ttype_orig = int(ow_tensor.tensor_type)
        shape_ow   = tuple(int(x) for x in ow_tensor.shape)
        n_dims_ow  = len(shape_ow)
        type_pos   = ow_pos + 8 + len(ow_name_b) + 4 + n_dims_ow * 8
        struct.pack_into('<I', header_block, type_pos, GGML_TYPE_F32)

    # Patch offsets
    patched = 0
    for tensor in merged_reader.tensors:
        name_b     = tensor.name.encode('utf-8')
        name_len_b = struct.pack('<Q', len(name_b))
        pos        = header_block.find(name_len_b + name_b)
        if pos == -1: continue
        n_dims     = len(tuple(int(x) for x in tensor.shape))
        offset_pos = pos + 8 + len(name_b) + 4 + n_dims * 8 + 4
        if offset_pos + 8 <= len(header_block):
            struct.pack_into('<Q', header_block, offset_pos,
                             tensor_offsets[tensor.name])
            patched += 1
    print(f"  Patched {patched} offsets")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, 'wb') as f:
        f.write(header_block)
        f.write(tensor_data)

    size_gb = os.path.getsize(args.out) / 1024**3
    print(f"\n{'='*60}")
    print(f"  DONE")
    print(f"  Translatrix fit: {cos_sim:.4f}  Strength: {args.strength}")
    print(f"  Output: {args.out} ({size_gb:.2f} GB)")
    print(f"{'='*60}\n")


def cmd_reorder(args):
    """Reorder donor output.weight rows to match base vocabulary token order."""
    import struct as _struct

    print(f"\n{'='*60}")
    print(f"  llex_vocab_align v{VERSION} — reorder")
    print(f"  Donor : {Path(args.donor).name}")
    print(f"  Base  : {Path(args.base).name}")
    print(f"  Out   : {args.out}")
    print(f"{'='*60}")

    base_vocab  = extract_vocab(args.base)
    donor_vocab = extract_vocab(args.donor)
    base_str_to_id  = build_string_to_id(base_vocab)
    donor_str_to_id = build_string_to_id(donor_vocab)

    print(f"\n  Base vocab:  {len(base_vocab)} tokens")
    print(f"  Donor vocab: {len(donor_vocab)} tokens")

    print(f"\n  Loading output weights...")
    base_ow_mat  = load_output_weight(args.base)
    donor_ow_mat = load_output_weight(args.donor)

    if base_ow_mat is None or donor_ow_mat is None:
        print("[ERROR] Could not load output.weight"); sys.exit(1)

    print(f"  Base OW:  {base_ow_mat.shape}")
    print(f"  Donor OW: {donor_ow_mat.shape}")

    if base_ow_mat.shape[0] < base_ow_mat.shape[1]:
        B = base_ow_mat.T.copy().astype(np.float32)
        D = donor_ow_mat.T.copy().astype(np.float32)
    else:
        B = base_ow_mat.copy().astype(np.float32)
        D = donor_ow_mat.copy().astype(np.float32)

    vocab_base = B.shape[0]
    d_base     = B.shape[1]
    d_donor    = D.shape[1]

    D_aligned   = B.copy()
    donor_norm  = {s.strip().lower(): did for s, did in donor_str_to_id.items()}
    exact = norm_hit = dropped = 0

    print(f"\n  Reordering donor output.weight to base vocab order...")
    for base_id, base_str in base_vocab.items():
        if base_id >= vocab_base: continue
        if base_str in donor_str_to_id:
            did = donor_str_to_id[base_str]
            if did < D.shape[0]:
                D_aligned[base_id] = D[did, :d_base] if d_donor >= d_base else np.pad(D[did], (0, d_base - d_donor))
                exact += 1; continue
        norm = base_str.strip().lower()
        if norm in donor_norm:
            did = donor_norm[norm]
            if did < D.shape[0]:
                D_aligned[base_id] = D[did, :d_base] if d_donor >= d_base else np.pad(D[did], (0, d_base - d_donor))
                norm_hit += 1; continue
        dropped += 1

    total = vocab_base
    print(f"  Exact:     {exact:6d} ({exact/total*100:.1f}%)")
    print(f"  Normalized:{norm_hit:6d} ({norm_hit/total*100:.1f}%)")
    print(f"  Unmatched: {dropped:6d} ({dropped/total*100:.1f}%)")

    W_reordered = D_aligned.T   # [d_base, vocab_base]

    print(f"\n  Writing reordered donor GGUF...")
    donor_reader = GGUFReader(args.donor)
    donor_sorted = sorted(donor_reader.tensors,
                          key=lambda t: t.data_offset if hasattr(t,'data_offset') else 0)
    header_size  = donor_sorted[0].data_offset
    with open(args.donor, 'rb') as f:
        header_block = bytearray(f.read(header_size))

    ALIGN = 32; tensor_data = bytearray(); tensor_offsets = {}
    for tensor in donor_reader.tensors:
        name = tensor.name
        pad  = (ALIGN - len(tensor_data) % ALIGN) % ALIGN
        tensor_data.extend(b'\x00' * pad)
        tensor_offsets[name] = len(tensor_data)
        if name == "output.weight":
            tensor_data.extend(W_reordered.astype(np.float32).tobytes())
            ow_name_b = b"output.weight"
            ow_len_b  = _struct.pack('<Q', len(ow_name_b))
            ow_pos    = header_block.find(ow_len_b + ow_name_b)
            if ow_pos != -1:
                n_dims_ow = len(tuple(int(x) for x in tensor.shape))
                type_pos  = ow_pos + 8 + len(ow_name_b) + 4 + n_dims_ow * 8
                _struct.pack_into('<I', header_block, type_pos, GGML_TYPE_F32)
        else:
            tensor_data.extend(bytes(tensor.data))

    patched = 0
    for tensor in donor_reader.tensors:
        name_b     = tensor.name.encode('utf-8')
        name_len_b = _struct.pack('<Q', len(name_b))
        pos        = header_block.find(name_len_b + name_b)
        if pos == -1: continue
        n_dims     = len(tuple(int(x) for x in tensor.shape))
        offset_pos = pos + 8 + len(name_b) + 4 + n_dims * 8 + 4
        if offset_pos + 8 <= len(header_block):
            _struct.pack_into('<Q', header_block, offset_pos, tensor_offsets[tensor.name])
            patched += 1
    print(f"  Patched {patched} offsets")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, 'wb') as f:
        f.write(header_block); f.write(tensor_data)

    size_gb = os.path.getsize(args.out) / 1024**3
    print(f"\n{'='*60}")
    print(f"  DONE — output.weight reordered to base vocab layout")
    print(f"  Output: {args.out} ({size_gb:.2f} GB)")
    print(f"  Ready for TIES merge with base model")
    print(f"{'='*60}\n")


def main():
    p = argparse.ArgumentParser(
        description=f"llex_vocab_align v{VERSION} — vocabulary drift correction"
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    pa = sub.add_parser("analyze",
                        help="Compute vocabulary alignment and drift map")
    pa.add_argument("--base",    required=True)
    pa.add_argument("--donor",   required=True)
    pa.add_argument("--out",     required=True, help="Output alignment JSON")
    pa.add_argument("--top-k",   type=int, default=5000,
                    help="Token pairs to compute drift for (default: 5000)")

    pc = sub.add_parser("correct",
                        help="Apply drift correction to merged output.weight")
    pc.add_argument("--merged",     required=True, help="Merged GGUF to correct")
    pc.add_argument("--alignment",  default=None,
                    help="Alignment JSON from analyze step")
    pc.add_argument("--base",       default=None, help="Base GGUF")
    pc.add_argument("--donor",      default=None, help="Donor GGUF")
    pc.add_argument("--out",        required=True, help="Output corrected GGUF")
    pc.add_argument("--strength",   type=float, default=0.5,
                    help="Correction strength 0-1 (default: 0.5)")
    pc.add_argument("--top-tokens", type=int, default=None,
                    help="Only correct top-N tokens by drift magnitude")

    pt = sub.add_parser("translatrix",
                        help="Solve for optimal linear map T between token spaces "
                             "and apply to merged output.weight")
    pt.add_argument("--merged",      required=True, help="Merged GGUF to correct")
    pt.add_argument("--alignment",   default=None,  help="Alignment JSON from analyze")
    pt.add_argument("--base",        default=None,  help="Base GGUF")
    pt.add_argument("--donor",       default=None,  help="Donor GGUF")
    pt.add_argument("--out",         required=True, help="Output GGUF")
    pt.add_argument("--strength",    type=float, default=0.5,
                    help="Blend strength: 0=no change, 1=full translatrix (default 0.5)")
    pt.add_argument("--min-quality", type=float, default=0.5,
                    help="Minimum match quality for training pairs (default 0.5)")
    pt.add_argument("--orthogonal",  action="store_true",
                    help="Constrain T to orthogonal via Procrustes (preserves angles)")

    pr = sub.add_parser("reorder",
                        help="Reorder donor output.weight rows to match base vocab order. "
                             "Makes TIES task vector meaningful per token.")
    pr.add_argument("--donor",  required=True, help="Donor GGUF")
    pr.add_argument("--base",   required=True, help="Base GGUF")
    pr.add_argument("--out",    required=True, help="Output reordered donor GGUF")

    args = p.parse_args()
    if args.cmd == "analyze":
        cmd_analyze(args)
    elif args.cmd == "correct":
        cmd_correct(args)
    elif args.cmd == "translatrix":
        cmd_translatrix(args)
    elif args.cmd == "reorder":
        cmd_reorder(args)


if __name__ == "__main__":
    main()
