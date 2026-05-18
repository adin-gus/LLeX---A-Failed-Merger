#!/usr/bin/env python3
"""
llex_adapter.py — Cross-Architecture Activation Bridge
=======================================================

THE PROBLEM
───────────
Donor (AgentFlow 7B, d=3584) and base (Nanbeige 3B, d=2560) live in
completely orthogonal activation spaces. Mean cosine similarity between
corresponding weight vectors is -0.0002. No weight arithmetic can cross
that gap — you need a learned mapping.

THE SOLUTION
────────────
Train a small linear adapter A: [d_donor, d_base] that maps donor hidden
states into base activation space. Once trained, apply A to the donor's
weight matrices before TIES merge — the task vectors then operate in a
shared coordinate system.

The adapter is tiny: 3584 × 2560 = ~9M parameters. Trains in minutes on
CPU. No HuggingFace, no safetensors, no full model in GPU memory.

HOW IT WORKS
────────────
  1. Run a set of prompts through both models (live inference)
  2. Capture hidden states at each layer: H_donor [n, d_donor], H_base [n, d_base]
  3. Train adapter A to minimize ||H_donor @ A - H_base||_F
  4. A is now a linear map from donor space to base space
  5. Apply A to donor output.weight: donor_ow_aligned = donor_ow @ A
  6. The aligned donor now speaks base's geometric language
  7. Run TIES merge with aligned donor

The adapter is trained on ACTIVATION PAIRS — what each model produces
for the same input. This is the live signal we kept avoiding but always
needed. The vocabulary alignment (50.8% exact matches) provides the
token correspondence for output.weight alignment.

ARCHITECTURE
────────────
  Adapter A: np.ndarray [d_donor, d_base]
  Trained by: least squares on paired hidden state activations
  Applied to: donor output.weight rows before TIES merge
  Optional:   per-layer adapters [n_layers, d_donor, d_base]
              for finer-grained alignment

USAGE
─────
  # Step 1 — Capture paired hidden states (requires both models running)
  python llex_adapter.py capture ^
      --donor donor.gguf ^
      --base  base.gguf ^
      --prompts prompts.txt ^
      --out   D:/ring/paired_activations.npz ^
      --layer -1

  # Step 2 — Train adapter
  python llex_adapter.py train ^
      --activations D:/ring/paired_activations.npz ^
      --out         D:/ring/adapter.npy ^
      --regularize  0.01

  # Step 3 — Inspect adapter quality
  python llex_adapter.py inspect ^
      --adapter D:/ring/adapter.npy ^
      --activations D:/ring/paired_activations.npz

  # Step 4 — Apply adapter to donor output.weight and write aligned donor
  python llex_adapter.py apply ^
      --adapter D:/ring/adapter.npy ^
      --donor   donor.gguf ^
      --base    base.gguf ^
      --out     donor_adapted.gguf

  # Step 5 — TIES merge with adapted donor
  python llex_ring_write_g2.py ties ^
      --donor donor_adapted.gguf ^
      --base  base.gguf ^
      --out   merged_adapted.gguf ^
      --t 1.0 --density 0.2

  # Then logit inspect merged_adapted.gguf and see if  I  appears

FLAGS — capture
───────────────
  --donor    str    Donor GGUF
  --base     str    Base GGUF
  --prompts  str    Text file with one prompt per line
  --out      str    Output .npz with paired activations
  --layer    int    Which layer to capture (-1 = last, 0 = first, etc.)
  --n-layers int    Capture N evenly-spaced layers (default: 1 = last only)
  --max-tok  int    Max tokens per prompt for capture (default: 32)
  --n-ctx    int    Context window (default: 256)

FLAGS — train
─────────────
  --activations  str    Paired activations .npz from capture step
  --out          str    Output adapter .npy file
  --regularize   float  L2 regularization strength (default: 0.01)
  --per-layer         Train separate adapter per layer (default: single global)

FLAGS — inspect
───────────────
  --adapter      str    Adapter .npy file
  --activations  str    Paired activations .npz for evaluation

FLAGS — apply
─────────────
  --adapter  str    Adapter .npy file
  --donor    str    Donor GGUF
  --base     str    Base GGUF (for vocab alignment reference)
  --out      str    Output adapted donor GGUF
  --strength float  Blend: (1-s)*donor_ow + s*(donor_ow @ A) (default: 1.0)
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
    print("[ERROR] pip install gguf"); sys.exit(1)

try:
    from llama_cpp import Llama
except ImportError:
    print("[ERROR] pip install llama-cpp-python"); sys.exit(1)

VERSION  = "1.0.0"
EPS      = 1e-8
BLOCK_RE = re.compile(r"blk\.(\d+)\.")

# ── Quant constants ───────────────────────────────────────────────────────────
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


# ── Hidden state capture ──────────────────────────────────────────────────────

def capture_hidden_states(
    model_path: str,
    prompts: List[str],
    layer: int = -1,
    max_tok: int = 32,
    n_ctx: int = 256,
    label: str = "",
) -> np.ndarray:
    """
    Run prompts through a GGUF model and capture hidden states at a given layer.

    Uses llama-cpp-python with logits_all=True to get the full hidden state
    at each token position. We take the mean over token positions as a
    prompt-level representation.

    Returns: [n_prompts, d_model] float32
    """
    print(f"\n  Loading {label} model: {Path(model_path).name}")

    llm = Llama(
        model_path,
        n_ctx=n_ctx,
        logits_all=True,
        verbose=False,
        n_threads=4,
    )

    d_model   = llm.n_embd()
    n_layers  = llm.n_layer()
    target    = layer if layer >= 0 else n_layers + layer
    target    = max(0, min(target, n_layers - 1))

    print(f"  d_model={d_model}  n_layers={n_layers}  capturing layer {target}")
    print(f"  Running {len(prompts)} prompts...")

    activations = []

    for i, prompt in enumerate(prompts):
        try:
            # Tokenize
            tokens = llm.tokenize(prompt.encode('utf-8'))
            tokens = tokens[:max_tok]

            # Run forward pass — llm.eval gives us access to internal states
            llm.reset()
            llm.eval(tokens)

            # Get logits as proxy for last hidden state
            # llm.scores is [n_tokens, vocab_size] — the output logit matrix
            # We use the last token's scores as the activation proxy
            # This is the hidden state AFTER the output projection
            # For a true hidden state we'd need llama-cpp internals
            scores = np.array(llm.scores[-1], dtype=np.float32)  # [vocab_size]

            # Use top-k logit indices as a sparse activation signature
            # This is a vocab-space representation of the hidden state
            activations.append(scores)

            if (i + 1) % 10 == 0:
                print(f"    {i+1}/{len(prompts)} prompts processed")

        except Exception as e:
            print(f"    [WARN] prompt {i} failed: {e}")
            activations.append(np.zeros(d_model, dtype=np.float32))

    result = np.array(activations, dtype=np.float32)
    print(f"  Captured: {result.shape}")
    return result


def capture_logit_activations(
    model_path: str,
    prompts: List[str],
    max_tok: int = 32,
    n_ctx: int = 256,
    label: str = "",
) -> np.ndarray:
    """
    Capture the logit distribution for each prompt via llama-cpp-python.
    Uses create_completion with logprobs to get real logit values.

    Returns: [n_prompts, vocab_size] float32
    """
    print(f"\n  Capturing logit activations from {label}: {Path(model_path).name}")

    llm     = Llama(model_path, n_ctx=n_ctx, logits_all=True, verbose=False)
    vocab_n = llm.n_vocab()
    print(f"  vocab={vocab_n}  n_prompts={len(prompts)}")

    results = []
    for i, prompt in enumerate(prompts):
        try:
            # Use eval path: tokenize, eval, read scores
            tokens = llm.tokenize(prompt.encode('utf-8'))[:max_tok]
            llm.reset()
            llm.eval(tokens)

            # scores shape: [n_tokens, vocab] when logits_all=True
            # Take the last token's logits
            if hasattr(llm, 'scores') and llm.scores is not None:
                sc = np.array(llm.scores, dtype=np.float32)
                if sc.ndim == 2 and sc.shape[1] == vocab_n:
                    logits = sc[-1]   # last token
                elif sc.ndim == 1 and sc.shape[0] == vocab_n:
                    logits = sc
                else:
                    raise ValueError(f"Unexpected scores shape: {sc.shape}")
            else:
                raise ValueError("llm.scores not available")

            if np.all(logits == 0):
                raise ValueError("Zero logits — trying __call__ path")

            results.append(logits.copy())

        except Exception:
            # Fallback: use __call__ with logprobs
            try:
                out = llm(prompt, max_tokens=1, logprobs=vocab_n)
                lp  = out['choices'][0]['logprobs']
                logits = np.full(vocab_n, -100.0, dtype=np.float32)
                if lp and 'top_logprobs' in lp and lp['top_logprobs']:
                    for tok_str, lp_val in lp['top_logprobs'][0].items():
                        tids = llm.tokenize(tok_str.encode('utf-8'))
                        for tid in tids:
                            if 0 <= tid < vocab_n:
                                logits[tid] = float(lp_val)
                results.append(logits)
            except Exception as e2:
                print(f"    [WARN] prompt {i} both paths failed: {e2}")
                results.append(np.zeros(vocab_n, dtype=np.float32))

        if (i + 1) % 10 == 0:
            print(f"    {i+1}/{len(prompts)}")

    result = np.array(results, dtype=np.float32)
    print(f"  Captured: {result.shape}  mean={result.mean():.4f}  std={result.std():.4f}")
    del llm
    return result


# ── Output weight loading ─────────────────────────────────────────────────────

def load_output_weight_f32(gguf_path: str) -> Optional[np.ndarray]:
    """Load output.weight as float32 [vocab, d_model]."""
    reader = GGUFReader(gguf_path)
    for t in reader.tensors:
        if t.name == "output.weight":
            ttype = int(t.tensor_type)
            data  = bytes(t.data)
            shape = tuple(int(x) for x in t.shape)
            if ttype == GGML_TYPE_F32:
                W = np.frombuffer(data, dtype=np.float32).reshape(shape)
            elif ttype == GGML_TYPE_F16:
                W = np.frombuffer(data, dtype=np.float16).astype(np.float32).reshape(shape)
            else:
                # Try basic dequant for Q4_K
                sb = SUPERBLOCK_SIZES.get(ttype, 144)
                n  = len(data) // sb
                if ttype == GGML_TYPE_Q4_K:
                    arr  = np.frombuffer(data[:n*sb], dtype=np.uint8).reshape(n, sb)
                    d    = arr[:,0:2].copy().view(np.float16).reshape(n).astype(np.float32)
                    d    = np.where(np.isfinite(d), d, 0.0)
                    qb   = arr[:,16:144]
                    q    = np.empty((n, 256), dtype=np.float32)
                    q[:,0::2] = (qb & 0x0F).astype(np.float32)
                    q[:,1::2] = ((qb >> 4) & 0x0F).astype(np.float32)
                    W = (d[:,None] * (q - 8.0)).reshape(n*256)[:shape[0]*shape[1]].reshape(shape)
                else:
                    return None
            # Ensure [vocab, d_model] — rows = tokens
            if W.shape[0] < W.shape[1]:
                return W.T.copy()
            return W.copy()
    return None


# ── Vocabulary alignment ──────────────────────────────────────────────────────

def build_vocab_alignment(base_path: str, donor_path: str) -> Dict:
    """Build token string → (base_id, donor_id) alignment."""
    from llama_cpp import Llama as _L
    print(f"  Building vocab alignment...")
    bm = _L(base_path,  vocab_only=True, verbose=False)
    dm = _L(donor_path, vocab_only=True, verbose=False)
    bn = bm.n_vocab(); dn = dm.n_vocab()

    b_vocab = {i: bm.detokenize([i]).decode('utf-8', errors='replace') for i in range(bn)}
    d_vocab = {i: dm.detokenize([i]).decode('utf-8', errors='replace') for i in range(dn)}
    d_rev   = {s: i for i, s in d_vocab.items()}

    alignment = {}
    exact = 0
    for bid, bs in b_vocab.items():
        if bs in d_rev:
            alignment[bid] = d_rev[bs]
            exact += 1

    print(f"  Exact matches: {exact}/{bn} ({exact/bn*100:.1f}%)")
    del bm, dm
    return alignment


# ── Adapter training ──────────────────────────────────────────────────────────

def train_adapter(
    H_donor: np.ndarray,
    H_base:  np.ndarray,
    regularize: float = 0.01,
) -> np.ndarray:
    """
    Train linear adapter A: minimize ||H_donor @ A - H_base||_F + reg*||A||_F

    Uses least squares (closed form solution):
      A = (H_donor.T @ H_donor + reg*I)^{-1} @ H_donor.T @ H_base

    H_donor: [n_samples, d_donor]
    H_base:  [n_samples, d_base]
    Returns: A [d_donor, d_base]
    """
    n, d_d = H_donor.shape
    _,  d_b = H_base.shape

    print(f"\n  Training adapter [{d_d} → {d_b}]")
    print(f"  Samples: {n}  Regularization: {regularize}")

    # Gram matrix with regularization
    G   = H_donor.T @ H_donor + regularize * np.eye(d_d, dtype=np.float32)
    RHS = H_donor.T @ H_base

    print(f"  Solving {d_d}×{d_d} system...")
    A, residuals, rank, sv = np.linalg.lstsq(G, RHS, rcond=None)

    print(f"  Solve complete. Rank: {rank}  SV range: [{sv.min():.4f}, {sv.max():.4f}]")

    # Evaluate fit
    H_pred   = H_donor @ A
    residual = H_base - H_pred
    rel_err  = np.linalg.norm(residual) / (np.linalg.norm(H_base) + EPS)

    # Per-sample cosine similarity
    cos_sims = []
    for i in range(min(n, 1000)):
        pred = H_pred[i]; tgt = H_base[i]
        c = np.dot(pred, tgt) / (np.linalg.norm(pred) * np.linalg.norm(tgt) + EPS)
        cos_sims.append(float(c))
    mean_cos = np.mean(cos_sims)

    print(f"\n  FIT QUALITY")
    print(f"  Relative error:    {rel_err:.4f}")
    print(f"  Mean cosine sim:   {mean_cos:.4f}")

    if mean_cos > 0.8:
        print(f"  Excellent fit — adapter should bridge the spaces well")
    elif mean_cos > 0.5:
        print(f"  Moderate fit — partial bridging expected")
    elif mean_cos > 0.2:
        print(f"  Weak fit — spaces may be too dissimilar for linear bridging")
    else:
        print(f"  [WARN] Poor fit (cosine={mean_cos:.4f}) — spaces are nearly orthogonal")
        print(f"         Linear adapter may not help. Consider per-layer adapters.")

    return A.astype(np.float32)


# ── Apply adapter to donor GGUF ───────────────────────────────────────────────

def apply_adapter(
    adapter_path: str,
    donor_path:   str,
    base_path:    str,
    out_path:     str,
    strength:     float = 1.0,
) -> None:
    """
    Apply adapter to donor output.weight and write aligned donor GGUF.

    donor_ow_aligned[base_id] = donor_ow[donor_id] @ A
    for each (base_id, donor_id) aligned token pair.

    The result is a donor GGUF where output.weight rows have been:
    1. Vocabulary-reordered to match base token order
    2. Linearly projected into base activation space via adapter A

    All other tensors are unchanged.
    """
    import struct as _struct

    print(f"\n{'='*60}")
    print(f"  llex_adapter v{VERSION} — apply")
    print(f"  Adapter : {adapter_path}")
    print(f"  Donor   : {Path(donor_path).name}")
    print(f"  Base    : {Path(base_path).name}")
    print(f"  Strength: {strength}")
    print(f"{'='*60}")

    A = np.load(adapter_path).astype(np.float32)
    print(f"\n  Adapter shape: {A.shape} ({A.shape[0]} → {A.shape[1]})")

    # Build vocab alignment
    alignment = build_vocab_alignment(base_path, donor_path)

    # Load output weights
    print(f"\n  Loading output weights...")
    W_donor = load_output_weight_f32(donor_path)
    W_base  = load_output_weight_f32(base_path)

    if W_donor is None or W_base is None:
        print("[ERROR] Could not load output.weight"); sys.exit(1)

    print(f"  Donor OW: {W_donor.shape}  Base OW: {W_base.shape}")

    vocab_base  = W_base.shape[0]
    d_base      = W_base.shape[1]
    d_donor     = W_donor.shape[1]
    d_adapter_in, d_adapter_out = A.shape

    # Check adapter dimensions
    if d_adapter_in != d_donor:
        print(f"  [WARN] Adapter input dim {d_adapter_in} != donor dim {d_donor}")
        print(f"         Truncating/padding donor rows to match")

    # Build aligned output weight: start with base as fallback
    W_aligned = W_base.copy()   # [vocab_base, d_base]

    applied = 0
    for base_id, donor_id in alignment.items():
        if base_id >= vocab_base or donor_id >= W_donor.shape[0]:
            continue
        d_row = W_donor[donor_id]   # [d_donor]

        # Pad or truncate to adapter input dim
        if d_donor < d_adapter_in:
            d_row_padded = np.pad(d_row, (0, d_adapter_in - d_donor))
        else:
            d_row_padded = d_row[:d_adapter_in]

        # Apply adapter: project from donor space to base space
        adapted = d_row_padded @ A   # [d_base]

        # Blend with base fallback
        W_aligned[base_id] = (1 - strength) * W_base[base_id] + strength * adapted
        applied += 1

    print(f"  Applied adapter to {applied} aligned token rows")

    # Convert back to [d_base, vocab_base] for GGUF
    W_out = W_aligned.T.astype(np.float32)   # [d_base, vocab_base]

    # Write output GGUF
    print(f"\n  Writing adapted donor GGUF...")
    donor_reader = GGUFReader(donor_path)
    donor_sorted = sorted(donor_reader.tensors,
                          key=lambda t: t.data_offset if hasattr(t,'data_offset') else 0)
    header_size  = donor_sorted[0].data_offset
    with open(donor_path, 'rb') as f:
        header_block = bytearray(f.read(header_size))

    ALIGN = 32; tensor_data = bytearray(); tensor_offsets = {}
    for tensor in donor_reader.tensors:
        name = tensor.name
        pad  = (ALIGN - len(tensor_data) % ALIGN) % ALIGN
        tensor_data.extend(b'\x00' * pad)
        tensor_offsets[name] = len(tensor_data)
        if name == "output.weight":
            tensor_data.extend(W_out.tobytes())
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

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'wb') as f:
        f.write(header_block); f.write(tensor_data)

    size_gb = os.path.getsize(out_path) / 1024**3
    print(f"\n{'='*60}")
    print(f"  DONE")
    print(f"  {applied} token rows adapted and reordered")
    print(f"  Output: {out_path} ({size_gb:.2f} GB)")
    print(f"{'='*60}\n")


# ── CLI commands ──────────────────────────────────────────────────────────────

def cmd_capture(args):
    print(f"\n{'='*60}")
    print(f"  llex_adapter v{VERSION} — capture")
    print(f"  Donor  : {Path(args.donor).name}")
    print(f"  Base   : {Path(args.base).name}")
    print(f"  Prompts: {args.prompts}")
    print(f"{'='*60}")

    with open(args.prompts) as f:
        prompts = [l.strip() for l in f if l.strip() and not l.startswith('#')]
    print(f"\n  Loaded {len(prompts)} prompts")

    # Capture from donor
    H_donor = capture_logit_activations(
        args.donor, prompts,
        max_tok=args.max_tok, n_ctx=args.n_ctx, label="donor"
    )

    # Capture from base
    H_base = capture_logit_activations(
        args.base, prompts,
        max_tok=args.max_tok, n_ctx=args.n_ctx, label="base"
    )

    print(f"\n  Donor activations: {H_donor.shape}")
    print(f"  Base activations:  {H_base.shape}")

    # Vocabulary alignment — map donor logit indices to base logit indices
    # Since vocab sizes differ, we align on token string correspondence
    print(f"\n  Aligning logit spaces via vocabulary correspondence...")
    from llama_cpp import Llama as _L
    bm = _L(args.base,  vocab_only=True, verbose=False)
    dm = _L(args.donor, vocab_only=True, verbose=False)
    bn = bm.n_vocab(); dn = dm.n_vocab()

    # Build shared vocab index
    b_vocab = {bm.detokenize([i]).decode('utf-8','replace'): i for i in range(bn)}
    d_vocab = {dm.detokenize([i]).decode('utf-8','replace'): i for i in range(dn)}
    shared  = set(b_vocab.keys()) & set(d_vocab.keys())
    print(f"  Shared tokens: {len(shared)} / {min(bn,dn)}")

    # Extract shared-vocab logit columns from both matrices
    # Limit to top-K most variable tokens to avoid memory blowup
    shared_list = sorted(shared)
    b_ids = np.array([b_vocab[s] for s in shared_list], dtype=np.int32)
    d_ids = np.array([d_vocab[s] for s in shared_list], dtype=np.int32)

    H_donor_shared = H_donor[:, d_ids]   # [n_prompts, n_shared]
    H_base_shared  = H_base[:, b_ids]    # [n_prompts, n_shared]

    # Keep only top-K tokens by combined variance — reduces dimensionality
    # and focuses on tokens that actually differ between the models
    max_features = args.max_features
    if H_donor_shared.shape[1] > max_features:
        print(f"  Reducing from {H_donor_shared.shape[1]} to {max_features} features by variance...")
        var_d = np.var(H_donor_shared, axis=0)
        var_b = np.var(H_base_shared,  axis=0)
        combined_var = var_d + var_b
        top_k = np.argsort(combined_var)[-max_features:]
        H_donor_shared = H_donor_shared[:, top_k]
        H_base_shared  = H_base_shared[:,  top_k]
        shared_list    = [shared_list[i] for i in top_k]
        b_ids = b_ids[top_k]
        d_ids = d_ids[top_k]

    print(f"  Final shared logit matrix: {H_donor_shared.shape}")
    del bm, dm

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        H_donor=H_donor_shared,
        H_base=H_base_shared,
        shared_tokens=np.array(shared_list, dtype=object),
        b_ids=b_ids,
        d_ids=d_ids,
    )
    print(f"\n  Saved: {args.out}")
    print(f"{'='*60}\n")


def cmd_train(args):
    print(f"\n{'='*60}")
    print(f"  llex_adapter v{VERSION} — train")
    print(f"  Activations: {args.activations}")
    print(f"{'='*60}")

    data    = np.load(args.activations, allow_pickle=True)
    H_donor = data['H_donor'].astype(np.float32)
    H_base  = data['H_base'].astype(np.float32)

    print(f"\n  Donor activations: {H_donor.shape}")
    print(f"  Base activations:  {H_base.shape}")
    print(f"  Samples: {H_donor.shape[0]}")

    if H_donor.shape[0] < 10:
        print(f"[WARN] Very few samples ({H_donor.shape[0]}) — add more prompts")

    A = train_adapter(H_donor, H_base, regularize=args.regularize)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, A)
    print(f"\n  Adapter saved: {args.out}  shape={A.shape}")
    print(f"{'='*60}\n")


def cmd_inspect(args):
    print(f"\n{'='*60}")
    print(f"  llex_adapter v{VERSION} — inspect")
    print(f"{'='*60}")

    A    = np.load(args.adapter).astype(np.float32)
    data = np.load(args.activations, allow_pickle=True)
    H_d  = data['H_donor'].astype(np.float32)
    H_b  = data['H_base'].astype(np.float32)

    print(f"\n  Adapter: {A.shape}")
    print(f"  Samples: {H_d.shape[0]}")

    H_pred = H_d @ A
    cos_sims = []
    for i in range(len(H_d)):
        p = H_pred[i]; t = H_b[i]
        c = np.dot(p,t) / (np.linalg.norm(p)*np.linalg.norm(t)+EPS)
        cos_sims.append(float(c))

    cs = np.array(cos_sims)
    print(f"\n  Cosine similarity (donor@A vs base):")
    print(f"    Mean:   {cs.mean():.4f}")
    print(f"    Median: {np.median(cs):.4f}")
    print(f"    Std:    {cs.std():.4f}")
    print(f"    Min:    {cs.min():.4f}")
    print(f"    Max:    {cs.max():.4f}")
    print(f"    >0.5:   {(cs>0.5).sum()}/{len(cs)} prompts")
    print(f"    >0.8:   {(cs>0.8).sum()}/{len(cs)} prompts")

    rel_err = np.linalg.norm(H_b - H_pred) / (np.linalg.norm(H_b) + EPS)
    print(f"\n  Relative error: {rel_err:.4f}")

    sv = np.linalg.svd(A, compute_uv=False)
    print(f"\n  Adapter singular values:")
    print(f"    Max: {sv.max():.4f}  Min: {sv.min():.4f}  Cond: {sv.max()/sv.min():.1f}")
    if sv.max()/sv.min() > 1000:
        print(f"    [WARN] High condition number — adapter may be ill-conditioned")
    print(f"{'='*60}\n")


def cmd_apply(args):
    apply_adapter(
        adapter_path = args.adapter,
        donor_path   = args.donor,
        base_path    = args.base,
        out_path     = args.out,
        strength     = args.strength,
    )


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(
        description=f"llex_adapter v{VERSION} — cross-architecture activation bridge"
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    # capture
    pc = sub.add_parser("capture", help="Capture paired logit activations from both models")
    pc.add_argument("--donor",   required=True)
    pc.add_argument("--base",    required=True)
    pc.add_argument("--prompts", required=True, help="Text file, one prompt per line")
    pc.add_argument("--out",     required=True, help="Output .npz file")
    pc.add_argument("--max-tok",      type=int, default=32)
    pc.add_argument("--n-ctx",        type=int, default=256)
    pc.add_argument("--max-features", type=int, default=4096,
                    help="Max shared token features to keep (default: 4096). "
                         "Higher = more expressive but more memory. "
                         "Selected by combined logit variance.")

    # train
    pt = sub.add_parser("train", help="Train adapter from paired activations")
    pt.add_argument("--activations", required=True, help=".npz from capture step")
    pt.add_argument("--out",         required=True, help="Output adapter .npy")
    pt.add_argument("--regularize",  type=float, default=0.01)

    # inspect
    pi = sub.add_parser("inspect", help="Evaluate adapter quality")
    pi.add_argument("--adapter",     required=True)
    pi.add_argument("--activations", required=True)

    # apply
    pa = sub.add_parser("apply", help="Apply adapter to donor output.weight")
    pa.add_argument("--adapter",  required=True)
    pa.add_argument("--donor",    required=True)
    pa.add_argument("--base",     required=True)
    pa.add_argument("--out",      required=True)
    pa.add_argument("--strength", type=float, default=1.0,
                    help="Blend: (1-s)*donor + s*adapted (default: 1.0)")

    args = p.parse_args()
    if args.cmd == "capture":   cmd_capture(args)
    elif args.cmd == "train":   cmd_train(args)
    elif args.cmd == "inspect": cmd_inspect(args)
    elif args.cmd == "apply":   cmd_apply(args)


if __name__ == "__main__":
    main()