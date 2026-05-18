#!/usr/bin/env python3
"""
llex_beacon.py — Semantic Drift Measurement via Beacon Injection
=================================================================

CONCEPT
───────
The merge pipeline transforms weights in ways that are hard to observe
directly. Beacons solve this by injecting known reference points into
the donor's weight space before the merge, then measuring where those
reference points end up in the merged output.

The drift of the beacons IS the merge's coordinate transformation,
made visible and measurable.

HOW IT WORKS
────────────
  1. Inject:  Select sacrificial superblocks in the donor at regular
              intervals. Overwrite their quantized values with a
              distinctive beacon pattern. Record their positions.

  2. Merge:   Run any merge pipeline on the modified donor.
              The beacons travel through the merge process.

  3. Measure: Scan the merged output for the beacon pattern.
              Compare found positions to injected positions.
              The displacement tells you what the merge is doing
              to the weight space geometry.

BEACON DESIGN
─────────────
Each beacon is a superblock whose quantized integers follow a
distinctive alternating pattern: [max, min, max, min, ...].
This survives Q4_K/Q5_K/Q6_K requantization because it represents
an extreme but valid quantized state. The scale factor d is set to
a recognizable value.

Beacons are placed at regular intervals across target tensors,
controlled by:
  --every-n     : inject every N-th superblock (default: 50)
  --density     : fraction of eligible superblocks to mark (default: 0.01)
  --layers      : which layer range to inject into

SELECTION STRATEGY
──────────────────
Sacrificial superblocks are chosen by LOWEST L2 norm — the ones
contributing least to the model's output. Overwriting them causes
minimum behavioral disruption while providing maximum measurability.

USAGE
─────
  # Step 1 — Inject beacons into donor
  python llex_beacon.py inject ^
      --donor donor.gguf ^
      --out   donor_beaconed.gguf ^
      --every-n 50 ^
      --layers 0-31 ^
      --out-map beacon_map.json

  # Step 2 — Run merge with beaconed donor
  python llex_ring_write_g2.py distill ^
      --donor donor_beaconed.gguf ^
      --base  base.gguf ^
      --out   merged_beaconed.gguf ^
      --t 0.15 --curve gaussian --curve-sigma 0.4

  # Step 3 — Measure drift in merged output
  python llex_beacon.py measure ^
      --merged    merged_beaconed.gguf ^
      --beacon-map beacon_map.json ^
      --out       drift_report.json

  # Step 4 — Report
  python llex_beacon.py report --file drift_report.json

FLAGS — inject
──────────────
  --donor     str    Donor GGUF to inject beacons into
  --out       str    Output beaconed GGUF
  --out-map   str    Beacon position map JSON (needed for measure step)
  --every-n   int    Inject every N-th eligible superblock (default: 50)
  --density   float  Fraction of superblocks to beacon (default: 0.01 = 1%)
  --layers    str    Layer range e.g. "0-31" or "8-24" (default: all)
  --strategy  str    Superblock selection: lowest_norm | every_n | random

FLAGS — measure
───────────────
  --merged      str    Merged GGUF to scan for beacons
  --beacon-map  str    Beacon map from inject step
  --out         str    Drift report JSON
  --threshold   float  Beacon detection threshold (default: 0.7)

FLAGS — report
──────────────
  --file  str    Drift report JSON from measure step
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

BLOCK_RE = re.compile(r"blk\.(\d+)\.")

# ── Beacon pattern ────────────────────────────────────────────────────────────
# Beacon design requirements:
#   1. Survives quantization round-trips
#   2. Extremely unlikely to occur naturally
#   3. Detectable without full dequant
#
# Design: inject a 4-byte magic signature at a fixed offset within the
# superblock's scale/header region, combined with a specific float16
# scale value. The magic bytes are chosen to be statistically impossible
# as natural quantized data.
#
# Magic: 0xB3 0xAC 0x04 0xED  ("beaconed" in hex-speak)
# Scale: float16(0.001953125) = 2^-9 = 0x1000 — valid but extremely rare
#        in practice (weights this small are almost never quantized here)
#
# Q4_K layout: [d(f16,2), dmin(f16,2), scales(12), quant(128)] = 144 bytes
# We overwrite bytes 4-7 (start of scales block) with magic bytes.
# This region is normally 6-bit packed scale factors — magic bytes
# are detectable without dequanting by simple byte comparison.
#
# Detection: check bytes 4-7 == MAGIC and bytes 0-1 == BEACON_D_BYTES
# Probability of false positive: ~1/(2^32 * 2^16) ≈ 0

BEACON_MAGIC     = bytes([0xB3, 0xAC, 0x04, 0xED])
BEACON_D_F16     = np.float16(0.001953125)   # 2^-9
BEACON_D_BYTES   = BEACON_D_F16.tobytes()

# Per-type offsets for magic injection and scale position
# (magic_offset, d_offset, d_len)
BEACON_OFFSETS = {
    GGML_TYPE_Q4_K: (4,  0, 2),   # magic at bytes 4-7, d at 0-1
    GGML_TYPE_Q5_K: (4,  0, 2),   # same layout as Q4_K header
    GGML_TYPE_Q6_K: (192, 208, 2), # magic at scales start, d at 208-209
    GGML_TYPE_Q3_K: (96, 108, 2), # magic at scales, d at 108-109
    GGML_TYPE_Q8_0: (2,  0, 2),   # magic at quant start, d at 0-1
}


def make_beacon(ttype: int) -> Optional[bytes]:
    """Create a beacon superblock for a given quant type."""
    sb_size = SUPERBLOCK_SIZES.get(ttype)
    if sb_size is None: return None
    offsets = BEACON_OFFSETS.get(ttype)
    if offsets is None: return None

    magic_off, d_off, d_len = offsets
    if magic_off + 4 > sb_size: return None

    sb = bytearray(sb_size)
    # Write distinctive scale value
    sb[d_off:d_off+d_len] = BEACON_D_BYTES
    # Write magic signature
    sb[magic_off:magic_off+4] = BEACON_MAGIC
    return bytes(sb)


def detect_beacon(sb: bytes, ttype: int, threshold: float = 0.7) -> float:
    """
    Detect beacon by checking magic bytes and scale value.
    Returns 1.0 if both match, 0.5 if only magic matches, 0.0 otherwise.
    Threshold parameter kept for API compatibility but detection is now
    binary (magic bytes either match or they don't).
    """
    offsets = BEACON_OFFSETS.get(ttype)
    if offsets is None or len(sb) < SUPERBLOCK_SIZES.get(ttype, 999):
        return 0.0

    magic_off, d_off, d_len = offsets

    # Check magic bytes
    if sb[magic_off:magic_off+4] != BEACON_MAGIC:
        return 0.0

    # Check scale value
    if sb[d_off:d_off+d_len] == BEACON_D_BYTES:
        return 1.0

    # Magic matches but scale doesn't — partial match
    return 0.5


# ── Dequant for norm estimation ───────────────────────────────────────────────

def _unpack_6bit(arr, count=16):
    n   = arr.shape[0]
    out = np.zeros((n, count), dtype=np.uint8)
    for i in range(count):
        bp = i*6; bi = bp//8; bo = bp%8
        if bo+6 <= 8:
            out[:,i] = (arr[:,bi] >> bo) & 0x3F
        else:
            lo = 8-bo
            out[:,i] = ((arr[:,bi] >> bo) & ((1<<lo)-1)) | \
                       ((arr[:,bi+1] & ((1<<(6-lo))-1)) << lo)
    return out


def estimate_sb_norms(data: bytes, ttype: int) -> Optional[np.ndarray]:
    """Estimate L2 norm of each superblock's dequantized values."""
    sb = SUPERBLOCK_SIZES.get(ttype)
    if sb is None: return None
    n   = len(data) // sb
    if n == 0: return None
    arr = np.frombuffer(data[:n*sb], dtype=np.uint8).reshape(n, sb)

    try:
        if ttype == GGML_TYPE_Q4_K:
            d = arr[:,0:2].copy().view(np.float16).reshape(n).astype(np.float32)
            d = np.where(np.isfinite(d), np.abs(d), 0.0)
            # Norm ≈ d * sqrt(mean(q^2)) * 256
            qb  = arr[:,16:144]
            q   = np.empty((n,256), dtype=np.float32)
            q[:,0::2] = (qb & 0x0F).astype(np.float32)
            q[:,1::2] = ((qb>>4) & 0x0F).astype(np.float32)
            norms = d * np.sqrt(np.mean(q**2, axis=1))
        elif ttype == GGML_TYPE_Q6_K:
            d = arr[:,208:210].copy().view(np.float16).reshape(n).astype(np.float32)
            d = np.where(np.isfinite(d), np.abs(d), 0.0)
            norms = d * np.sqrt(np.mean(arr[:,0:128].astype(np.float32)**2, axis=1))
        elif ttype == GGML_TYPE_Q8_0:
            d = arr[:,0:2].copy().view(np.float16).reshape(n).astype(np.float32)
            d = np.where(np.isfinite(d), np.abs(d), 0.0)
            q = arr[:,2:34].copy().view(np.int8).astype(np.float32)
            norms = d * np.sqrt(np.mean(q**2, axis=1))
        else:
            norms = np.ones(n, dtype=np.float32)
        return norms
    except Exception:
        return np.ones(n, dtype=np.float32)


# ── Inject ────────────────────────────────────────────────────────────────────

def cmd_inject(args):
    import struct as _struct

    print(f"\n{'='*60}")
    print(f"  llex_beacon v{VERSION} — inject")
    print(f"  Donor  : {Path(args.donor).name}")
    print(f"  Out    : {args.out}")
    print(f"  Every-N: {args.every_n}  Density: {args.density*100:.1f}%")
    print(f"{'='*60}\n")

    # Parse layer range
    layer_min, layer_max = 0, 999
    if args.layers:
        parts = args.layers.split('-')
        if len(parts) == 2:
            layer_min, layer_max = int(parts[0]), int(parts[1])

    reader     = GGUFReader(args.donor)
    tensor_map = {t.name: t for t in reader.tensors}

    # Find base header size
    sorted_t = sorted(reader.tensors,
                      key=lambda t: t.data_offset if hasattr(t,'data_offset') else 0)
    header_size = sorted_t[0].data_offset
    with open(args.donor, 'rb') as f:
        header_block = bytearray(f.read(header_size))

    ALIGN          = 32
    tensor_data    = bytearray()
    tensor_offsets = {}
    beacon_map     = {}
    total_injected = 0

    rng = np.random.RandomState(args.seed)

    for tensor in reader.tensors:
        name  = tensor.name
        ttype = int(tensor.tensor_type)

        pad = (ALIGN - len(tensor_data) % ALIGN) % ALIGN
        tensor_data.extend(b'\x00' * pad)
        tensor_offsets[name] = len(tensor_data)

        m = BLOCK_RE.match(name)
        if not m or ttype not in SUPERBLOCK_SIZES:
            tensor_data.extend(bytes(tensor.data))
            continue

        layer_idx = int(m.group(1))
        if not (layer_min <= layer_idx <= layer_max):
            tensor_data.extend(bytes(tensor.data))
            continue

        data   = bytes(tensor.data)
        sb_size = SUPERBLOCK_SIZES[ttype]
        n_sb   = len(data) // sb_size

        # Select superblocks to beacon
        norms   = estimate_sb_norms(data, ttype)
        if norms is None:
            tensor_data.extend(data)
            continue

        # Strategy: lowest norm, sampled at every-n frequency
        candidates = list(range(0, n_sb, args.every_n))
        if args.strategy == "lowest_norm":
            # Sort by norm, take lowest-norm from candidates
            cand_norms = [(i, float(norms[i])) for i in candidates if i < len(norms)]
            cand_norms.sort(key=lambda x: x[1])
            n_inject = max(1, int(len(candidates) * args.density))
            selected = [i for i, _ in cand_norms[:n_inject]]
        elif args.strategy == "random":
            n_inject = max(1, int(len(candidates) * args.density))
            selected = list(rng.choice(candidates, size=min(n_inject, len(candidates)),
                                        replace=False))
        else:  # every_n
            selected = candidates[:max(1, int(len(candidates) * args.density))]

        if not selected:
            tensor_data.extend(data)
            continue

        beacon_bytes = make_beacon(ttype)
        if beacon_bytes is None:
            tensor_data.extend(data)
            continue

        # Inject beacons
        data_arr = bytearray(data)
        injected_here = []
        for sb_idx in selected:
            offset = sb_idx * sb_size
            if offset + sb_size > len(data_arr):
                continue
            # Record original norm for drift measurement
            orig_norm = float(norms[sb_idx]) if sb_idx < len(norms) else 0.0
            data_arr[offset:offset+sb_size] = beacon_bytes
            injected_here.append({
                "tensor":    name,
                "sb_idx":    sb_idx,
                "offset":    offset,
                "orig_norm": round(orig_norm, 6),
                "ttype":     ttype,
            })

        tensor_data.extend(bytes(data_arr))
        if injected_here:
            if name not in beacon_map:
                beacon_map[name] = []
            beacon_map[name].extend(injected_here)
            total_injected += len(injected_here)

    # Patch offsets
    patched = 0
    for tensor in reader.tensors:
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

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, 'wb') as f:
        f.write(header_block)
        f.write(tensor_data)

    # Save beacon map
    out_map_path = args.out_map or args.out.replace('.gguf', '_beacon_map.json')
    beacon_record = {
        "version":        VERSION,
        "donor":          str(args.donor),
        "beaconed_donor": str(args.out),
        "every_n":        args.every_n,
        "density":        args.density,
        "strategy":       args.strategy,
        "layer_min":      layer_min,
        "layer_max":      layer_max,
        "total_injected": total_injected,
        "beacons":        beacon_map,
        "date":           datetime.datetime.now().isoformat(),
    }
    with open(out_map_path, 'w') as f:
        json.dump(beacon_record, f, indent=2)

    size_gb = os.path.getsize(args.out) / 1024**3
    print(f"  Injected {total_injected} beacons across {len(beacon_map)} tensors")
    print(f"  Beacon map: {out_map_path}")
    print(f"  Output    : {args.out} ({size_gb:.2f} GB)")
    print(f"{'='*60}\n")


# ── Measure ───────────────────────────────────────────────────────────────────

def cmd_measure(args):
    print(f"\n{'='*60}")
    print(f"  llex_beacon v{VERSION} — measure{' [BASELINE]' if args.baseline else ''}")
    print(f"  Merged    : {Path(args.merged).name}")
    if not args.baseline:
        print(f"  Beacon map: {args.beacon_map}")
    print(f"{'='*60}\n")

    # Baseline mode: scan entire model for accidental beacon patterns
    if args.baseline:
        reader    = GGUFReader(args.merged)
        threshold = args.threshold
        hits      = []
        print(f"  Scanning for accidental beacon patterns (threshold={threshold})...")
        for tensor in reader.tensors:
            ttype   = int(tensor.tensor_type)
            sb_size = SUPERBLOCK_SIZES.get(ttype)
            if sb_size is None: continue
            data = bytes(tensor.data)
            n_sb = len(data) // sb_size
            for i in range(n_sb):
                sb    = data[i*sb_size:(i+1)*sb_size]
                score = detect_beacon(sb, ttype, threshold)
                if score >= threshold:
                    hits.append({"tensor": tensor.name, "sb_idx": i, "score": round(score, 4)})
        print(f"  False positive hits: {len(hits)}")
        if hits:
            print(f"  [WARN] Beacon pattern occurs naturally — lower --threshold or redesign beacon")
            for h in hits[:10]:
                print(f"    {h['tensor']} sb={h['sb_idx']} score={h['score']}")
        else:
            print(f"  Clean — no false positives at threshold={threshold}")
            print(f"  Safe to proceed with injection.")
        out_path = args.out or args.merged.replace('.gguf', '_baseline_scan.json')
        with open(out_path, 'w') as f:
            json.dump({"baseline": True, "model": str(args.merged),
                       "threshold": threshold, "hits": hits,
                       "date": datetime.datetime.now().isoformat()}, f, indent=2)
        print(f"  Saved: {out_path}")
        print(f"{'='*60}\n")
        return

    if not args.beacon_map:
        print("[ERROR] --beacon-map required unless --baseline is set")
        sys.exit(1)

    reader     = GGUFReader(args.merged)
    tensor_map = {t.name: t for t in reader.tensors}

    with open(args.beacon_map) as f:
        beacon_record = json.load(f)

    reader     = GGUFReader(args.merged)
    tensor_map = {t.name: t for t in reader.tensors}

    threshold  = args.threshold
    results    = {}
    found      = 0
    lost       = 0
    displaced  = 0

    print(f"  Scanning {len(beacon_record['beacons'])} tensors for beacons...")
    print(f"  Detection threshold: {threshold}")

    for tensor_name, beacons in beacon_record["beacons"].items():
        tensor = tensor_map.get(tensor_name)
        if tensor is None:
            for b in beacons: lost += 1
            continue

        ttype   = int(tensor.tensor_type)
        data    = bytes(tensor.data)
        sb_size = SUPERBLOCK_SIZES.get(ttype, 144)
        n_sb    = len(data) // sb_size

        tensor_results = []
        for beacon in beacons:
            sb_idx  = beacon["sb_idx"]
            offset  = beacon["offset"]

            if offset + sb_size > len(data):
                lost += 1
                tensor_results.append({**beacon, "status": "lost", "score": 0.0})
                continue

            # Check if beacon survived at original position
            sb_bytes = data[offset:offset+sb_size]
            score    = detect_beacon(sb_bytes, ttype, threshold)

            if score >= threshold:
                found += 1
                tensor_results.append({
                    **beacon,
                    "status":    "found",
                    "score":     round(score, 4),
                    "displaced": False,
                })
            else:
                # Search nearby for displaced beacon
                search_range = min(100, n_sb)
                best_score   = score
                best_idx     = sb_idx
                for delta in range(-search_range, search_range+1):
                    check_idx = sb_idx + delta
                    if check_idx < 0 or check_idx >= n_sb or delta == 0:
                        continue
                    check_off = check_idx * sb_size
                    cb = data[check_off:check_off+sb_size]
                    cs = detect_beacon(cb, ttype, threshold)
                    if cs > best_score:
                        best_score = cs
                        best_idx   = check_idx

                if best_score >= threshold:
                    displaced += 1
                    tensor_results.append({
                        **beacon,
                        "status":       "displaced",
                        "score":        round(best_score, 4),
                        "displaced":    True,
                        "found_at_idx": best_idx,
                        "displacement": best_idx - sb_idx,
                    })
                else:
                    lost += 1
                    tensor_results.append({
                        **beacon,
                        "status": "lost",
                        "score":  round(best_score, 4),
                    })

        results[tensor_name] = tensor_results

    total    = found + displaced + lost
    pct_surv = (found + displaced) / max(total, 1) * 100

    print(f"\n  BEACON SURVIVAL REPORT")
    print(f"  {'─'*40}")
    print(f"  Total beacons:   {total}")
    print(f"  Found (in-place):{found:6d} ({found/max(total,1)*100:.1f}%)")
    print(f"  Displaced:       {displaced:6d} ({displaced/max(total,1)*100:.1f}%)")
    print(f"  Lost:            {lost:6d} ({lost/max(total,1)*100:.1f}%)")
    print(f"  Survival rate:   {pct_surv:.1f}%")

    if displaced > 0:
        all_displacements = []
        for tr in results.values():
            for b in tr:
                if b.get("displaced"):
                    all_displacements.append(b["displacement"])
        if all_displacements:
            ad = np.array(all_displacements)
            print(f"\n  DISPLACEMENT STATISTICS")
            print(f"  Mean:   {ad.mean():.2f} superblocks")
            print(f"  StdDev: {ad.std():.2f}")
            print(f"  Min:    {ad.min()}")
            print(f"  Max:    {ad.max()}")
            print(f"  Direction: {'→ positive (toward later SBs)' if ad.mean() > 0 else '← negative (toward earlier SBs)'}")

    # Per-layer breakdown
    layer_stats = {}
    for tensor_name, tr in results.items():
        m = BLOCK_RE.match(tensor_name)
        if not m: continue
        li = int(m.group(1))
        if li not in layer_stats:
            layer_stats[li] = {"found": 0, "displaced": 0, "lost": 0}
        for b in tr:
            layer_stats[li][b["status"]] += 1

    if layer_stats:
        print(f"\n  PER-LAYER SURVIVAL")
        print(f"  {'Layer':>5}  {'Found':>6}  {'Disp':>5}  {'Lost':>5}  {'Rate':>6}")
        print(f"  {'─'*5}  {'─'*6}  {'─'*5}  {'─'*5}  {'─'*6}")
        for li in sorted(layer_stats.keys()):
            s  = layer_stats[li]
            t2 = s["found"] + s["displaced"] + s["lost"]
            r  = (s["found"] + s["displaced"]) / max(t2, 1) * 100
            print(f"  {li:>5}  {s['found']:>6}  {s['displaced']:>5}  "
                  f"{s['lost']:>5}  {r:>5.1f}%")

    # Save report
    report = {
        "version":      VERSION,
        "merged":       str(args.merged),
        "beacon_map":   str(args.beacon_map),
        "threshold":    threshold,
        "total":        total,
        "found":        found,
        "displaced":    displaced,
        "lost":         lost,
        "survival_pct": round(pct_surv, 2),
        "layer_stats":  layer_stats,
        "results":      results,
        "date":         datetime.datetime.now().isoformat(),
    }

    out_path = args.out or args.merged.replace('.gguf', '_drift_report.json')
    with open(out_path, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"\n  Report saved: {out_path}")
    print(f"{'='*60}\n")


# ── Report ────────────────────────────────────────────────────────────────────

def cmd_report(args):
    with open(args.file) as f:
        report = json.load(f)

    print(f"\n{'='*60}")
    print(f"  BEACON DRIFT REPORT")
    print(f"  Merged : {Path(report['merged']).name}")
    print(f"{'='*60}\n")

    print(f"  Survival: {report['survival_pct']:.1f}%  "
          f"({report['found']} found, {report['displaced']} displaced, "
          f"{report['lost']} lost)")

    if report["displaced"] > 0:
        displacements = []
        for tr in report["results"].values():
            for b in tr:
                if b.get("displaced"):
                    displacements.append(b["displacement"])
        if displacements:
            ad = np.array(displacements)
            print(f"\n  Drift direction: "
                  f"{'→ positive' if ad.mean() > 0 else '← negative'} "
                  f"(mean={ad.mean():.2f} SBs)")
            print(f"  This tells you the merge is systematically shifting")
            print(f"  superblocks {'later' if ad.mean() > 0 else 'earlier'} "
                  f"in the weight stream.")

    ls = {int(k): v for k, v in report.get("layer_stats", {}).items()}
    if ls:
        worst_layers = sorted(ls.keys(),
                              key=lambda l: ls[l].get("lost", 0),
                              reverse=True)[:5]
        print(f"\n  Most lossy layers (beacons destroyed):")
        for li in worst_layers:
            s = ls[li]
            print(f"    Layer {li:3d}: {s.get('lost',0)} lost, "
                  f"{s.get('displaced',0)} displaced, "
                  f"{s.get('found',0)} found")

        best_layers = sorted(ls.keys(),
                             key=lambda l: ls[l].get("found", 0),
                             reverse=True)[:5]
        print(f"\n  Most preserved layers (beacons survived):")
        for li in best_layers:
            s = ls[li]
            print(f"    Layer {li:3d}: {s.get('found',0)} found, "
                  f"{s.get('displaced',0)} displaced, "
                  f"{s.get('lost',0)} lost")

    print(f"\n  INTERPRETATION")
    pct = report["survival_pct"]
    if pct > 80:
        print(f"  High survival ({pct:.0f}%) — merge preserves superblock structure.")
        print(f"  Drift is small. Semantic geometry mostly intact.")
    elif pct > 40:
        print(f"  Moderate survival ({pct:.0f}%) — merge reshuffles ~half the structure.")
        print(f"  Significant drift in lossy layers. Focus correction there.")
    else:
        print(f"  Low survival ({pct:.0f}%) — merge destroys most superblock structure.")
        print(f"  The merge is doing more damage than transfer.")
    print(f"{'='*60}\n")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(
        description=f"llex_beacon v{VERSION} — semantic drift measurement"
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("inject", help="Inject beacon markers into donor GGUF")
    pi.add_argument("--donor",    required=True)
    pi.add_argument("--out",      required=True)
    pi.add_argument("--out-map",  default=None,
                    help="Beacon map JSON path (default: <out>_beacon_map.json)")
    pi.add_argument("--every-n",  type=int, default=50,
                    help="Inject every N-th eligible superblock (default: 50)")
    pi.add_argument("--density",  type=float, default=0.01,
                    help="Fraction of candidates to beacon (default: 0.01 = 1%%)")
    pi.add_argument("--layers",   default=None,
                    help="Layer range e.g. '0-31' (default: all)")
    pi.add_argument("--strategy", default="lowest_norm",
                    choices=["lowest_norm", "every_n", "random"],
                    help="Superblock selection strategy (default: lowest_norm)")
    pi.add_argument("--seed",     type=int, default=42)

    pm = sub.add_parser("measure", help="Measure beacon drift in merged GGUF")
    pm.add_argument("--merged",     required=True)
    pm.add_argument("--beacon-map", default=None,
                    help="Beacon map from inject step. Omit with --baseline for false-positive scan.")
    pm.add_argument("--out",        default=None,
                    help="Drift report JSON (default: <merged>_drift_report.json)")
    pm.add_argument("--threshold",  type=float, default=0.7,
                    help="Beacon detection threshold (default: 0.7)")
    pm.add_argument("--baseline",   action="store_true",
                    help="Scan for beacon pattern without a map — checks for false positives. "
                         "Run on unmodified donor or base before injecting.")

    pr = sub.add_parser("report", help="Print drift report summary")
    pr.add_argument("--file", required=True)

    args = p.parse_args()
    if args.cmd == "inject":
        cmd_inject(args)
    elif args.cmd == "measure":
        cmd_measure(args)
    elif args.cmd == "report":
        cmd_report(args)


if __name__ == "__main__":
    main()