# Foreword

The rest of this sounds a lot fancier than I can word it and for good reason. Like this entire project, all the heavy lifting was done between bouncing back and forth between Claude.AI, Grok, DeepSeek, and ChatGPT. If I contributed anything meaningfuly maybe it was the idea behind it and a few odd words here and there, but the math, coding, all the real work was handled by automation. Think of it as much as an experiment in what a true amateur can do with tools way more advanced than anything he has the right to know fully. 

The attempt was real, the end result, not so much. Well funded labs run by actual smart people with fancy degrees, or at the very least certifications, haven't been able to crack the problem of cross-family model merging. I figured, I have the time, stubborness, and foolishness to think I could do it. Well I couldn't. It was however, interesting. I'm releasing this repo not so much as a monument to my triumph so much as in maybe someone else can find something genuinely useful in the approaches tried here. If something new or novel actually was found out here, I don't care if you get rich off it, just maybe consider tossing 20 bucks this way for a Big Mac. (That is a joke.) 

My main idea was to try and merge gguf to gguf files, since safetensors can take up a lot of system memory. I wasn't able to achieve that either, frankly, but hopefully you can get something useful out of this, even if it's just a laugh for a programmer buddy or yourself. Inside the file repo is the distillation of what the project entailed in its purest form. Additionally there is a file named llex_ring_write_g2.py. I realized I'd hit a real, solid wall that I can't figure out a way around, so just started requesting more and more absurd interpolation methods. None of them work, but it was funny.

Whether this is worth the disk space on githubs servers I'll leave up to the admins to figure out, but it's been an odd run and I hope you find this, if nothing else, interesting. It might not work, but it was fun.


# Shadow LLeX — Cross-Architecture GGUF Behavior Distillation

A research project attempting to transfer behavioral patterns from one GGUF language model into another without retraining, operating entirely on quantized weight files.

**Status: Incomplete. The cross-architecture merge problem was not solved. The diagnostic findings are the result.**

---

## What We Were Trying To Do

Transfer the agentic behavior of a 7B fine-tuned model (AgentFlow Slime, Qwen2.5 architecture) into a smaller 3B base model (Nanbeige 4.1, different architecture and hidden dimension) — without inference, without training, using only the quantized GGUF weight files.

The hypothesis: if you can identify what behavioral patterns look like in weight space, you can extract them from one model and write them into another.

Hardware: Ryzen 5800X, RX 7900 XT (20GB VRAM), 64GB RAM, Windows 11 + WSL2, ROCm.

---

## The Pipeline (What Was Built)

### Core approach: Probe/Solve Distillation

Instead of blending weights directly, the pipeline:

1. Computes a G matrix — pairwise cosine similarity between donor and base superblocks, used to find probe directions
2. SVD of G → probe vectors that span the most-similar subspace between models
3. Analytical forward pass: `H = probe @ W`, capturing what each model does to those probe inputs
4. Interpolates the hidden states: `H_blend = interp(H_base, H_donor, t)`
5. Least-squares solve: find `W_out` such that `probe @ W_out ≈ H_blend`
6. Requantizes `W_out` back into the base model's superblock structure

The idea: rather than blending weights (which live in incompatible coordinate systems), blend behaviors (hidden state activations) and then solve for weights that produce those behaviors.

---

## The Haystack Principle

The core insight driving the pipeline design: when merging two quantized models, the superblock scale factors (the `d` and `dmin` values in Q4_K) carry more semantic information than the quantized integer values. The integers encode relative weight relationships within a superblock; the scale factors encode the magnitude envelope.

The Haystack formula:

```
merged_scale = base_scale × sqrt(Q1 × Q2) / Q2
```

Where Q1 and Q2 are the effective bits-per-weight of the donor and base quantization types. The geometric mean `sqrt(Q1 × Q2)` defines a natural merged quantization level — not inherited from either parent but derived from both.

Boundary conditions:
- Q1 = Q2 → ratio = 1.0 → identity (self-merge produces original)
- Q1 > Q2 (donor is higher precision) → scale expands
- Q1 < Q2 (donor is lower precision) → scale compresses

The G matrix extends this: instead of a global scale ratio, compute per-superblock cosine similarity between donor and base block scales, use that as a fidelity score, and weight the blend accordingly. High-fidelity superblocks get more donor influence; low-fidelity superblocks fall back toward base.

This is sound for same-architecture merges. The orthogonality finding shows why it breaks for cross-architecture: the block scales are pointing in unrelated directions, so cosine similarity is noise rather than signal.

---

## Key Findings

### 1. Temporal Face Structure (Novel)

Scanning the pairwise intersection of top-5% column norm masks across all attention weight layers reveals persistent structural clusters — "temporal faces" — that are completely stable under weight perturbation.

```
Cluster C0: layers 1-31, strength 42.7%
```

This structure:
- Survived every merge attempt (t=0.0 through t=1275, Gaussian curves, Fibonacci curves, negative t, TIES, anchor delta)
- Is identical between donor and base despite different architectures
- Cannot be moved by any weight arithmetic we attempted

The temporal face appears to be a fundamental property of transformer attention geometry that emerges from training, not from architecture choices. It may represent the model's "temporal processing identity."

### 2. Beacon Drift Measurement (Novel Diagnostic Tool)

We developed a system for injecting known reference points (beacons) into GGUF weight files and measuring where they end up after a merge.

Beacon design: 4-byte magic sequence `0xB3 0xAC 0x04 0xED` injected at a fixed offset within sacrificial low-norm superblocks. Zero false positives on unmodified models.

Results:
- **Base model beacons through merge: 100% survival** — the merge uses base model superblock structure as a template. Base bytes are preserved.
- **Donor model beacons through merge: 0% survival** — donor weights are completely destroyed by the dequant/solve/requant pipeline. No donor superblock structure makes it into the output.

This is a concrete, reproducible result: the probe/solve distillation pipeline does not transfer donor weight structure. It generates new weights in base model coordinate space derived from the behavioral interpolation. Whether those new weights carry meaningful donor behavior depends entirely on whether the hidden state interpolation is meaningful.

### 3. Activation Space Orthogonality (The Wall)

We measured cosine similarity between output.weight rows for tokens that appear in both vocabularies (50.8% exact string matches between the two models).

**Mean cosine similarity: -0.0002**

This is essentially zero. The same token string ("hello", "the", " I") maps to completely different vector directions in the two models' output spaces. The models learned the same language from completely different geometric directions and ended up in spaces that do not touch.

This finding explains why every merge approach produced "token soup": the probe/solve pipeline generates weights in base model space, but the behavioral interpolation is trying to map between spaces that are orthogonally unrelated. The resulting weights satisfy neither model's geometry.

### 4. Logit Inspection as Merge Diagnostic

Running `llm(prompt, max_tokens=1, logprobs=5)` before and after a merge provides a direct readout of where the hidden states are landing in vocabulary space.

Baseline comparison:
```
Base Nanbeige:  \n at -0.06  (94% confidence, coherent response)
AgentFlow:       I at -0.51  (agentic pattern, "I can help...")
Gaussian blend: stra at -1.82 (flat, uncertain, neither model)
```

The blend is not interpolating between the two distributions. It's landing in a confused mixed space orthogonal to both. This should be the first diagnostic run on any merge output.

### 5. Vocabulary Reordering Has Effect

Reordering donor output.weight rows to match base vocabulary token order before TIES merge changed the logit distribution from the `sapp` attractor loop to a `bl` attractor loop — different wrong tokens but higher confidence and more coherent structure. The vocabulary alignment is a necessary preprocessing step even if insufficient on its own.

---

## What Might Actually Work

### Same-architecture merges

The probe/solve pipeline is theoretically sound when both models share the same architecture. The G matrix, SVD probing, and behavioral interpolation all assume compatible coordinate systems. For blending two fine-tunes of the same base model (e.g., two Qwen2.5-7B variants), this approach should work. The temporal face detection provides a validation tool.

### Trained adapter bridge

The only approach that can cross the orthogonality gap without training is the one that doesn't exist: a learned projection `A: [d_donor, d_base]` trained on paired activation examples. Both models run on the same prompts, the adapter learns to map donor logit distributions to base logit distributions, and the aligned donor output.weight can then be merged via TIES.

The infrastructure for this is partially built (`llex_adapter.py`) but the logit capture was returning zeros due to llama-cpp-python API issues. With working logit capture, this approach is worth completing.

### Vocabulary-first approach

The offset scan (`llex_offset_scan.py`) tests whether donor and base output.weight rows are orthogonal with a systematic row-index shift — i.e., whether donor[n] corresponds to base[n+k] for some constant k. If a peak exists in the cross-correlation, it would indicate a translational relationship that vocabulary string alignment misses. This was implemented but not yet run on the full models.

---

## Tools

### `llex_beacon.py`
Inject/measure/report beacon markers in GGUF files.

```bat
# Verify no false positives
python llex_beacon.py measure --merged model.gguf --baseline

# Inject beacons into donor
python llex_beacon.py inject --donor donor.gguf --out donor_beaconed.gguf --out-map beacon_map.json --every-n 10 --density 0.1

# Measure beacon survival after merge
python llex_beacon.py measure --merged merged.gguf --beacon-map beacon_map.json --out drift_report.json

# Print report
python llex_beacon.py report --file drift_report.json
```

### `llex_vocab_align.py`
Vocabulary alignment and output.weight correction tools.

```bat
# Analyze vocabulary correspondence and compute drift map
python llex_vocab_align.py analyze --base base.gguf --donor donor.gguf --out alignment.json

# Reorder donor output.weight to match base vocabulary order
python llex_vocab_align.py reorder --donor donor.gguf --base base.gguf --out donor_reordered.gguf

# Apply learned translatrix (linear map between token spaces)
python llex_vocab_align.py translatrix --merged merged.gguf --alignment alignment.json --out merged_corrected.gguf --strength 0.3
```

### `llex_offset_scan.py`
Scan for systematic row-index offset between donor and base output.weight spaces.

```bat
# Coarse scan first (fast)
python llex_offset_scan.py --donor donor.gguf --base base.gguf --range 5000 --coarse --sample 2000 --out offset_scan.json

# Fine scan if coarse finds a peak
python llex_offset_scan.py --donor donor.gguf --base base.gguf --range 500 --step 1 --sample 10000 --out offset_scan_fine.json
```

### `llex_ring_write_g2.py`
The full distillation pipeline. Contains the probe/solve core plus a large collection of experimental interpolation modes. The useful flags:

```bat
# Standard Gaussian blend (best result found)
python llex_ring_write_g2.py distill --donor donor.gguf --base base.gguf --out out.gguf --t 0.15 --interp lerp --curve gaussian --curve-sigma 0.4

# TIES merge with vocabulary-reordered donor
python llex_ring_write_g2.py ties --donor donor_reordered.gguf --base base.gguf --out out.gguf --t 1.0 --density 0.2

# Logit inspection (run before and after any merge)
python -c "from llama_cpp import Llama; llm = Llama('model.gguf', n_ctx=64, logits_all=True, verbose=False); out = llm('Hello, how are you?', max_tokens=1, logprobs=5); print(out['choices'][0]['logprobs']['top_logprobs'])"
```

---

## Dependencies

```
pip install numpy gguf scipy llama-cpp-python
```

ROCm or CUDA optional (`--gpu` flag). All core operations run on CPU.

---

## What This Is Not

This is not a working merge tool for production use. It is a research artifact documenting what was tried, what was measured, and what the measurements showed. The negative results (orthogonality, 0% beacon survival, token soup) are the primary contribution.

If you're attempting cross-architecture GGUF merging, the short version is: the weight spaces are orthogonal, weight arithmetic cannot bridge them, and any approach that doesn't involve a trained projection will produce token soup. The tools here can help you measure and verify that for your specific model pair.

---

##BONUS

Hello, real person again. Interrupting the end of this generated message to include something else AI-Generated, except for the initial equation itself. The thing that started this whole rabbit-hole, what is referenced as the Haystack Principle (named after a song by the Megas, good band check 'em out). I don't know if there's anything actually useful here, but like all of this, if nothing else it's interesting. So as always do as you will with it - just know this was an honest attempt by someone who didn't know any better. That is all.

##Back to your AI-Generated Shenanigans#
---

The Haystack Principle — Framework Summary
The Haystack Principle is the unifying name for the framework described in this paper. The name captures the central thesis: the signal is always in there. The needle does not disappear when a block gets crushed by superblock normalization. The concept does not vanish when an embedding vector drifts after transport. The winning ticket does not cease to exist when it is buried under low-magnitude weights. The information is in the haystack. The algorithms are the magnet.

Named after "The Haystack Principle" by The Megas.

8.0 The SQR-QQ-QRI Formula
The complete pipeline is expressed in one line:

S⁰ = SQ₂R − (√(Q₁ × Q₂))/Q₂ − Q₁RI

Symbol	Meaning	Implementation
S	Superblock comparison matrix — the G operator	G_{i,j} = (1/4) Σ (Śhat_i · T̂_{4(j-1)+l}), batched cosine similarity across groups of 4
Q₁	Donor quantization level (bits per weight)	get_quant_bits(donor_tensor_type): Q3_K=3, Q4_K=4, Q5_K=5, Q6_K=6
Q₂	Base/receiver quantization level (bits per weight)	get_quant_bits(base_tensor_type)
R	Reference — unmodified base superblock	Original base superblock bytes, ground truth before transport
I	Inference — final reconstructed output	Requantized merged superblock ready for model inference
√(Q₁×Q₂)	Geometric mean quantization interaction	Applied to super_scale: merged_scale = base_scale × √(Q₁×Q₂) / Q₂

Boundary condition: when Q₁ = Q₂, the ratio √(Q²) / Q = 1.0, and the super_scale is unchanged. The formula reduces to identity. This is the S⁰ = I condition.

Directionality: swapping Q₁ and Q₂ in the outer terms (SQ₁R and Q₂RI) reverses the merge direction — small-to-large versus large-to-small. The geometric mean middle term is symmetric; only the reference and inference terms encode direction.

Direction	Formula	Effect on super_scale
Small donor → large base (Q₁ < Q₂)	S⁰ = SQ₂R − √(Q₁×Q₂) − Q₁RI	ratio < 1 — scale compressed toward donor precision
Large donor → small base (Q₁ > Q₂)	S⁰ = SQ₁R − √(Q₁×Q₂) − Q₂RI	ratio > 1 — scale expanded toward donor precision
Same precision (Q₁ = Q₂)	Either form	ratio = 1.0 — identity, no super_scale change


## Acknowledgments

Built over approximately two months of late-night experiments. Four-model review workflow throughout: Claude, DeepSeek, ChatGPT, Grok. DeepSeek contributed several interpolation modes and the logit capture approach.

---

## License

MIT. Do whatever you want with it. If something here gives you an idea that works, that would be genuinely nice to know.
