# Unlimited-SVG SFT · Ultra-Long-Context (335K) Multimodal MoE Fine-Tuning Framework

A production-ready **`ms-swift`** fine-tuning, evaluation, and interactive visualization framework for high-fidelity **Image-to-SVG** generation—capable of fine-tuning **`baidu/Unlimited-SVG` (3.35B MoE)** on unbroken **up to 335,000-token** SVGs on a **single 24 GB GPU (RTX 4090)**, plus a Day-0 **`Qwen/Qwen4-35B-A3B` (Native 1M Context)** recipe for high-VRAM GPUs (192 GB AMD MI300X/MI308X, H200, or multi-GPU).

📦 **Companion HuggingFace Dataset**: `lsmpp/anime-portrait-svg-v2` (50 unbroken semantic v2 anime portraits · 52,631 strokes · 42 train / 8 zero-leakage val)

---

## Highlights

- **335K Tokens on a Single 24 GB RTX 4090 (`peak 20.42 GiB` with AdamW)** via [`plugins/register_unlimited_svg.py`](plugins/register_unlimited_svg.py):
  - Upgrades eager `LlamaAttention` to fused **SDPA FlashAttention** + **YaRN RoPE** (`UNLIMITED_SVG_ROPE_FACTOR=10.5`).
  - **16K Token-Chunked Layer-0 Dense MLP & Layers 1–11 MoE** with differentiable sort-split expert dispatch + nested gradient checkpointing.
  - **16K Token-Chunked Liger Fused Linear Cross-Entropy** (never materializing `[1, L, 129280]` logits).
  - **Explicit CPU Offload of Layer-Boundary Checkpoints** (`~9.6 GiB` saved at 335K) + **16K Chunked Attention `q/k/v/o` LoRA Projections** (`~12.8 GiB` FP32 buffer peak eliminated while preserving exact FP32 LoRA precision).
  - Frozen MoE router gate (`mlp.gate`) + `aux_loss_alpha=0.001` preserving `0.9987–0.9995` normalized routing entropy across all `64/64` experts.
- **Lossless Semantic v2 SVG Canonicalizer** ([`data_prep/build_v2_full_dataset.py`](data_prep/build_v2_full_dataset.py)):
  - Eliminates `<filter>` boilerplate walls via SVG2 inline `filter="blur(Xpx)"`, preserves original semantic gradient IDs interleaved at first use, keeps `100%` of strokes (`52,631/52,631`), achieving **`1.043 / 255`** mean Chrome RGB MAE vs. raw SVGs.
- **256K–300K Long-Context Evaluator + Exact-Loop Safety Fuse** ([`training/eval_checkpoint.py`](training/eval_checkpoint.py)):
  - Token-weighted Val Loss across length tiers (`≤32K`, `32K–64K`, `>64K`), per-layer MoE routing entropy, and `ExactRepeatLoopStopper` to prevent infinite greedy loops without truncating genuine ultra-long SVG generation.
- **Interactive Web Demo Dashboard** ([`webdemo/monitor.html`](webdemo/monitor.html)):
  - Multi-run switcher, live Loss/PPL curves, length-tier / multi-track breakdowns, MoE entropy bar charts, cross-epoch portrait gallery, curtain wipe comparison, and stroke-by-stroke SVG replay.
- **Day-0 `Qwen/Qwen4-35B-A3B` Multimodal MoE Recipe** ([`training/qwen4/`](training/qwen4/)):
  - Native 1M-token context + 30-layer Gated DeltaNet linear attention, ready for `ms-swift` (`--experts_impl grouped_mm --enable_thinking false`).

---

## Repository Structure

```text
unlimited-svg-sft/
├── plugins/
│   └── register_unlimited_svg.py     # Custom ms-swift model & template plugin (335K single-24GB MoE engine)
├── training/
│   ├── run_v2_full_pipeline.py       # End-to-end 5-epoch full-length SFT & 256K evaluation orchestrator
│   ├── eval_checkpoint.py            # Val loss, MoE routing entropy, greedy gen + ExactRepeatLoopStopper
│   ├── smoke_test_swift.py           # Fast 1-step & VRAM sanity check
│   └── qwen4/
│       ├── train_qwen4_35b_a3b.sh    # ms-swift Day-0 Qwen4-35B-A3B recipe (192GB AMD / H200 / FSDP2)
│       └── eval_qwen4_checkpoint.py  # 300K native-context Qwen4 evaluator
├── data_prep/
│   ├── prepare_from_hf.py            # One-command HuggingFace dataset downloader & path setup
│   ├── build_v2_full_dataset.py      # Full-length semantic v2 canonicalizer
│   ├── svg_canonicalize.py           # 1024-grid lossless path & gradient canonicalizer
│   └── render_svgs.mjs               # Headless Chrome SVG->PNG renderer
├── webdemo/
│   ├── monitor.html / monitor.js / monitor.css   # Interactive training & visual validation dashboard
│   ├── index.html / app.js / styles.css          # Stroke-by-stroke SVG compression studio
│   └── sync_and_build_monitor.py                 # Telemetry sync & Chrome MAE/PSNR evaluator
└── docs/
    └── results_run1_vs_run2.md       # Full Run 1 (32K) vs. Run 2 (335K) empirical analysis
```

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Download the Companion Dataset from HuggingFace
```bash
python data_prep/prepare_from_hf.py   --repo-id lsmpp/anime-portrait-svg-v2   --local-dir ./data
```

### 3. Fine-Tune `baidu/Unlimited-SVG` (Up to 335K Tokens on a Single 24 GB GPU)
```bash
python training/run_v2_full_pipeline.py   --model-dir baidu/Unlimited-SVG   --data-dir ./data   --output-dir ./runs/ms_swift_v2_full_5ep   --gpu 0   --epochs 5   --rope-factor 10.5   --max-length 350000   --max-new-tokens 262144
```

### 4. Fine-Tune `Qwen/Qwen4-35B-A3B` (Native 1M Context, 192 GB AMD / H200)
```bash
MODEL_ID=Qwen/Qwen4-35B-A3B DATA_DIR=./data bash training/qwen4/train_qwen4_35b_a3b.sh
```

### 5. Launch the Interactive Training & Visual Evolution Dashboard
```bash
python -m http.server 18790 --bind 127.0.0.1
# Open http://127.0.0.1:18790/webdemo/monitor.html
```

---

## Empirical Results Summary

See [`docs/results_run1_vs_run2.md`](docs/results_run1_vs_run2.md) for the complete ablation between Run 1 (32K 3-track sliced) and Run 2 (335K full-length native semantic v2), including single-24GB VRAM benchmarks (`20.42 GiB` peak at `334,897` tokens), MoE routing health (`H = 0.9987`), and honest visual diagnostics explaining why scaling from 0.5B active (`Unlimited-SVG`) to 3B active (`Qwen4-35B-A3B`) unlocks full-portrait structural planning.

## License
MIT License — see [LICENSE](LICENSE).
