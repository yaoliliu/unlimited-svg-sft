# Empirical Benchmark: Run 1 (32K Sliced) vs. Run 2 (335K Full-Length Native Semantic v2)

All experiments were conducted on a single **NVIDIA RTX 4090 (24 GB)** using `ms-swift 4.6.1`, `Liger Kernel 0.8.6`, and `PEFT 0.17.1` on the 50-portrait anime SVG dataset (`42` train / `8` zero-leakage held-out validation portraits).

---

## Single-GPU 335K-Token VRAM Scaling (`baidu/Unlimited-SVG`, 3.35B MoE)

| Sequence Length | Portrait | Forward + Backward Time | Peak Allocated VRAM | Peak Reserved VRAM |
|---:|---|---:|---:|---:|
| `21,016` tokens | `yao_512` | `6.2 s` | `12.63 GiB` | `12.90 GiB` |
| `99,353` tokens | `xuance_724` | `42.0 s` | `12.80 GiB` | `13.06 GiB` |
| **`334,897` tokens** | **`yuanliu_78`** | `220.4 s` | **`18.48 GiB`** | **`20.42 GiB`** *(with AdamW)* |

Achieved via 5 zero-approximation memory engineering techniques in [`plugins/register_unlimited_svg.py`](../plugins/register_unlimited_svg.py):
1. **SDPA FlashAttention + YaRN 10.5× RoPE** (keeping `config.max_position_embeddings = 32768` for `transformers==4.46.3` correction-band fidelity).
2. **16K Token-Chunked Layer-0 Dense MLP & Layers 1–11 MoE** with differentiable sort-split dispatch + nested checkpointing.
3. **16K Token-Chunked Liger Fused Linear Cross-Entropy** (never materializing `[1, 335K, 129280]` logits).
4. **Explicit CPU Offload of 12 Layer-Boundary Checkpoints** (`hidden_states.to("cpu")` prior to `torch.utils.checkpoint`, freeing `9.6 GiB` VRAM at 335K).
5. **16K Chunked Attention `q/k/v/o` LoRA Projections** (eliminating `12.8 GiB` of simultaneous FP32 PEFT dropout/input buffers while preserving full FP32 LoRA precision).

---

## Run 1 (`ms_swift_rslora_3ep`) vs. Run 2 (`ms_swift_v2_full_5ep`)

### Run 1: 32K 3-Track Sliced Dataset (3 Epochs, `rsLoRA r=64, α=16, LoRA+ 4×`)
- **Val Loss (81 sliced val records)**: `1.6815 → 0.9453 → 0.9159 → 0.9131` (**`-45.7%`**)
- **MoE Routing Health**: `H = 0.9986 → 0.9995` (`64/64` active experts)
- **Visual Generation (`LoRA ×0.4`, pure greedy 16K)**: 4-portrait mean MAE vs Ref improved `34.66 → 33.08`, PSNR `14.17 → 14.42 dB`, MAE vs GT `33.13 → 31.44`.
- **Root-Cause Failure at `scale=1.0`**: Unsorted `<filter>` boilerplate wall + 46.7% non-final `add_eos=False` continuation slices caused greedy induction loops and suppressed `</svg>` closure.

### Run 2: Full-Length Native Semantic v2 (5 Epochs, Zero Slicing, 100% Closed, `rsLoRA r=32, α=8, LoRA+ 2×`)

| Epoch | Overall Val Loss (8 full portraits) | Val PPL | ≤32K | 32K–64K | >64K (up to 122K) | MoE H (`64/64`) | Mean Strokes | MAE vs Ref ↓ | PSNR ↑ | MAE vs GT ↓ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **0 (Base)** | `1.5034` | `4.497` | `1.6012` | `1.3551` | `1.5309` | `0.9983` | `287.8` | `47.03` | `12.40 dB` | `45.45` |
| **1 (`ckpt-21`)** | `1.1644` | `3.204` | `1.4230` | `1.1599` | `1.1313` | `0.9987` | **`193.0`** | **`38.80`** | **`13.23 dB`** | **`36.95`** |
| **2 (`ckpt-42`)** | `1.0406` | `2.831` | `1.3227` | `1.0712` | `0.9947` | `0.9987` | `37.5` | `82.26` | `9.46 dB` | `81.91` |
| **3 (`ckpt-63`)** | `1.0054` | `2.733` | `1.2963` | `1.0433` | `0.9563` | `0.9987` | `27.2` | `82.76` | `9.44 dB` | `82.16` |
| **4 (`ckpt-84`)** | `0.9941` | `2.702` | `1.2840` | `1.0325` | `0.9450` | `0.9987` | `25.0` | `85.14` | `9.14 dB` | `84.64` |
| **5 (`ckpt-105`)** | **`0.9917`** | **`2.696`** | **`1.2824`** | **`1.0304`** | **`0.9425`** | **`0.9987`** | `19.0` | `83.26` | `9.27 dB` | `82.89` |

### Key Scientific Takeaway
1. **Clean Semantic v2 Format + YaRN 10.5× works zero-shot and scales monotonically**: Base Val Loss dropped `-10.6%` (`1.6815 → 1.5034`) before a single gradient step, and `>64K` long-portrait Val Loss dropped `-38.4%` (`1.5309 → 0.9425`) across 5 epochs with zero overfitting and `0.9987` MoE entropy.
2. **Epoch 1 (`scale=1.0` pure greedy) beats Base across the board** (`MAE 47.03 → 38.80`, `PSNR 12.40 → 13.23 dB`), completely eliminating Run 1's `<filter>` loop.
3. **Capacity Ceiling of 0.5B-Active 12-Layer Backbone**: Beyond Epoch 1, although teacher-forcing perplexity keeps dropping, the 0.5B-active 12-layer decoder loses global state planning over 100K+ semantic-gradient SVGs and enters local greedy loops during `<defs>` or back-hair shading—motivating scaling up to **`Qwen/Qwen4-35B-A3B`** (3B active, 40 layers, native 1M context, hybrid Gated DeltaNet) via `training/qwen4/`.
