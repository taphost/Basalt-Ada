<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/basalt-ada-lockup-dark.png">
    <img src="assets/basalt-ada-lockup-light.png" alt="Basalt-Ada" width="460">
  </picture>
</p>

<h3 align="center">NVIDIA Ada Lovelace (<code>sm_89</code>) Port &amp; Optimization Fork of <a href="https://github.com/jesdga95/basalt">Basalt</a></h3>

<p align="center">
  Local 3-tier (VRAM &rarr; System RAM &rarr; NVMe SSD) MoE &amp; dense inference engine with elastic VRAM KV cache, speculative drafting, and dynamic GPU Vision &mdash; tuned for consumer RTX 40-series GPUs on Windows x64 and Linux x64.
</p>

<p align="center">
  <img src="docs/img/frontend.gif" alt="Basalt web UI streaming a reply" width="720">
</p>

---

## Overview

**Basalt-Ada** adapts [Basalt](https://github.com/jesdga95/basalt) (upstream targets NVIDIA Blackwell `sm_120`) to **NVIDIA Ada Lovelace (`sm_89`)** GPUs with 12 GB–24 GB VRAM, while adding support and fast paths for newer hybrid MoE models.

A model's attention/recurrent trunk, dense layers, KV cache, drafter, and hottest routed experts stay in **VRAM**; colder experts sit pinned in **System RAM** (`AVX2` / `AVX-512`); and any overflow spills cleanly to **NVMe SSD** (`Direct I/O` / `mmap`). The built-in server speaks both the **OpenAI** (`/v1/chat/completions`, `/v1/responses`) and **Anthropic** (`/v1/messages`) APIs.

### What Basalt-Ada Adds
- **Native `sm_89` CUDA Kernels:** Ada-tuned zero-copy VRAM MMQ prefill (`LDG` weight pointers), IEEE-exact fused SwiGLU-MMQ quantization, register-cached prompt router, fused `N=2048/NE=256/K=8` verify router, DP4A/MMA MoE decode, fused GDN/QSA/MLA/KDA paths, `Q6_K/Q6_K` decode pair, and bit-exact multi-token AVX2 `Q6_K` CPU dot products.
- **Extended Model Support:**
  - **Qwen4-35B-A3B (`qwen4exp`):** Dynamic geometry (`HV=32`), 160M-row `Q5_1` Engram/PLE streaming from NVMe, **DFlash2** block-diffusion drafting (`--drafter dflash2 --spec 8` with mapped `Q8_0` listed draft-vocab head + 1,024-entry dynamic context ring, online-calibrated adaptive confidence window, and async CPU/GPU draft overlap) plus `Q8_0` MTP, dynamic GPU Vision, and 1M native context.
  - **Qwen3.6-35B-A3B-MTP (`qwen35moe`):** `HV=32` GDN prefill/decode, MTP drafting, `--kv k8v4`, `--zha` sparse far-KV decode, and dynamic GPU Vision.
  - **Ling-3.2-Air (`bailingmoe3`):** 124B total / 5.1B active hybrid KDA + MLA-ZHA model with mixed per-layer expert quantizations, MTP drafting, and dynamic Vision (`ling3vl`).
- **Elastic VRAM KV + `k8v4` on 12 GB Cards:** Elastic KV dynamically trades VRAM expert slots for KV cells as context grows, allowing **Qwen4-35B-A3B `UD-Q5_K_XL` (41.8 GiB)** to run **512K context + dynamic GPU Vision** on a single 12 GB RTX 4070 SUPER (`--kv k8v4`).
- **Windows WDDM &amp; Multi-CCD Hardening:** WDDM prefill route-snapshot gate &amp; non-blocking slot probe, elastic KV paged-driver telemetry lag guard with 4-pass shrink retry, Windows L3 CCD thread pinning (`SetThreadGroupAffinity`), and a **DirectDecode 512 MiB floor** freeing `+1.0–1.4 GiB` of extra RAM for pinned experts on 32 GB systems.

---

## Supported Models

Basalt-Ada ships **9 built-in architectures** (select with `-DBASALT_MODELS=...` at configure time):

| Model Family | Arch ID | Tested / Supported Packs &amp; Formats | Native Context | KV Modes | Speculative Drafting | Vision | Guide |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Qwen4-35B-A3B** | `qwen4exp` | Unsloth `UD-Q4_K_XL`, `UD-Q5_K_XL`, `UD-Q6_K_XL`, `Q8_0` + `DFlash2` / `Q8_0` MTP | 1,048,576 | `fp16`, `int8`, `k8v4`, `q4_0` | DFlash2 / MTP (`--spec 8`) | Image + Video | [guide](docs/models/qwen38-flash-next.md) |
| **Qwen3.8-Flash-Next** | `qwen4exp` | `NVFP4-DQ6_K`, `GSQ-RCO`, Unsloth `UD-*`, `Q8_0` | 262,144 (YaRN+) | `fp16`, `int8`, `k8v4`, `q4_0` | MTP (`--spec 8`) | Image + Video | [guide](docs/models/qwen38-flash-next.md) |
| **Qwen3.6-35B-A3B-MTP** | `qwen35moe` | GGUF (`UD-IQ4_NL`, `Q4_K_M`, etc.) + MTP + `mmproj` | 262,144 | `fp16`, `int8`, `k8v4`, `q4_0` | MTP | Image | — |
| **Ling-3.2-Air** (124B-A5.1B) | `bailingmoe3` | GGUF (`IQ1_M`, `IQ2_XXS`, `IQ2_S`, `Maya-S`) | 262,144 | `fp8`, `fp16` | MTP | Image | [guide](docs/models/bailingmoe3.md) |
| **Inkling 2 Mini** (series) | `inkling2` | `NVFP4-MX8`, `UD-Q4_K_XL`, `GSQ-RCO`, `Caveling`, `Ember`, `Swift`, `Unbound-v3` | 1,048,576 | `fp16`, `fp8`, `int8`, `nvfp4` | DSpark / DFlash 2 | Image | [guide](docs/models/inkling2.md) |
| **Qwen3.8-27B** | `qwen35` | `QUASAR-NVFP4` + `DFlash 2` | 262,144 (YaRN+) | `fp16`, `int8`, `nvfp4` | DFlash 2 / MTP | Image + Video | [guide](docs/models/qwen38-27b.md) |
| **DeepSeek-V4.1-Flash** | `deepseek41` | `UD-IQ1_M` + `DSpark` | 1,048,576 | `fp8`, `fp16` | DSpark | Image | [guide](docs/models/deepseek41.md) |
| **Hy4-flash** | `hy4flash` | `NVFP4` + `DFly2` | 1,048,576 | `fp16`, `fp8` | DFly2 | Image | [guide](docs/models/hy4-flash.md) |
| **ERNIE-5.5-Flash** | `ernie55` | `MXFP4` + `DSpark` | 1,048,576 | `fp8`, `fp16` | DSpark | No | [guide](docs/models/ernie55.md) |
| **Gemma 4** (26B-A4B / 31B / 12B) | `gemma4` | `NVFP4-F8`, `F8` | 262,144 | `fp16`, `fp8` | Assistant drafter | 26B-A4B &amp; 31B | [guide](docs/models/gemma4.md) |

---

## Requirements &amp; Building (`sm_89`)

### Requirements
- **GPU:** NVIDIA Ada Lovelace (`sm_89`, RTX 40-series, 12 GB+ VRAM recommended)
- **OS &amp; CPU:** Windows 10/11 x64 or Linux x86-64 with AVX2 (AVX-512 supported)
- **Toolchain:** CUDA 13.x, CMake 3.24+, Ninja, MSVC 2022/18 (Windows) or GCC 13+ (Linux), Python 3.10+
- **Memory &amp; Storage:** 32 GB+ system RAM recommended (64 GB+ keeps all 35B-A3B `Q5_K_XL`/`Q6_K_XL` experts off SSD), fast PCIe 4.0 NVMe SSD for cold expert/Engram streaming

### Build from Source (Windows x64)
Run from an **x64 Native Tools Command Prompt** (or after calling `vcvars64.bat`):

```powershell
git clone https://github.com/KurrynDev13/Basalt-Ada && cd Basalt-Ada

cmake -S . -B build-ada -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_CUDA_ARCHITECTURES=89 `
  "-DBASALT_MODELS=qwen4exp;qwen35moe;bailingmoe3;inkling2"

cmake --build build-ada -j
pip install -r requirements.txt
```

> Use `-DBASALT_MODELS=all` to compile every architecture. On Linux, omit `-G Ninja` (or keep it if `ninja` is installed). Binaries are placed in `bin/` (`basalt.exe`, `basalt-bench.exe`, `basalt-probe.exe`, `basalt-vision.exe`).

---

## Converting Models to `.basalt`

All conversions are handled by [`tools/convert/convert.py`](tools/convert/convert.py) and produce a single self-contained version-2 `.basalt` pack.

### 1. GGUF &rarr; `.basalt` (with Vision Projector &amp; Optional MTP)
Works for split or single GGUFs (`Qwen4-35B-A3B`, `Qwen3.8-Flash-Next`, `Qwen3.6-35B-A3B-MTP`, `Ling-3.2-Air`, `Inkling-2-Mini`):

```bash
# Point --gguf at shard 1 of a split GGUF (remaining shards are discovered automatically)
# For Qwen4-35B-A3B (qwen4exp), pass the standalone MTP GGUF or HF dir via --mtp-source:
python tools/convert/convert.py \
  --gguf models/gguf/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf \
  --mmproj models/gguf/mmproj-BF16.gguf \
  --mtp-source models/gguf/mtp-Qwen4-35B-A3B-Q8_0.gguf \
  --out models/Qwen4-35B-A3B-UD-Q5_K_XL.basalt \
  --name "Qwen4-35B-A3B UD-Q5_K_XL"
```
*Pass `--no-vision` instead of `--mmproj` if you do not need image/video input, omit `--mtp-source` if you plan to attach DFlash2 below, and add `--head-quant Q8_0` when the GGUF stores the head as Q6_K: the DFlash2 listed-head fast path reads a Q8_0 plain head.*

### 2. Attaching a Drafter to an Existing `.basalt` Pack
- **DFlash2 for `Qwen4-35B-A3B` (`qwen4exp`)** (recommended: higher acceptance length and no elastic draft KV, freeing enough VRAM for full 512K `--kv int8` on 12 GB; build the base pack with `--head-quant Q8_0` for the listed-head fast path):

```bash
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/hf/Qwen4-35B-A3B-Dflash2
python tools/convert/convert.py \
  --into models/Qwen4-35B-A3B-UD-Q5_K_XL.basalt \
  --dflash2 models/hf/Qwen4-35B-A3B-Dflash2 \
  --undo-dir models/undo_dflash2
```

- **MTP GGUF (`--into ... --mtp-gguf`)**: only for architectures like `bailingmoe3` (`Ling-3.2-Air`) and `hy4flash` that store `nextn` inside the main GGUF (`meta["mtp"]["layers"]`). For `qwen4exp`, pass `--mtp-source` during step 1 instead.

### 3. Hugging Face / Safetensors Checkpoint &rarr; `.basalt`
For native `NVFP4`, `FP4-Local`, or `MXFP4` checkpoints (`Inkling-2-Mini`, `Qwen3.8-27B`, `ERNIE-5.5-Flash`, `Gemma 4`):

```bash
# Inkling 2 Mini with DFlash 2 drafter
python tools/convert/convert.py \
  --checkpoint models/hf/Inkling-2-Mini \
  --dflash2 models/hf/DFlash2 \
  --out models/Inkling-2-Mini.basalt
```

### 4. Verifying a Pack &amp; Generating a Routing Profile (`.prof`)
```bash
# Bitwise verification of packed tensors against source GGUF shards
python tools/convert/convert.py \
  --verify models/Qwen4-35B-A3B-UD-Q5_K_XL.basalt \
  --gguf models/gguf/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf
```
To rank the hottest routed experts for your VRAM/RAM tiers, pass `--expert-profile-save models/MODEL.prof` during a warm run. Basalt automatically loads `<pack>.prof` on future launches.

---

## Quick Start

### 256K Lossless (`--kv int8`) on 12 GB VRAM + 32 GB RAM
```powershell
.\bin\basalt.exe serve models\Qwen4-35B-A3B-UD-Q5_K_XL.basalt `
  --port 8080 `
  --max-context 262144 `
  --kv int8 `
  --vision dynamic `
  --resident-experts `
  --spec 8
```

### 512K Full Context + Vision (`--kv k8v4`) on 12 GB VRAM + 32 GB RAM
`--kv k8v4` keeps Keys in full `INT8` and stores Values in Walsh-Hadamard-rotated `Q4_0`, freeing enough VRAM to reach **512K context** while still keeping `~700+` VRAM expert slots for **dynamic GPU Vision**:

```powershell
.\bin\basalt.exe serve models\Qwen4-35B-A3B-UD-Q5_K_XL.basalt `
  --port 8080 `
  --max-context 524288 `
  --kv k8v4 `
  --vision dynamic `
  --resident-experts `
  --spec 8
```
> `--drafter auto` (default) automatically picks DFlash2 if attached to the `.basalt` pack, or pass `--drafter dflash2` / `--drafter mtp` explicitly.

### Config File (`basalt_config.json`)
```json
{
  "version": 2,
  "models": [
    {
      "model": "models/Qwen4-35B-A3B-UD-Q5_K_XL.basalt",
      "max-context": 524288,
      "kv": "k8v4",
      "vision": "dynamic",
      "spec": 8
    }
  ],
  "engine": { "resident-experts": true },
  "server": { "port": 8080 }
}
```
```powershell
.\bin\basalt.exe serve --config basalt_config.json
```

---

## Benchmark Results (RTX 4070 SUPER 12 GB)

All measurements below were recorded on a single consumer desktop with **zero lossy routing flags** (`--route-prior` and `--route-tail-skip` off):

- **GPU:** NVIDIA GeForce RTX 4070 SUPER 12 GB (220 W board limit)
- **CPU:** AMD Ryzen 9 7900X (12C / 24T, Zen 4)
- **RAM:** 32 GB (2&times;16 GB) DDR5-6000 CL30 (ADATA XPG Lancer)
- **SSD:** Kingston KC3000 2 TB PCIe 4.0 NVMe
- **OS / CUDA:** Windows 11 x64, CUDA 13.5

### 1. Model Throughput Overview

| Model | Pack Size | Arch | KV | Spec | Prefill (`tok/s`) | Decode (`tok/s`) | Notes |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| **Qwen4-35B-A3B `UD-Q4_K_XL`** | 35.46 GiB | `qwen4exp` | `int8` | 8 | — | **112.1** | 8.5K-tok coding gen (`88.0%` GPU hit, `0.4%` SSD) |
| **Qwen4-35B-A3B `UD-Q5_K_XL`** | 41.83 GiB | `qwen4exp` | `int8` | 8 | **2,432** (9.6K) | **98.4** | 12.0K-tok coding gen; **HumanEval+ `153/164` Base / `147/164` Plus** |
| **Qwen4-35B-A3B `UD-Q6_K_XL`** | 50.03 GiB | `qwen4exp` | `int8` | 8 | **1,917** (9.6K) | **88.0** | 16.4K-tok coding gen; `64K→256K`: `3,589–3,774` pp / `49.1–56.2` tg |
| **Qwen3.8-Flash-Next `GSQ-RCO Coder`** | 58.09 GiB | `qwen4exp` | `int8` | 8 | **2,114–3,236** | **37.3–51.5** | `124K` &amp; `241K` multi-turn (`90%–97%` MTP acc); needle recall PASS @ `242K` |
| **Inkling-2-Mini `GSQ-RCO IQ3_XS`** | 12.01 GiB | `inkling2` | `fp8` | 4 | **3,859** (4K) | **105.5** | 1.2K-tok gen |
| **Inkling-2-Mini `APEX-I-MiniPlus V2.1`** | 14.57 GiB | `inkling2` | `fp8` | 4 | **2,775** (4K) | **89.3** | 1.1K-tok gen |
| **Inkling-2-Mini `UD-Q4_K_XL`** | 18.37 GiB | `inkling2` | `fp8` | 4 | **3,637** (16K) | **88.7** / 70.9 | `88.7 tok/s` (1.2K gen) / `70.9 tok/s` (30.4K long gen) |
| **Ember-2-Mini** | 15.21 GiB | `inkling2` | `fp8` | 4 | **2,796** (4K) | **87.4** | 23.7K-tok long gen |
| **Inkling-2-Mini `GSQ-RCO IQ4_XS`** | 14.99 GiB | `inkling2` | `fp8` | 4 | **3,566** (4K) | **81.3** | 1.2K-tok gen |
| **Caveling-2-Mini** | 18.25 GiB | `inkling2` | `fp8` | 4 | — | **78.8** | 8.8K-tok long gen |
| **Inkling-2-Mini `Unbound-v3 NVFP4-q8`** | 18.38 GiB | `inkling2` | `fp8` | 4 | — | **64.9** | 1.2K-tok gen |
| **Swift-Inkling-2-Mini `Q5_K_M`** | 21.70 GiB | `inkling2` | `fp8` | 4 | — | **56.6** | 2.8K-tok long gen |
| **Ling-3.2-Air `IQ1_M` / `Maya-S`** | 35.43 GiB | `bailingmoe3` | `fp8` | — | **528–937** | **19.1–20.2** | 124B-A5.1B multi-turn `4K→32K` (peak `54.3°C`, `125 W`) |

### 2. Qwen4-35B-A3B DFlash2 &amp; Ada Optimization Benchmarks (`--kv k8v4 --drafter dflash2 --spec 8`)
Measured with `basalt-bench` (`--seed 42`) with listed draft-vocab head, adaptive confidence window, zero-copy MMQ prefill, fused SwiGLU-MMQ quantize, and fused verify router:

| Pack &amp; Tier Mode | `pp8192` | `pp16384` | `tg conv` | `tg struct` | `tg prose` | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`UD-Q5_K_XL`** (warm `.prof` + adaptive swaps, `--ram-reserve-mib 1024`) | **2,887** | — | **89.1** (`68.9%` acc, `dl 2.06`) | **216.9** (`95.3%` acc, `dl 6.56`) | **87.0** (`55.3%` acc, `dl 1.69`) | Standalone `pp8192` `+25.0%` vs `2,309` pre-optimization baseline |
| **`AD-Q4_K_M`** (cold `--adapt-swaps 0`, ~1.1 GiB SSD spill) | **3,172** | **4,172** | **66.3** (`71.7%` acc, `dl 1.39`) | **113.5** (`97.9%` acc, `dl 6.19`) | **63.3** (`59.6%` acc, `dl 1.25`) | Adaptive confidence window: `+46.4%` conv / `+5.9%` struct / `+78.8%` prose vs fixed-8 DFlash2 |

The listed draft-vocab head needs a Q8_0 plain head in the pack; a GGUF conversion supplies it with `--head-quant Q8_0` (step 1 above).

### 3. Long-Context Elastic KV Scaling (`Qwen4-35B-A3B UD-Q5_K_XL` @ `--max-context 524288`)

| Context Depth | `--kv k8v4` (512K + Vision) | `--kv int8` (Lossless Baseline) |
| :--- | :--- | :--- |
| **Elastic KV Ceiling** | **524,288 cells** (full 512K) | 495,616 cells |
| **256K** (`~244K–253K`) | `3,997 t/s` pp · **38.8 t/s** tg · `1,841` VRAM slots · `64.8%` hit | `4,584 t/s` pp · **39.2 t/s** tg · `1,664` VRAM slots · `63.9%` hit |
| **384K** (`~375K–376K`) | `2,543 t/s` pp · **43.0 t/s** tg · `1,289` VRAM slots · `53.5%` hit | `2,459 t/s` pp · **41.0 t/s** tg · `926` VRAM slots · `48.0%` hit |
| **508K** (`499,250` tok) | `1,566 t/s` pp · **39.2 t/s** tg · `714` VRAM slots · **Needle Recall: PASS** | *Refused cleanly (HTTP 500)* — would drop below `331`-slot floor |
| **510K + Vision** (`500,040` tok) | **PASS** — `446` slots lent (`66 ms` encode), `392 t/s` pp · **38.4 t/s** tg (`704` slots left) | — |
| **Peak Thermals / Power** | `65.7°C`, `212.2 W`, `11,739 MiB` VRAM, min `2.99 GiB` free RAM | `64.0°C`, `219.3 W`, `11,749 MiB` VRAM, min `3.92 GiB` free RAM |

### 4. Real-World Agentic Coding + Vision Session (`Qwen4-35B-A3B UD-Q5_K_XL`, `262K` ctx, `--kv int8`)
Single-prompt autonomous Three.js build (`34,317` instanced voxels @ `60 fps` / `13` draw calls) with live browser screenshot inspection:

| Metric | Measured Result |
| :--- | :--- |
| **Duration / Requests** | **41.6 min** · **53 requests** (`76` tool calls) |
| **Peak Context / Cache Reuse** | **215,108 tokens** · `5.84M` KV-cached prompt tokens reused |
| **Fresh Prefill** | `501.7K` new tokens @ **3,002 tok/s** avg (**4,436 tok/s** peak on `144K` fill) |
| **Decode** | `177.0K` generated tokens @ **79.0 tok/s** avg (**102.3 tok/s** peak, **72.1 tok/s** @ `215K` ctx) |
| **MTP (`--spec 8`) / GPU Hit** | **78.7%** draft acceptance (`88.3K / 112.1K`) · **72.7%** GPU expert cache hit |
| **Dynamic GPU Vision** | **11 screenshots** across 5 turns (`302 ms` for 1 img, `1,009 ms` for 4 imgs) |
| **NVMe Spill Note (32 GB RAM)** | `4.9 GiB` cold experts spilled to NVMe, reading **2.43 TB** over 41.6 min (~1 GB/s avg); 64 GB RAM eliminates SSD expert reads |

---

## Documentation

- **Run &amp; Configure:** [running](docs/running.md), [configuration](docs/configuration/index.md), [models &amp; router](docs/configuration/models.md), [sampling](docs/configuration/sampling.md), [GPUs](docs/configuration/gpus.md), [documents](docs/configuration/documents.md)
- **Models &amp; Pack Format:** [models](docs/models/index.md), [the `.basalt` file](docs/model-file.md), [precision &amp; quality suite](docs/precision/index.md)
- **Development:** [building](docs/building.md), [adding a model](docs/architecture/adding-a-model.md), [contributing](CONTRIBUTING.md)

## Credits

- **Upstream Engine:** [Basalt](https://github.com/jesdga95/basalt) by jesdga95 and contributors
- **Upstream Adaptation:** [Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) by KurrynDev13 and contributors
- **Code Foundations:** [Strata](https://github.com/Niko1221/Strata) (MIT), [Infernix](https://github.com/Wallawalla47/Infernix) (Apache-2.0), [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT), and [NInfer](https://github.com/Neroued/ninfer) — see [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES)
- **Models &amp; Quantizations:** [Qwen](https://huggingface.co/Qwen), [inclusionAI](https://huggingface.co/inclusionAI) (Ling-3.2-Air), [DeepSeek](https://huggingface.co/deepseek-ai), [Tencent](https://huggingface.co/tencent) (Hy4-flash), Thinking Machines Lab (Inkling 2 Mini), [Baidu](https://huggingface.co/baidu) (ERNIE-5.5-Flash), [Google](https://huggingface.co/google) (Gemma 4), [Unsloth](https://huggingface.co/unsloth), [bartowski](https://huggingface.co/bartowski), [NVIDIA](https://huggingface.co/nvidia), [QUASAR-QAT](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4), [z-lab](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2), and [RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

## License

MIT — see [LICENSE](LICENSE).
