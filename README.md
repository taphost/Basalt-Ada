<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/basalt-ada-lockup-dark.png"><img src="assets/basalt-ada-lockup-light.png" alt="Basalt-Ada" width="460"></picture></p>

**Basalt-Ada** is the NVIDIA Ada Lovelace (`sm_89`) fork of [Basalt](https://github.com/jesdga95/basalt), rebased on upstream v0.7.2+. It is a local 3-tier inference engine (VRAM, system RAM, and NVMe SSD) for large language models: **Qwen3.8-Flash-Next**, **DeepSeek-V4.1-Flash**, **Qwen3.8-27B**, **Qwen4-35B-A3B**, **Qwen3.6-35B-A3B**, **Hy4-flash**, **Inkling 2 Mini**, **ERNIE-5.5-Flash**, **Gemma 4**, and **GLM-5.3-Flash**. It runs on RTX 40-series GPUs (`sm_89`) on Windows x64 and Linux x86-64, with optional multi-GPU peer, split, and pool modes. The built-in server speaks the OpenAI and Anthropic APIs.

<p align="center"><img src="docs/img/frontend.gif" alt="The Basalt-Ada web UI while a reply streams" width="720"></p>

Fork issues and pull requests: [KurrynDev13/Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada). Upstream project: [basalt.jgulfo.com](https://basalt.jgulfo.com) and [Discord](https://discord.gg/HMakYWw9G6).

## What Basalt-Ada Adds Over Upstream

- **Native `sm_89` CUDA kernels:** `hc_fused` `cp.async` fast paths, NVFP4/MXFP8/MMQ prefill, wide `Q8_0`/`Q6_K`/`Q5_K`/`Q4_K` decode, and `Q6_K` AVX2 CPU offload.
- **Hybrid `k8v4` paged KV streaming:** `--kv k8v4 --kv-resident` to fit long context on 8 GB to 16 GB cards.
- **Opt-in Looped-Qwen4-35B-A3B sidecar (`--loop`):** Load external loop adapters cleanly alongside standard Qwen4 packs.
- **Memory trim (`POST /v1/trim` & `TRIM`):** Working-set and conversation trim command plus trim-before-stop grace window at RAM critical on Windows.
- **Legacy pack backfill (`--legacy-pack`):** `tools/convert/convert.py --legacy-pack` and `dflash2/data` compatibility for older packs.

## Requirements

- Linux x86-64 (AVX2 or AVX-512) or Windows 10/11 x64, with an NVIDIA Ada Lovelace GPU (`sm_89`, RTX 40-series).
- CUDA 13.
- CMake 3.24+ and Ninja, GCC 13+ (Linux) or Visual Studio 2022+ (Windows), Python 3.12+, and enough system RAM for experts that do not fit in VRAM.

## Quick start

```sh
git clone https://github.com/KurrynDev13/Basalt-Ada && cd Basalt-Ada
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DBASALT_MODELS=all
cmake --build build                     # bin/basalt, bin/basalt-bench, bin/basalt-probe, bin/basalt-vision
                                        # Windows: from an x64 VS 2022+ Developer prompt ([platforms](docs/platforms.md#building-on-windows))
                                        # -DBASALT_MODELS is required: all, or specific models such as -DBASALT_MODELS=qwen4exp
pip install -r requirements.txt
```

Put the settings in `basalt_config.json`:

```json
{
  "version": 2,
  "models": [{ "model": "models/Qwen4-35B-A3B-UD-Q5_K_XL.basalt", "kv": "k8v4", "kv-resident": true, "drafter": "dflash2", "spec": 8 }],
  "engine": { "resident-experts": true },
  "server": { "port": 8080 }
}
```

```sh
bin/basalt serve --config basalt_config.json
```

The server listens on `127.0.0.1`. Every setting: [configuration](docs/configuration/index.md). More examples: [example configurations](docs/configuration/examples.md).

## Models

| Model | Context | Drafter | Images | Pack | Precision |
|---|---|---|---|---|---|
| [Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md) | 262K, longer with YaRN | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | [precision](docs/precision/qwen38-flash-next.md) |
| [DeepSeek-V4.1-Flash](docs/models/deepseek41.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt) ([STQ](docs/models/deepseek41.md#community-stq-packs)) | [precision](docs/precision/deepseek41.md) |
| [Qwen3.8-27B](docs/models/qwen38-27b.md) | 262K | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) | [precision](docs/precision/qwen38-27b.md) |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1M | DFlash 2, MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) | [precision](docs/precision/qwen4-35b-a3b.md) |
| [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md) | 262K | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt) | [precision](docs/precision/qwen36-35b-a3b.md) |
| [Hy4-flash](docs/models/hy4-flash.md) | 1M | DFly2 | yes | [Hugging Face](https://huggingface.co/jesdga/Hy4-flash-Basalt) ([hybrids](docs/models/hy4-flash.md#community-hybrid-packs)) | [precision](docs/precision/hy4-flash.md) |
| [Inkling 2 Mini](docs/models/inkling2.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt) | [precision](docs/precision/inkling2.md) |
| [ERNIE-5.5-Flash](docs/models/ernie55.md) | 1M | DSpark | no | [Hugging Face](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt) | [precision](docs/precision/ernie55.md) |
| [Gemma 4](docs/models/gemma4.md) | 262K | assistant drafter | 26B A4B and 31B | [Hugging Face](https://huggingface.co/jesdga/Gemma-4-Basalt) | [precision](docs/precision/gemma4.md) |
| [GLM-5.3-Flash](docs/models/glm-5-3-flash.md) | the pack's own | next-n, off by default | no | [convert from Unsloth's GGUFs](docs/models/glm-5-3-flash.md#pack) | [precision](docs/models/glm-5-3-flash.md#against-the-bf16-reference) |

Every model reads documents (PDF, text), and its drafter is on by default unless the table says otherwise. All models compared, with each one's context limit, flags, and cards: [models](docs/models/index.md).

## Video

Qwen4-35B-A3B, Qwen3.8-Flash-Next, and Qwen3.8-27B read video; DeepSeek, Hy4-flash, Inkling 2 Mini, ERNIE-5.5-Flash, Gemma 4, and GLM-5.3-Flash do not. A video is named like an image in a chat message, and needs `--vision` and FFmpeg on the machine. See [video](docs/running.md#video).

## Documentation

- **Run:** [running](docs/running.md), [configuration](docs/configuration/index.md), [models and the router](docs/configuration/models.md), [sampling](docs/configuration/sampling.md), [image sources](docs/configuration/image-sources.md), [documents](docs/configuration/documents.md), [diagnostics](docs/configuration/diagnostics.md), [basalt-probe](docs/probe.md), [platforms](docs/platforms.md).
- **Models:** [models](docs/models/index.md), [Flash-Next](docs/models/qwen38-flash-next.md), [DeepSeek](docs/models/deepseek41.md), [Qwen3.8-27B](docs/models/qwen38-27b.md), [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md), [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md), [Hy4-flash](docs/models/hy4-flash.md), [Inkling 2 Mini](docs/models/inkling2.md), [ERNIE-5.5-Flash](docs/models/ernie55.md), [Gemma 4](docs/models/gemma4.md), [the `.basalt` file](docs/model-file.md), [file format changes](docs/basalt-file-changelog.md).
- **Quality:** [precision](docs/precision/index.md), [method](docs/precision/quality-suite.md).
- **Build and develop:** [building](docs/building.md), [adding a model](docs/architecture/adding-a-model.md), [changelog](docs/changelog/index.md), [contributing](CONTRIBUTING.md).

## Credits

- **Upstream:** [Basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo (`jesdga95`) and [contributors](https://github.com/jesdga95/basalt/graphs/contributors).
- **Basalt-Ada contributors:** [KurrynDev13](https://github.com/KurrynDev13), [BenjaminBilbro](https://github.com/BenjaminBilbro), [briancappello](https://github.com/briancappello), [dunkman](https://github.com/dunkman), [akodoreign](https://github.com/akodoreign), [damien1141](https://github.com/damien1141), [chenwenqing550-source](https://github.com/chenwenqing550-source), and [yusrmuttaqien](https://github.com/yusrmuttaqien).
- **Code:** [Strata](https://github.com/Niko1221/Strata) (MIT); [Infernix](https://github.com/Wallawalla47/Infernix) (Ian Ranson and contributors, Apache-2.0); [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT); and [NInfer](https://github.com/Neroued/ninfer) (Neroued and contributors, Apache-2.0). Licences: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- **Models:** [Qwen](https://huggingface.co/Qwen), [DeepSeek](https://huggingface.co/deepseek-ai), [Tencent](https://huggingface.co/tencent) (Hy4-flash), Thinking Machines Lab (Inkling 2 Mini), [Baidu](https://huggingface.co/baidu) (ERNIE-5.5-Flash), and [Google](https://huggingface.co/google) (Gemma 4), under the licences on their cards; [Unsloth](https://huggingface.co/unsloth)'s GGUFs; [NVIDIA](https://huggingface.co/nvidia)'s NVFP4 checkpoints; [QUASAR-QAT](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4)'s NVFP4 27B (Apache-2.0); [z-lab](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)'s DFlash 2 drafter.

Support upstream Basalt (`jesdga95`): [GitHub Sponsors](https://github.com/sponsors/jesdga95) · [Ko-fi](https://ko-fi.com/jesdga) · [PayPal](https://paypal.me/jesdga).

## License

MIT, see [LICENSE](LICENSE).
