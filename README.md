<p align="center">
  <img src="assets/banner.svg" alt="NVIDIA GTX 1080, sm_61, AI Full Guide: everything I made run fast on a 2016 GPU with 8 GB" width="100%">
</p>

# NVIDIA GTX 1080 (sm_61) AI Full Guide

By **Adrian Ciprian Iancu** · [GitHub](https://github.com/ArtyomITA) · [Hugging Face](https://huggingface.co/adriandj3) · [LinkedIn](https://www.linkedin.com/in/adrian-ciprian-iancu-a2a477391)

[![GPU](https://img.shields.io/badge/GPU-GTX%201080-76b900?style=flat-square&labelColor=1f2328&logo=nvidia&logoColor=white)](#the-card-and-what-its-limits-mean)
[![sm_61 Pascal](https://img.shields.io/badge/compute-sm__61%20Pascal-76b900?style=flat-square&labelColor=1f2328)](#the-card-and-what-its-limits-mean)
[![8 GB VRAM](https://img.shields.io/badge/VRAM-8%20GB-76b900?style=flat-square&labelColor=1f2328)](docs/04-fitting-8gb.md)
[![CUDA 12.x](https://img.shields.io/badge/CUDA-12.x-76b900?style=flat-square&labelColor=1f2328)](#the-card-and-what-its-limits-mean)
[![llama.cpp](https://img.shields.io/badge/llama.cpp-GGUF-30363d?style=flat-square&labelColor=1f2328)](docs/01-llm-inference-kernels.md)
[![stable-diffusion.cpp](https://img.shields.io/badge/stable--diffusion.cpp-video%20and%20image-30363d?style=flat-square&labelColor=1f2328)](docs/06-diffusion-image-and-motion.md)
[![Upstream PRs](https://img.shields.io/badge/upstream%20PRs-2%20merged%2C%201%20open-76b900?style=flat-square&labelColor=1f2328)](docs/09-upstream-contributions.md)
[![Qwen4-35B-A3B](https://img.shields.io/badge/Qwen4--35B--A3B-27.8%20tok%2Fs%20coding-76b900?style=flat-square&labelColor=1f2328)](qwen4-35b-a3b/README.md)
[![Inkling 2 Mini](https://img.shields.io/badge/Inkling%202%20Mini%2026B-21%20tok%2Fs-76b900?style=flat-square&labelColor=1f2328)](inkling-2-mini/README.md)
[![License](https://img.shields.io/badge/license-CC%20BY%204.0-30363d?style=flat-square&labelColor=1f2328)](LICENSE)

Everything I measured, patched and trained to make current AI models run fast on one GeForce GTX 1080 (Pascal, compute capability 6.1, 8 GB), in one place and sorted by topic. Each entry says what the problem was, what I changed, what I measured, how to reproduce it, and where the code or the pull request lives.

I wrote it because the card is ten years old, still common, and mostly ignored by current toolchains: CUDA 13 drops Pascal, `torch==2.14` with CUDA 12.6 is the last PyTorch line with Pascal wheels, and most kernels assume tensor cores. Once you know where the time goes, the card runs today's small models, MoE models, video diffusion and speech at useful speed. Last updated 8 December 2026.

## New: Qwen4-35B-A3B for coding at 27.8 tok/s

Qwen4-35B-A3B is a 35B MoE with 256 experts per layer and a 20B n-gram table; the file and the table are 37 GB together, on a card with 8 GB. On the GTX 1080 it went from **10.1 to 27.8 tok/s** for coding, and a prompt of 8.5k tokens from **61 to 170 tok/s**, with the same logits as the reference: the rest of the card as a cache of the hottest experts, the missing experts read from RAM instead of the SSD (by default llama.cpp read almost all of them from disk on this machine), larger prompt blocks, and one open llama.cpp pull request worth +14% on its own. With the smaller IQ2_S file: **33 tok/s**, or **150k tokens of context** with an 80k prompt read at 226 tok/s.

<p align="center">
  <a href="qwen4-35b-a3b/README.md"><img src="assets/charts/qwen4-cache.svg" alt="Qwen4-35B-A3B coding speed on the GTX 1080, from 8.7 to 27.8 tokens per second" width="100%"></a>
</p>

**[Read the full recipe](qwen4-35b-a3b/README.md)**, and the study behind it: **[an X-ray of the experts Qwen4-35B-A3B uses when it writes code](https://github.com/ArtyomITA/qwen4-expert-xray)** (coding, chat and math use different experts; a cache tuned on the wrong task loses a third of its hits or more).

## Also: a 26B MoE at 21 tok/s on this card

Thinking Machines' Inkling 2 Mini has 26.4B parameters and an 11.4 GB file, more than the card holds. On the GTX 1080 it went from **11.1 to 21.1 tok/s**, and prompt processing from about **90 to 290 tok/s**: the looped middle layers and a hot expert cache in VRAM, the rest of the experts locked in RAM, one line for CUDA graphs and the memory clock where it belongs.

<p align="center">
  <a href="inkling-2-mini/README.md"><img src="assets/charts/inkling-chain.svg" alt="Inkling 2 Mini on the GTX 1080, from 11.1 to 21.1 tokens per second" width="100%"></a>
</p>

**[Read the full recipe](inkling-2-mini/README.md):** build, flags, machine settings, the VRAM map, every configuration I measured, speculative decoding, correctness and the traps.

## TL;DR results

| What | Before → after | How |
|---|---|---|
| **Qwen4-35B-A3B (35B MoE) for coding on 8 GB** | 10.1 → **27.8 tok/s** (**2.75x**), 8.5k prompt **2.8x** | 5.2 GB hot expert cache, missing experts from RAM instead of SSD, prompt blocks of 1024, n-gram row cache ([qwen4-35b-a3b](qwen4-35b-a3b/README.md)) |
| **Inkling 2 Mini (26B MoE) on 8 GB** | 11.1 → **21.1 tok/s** (**1.9x**), prompt **3.2x** | CUDA graphs, 5005 MHz compute memory, MoE expert cache, op offload ([inkling-2-mini](inkling-2-mini/README.md)) |
| MiniCPM5-2B decode | 33 → **83.5 tok/s** (**2.5x**) | erase dead KV slots, bit-identical kernels, f16 KV, FR-Spec draft |
| Ternary Bonsai 2 9B decode | 55.9 → **84.4 tok/s** (**+51%**) | five CUDA changes, logits at the floor of the stock build |
| MoE decode (granite-3.1-3b-a800m) | 71.4 → **125.2 tok/s** (**+75%**) | CUDA graphs on sm_61, one line |
| Dense decode (LFM3-1.7B) | 63.8 → **83.0 tok/s** (**+30%**) | same one line |
| MiniMax-H3 video clip, 8 GB | 674.5 → **175.5 s** (**-74%**) | disk streaming with overlap, tile-group VAE, Q3 + turbo recipe |
| H3 attention kernel | 1875 → **944 ms** (**2.0x**) | int8 `dp4a` |
| H3 sparse attention, 15 s clip | 397 to 404 → **240 to 245 s** per turbo step (**1.65x**) | block-sparse port; a conditioning prefix keeps the speech ([docs/06](docs/06-diffusion-image-and-motion.md)) |
| Ternary LoRA training | 20.2 → **2.7 s** per example (**7.5x**) | unpack kernel, shared image prefix |
| 8B embeddings on 8 GB | 14,000 sentences in **3 h 16 min**, cosine **0.999956** | RAM offload + batching by exact length |
| Upstream | **2 merged**, **1 open** pull request | llama.cpp, PrismML fork, stable-diffusion.cpp |

<p align="center">
  <img src="assets/charts/speedup-leaderboard.svg" alt="Speedup leaderboard on the GTX 1080: before and after for every optimization" width="100%">
</p>

## Quick start

**1. MiniCPM5-2B at 83 tok/s** (numbers in the repo are from Linux, CUDA 12)

```bash
huggingface-cli download openbmb/MiniCPM5-2B-GGUF MiniCPM5-2B-Q8_0.gguf --local-dir .
huggingface-cli download adriandj3/MiniCPM5-2B-DSpark-FRSpec32k-GGUF MiniCPM5-DSpark-fr32k-Q8_0.gguf --local-dir .
# llama.cpp b2e5e9b28 + kernels/patches/pascal-sm61-kmcG-B02-B04.patch from minicpm5-kernel-pascal,
# built with -DCMAKE_CUDA_ARCHITECTURES=61
GGML_CUDA_DISABLE_GRAPHS=1 llama-server -m MiniCPM5-2B-Q8_0.gguf \
  -md MiniCPM5-DSpark-fr32k-Q8_0.gguf -ngld 999 \
  --spec-type draft-dspark --spec-draft-n-max 5 --spec-draft-n-min 0 \
  --cache-type-k f16 --cache-type-v f16 -c 49152 -b 2048 -ub 1024 -ngl 999 -fa on --jinja \
  --slot-save-path ./slots --temp 1.0 --top-p 0.95 --min-p 0.0
curl -X POST "http://127.0.0.1:8080/slots/0?action=erase"   # when a conversation ends
```

Recipe and every flag: [docs/01](docs/01-llm-inference-kernels.md), [docs/02](docs/02-speculative-decoding.md), [minicpm5-kernel-pascal](https://github.com/ArtyomITA/minicpm5-kernel-pascal).

**2. Ternary Bonsai 2 9B at 84 tok/s**

```bash
git clone https://github.com/PrismML-Eng/llama.cpp && cd llama.cpp && git checkout 0082ac24a
git apply /path/to/bonsai2-ternary-pascal/patches/0001-sm61-pq2_0-mtp-decode.patch
cmake -S . -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61-real -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-server -j
./build/bin/llama-server -m Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf \
  --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-n-min 0 --spec-draft-p-min 0 \
  -c 16384 --parallel 1 -ngl 999 -fa on --jinja --reasoning off --cache-ram 0
```

The mat-vec piece alone (+17.3%) is already merged in the fork: [PrismML-Eng/llama.cpp#368](https://github.com/PrismML-Eng/llama.cpp/pull/368). Details: [docs/01](docs/01-llm-inference-kernels.md#12-ternary-bonsai-2-9b-51-decode-with-the-same-logits).

**3. CUDA graphs on any Pascal card** (one line, A/B in two commands)

```bash
# ggml/src/ggml-cuda/ggml-cuda.cu, ggml_cuda_graph_set_enabled:  GGML_CUDA_CC_VOLTA  ->  GGML_CUDA_CC_DP4A
GGML_CUDA_DISABLE_GRAPHS=1 ./build/bin/llama-bench -m model.gguf -r 3   # graphs off
./build/bin/llama-bench -m model.gguf -r 3                              # graphs on
```

Six models, perplexity identical, from +5.6% to +53.3% in August; re-measured on 20 November on today's master: up to +75% on a MoE, +9% to +30% on dense models, output identical: [docs/01](docs/01-llm-inference-kernels.md#11-cuda-graphs-on-pascal-up-to-75-on-a-moe-up-to-30-on-a-dense-model), [llama.cpp#27721](https://github.com/ggml-org/llama.cpp/pull/27721).

**4. A 26B MoE on 8 GB at 21 tok/s** (Windows, the build of quick start 3)

```bash
llama-server -m Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf -ngl 99 -fa on -t 6 -lm mlock -np 1 \
  --moe-cache-mib 384 -c 16384 \
  -ot "blk\.([1-5]|1[89]|2[0-3])\.ffn_(gate_up|down)_exps\.weight=CPU"
```

Build, machine settings and every measured step: [inkling-2-mini](inkling-2-mini/README.md).

**5. Training and LoRA on 8 GB**

```python
# full-parameter SFT with BAdam: 354 -> 531 tok/s, identical losses
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.disable_input_require_grads()   # backward stops at the active block
```

A LoRA on a ternary 9B, trained on the card in 5.5 hours: the kit is in [lora-training](https://github.com/ArtyomITA/bonsai2-ternary-pascal/tree/master/lora-training), the walkthrough in [docs/05](docs/05-training-and-lora.md).

## Map of the guide

```mermaid
flowchart LR
    G(["GTX 1080<br/>sm_61 / 8 GB<br/>no tensor cores"]):::gpu
    K["1 LLM kernels<br/>CUDA graphs, dp4a, fused ops"]:::area
    S["2 Speculative decoding<br/>DSpark, FR-Spec, MTP"]:::area
    Q["3 Quantization<br/>gates, summation order, KV"]:::area
    F["4 Fitting 8 GB<br/>offload, batching, streaming"]:::area
    T["5 Training and LoRA<br/>BAdam, ternary LoRA"]:::area
    D["6 Diffusion and video<br/>MiniMax H3, FLUX.3, Kimodo"]:::area
    P["7 Speech<br/>faster-whisper"]:::area
    E["8 Experimental<br/>FlyToLLM, HILDA"]:::area
    U["9 Upstream PRs<br/>2 merged, 1 open"]:::up
    M["11 Inkling 2 Mini<br/>26B MoE at 21 tok/s"]:::area
    W["12 Qwen4-35B-A3B<br/>coding at 27.8 tok/s"]:::area
    G --> K
    G --> F
    G --> D
    G --> P
    G --> E
    K --> S
    K --> Q
    F --> T
    F --> M
    K --> M
    F --> W
    K --> W
    K --> U
    D --> U
    classDef gpu fill:#76b900,stroke:#76b900,color:#0b0e11,font-weight:bold;
    classDef area fill:#161b22,stroke:#76b900,color:#e6edf3;
    classDef up fill:#30363d,stroke:#76b900,color:#e6edf3;
```

1. [LLM inference kernels in llama.cpp](docs/01-llm-inference-kernels.md): CUDA graphs, ternary mat-vec, MiniCPM5 kernels, f16 KV cache, dead KV slots, build flags.
2. [Speculative decoding on Pascal](docs/02-speculative-decoding.md): DSpark, FR-Spec, MTP, and when a draft pays.
3. [Quantization choices on sm_61](docs/03-quantization-on-sm61.md): why not FP16, which quantizations pass the quality gate, summation order, KV types.
4. [Fitting 8 GB](docs/04-fitting-8gb.md): offload without loss, lossless batching, large embeddings, disk streaming, memory traps on Windows.
5. [Training and LoRA on 8 GB](docs/05-training-and-lora.md): BAdam, fused cross-entropy, LoRA on ternary weights, calibrated decisions.
6. [Diffusion, image and motion](docs/06-diffusion-image-and-motion.md): stable-diffusion.cpp fix, WebGPU tiled VAE, Kimodo with LFM2.5, and the section **Video and image generation: MiniMax H3 on 8 GB**.
7. [Speech](docs/07-speech.md): faster-whisper.
8. [Experimental](docs/08-experimental.md): FlyToLLM, a spiking connectome language model; HILDA, a discrete diffusion LLM backend.
9. [Upstream contributions](docs/09-upstream-contributions.md): the three pull requests and their status.
10. [In progress / not yet published](docs/10-in-progress.md).
11. [**Inkling 2 Mini at 21 tok/s on 8 GB**](inkling-2-mini/README.md): a 26B MoE, every flag, every step measured, what did not work and the traps.
12. [**Qwen4-35B-A3B at 27.8 tok/s for coding**](qwen4-35b-a3b/README.md): expert cache sizing, where the missing experts come from, long prompts, MTP, correctness and the traps, with the [expert X-ray](https://github.com/ArtyomITA/qwen4-expert-xray) behind it.

Also here: [Fits in 8?](fits-in-8/README.md), my short series that checks whether new open models fit on an 8 GB card.

## The card, and what its limits mean

| Limit | What it means | Source |
|---|---|---|
| Compute capability 6.1 (sm_61) | Build for the card with `-DCMAKE_CUDA_ARCHITECTURES=61-real`. The default PTX build is slower and the binaries are much bigger. | [PASCAL-NOTES](https://github.com/ArtyomITA/minicpm5-kernel-pascal/blob/main/PASCAL-NOTES.md) |
| No tensor cores | Matrix work runs on fp32 FMA and on the int8 dot product `dp4a`. | [kernels/README](https://github.com/ArtyomITA/minicpm5-kernel-pascal/blob/main/kernels/README.md) |
| FP16 arithmetic at 1/64 of FP32 | fp16 is fine as a storage format and useless as a math format. Training runs in fp32. | [PASCAL-NOTES](https://github.com/ArtyomITA/minicpm5-kernel-pascal/blob/main/PASCAL-NOTES.md) |
| No native bf16, no Triton, no flash attention in PyTorch | bf16 is emulated. Attention kernels must be written or ported by hand. | [TRAINING-8GB](https://github.com/ArtyomITA/minicpm5-kernel-pascal/blob/main/TRAINING-8GB.md) |
| `dp4a` int8 available | ggml gates its int8 paths with `GGML_CUDA_CC_DP4A` (610). That is the hook for most of my kernels. | [llama.cpp#27721](https://github.com/ggml-org/llama.cpp/pull/27721) |
| 8 GB of VRAM | Models must be streamed, split in segments or offloaded. See [docs/04](docs/04-fitting-8gb.md). | |
| PCIe 3.0 x16 in my machine | Offloaded weights and MoE expert uploads cost real time: about 16 GB/s at best, against 300 GB/s of VRAM. | [PASCAL-NOTES](https://github.com/ArtyomITA/minicpm5-kernel-pascal/blob/main/PASCAL-NOTES.md) |
| Thermal throttling | After two to three minutes of load the card sits at 91 to 94 C and 1640 MHz instead of 1936 MHz. Compare builds only in the same thermal state. | [minicpm5-kernel-pascal](https://github.com/ArtyomITA/minicpm5-kernel-pascal) |
| Software support | CUDA 12.x toolkits for llama.cpp; `torch==2.14` with CUDA 12.6 is the last PyTorch line with Pascal wheels. | [PASCAL-NOTES](https://github.com/ArtyomITA/minicpm5-kernel-pascal/blob/main/PASCAL-NOTES.md) |

The single most useful fact about this card: at batch size one, decoding is bound by kernel launches, not by memory bandwidth. Almost every speedup in this guide follows from that, either by launching less (CUDA graphs, fused kernels) or by getting more tokens out of each launch (speculative decoding). A MoE split between card and CPU adds a second lever: there the compute memory clock counts too ([Inkling 2 Mini](inkling-2-mini/README.md): +18% from 4513 to 5005 MHz).

<p align="center">
  <img src="assets/charts/peak-vram.svg" alt="Where the 8 GB go: peak VRAM of serving, training and video runs" width="100%">
</p>

## How I measure

- A/B runs alternate (A-B-B-A), the first run is dropped, the median is reported, and anything under 3% counts as noise.
- Kernel changes must be bit-identical, or pass a KL-divergence gate against the reference (`llama-perplexity --kl-divergence`) before I look at any speed number.
- Sampling seed fixed. Without it, two runs of the same build at temperature 1.0 differed by up to 10%.
- The GPU starts at or below 55 to 60 C, and the temperature is written next to the numbers.

## Full results table, with sources

<details>
<summary>Every headline number with its source (22 rows)</summary>

| Model | Task | Before to after | Technique | Source |
|---|---|---|---|---|
| Qwen4-35B-A3B GSQ-RCO IQ3_XXS (35B MoE, 3B active) | coding generation, llama.cpp | 10.1 to 27.8 tok/s (2.75x), 8.5k prompt 61 to 170 tok/s, KL divergence 0 | 5.2 GB MoE expert cache, missing experts from pinned RAM and file cache, -ub 1024, n-gram row cache (#33976) | [qwen4-35b-a3b](qwen4-35b-a3b/README.md) |
| Inkling-2-Mini IQ3_S (26.4B MoE, 3.4B active) | chat generation, llama.cpp | 11.1 to 21.1 tok/s (1.9x), prompt about 90 to 290 | CUDA graphs, 5005 MHz compute memory, MoE expert cache, op offload, memory +400 MHz | [inkling-2-mini](inkling-2-mini/README.md) |
| MiniCPM5-2B Q8_0 | agent decode, llama.cpp | 33 to 83.5 tok/s (2.5x) | erase dead KV slots, bit-identical Q8 kernels, f16 KV cache, FR-Spec 32k draft | [minicpm5-kernel-pascal](https://github.com/ArtyomITA/minicpm5-kernel-pascal) |
| Ternary-Bonsai-2-9B (PQ2_0 + MTP) | decode, PrismML llama.cpp fork | 55.9 to 84.4 tok/s (+51%) | five CUDA changes, logits at the floor of the stock build | [bonsai2-ternary-pascal](https://github.com/ArtyomITA/bonsai2-ternary-pascal) |
| same model | decode, PQ2_0 mat-vec only | 55.7 to 65.3 tok/s (+17.3%) | exact-order mat-vec for 1 to 4 columns, merged upstream | [PrismML-Eng/llama.cpp#368](https://github.com/PrismML-Eng/llama.cpp/pull/368) |
| Qwen4-35B-A3B IQ3_XXS / IQ2_S, expert cache | coding generation, llama.cpp | 22.1 to 26.9 tok/s (+21%) / 26.9 to 31.5 (+17%) | CUDA graphs enabled on sm_61, missing experts from RAM | [qwen4-35b-a3b](qwen4-35b-a3b/README.md#cuda-graphs-come-back-once-the-experts-are-in-ram) |
| Ling-3.0-tiny Q6_K (MoE, 7.9B total, 1.3B active) | decode, llama.cpp | 41.2 to 57.6 tok/s (+39.8%); long generation 47.7 to 72.2 | CUDA graphs enabled on sm_61 | [llama.cpp#27721](https://github.com/ggml-org/llama.cpp/pull/27721) |
| dense Qwen-based 9B Q5_K_M | decode, llama.cpp | 26.3 to 28.0 tok/s (+6.4%) | CUDA graphs enabled on sm_61 | [llama.cpp#27721](https://github.com/ggml-org/llama.cpp/pull/27721) |
| granite-3.1-3b-a800m Q4_K_M (MoE), rebased on master | decode, llama.cpp | 71.4 to 125.2 tok/s (+75%) | CUDA graphs enabled on sm_61 | [llama.cpp#27721](https://github.com/ggml-org/llama.cpp/pull/27721) |
| LFM3-1.7B Q8_0, rebased on master | decode, llama.cpp | 63.8 to 83.0 tok/s (+30%) | CUDA graphs enabled on sm_61 | [llama.cpp#27721](https://github.com/ggml-org/llama.cpp/pull/27721) |
| LFM3 1C (my merge of LFM3-1.7B and LFM3-VL-2B) | text, tools and vision in my assistant | about 81 tok/s, finds where to click in 2 to 4 s | one merged model for everything | [vergilius](https://github.com/ArtyomITA/vergilius) |
| LFM2.5-2.6B Q8_0 + DSpark draft | decode in my assistant, before LFM3 | 64 tok/s, 78 to 100 with the draft | speculative decoding | [docs/02](docs/02-speculative-decoding.md) |
| MiniCPM5-2B + pjev LoRA | one-token decisions | 0.22 s median, 93.5% on 62 held-out decisions (71.0% without the LoRA) | LoRA extracted by truncated SVD | [HF card](https://huggingface.co/adriandj3/MiniCPM5-2B-pjev-LoRA) |
| MiniCPM5-2B | full-parameter SFT with BAdam | 354 to 531 tok/s, identical losses | stop backward at the active block | [TRAINING-8GB](https://github.com/ArtyomITA/minicpm5-kernel-pascal/blob/main/TRAINING-8GB.md) |
| Ternary-Bonsai-2-9B | LoRA training | 20.2 to 2.7 s per example | own unpack kernel, Hadamard as two 64x64 factors, shared image prefix | [lora-training](https://github.com/ArtyomITA/bonsai2-ternary-pascal/tree/master/lora-training) |
| Llama-3-8B (LLM2Vec) | embeddings on 8 GB | 14,000 sentences in 3 h 16 min, cosine 0.999956 vs the unbatched reference | RAM offload + batching by exact token length | [llm2vec-8gb-offload-lossless-batching](https://github.com/ArtyomITA/llm2vec-8gb-offload-lossless-batching) |
| LFM2.5-Embedding-350M for Kimodo | text-to-motion conditioning | 90 to 190 s down to 0.7 s per sentence | linear map 1024 to 4096 | [lfm-to-kimodo](https://github.com/ArtyomITA/lfm-to-kimodo) |
| Bonsai-Image 4B (WebGPU) | image generation at 512x512 | device lost, then about 35 s | tiled VAE decode | [bonsai-webgpu-tiled-vae-fix](https://github.com/ArtyomITA/bonsai-webgpu-tiled-vae-fix) |
| MiniMax-H3 (audio + video DiT) | 320x576, 39-frame clip, stable-diffusion.cpp | 674.5 to 175.5 s (-74%) | disk streaming with overlap, VAE in tile groups, Q3 + turbo recipe | [docs/06](docs/06-diffusion-image-and-motion.md#64-video-and-image-generation-minimax-h3-on-8-gb) |
| MiniMax-H3 | attention kernel | 1875 to 944 ms at N=15529 (2.0x) | int8 `dp4a` attention (code release pending) | [docs/06](docs/06-diffusion-image-and-motion.md#645-8-bit-attention-for-the-diffusion-transformer-code-release-pending) |
| MiniMax-H3 | sparse attention, 15 s clip | 397-404 to 240-245 s per turbo step (1.65x) | block-sparse port, pure sparse run; the conditioning prefix that keeps the speech is measured separately (code release pending) | [docs/06](docs/06-diffusion-image-and-motion.md#646-sparse-attention-and-the-conditioning-prefix-code-release-pending) |
| FLUX.3 Image Klein Q8 | 768x1344, 16 steps | out of memory, then 288.7 s sampling | graph cuts, 44 segments (code release pending) | [docs/06](docs/06-diffusion-image-and-motion.md#648-flux3-image-klein-on-8-gb-code-release-pending) |
| FlyToLLM (166,700-neuron spiking LM) | training update | 0.65 to 0.38 s | CUDA Graph FP32 + fused gather-accumulate kernel | [flytollm](https://github.com/ArtyomITA/flytollm) |

</details>

## Reproducing and citing

Every entry links to the repository, model card or pull request that holds the code, the patch or the raw numbers. Commands in this guide are short on purpose; the repositories have the full recipes. The charts are generated by [`tools/make_charts.py`](tools/make_charts.py) (standard library only): `python tools/make_charts.py`.

```bibtex
@misc{iancu2026gtx1080guide,
  author       = {Iancu, Adrian Ciprian},
  title        = {NVIDIA GTX 1080 (sm_61) AI Full Guide},
  year         = {2026},
  howpublished = {\url{https://github.com/ArtyomITA/nvidia-gtx1080-sm61-ai-full-guide}}
}
```

## License

Text and figures: CC BY 4.0. Code snippets: MIT. See [LICENSE](LICENSE). I am not affiliated with Qwen, Thinking Machines, ISTA, Unsloth, OpenBMB, PrismML, MiniMax, Black Forest Labs, Liquid AI, inclusionAI, the llama.cpp authors or the stable-diffusion.cpp authors; model and project names belong to their owners. No clips, frames or photos generated by MiniMax-H3 appear in this repository.

Keywords: GTX 1080, Pascal, sm_61, compute capability 6.1, llama.cpp, CUDA graphs, dp4a, int8, ternary, MoE, Qwen4-35B-A3B, Qwen4, expert cache, Inkling 2 Mini, speculative decoding, DSpark, FR-Spec, MTP, LoRA, BAdam, stable-diffusion.cpp, MiniMax-H3, FLUX.3 Klein, WebGPU, faster-whisper, 8 GB VRAM, local LLM, older NVIDIA GPUs
