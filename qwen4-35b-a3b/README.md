<p align="center">
  <img src="../assets/charts/qwen4-hero.svg" alt="Qwen4-35B-A3B on a GTX 1080: 27.8 tokens per second for coding, 170 tokens per second of prompt processing" width="100%">
</p>

# Qwen4-35B-A3B at 27.8 tok/s for coding on a GTX 1080

By **Adrian Ciprian Iancu** · [GitHub](https://github.com/ArtyomITA) · [Hugging Face](https://huggingface.co/adriandj3) · [LinkedIn](https://www.linkedin.com/in/adrian-ciprian-iancu-a2a477391)

Part of my [GTX 1080 (sm_61) guide](../README.md). Companion study: [an X-ray of the experts Qwen4-35B-A3B uses when it writes code](https://github.com/ArtyomITA/qwen4-expert-xray).

Qwen4-35B-A3B has 35B parameters, 3B active per token, 40 layers (30 Gated DeltaNet, 10 Qwen Sparse Attention), 256 experts per layer with 8 picked per token, and a 20B-parameter n-gram table read from disk. The file I use is 15.5 GB plus a 21.8 GB table, on a card with 8 GB, a 4 core CPU and 16 GB of DDR4. I use it for coding, so every number here is a coding workload.

**Contents:** [Results](#results) · [Hardware](#the-machine) · [Quick start](#run-it) · [Where everything sits](#where-everything-sits) · [Every step](#every-step-measured) · [Where the missing experts come from](#where-the-missing-experts-come-from) · [What did not help](#what-did-not-help-here) · [Long prompts](#long-prompts) · [IQ2_S and long context](#the-smaller-file-iq2_s-and-long-context) · [Correctness](#correctness) · [Traps](#traps)

## Results

| | Where I started | Now |
|---|---:|---:|
| Coding generation | 10.1 tok/s | **27.8 tok/s** (2.75x) |
| Prompt processing, 8.5k token prompt | 61 tok/s (default prompt blocks) | **170 tok/s** (2.8x) |
| Generation after an 8.5k token prompt | 11.9 tok/s | **19.3 tok/s** |
| 8.5k token prompt, 500 token answer | about 3 min | **about 1 min 15 s** |

The last row is computed from the three measured speeds above it.

These numbers are for the IQ3_XXS file. The smaller IQ2_S file reaches 33 tok/s and holds 150k tokens of context on the same card: see [IQ2_S and long context](#the-smaller-file-iq2_s-and-long-context).

<p align="center">
  <img src="../assets/charts/qwen4-cache.svg" alt="Qwen4-35B-A3B coding speed on the GTX 1080: 8.7 tok/s with a 3 GB expert cache, 27.8 tok/s with 5.2 GB and the missing experts read from RAM" width="100%">
</p>

## The machine

| Part | Value |
|---|---|
| GPU | GeForce GTX 1080, Pascal, compute capability 6.1, 8 GB GDDR5X, PCIe 3.0 x16 |
| CPU | Ryzen 3 4300GE, 4 cores, 8 threads |
| RAM | 16 GB DDR4-3200 dual channel, 13.9 GB visible (2 GB reserved by the integrated GPU), about 6 GB free after a fresh boot |
| Disk | NVMe SSD for both files |
| System | Windows 11, monitor on the integrated GPU |
| llama.cpp | master `ee3a819` (8 December 2026), native build, CUDA 12.4, MSVC 14.44 |
| Model | [ISTA-DASLab Qwen4-35B-A3B GSQ-RCO IQ3_XXS](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF), 15.54 GB, n-gram table at Q8_0, 21.76 GB |

## Run it

**1. Model.** Put both files on an SSD: the n-gram table is read row by row for every token.

```bash
hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf --local-dir .
hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf --local-dir .
```

On a slow line with little free RAM the `hf` client died twice for me ("memory allocation failed"); `curl -L -C - -o FILE https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/FILE` resumes and uses almost no memory.

**2. Build** with four changes on top of master: [the one line](../inkling-2-mini/cuda-graphs-sm61.patch) that turns CUDA graphs on for sm_61 (same as [llama.cpp#27721](https://github.com/ggml-org/llama.cpp/pull/27721)), the two open pull requests that cache and prefetch the n-gram rows, [#33976](https://github.com/ggml-org/llama.cpp/pull/33976) and [#34015](https://github.com/ggml-org/llama.cpp/pull/34015), and [my three lines](moe-pin-margin.patch) that let you choose how much RAM the expert cache leaves unpinned (see [where the missing experts come from](#where-the-missing-experts-come-from)).

```bash
git clone --depth 1 https://github.com/ggml-org/llama.cpp && cd llama.cpp
git apply ../cuda-graphs-sm61.patch   # the patch file saved next to the llama.cpp folder
curl -L https://patch-diff.githubusercontent.com/raw/ggml-org/llama.cpp/pull/33976.diff | git apply
curl -L https://patch-diff.githubusercontent.com/raw/ggml-org/llama.cpp/pull/34015.diff | git apply
git apply ../moe-pin-margin.patch
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=61-real -DGGML_NATIVE=ON
cmake --build build --target llama-server llama-perplexity
```

With a recent MSVC add `-DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler`. If the two pull requests are merged by the time you read this, skip their lines.

**3. Run**

```bash
LLAMA_MOE_CACHE_DIRECT_IO=0 LLAMA_MOE_PIN_MARGIN_MIB=2048 \
llama-server -m Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --ple Qwen4-35B-A3B-ngram-Q8_0.gguf \
  -ngl 99 -fa on -np 1 -t 6 -c 16384 --fit off --cache-ram 0 --jinja \
  -cmoe --moe-cache-mib 5200 -b 2048 -ub 1024
```

In PowerShell set the two variables first: `$env:LLAMA_MOE_CACHE_DIRECT_IO=0; $env:LLAMA_MOE_PIN_MARGIN_MIB=2048`.

| Flag | Why |
|---|---|
| `-cmoe` | every routed expert stays in RAM; the dense part of the model (attention, DeltaNet, shared experts, head) goes to the card |
| `--moe-cache-mib 5200` | the rest of the VRAM becomes a cache of the hottest experts; this is the flag that matters most |
| `-b 2048 -ub 1024` | prompts are processed in blocks of 1024 tokens, so the experts are uploaded half as often: prompt processing 61 to 99 tok/s |
| `LLAMA_MOE_CACHE_DIRECT_IO=0` | the experts missing from the VRAM cache are read through the Windows file cache, so the ones used recently come from RAM instead of the SSD |
| `LLAMA_MOE_PIN_MARGIN_MIB=2048` | with my patch: pin about 5 GB of experts in RAM instead of 0.2 to 3 GB, so their uploads use fast DMA (default margin 4096) |
| `--ple` | the n-gram table, from the SSD |
| `--fit off` | otherwise automatic fitting can override the placement ([llama.cpp#33908](https://github.com/ggml-org/llama.cpp/issues/33908)) |
| `--cache-ram 0` | with little free RAM the prompt cache evicts experts ([llama.cpp#33970](https://github.com/ggml-org/llama.cpp/issues/33970)) |
| `-np 1` | one chat slot |

**4. Machine settings**

| Setting | How | Effect |
|---|---|---|
| CUDA "Sysmem Fallback Policy: Prefer No Sysmem Fallback" for `llama-server.exe` | NVIDIA Control Panel, Manage 3D settings, Program settings | a VRAM overflow becomes an error instead of a silent slowdown; this recipe sits at 7.9 GB |
| Monitor and browser on the integrated GPU | cable on the motherboard output | the whole 8 GB is left to the model |
| Both files on the NVMe SSD | | see [the traps](#traps) |
| About 7 GB of RAM free when the server starts | reboot, close what you do not need | the pinned share is decided at launch from the free RAM |

The memory clock settings of the [Inkling 2 Mini page](../inkling-2-mini/README.md) were not re-measured for this model.

## Where everything sits

<p align="center">
  <img src="../assets/charts/qwen4-vram.svg" alt="How the 8 GB are used: 1825 MiB dense part, 400 MiB KV cache, 294 MiB compute buffer, 5195 MiB hot expert cache" width="100%">
</p>

```mermaid
flowchart LR
    subgraph VRAM["GTX 1080, 8 GB"]
        A["dense part of all 40 layers<br/>attention, DeltaNet, shared experts, head"]
        C["KV cache and recurrent state"]
        D["hot expert cache<br/>5.2 GB"]
    end
    subgraph RAM["system RAM"]
        E["all routed experts, 11.5 GB<br/>5 GB pinned, the rest<br/>in the Windows file cache"]
        F["token embedding"]
    end
    subgraph SSD["NVMe SSD"]
        G["n-gram table, 21.8 GB<br/>read row by row"]
    end
    E -. "hottest experts" .-> D
    classDef gpu fill:#161b22,stroke:#76b900,color:#e6edf3;
    classDef ram fill:#161b22,stroke:#5aa0d6,color:#e6edf3;
    class A,C,D gpu;
    class E,F,G ram;
```

What the server prints when the layout is right:

```text
CUDA0 model buffer size =  1825.40 MiB
CUDA0 KV buffer size =   320.00 MiB
CUDA0 KV buffer size =    80.00 MiB
MoE cache size =  5194.75 MiB for 11548.00 MiB of host experts, 0% of the misses on the CPU
pin: pinned 5002.00 of 11548.00 MiB of mmap'd weights, uploads from the others are slower
impl: 6.74 GiB of unpinned mmap'd host experts, 2.00 GiB of memory available, direct I/O off (LLAMA_MOE_CACHE_DIRECT_IO)
CUDA0 compute buffer size =   293.76 MiB
```

Why a big cache beats whole layers in VRAM on this model: every layer is read once per token, and the experts a coding session keeps using are spread over all 40 layers. In my [expert map](https://github.com/ArtyomITA/qwen4-expert-xray), coding needs 88 experts per layer to cover 80% of the router's picks, more than chat (65) or math (56), so the cache has to be as large as the card allows. That is also why the step from 4.5 to 5 GB is the biggest one in the chart above.

## Every step, measured

Coding prompt, 256 tokens per answer, 16k context, the cache warmed first with another coding request of 512 tokens (the cache starts empty at every launch, and a cold run measures the warm-up).

| Step | Generation | Prompt, 8.5k tokens | Gain of this step |
|---|---:|---:|---|
| every expert in RAM, 3.5 GB expert cache | 10.1 tok/s | | starting point |
| 5.0 GB expert cache | 16.4 tok/s | 61 tok/s | +62%; median of 16.25, 16.38, 16.50, 16.58 |
| 5.2 GB cache and prompt blocks of 1024 | 17.9 tok/s | 99 tok/s | +9% generation, +62% prompt; median of 17.71, 17.93, 17.94, 18.79 |
| same, after a fresh boot | 17.9 tok/s | | the reboot alone changes nothing |
| missing experts from RAM: direct I/O off, 5 GB pinned | **27.8 tok/s** | **170 tok/s** | +55% generation, +72% prompt; medians of 27.07, 27.75, 27.89 and 160.8, 169.9, 178.1 |

The n-gram row cache of [#33976](https://github.com/ggml-org/llama.cpp/pull/33976) is in every row: without it the 5 GB configuration drops from 16.4 to 14.4 tok/s, so that pull request alone is worth **+14%** here, with identical logits.

## Where the missing experts come from

The expert cache only holds 5.2 of the 11.5 GB of experts, so every token still uploads a few that are missing. The `pin:` and `impl:` lines of the server log say from where. On this machine llama.cpp pins at most half of the RAM minus 4 GiB, and when the unpinned experts are more than 1.2 times the free memory it reads them with direct I/O. With 13.9 GB visible that meant 0.2 to 3 GB pinned and **every other missing expert read from the SSD**, token after token.

Same recipe after a fresh boot, about 6 GB of RAM free:

| Missing experts come from | Pinned | Generation | 8.5k prompt |
|---|---:|---:|---:|
| SSD, direct I/O (default) | 0.2 GB | 17.9 tok/s | 99 tok/s |
| Windows file cache (`LLAMA_MOE_CACHE_DIRECT_IO=0`) | 0.2 GB | 23.4 tok/s | |
| pinned RAM, margin 2 GB, direct I/O on | 4.6 GB | 23.3 tok/s | |
| **pinned RAM and file cache, margin 2 GB** | **5.0 GB** | **27.8 tok/s** | **170 tok/s** |
| pinned RAM and file cache, margin 1 GB | 6.0 GB | 28.5 tok/s | 116 tok/s |

Both levers move experts from the SSD into RAM, and together they add up. A 1 GB margin is 2.5% faster in generation, but it leaves Windows about 1 GB and prompt processing loses a third, so I keep 2 GB. Only the memory the uploads start from changes: same kernels, same data.

### CUDA graphs come back once the experts are in RAM

With the experts read from the SSD, CUDA graphs made no difference (see [what did not help](#what-did-not-help-here)). On the final recipe they do. Same build, graphs off with `GGML_CUDA_DISABLE_GRAPHS=1`, runs alternated on and off:

| File | Graphs on | Graphs off | Gain |
|---|---|---|---:|
| IQ3_XXS, coding, 256 tokens | 24.0, 26.9, 27.0 | 22.1, 22.7, 21.3 | **+21%** (median 26.9 against 22.1) |
| IQ2_S, coding, 256 tokens | 31.3, 31.6 | 26.9, 27.0 | **+17%** |
| IQ3_XXS, generation after the 8.5k prompt | 17.0 | 16.9 | none |

When every token waited for experts from the SSD, that wait hid the cost of launching the kernels one by one. From RAM the uploads are short enough that the launches become a real share of the time, and the graph removes them. After a long prompt attention takes over and the gain goes away, as on the [other models I measured](../docs/01-llm-inference-kernels.md#11-cuda-graphs-on-pascal-up-to-75-on-a-moe-up-to-30-on-a-dense-model).

The gain needs the experts the model picks to sit on the GPU. A GTX 1060 owner tried the same line on this model with most experts computed on the CPU (`--n-cpu-moe 37`) and got +3 to 6%; the numbers and my answer are [in the pull request](https://github.com/ggml-org/llama.cpp/pull/27721#issuecomment-7560526748). Which experts are hot for coding is mapped in [qwen4-expert-xray](https://github.com/ArtyomITA/qwen4-expert-xray#what-it-means-for-an-8-gb-card).

## What did not help here

All on top of the 5 GB configuration (16.4 tok/s), unless noted.

| Tried | Result |
|---|---|
| speculative decoding with the model's MTP layer, 1 / 2 / 3 draft tokens, temperature 1 | 14.5 / 14.6 / 13.5 tok/s, with 87 / 80 / 52% of the drafted tokens accepted |
| same at temperature 0, 2 / 3 draft tokens | 15.1 / 13.3 against 15.2 without |
| KV cache in q8_0 at 16k, room for a 5.5 or 5.7 GB cache (it pays off from 32k on, see [IQ2_S](#the-smaller-file-iq2_s-and-long-context)) | 15.0 / 15.1 |
| `--moe-cache-cpu-share 0.5` / `0.9` (part of the missing experts computed by the CPU) | 11.4 / 14.4 |
| `-t 8` / `-t 5` | 16.5 / 16.1, no difference |
| CUDA graphs off, experts from the SSD | 16.6 generation, 61.4 against 61.1 tok/s on the long prompt: neutral in this layout (with the experts in RAM they give [+21%](#cuda-graphs-come-back-once-the-experts-are-in-ram)) |
| 5.3 GB cache with prompt blocks of 1024 | 17.5 tok/s, but prompt processing falls to 77 tok/s at 8013 MiB of VRAM |

Why the draft loses: checking several tokens at once means every token picks its own 8 experts per layer, so a verification step needs more experts than a normal one, and uploading experts over PCIe is exactly where the time goes. The same reason made CUDA graphs neutral in this layout: the graph of one token is split in 42 pieces that waited for uploads from the SSD, so launching kernels was not the bottleneck. With the missing experts in RAM the waits are shorter and the same one line gives +21%, close to the +22% of the Inkling page.

## Long prompts

A real coding task: an 8,544 token prompt, a C++ file of llama.cpp to review, then 128 tokens of answer.

| Prompt blocks (`-ub`) | Prompt processing | VRAM |
|---|---:|---:|
| 256 | 35 tok/s | 7575 MiB |
| 512 (default) | 61 tok/s | 7621 MiB |
| 1024 | 103 tok/s | 7713 MiB |
| 2048 | 111 tok/s | 8007 MiB, too close to the limit |
| 1024, missing experts from RAM | **170 tok/s** | 7917 MiB, 5.2 GB cache |

Each block of the prompt uploads the experts it needs, so fewer, larger blocks win until the compute buffer eats the expert cache. 1024 keeps almost all of the gain.

## The smaller file: IQ2_S and long context

ISTA also publishes [IQ2_S](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF), 13.39 GB instead of 15.54. Same build, same recipe, but the experts are smaller, so more of them fit in the cache.

| 16k context | IQ3_XXS | IQ2_S |
|---|---:|---:|
| Expert cache | 5200 MiB | 5300 MiB |
| Coding generation | 27.8 tok/s | **33 tok/s** |
| Prompt processing, 8.5k tokens | 170 tok/s | **210 tok/s** |
| Generation after the 8.5k prompt | 19.3 tok/s | **24.4 tok/s** |
| Score against the original model ([ISTA model card](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)) | 100.2% | 95.3% |

I keep both. IQ3_XXS when the answer has to be as good as the original model, IQ2_S when I want speed or a long context. They are not interchangeable: on a technical text IQ2_S picks the same top token as IQ3_XXS 78% of the time (mean KL divergence 0.62, perplexity 1.19 times higher). They do route alike, so the [expert map](https://github.com/ArtyomITA/qwen4-expert-xray) measured on IQ3_XXS holds for IQ2_S too.

### How far the context goes

Generation speed with IQ2_S, and in brackets the expert cache that fits under 7.9 GB of VRAM. Short coding prompt, 256 token answer.

| Context | KV f16 | KV q8_0 | KV q5_1 |
|---|---:|---:|---:|
| 32k | 27.1 tok/s (4873) | 29.8 (5187) | 31.4 (5246) |
| 64k | 25.6 (4017) | 31.4 (4559) | 30.2 (4836) |
| 80k | 30.5 (3490) | 30.0 (4245) | 28.9 (4581) |
| 100k | does not fit | 27.5 (3900) | 26.0 (4275) |
| 150k | not tried | **27.3 (2928)** | 28.0 (3535) |

And with the context really full, a code review prompt of 79,771 tokens, KV q8_0:

| Context size | Prompt processing | Generation after it |
|---|---:|---:|
| 100k | 223 tok/s | 18.1 tok/s |
| 150k | **226 tok/s** | 16.7 tok/s |

So the whole 80k prompt is read in about 6 minutes, and 150k costs little compared with 100k.

### Which KV cache type

KL divergence against the f16 KV cache, 4k context, code:

| KV type | mean | max | same top token |
|---|---:|---:|---:|
| q8_0 | 0.0059 | 0.54 | 97.9% |
| q5_1 | 0.0071 | 1.24 | 97.6% |

q8_0. q5_1 leaves 300 to 600 MiB more to the experts but it is not measurably faster, and its worst token is more than twice as far off.

What about keeping the KV cache in system RAM (`-nkvo`), so the card has room for a 4.7 to 5.2 GB expert cache even at 150k? It runs at **6 tok/s** instead of 27, at 100k and at 150k. The KV cache stays on the card.

### Commands

Add these to the [run command](#run-it), with the IQ2_S file as `-m`:

| Use | Flags |
|---|---|
| speed, 16k | `-c 16384 --moe-cache-mib 5300` |
| coding agents, 32k | `-c 32768 -ctk q8_0 -ctv q8_0 --moe-cache-mib 5150` |
| long context, 150k | `-c 153600 -ctk q8_0 -ctv q8_0 --moe-cache-mib 2900` |

With IQ3_XXS at 32k I use `-c 32768 --moe-cache-mib 4700` and leave the KV cache in f16: 25 tok/s, and q8_0 with a 5000 MiB cache was no faster (23.7).

## Correctness

KL divergence (`llama-perplexity --kl-divergence`) of the recipe against the same build with the n-gram row cache and CUDA graphs off, the experts computed on the GPU in both:

| | mean | max | same top token |
|---|---:|---:|---:|
| batch 512 | 0.000000 | 0.000055 | 100% |
| batch 1 (the decode path) | 0.000000 | 0.000055 | 100% |

The n-gram row cache alone gives the same three numbers, and so does the final setup with the missing experts read from RAM (batch 1: mean 0.000000, max 0.000055, same top token 100%). Against a reference that computes the experts on the CPU (every expert in RAM, no cache) the batch 1 divergence is 0.046, with the same perplexity (ratio 0.99986): that is the CPU and the GPU rounding the expert products differently, not a loss of the recipe.

## Traps

1. **The n-gram table on a hard disk** caps the model at a few tokens per second: about 16 random reads per token. Another user measured 20 against 78 tok/s for the same setup on HDD and SSD ([llama.cpp#33945](https://github.com/ggml-org/llama.cpp/issues/33945)).
2. **Most missing experts come from the SSD by default** on a 16 GB machine: llama.cpp pins at most half the RAM minus 4 GiB and reads the rest with direct I/O. Look at the `pin:` and `direct I/O` lines of the log; here moving them to RAM was worth +55%.
3. **The expert cache starts empty.** Short benchmarks right after launch measure the warm-up and punish large caches. Warm it with a real request before you time anything.
4. **Above about 7.9 GB of VRAM** prompt processing collapses (77 against 99 tok/s) even without errors.
5. **The community recipe for 8 GB cards** (`--moe-cache-cpu-share 0.9`) assumes a fast CPU; with 4 cores it lost 13% here. Measure both.
6. **Long prompts in shell scripts on Windows**: passing a 30 KB request to `curl -d` hits the command line limit; write it to a file and use `--data-binary @file`.
7. **Little free RAM** kills downloads with `hf`, see [Run it](#run-it).
8. From the [Inkling page](../inkling-2-mini/README.md#traps-that-cost-me-hours), still true: nothing else rendering on the 1080, two `-ot` options on one line count only once, and VRAM spills silently on Windows without the Sysmem Fallback setting.
