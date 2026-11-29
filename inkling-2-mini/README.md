<p align="center">
  <img src="../assets/charts/inkling-hero.svg" alt="Inkling 2 Mini on a GTX 1080: 21.1 tokens per second, 26.4B MoE on 8 GB" width="100%">
</p>

# Inkling 2 Mini at 21 tok/s on a GTX 1080

By **Adrian Ciprian Iancu** · [GitHub](https://github.com/ArtyomITA) · [Hugging Face](https://huggingface.co/adriandj3) · [LinkedIn](https://www.linkedin.com/in/adrian-ciprian-iancu-a2a477391)

Part of my [GTX 1080 (sm_61) guide](../README.md).

Thinking Machines' Inkling 2 Mini has 26.4B parameters, 3.4B active per token, 24 layers with the 12 middle ones run three times each, 128 experts per layer and 8 picked per token. I run it on a 2016 card with 8 GB, a 4 core CPU and 16 GB of DDR4. The file is 11.4 GB, so it does not even fit in the card.

**Contents:** [Results](#results) · [Hardware](#the-machine) · [Quick start](#run-it) · [Where everything sits](#where-everything-sits) · [Every step](#every-step-measured) · [Every configuration](#every-configuration-i-measured) · [Speculative decoding](#speculative-decoding-dflash2) · [Correctness](#correctness) · [The model file](#inside-the-model-file) · [Traps](#traps-that-cost-me-hours)

## Results

| | Where I started | Now |
|---|---:|---:|
| Chat generation | 11.1 tok/s | **21.1 tok/s** (1.9x) |
| Prompt processing | about 90 tok/s | **about 290 tok/s** (3.2x) |
| 2.7k token prompt, 500 token answer | about 75 s | **about 33 s** |
| 8k token prompt, 300 token answer | about 116 s | **about 42 s** |

The last two rows are computed from the speeds in the first two.

<p align="center">
  <img src="../assets/charts/inkling-chain.svg" alt="Inkling 2 Mini on the GTX 1080, step by step from 11.1 to 21.1 tokens per second" width="100%">
</p>

## The machine

| Part | Value |
|---|---|
| GPU | GeForce GTX 1080, Pascal, compute capability 6.1, 8 GB GDDR5X, driver 581.57 |
| CPU | Ryzen 3 4300GE, 4 cores, 8 threads |
| RAM | 16 GB DDR4-3200 |
| System | Windows 11, monitor and browser on the integrated GPU |
| llama.cpp | commit `115deee8e`, native build, CUDA 12.4, MSVC 14.44 |
| Model | [ISTA-DASLab GSQ-RCO IQ3_S](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF), 11.43 GB |

## Run it

**1. Model**

```bash
huggingface-cli download ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf --local-dir .
```

**2. Build** with [the one line patch](cuda-graphs-sm61.patch) that turns CUDA graphs on for sm_61 (same change as [llama.cpp#27721](https://github.com/ggml-org/llama.cpp/pull/27721))

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp && git checkout 115deee8e
git apply ../cuda-graphs-sm61.patch   # the patch file saved next to the llama.cpp folder
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=61-real -DGGML_NATIVE=ON
cmake --build build --target llama-server llama-perplexity
```

With a recent MSVC add `-DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler`. Optional, for 6% more: apply [unslothai/llama.cpp#462](https://github.com/unslothai/llama.cpp/pull/462) too (measured [below](#one-more-patch-on-top-6)).

**3. Run**

```bash
llama-server -m Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf -ngl 99 -fa on -t 6 -lm mlock -np 1 \
  --moe-cache-mib 384 -c 16384 \
  -ot "blk\.([1-5]|1[89]|2[0-3])\.ffn_(gate_up|down)_exps\.weight=CPU"
```

| Flag | Why |
|---|---|
| `-ot ...=CPU` | the looped core (layers 6 to 17) and layer 0 stay in VRAM, the other 11 layers keep their experts in RAM |
| `--moe-cache-mib 384` | the hottest experts of those 11 layers live in VRAM |
| no `--no-op-offload` | large prompt batches are computed by the GPU: prompt processing goes from 92 to about 290 tok/s |
| `-np 1` | one chat slot frees about 440 MiB of VRAM |
| `-lm mlock` | CPU weights are locked in RAM, otherwise Windows pages them back to the SSD during generation |
| `-t 6` | no other thread count beat it in my A/B runs |

**4. Machine settings**

| Setting | How | Effect |
|---|---|---|
| CUDA "Force P2 State: Off" | NVIDIA Profile Inspector, or import [force_p2_off.nip](force_p2_off.nip) ([undo](force_p2_default.nip)) | compute runs the memory at 5005 MHz instead of 4513; read bandwidth 248 to 300 GB/s, generation +18% |
| Memory +400 MHz | MSI Afterburner | 5400 MHz in compute, +3.6%, output checked identical |
| Fans at 100% | MSI Afterburner | the card stays around 55 to 66 C |
| Nothing rendering on the 1080 | Windows graphics settings, put the browser on the integrated GPU | see [the traps](#traps-that-cost-me-hours) |

## Where everything sits

```mermaid
flowchart LR
    subgraph VRAM["GTX 1080, 8 GB"]
        A["layer 0"]
        B["layers 6 to 17<br/>run 3 times each"]
        C["attention of all layers<br/>KV cache"]
        D["hot expert cache<br/>384 MiB"]
    end
    subgraph RAM["system RAM, locked"]
        E["experts of layers<br/>1 to 5 and 18 to 23"]
    end
    E -. "hottest experts" .-> D
    classDef gpu fill:#161b22,stroke:#76b900,color:#e6edf3;
    classDef ram fill:#161b22,stroke:#5aa0d6,color:#e6edf3;
    class A,B,C,D gpu;
    class E ram;
```

<p align="center">
  <img src="../assets/charts/inkling-vram.svg" alt="How the 8 GB are used: 6108 MiB weights, 752 MiB KV cache, 545 MiB compute buffer, 374 MiB expert cache" width="100%">
</p>

What the server prints when the layout is right:

```text
load_tensors:        CUDA0 model buffer size =  6108.11 MiB
load_tensors:    CUDA_Host model buffer size =  4776.47 MiB
llama_kv_cache:      CUDA0 KV buffer size =   512.00 MiB
llama_kv_cache:      CUDA0 KV buffer size =   240.00 MiB
impl:      CUDA0 MoE cache size =   373.80 MiB for 3893.06 MiB of host experts
sched_reserve:      CUDA0 compute buffer size =   544.70 MiB
```

The loop core goes to VRAM first because it runs three times per token. In `llama-bench`:

| Layout (llama.cpp b12818, native build) | Generation | Prompt (512) |
|---|---:|---:|
| `--n-cpu-moe 12`, loop core split | 9.5 tok/s | 59 tok/s |
| loop core (6 to 17) in VRAM | 13.0 tok/s | 108 tok/s |
| loop core + layer 0 in VRAM | **13.4 tok/s** | **112 tok/s** |

Which experts the outer layers actually use, from the MoE cache trace: half of the picks of a layer go to about 23 of its 128 experts, 80% to about 55. Layers 18 to 22 are more concentrated (30 to 50 experts for 80%) than layers 2 to 5 (66 to 70).

## Every step, measured

Chat generation through `llama-server`, 256 tokens per answer, context 16k.

| Step | Generation | Prompt | Gain of this step |
|---|---:|---:|---|
| llama.cpp b12818, loop core in VRAM | 11.1 tok/s | | starting point |
| 6 threads, clean machine | 12.2 tok/s | 92 | |
| CUDA graphs on sm_61 | 14.5 tok/s | 86 | +22% over the paired baseline, perplexity identical |
| memory at 5005 MHz in CUDA | 17.2 tok/s | 90 | +18% |
| op offload + 384 MiB MoE cache | 20.3 tok/s | 244 | +15% generation, 2.7x prompt |
| memory +400 MHz | **21.1 tok/s** | about 290 | +3.6%, every prompt between 21.0 and 21.4 with the CPU idle |

On a native build itself: on the IQ2_S file of the same model, my `61-real` + `GGML_NATIVE` build ran 15.4 tok/s against 8.7 of the release zip.

### One more patch on top: +6%

[unslothai/llama.cpp#462](https://github.com/unslothai/llama.cpp/pull/462), from Unsloth's fork, repairs the fused short convolution and applies cleanly on `115deee8e`. Alternated runs, a browser in light use on the integrated GPU:

| Build | Generation, each run |
|---|---|
| winning configuration | 19.96, 20.28, 20.18 tok/s |
| winning configuration + #462 | **21.27, 21.66 tok/s** |

Perplexity numbers identical to the build without it, prompt speed unchanged.

## Every configuration I measured

Compare rows inside the same table: each one comes from its own session, with its own baseline.

**Threads and scheduling** (on top of the winning configuration)

| Variant | Generation | Prompt |
|---|---:|---:|
| baseline, 6 threads | 20.28 | 300 |
| `-t 5` | 20.08 | 302 |
| `-t 4` | 20.29 | **93**, and generation after a long prompt falls to 2.2 |
| `OMP_WAIT_POLICY=passive` | 19.94 | 291 |
| baseline again | 19.59 | 297 |

**Expert cache size and CPU share** (alternated with the baseline)

| Variant | Generation | Prompt |
|---|---:|---:|
| baseline (384 MiB) | 17.12, 18.44, 18.26 | 202, 195, 187 |
| `--moe-cache-mib 256` | 14.40 | 263 |
| `--moe-cache-mib 320` | 18.30 | 223 |
| `--moe-cache-mib 448` | 18.61 | 169 |
| `--moe-cache-cpu-share 0.25` | 16.07 | 139 |
| `--moe-cache-cpu-share 0.5` (another session, baseline 20.6) | 18.4 (-11%) | 294 (+20%) |
| `--moe-cache-mib 640`, layer 0 moved to RAM | 20.69 against 20.59 | |

**Memory clock**

| Memory offset | Generation |
|---|---:|
| stock | 20.41 |
| +200 MHz | 20.77, 20.74 |
| +400 MHz | **21.13, 21.17** |

**Other switches**

| Tried | Result |
|---|---|
| `-ub 256` | slower: 17.1 tok/s |
| `-ub 1024` | prompt falls to 111 tok/s |
| `--no-op-offload` | generation 17.2 against about 20, and prompt about 92 tok/s |
| `--prio 2` | no gain |
| KV cache in q8_0 | prompt 310 against 250 to 267, generation equal, only 75 MiB saved, KL divergence 0.0092: I kept f16 |
| [llama.cpp#33256](https://github.com/ggml-org/llama.cpp/pull/33256) | same speed and same buffer sizes in this layout |

## Speculative decoding (DFlash2)

Without the expert cache, DFlash2 with 3 draft tokens helps at temperature 0 and is a coin flip at temperature 1:

| Prompt | Temperature 0, without and with draft | Temperature 1, without and with draft |
|---|---|---|
| code | 18.04 to 20.48 | 17.62 to 16.83 |
| JSON | 18.06 to 22.51 | 16.87 to 16.56 |
| prose | 18.29 to 20.61 | 17.72 to 19.57 |

With 2 draft tokens prose reached 23.0 tok/s. Accepted tokens: 45 to 74%.

Together with the expert cache it was slower in every layout I tried:

| Layout | Generation |
|---|---:|
| cache only | 18.9 to 20.9 |
| draft on the CPU | 14 to 15 |
| layer 0 in RAM, 256 MiB cache, 3 draft tokens | 7.5 to 16.9 |
| same with `--spec-draft-p-min 0.6` | 10.4 |
| no cache, `p-min` 0.6 | 17.2 |

So the expert cache won, and the draft is out of the winning configuration.

## Correctness

Perplexity KL divergence (`llama-perplexity --kl-divergence`) against the same build without op offload and without the expert cache:

| | mean | max |
|---|---:|---:|
| batch 512 | 0.006532 | 0.090827 |
| batch 1 (the decode path) | 0.008227 | 0.110086 |

The cached and offloaded paths sum in a different order, so the logits are close but not bit-identical. CUDA graphs and the 5005 MHz setting give exactly 0.0 against their own baseline. Memory at stock, +200 and +400 MHz give the two numbers above identical to the last digit, also after load, so the card is not making memory errors.

## Inside the model file

"IQ3_S" is a mix of formats chosen tensor by tensor:

| Format | Tensors | Size |
|---|---:|---:|
| IQ4_NL | 21 | 4.01 GB |
| IQ3_XXS | 6 | 1.56 GB |
| IQ3_S | 4 | 1.17 GB |
| IQ2_XXS | 6 | 1.05 GB |
| BF16 | 57 | 0.97 GB |
| IQ2_S | 3 | 0.65 GB |
| Q5_K | 29 | 0.42 GB |
| IQ1_S | 3 | 0.40 GB |
| IQ2_XS | 2 | 0.39 GB |
| Q2_0 | 3 | 0.29 GB |
| others (Q6_K, F32, Q4_K, Q8_0, IQ4_XS) | 570 | 0.50 GB |

What the GPU reads for one token is a different picture: about 2249 MB of quantized weights plus 377 MB of F32 and BF16, of which Q6_K is 22.8%, Q5_K 21.4%, IQ4_NL 19.1% and IQ3_S only 7.3%. A kernel for IQ3_S alone would barely move this file.

## Traps that cost me hours

1. **A browser on the compute GPU** took generation from 11 to 2 tok/s with no error at all. Check Task Manager or the Windows GPU counters, not only `nvidia-smi`.
2. **RAM running out** during generation: with memory-mapped weights Windows read up to 147,000 pages per second from the SSD. `-lm mlock`, then check the log for `failed to mlock` or `failed to VirtualLock` (it only warns).
3. **Downloads and archive extraction** during a run cost up to 37%, and background antivirus scans slow it down too.
4. **The CPU still matters.** The same setup measured 21.1 with the CPU idle and 19 to 20 with other work on it. With a contended CPU the same seed swung from 8.4 to 11.4 tok/s early in the work.
5. **VRAM spills silently** on Windows: above about 7.9 to 8.0 GB the driver moves part of the allocation to system memory.
6. **Two `-ot` options** on one command line: only the last one counts. Join the rules with a comma.
7. **`--moe-cache-mib 64`**: the server does not start.
8. Applying a patch with `git apply` from a temporary folder that sits inside another git repository skips it and exits with code 0. Check that the file really changed.

## Files here

| File | What |
|---|---|
| [cuda-graphs-sm61.patch](cuda-graphs-sm61.patch) | the one line for CUDA graphs on sm_61 |
| [force_p2_off.nip](force_p2_off.nip) | NVIDIA Profile Inspector profile, compute memory at 5005 MHz |
| [force_p2_default.nip](force_p2_default.nip) | back to the driver default |
