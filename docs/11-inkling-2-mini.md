# 11. Inkling 2 Mini: a 26B MoE on 8 GB at 21 tok/s

By **Adrian Ciprian Iancu** · [GitHub](https://github.com/ArtyomITA) · [Hugging Face](https://huggingface.co/adriandj3) · [LinkedIn](https://www.linkedin.com/in/adrian-ciprian-iancu-a2a477391)

Back to the [guide](../README.md). llama.cpp on a GTX 1080 (sm_61), Windows 11, CUDA 12.4.

Thinking Machines' Inkling 2 Mini has 26.4B parameters, 3.4B active per token, 24 layers with the 12 middle ones run three times each. My machine is a GeForce GTX 1080 (Pascal, sm_61, 8 GB), a Ryzen 3 4300GE (4 cores) and 16 GB of DDR4. The model file is 11.4 GB, so it does not even fit in the card.

<p align="center">
  <img src="../assets/charts/inkling-chain.svg" alt="Inkling 2 Mini on the GTX 1080: 11.1 to 21.1 tokens per second" width="100%">
</p>

| | Where I started | Now |
|---|---:|---:|
| Chat generation | 11.1 tok/s | **21.1 tok/s** (1.9x) |
| Prompt processing | about 90 tok/s | **about 290 tok/s** (3.2x) |
| 2.7k token prompt, 500 token answer | about 75 s | **about 33 s** |
| 8k token prompt, 300 token answer | about 116 s | **about 42 s** |

The last two rows are computed from the speeds in the first two.

## 11.1 The model and the build

- Weights: [ISTA-DASLab GSQ-RCO IQ3_S](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF), 11.43 GB. The file is a per-tensor mix (IQ4_NL, IQ3_XXS, IQ3_S, Q5_K, Q6_K and others).
- llama.cpp at commit `115deee8e`, native build: `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61-real -DGGML_NATIVE=ON`, MSVC 14.44, CUDA 12.4 with `-allow-unsupported-compiler`.
- One line of source, the same as [llama.cpp#27721](https://github.com/ggml-org/llama.cpp/pull/27721): CUDA graphs enabled on sm_61 (`GGML_CUDA_CC_VOLTA` to `GGML_CUDA_CC_DP4A` in `ggml_cuda_graph_set_enabled`).

## 11.2 The winning command

```bash
llama-server -m Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf -ngl 99 -fa on -t 6 -lm mlock -np 1 \
  --moe-cache-mib 384 -c 16384 \
  -ot "blk\.([1-5]|1[89]|2[0-3])\.ffn_(gate_up|down)_exps\.weight=CPU"
```

What each piece does:

| Piece | Why |
|---|---|
| `-ot ...=CPU` | the looped core (layers 6 to 17) and layer 0 stay in VRAM, the other 11 layers keep their experts in RAM |
| `--moe-cache-mib 384` | the hottest experts of those 11 layers live in VRAM |
| no `--no-op-offload` | large prompt batches are computed by the GPU: prompt processing goes from 92 to about 290 tok/s |
| `-np 1` | one chat slot frees about 440 MiB of VRAM |
| `-lm mlock` | CPU weights are locked in RAM, otherwise Windows pages them back to the SSD during generation |
| `-t 6` | on 4 cores and 8 threads, no other thread count beat it in my A/B runs |

## 11.3 The machine side

| Setting | Effect |
|---|---|
| CUDA "Force P2 State: Off" (NVIDIA Profile Inspector) | compute runs the memory at 5005 MHz instead of 4513; read bandwidth 248 to 300 GB/s, generation +18% |
| Memory +400 MHz (MSI Afterburner) | 5400 MHz in compute, about +3.6%; output checked identical |
| Fans at 100% | the card stays around 55 to 66 C |
| No browser or other app rendering on the 1080 | see the traps below |

## 11.4 Every step, measured

Chat generation, 256 tokens per answer, context 16k.

| Step | Generation | Prompt | Note |
|---|---:|---:|---|
| Loop core in VRAM, stock llama.cpp b12818 | 11.1 tok/s | | in `llama-bench`, keeping the loop core in VRAM is already +41% over `--n-cpu-moe` (9.5 to 13.4) |
| + 6 threads, clean machine | 12.2 | 92 | master build |
| + CUDA graphs on sm_61 | 14.5 | 86 | +22% over the paired baseline, perplexity identical |
| + memory at 5005 MHz in CUDA | 17.2 | 90 | +18% |
| + op offload and 384 MiB MoE cache | 20.3 | 244 | +15% generation, 2.7x prompt |
| + memory +400 MHz | **21.1** | ~290 | all prompts between 21.0 and 21.4 with the CPU idle |

Output check: perplexity KL divergence against the same build without op offload and without the expert cache is 0.0065 (batch 512) and 0.0082 (batch 1). The cached and offloaded paths sum in a different order, so the logits are close but not bit-identical. Raising the memory clock leaves both numbers identical to the last digit, so the card is not making memory errors.

### One more patch on top: +6%

Measured after the chain above, the fix for the fused short convolution from Unsloth's llama.cpp fork, [unslothai/llama.cpp#462](https://github.com/unslothai/llama.cpp/pull/462), applies cleanly on `115deee8e`. Alternated runs, same machine state, a browser in light use on the integrated GPU:

| Build | Generation, each run |
|---|---|
| winning configuration | 19.96, 20.28, 20.18 tok/s |
| winning configuration + #462 | **21.27, 21.66 tok/s** |

Both perplexity numbers are identical to the build without it (0.0065 and 0.0082), prompt speed does not change.

## 11.5 Which experts the outer layers use

From the MoE cache trace over a few hundred decoded tokens: half of the picks of each outer layer go to about 23 of the 128 experts, 80% to about 55. Layers 18 to 22 are more concentrated than layers 2 to 5.

## 11.6 What did not help on this card

| Tried | Result |
|---|---|
| 4, 5 or 8 threads, `OMP_WAIT_POLICY=passive`, `--prio 2` | no gain over 6 threads |
| `--moe-cache-mib` 256 or 640 | 256 is slower; 640, with layer 0 moved to RAM, equals 384 |
| `--moe-cache-cpu-share` | trades generation for prompt speed |
| `-ub 256` or `-ub 1024` | slower prompt |
| [llama.cpp#33256](https://github.com/ggml-org/llama.cpp/pull/33256) (host weight copies per split) | same speed and same buffer sizes in this layout |
| KV cache in q8_0 | prompt faster, generation equal, KL divergence 0.0092, kept f16 |
| DFlash2 speculative decoding together with the expert cache | slower in every layout I tried (GPU or CPU draft, n-max 2 or 3, `p-min` 0.6) |
| DFlash2 without the cache | up to 23 tok/s on prose at temperature 0, little gain at temperature 1 |

## 11.7 Traps that cost me hours

1. **A browser on the compute GPU** took generation from 11 to 2 tok/s with no error at all. Check Task Manager or the Windows GPU counters, not only `nvidia-smi`.
2. **RAM running out** during generation: with memory-mapped weights Windows read up to 147,000 pages per second from the SSD. `-lm mlock`, then check the log for `failed to mlock` or `failed to VirtualLock` (it only warns).
3. **Downloads and archive extraction** during a run cost up to 37%, and background antivirus scans slow it down too.
4. **The CPU still matters.** The same setup measured 21.1 with the CPU idle and 19 to 20 with other work on it.
5. **VRAM spills silently** on Windows: above about 7.9 to 8.0 GB the driver moves part of the allocation to system memory.
6. Applying a patch with `git apply` from a temporary folder that sits inside another git repository skips it and exits with code 0. Check that the file really changed.

## 11.8 Reproduce

```bash
huggingface-cli download ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf --local-dir .
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp && git checkout 115deee8e
# ggml/src/ggml-cuda/ggml-cuda.cu, in ggml_cuda_graph_set_enabled:
#   cc < GGML_CUDA_CC_VOLTA   ->   cc < GGML_CUDA_CC_DP4A
# optional, +6% generation: apply unslothai/llama.cpp#462 (section 11.4)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=61-real -DGGML_NATIVE=ON
cmake --build build --target llama-server llama-perplexity
```

Then run the command in 11.2. On Windows with a recent MSVC add `-DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler`.
