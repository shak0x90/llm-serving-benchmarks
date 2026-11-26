# LLM Inference Research: 30-Day Roadmap (revised Nov 26, two-machine setup)

Phase 1 (Days 1–6) is done. Days 8–30 keep the original dates and rest days.

## Hardware
| Tag | Machine | Role |
|---|---|---|
| `cpu` | Current Windows laptop (CPU, Intel graphics) | Phase 1 baseline. Re-run some configs on it for the CPU vs. GPU comparison. |
| `gpu` | Second PC, **GTX 1050 Ti 4 GB** (Pascal, CC 6.1) | Main machine from Day 9 on: VRAM/KV experiments, memory pressure, sweeps. |
| `t4` *(stretch)* | Free Kaggle T4 | vLLM only (it needs CC ≥ 7.0), for one real PagedAttention data point. |

**GPU PC setup:** use an NVIDIA **580-series driver**, the last branch that supports Pascal, and CUDA 12.x builds, not CUDA 13. After `ollama run qwen2.5:1.5b`, check that `ollama ps` shows **100% GPU**. If Ollama doesn't detect the card, use the llama.cpp CUDA 12 Windows build.
Run the harness **on the machine being measured**, against `127.0.0.1`, so network jitter stays out of the numbers. Sync code between the two PCs with `git pull`.
Data layout: `data/<tag>/...`. Every CSV row carries a `machine` column, and `data/<tag>/env.json` holds the specs (CPU, RAM, GPU, driver, Ollama version, model digest).

## Changes from the original plan
1. **Harness fixes move to Day 8** (from Day 13), and the harness becomes portable across both machines.
2. **The GPU PC replaces the CPU-only workarounds.** It gives you VRAM telemetry, KV-cache measurements, and a **real memory-pressure experiment** that mirrors KunServe's problem on a 4 GB card.
3. **TTFT is measured on the client** (streaming), because Chart 1 needs it.
4. **The papers the report cites get read.** Orca, Sarathi-Serve and DistServe each get a short skim.
5. **Each experiment ends with 3–5 lines in `notes.md`**, so the Day 26 report is mostly written.

## Known issue in the current data (fix on Day 8)
`wait_ms` ≈ 2.1 s on every request, even at c=1. This is fixed overhead, not queueing, most likely Windows `localhost` trying IPv6 (`::1`) before falling back to `127.0.0.1`.
Switch to `http://127.0.0.1:11434` and log `load_duration` / `total_duration`. Then define overhead as `wall − total_duration`. Re-state the FIFO numbers in `notes.md` after re-running.

---

## Phase 2: Harness v2, KV Cache on GPU & PagedAttention (Days 8–14)

| Day | Date | Machine | Focus & Deliverable |
|---|---|---|---|
| 8 | Sat, Nov 28 | cpu + gpu | **Harness v2:** 127.0.0.1, all `*_duration` fields, n=5 with median and p95, `--machine` tag, `env.json` writer (calls `nvidia-smi` if present), `requirements.txt`, README skeleton. Move the Phase 1 CSVs to `data/cpu/`. **Set up the GPU PC** (driver, Ollama, `ollama ps` = 100% GPU) and run the Day 5 sweep on both machines: your **first CPU vs. GPU result**. |
| 9 | Sun, Nov 29 | gpu | **Attention, KV-cache lifecycle and sizing math.** qwen2.5:1.5b fp16 KV = 2·28 layers·2 KV heads·128·2 B = **28 KB/token** (4K ctx ≈ 112 MiB, 32K ≈ 0.9 GiB). **Check it:** set `num_ctx` ∈ {2K, 8K, 16K, 32K} and record `nvidia-smi memory.used` after load. Fit a line: the slope should come out near 28 KB/token. |
| 10 | Mon, Nov 30 | — | vLLM / PagedAttention Part 1: reservation waste and fragmentation. **Skim Orca** (iteration-level scheduling). Note that Ollama reserves **`num_ctx × NUM_PARALLEL`** of KV up front. That's the contiguous reservation vLLM criticizes, and you can measure it on your GPU (do it tomorrow). |
| 11 | Tue, Dec 1 | gpu | vLLM Part 2: block tables, copy-on-write, preemption. **(a)** Measure VRAM at `NUM_PARALLEL` ∈ {1, 2, 4} with a fixed `num_ctx`, which shows the reservation cost. **(b)** Build `sim/paged_kv.py`: simulate contiguous vs. 16-token blocks on random-length requests, using your real 28 KB/token and the measured free VRAM. Output: % wasted and how many sequences fit. |
| 12 | Wed, Dec 2 | gpu (+cpu) | KV-cache quantization: `OLLAMA_FLASH_ATTENTION=1` × `OLLAMA_KV_CACHE_TYPE` ∈ {f16, q8_0, q4_0} × `num_ctx` ∈ {4K, 16K}. Record VRAM, prefill tok/s, decode tok/s, n=5. **Pascal caveat:** flash attention runs on the 1050 Ti but may be slow. Check that first, because the speed cost is itself a result. Repeat f16 vs. q8_0 on cpu for comparison. |
| 13 | Thu, Dec 3 | gpu | **Async harness:** `asyncio` + `httpx`, `stream: true`, time the first token on the client (true **TTFT/TPOT**). Add **Poisson open-loop arrivals** (rate λ) next to burst mode. Add an **nvidia-smi sampler** (`nvidia-ml-py`, 200 ms) now so all later runs have GPU telemetry. |
| 14 | Fri, Dec 4 | — | Rest & Family Evening. |

## Phase 3: KunServe & the 4 GB Memory Cliff (Days 15–21)

| Day | Date | Machine | Focus & Deliverable |
|---|---|---|---|
| 15 | Sat, Dec 5 | — | KunServe Part 1: memory-constrained serving, parameter-centric memory management. |
| 16 | Sun, Dec 6 | — | KunServe Part 2: TTFT spike mitigation, metrics. **Skim Sarathi-Serve** (chunked prefill). Your p=4 run already shows prefill contention (62 → 301 ms). |
| 17 | Mon, Dec 7 | gpu | **Memory-cliff experiment (headline result).** KunServe code trace first (≤1 h, scheduler + memory manager only). Then use model sizes as rungs: **1.5b** (fits), **3b** (~2 GB, borderline at long ctx), **7b** (~4.7 GB, must spill). For each, increase `num_ctx` × `NUM_PARALLEL` until `ollama ps` shows a GPU/CPU split. Log the split %, VRAM, TTFT and tok/s at each step. Expect a sharp drop at the spill point. This is your hands-on version of the problem KunServe solves. |
| 18 | Tue, Dec 8 | gpu + cpu | Telemetry v2: a `psutil` sampler (CPU %, RSS of `ollama`) plus the GPU sampler, joined to the request logs by timestamp. Check overhead: a run with sampling vs. one without should differ by <2%. |
| 19 | Wed, Dec 9 | — | Workloads as seeded JSONL. **RAG:** 1–2K-token prompts, 64 output tokens, several sharing one system prefix (for Day 24). **Chat:** long-tailed prompt and output lengths (ShareGPT-like). |
| 20 | Thu, Dec 10 | gpu (+cpu subset) | Main sweep on gpu: {RAG, chat} × c ∈ {1, 2, 4, 8} × `NUM_PARALLEL` ∈ {1, 4} × n=5, with Poisson arrivals at 2–3 rates. On cpu, run only chat, c ∈ {1, 4}. Do a dry run with n=1 first to estimate runtime, and run overnight if it's over 2 h. **Stretch:** the same chat workload on vLLM on a Kaggle T4. |
| 21 | Fri, Dec 11 | gpu | Reproducibility check: re-run 2 configs and require medians within ±5%. Consolidate `data/gpu/`, commit, write the Phase 3 notes. |

## Phase 4: Figures, Report & Portfolio (Days 22–30)

| Day | Date | Focus & Deliverable |
|---|---|---|
| 22 | Sat, Dec 12 | Turn `plot_benchmark.py` into `make_figures.py`, which rebuilds every figure from `data/`. **Chart 1:** concurrency vs. TTFT (median + p95 bands, cpu vs. gpu). **Chart 2:** throughput vs. latency curves across `NUM_PARALLEL` and arrival rate. |
| 23 | Sun, Dec 13 | **Chart 3:** VRAM vs. context length × KV dtype (measured points over the theoretical 28 KB/token line), plus the `NUM_PARALLEL` reservation bars and the simulator's waste comparison. |
| 24 | Mon, Dec 14 | Prefix-caching experiment on gpu: shared vs. unique system prefix (RAG workload). Measure TTFT savings, n=5. |
| 25 | Tue, Dec 15 | **Chart 4:** the memory cliff (TTFT and tok/s vs. VRAM demand, with the spill point marked). **Chart 5:** prefix caching. **Skim DistServe** (prefill/decode disaggregation). |
| 26 | Wed, Dec 16 | 600-word report built from `notes.md`, linking the results to Orca, vLLM, Sarathi-Serve, DistServe and KunServe. Be explicit about the limits (consumer Pascal GPU, llama.cpp backend, no vLLM locally). |
| 27 | Thu, Dec 17 | Package: README (hardware table, results table, figures), LICENSE, and a `run_all --machine <tag>` script that runs every experiment and rebuilds every figure. |
| 28 | Fri, Dec 18 | Buffer & Audit: fresh-venv reproduction on **both** machines. Figures must match the committed ones. |
| 29 | Sat, Dec 19 | Polish: typography, spec table. Draft a one-paragraph summary for lab outreach that leads with the memory-cliff result. |
| 30 | Sun, Dec 20 | Tag the `v1.0` release, finalize the links, send the outreach. |
