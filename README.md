# LLM Serving Benchmarks

Hands-on measurements of **LLM inference serving behaviour** on consumer hardware: prefill vs. decode cost, request queueing, batching under concurrency, and (in progress) KV-cache memory and GPU memory pressure.

The goal is to connect results from a laptop CPU and a 4 GB GPU to the ideas in serving-systems research: Orca, vLLM/PagedAttention, Sarathi-Serve, DistServe and KunServe.

![Concurrency benchmark](concurrency_benchmark.png)

## Key results so far

Model `qwen2.5:1.5b` on Ollama, CPU only, 64 output tokens, temperature 0, single run per setting.

| 4 concurrent requests | FIFO (`OLLAMA_NUM_PARALLEL=1`) | Parallel (`OLLAMA_NUM_PARALLEL=4`) |
|---|---|---|
| Slowest user's wall time | 14.5 s | **4.3 s** |
| System throughput | 17.6 tok/s | **60.2 tok/s** (3.4×) |
| Decode speed per user | ~18 tok/s | 16.3 tok/s |
| Prefill per request | ~65 ms | **~304 ms** |

- **FIFO is pure queueing.** Each request waits for the ones ahead of it (0 → 3.6 → 7.3 → 10.9 s), while decode speed doesn't change.
- **Batching is nearly free for decode but not for prefill.** Decode is memory-bandwidth-bound, so 4 parallel streams cost only ~10% per-user speed. Prefill is compute-bound, so batching 4 prompts makes each one ~4.7× slower. This is the prefill/decode interference that Sarathi-Serve (chunked prefill) and DistServe (disaggregation) target.
- **Prefill vs. prompt length** (single request): 39 → 1050 prompt tokens takes prefill from 126 ms to 4.7 s (~220–310 tok/s), while decode stays at ~17–18 tok/s.

Full notes: [`notes.md`](notes.md).

## Measurement pitfall: Windows `localhost`

Early runs showed a constant **~2.1 s "wait"** on every request, even with no concurrency. `check_localhost.py` measured the cause:

```
localhost   2147.3 ms
127.0.0.1      1.3 ms
```

On Windows, `localhost` tries IPv6 (`::1`) first; Ollama listens on IPv4 only, so every connection waited ~2 s before falling back. All scripts now use `127.0.0.1` and log `overhead_ms = wall − Ollama total_duration` (now 2–5 ms).
The v1 CSVs are kept for reference; results above use `*_v2.csv`.

## Repository layout

| Path | Purpose |
|---|---|
| `benchmark_baseline.py` | Single-request prefill/decode profile for short, medium and long prompts |
| `benchmark_concurrency.py` | Fires `c = 1, 2, 4` simultaneous requests and logs per-request timing |
| `plot_benchmark.py` | Builds `concurrency_benchmark.png` from the v2 CSVs |
| `check_localhost.py` | Measures `localhost` vs. `127.0.0.1` connection latency |
| `data/` | Raw CSV results (`*_v2.csv` = corrected runs) |
| `notes.md` | Running research notes and findings |
| `PLAN.md` | 30-day research roadmap |

### Logged fields

| Field | Meaning |
|---|---|
| `prefill_ms` | Ollama `prompt_eval_duration`: processing the prompt |
| `decode_ms` / `decode_tok_sec` | Ollama `eval_duration`: generating output tokens |
| `load_ms` | Model load time (≈0 after warmup) |
| `total_ms` | Ollama `total_duration`: all server-side time |
| `server_wait_ms` | `total − load − prefill − decode`: queueing inside Ollama |
| `overhead_ms` | `wall − total`: connection and HTTP time outside Ollama |
| `wall_ms` | Client-measured end-to-end time |

## Reproduce

Requirements: Python 3.10+, [Ollama](https://ollama.com).

```powershell
pip install -r requirements.txt
ollama pull qwen2.5:1.5b

# Single-request baseline (Ollama running normally)
python benchmark_baseline.py

# FIFO run: stop the Ollama tray app first, then in window 1:
$env:OLLAMA_NUM_PARALLEL=1; ollama serve
# window 2:
python benchmark_concurrency.py p1

# Parallel run: Ctrl+C in window 1, then:
$env:OLLAMA_NUM_PARALLEL=4; ollama serve
# window 2:
python benchmark_concurrency.py p4

python plot_benchmark.py
```

Each script warms the model up before measuring and uses `temperature: 0` with a fixed `num_predict`.

## Hardware

| Machine | Spec | Used for |
|---|---|---|
| Laptop | Windows, CPU only, Python 3.13. *(TODO: CPU model, RAM, Ollama version)* | Phase 1 results above |
| GPU PC | NVIDIA GTX 1050 Ti 4 GB (Pascal). *(TODO: CPU, RAM, driver)* | KV-cache and memory-pressure experiments (upcoming) |

## Limitations

- **One run per setting so far.** Repeated runs with median and p95 are planned next.
- **CPU-only results.** GPU behaviour will differ; GPU runs are upcoming.
- **Ollama is a single-node llama.cpp server**, not vLLM. Results show the same underlying trade-offs, not vLLM-level performance.

## Roadmap

See [`PLAN.md`](PLAN.md). Next up:
- **Harness v2:** repeated runs and streaming TTFT measurement.
- **KV-cache sizing:** theoretical ~28 KB/token for qwen2.5:1.5b, checked against measured VRAM.
- **KV-cache quantization.**
- **GPU memory pressure:** a "memory cliff" experiment on the 4 GB GTX 1050 Ti.
- **Prefix caching.**
- **Short report** linking the results to the serving literature.
