> **Note (Nov 26):** the numbers below are from the v1 runs and include ~2.1 s of connection overhead per request (Windows `localhost` resolves IPv6 `::1` first, then falls back to IPv4). Corrected results are in the next section.

When OLLAMA_NUM_PARALLEL=1, it works as FIFO (first-come, first-served): one request finishes, then the next executes.

Measured (qwen2.5:1.5b, 64 tokens): Decode speed stayed flat at ~16–17 tok/s per user, while worst-case wait time jumped from 6.2 s (c=1) to 17.9 s (c=4).

With OLLAMA_NUM_PARALLEL=4, all 4 users ran in parallel and finished together in 6.55 s (vs. 17.5 s with FIFO). Per-user speed barely dropped (16.4 → 15.5 tok/s), boosting total system throughput by ~3.6x.


## Corrected results (v2, Nov 26)

**Measurement fix.** `check_localhost.py`: `localhost` = 2147 ms, `127.0.0.1` = 1.3 ms per connection. Scripts now use `127.0.0.1` and log `load_ms`, `total_ms`, `server_wait_ms` (inside Ollama, not load/prefill/decode) and `overhead_ms` (wall − total). Overhead is now 2–5 ms. Data: `data/*_v2.csv`.

qwen2.5:1.5b, CPU laptop, 64 output tokens, temperature 0, n=1 per setting.

| c=4 | FIFO (`NUM_PARALLEL=1`) | Parallel (`NUM_PARALLEL=4`) |
|---|---|---|
| Worst-case wall time | 14.5 s | 4.25 s |
| Per-user decode | 17.6–18.3 tok/s | 16.3 tok/s |
| Prefill per request | ~62–69 ms | ~305 ms |
| System throughput (256 tok / slowest wall) | 17.6 tok/s | 60.2 tok/s |

- **FIFO is pure queueing.** `server_wait` grows by about one request's duration per position (0 → 3.6 → 7.3 → 10.9 s), and per-user decode speed doesn't change.
- **Parallel batching:** 3.4× lower worst-case latency and 3.4× higher throughput at c=4, for a ~10% drop in per-user decode speed (18.1 → 16.3 tok/s).
- **Prefill contention:** with 4 prompts batched, prefill rises from ~65 ms to ~305 ms (~4.7×). Prefill is compute-bound, so batching 4 prompts costs about 4× the compute. Decode is memory-bandwidth-bound, so batching it is nearly free. (Link: Sarathi-Serve chunked prefill.)
- **Baseline correction:** the long prompt decoded at 16.9 tok/s in v2 vs. 12.4 in v1. The v1 value was likely run noise, which is why every setting needs n ≥ 5 (Day 8).
