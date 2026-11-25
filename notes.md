When OLLAMA_NUM_PARALLEL=1, it works as FIFO (first-come, first-served): one request finishes, then the next executes.

Measured (qwen2.5:1.5b, 64 tokens): Decode speed stayed flat at ~16–17 tok/s per user, while worst-case wait time jumped from 6.2 s (c=1) to 17.9 s (c=4).

With OLLAMA_NUM_PARALLEL=4, all 4 users ran in parallel and finished together in 6.55 s (vs. 17.5 s with FIFO). Per-user speed barely dropped (16.4 → 15.5 tok/s), boosting total system throughput by ~3.6x.
