When OLLAMA_NUM_PARALLEL=1, it works as FIFO (first-come, first-served): one request finishes, then the next executes.

Measured (qwen2.5:1.5b, 64 tokens): Decode speed stayed flat at ~16–17 tok/s per user, while worst-case wait time jumped from 6.2 s (c=1) to 17.9 s (c=4).
