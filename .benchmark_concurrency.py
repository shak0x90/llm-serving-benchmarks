import csv
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = "http://localhost:11434/api/generate"
MODEL = "qwen2.5:1.5b"
PROMPT = "Explain how operating system virtual memory paging works in detail."
CONCURRENCY_LEVELS = [1, 2, 4]


def send_request(req_id, concurrency):
    payload = json.dumps({
        "model": MODEL,
        "prompt": PROMPT,
        "stream": False,
        "options": {"num_predict": 64, "temperature": 0},
    }).encode("utf-8")
    req = urllib.request.Request(
        URL, data=payload, headers={"Content-Type": "application/json"}
    )

    t0 = time.perf_counter()
    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    wall_ms = (time.perf_counter() - t0) * 1000

    p_ms = data.get("prompt_eval_duration", 1) / 1e6
    g_tok = data.get("eval_count", 0)
    g_ms = data.get("eval_duration", 1) / 1e6

    return {
        "concurrency": concurrency,
        "req_id": req_id,
        "output_tokens": g_tok,
        "prefill_ms": round(p_ms, 1),
        "decode_ms": round(g_ms, 1),
        "decode_tok_sec": round(g_tok / (g_ms / 1000), 1),
        "wall_ms": round(wall_ms, 1),
        "wait_ms": round(wall_ms - p_ms - g_ms, 1),
    }


# Warmup so cold-start doesn't skew c=1
print("Warming up model...")
send_request(0, 0)
print("Warmup done.\n")

all_rows = []

for c in CONCURRENCY_LEVELS:
    print(f"--- Testing concurrency = {c} ---")
    with ThreadPoolExecutor(max_workers=c) as executor:
        futures = [executor.submit(send_request, i + 1, c) for i in range(c)]
        batch_rows = [f.result() for f in futures]

    # Sort by finish time (wall_ms) so queueing vs parallel is easy to see
    batch_rows.sort(key=lambda r: r["wall_ms"])
    for r in batch_rows:
        print(
            f"  User {r['req_id']}: wall={r['wall_ms']} ms | "
            f"decode={r['decode_ms']} ms ({r['decode_tok_sec']} tok/s)"
            f"decode={r['decode_ms']} ms ({r['decode_tok_sec']} tok/s)"
        )
    all_rows.extend(batch_rows)
    time.sleep(1)

output_file = "data/concurrency.csv"
with open(output_file, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=all_rows[0].keys())
    writer.writeheader()
    writer.writerows(all_rows)

print(f"\nSaved results to {output_file}")