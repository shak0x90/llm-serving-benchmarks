import csv
import time
import urllib.request
import json
from datetime import datetime

URL = "http://127.0.0.1:11434/api/generate"
MODEL = "qwen2.5:1.5b"

PROMPTS = {
    "short_prompt": "Explain KV cache in 3 short sentences.",
    "medium_prompt": ("Explain how operating system virtual memory paging works and how it prevents fragmentation. " * 15),
    "long_prompt": ("In distributed LLM serving systems, memory bandwidth and KV-cache capacity limit batch sizes. " * 60),
}

print("warming up the model...")
warmup_payload = json.dumps({
    "model": MODEL,
      "prompt": "Hi",
        "stream": False,
        "options": {"num_predict":1}
        }).encode("utf-8")


warmup_req = urllib.request.Request(URL, data=warmup_payload, headers={"Content-Type": "application/json"})
with urllib.request.urlopen(warmup_req) as resp:
    resp.read()

print("done warming up the model. running benchmarks...")

rows = []
for name, prompt in PROMPTS.items():
# 2. UPDATED: Fixed output length (128 tokens) & deterministic sampling (temperature 0)
    payload = json.dumps({
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"num_predict": 128, "temperature": 0}
    }).encode("utf-8")    
    req = urllib.request.Request(URL, data=payload, headers={"Content-Type": "application/json"})
    
    t0 = time.perf_counter()
    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    wall_ms = (time.perf_counter() - t0) * 1000

    p_tok = data.get("prompt_eval_count", 0)
    load_ms = data.get("load_duration", 0) / 1e6
    p_ms = data.get("prompt_eval_duration", 1) / 1e6
    g_tok = data.get("eval_count", 0)
    g_ms = data.get("eval_duration", 1) / 1e6
    total_ms = data.get("total_duration", 0) / 1e6

    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "workload": name,
        "prompt_tokens": p_tok,
        "prefill_ms": round(p_ms, 2),
        "prefill_tok_sec": round(p_tok / (p_ms / 1000), 1),
        "output_tokens": g_tok,
        "decode_ms": round(g_ms, 2),
        "decode_tok_sec": round(g_tok / (g_ms / 1000), 1),
        "load_ms": round(load_ms, 2),
        "total_ms": round(total_ms, 2),
        "wall_ms": round(wall_ms, 2),
        "overhead_ms": round(wall_ms - total_ms, 2),
    }
    rows.append(row)
    print(row)

# 3. UPDATED: Save to a new CSV so Day 1's baseline.csv stays intact
output_file = "data/baseline_controlled_v2.csv"
with open(output_file, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print(f"\nSaved results to {output_file}")