import pandas as pd
import matplotlib.pyplot as plt

# --- 1. Load & aggregate your exact CSV ---
CSV_FILE = "data/concurrency_p4.csv"
df = pd.read_csv(CSV_FILE)

summary = (
    df.groupby("concurrency")[["prefill_ms", "decode_tok_sec"]]
    .mean()
    .reset_index()
)

# --- 2. Publication-style dual-axis plot ---
plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
})

fig, ax1 = plt.subplots(figsize=(7, 4.5), dpi=300)

# Left Y-axis: Mean Prefill Latency (ms)
color_prefill = "#1f77b4"
ax1.set_xlabel("Concurrency Level (c)", fontweight="bold")
ax1.set_ylabel("Mean Prefill Latency (ms)", color=color_prefill, fontweight="bold")
line1 = ax1.plot(
    summary["concurrency"],
    summary["prefill_ms"],
    color=color_prefill,
    marker="o",
    linewidth=2.2,
    label="Mean Prefill (ms)",
)
ax1.tick_params(axis="y", labelcolor=color_prefill)
ax1.set_xticks(summary["concurrency"])
ax1.grid(True, linestyle="--", alpha=0.4)

# Right Y-axis: Mean Decode Throughput (tok/s)
ax2 = ax1.twinx()
color_tput = "#d62728"
ax2.set_ylabel("Mean Decode Throughput (tok/s)", color=color_tput, fontweight="bold")
line2 = ax2.plot(
    summary["concurrency"],
    summary["decode_tok_sec"],
    color=color_tput,
    marker="s",
    linestyle="--",
    linewidth=2.2,
    label="Decode Speed (tok/s)",
)
ax2.tick_params(axis="y", labelcolor=color_tput)


# Combined legend & title
lines = line1 + line2
labels = [l.get_label() for l in lines]
ax1.legend(lines, labels, loc="upper center", frameon=True)

plt.title("LLM Serving Performance vs. Concurrency (OLLAMA_NUM_PARALLEL=4)", fontweight="bold", pad=12)
fig.tight_layout()

# --- 3. Save high-res image ---
plt.savefig("concurrency_benchmark.png", dpi=300, bbox_inches="tight")
print("Saved chart to concurrency_benchmark.png")