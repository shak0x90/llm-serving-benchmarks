"""Concurrency benchmark figure: FIFO (NUM_PARALLEL=1) vs. parallel (NUM_PARALLEL=4).

Reads data/concurrency_p1_v2.csv and data/concurrency_p4_v2.csv.
"""
import pandas as pd
import matplotlib.pyplot as plt

# label: (csv, color, marker, linestyle, label offset in points: FIFO below, parallel above)
RUNS = {
    "FIFO (NUM_PARALLEL=1)": ("data/concurrency_p1_v2.csv", "#7f7f7f", "o", "--", -14),
    "Parallel (NUM_PARALLEL=4)": ("data/concurrency_p4_v2.csv", "#1f77b4", "s", "-", 8),
}


def summarize(path):
    df = pd.read_csv(path)
    g = df.groupby("concurrency")
    out = pd.DataFrame({
        "worst_wall_s": g["wall_ms"].max() / 1000,
        "throughput_tok_s": g["output_tokens"].sum() / (g["wall_ms"].max() / 1000),
        "prefill_ms": g["prefill_ms"].median(),
        "decode_tok_s": g["decode_tok_sec"].median(),
    })
    return out.reset_index()


plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), dpi=150)

panels = [
    ("worst_wall_s", "Worst-case latency (s)", "(a) Slowest user's wall time"),
    ("throughput_tok_s", "System throughput (tok/s)", "(b) System throughput"),
    ("prefill_ms", "Median prefill per request (ms)", "(c) Prefill contention"),
]

for label, (path, color, marker, ls, dy) in RUNS.items():
    s = summarize(path)
    for ax, (col, ylabel, title) in zip(axes, panels):
        ax.plot(s["concurrency"], s[col], color=color, marker=marker, linestyle=ls,
                linewidth=2, label=label)
        for x, y in zip(s["concurrency"], s[col]):
            ax.annotate(f"{y:.1f}" if y < 100 else f"{y:.0f}", (x, y),
                        textcoords="offset points", xytext=(0, dy), ha="center",
                        fontsize=8, color=color)

for ax, (col, ylabel, title) in zip(axes, panels):
    ax.set_xticks([1, 2, 4])
    ax.set_xlabel("Concurrent requests (c)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_ylim(bottom=0)  # honest axes: start at zero
    ax.margins(y=0.2)
    ax.grid(True, linestyle=":", alpha=0.5)

axes[0].legend(frameon=False, loc="upper left")
fig.suptitle("qwen2.5:1.5b on CPU (Ollama), 64 output tokens, n=1 per setting",
             fontsize=11, fontweight="bold")
fig.tight_layout()
plt.savefig("concurrency_benchmark.png", dpi=300, bbox_inches="tight")
print("Saved chart to concurrency_benchmark.png")
