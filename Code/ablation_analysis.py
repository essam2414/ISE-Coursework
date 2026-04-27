"""Compute paired stats and generate ablation plot."""
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("../results/ablation_tensorflow.csv")
configs = ["C1_full", "C2_no_lemma", "C3_no_balanced",
           "C4_unigrams_only", "C5_vocab_1000"]
labels = {
    "C1_full": "C1: full",
    "C2_no_lemma": "C2: −lemma",
    "C3_no_balanced": "C3: −balanced",
    "C4_unigrams_only": "C4: unigrams",
    "C5_vocab_1000": "C5: vocab=1k",
}
metrics = ["Precision", "Recall", "F1", "AUC"]

# Paired stats vs C1
c1 = df[df.config == "C1_full"].sort_values("run")
import sys
sys.stdout.reconfigure(encoding="utf-8")
print(f'{"Variant":<18} {"Metric":<10} {"Delta vs C1":>11} '
      f'{"p-value":>10} {"sig?":>6}')
print("-" * 60)
rows = []
for cfg in configs[1:]:
    sub = df[df.config == cfg].sort_values("run")
    for m in metrics:
        a, b = c1[m].values, sub[m].values
        # Wilcoxon (paired non-parametric is safe default)
        diff = b - a
        if np.allclose(diff, 0):
            pval = 1.0
        else:
            _, pval = stats.wilcoxon(b, a)
        delta = b.mean() - a.mean()
        sig = "*" if pval < 0.05 else ""
        rows.append({"config": cfg, "metric": m, "delta": delta,
                     "pval": pval, "sig": sig})
        print(f"{cfg:<18} {m:<10} {delta:>+9.4f} {pval:>10.2e} {sig:>6}")

pd.DataFrame(rows).to_csv("../results/ablation_stats.csv", index=False)

# Plot: 4 metrics x 5 configs
sns.set_theme(style="whitegrid")
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]

df["label"] = df["config"].map(labels)
order = [labels[c] for c in configs]
fig, axes = plt.subplots(1, 4, figsize=(18, 4.5), sharey=False)
fig.suptitle("Ablation on TensorFlow (30 runs per configuration)",
             fontsize=15, fontweight="bold", y=1.04)
palette = ["#2ECC71", "#87CEFA", "#F39C12", "#9B59B6", "#E74C3C"]
for ax, m in zip(axes, metrics):
    sns.boxplot(data=df, x="label", y=m, order=order,
                palette=palette, ax=ax, width=0.55)
    ax.set_title(m, fontsize=13, fontweight="bold")
    ax.set_xlabel("")
    ax.tick_params(axis="x", labelrotation=20, labelsize=9)
    ax.set_ylabel(m if m == "Precision" else "")
plt.tight_layout()
plt.savefig("../results/figure3_ablation.png", dpi=300, bbox_inches="tight")
print("Saved ../results/figure3_ablation.png")
