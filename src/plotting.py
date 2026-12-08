"""
src/plotting.py
===============
Generate relative error-reduction charts from benchmark results.
"""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RES_DIR = BASE_DIR / "results"


def plot_absa_improvement():
    df = pd.read_csv(RES_DIR / "shared_from_absa_benchmark.csv")
    tickers = ["AAPL", "HSBC", "PEP", "TM", "TCEHY"]
    tf = df[df["Model"] == "Transformer"].pivot(index="Ticker", columns="Sentiment", values="MSE")
    pct_t = [((tf.loc[t, "ABSA_VADER"] - tf.loc[t, "Baseline_VADER"]) / tf.loc[t, "Baseline_VADER"]) * 100.0 for t in tickers]
    pct_t.append(((tf["ABSA_VADER"].mean() - tf["Baseline_VADER"].mean()) / tf["Baseline_VADER"].mean()) * 100.0)

    models = ["Transformer", "LSTM", "XGBoost", "SVR", "Random Forest"]
    grp = df.groupby(["Model", "Sentiment"])[["MSE", "MAE"]].mean()
    pct_mse = [((grp.loc[(m, "ABSA_VADER"), "MSE"] - grp.loc[(m, "Baseline_VADER"), "MSE"]) / grp.loc[(m, "Baseline_VADER"), "MSE"]) * 100.0 for m in models]
    pct_mae = [((grp.loc[(m, "ABSA_VADER"), "MAE"] - grp.loc[(m, "Baseline_VADER"), "MAE"]) / grp.loc[(m, "Baseline_VADER"), "MAE"]) * 100.0 for m in models]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    bars1 = ax1.bar(tickers + ["Mean"], pct_t, color=["#2b7bba"] * 5 + ["#1b4f72"], width=0.55)
    ax1.axhline(0, color="black", linewidth=0.8)
    ax1.set_title("(a) Transformer MSE Change by Ticker (ABSA vs Baseline)", fontsize=10.5)
    ax1.set_ylabel("Relative MSE Change (%)", fontsize=9.5)
    ax1.set_ylim(min(pct_t) - 2.5, 1.5)
    ax1.grid(axis="y", alpha=0.25)
    for bar, val in zip(bars1, pct_t):
        ax1.text(bar.get_x() + bar.get_width() / 2, val - 0.35, f"{val:+.2f}%", ha="center", va="top", fontsize=8.5, fontweight="bold")

    x = np.arange(len(models))
    w = 0.35
    b_mse = ax2.bar(x - w / 2, pct_mse, width=w, label="MSE Change (%)", color="#2b7bba")
    b_mae = ax2.bar(x + w / 2, pct_mae, width=w, label="MAE Change (%)", color="#e67e22")
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, fontsize=9)
    ax2.set_title("(b) 5-Ticker Mean Error Change Across Models", fontsize=10.5)
    ax2.set_ylabel("Relative Error Change (%)", fontsize=9.5)
    ax2.set_ylim(min(min(pct_mse), min(pct_mae)) - 3.5, 4.5)
    ax2.legend(fontsize=8.5, loc="lower left")
    ax2.grid(axis="y", alpha=0.25)
    for bars in (b_mse, b_mae):
        for bar in bars:
            v = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, v + (-0.4 if v < 0 else 0.4), f"{v:+.2f}%", ha="center", va="top" if v < 0 else "bottom", fontsize=7.5)

    fig.suptitle("Relative Error Reduction of ABSA-VADER over Baseline VADER (Negative = Better)", fontsize=11.5, y=1.01)
    plt.tight_layout()
    out_path = RES_DIR / "fig_4_2_absa_improvement.png"
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {out_path}")
