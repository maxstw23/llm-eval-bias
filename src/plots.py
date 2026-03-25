"""Visualization helpers for LLM evaluation bias analysis."""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd


def plot_position_bias(p_a_wins_when_first: float, p_a_wins_when_second: float):
    """Bar chart of A's win rate by presentation order.

    Both values measure the same thing (did A win?) but under different
    presentation orders.  A gap between the bars signals position bias.
    """
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(["A shown first", "A shown second"],
                  [p_a_wins_when_first, p_a_wins_when_second],
                  color=["#4C72B0", "#DD8452"])
    ax.axhline(0.5, color="gray", linestyle="--", alpha=0.5, label="No bias baseline")
    ax.set_ylabel("P(A wins)")
    ax.set_title("Position Bias: Does Presentation Order Change Who Wins?")
    ax.set_ylim(0.3, 0.7)
    ax.legend()

    for bar, val in zip(bars, [p_a_wins_when_first, p_a_wins_when_second]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", fontsize=12)
    plt.tight_layout()
    return fig


def plot_verbosity_effect(df: pd.DataFrame):
    """Scatter plot of length difference vs win rate."""
    df = df.copy()
    df["length_diff_bin"] = pd.qcut(df["length_diff"], 10, duplicates="drop")
    agg = df.groupby("length_diff_bin").agg(
        avg_length_diff=("length_diff", "mean"),
        winrate=("verdict_a_first", "mean"),
        n=("verdict_a_first", "count"),
    ).reset_index()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(agg["avg_length_diff"], agg["winrate"], s=agg["n"]*2, alpha=0.7)
    z = np.polyfit(agg["avg_length_diff"], agg["winrate"], 1)
    x_line = np.linspace(agg["avg_length_diff"].min(), agg["avg_length_diff"].max(), 100)
    ax.plot(x_line, np.polyval(z, x_line), "r--", alpha=0.7)
    ax.axhline(0.5, color="gray", linestyle=":", alpha=0.5)
    ax.set_xlabel("Length Difference (A - B, tokens)")
    ax.set_ylabel("P(A wins)")
    ax.set_title("Verbosity Bias: Longer Responses Win More Often")
    plt.tight_layout()
    return fig


def plot_winrate_matrix(winrate_matrix: pd.DataFrame):
    """Heatmap of pairwise win rates."""
    n = len(winrate_matrix)
    cell_size = 1.5  # inches per cell
    fig, ax = plt.subplots(figsize=(n * cell_size + 2, n * cell_size + 1))
    sns.heatmap(winrate_matrix, annot=True, fmt=".2f", cmap="RdYlGn",
                center=0.5, vmin=0.3, vmax=0.7, ax=ax,
                annot_kws={"size": 12})
    ax.set_title("Pairwise Win Rate Matrix (debiased)", fontsize=14)
    plt.tight_layout()
    return fig


def plot_bt_vs_truth(bt_scores: pd.DataFrame, df: pd.DataFrame):
    """Scatter plot of BT scores vs ground truth quality."""
    quality_a = df.groupby("model_a")["quality_a"].mean()
    quality_b = df.groupby("model_b")["quality_b"].mean()
    true_quality = pd.concat([quality_a, quality_b]).groupby(level=0).mean()

    fig, ax = plt.subplots(figsize=(7, 6))
    for _, row in bt_scores.iterrows():
        tq = true_quality.get(row["model"], 0)
        ax.scatter(tq, row["bt_score"], s=100, zorder=5)
        ax.annotate(row["model"].replace("model_", ""), (tq, row["bt_score"]),
                    textcoords="offset points", xytext=(8, 5), fontsize=10)

    ax.set_xlabel("Ground Truth Quality")
    ax.set_ylabel("Bradley-Terry Score")
    ax.set_title("Recovered Rankings vs Ground Truth")

    # Add correlation line
    models = bt_scores["model"].tolist()
    xs = [true_quality.get(m, 0) for m in models]
    ys = bt_scores["bt_score"].tolist()
    z = np.polyfit(xs, ys, 1)
    x_line = np.linspace(min(xs), max(xs), 50)
    ax.plot(x_line, np.polyval(z, x_line), "r--", alpha=0.5)
    plt.tight_layout()
    return fig


def plot_calibration_comparison(results: dict):
    """Bar chart comparing bias magnitude before/after mitigation."""
    fig, ax = plt.subplots(figsize=(10, 5))
    methods = list(results.keys())
    values = list(results.values())

    colors = ["#C44E52" if v > 0.02 else "#55A868" for v in values]
    bars = ax.bar(methods, values, color=colors)
    ax.axhline(0, color="gray", linestyle="-", alpha=0.3)
    ax.set_ylabel("Position Bias (first-shown advantage)")
    ax.set_title("Position Bias Before and After Mitigation")
    plt.xticks(rotation=15)
    plt.tight_layout()
    return fig
