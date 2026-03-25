"""Evaluation metrics for judge quality."""

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, accuracy_score


def ground_truth_agreement(df: pd.DataFrame, verdict_col: str = "verdict_a_first") -> dict:
    """Compute agreement between judge verdict and ground truth."""
    ground_truth = (df["quality_diff"] > 0).astype(int)
    verdicts = df[verdict_col]

    if verdicts.dtype == float:
        verdicts = (verdicts > 0.5).astype(int)

    acc = accuracy_score(ground_truth, verdicts)
    kappa = cohen_kappa_score(ground_truth, verdicts)

    return {"accuracy": acc, "cohens_kappa": kappa}


def separability_analysis(df: pd.DataFrame, quality_bins: int = 5) -> pd.DataFrame:
    """Can the judge distinguish models with different quality gaps?

    Bin comparisons by |quality_diff| and measure accuracy in each bin.
    """
    df = df.copy()
    df["ground_truth"] = (df["quality_diff"] > 0).astype(int)
    df["debiased_verdict"] = ((df["verdict_a_first"] + df["verdict_a_second"]) / 2 > 0.5).astype(int)
    df["abs_quality_diff"] = df["quality_diff"].abs()

    df["quality_bin"] = pd.qcut(df["abs_quality_diff"], quality_bins, labels=False, duplicates="drop")

    result = df.groupby("quality_bin").agg(
        avg_quality_gap=("abs_quality_diff", "mean"),
        accuracy=("ground_truth", lambda x: accuracy_score(
            x, df.loc[x.index, "debiased_verdict"]
        )),
        n_comparisons=("comparison_id", "count"),
    ).reset_index()

    return result
