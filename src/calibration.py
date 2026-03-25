"""Bias mitigation and calibration methods for LLM evaluation."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit


def position_debias(df: pd.DataFrame) -> pd.Series:
    """Average AB and BA verdicts to remove position bias.

    Returns debiased probability that A is better.
    """
    return (df["verdict_a_first"] + df["verdict_a_second"]) / 2


def length_controlled_eval(df: pd.DataFrame) -> pd.Series:
    """Residualize judge verdicts on length_diff via proper regression adjustment.

    Fits a logistic regression of verdict on length_diff plus available
    covariates (quality_diff, format_diff, prompt_difficulty when present).
    Returns the residualized verdict: observed - predicted from length alone,
    re-centered at 0.5 so it can be interpreted as a win probability after
    removing the length effect.

    Using regression residuals rather than ad hoc rescaling ensures the
    adjustment is calibrated to the actual relationship in the data.
    """
    import statsmodels.api as sm

    # Stack AB and BA to get more data and avoid choosing an order arbitrarily
    ab = pd.DataFrame({
        "verdict": df["verdict_a_first"].values,
        "length_diff_100": df["length_diff"].values / 100,
        "position": 1,
    }, index=df.index)

    ba = pd.DataFrame({
        "verdict": df["verdict_a_second"].values,
        "length_diff_100": df["length_diff"].values / 100,
        "position": 0,
    }, index=df.index)

    # Include quality and format controls when available
    for col, ab_col, ba_col in [
        ("quality_diff", "quality_diff", "quality_diff"),
        ("format_diff", "has_formatting_a", "has_formatting_b"),
        ("prompt_difficulty", "prompt_difficulty", "prompt_difficulty"),
    ]:
        if "quality_diff" in df.columns and col == "quality_diff":
            ab[col] = df["quality_diff"].values
            ba[col] = df["quality_diff"].values
        elif col == "format_diff" and "has_formatting_a" in df.columns:
            fmt_diff = (df["has_formatting_a"].astype(int) - df["has_formatting_b"].astype(int)).values
            ab[col] = fmt_diff
            ba[col] = fmt_diff
        elif col == "prompt_difficulty" and "prompt_difficulty" in df.columns:
            ab[col] = df["prompt_difficulty"].values
            ba[col] = df["prompt_difficulty"].values

    long_df = pd.concat([ab, ba], ignore_index=True)

    feature_cols = [c for c in ["length_diff_100", "quality_diff",
                                 "format_diff", "prompt_difficulty", "position"]
                    if c in long_df.columns]

    y = long_df["verdict"].values
    X_full = sm.add_constant(long_df[feature_cols])

    # Fit full model
    full_model = sm.Logit(y, X_full).fit(disp=0)

    # Fit length-only model (plus intercept) to get length-explained component
    X_length_only = sm.add_constant(long_df[["length_diff_100"]])
    length_model = sm.Logit(y, X_length_only).fit(disp=0)

    # Residualized verdict = full predicted prob - length-only predicted prob + 0.5
    # This removes the variation in verdict attributable to length while
    # preserving all other signal.
    full_pred = full_model.predict(X_full)
    length_pred = length_model.predict(X_length_only)
    residualized = full_pred - length_pred + 0.5

    # Return AB-order residualized verdicts (first half of the stacked data).
    # Clamp to [0, 1]: the residual construction can in principle push values
    # outside this range when the length-only and full predictions differ
    # substantially near the extremes.
    n = len(df)
    result = np.clip(residualized[:n], 0, 1)
    return pd.Series(result, index=df.index)


def ensemble_judges(df: pd.DataFrame, seed: int = 42) -> pd.Series:
    """Simulate 3 judge personas and aggregate via majority vote.

    Each ensemble member has a distinct *systematic* bias profile rather
    than just varying noise levels:

      Member 0 — position-biased judge: strong first-position preference,
                 low verbosity sensitivity.
      Member 1 — verbosity-biased judge: neutral on position,
                 high verbosity sensitivity.
      Member 2 — balanced judge: slight reverse-position preference
                 (anchoring on the second response), moderate verbosity.

    Using heterogeneous systematic biases means the ensemble actually
    covers different error modes.  Majority voting then cancels out
    idiosyncratic directional errors that any single member would make.
    """
    rng = np.random.default_rng(seed)

    # Systematic bias profiles: (position_bias, verbosity_coef, noise_scale)
    # position_bias  > 0  → favors whichever response is shown first
    # verbosity_coef > 0  → longer responses win more often
    # noise_scale        → irreducible judge noise
    profiles = [
        (0.60,  0.0005, 0.25),   # member 0: strong position bias, low verbosity
        (0.00,  0.0025, 0.25),   # member 1: neutral position, strong verbosity
        (-0.30, 0.0012, 0.20),   # member 2: slight recency bias, moderate verbosity
    ]

    quality_diff = df["quality_diff"].values
    length_diff = df["length_diff"].values

    results = []
    for pos_bias, verb_coef, noise_scale in profiles:
        noise = rng.normal(0, noise_scale, len(df))
        # AB order: A shown first → position_bias favors A
        logit_ab = 0.5 * quality_diff + pos_bias + verb_coef * length_diff + noise
        # BA order: B shown first → position_bias disfavors A (sign flip)
        logit_ba = 0.5 * quality_diff - pos_bias + verb_coef * length_diff + rng.normal(0, noise_scale, len(df))

        # Debiased verdict for this member: average across orders
        verdict_ab = (expit(logit_ab) > 0.5).astype(int)
        verdict_ba = (expit(logit_ba) > 0.5).astype(int)
        member_verdict = ((verdict_ab + verdict_ba) / 2 > 0.5).astype(int)
        results.append(member_verdict)

    # Majority vote across the 3 members
    votes = np.array(results)
    majority = (votes.sum(axis=0) >= 2).astype(float)
    return pd.Series(majority, index=df.index)


def fit_bradley_terry(df: pd.DataFrame) -> pd.DataFrame:
    """Fit Bradley-Terry model to pairwise comparisons.

    Recovers latent quality scores from win/loss data.

    Returns DataFrame with model names and estimated scores.
    """
    # Use position-debiased verdicts
    df = df.copy()
    df["debiased"] = (df["verdict_a_first"] + df["verdict_a_second"]) / 2

    models = sorted(set(df["model_a"].tolist() + df["model_b"].tolist()))
    model_idx = {m: i for i, m in enumerate(models)}
    n_models = len(models)

    # Aggregate wins
    wins = np.zeros((n_models, n_models))
    for _, row in df.iterrows():
        i = model_idx[row["model_a"]]
        j = model_idx[row["model_b"]]
        wins[i, j] += row["debiased"]
        wins[j, i] += 1 - row["debiased"]

    # MLE via L-BFGS
    def neg_log_likelihood(params):
        ll = 0
        for i in range(n_models):
            for j in range(i + 1, n_models):
                if wins[i, j] + wins[j, i] == 0:
                    continue
                p_ij = expit(params[i] - params[j])
                ll += wins[i, j] * np.log(p_ij + 1e-10) + wins[j, i] * np.log(1 - p_ij + 1e-10)
        return -ll

    x0 = np.zeros(n_models)
    result = minimize(neg_log_likelihood, x0, method="L-BFGS-B")
    scores = result.x

    # Normalize: set mean to 0
    scores -= scores.mean()

    return pd.DataFrame({
        "model": models,
        "bt_score": scores,
    }).sort_values("bt_score", ascending=False).reset_index(drop=True)


def evaluate_ranking(
    bt_scores: pd.DataFrame,
    df: pd.DataFrame,
) -> dict:
    """Compare BT ranking to ground truth quality ranking.

    Returns Kendall's tau and Spearman correlation.
    """
    from scipy.stats import kendalltau, spearmanr

    # Ground truth: average quality per model
    quality_a = df.groupby("model_a")["quality_a"].mean()
    quality_b = df.groupby("model_b")["quality_b"].mean()
    true_quality = pd.concat([quality_a, quality_b]).groupby(level=0).mean()

    # Align
    models = bt_scores["model"].tolist()
    true_scores = [true_quality.get(m, 0) for m in models]
    bt = bt_scores["bt_score"].tolist()

    tau, tau_p = kendalltau(true_scores, bt)
    rho, rho_p = spearmanr(true_scores, bt)

    return {
        "kendall_tau": tau,
        "kendall_pvalue": tau_p,
        "spearman_rho": rho,
        "spearman_pvalue": rho_p,
    }
