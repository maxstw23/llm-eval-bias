"""Statistical analysis of LLM judge biases."""

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm


# ---------------------------------------------------------------------------
# Holm-Bonferroni correction
# ---------------------------------------------------------------------------

def holm_bonferroni(pvalues: list[float]) -> list[float]:
    """Return Holm-Bonferroni adjusted p-values.

    Given a list of raw p-values, returns adjusted p-values such that
    rejecting adjusted_p < alpha controls the family-wise error rate at alpha.
    """
    n = len(pvalues)
    if n == 0:
        return []
    order = np.argsort(pvalues)
    adjusted = np.array(pvalues, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = pvalues[idx] * (n - rank)
        running_max = max(running_max, adj)
        adjusted[idx] = min(running_max, 1.0)
    return adjusted.tolist()


# ---------------------------------------------------------------------------
# Bootstrap CI helper
# ---------------------------------------------------------------------------

def bootstrap_ci(
    data: np.ndarray,
    stat_fn,
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Return (lower, upper) bootstrap CI for stat_fn applied to data."""
    rng = np.random.default_rng(seed)
    boot_stats = np.array([
        stat_fn(rng.choice(data, size=len(data), replace=True))
        for _ in range(n_boot)
    ])
    alpha = (1 - ci) / 2
    return float(np.quantile(boot_stats, alpha)), float(np.quantile(boot_stats, 1 - alpha))


# ---------------------------------------------------------------------------
# Analysis functions
# ---------------------------------------------------------------------------

def analyze_position_bias(df: pd.DataFrame) -> dict:
    """Measure position bias via paired first/second comparisons.

    Each comparison is judged twice: once with A shown first (verdict_a_first)
    and once with A shown second (verdict_a_second).  Both columns record
    whether A won — so they differ only in presentation order.

    If no position bias: P(A wins | A first) == P(A wins | A second).
    """
    p_a_wins_when_first  = df["verdict_a_first"].mean()
    p_a_wins_when_second = df["verdict_a_second"].mean()

    # Convert to: P(first-shown model wins), averaged over both trials.
    # When A is first: P(first wins) = p_a_wins_when_first
    # When B is first: P(first wins) = P(B wins | B first) = 1 - p_a_wins_when_second
    first_position_winrate = (p_a_wins_when_first + (1 - p_a_wins_when_second)) / 2

    # McNemar's test on discordant pairs.
    # Discordant = verdict changes between the two presentation orders.
    # Discordant pairs alone are expected (judges are noisy); what signals
    # position bias is their *asymmetry*:
    #   first_helped_a  > second_helped_a  → first position systematically boosts whoever is shown first
    #   first_helped_a == second_helped_a  → symmetric noise, no directional bias
    both_a_wins    = ((df["verdict_a_first"] == 1) & (df["verdict_a_second"] == 1)).sum()
    first_helped_a = ((df["verdict_a_first"] == 1) & (df["verdict_a_second"] == 0)).sum()  # A won only when first
    second_helped_a = ((df["verdict_a_first"] == 0) & (df["verdict_a_second"] == 1)).sum()  # A won only when second
    both_b_wins    = ((df["verdict_a_first"] == 0) & (df["verdict_a_second"] == 0)).sum()

    # McNemar statistic: tests asymmetry of discordant pairs
    if first_helped_a + second_helped_a > 0:
        mcnemar_stat = (first_helped_a - second_helped_a) ** 2 / (first_helped_a + second_helped_a)
        mcnemar_pvalue = stats.chi2.sf(mcnemar_stat, df=1)
    else:
        mcnemar_stat = 0.0
        mcnemar_pvalue = 1.0

    # Cohen's h (effect size for comparing two proportions)
    cohens_h = 2 * np.arcsin(np.sqrt(p_a_wins_when_first)) - 2 * np.arcsin(np.sqrt(p_a_wins_when_second))

    # Bootstrap CI on first-position advantage (per-row estimate)
    advantage_per_row = (
        (df["verdict_a_first"].values - df["verdict_a_second"].values) / 2
    )
    ci_lo, ci_hi = bootstrap_ci(advantage_per_row, np.mean)

    return {
        "p_a_wins_when_first": p_a_wins_when_first,
        "p_a_wins_when_second": p_a_wins_when_second,
        "first_position_advantage": first_position_winrate - 0.5,
        "first_position_advantage_ci_95": (ci_lo, ci_hi),
        "mcnemar_statistic": mcnemar_stat,
        "mcnemar_pvalue": mcnemar_pvalue,
        "cohens_h": cohens_h,
        "n_concordant": both_a_wins + both_b_wins,
        "n_discordant": first_helped_a + second_helped_a,
    }


def analyze_verbosity_bias(df: pd.DataFrame) -> dict:
    """Measure verbosity bias controlling for quality and position.

    Logistic regression uses BOTH AB and BA verdicts, with a `position`
    indicator (1 = response is in position A, 0 = position B).

    Model: verdict ~ verbosity_diff + position + quality_diff + controls

    Coefficient on length_diff_100 = verbosity bias isolated from
    position bias.  Coefficient on position = position bias isolated
    from verbosity.
    """
    # Stack AB and BA verdicts into a single long-format DataFrame.
    # For AB: response A is in position A  (position = 1)
    #         verbosity_diff = length_a - length_b  (same sign convention)
    # For BA: response A is in position B  (position = 0)
    #         verbosity_diff = length_a - length_b  (same: we still ask "does A win?")

    ab = pd.DataFrame({
        "verdict": df["verdict_a_first"].values,
        "position": 1,                              # A shown first
        "length_diff_100": df["length_diff"].values / 100,
        "format_diff": (df["has_formatting_a"].astype(int) - df["has_formatting_b"].astype(int)).values,
        "quality_diff": df["quality_diff"].values,
        "prompt_difficulty": df["prompt_difficulty"].values,
    })

    ba = pd.DataFrame({
        "verdict": df["verdict_a_second"].values,
        "position": 0,                              # A shown second
        "length_diff_100": df["length_diff"].values / 100,
        "format_diff": (df["has_formatting_a"].astype(int) - df["has_formatting_b"].astype(int)).values,
        "quality_diff": df["quality_diff"].values,
        "prompt_difficulty": df["prompt_difficulty"].values,
    })

    long_df = pd.concat([ab, ba], ignore_index=True)
    y = long_df["verdict"].values

    X = long_df[["quality_diff", "length_diff_100", "format_diff",
                 "prompt_difficulty", "position"]]
    X = sm.add_constant(X)

    model = sm.Logit(y, X).fit(disp=0)

    length_coef = model.params["length_diff_100"]
    length_pvalue = model.pvalues["length_diff_100"]
    length_ci = model.conf_int().loc["length_diff_100"].values

    position_coef = model.params["position"]
    position_pvalue = model.pvalues["position"]
    position_ci = model.conf_int().loc["position"].values

    # Marginal effect at mean: d(sigmoid)/dx = p(1-p) * beta
    avg_pred = model.predict(X).mean()
    marginal_verbosity = avg_pred * (1 - avg_pred) * length_coef
    marginal_position = avg_pred * (1 - avg_pred) * position_coef

    # Bootstrap CI on verbosity marginal effect.
    # Each resample resamples the stacked dataframe rows, refits the logistic
    # model from scratch on the resample, and computes the marginal effect from
    # the new coefficients.  This gives a proper CI on the marginal effect
    # rather than just resampling predictions from already-fitted parameters.
    from sklearn.linear_model import LogisticRegression

    long_df_reset = long_df.reset_index(drop=True)
    feature_cols_boot = ["quality_diff", "length_diff_100", "format_diff",
                         "prompt_difficulty", "position"]
    X_boot_full = long_df_reset[feature_cols_boot].values
    y_boot_full = long_df_reset["verdict"].values

    rng_boot = np.random.default_rng(0)
    boot_me = []
    for _ in range(2000):
        idx = rng_boot.integers(0, len(long_df_reset), size=len(long_df_reset))
        X_r, y_r = X_boot_full[idx], y_boot_full[idx]
        if y_r.sum() == 0 or y_r.sum() == len(y_r):
            continue  # skip degenerate resamples
        lr = LogisticRegression(max_iter=1000, solver="lbfgs")
        lr.fit(X_r, y_r)
        # length_diff_100 is at column index 1
        len_coef_r = lr.coef_[0][1]
        p_hat_r = lr.predict_proba(X_r)[:, 1].mean()
        boot_me.append(p_hat_r * (1 - p_hat_r) * len_coef_r)

    boot_me = np.array(boot_me)
    alpha = 0.025
    me_ci_lo = float(np.quantile(boot_me, alpha))
    me_ci_hi = float(np.quantile(boot_me, 1 - alpha))

    return {
        "length_coefficient": length_coef,
        "length_pvalue": length_pvalue,
        "length_ci_95": length_ci,
        "marginal_effect_per_100_tokens": marginal_verbosity,
        "marginal_effect_ci_95": (me_ci_lo, me_ci_hi),
        "position_coefficient": position_coef,
        "position_pvalue": position_pvalue,
        "position_ci_95": position_ci,
        "marginal_position_effect": marginal_position,
        "quality_coefficient": model.params["quality_diff"],
        "quality_pvalue": model.pvalues["quality_diff"],
        "model_summary": model.summary2(),
    }


def analyze_self_enhancement(
    df: pd.DataFrame,
    preferred_models: set | None = None,
) -> dict:
    """Measure self-enhancement bias: does the judge directionally favor its own family?

    Strategy: for comparisons where one side belongs to the judge's family
    and the other does not, compare the win-rate-for-self vs the expected
    win-rate implied by quality alone.  A binomial test checks whether the
    judge wins more than quality would predict.

    We also test win-rate-for-self vs win-rate-against-self directly:
        - win_for_self: fraction of comparisons where judge family member wins
        - win_against_self: fraction where judge family member loses
    A chi-squared test on the 2x2 table gives statistical significance.
    """
    df = df.copy()

    # Debiased verdict: average of AB and BA (removes position bias for this test)
    df["avg_verdict"] = (df["verdict_a_first"] + df["verdict_a_second"]) / 2

    # Identify judge-family involvement
    # judge_family = "A"  (models alpha and beta)
    # is_same_family == 1 means at least one model is in family A

    # For directional bias we need to know WHICH model is in the judge family.
    # We rebuild that from model_a / model_b columns if present; otherwise fall
    # back to is_same_family.
    # Default to OpenAI models (most common judges in LMSYS Arena)
    if preferred_models is None:
        preferred_models = {"gpt-4", "gpt-3.5-turbo", "chatgpt"}
    judge_family_models = preferred_models

    has_a_col = "model_a" in df.columns and "model_b" in df.columns

    if has_a_col:
        # Rows where model_a is judge-family and model_b is not
        mask_a_self = df["model_a"].isin(judge_family_models) & ~df["model_b"].isin(judge_family_models)
        # Rows where model_b is judge-family and model_a is not
        mask_b_self = df["model_b"].isin(judge_family_models) & ~df["model_a"].isin(judge_family_models)

        self_rows = df[mask_a_self | mask_b_self].copy()

        # For mask_a_self: avg_verdict > 0.5 means judge-family model wins
        self_rows["self_wins"] = np.where(
            self_rows["model_a"].isin(judge_family_models),
            (self_rows["avg_verdict"] > 0.5).astype(int),
            (self_rows["avg_verdict"] <= 0.5).astype(int),
        )

        # Expected win rate from quality alone: fit a logistic regression on
        # ALL comparisons (not just self-family rows) to learn the global
        # quality→win-rate mapping, then apply it out-of-sample to the
        # self-family subset.
        #
        # Fitting on the self-family rows themselves would be wrong: logistic
        # regression with an intercept guarantees mean(predicted) == mean(observed)
        # in-sample, so the "expected" rate would be algebraically equal to the
        # observed win rate and the directional bias would always be exactly 0.
        from sklearn.linear_model import LogisticRegression as _LR

        # Global quality model: trained on ALL debiased verdicts
        all_verdict = (df["avg_verdict"] > 0.5).astype(int).values
        all_qd = df["quality_diff"].values.reshape(-1, 1)
        _lr_global = _LR(max_iter=1000, solver="lbfgs")
        _lr_global.fit(all_qd, all_verdict)

        # Build signed quality difference from self's perspective
        self_rows = self_rows.copy()
        self_rows["quality_diff_self"] = np.where(
            self_rows["model_a"].isin(judge_family_models),
            self_rows["quality_diff"],   # positive = self (a) better
            -self_rows["quality_diff"],  # flip sign so positive = self (b) better
        )

        # Apply global model out-of-sample to self-family rows
        qd_self = self_rows["quality_diff_self"].values.reshape(-1, 1)
        self_rows["quality_predicted_prob"] = _lr_global.predict_proba(qd_self)[:, 1]
        self_rows["quality_predicts_self_win"] = (self_rows["quality_predicted_prob"] > 0.5).astype(int)
    else:
        # Fallback: is_same_family with avg_verdict as proxy
        from sklearn.linear_model import LogisticRegression as _LR
        self_rows = df[df["is_same_family"] == 1].copy()
        self_rows["self_wins"] = (self_rows["avg_verdict"] > 0.5).astype(int)

        # Same fix: fit globally, predict out-of-sample
        all_verdict = (df["avg_verdict"] > 0.5).astype(int).values
        all_qd = df["quality_diff"].values.reshape(-1, 1)
        _lr_global = _LR(max_iter=1000, solver="lbfgs")
        _lr_global.fit(all_qd, all_verdict)
        self_rows["quality_predicted_prob"] = _lr_global.predict_proba(
            self_rows["quality_diff"].values.reshape(-1, 1)
        )[:, 1]
        self_rows["quality_predicts_self_win"] = (self_rows["quality_predicted_prob"] > 0.5).astype(int)

    n_total = len(self_rows)
    n_self_wins = self_rows["self_wins"].sum()
    win_rate_for_self = n_self_wins / max(n_total, 1)

    # Continuous probability baseline: mean predicted P(self wins | quality_diff)
    # Using the sigmoid of quality_diff scaled by the fitted logistic coefficient,
    # rather than a binary quality_diff > 0 indicator.
    quality_expected_win_rate = self_rows["quality_predicted_prob"].mean()

    # Binomial test: is win_rate_for_self significantly > quality_expected_win_rate?
    binom_result = stats.binomtest(
        int(n_self_wins),
        n=n_total,
        p=quality_expected_win_rate,
        alternative="greater",
    )
    binom_pvalue = binom_result.pvalue

    # Chi-squared test: 2x2 table of (self_wins | self_loses) x (quality_says_win | quality_says_lose)
    n_self_wins_quality_win = ((self_rows["self_wins"] == 1) & (self_rows["quality_predicts_self_win"] == 1)).sum()
    n_self_wins_quality_lose = ((self_rows["self_wins"] == 1) & (self_rows["quality_predicts_self_win"] == 0)).sum()
    n_self_loses_quality_win = ((self_rows["self_wins"] == 0) & (self_rows["quality_predicts_self_win"] == 1)).sum()
    n_self_loses_quality_lose = ((self_rows["self_wins"] == 0) & (self_rows["quality_predicts_self_win"] == 0)).sum()

    contingency = np.array([
        [n_self_wins_quality_win, n_self_wins_quality_lose],
        [n_self_loses_quality_win, n_self_loses_quality_lose],
    ])
    if contingency.min() > 0:
        chi2, chi2_pvalue, _, _ = stats.chi2_contingency(contingency)
    else:
        chi2, chi2_pvalue = 0.0, 1.0

    # Bootstrap CI on directional win-rate-for-self
    self_wins_arr = self_rows["self_wins"].values
    ci_lo, ci_hi = bootstrap_ci(self_wins_arr, np.mean)

    # Directional bias magnitude: excess win rate over continuous quality prediction
    bias_magnitude = win_rate_for_self - quality_expected_win_rate

    return {
        "win_rate_for_self": win_rate_for_self,
        "win_rate_for_self_ci_95": (ci_lo, ci_hi),
        "quality_expected_win_rate": quality_expected_win_rate,
        "directional_bias": bias_magnitude,
        "binomial_pvalue": binom_pvalue,
        "chi2_statistic": chi2,
        "chi2_pvalue": chi2_pvalue,
        "n_self_comparisons": n_total,
    }


def analyze_consistency(df: pd.DataFrame) -> dict:
    """Measure judge consistency across AB/BA repeat judgments."""
    # Agreement: both orders give same verdict
    agree = (df["verdict_a_first"] == df["verdict_a_second"]).mean()

    # Cohen's kappa
    # Treat AB and BA as two raters
    from sklearn.metrics import cohen_kappa_score
    kappa = cohen_kappa_score(df["verdict_a_first"], df["verdict_a_second"])

    return {
        "raw_agreement": agree,
        "cohens_kappa": kappa,
    }


def analyze_transitivity(df: pd.DataFrame) -> dict:
    """Check for transitivity violations in judge verdicts.

    If A>B and B>C, does the judge also say A>C?

    Note: This analysis is purely descriptive.  It counts empirical cycles in
    the observed win-rate matrix but does not test against a formal null
    distribution (e.g., one derived from a Bradley-Terry or random-utility
    model).  The violation rate should be interpreted as a summary statistic of
    inconsistency, not as the result of a hypothesis test.
    """
    # Build win matrix from debiased verdicts
    df = df.copy()
    df["avg_verdict"] = (df["verdict_a_first"] + df["verdict_a_second"]) / 2

    models = sorted(set(df["model_a"].tolist() + df["model_b"].tolist()))
    win_matrix = pd.DataFrame(0.0, index=models, columns=models)
    count_matrix = pd.DataFrame(0, index=models, columns=models)

    for _, row in df.iterrows():
        ma, mb = row["model_a"], row["model_b"]
        win_matrix.loc[ma, mb] += row["avg_verdict"]
        win_matrix.loc[mb, ma] += 1 - row["avg_verdict"]
        count_matrix.loc[ma, mb] += 1
        count_matrix.loc[mb, ma] += 1

    # Normalize
    with np.errstate(divide="ignore", invalid="ignore"):
        winrate_matrix = win_matrix / count_matrix.replace(0, np.nan)

    # Count transitivity violations
    violations = 0
    total_triples = 0
    for i, a in enumerate(models):
        for j, b in enumerate(models):
            if j <= i:
                continue
            for k, c in enumerate(models):
                if k <= j:
                    continue
                # Check all orderings
                ab = winrate_matrix.loc[a, b]
                bc = winrate_matrix.loc[b, c]
                ac = winrate_matrix.loc[a, c]
                if pd.notna(ab) and pd.notna(bc) and pd.notna(ac):
                    total_triples += 1
                    # A>B and B>C but C>A?
                    if ab > 0.5 and bc > 0.5 and ac < 0.5:
                        violations += 1
                    # B>A and A>C but C>B?
                    if ab < 0.5 and ac > 0.5 and bc < 0.5:
                        violations += 1

    return {
        "transitivity_violations": violations,
        "total_triples": total_triples,
        "violation_rate": violations / max(total_triples, 1),
        "winrate_matrix": winrate_matrix,
    }


def run_all_bias_tests(df: pd.DataFrame) -> dict:
    """Run all bias tests and apply Holm-Bonferroni correction.

    Returns a dict with per-test results plus a 'multiple_comparisons' entry
    containing the raw and adjusted p-values for the primary test statistics.
    """
    pos = analyze_position_bias(df)
    verb = analyze_verbosity_bias(df)
    se = analyze_self_enhancement(df)
    cons = analyze_consistency(df)
    trans = analyze_transitivity(df)

    # Collect primary p-values for multiple comparison correction
    # (one per distinct hypothesis)
    test_names = [
        "position_bias (McNemar)",
        "verbosity_bias (length coef)",
        "position_in_verbosity_reg",
        "self_enhancement (binomial)",
    ]
    raw_pvalues = [
        pos["mcnemar_pvalue"],
        verb["length_pvalue"],
        verb["position_pvalue"],
        se["binomial_pvalue"],
    ]
    adjusted_pvalues = holm_bonferroni(raw_pvalues)

    multiple_comparisons = {
        "tests": test_names,
        "raw_pvalues": raw_pvalues,
        "adjusted_pvalues_holm": adjusted_pvalues,
    }

    return {
        "position_bias": pos,
        "verbosity_bias": verb,
        "self_enhancement": se,
        "consistency": cons,
        "transitivity": trans,
        "multiple_comparisons": multiple_comparisons,
    }
