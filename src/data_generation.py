"""Simulate realistic LLM evaluation data with known biases."""

import numpy as np
import pandas as pd


def generate_eval_data(
    n_prompts: int = 100,
    n_models: int = 5,
    responses_per_model: int = 100,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate pairwise LLM evaluation data with realistic biases.

    Each comparison is judged twice (AB and BA order) for consistency.

    Returns DataFrame with columns:
        comparison_id, prompt_id, model_a, model_b,
        quality_a, quality_b, quality_diff,
        length_a, length_b, length_diff,
        has_formatting_a, has_formatting_b,
        verdict_a_first  (1 = A wins when A is shown first),
        verdict_a_second (1 = A wins when A is shown second),
        prompt_difficulty, is_same_family
    """
    rng = np.random.default_rng(seed)

    model_names = ["model_alpha", "model_beta", "model_gamma", "model_delta", "model_epsilon"]
    # True quality hierarchy: alpha > beta > gamma > delta > epsilon
    model_quality_mean = {"model_alpha": 8.0, "model_beta": 7.0, "model_gamma": 6.0,
                          "model_delta": 5.0, "model_epsilon": 4.0}
    model_quality_std = 1.5  # Overlap between adjacent models

    # Model families (for self-enhancement bias)
    model_family = {"model_alpha": "A", "model_beta": "A", "model_gamma": "B",
                    "model_delta": "B", "model_epsilon": "C"}

    # Judge model is from family A
    judge_family = "A"

    # Generate prompt difficulties
    prompt_difficulty = rng.uniform(0.3, 1.0, n_prompts)

    # Generate all pairwise comparisons
    records = []
    comp_id = 0

    for prompt_id in range(n_prompts):
        diff = prompt_difficulty[prompt_id]

        # Generate quality scores for each model on this prompt
        model_scores = {}
        model_lengths = {}
        model_formatting = {}

        for model in model_names:
            base_q = model_quality_mean[model]
            # Quality varies by prompt difficulty (harder prompts → more variance)
            q = base_q + rng.normal(0, model_quality_std * diff)
            model_scores[model] = q

            # Response length: weakly correlated with quality + model tendency
            base_len = 200 + 50 * (model_quality_mean[model] - 4) + rng.normal(0, 80)
            model_lengths[model] = max(50, int(base_len))

            # Formatting: better models more likely to use formatting
            fmt_prob = 0.3 + 0.1 * (model_quality_mean[model] - 4)
            model_formatting[model] = int(rng.random() < fmt_prob)

        # Create pairwise comparisons (sample pairs, not all)
        models = list(model_names)
        n_pairs_per_prompt = min(5, len(models) * (len(models) - 1) // 2)
        pair_indices = rng.choice(
            len(models) * (len(models) - 1) // 2, n_pairs_per_prompt, replace=False
        )

        all_pairs = [(models[i], models[j]) for i in range(len(models)) for j in range(i+1, len(models))]

        for idx in pair_indices:
            if idx >= len(all_pairs):
                continue
            m_a, m_b = all_pairs[idx]

            q_a = model_scores[m_a]
            q_b = model_scores[m_b]
            len_a = model_lengths[m_a]
            len_b = model_lengths[m_b]
            fmt_a = model_formatting[m_a]
            fmt_b = model_formatting[m_b]

            is_same_fam = int(model_family[m_a] == judge_family or model_family[m_b] == judge_family)

            # --- Judge verdict with biases ---
            # Base: quality difference drives verdict
            quality_diff = q_a - q_b

            # AB order: A shown first
            logit_ab = _judge_logit(
                quality_diff, len_a - len_b, fmt_a - fmt_b,
                position_bias=0.35,  # first-shown advantage
                self_enhance_a=(model_family[m_a] == judge_family),
                self_enhance_b=(model_family[m_b] == judge_family),
                rng=rng,
            )
            verdict_a_first = int(rng.random() < _sigmoid(logit_ab))  # 1 = A wins when shown first

            # BA order: B shown first (position bias now favors B, hurts A)
            logit_ba = _judge_logit(
                quality_diff, len_a - len_b, fmt_a - fmt_b,
                position_bias=-0.35,  # now B is first
                self_enhance_a=(model_family[m_a] == judge_family),
                self_enhance_b=(model_family[m_b] == judge_family),
                rng=rng,
            )
            verdict_a_second = int(rng.random() < _sigmoid(logit_ba))  # 1 = A wins when shown second

            records.append({
                "comparison_id": comp_id,
                "prompt_id": prompt_id,
                "prompt_difficulty": diff,
                "model_a": m_a,
                "model_b": m_b,
                "quality_a": q_a,
                "quality_b": q_b,
                "quality_diff": quality_diff,
                "length_a": len_a,
                "length_b": len_b,
                "length_diff": len_a - len_b,
                "has_formatting_a": fmt_a,
                "has_formatting_b": fmt_b,
                "is_same_family": is_same_fam,
                "verdict_a_first": verdict_a_first,
                "verdict_a_second": verdict_a_second,
            })
            comp_id += 1

    return pd.DataFrame(records)


def _judge_logit(
    quality_diff: float,
    length_diff: float,
    format_diff: float,
    position_bias: float,
    self_enhance_a: bool,
    self_enhance_b: bool,
    rng: np.random.Generator,
) -> float:
    """Compute judge logit for P(A wins) with biases."""
    logit = 0.0

    # Quality signal (dominant factor)
    logit += 0.5 * quality_diff

    # Position bias
    logit += position_bias

    # Verbosity bias: +0.12 per 100-token advantage
    logit += 0.0012 * length_diff

    # Style/formatting bias
    logit += 0.2 * format_diff

    # Self-enhancement bias
    if self_enhance_a:
        logit += 0.2
    if self_enhance_b:
        logit -= 0.2

    # Judge noise
    logit += rng.normal(0, 0.3)

    return logit


def _sigmoid(x: float) -> float:
    return 1 / (1 + np.exp(-np.clip(x, -10, 10)))


if __name__ == "__main__":
    df = generate_eval_data()
    print(f"Generated {len(df)} comparisons")
    print(f"P(A wins | A shown first):  {df['verdict_a_first'].mean():.3f}")
    print(f"P(A wins | A shown second): {df['verdict_a_second'].mean():.3f}")
