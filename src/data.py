"""Load and prepare LMSYS Chatbot Arena dataset for LLM evaluation bias analysis.

Source: agie-ai/lmsys-chatbot_arena_conversations on Hugging Face
        (mirror of https://lmsys.org/blog/2023-05-03-arena/)

33,000 real human pairwise preference judgments across 30+ LLMs.
Each row: a question shown to two models; a human (anonymous) chose the winner.
model_a is always shown in the LEFT/FIRST position — enabling position-bias measurement.
"""

from pathlib import Path
import re

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = (
    PROJECT_ROOT / "data" / "raw" / "data"
    / "train-00000-of-00001-f4a410a7274a9509.parquet"
)

# Model family mapping for "family-preference" bias analysis
# (replaces self-enhancement in the original LLM-judge framing)
MODEL_FAMILY = {
    "gpt-4":           "openai",
    "gpt-3.5-turbo":   "openai",
    "chatgpt":         "openai",
    "claude-v1":       "anthropic",
    "claude-2":        "anthropic",
    "claude-instant-v1": "anthropic",
    "palm-2":          "google",
    "bard":            "google",
    "vicuna-13b":      "meta",
    "vicuna-7b":       "meta",
    "llama-13b":       "meta",
    "alpaca-13b":      "meta",
    "koala-13b":       "meta",
    "oasst-pythia-12b": "open_source",
    "RWKV-4-Raven-14B": "open_source",
    "chatglm-6b":      "open_source",
    "stablelm-tuned-alpha-7b": "open_source",
}
JUDGE_FAMILY = "openai"  # GPT-4/ChatGPT models are the most-used judges


def _get_assistant_response(conv) -> str:
    """Extract the last assistant turn from a conversation array."""
    turns = list(conv) if not isinstance(conv, list) else conv
    for turn in reversed(turns):
        if isinstance(turn, dict) and turn.get("role") == "assistant":
            return turn.get("content", "")
    return ""


def _get_user_prompt(conv) -> str:
    """Extract the first user turn as prompt text."""
    turns = list(conv) if not isinstance(conv, list) else conv
    for turn in turns:
        if isinstance(turn, dict) and turn.get("role") == "user":
            return turn.get("content", "")
    return ""


def _has_formatting(text: str) -> int:
    """1 if response uses markdown formatting (bullets, headers, code blocks)."""
    patterns = [
        r"^#{1,3} ",        # headers
        r"^\s*[-*] ",       # bullet points
        r"```",             # code blocks
        r"^\d+\. ",         # numbered lists
    ]
    for pat in patterns:
        if re.search(pat, text, re.MULTILINE):
            return 1
    return 0


def _estimate_quality(df_raw: pd.DataFrame) -> dict[str, float]:
    """Estimate model quality via win rate (simple Elo proxy).

    Returns dict: model_name → quality score (centred at 0).
    """
    wins: dict[str, float] = {}
    appearances: dict[str, int] = {}
    for _, row in df_raw.iterrows():
        w = row["winner"]
        a, b = row["model_a"], row["model_b"]
        for m in [a, b]:
            appearances[m] = appearances.get(m, 0) + 1
        if w == "model_a":
            wins[a] = wins.get(a, 0) + 1.0
            wins[b] = wins.get(b, 0) + 0.0
        elif w == "model_b":
            wins[b] = wins.get(b, 0) + 1.0
            wins[a] = wins.get(a, 0) + 0.0
        elif w in ("tie", "tie (bothbad)"):
            wins[a] = wins.get(a, 0) + 0.5
            wins[b] = wins.get(b, 0) + 0.5

    quality = {
        m: wins.get(m, 0) / max(appearances.get(m, 1), 1)
        for m in appearances
    }
    mean_q = sum(quality.values()) / max(len(quality), 1)
    return {m: v - mean_q for m, v in quality.items()}


def load_and_prepare(path: Path = RAW_PATH) -> pd.DataFrame:
    """Transform raw Arena parquet into a bias-analysis DataFrame.

    Steps:
    1. Filter to English, exclude 'tie (bothbad)' (noise), keep anon comparisons
    2. Extract response length and formatting features from conversations
    3. Encode winner: 1 = model_a won, 0 = model_b won, 0.5 = tie
    4. Estimate model quality (win-rate proxy, centred), add quality_diff
    5. Create pseudo-paired AB/BA analysis:
       For each canonical pair (X < Y lexicographically), find comparisons
       where X is model_a (AB order) and where X is model_b (BA order).
       Match them randomly to produce paired rows with both verdict_a_first
       and verdict_a_second — mirroring the structure used in the bias analysis.
    6. Add model-family metadata for family-preference analysis

    Returns a DataFrame with columns:
        comparison_id, model_a, model_b,
        verdict_a_first  (1 = A wins when A is shown first),
        verdict_a_second (1 = A wins when A is shown second),
        length_a, length_b, length_diff,
        has_formatting_a, has_formatting_b,
        quality_diff, prompt_difficulty,
        is_same_family, winner_raw
    """
    raw = pd.read_parquet(path)

    # --- Filter ---
    raw = raw[raw["language"] == "English"].copy()
    raw = raw[raw["winner"] != "tie (bothbad)"].copy()
    raw = raw.reset_index(drop=True)

    # --- Estimate quality first (on full filtered set) ---
    quality = _estimate_quality(raw)

    # --- Extract features ---
    raw["response_a"] = raw["conversation_a"].apply(_get_assistant_response)
    raw["response_b"] = raw["conversation_b"].apply(_get_assistant_response)
    raw["prompt_text"] = raw["conversation_a"].apply(_get_user_prompt)

    raw["length_a"] = raw["response_a"].str.len()
    raw["length_b"] = raw["response_b"].str.len()
    raw["length_diff"] = raw["length_a"] - raw["length_b"]

    raw["has_formatting_a"] = raw["response_a"].apply(_has_formatting)
    raw["has_formatting_b"] = raw["response_b"].apply(_has_formatting)

    # Prompt difficulty proxy: normalised prompt length (longer = harder)
    prompt_len = raw["prompt_text"].str.len().clip(lower=1)
    raw["prompt_difficulty"] = (prompt_len - prompt_len.mean()) / prompt_len.std()

    raw["quality_a"] = raw["model_a"].map(quality).fillna(0.0)
    raw["quality_b"] = raw["model_b"].map(quality).fillna(0.0)
    raw["quality_diff"] = raw["quality_a"] - raw["quality_b"]

    # --- Encode direct winner ---
    raw["verdict_ab"] = raw["winner"].map(
        {"model_a": 1, "model_b": 0, "tie": 0}
    ).fillna(0)

    # --- Create canonical pair key (lower alphabetical first) ---
    raw["canonical_a"] = raw[["model_a", "model_b"]].min(axis=1)
    raw["canonical_b"] = raw[["model_a", "model_b"]].max(axis=1)
    raw["pair_key"] = raw["canonical_a"] + "|||" + raw["canonical_b"]

    # --- AB order: where canonical_a == model_a ---
    raw["is_ab_order"] = (raw["model_a"] == raw["canonical_a"]).astype(int)

    # verdict_from_canonical_a_perspective:
    # AB: verdict_ab is already from canonical_a's perspective
    # BA: verdict from canonical_a = 1 - verdict_ab (since canonical_a is model_b)
    raw["verdict_canonical_ab"] = np.where(
        raw["is_ab_order"] == 1,
        raw["verdict_ab"],
        1 - raw["verdict_ab"]
    )

    # --- Match AB and BA comparisons for each canonical pair ---
    ab = raw[raw["is_ab_order"] == 1].copy()
    ba = raw[raw["is_ab_order"] == 0].copy()

    paired_rows = []
    rng = np.random.default_rng(42)

    for pair_key, ab_group in ab.groupby("pair_key"):
        ba_group = ba[ba["pair_key"] == pair_key]
        if len(ba_group) == 0:
            continue

        # Randomly match each AB row with a BA row from the same pair
        n_match = min(len(ab_group), len(ba_group))
        ab_sample = ab_group.sample(n=n_match, random_state=int(rng.integers(0, 1e6)))
        ba_sample = ba_group.sample(n=n_match, random_state=int(rng.integers(0, 1e6)))

        for (_, ab_row), (_, ba_row) in zip(
            ab_sample.iterrows(), ba_sample.iterrows()
        ):
            # canonical_a is always the "A" model in our framing
            paired_rows.append({
                "comparison_id": ab_row.name,
                "model_a": ab_row["canonical_a"],
                "model_b": ab_row["canonical_b"],
                "verdict_a_first": int(ab_row["verdict_canonical_ab"]),
                "verdict_a_second": int(ba_row["verdict_canonical_ab"]),
                "length_a": ab_row["length_a"],
                "length_b": ab_row["length_b"],
                "length_diff": ab_row["length_diff"],
                "has_formatting_a": ab_row["has_formatting_a"],
                "has_formatting_b": ab_row["has_formatting_b"],
                "quality_a": ab_row["quality_a"],
                "quality_b": ab_row["quality_b"],
                "quality_diff": ab_row["quality_diff"],
                "prompt_difficulty": ab_row["prompt_difficulty"],
                "is_same_family": int(
                    MODEL_FAMILY.get(ab_row["canonical_a"], "unknown")
                    == MODEL_FAMILY.get(ab_row["canonical_b"], "unknown2")
                ),
                "winner_raw": ab_row["winner"],
            })

    df = pd.DataFrame(paired_rows).reset_index(drop=True)
    return df
