# LLM Evaluation Bias

Statistical analysis of systematic biases in LLM-as-a-judge evaluation, using 33,000 pairwise preference judgments from the [LMSYS Chatbot Arena](https://lmsys.org/blog/2023-05-03-arena/).

## Biases Analyzed

- **Position bias** -- Does presentation order (A shown first vs. second) shift win rates? Tested via McNemar's test on discordant pairs with Cohen's h effect size.
- **Verbosity bias** -- Do longer responses win more often, controlling for quality? Measured via logistic regression of verdict on length difference, quality difference, formatting, and position, with bootstrapped marginal effects.
- **Self-enhancement bias** -- Do judges favor models from their own family? Compares observed win rate against an out-of-sample quality-predicted baseline using binomial and chi-squared tests.
- **Consistency** -- How often do AB and BA judgments agree? Reported as raw agreement and Cohen's kappa.
- **Transitivity** -- If A > B and B > C, does A > C hold? Counts empirical cycles in the pairwise win-rate matrix.

All primary p-values are corrected for multiple comparisons using Holm-Bonferroni.

## Calibration Methods

- **Position debiasing** -- Average AB and BA verdicts to cancel order effects.
- **Length-controlled evaluation** -- Logistic regression residualization removes the length effect while preserving quality signal.
- **Platt scaling** -- Calibrate raw verdict probabilities against ground-truth quality via temperature scaling.

## Project Structure

```
├── notebooks/
│   └── llm_eval_analysis.ipynb   # Main analysis notebook
├── src/
│   ├── data.py                   # LMSYS dataset loading and preprocessing
│   ├── data_generation.py        # Synthetic data with known biases
│   ├── bias_analysis.py          # Statistical tests for all bias types
│   ├── calibration.py            # Debiasing and calibration methods
│   ├── metrics.py                # Judge quality metrics (accuracy, separability)
│   └── plots.py                  # Visualization helpers
├── data/
│   └── raw/                      # LMSYS Chatbot Arena parquet (not tracked)
└── requirements.txt
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Data

Download the [LMSYS Chatbot Arena conversations dataset](https://huggingface.co/datasets/agie-ai/lmsys-chatbot_arena_conversations) and place the parquet file at `data/raw/data/train-00000-of-00001-f4a410a7274a9509.parquet`. Alternatively, use the synthetic data generator in `src/data_generation.py` for reproducible experiments without external data.

## Usage

Open `notebooks/llm_eval_analysis.ipynb` for the full analysis. To run individual tests programmatically:

```python
from src.bias_analysis import run_all_bias_tests
from src.data_generation import generate_eval_data

df = generate_eval_data(n_prompts=200, n_models=5)
results = run_all_bias_tests(df)
```
