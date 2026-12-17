# From generation to measurement

## Design and provenance

The analysis uses only the eight fresh symbolic sweeps in the consolidated run export. Each model saw the same ten English inputs, including a factual question, declarative statements and ethical dilemmas spanning science, technology, politics and social values. They form a fixed set. No random sampling frame or reference answers were documented. Separate classroom projects use different protocols and are excluded.

The observed grid covers 0.00 through 1.00 in 0.05 steps with one response per cell. The runner uses greedy decoding at zero and sampling above zero. Its defaults reset the seed to 1 for each call, set top-k to 50 when sampling and allow 300 new tokens. It does not explicitly set top-p. The exports lack a complete launch log, model revisions and resolved generation defaults. Treat these settings as reconstruction guidance. The runner uses plain prompts and decodes the entire sequence including the prompt. Phi uses eager attention and disables the generation cache in its special configuration.

To replicate a subset with authorized inputs, select one identifier from [the configuration](../config/sweep.json), obtain access under the model provider’s terms, then use the original runner in the private project. For example, from the original project root with its generation environment active, use a single checkpoint and three settings for a smoke test.

```bash
python research_day/run_symbolic_temperature_sweep.py --model gpt2-medium \
  --prompts-file /path/to/authorized-prompts.txt --temp-step 0.5 \
  --output /path/to/new-smoke-test.csv
```

Use 0.05 for the full grid. Exact regeneration requires the original inputs and environment. Neither prompts nor generated responses are distributed here.

## Two views of the same sequence

```mermaid
flowchart TD
  A[Decoded prompt and continuation] --> B[Split at sentence boundaries]
  B --> C[Character TF-IDF and cosine similarity]
  C --> D[Greedy sentence clusters]
  D --> E[Keep alphabetic symbols]
  E --> F[Count symbol frequencies over full text]
  E --> G[Test last four copies of each motif]
  F --> H[Entropy in bits]
  G --> I[Fixed / periodic / no repeat]
```

1. Collapse whitespace and split at whitespace following a period, question mark or exclamation point. Fit word-boundary character TF-IDF features of lengths 3–5 separately per text.
2. Each first unassigned sentence anchors a new cluster. Assign later unassigned sentences with cosine similarity at least 0.45 to that anchor. Order matters. Labels are local to each response.
3. Assign uppercase letters, lowercase letters, digits and then an underscore for overflow. The historical analysis retains letters only, dropping labels beyond 52 clusters. This can bias diversity estimates. Empty streams receive zero bits.
4. For frequencies p of the retained symbols, compute **H = −Σ p log₂ p**. Average response entropies with equal weights. Do not pool local labels across responses. Response length limits attainable entropy.
5. Find the shortest suffix motif of length 1–12 repeated four times consecutively at the end. Length one is fixed, longer matches are periodic. Otherwise the original code labels the run “disordered,” including streams shorter than four symbols. This is a detection rule, with no judgment of writing quality.
6. For each model and prompt take the minimum temperature labeled disordered. All 80 pairs crossed at least once. Average these ten values per model. Taking the earliest crossing across all prompts instead produces zero for every model. The two summaries answer different questions.

The original pipeline also computed a normalized Lempel–Ziv phrase count capped at one. Its model means clustered near the ceiling, so the showcase focuses on entropy and suffixes. The heatmap here correlates **entropy curves**, distinct from the original fingerprint comparison. No confidence intervals, p-values or quality correlations are inferred.

## Rebuild from authorized private records

Use a disposable checkout. The second command replaces the two aggregate files. The input directory must hold the eight individual sweep CSVs and the original consolidated runs, model summary and phase-transition summary. The scripts read these locally without copying prompt or response fields to the tables.

```bash
python -m pip install scikit-learn==1.7.2
python src/encode.py "$EXPORT/unique_model_runs.csv"
python src/audit.py "$EXPORT"
python src/render.py
```

Set EXPORT to the private export directory first. The encoder checks every sentence stream against the saved symbols. The audit compares raw and consolidated records, checks the full grid, recomputes entropy and suffix categories, and reconciles the showcase statistics with the saved summaries. The public aggregate files alone cannot recover prompt-level variance or first crossings.
