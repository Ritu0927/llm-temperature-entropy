![Eight entropy curves and their mean across the temperature sweep](figures/banner.png)

# Does increasing generation uncertainty necessarily improve LLM output quality?

**Unpublished research showcase** · [Methods](docs/methods.md) · [Analysis notebook](notebooks/analysis.ipynb) · [Reproduce the figures](#reproduce-the-figures)

**Higher temperature generally increased sentence-pattern diversity. Whether it improved quality remains open.** Across eight language models, mean symbolic entropy rose from **1.300 bits** under greedy decoding to **3.426 bits** at temperature 1.00. The highest observed mean was **3.589 bits at 0.85**. The study measured repetition and diversity. It collected no independent ratings of correctness, coherence, or usefulness.

For a team tuning a generator, the distinction matters. A response can avoid repetition and still be wrong. Use entropy to flag changes in structure, then evaluate answers against a task-specific rubric before selecting a temperature.

## What changed with temperature?

![Eight panels of mean symbolic entropy versus temperature, with a dashed pooled baseline](figures/entropy.png)

- **All eight models** ended above their greedy baseline. The pooled mean dipped at low temperatures and fell over the last three steps.
- **Phi-3.5 Mini** already averaged 3.169 bits under greedy decoding. A deterministic decoding rule can produce many distinct sentence patterns within a single response.
- **GPT-2 Medium** peaked before the end of the sweep. Its endpoint was the lowest of the eight, even though several models began near its baseline.

## How the experiment worked

The study asked whether repeated endings become less common as sampling temperature rises and whether different model families follow distinct trajectories.

```mermaid
flowchart LR
  A[10 shared English prompts] --> B[8 causal language models]
  B --> C[Greedy at zero]
  B --> D[20 sampled settings]
  C --> E[1,680 decoded texts]
  D --> E
  E --> F[Sentence clustering]
  F --> G[Symbol frequencies]
  F --> H[Repeating suffixes]
  G --> I[Shannon entropy]
  H --> J[First crossing by prompt]
```

Each sentence receives a symbol based on character-level similarity to earlier sentences in the same decoded text. **Symbolic entropy** measures how evenly those symbols occur. It differs from next-token uncertainty, which would require a probability distribution over the vocabulary.

## Comparing model families

Each entropy column averages ten prompts. **No repeat** is the fraction of all 210 runs per model without a qualifying repeating suffix. **Mean T\*** averages the first such temperature for each prompt. A repeat can return at a higher temperature.

| Model | Bits at T = 0 | Bits at T = 1 | No repeat | Mean T* |
|:---|---:|---:|---:|---:|
| GPT-2 Medium | 0.583 | 2.417 | 64.8% | 0.130 |
| GPT-Neo 1.3B | 0.907 | 3.451 | 69.0% | 0.145 |
| Gemma 2 2B | 1.366 | 3.706 | 74.3% | 0.115 |
| Mamba 1.4B | 0.648 | 3.352 | 69.0% | 0.175 |
| OLMo 2 1B | 0.996 | 3.617 | 69.5% | 0.120 |
| Phi-3.5 Mini | 3.169 | 3.435 | 99.5% | 0.005 |
| Pythia 1.4B | 0.932 | 3.461 | 61.9% | 0.255 |
| Qwen2.5 1.5B | 1.800 | 3.970 | 81.4% | 0.085 |

![Mean first crossings by model and Pearson correlations between the eight entropy curves](figures/comparison.png)

Pythia had the latest average first crossing and Phi the earliest. GPT-Neo and Mamba traced similar entropy curves (**Pearson r = 0.978**). This new descriptive comparison uses 21 shared temperature settings. The common temperature trend can drive high correlations even when models generate different text.

**Limits.** Ten fixed prompts and one generation per cell leave seed variability unresolved. Short responses may have too few sentences to repeat. Training, instruction tuning, architecture, and model size vary together. These comparisons cannot isolate architecture effects or establish a physical phase transition.

## Reproduce the figures

Run from the repository root with Python 3.13. The included aggregate CSVs require no model weights, API keys, GPU, or private text.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/render.py
```

The script validates the grid and headline values, prints the comparison table, and rebuilds all three PNGs. The [notebook](notebooks/analysis.ipynb) explores the same tables in a Python notebook environment.

| Path | Purpose |
|---|---|
| [config](config/sweep.json) | Model identifiers, temperature grid and runner defaults |
| [results](results) | 168 model–temperature means and eight mean first crossings |
| [src](src) | Text encoding, private export checks and plotting |
| [figures](figures) | Rebuilt banner, entropy curves and model comparison |
| [docs](docs/methods.md) | Measurement rules, replication boundaries and sampling protocol |

**Stack** · Python, NumPy, pandas and Matplotlib for analysis. The original experiment used PyTorch, Hugging Face Transformers and scikit-learn.

## What would answer the quality question?

Collect multiple seeds per prompt and temperature. Have blinded raters score correctness on verifiable questions and coherence on open-ended prompts. Test whether entropy improves held-out quality prediction beyond temperature, response length and model identity. Split by prompt to avoid leakage. Report uncertainty across prompts and seeds.

## Attribution

**Research authors** · Ritu Patel and Neil F. Johnson, The George Washington University. This unpublished showcase presents a descriptive reanalysis of the shared study. Individual contribution roles are unspecified.
