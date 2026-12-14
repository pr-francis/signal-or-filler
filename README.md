# Signal or Filler

Code and results for **When Does Retrieval Help Python Code Generation? A Placebo-Controlled Study**. The core library is packaged under `adaptcode/`.

We asked whether a code model benefits from the information in retrieved passages. For each DS-1000 problem, we compared the retrieved text with passages from a different library, matched for length. Both prompts included the same question and starter code. A third prompt had no added context.

## Findings

The entries below are differences in pass rate, in percentage points. We used Qwen2.5-Coder-Instruct at three sizes. The 1.5B and 7B models had six retrieval choices each. The 14B model had three, all with five passages.

| DS-1000 comparison | 1.5B | 7B | 14B |
|---|---:|---:|---:|
| Average pass rate, retrieved text minus filler | +0.68 | -0.68 | -0.90 |
| Hindsight coverage, retrieved text minus filler | +3.90 | +2.80 | +1.90 |
| Held-out library rule minus best fixed choice | +1.20 | +0.10 | -0.70 |

At 7B, retrieval rescued 28 more baseline failures than filler did. Across the six choices it also broke 97 more answers that the baseline got right. Counting every passing answer, including repeated rescues, the retrieved passages produced 41 fewer passes in 6,000 attempts. Table D4 gives the breakdown for each model.

On HumanEval and MBPP, all six retrieval choices reduced the pass rate compared with no context. On NdonnxEval, documentation selected with access to the reference answer beat matched filler by 31.10 points at 7B and 37.80 at 14B in the rebuilt run. This positive control measures what useful documentation can do when the selector already knows which calls the solution uses.

## Reproduce the paper

Install [uv](https://docs.astral.sh/uv/) and GNU Make. Run these commands from the repository root:

```sh
uv sync --frozen --python 3.11
make reproduce
make test
```

The first sync may download Python and packages. All numerical inputs are in `results/`. Reproduction runs on CPU, offline, without model weights, Docker or the original experiment databases.

| Command | What it does |
|---|---|
| `make reproduce` | Refit the routers and bandits, recompute the paired analyses and write 21 tables and four sets of figure coordinates. |
| `uv run --offline --frozen python scripts/reproduce_tables.py --fast` | Use saved held-out outcomes for the randomized policies. Recompute the other fits and intervals. |
| `make test` | Run the unit tests. External integrations require separate inputs. |
| `make clean` | Remove the two generated files. |

Open `build/tables.md` to read the results. In `build/tables.json`, `tables` and `figures` are keyed by paper number. Each array starts with the column names. Figure 1 is an illustrative example. The other figures use measured counts and estimates.

Some estimates are available only as summaries. For example, the script checks DS-1000 passage totals against the paired comparisons and recalculates Holm adjustments. It reads the passage confidence intervals from the saved analyses. For NdonnxEval, it recomputes exact McNemar probabilities from rescue and break counts.

## Layout

- `adaptcode/` and `bandits/`: indexing, prompts, sandbox evaluation and policy learners.
- `analysis/`: benchmark analyses, whole-document routing and mixed workloads. `analysis/common/` handles generation in batches.
- `configs/`: retrieval settings and model revisions.
- `results/`: numerical inputs, including the task-level verdicts and embeddings used for refitting.
- `scripts/`: [table generation](scripts/reproduce_tables.py) and commands for [new experiments](docs/reproduction.md).

## License and citation

The [MIT license](LICENSE) covers our code. See [datasets and licenses](docs/datasets.md) for third-party terms. NdonnxEval permission was specific to this study. We include only aggregates, with no benchmark prompts, reference answers or hidden tests.

```bibtex
@software{francis_saafan_signal_or_filler,
  author = {Francis, Pierre and Saafan, Mohamed},
  title = {When Does Retrieval Help {Python} Code Generation? A Placebo-Controlled Study},
  version = {0.1.0},
  url = {https://github.com/pr-francis/signal-or-filler}
}
```
