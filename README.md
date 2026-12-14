# Signal or Filler

Code and results for **When Does Retrieval Help Python Code Generation? A Placebo-Controlled Study**. The core library is packaged under `adaptcode/`.

Does a code model benefit from the information in retrieved passages? For each DS-1000 task, we paired each retrieved arm with length-matched filler from another library, which served as its placebo. Both prompts included the same question and starter code. The baseline arm (A0) added no context.

## Findings

On DS-1000, lexical retrieval showed no clear average advantage over matched placebos, although it increased hindsight (oracle) coverage. We evaluated Qwen2.5-Coder-Instruct with six retrieved arms at 1.5B and 7B and three at 14B, each with a corresponding placebo. Differences are in percentage points.

| DS-1000 comparison | 1.5B | 7B | 14B |
|---|---:|---:|---:|
| Average pass rate, retrieved − placebo | +0.68 | -0.68 | -0.90 |
| Hindsight coverage, retrieved − placebo | +3.90 | +2.80 | +1.90 |
| Held-out selection, library rule − fixed arm | +1.20 | +0.10 | -0.70 |

At 7B, the retrieved arms rescued 28 more distinct baseline failures than the placebo arms did. Across the six arms, however, they also broke 97 more answers that the baseline got right. Counting every passing answer, including repeated rescues, the retrieved arms produced 41 fewer passes in 6,000 attempts. Table D4 gives the breakdown for each model.

On HumanEval and MBPP, all six retrieved arms reduced the pass rate compared with no retrieval. Retrieval clearly helped only on NdonnxEval, where the selector already knew which library functions the hidden solution called. In the rebuilt run, documentation selected this way beat matched placebos by 31.10 points at 7B and 37.80 at 14B.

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

Open `build/tables.md` to read the results. In `build/tables.json`, `tables` and `figures` are keyed by paper number. Each array starts with the column names.

Some estimates are available only as summaries. For example, the script checks DS-1000 passage totals against the paired comparisons and recalculates Holm adjustments. It reads the passage confidence intervals from the saved analyses. For NdonnxEval, it recomputes exact McNemar probabilities from rescue and break counts.

## Paper-to-code map

The functions below are in [scripts/reproduce_tables.py](scripts/reproduce_tables.py). Table A2 summarizes study timing and which analyses were prespecified. Figure 1 (the five-task illustration) gets its coordinates from `main`. Figure 2 (the `ds1000/Scipy/q6` worked example) illustrates a single 7B whole-document run and has no separate coordinate set.

| Paper | Function | Analysis | Results |
|---|---|---|---|
| Tables 1, 2, A1, B1, D1–D5; Figures 3, B1 | `ds1000`, `matching_rates` | [DS-1000](analysis/ds1000/) | [DS-1000](results/ds1000/), [audit inputs](results/paper/audit_inputs.json) |
| Table 3 | `ds1000`, `whole_document`, `embeddings` | [DS-1000](analysis/ds1000/), [whole-document routing](analysis/whole_document/), [routing controls](analysis/mixed_workload/analyse_w.py) | [DS-1000](results/ds1000/analysis/), [whole-document summary](results/whole_document/summary.json), [routing controls](results/controls/part_a/results.json) |
| Tables D6, D7 | `whole_document` | [Whole-document routing](analysis/whole_document/) | [Whole-document results](results/whole_document/), [stored comparisons](results/ds1000/analysis/qwen-7b.json) |
| Table D8 | `embeddings` | [Router sensitivity](analysis/ds1000/router_n_sensitivity.py) | [`results/ds1000/analysis/*_router.json`](results/ds1000/analysis/) |
| Tables 4, E1, E2; Figure E1 | `controls` | [Abstention control](analysis/mixed_workload/analyse_b.py) | [HumanEval and MBPP](results/controls/part_b/) |
| Table F1 | `gitchameleon` | [GitChameleon 2.0](analysis/gitchameleon/analyse_u.py) | [GitChameleon results](results/gitchameleon/) |
| Tables 5, C1–C3 | `ndonnxeval` | [NdonnxEval](analysis/ndonnxeval/) | [Run summaries](results/ndonnxeval/summary.json) |

### Terminology & key mapping

| Repository name | Paper meaning |
|---|---|
| `Static-Best`, `best fixed` | Fixed arm: the single best arm on the training folds. Table 3 reports its held-out passes out of 1,000 for each comparison. |
| `per-library` | Library rule: select an arm separately for each library. |
| `real`, `filler` | Retrieved and placebo, respectively, in saved records and figure fields. |
| `content`, `room` | Average pass rate (RQ1) and hindsight coverage (RQ2), respectively. |
| `gate` → `H_ctx_star_pp` | Held-out selection gain of the library rule over the fixed arm, in percentage points (RQ3). |
| `results/controls/part_a/` | DS-1000 zero-shot routing and Concatenate-All. |
| `results/controls/part_b/`, `analysis/mixed_workload/analyse_b.py` | HumanEval and MBPP abstention control. |
| `prep_n.py`, `freeze_n.py`, `analyse_n.py` | DS-1000 passage retrieval, prompt preparation and analysis. |
| `run_g.py`, `part_e.py` | DS-1000 whole-document routing and passage preparation, respectively. |
| `analyse_u.py` | GitChameleon 2.0 analysis. |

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
