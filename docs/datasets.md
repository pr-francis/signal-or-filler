# Data and model versions

The paper tables use the numerical files in `results/`. For [new experiments](reproduction.md), obtain the underlying data from the providers below. The [MIT license](../LICENSE) covers our code. Individual posts, source files and installed documentation retain their own terms.

| Source | Sample and use | Upstream terms |
|---|---|---|
| [DS-1000](https://huggingface.co/datasets/xlangai/DS-1000), Lai et al. | 1,000 tasks in seven libraries, 452 origin groups and 450 groups after merging duplicates | CC BY-SA 4.0 |
| [CodeRAG-Bench](https://huggingface.co/code-rag-bench), Wang et al. | Library documentation, Stack Overflow posts, GitHub Python files and separate [page lists](https://huggingface.co/datasets/code-rag-bench/ds1000) | CC BY-SA 4.0 at dataset level |
| [HumanEval](https://huggingface.co/datasets/openai/openai_humaneval/tree/7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544), OpenAI | 162 of 164 test tasks after overlap screening | MIT |
| [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp/tree/4bb6404fdc6cacfda99d4ac4205087b89d32030c), Google Research | 424 of 427 sanitized tasks across four splits | CC BY 4.0 |
| [GitChameleon 2.0](https://github.com/mrcabbage972/GitChameleonBenchmark/tree/3a1b6045a6b2a276bd24d715589cb041f8eccb93), Misra et al. | 184 of 328 tasks, 175 in the primary analysis and 117 after excluding previously examined tasks | MIT data, Apache-2.0 harness |
| [NdonnxEval](https://doi.org/10.1145/3862481), Zhang et al. | 164 tasks in 162 prompt families | Study-specific permission, no redistribution |
| [Qwen2.5-Coder](https://huggingface.co/Qwen), Qwen Team | Instruct AWQ checkpoints at 1.5B, 7B and 14B | Apache-2.0 |
| [BGE-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5/tree/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a), BAAI | 384-dimensional question vectors | MIT |

## Retrieval and generation

We retained 34,003 documentation pages, 200,000 posts and 70,166 Python files. Shard order matters: we took the newest posts first and used a partial GitHub conversion. Record the snapshot IDs and file order for a new run. The loaders do not pin every upstream revision. Compare [passage counts](../results/ds1000/passages.json) and [control shard hashes](../results/controls/prep/tasks.json).

Passage cutting and length matching use the non-AWQ 7B tokenizer in [ds1000.yaml](../configs/ds1000.yaml). Generation uses each checkpoint's own tokenizer. The [serving summary](../results/ds1000/serving_summary.json) gives revisions and load settings. We exclude weights, raw corpora, generated answers, hidden tests and reference solutions.
