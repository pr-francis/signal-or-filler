"""NdonnxEval Documentation Check experiment pipeline.

The package contains pure, deterministic preparation and analysis logic.  Hidden
references and tests are handled only by the evaluator-side functions; public
records contain aggregate counts rather than API names or task text.  No model,
network, or container call is made at import time.

The constants below are part of the experiment protocol and must not be changed
for an individual run.
"""

SEED = 20261201
ARMS = ("A0", "D", "P", "O", "OP", "O_all", "OP_all", "OP_same")
UNIT_TOKENS = 512
TOTAL_CONTEXT_TOKENS = 1536
TOP_K = 3
RECALL_PROBE_SIZE = 32
MODELS = ("qwen-7b", "qwen-14b")
LIBRARY = "ndonnx"
LIBRARY_VERSION = "0.17.1"
PYTHON_VERSION = "3.11.14"

__all__ = [
    "SEED",
    "ARMS",
    "UNIT_TOKENS",
    "TOTAL_CONTEXT_TOKENS",
    "TOP_K",
    "RECALL_PROBE_SIZE",
    "MODELS",
    "LIBRARY",
    "LIBRARY_VERSION",
    "PYTHON_VERSION",
]
