"""Repository layout shared by experiment commands and offline analyses."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
MODELS = CONFIGS / "models"
RESULTS = ROOT / "results"
ARTIFACTS = ROOT / "artifacts"
DATA = ROOT / "data"

DS1000 = RESULTS / "ds1000"
WHOLE_DOCUMENT = RESULTS / "whole_document"
RETRIEVAL = WHOLE_DOCUMENT / "retrieval"
CONTROLS = RESULTS / "controls"
MIXED_WORKLOAD = RESULTS / "mixed_workload"
GITCHAMELEON = RESULTS / "gitchameleon"
NDONNX = RESULTS / "ndonnxeval"
