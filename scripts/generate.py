"""Tier 2: generate with the frozen GPU runtime, model and tokenizer revisions.

Use the split manifest produced in the local experiment workspace:
  pieces split ...   (if preparation did not already split the prompts)
  pieces bundle ...  (optional transport)
  run --manifest PATH --manifest-sha256 DIGEST --pieces p001 --account session-1
  pieces collect ... (only for transported outputs)
  pieces status ...  then pieces merge ...
For authorized NdonnxEval runs use ndonnx --model MODEL --prompts-gz PATH ...
Keep all model inputs and outputs in the private experiment workspace.
"""

from _tier2 import dispatch

if __name__ == "__main__":
    raise SystemExit(
        dispatch(
            __doc__,
            {
                "pieces": "common.pieces",
                "run": "common.piece_runner",
                "ndonnx": "ndonnxeval.experiment.colab_generate",
            },
        )
    )
