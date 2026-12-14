import numpy as np

from adaptcode.l1.features import D, detect_library, features, imported_libraries, library_of, normalize_label

MPL_PROMPT = """import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

x = np.arange(10)
y = np.arange(10)

# Plot y over x
# SOLUTION START
"""

SCIPY_PROMPT = """Problem:
How do I compute a p-value?
A:
<code>
import numpy as np
from scipy import stats
a = np.random.randn(40)
</code>
result = ... # put solution in this variable
BEGIN SOLUTION
<code>
"""


def test_priority_rule_picks_most_specific_import():
    assert detect_library(MPL_PROMPT).library == "matplotlib"
    d = detect_library(SCIPY_PROMPT)
    assert d.library == "scipy" and d.rule == "import"
    assert set(d.imported) == {"numpy", "scipy"}


def test_import_parsing_variants():
    text = "import numpy as np, pandas as pd\nfrom sklearn.linear_model import Ridge\nimport torch.nn as nn"
    assert imported_libraries(text) == ["numpy", "pandas", "sklearn", "pytorch"]
    assert detect_library(text).library == "pytorch"


def test_keyword_and_fallback_rules():
    d = detect_library("How do I merge two dataframe objects on a key column?")
    assert (d.library, d.rule) == ("pandas", "keyword")
    d = detect_library("Write a function that reverses a string.")
    assert (d.library, d.rule) == ("other", "fallback")


def test_label_normalisation():
    assert normalize_label("Sklearn") == "sklearn"
    assert normalize_label("Pytorch") == "pytorch"
    assert normalize_label("HumanEval") == "other"


def test_feature_vector_shape_and_ranges():
    x = features(SCIPY_PROMPT)
    assert x.shape == (D,) and x[0] == 1.0
    assert x[1:9].sum() == 1.0 and library_of(x) == "scipy"
    assert 0 < x[9] <= 1 and x[10] == 1.0
    assert x[11] == 2 / 5            # two distinct import statements
    assert 0 < x[12] <= 1
    assert x[13] == 0.0
    assert features("Traceback (most recent call last): ValueError")[13] == 1.0
    assert np.all((x >= 0) & (x <= 1))


def test_library_override():
    x = features(SCIPY_PROMPT, library="numpy")
    assert library_of(x) == "numpy"
