"""Detect explicit library version constraints in request text.

1. A requirement specifier, with or without spaces: `pandas==1.3.5`, `numpy >= 1.21`, `scipy<2`,
   `uvicorn[standard]==0.23.2`. It counts when the name is a known library and the specifier is not part
   of code (a condition, an index, an assignment), or when the line is an install command or a
   requirements field (`pip install`, `conda install`, `install_requires`, `Library:` and the like), or
   when it is a line of a requirements block. A name that is not a known library never counts on its own:
   `arr>1.5` and `score >= 0.75` are comparisons.
2. A conda pin with a single equals sign, on a conda or mamba line only (`conda install numpy=1.21.0`).
3. A name with the word version: `scikit-learn version 0.24.2`, `matplotlib v3.4`, `version 2.0.1 of
   networkx`.
4. A known library followed by a version, directly or after a few linking words: `torch 1.13.1`,
   `pandas (1.3.5)`, `stuck on TensorFlow 1.15`, `numpy at least 1.21`, `upgrade django to 4.2.1`.
5. A name after a word such as installed, using or library, followed by a three-part version:
   `installed fancylib 2.3.1`.

Python itself, operating systems, CUDA and packaging tools are not libraries. A number followed by a unit
or a multiplier (`2.5 times`, `1.5 million`) is not a version.
"""
from __future__ import annotations

import re

RULE_VERSION = "v2"

_SUFFIX = r"(?:\.?(?:a|b|rc|dev|post)\d*)?"
VERSION = rf"\d+(?:\.\d+)+{_SUFFIX}"
INT_OR_VERSION = rf"\d+(?:\.\d+)*{_SUFFIX}"
NAME = r"[a-z][a-z0-9_\-]*[a-z0-9]"
_END = r"(?![\w])(?!\.\d)"
_UNIT = (r"(?!\s*(?:x\b|times\b|%|percent\b|seconds?\b|secs?\b|ms\b|gb\b|mb\b|kb\b|px\b|pt\b|hours?\b|"
         r"minutes?\b|days?\b|years?\b|million\b|billion\b|thousand\b|k\b|fold\b|points?\b|degrees?\b))")

NOT_LIBRARIES = {
    "python", "py", "python2", "python3", "cpython", "pypy", "python_requires", "python-requires", "pip", "pip3",
    "conda", "mamba", "anaconda", "miniconda", "cuda", "cudnn", "cudatoolkit", "nvidia", "driver", "node", "npm",
    "java", "gcc", "clang", "cmake", "docker", "git", "ubuntu", "debian", "fedora", "windows", "macos", "linux",
    "centos", "kernel", "bash", "version", "versions", "ver", "v", "release", "the", "of", "and", "or", "in",
    "with", "is", "to", "a", "an", "for", "on", "at", "by", "from", "than", "step", "line", "page", "section",
    "figure", "fig", "table", "chapter", "example", "test", "case", "item", "number", "range", "part",
    "appendix", "equation", "eq", "exercise", "question", "task", "problem", "listing", "rule", "note", "gpt",
    "level", "phase", "stage", "round", "epoch", "batch", "iteration", "http", "https", "tls", "ssl", "ip",
    "ipv4", "ipv6", "opengl", "usb", "html", "css", "sql", "json", "xml", "utf", "ascii", "api", "os",
}

# Library names a request is likely to mean. Names are compared in lower case with "_" read as "-".
KNOWN = {n.replace("_", "-") for n in """
numpy pandas scipy matplotlib seaborn plotly bokeh altair scikit-learn sklearn scikit-image skimage statsmodels
sympy networkx numba cython dask polars pyarrow xarray h5py tables openpyxl xlrd xlsxwriter pillow pil
opencv-python opencv cv2 imageio torch pytorch torchvision torchaudio torchtext tensorflow tensorflow-gpu keras
jax flax optax transformers tokenizers datasets diffusers accelerate peft sentence-transformers huggingface-hub
lightning pytorch-lightning xgboost lightgbm catboost shap optuna hyperopt mlflow wandb gensim spacy nltk
textblob langchain openai anthropic tiktoken faiss faiss-cpu faiss-gpu annoy pinecone chromadb
django flask fastapi starlette uvicorn gunicorn tornado falcon bottle pyramid sanic aiohttp httpx requests urllib3
werkzeug jinja2 markupsafe itsdangerous click typer rich tqdm colorama pydantic marshmallow attrs
sqlalchemy alembic psycopg2 psycopg2-binary psycopg pymysql mysqlclient pymongo motor redis celery kombu
djangorestframework django-rest-framework channels graphene strawberry-graphql peewee tortoise-orm sqlmodel
beautifulsoup4 bs4 lxml html5lib scrapy selenium playwright mechanize pyquery parsel
pytest pytest-cov pytest-asyncio pytest-mock unittest2 nose tox hypothesis mock coverage faker factory-boy
black flake8 pylint mypy isort ruff bandit pre-commit sphinx mkdocs
boto3 botocore awscli google-cloud-storage google-api-python-client azure-storage-blob paramiko fabric
pyyaml yaml toml tomli ujson orjson simplejson msgpack protobuf grpcio thrift avro
cryptography pycryptodome pyjwt passlib bcrypt rsa pyopenssl certifi
python-dateutil dateutil pytz arrow pendulum tzdata babel
jupyter notebook jupyterlab ipython ipykernel ipywidgets nbconvert streamlit gradio dash panel voila
pygame pyglet kivy pyqt5 pyqt6 pyside2 pyside6 wxpython tkinter
setuptools wheel poetry twine virtualenv pipenv
gym gymnasium stable-baselines3 ray pyspark koalas modin vaex joblib multiprocess psutil
biopython rdkit astropy sunpy geopandas shapely fiona pyproj rasterio folium cartopy
librosa soundfile pydub moviepy ffmpeg-python
mitmproxy scapy twisted gevent eventlet trio anyio asyncpg aiofiles websockets
kubernetes ansible salt jinja
zipp six future typing-extensions packaging importlib-metadata more-itertools toolz cytoolz
pyodbc cx-oracle snowflake-connector-python duckdb clickhouse-driver elasticsearch
python-docx docx pypdf2 pypdf reportlab pdfminer pymupdf tabulate prettytable texttable natsort regex
emoji unidecode chardet charset-normalizer idna
""".split()}

OPS = r"(?:===|==|~=|!=|>=|<=|<|>)"
EXTRAS = r"(?:\[[a-z0-9_,\-\s]+\])?"
SPEC = re.compile(rf"(?<![\w.\-])({NAME}){EXTRAS}\s*({OPS})\s*[\"']?({INT_OR_VERSION}){_END}", re.I)
MORE = re.compile(rf"\s*,\s*{OPS}\s*({INT_OR_VERSION}){_END}", re.I)
CONDA = re.compile(rf"(?<![\w.\-=])({NAME})=({VERSION})(?:=[\w.]+)?{_END}", re.I)
WORD_VERSION = re.compile(rf"(?<![\w.\-])({NAME})(?:'s)?\s+(?:version|release|ver\.?|v)\s*(?:is|:|=)?\s*({VERSION}){_END}{_UNIT}"
                          r"(?!\s+of\s)", re.I)
NAME_V = re.compile(rf"(?<![\w.\-])({NAME})\s+v({VERSION}){_END}", re.I)
VERSION_OF = re.compile(rf"\b(?:version|release|v)\s*({VERSION})\s+of\s+(?:the\s+)?({NAME})\b", re.I)
LINK = (r"(?:\s+(?:is|was|are|at|to|on|of|in|as|be|the|a|an|least|most|exactly|only|still|now|currently|pinned|fixed|"
        r"locked|frozen|installed|upgraded|downgraded|updated|version|release|older|newer|earlier|later|than|before|"
        r"after|below|above|under|over|up|from|since|until|through|minimum|maximum|or|and|not)){0,5}")
KNOWN_VERSION = re.compile(rf"(?<![\w.\-])({NAME})(?:'s)?{LINK}\s*[(:=]?\s*v?({VERSION})\)?{_END}{_UNIT}", re.I)
CUE_NAME = re.compile(rf"\b(?:installed|install|using|use|uses|have|has|running|run|library|package|module|"
                      rf"dependency)\s+({NAME})\s+v?(\d+\.\d+\.\d+{_SUFFIX}){_END}{_UNIT}", re.I)
STRONG = re.compile(r"pip3?\s+install|conda\s+(?:install|create)|mamba\s+install|poetry\s+add|uv\s+(?:add|pip)|"
                    r"pipenv\s+install|install_requires|requirements|dependencies\s*[:=]|library\s*:|libraries\s*:|"
                    r"packages?\s*:|pip\s+freeze|pip\s+list", re.I)
CONDA_LINE = re.compile(r"\b(?:conda|mamba)\b", re.I)
PURE = re.compile(rf"^\s*(?:[-*]\s*)?[\"']?{NAME}{EXTRAS}\s*{OPS}\s*{INT_OR_VERSION}(?:\s*,\s*{OPS}\s*{INT_OR_VERSION})*"
                  rf"[\"']?\s*,?\s*(?:#.*)?$", re.I)
CODE_START = re.compile(r"^\s*(?:>>>\s*|\.\.\.\s*)?(?:if|elif|while|assert|return|for|print|lambda|def|class|with|"
                        r"yield|raise|not|and|or|else|try|except|select|where)\b", re.I)
ASSIGN = re.compile(r"[\w\]\)]\s*=(?!=)\s*\S")


def _canon(name: str) -> str:
    return name.lower().replace("_", "-")


def _known(name: str) -> bool:
    return _canon(name) in KNOWN


def _in_code(line: str, start: int, end: int) -> bool:
    """Is the specifier at line[start:end] part of code: a condition, an index, a call or an assignment?"""
    before, after = line[:start], line[end:]
    if CODE_START.match(line) or ASSIGN.search(before):
        return True
    if before.count("[") > before.count("]") or before.count("(") > before.count(")"):
        return True
    return bool(re.match(r"\s*(?:\]|\)|:\s*$|&|\|)", after))


def _lines(text: str) -> list[tuple[int, str]]:
    out, pos = [], 0
    for line in text.split("\n"):
        out.append((pos, line))
        pos += len(line) + 1
    return out


def pins(text: str) -> list[tuple[str, str]]:
    """Every (library, version) pair the rules find, in order of appearance, without duplicates."""
    found: list[tuple[int, str, str]] = []
    lines = _lines(text)
    pure = [bool(PURE.match(line)) for _pos, line in lines]
    strong = [bool(STRONG.search(line)) for _pos, line in lines]
    for i, (pos, line) in enumerate(lines):
        block = pure[i] and ((i > 0 and pure[i - 1]) or (i + 1 < len(lines) and pure[i + 1])
                             or any(strong[max(0, i - 3):i]))
        for m in SPEC.finditer(line):
            name = m.group(1).lower()
            if name in NOT_LIBRARIES:
                continue
            dotted = "." in m.group(3)
            cue = bool(STRONG.search(line[:m.start()])) or block
            known = _known(name) and not _in_code(line, m.start(), m.end())
            if (cue and (dotted or _known(name))) or (known and (dotted or m.group(2) != "==")):
                found.append((pos + m.start(), name, m.group(3)))
                tail = m.end()
                while (more := MORE.match(line, tail)):
                    found.append((pos + more.start(), name, more.group(1)))
                    tail = more.end()
        if CONDA_LINE.search(line):
            for m in CONDA.finditer(line):
                if m.group(1).lower() not in NOT_LIBRARIES:
                    found.append((pos + m.start(), m.group(1).lower(), m.group(2)))
    for pattern in (WORD_VERSION, NAME_V):
        for m in pattern.finditer(text):
            if m.group(1).lower() not in NOT_LIBRARIES:
                found.append((m.start(), m.group(1).lower(), m.group(2)))
    for m in VERSION_OF.finditer(text):
        if m.group(2).lower() not in NOT_LIBRARIES:
            found.append((m.start(), m.group(2).lower(), m.group(1)))
    for m in KNOWN_VERSION.finditer(text):
        if _known(m.group(1)):
            found.append((m.start(), m.group(1).lower(), m.group(2)))
    for m in CUE_NAME.finditer(text):
        if m.group(1).lower() not in NOT_LIBRARIES:
            found.append((m.start(), m.group(1).lower(), m.group(2)))
    out, seen = [], set()
    for _pos, name, version in sorted(found):
        if (name, version) not in seen:
            seen.add((name, version))
            out.append((name, version))
    return out


def version_flag(text: str) -> bool:
    return bool(pins(text))
