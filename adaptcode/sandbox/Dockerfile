# AdaptCode sandbox: DS-1000 test programs for all seven libraries.
# Package versions follow DS-1000's environment.yml (python 3.10, CPU only).
# Build:  docker build -t adaptcode/ds1000-env:v2 adaptcode/sandbox
FROM python:3.10-slim

ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN pip install \
      numpy==1.26.4 \
      pandas==1.5.3 \
      scipy==1.12.0 \
      scikit-learn==1.4.0 \
      matplotlib==3.8.4 \
      seaborn==0.13.2 \
      statsmodels==0.14.1 \
      gensim==4.3.2 \
      xgboost==2.0.3 \
      pyyaml
# torch's CPU wheel from the PyTorch index; its dependencies from PyPI (the PyTorch mirror
# lacks some of them, which made the plain --index-url install fail)
RUN pip install torch==2.2.0+cpu --extra-index-url https://download.pytorch.org/whl/cpu
RUN pip install tensorflow-cpu==2.16.1 numpy==1.26.4

# The container has no network, so the datasets some test programs load are fetched now
# (seaborn: tips, planets, penguins, exercise; scikit-learn: California housing).
ENV SEABORN_DATA=/opt/seaborn-data SCIKIT_LEARN_DATA=/opt/sklearn-data
RUN python -c "import seaborn as sns; [sns.load_dataset(n) for n in ('tips', 'planets', 'penguins', 'exercise')]" \
 && python -c "from sklearn.datasets import fetch_california_housing as f; f()" \
 && chmod -R a+rX /opt/seaborn-data /opt/sklearn-data

RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin sandbox
COPY harness.py /opt/harness.py

ENV MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl HOME=/tmp \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 \
    PYTHONDONTWRITEBYTECODE=1 TF_CPP_MIN_LOG_LEVEL=3 CUDA_VISIBLE_DEVICES=-1
USER 10001
WORKDIR /tmp
ENTRYPOINT ["python", "/opt/harness.py"]
