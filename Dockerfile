FROM python:3.12.14-slim-bookworm@sha256:392307d22300de8b5986851a12d9176dfc0fc073e65bf6523ebd7dcbeb23564e AS python-base

FROM python-base AS dependencies
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates git \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /build
RUN python -m venv /opt/l3-venv
ENV PATH="/opt/l3-venv/bin:$PATH"
COPY requirements-lock.txt .
RUN python -m pip install --no-cache-dir -r requirements-lock.txt
COPY experiments/__init__.py experiments/setup_a_mab.py experiments/
RUN python -m experiments.setup_a_mab

FROM python-base AS runtime
ARG L3_REVISION=unknown
LABEL org.opencontainers.image.source="https://github.com/W-create-user/L3-" \
      org.opencontainers.image.revision="$L3_REVISION"
RUN groupadd --gid 10001 l3 \
    && useradd --uid 10001 --gid l3 --create-home l3 \
    && install -d -o l3 -g l3 /work
COPY --from=dependencies /opt/l3-venv /opt/l3-venv
COPY main.py /opt/l3/
COPY l3_system/ /opt/l3/l3_system/
COPY configs/ /opt/l3/configs/
COPY vendor/smpl/ /opt/l3/vendor/smpl/
ENV PATH="/opt/l3-venv/bin:$PATH" \
    PYTHONPATH=/opt/l3 \
    PYTHONUTF8=1 \
    PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1
USER 10001:10001
WORKDIR /work
ENTRYPOINT ["python", "/opt/l3/main.py"]
