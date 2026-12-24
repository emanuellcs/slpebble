FROM nvidia/cuda:12.8.1-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    ORTOOLS_PREFIX=/opt/ortools \
    LD_LIBRARY_PATH=/opt/ortools/lib \
    PATH=/usr/local/cuda/bin:/usr/local/cargo/bin:/opt/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    git \
    build-essential \
    cmake \
    pkg-config \
    protobuf-compiler \
    python3 \
    python3-venv \
    python3-pip \
    && rm -rf /var/lib/apt/lists/* \
    && nvcc --version

COPY docker/requirements-ortools.txt /tmp/requirements-ortools.txt
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir -r /tmp/requirements-ortools.txt \
    && rm -f /tmp/requirements-ortools.txt

RUN curl -fsSL -o /tmp/ortools.tar.gz \
    https://github.com/google/or-tools/releases/download/v9.15/or-tools_amd64_ubuntu-24.04_cpp_v9.15.6755.tar.gz \
    && mkdir -p /opt/ortools \
    && tar -xzf /tmp/ortools.tar.gz -C /opt/ortools --strip-components=1 \
    && rm -f /tmp/ortools.tar.gz \
    && test -d /opt/ortools/include/ortools \
    && ls /opt/ortools/lib/libortools.so* >/dev/null

RUN curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.100.1 \
    && rustup component add rustfmt clippy \
    && chmod -R a+rX /usr/local/rustup /usr/local/cargo /opt/ortools /opt/venv

WORKDIR /workspace
