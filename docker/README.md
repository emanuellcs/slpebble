# SLPebble Containerized Toolchains

Native solver libraries, alternate Python runtimes (`Python 3.12` with `ortools` and `scipy`), and CUDA PTX toolchains are isolated inside reproducible Docker containers so host system packages and `.venv/` remain untouched.

Containerized `cargo` commands mount an isolated target and `CARGO_HOME` directory (`target-docker-ortools/`, `target-docker-cuda/`, or `target-docker-cluster/`, all excluded by `.gitignore`), share `${HOME}/.cargo/registry` at `${CARGO_HOME}/registry` (avoid concurrent `cargo update` on the host while a container is writing), and run with host UID/GID ownership (`--user "$(id -u):$(id -g)"`) to avoid root-owned build artifacts inside the workspace. Pre-create the host mount parent directories before the first run so Docker does not initialize them as root:

```bash
mkdir -p target-docker-ortools/cargo-home/registry \
  target-docker-cuda/cargo-home/registry \
  target-docker-cluster/cargo-home/registry
```

## 1. OR-Tools C++ and Python 3.12 (`docker/ortools.Dockerfile`)

Packages Ubuntu 24.04, OR-Tools C++ `v9.15.6755`, Python 3.12 (pinned in [requirements-ortools.txt](requirements-ortools.txt), separate from host verification), and Rust `1.100.1`.

### Build and Test

```bash
docker build -f docker/ortools.Dockerfile -t slpebble-ortools .

docker run --rm \
  --user "$(id -u):$(id -g)" \
  -v "$(pwd):/workspace" \
  -v "${HOME}/.cargo/registry:/workspace/target-docker-ortools/cargo-home/registry" \
  -e CARGO_TARGET_DIR=/workspace/target-docker-ortools \
  -e CARGO_HOME=/workspace/target-docker-ortools/cargo-home \
  slpebble-ortools \
  bash -lc "cargo test -p slpebble-cpsat --features ortools --release && cargo clippy -p slpebble-cpsat --features ortools --all-targets -- -D warnings"
```

### Verify the Python OR-Tools JSON and Persistent NDJSON Worker Bridge

```bash
# One-shot JSON mode
docker run --rm -i \
  --user "$(id -u):$(id -g)" \
  -v "$(pwd):/workspace" \
  slpebble-ortools \
  /opt/venv/bin/python /workspace/scripts/solve_exact.py < model.json

# Persistent NDJSON worker mode (auto-enabled by SubprocessBackend for solve_exact.py)
docker run --rm -i \
  --user "$(id -u):$(id -g)" \
  -v "$(pwd):/workspace" \
  slpebble-ortools \
  /opt/venv/bin/python /workspace/scripts/solve_exact.py --worker < models.ndjson
```

### Build and Run `slpebble` with OR-Tools Inside Docker

```bash
docker run --rm \
  --user "$(id -u):$(id -g)" \
  -v "$(pwd):/workspace" \
  -v "${HOME}/.cargo/registry:/workspace/target-docker-ortools/cargo-home/registry" \
  -e CARGO_TARGET_DIR=/workspace/target-docker-ortools \
  -e CARGO_HOME=/workspace/target-docker-ortools/cargo-home \
  slpebble-ortools \
  cargo build --release -p slpebble-orchestrator --features ortools -p slpebble-verify

docker run --rm \
  --user "$(id -u):$(id -g)" \
  -v "$(pwd):/workspace" \
  -v "$(pwd)/../competition-data:/competition-data:ro" \
  -e RUST_LOG=info,egg=warn \
  slpebble-ortools \
  /workspace/target-docker-ortools/release/slpebble run \
    --db /workspace/submissions/slpebble.db \
    --seconds 600 \
    --fast-workers 6 \
    --heavy-workers 2 \
    --solver-workers 2 \
    --gpu-workers 1 \
    --backend ortools \
    --lineage-frac 0.20 \
    --max-elites 10 \
    --export-interval-secs 120.0 \
    --puzzles /competition-data/puzzles.csv \
    --export /workspace/submissions/submission.csv \
    --verify-bin /workspace/target-docker-ortools/release/slpebble-verify \
    --verify-python /opt/venv/bin/python \
    --verify-script /workspace/scripts/verify_submission.py
```

## 2. CUDA PTX Compile Verification (`docker/cuda-check.Dockerfile`)

Packages `nvidia/cuda:12.8.1-devel-ubuntu24.04` (`nvcc` 12.8) and Rust `1.100.1` to verify `nvcc --ptx` compilation of `crates/slpebble-mitm-gpu/kernels/affine_scan.cu` and `crates/slpebble-mitm-gpu/kernels/deep_rebuild.cu` (architecture selectable via `SLPEBBLE_CUDA_ARCH`, defaulting to `compute_75`) and `--features cuda` compilation across `slpebble-mitm-gpu` and `slpebble-orchestrator`.

Note that this container validates CUDA PTX compilation and Rust FFI bindings without requiring a local GPU device; live runtime execution (`--cuda`) requires a CUDA-capable NVIDIA host with driver support.

```bash
docker build -f docker/cuda-check.Dockerfile -t slpebble-cuda-check .

docker run --rm \
  --user "$(id -u):$(id -g)" \
  -v "$(pwd):/workspace" \
  -v "${HOME}/.cargo/registry:/workspace/target-docker-cuda/cargo-home/registry" \
  -e CARGO_TARGET_DIR=/workspace/target-docker-cuda \
  -e CARGO_HOME=/workspace/target-docker-cuda/cargo-home \
  slpebble-cuda-check \
  bash -lc "cargo check -p slpebble-mitm-gpu --features cuda && cargo clippy -p slpebble-mitm-gpu --features cuda --all-targets -- -D warnings && cargo check -p slpebble-orchestrator --features cuda && cargo clippy -p slpebble-orchestrator --features cuda --all-targets -- -D warnings && SLPEBBLE_CUDA_ARCH=compute_80 cargo check -p slpebble-mitm-gpu --features cuda"
```

## 3. Combined CUDA and OR-Tools Cluster Image (`docker/cluster.Dockerfile`)

Packages `nvidia/cuda:12.8.1-devel-ubuntu24.04`, OR-Tools C++ `v9.15.6755`, Python 3.12 (`ortools`, `scipy` pinned in [requirements-ortools.txt](requirements-ortools.txt)), and Rust `1.100.1` for combined `--features ortools,cuda` builds on NVIDIA GPU hosts.

```bash
docker build -f docker/cluster.Dockerfile -t slpebble-cluster .

docker run --rm \
  --user "$(id -u):$(id -g)" \
  -v "$(pwd):/workspace" \
  -v "${HOME}/.cargo/registry:/workspace/target-docker-cluster/cargo-home/registry" \
  -e CARGO_TARGET_DIR=/workspace/target-docker-cluster \
  -e CARGO_HOME=/workspace/target-docker-cluster/cargo-home \
  -e ORTOOLS_PREFIX=/opt/ortools \
  -e LD_LIBRARY_PATH=/opt/ortools/lib \
  slpebble-cluster \
  bash -lc "nvcc --version && /opt/venv/bin/python -c 'import ortools, scipy; print(ortools.__version__, scipy.__version__)' && cargo check -p slpebble-orchestrator --features ortools,cuda"
```

## 4. Docker Compose Reference

All three services (`ortools`, `cuda-check`, and `cluster`) are defined in [compose.yaml](compose.yaml) for repeatable builds and interactive shells (`docker compose -f docker/compose.yaml build`).
