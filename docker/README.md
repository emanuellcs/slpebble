# SLPebble Containerized Toolchains

Missing system libraries and alternate Python runtimes (`Python 3.12 + OR-Tools + SciPy`,
`OR-Tools C++ v9.15.6755`, and CUDA PTX toolchains) are packaged exclusively in Docker so host
packages and global Python remain unmodified.

## Build and Verify OR-Tools Container

```bash
docker build -f docker/ortools.Dockerfile -t slpebble-ortools .
```

Run tests and strict lint checks inside the container using your host UID/GID and an isolated
`target-docker-ortools/` directory so root-owned build artifacts never pollute `target/`:

```bash
docker run --rm \
  --user "$(id -u):$(id -g)" \
  -v "$(pwd):/workspace" \
  -v "${HOME}/.cargo/registry:/usr/local/cargo/registry:ro" \
  -e CARGO_TARGET_DIR=/workspace/target-docker-ortools \
  -e CARGO_HOME=/workspace/target-docker-ortools/cargo-home \
  slpebble-ortools \
  bash -lc "cargo test -p slpebble-cpsat --features ortools --release && cargo clippy -p slpebble-cpsat --features ortools --all-targets -- -D warnings"
```

Verify the standalone Python 3.12 OR-Tools JSON solver bridge inside the container:

```bash
docker run --rm -i \
  --user "$(id -u):$(id -g)" \
  -v "$(pwd):/workspace" \
  slpebble-ortools \
  /opt/venv/bin/python /workspace/scripts/solve_exact.py < model.json
```

## Build and Verify CUDA PTX Compilation Container

`docker/cuda-check.Dockerfile` verifies `nvcc --ptx` compilation of `kernels/affine_scan.cu`
and full Rust `--features cuda` typechecking/linting locally without modifying host toolchains.
Note that actual GPU kernel execution requires a host equipped with an NVIDIA GPU and driver.

```bash
docker build -f docker/cuda-check.Dockerfile -t slpebble-cuda-check .
docker run --rm \
  --user "$(id -u):$(id -g)" \
  -v "$(pwd):/workspace" \
  -v "${HOME}/.cargo/registry:/usr/local/cargo/registry:ro" \
  -e CARGO_TARGET_DIR=/workspace/target-docker-cuda \
  -e CARGO_HOME=/workspace/target-docker-cuda/cargo-home \
  slpebble-cuda-check \
  bash -lc "cargo check -p slpebble-mitm-gpu --features cuda && cargo clippy -p slpebble-mitm-gpu --features cuda --all-targets -- -D warnings"
```
