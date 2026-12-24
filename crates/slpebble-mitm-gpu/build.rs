use std::path::PathBuf;
use std::process::Command;

fn compile_ptx(src: &str, out_path: &PathBuf, arch: &str) {
    let status = Command::new("nvcc")
        .args(["--ptx", "-O3", &format!("-arch={arch}"), src, "-o"])
        .arg(out_path)
        .status()
        .unwrap_or_else(|err| panic!("failed to execute nvcc to compile {src}: {err}"));
    assert!(
        status.success(),
        "nvcc PTX compilation failed for {src} with exit status {status}"
    );
}

fn main() {
    if std::env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }

    println!("cargo:rerun-if-changed=kernels/affine_scan.cu");
    println!("cargo:rerun-if-changed=kernels/deep_rebuild.cu");
    println!("cargo:rerun-if-env-changed=SLPEBBLE_CUDA_ARCH");

    let arch_raw = std::env::var("SLPEBBLE_CUDA_ARCH").unwrap_or_default();
    let trimmed = arch_raw.trim();
    let arch = if trimmed.is_empty() {
        "compute_75"
    } else if let Some(stripped) = trimmed.strip_prefix("-arch=") {
        let stripped = stripped.trim();
        if stripped.is_empty() {
            "compute_75"
        } else {
            stripped
        }
    } else {
        trimmed
    };

    let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR set"));
    let affine_ptx = out_dir.join("affine_scan.ptx");
    let deep_ptx = out_dir.join("deep_rebuild.ptx");

    compile_ptx("kernels/affine_scan.cu", &affine_ptx, arch);
    compile_ptx("kernels/deep_rebuild.cu", &deep_ptx, arch);

    println!(
        "cargo:rustc-env=SLPEBBLE_AFFINE_PTX={}",
        affine_ptx.display()
    );
    println!(
        "cargo:rustc-env=SLPEBBLE_DEEP_REBUILD_PTX={}",
        deep_ptx.display()
    );
}
