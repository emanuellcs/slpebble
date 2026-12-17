fn main() {
    if std::env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }

    println!("cargo:rerun-if-changed=kernels/affine_scan.cu");
    let out_dir = std::path::PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR set"));
    let ptx_path = out_dir.join("affine_scan.ptx");

    let status = std::process::Command::new("nvcc")
        .args([
            "--ptx",
            "-O3",
            "-arch=compute_75",
            "kernels/affine_scan.cu",
            "-o",
        ])
        .arg(&ptx_path)
        .status()
        .expect("failed to execute nvcc to compile kernels/affine_scan.cu");
    assert!(
        status.success(),
        "nvcc PTX compilation failed with exit status {status}"
    );
    println!("cargo:rustc-env=SLPEBBLE_AFFINE_PTX={}", ptx_path.display());
}
