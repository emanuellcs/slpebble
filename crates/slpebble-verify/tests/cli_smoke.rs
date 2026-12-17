//! CLI smoke tests verifying `slpebble-verify` accepts valid programs and rejects tampered ones.

use std::fs;
use std::process::Command;

#[test]
fn cli_verifier_accepts_example_and_rejects_illegal() {
    let dir = tempfile::tempdir().unwrap();
    let puzzles_csv = dir.path().join("puzzles.csv");
    let valid_csv = dir.path().join("valid.csv");
    let invalid_csv = dir.path().join("invalid.csv");

    fs::write(
        &puzzles_csv,
        "id,starting_values,targets,value_limit,registers\nexample_0001,[3],\"[1, 2, 5, 8]\",9,48\n",
    )
    .unwrap();
    fs::write(
        &valid_csv,
        "id,program\nexample_0001,\"[[\"\"/\"\",0,0,1],[\"\"-\"\",0,1,2],[\"\"+\"\",0,2,3],[\"\"+\"\",0,3,4]]\"\n",
    )
    .unwrap();
    fs::write(
        &invalid_csv,
        "id,program\nexample_0001,\"[[\"\"*\"\",0,0,1],[\"\"+\"\",0,1,2]]\"\n",
    )
    .unwrap();

    let bin = env!("CARGO_BIN_EXE_slpebble-verify");
    let ok = Command::new(bin)
        .args([
            "--puzzles",
            puzzles_csv.to_str().unwrap(),
            "--submission",
            valid_csv.to_str().unwrap(),
            "--allow-subset",
        ])
        .output()
        .unwrap();
    assert!(
        ok.status.success(),
        "expected success, stderr: {}",
        String::from_utf8_lossy(&ok.stderr)
    );

    let bad = Command::new(bin)
        .args([
            "--puzzles",
            puzzles_csv.to_str().unwrap(),
            "--submission",
            invalid_csv.to_str().unwrap(),
            "--allow-subset",
        ])
        .output()
        .unwrap();
    assert!(
        !bad.status.success(),
        "expected failure on uncovered/overshoot"
    );

    let bad_spec_csv = dir.path().join("bad_spec.csv");
    fs::write(
        &bad_spec_csv,
        "id,starting_values,targets,value_limit,registers\nexample_0001,[3],\"[1, 2, 10]\",9,48\n",
    )
    .unwrap();
    let bad_spec = Command::new(bin)
        .args([
            "--puzzles",
            bad_spec_csv.to_str().unwrap(),
            "--submission",
            valid_csv.to_str().unwrap(),
            "--allow-subset",
        ])
        .output()
        .unwrap();
    assert!(
        !bad_spec.status.success(),
        "expected failure when target > value_limit"
    );
}
