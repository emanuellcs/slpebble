#!/usr/bin/env python3
"""Independent pure-Python arbitrary-precision submission verifier for Santa 2026."""

import argparse
import csv
import json
import sys


MAX_REGS = 48
MAX_INSTRUCTIONS = 4096
MAX_CELL_BYTES = 131072
MAX_VALUE_LIMIT = 10**18
EXPECTED_SCORED_ROWS = 1000


def verify_submission(puzzles_path: str, submission_path: str, allow_subset: bool) -> int:
    csv.field_size_limit(1024 * 1024)

    specs = {}
    with open(puzzles_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pid = row["id"]
            if pid in specs:
                raise ValueError(f"duplicate puzzle id in puzzles CSV: {pid}")
            sv = json.loads(row["starting_values"])
            tg = json.loads(row["targets"])
            vl = int(row["value_limit"])
            regs = int(row["registers"])
            if regs != MAX_REGS:
                raise ValueError(f"{pid}: registers={regs} expected {MAX_REGS}")
            if not (1 <= vl <= MAX_VALUE_LIMIT):
                raise ValueError(f"{pid}: value_limit={vl} out of range")
            if not isinstance(sv, list) or not (1 <= len(sv) <= MAX_REGS):
                raise ValueError(f"{pid}: starting_values length invalid")
            if not isinstance(tg, list):
                raise ValueError(f"{pid}: targets must be a JSON array")
            for val in sv:
                if type(val) is not int or not (1 <= val <= vl):
                    raise ValueError(f"{pid}: starting value {val!r} out of 1..{vl}")
            for val in tg:
                if type(val) is not int or not (1 <= val <= vl):
                    raise ValueError(f"{pid}: target {val!r} out of 1..{vl}")
            specs[pid] = (sv, tg, vl)

    if not allow_subset:
        expected_ids = {f"scored_{i:04d}" for i in range(1, EXPECTED_SCORED_ROWS + 1)}
        if set(specs.keys()) != expected_ids:
            raise ValueError("puzzles CSV does not match scored_0001..scored_1000")

    seen_ids = set()
    lengths = []
    max_bytes = 0

    with open(submission_path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValueError("submission CSV is empty") from exc
        if header != ["id", "program"]:
            raise ValueError(f"unexpected CSV header {header!r}, expected ['id', 'program']")

        for row_idx, row in enumerate(reader, start=2):
            if len(row) != 2:
                raise ValueError(f"row {row_idx}: expected 2 columns, got {len(row)}")
            pid, cell = row
            if pid in seen_ids:
                raise ValueError(f"duplicate submission row id: {pid}")
            if pid not in specs:
                raise ValueError(f"unknown puzzle id in submission: {pid}")
            seen_ids.add(pid)

            cell_bytes = len(cell.encode("utf-8"))
            if cell_bytes > MAX_CELL_BYTES:
                raise ValueError(f"{pid}: cell bytes {cell_bytes} > {MAX_CELL_BYTES}")
            max_bytes = max(max_bytes, cell_bytes)

            prog = json.loads(cell)
            if not isinstance(prog, list):
                raise ValueError(f"{pid}: program JSON root must be a list")
            if len(prog) > MAX_INSTRUCTIONS:
                raise ValueError(f"{pid}: program length {len(prog)} > {MAX_INSTRUCTIONS}")

            sv, tg, vl = specs[pid]
            regs = [None] * MAX_REGS
            covered = set()
            for idx, val in enumerate(sv):
                if type(val) is not int or not (1 <= val <= vl):
                    raise ValueError(f"{pid}: invalid starting value {val!r}")
                regs[idx] = val
                covered.add(val)

            for step, inst in enumerate(prog):
                if not isinstance(inst, list) or len(inst) != 4:
                    raise ValueError(f"{pid} step {step}: instruction must be length-4 list")
                op, ra, rb, rd = inst
                if type(op) is not str or op not in ("+", "-", "*", "/"):
                    raise ValueError(f"{pid} step {step}: invalid op {op!r}")
                for label, r_idx in (("src_a", ra), ("src_b", rb), ("dst", rd)):
                    if type(r_idx) is not int or not (0 <= r_idx < MAX_REGS):
                        raise ValueError(f"{pid} step {step}: invalid {label} register {r_idx!r}")
                a = regs[ra]
                b = regs[rb]
                if a is None or b is None:
                    raise ValueError(f"{pid} step {step}: undefined source register")

                if op == "+":
                    res = a + b
                elif op == "-":
                    if a <= b:
                        raise ValueError(f"{pid} step {step}: illegal subtraction {a} - {b}")
                    res = a - b
                elif op == "*":
                    res = a * b
                else:
                    if b == 0 or a % b != 0:
                        raise ValueError(f"{pid} step {step}: non-exact division {a} / {b}")
                    res = a // b

                if not (1 <= res <= vl):
                    raise ValueError(f"{pid} step {step}: result {res} out of 1..{vl}")
                regs[rd] = res
                covered.add(res)

            missing = [t for t in tg if t not in covered]
            if missing:
                raise ValueError(f"{pid}: uncovered targets {missing[:5]}")
            lengths.append(len(prog))

    if len(seen_ids) != len(specs):
        missing_ids = sorted(set(specs.keys()) - seen_ids)
        raise ValueError(
            f"row count mismatch: got {len(seen_ids)}, expected {len(specs)} (first missing: {missing_ids[0]})"
        )

    lengths.sort()
    total = sum(lengths)
    min_len = lengths[0] if lengths else 0
    med_len = lengths[len(lengths) // 2] if lengths else 0
    max_len = lengths[-1] if lengths else 0
    print(
        f"PYTHON_VERIFIED rows={len(lengths)} total_score={total} "
        f"min={min_len} med={med_len} max={max_len} "
        f"max_cell_bytes={max_bytes}"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Independent arbitrary-precision submission verifier for Santa 2026"
    )
    parser.add_argument("puzzles", help="Path to puzzles.csv")
    parser.add_argument("submission", help="Path to submission.csv")
    parser.add_argument(
        "--allow-subset",
        action="store_true",
        help="Allow non-1000-row subsets (e.g. example_0001)",
    )
    args = parser.parse_args()
    try:
        return verify_submission(args.puzzles, args.submission, args.allow_subset)
    except Exception as exc:
        print(f"VERIFICATION FAILED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
