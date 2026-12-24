#!/usr/bin/env python3
"""JSON/NDJSON stdio bridge executing SLPebble ExactModel instances with OR-Tools CP-SAT."""

import json
import sys
from ortools.sat.python import cp_model


I64_MIN = -(1 << 63)
I64_MAX = (1 << 63) - 1


def _lit(cp_vars: list, spec: dict):
    var = cp_vars[int(spec["var"])]
    return var.negated() if spec.get("negated", False) else var


def _weighted_expr(cp_vars: list, terms: list, offset: int = 0):
    if not terms:
        return int(offset)
    vars_list = [cp_vars[int(v)] for v, _ in terms]
    coeffs_list = [int(c) for _, c in terms]
    expr = cp_model.LinearExpr.weighted_sum(vars_list, coeffs_list)
    if offset != 0:
        return expr + int(offset)
    return expr


def _expr_from_spec(cp_vars: list, spec: dict):
    return _weighted_expr(cp_vars, spec.get("terms", []), int(spec.get("offset", 0)))


def _apply_enforcement(constraint, cp_vars: list, enfs: list) -> None:
    if enfs:
        constraint.only_enforce_if([_lit(cp_vars, e) for e in enfs])


def solve_payload(payload: dict) -> dict:
    model_json = payload["model"]
    cfg = payload.get("config", {})

    cp = cp_model.CpModel()
    cp_vars = []
    for idx, spec in enumerate(model_json["vars"]):
        if spec == "Binary":
            cp_vars.append(cp.new_bool_var(f"b{idx}"))
        elif isinstance(spec, dict) and "Int" in spec:
            bounds = spec["Int"]
            cp_vars.append(
                cp.new_int_var(int(bounds["lb"]), int(bounds["ub"]), f"i{idx}")
            )
        else:
            raise ValueError(f"Unsupported VarSpec: {spec}")

    for c in model_json.get("constraints", []):
        terms = c["terms"]
        lb = int(c["lb"])
        ub = int(c["ub"])
        enfs = c.get("only_enforce_if", [])
        if not terms:
            violated = (lb != I64_MIN and 0 < lb) or (ub != I64_MAX and 0 > ub)
            if violated:
                if not enfs:
                    return {
                        "status": "Infeasible",
                        "values": [],
                        "best_bound": None,
                        "diagnostic": None,
                    }
                cp.add_bool_or([_lit(cp_vars, e).negated() for e in enfs])
            continue
        expr = _weighted_expr(cp_vars, terms, 0)
        if lb == ub:
            ct = cp.add(expr == lb)
        elif lb == I64_MIN:
            ct = cp.add(expr <= ub)
        elif ub == I64_MAX:
            ct = cp.add(expr >= lb)
        else:
            ct = cp.add_linear_constraint(expr, lb, ub)
        _apply_enforcement(ct, cp_vars, enfs)

    cp_intervals = []
    for idx, iv in enumerate(model_json.get("intervals", [])):
        start_e = _expr_from_spec(cp_vars, iv["start"])
        size_e = _expr_from_spec(cp_vars, iv["size"])
        end_e = _expr_from_spec(cp_vars, iv["end"])
        pres = iv.get("presence")
        if pres is None:
            cp_intervals.append(cp.new_interval_var(start_e, size_e, end_e, f"iv{idx}"))
        else:
            cp_intervals.append(
                cp.new_optional_interval_var(
                    start_e, size_e, end_e, _lit(cp_vars, pres), f"oiv{idx}"
                )
            )

    for g in model_json.get("globals", []):
        if "BoolOr" in g:
            spec = g["BoolOr"]
            ct = cp.add_bool_or([_lit(cp_vars, l) for l in spec["literals"]])
            _apply_enforcement(ct, cp_vars, spec.get("only_enforce_if", []))
        elif "AllDifferent" in g:
            spec = g["AllDifferent"]
            ct = cp.add_all_different([cp_vars[int(v)] for v in spec["vars"]])
            _apply_enforcement(ct, cp_vars, spec.get("only_enforce_if", []))
        elif "MaxEquality" in g:
            spec = g["MaxEquality"]
            ct = cp.add_max_equality(
                cp_vars[int(spec["target"])], [cp_vars[int(v)] for v in spec["vars"]]
            )
            _apply_enforcement(ct, cp_vars, spec.get("only_enforce_if", []))
        elif "Cumulative" in g:
            spec = g["Cumulative"]
            ivs = [cp_intervals[int(i)] for i in spec["intervals"]]
            demands = [_expr_from_spec(cp_vars, d) for d in spec["demands"]]
            capacity = _expr_from_spec(cp_vars, spec["capacity"])
            ct = cp.add_cumulative(ivs, demands, capacity)
            _apply_enforcement(ct, cp_vars, spec.get("only_enforce_if", []))
        else:
            raise ValueError(f"Unsupported GlobalConstraintSpec: {g}")

    obj_terms = model_json.get("obj_coeffs", [])
    if obj_terms:
        cp.minimize(_weighted_expr(cp_vars, obj_terms, 0))

    hint_map = {}
    for v, val in model_json.get("hints", []):
        vi = int(v)
        if 0 <= vi < len(cp_vars):
            hint_map[vi] = int(val)
    for vi in sorted(hint_map):
        cp.add_hint(cp_vars[vi], hint_map[vi])

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max(
        0.01, float(cfg.get("time_limit_secs", 5.0))
    )
    solver.parameters.num_workers = max(1, int(cfg.get("num_workers", 4)))
    solver.parameters.random_seed = int(cfg.get("seed", 42)) & 0x7FFFFFFF
    if cfg.get("stop_after_first_solution", False):
        solver.parameters.stop_after_first_solution = True

    raw_status = solver.solve(cp)
    if raw_status == cp_model.MODEL_INVALID:
        detail = cp.validate() or solver.response_stats() or "invalid CP-SAT model"
        return {
            "status": "ModelInvalid",
            "values": [],
            "best_bound": None,
            "diagnostic": str(detail),
        }

    status_map = {
        cp_model.OPTIMAL: "Optimal",
        cp_model.FEASIBLE: "Feasible",
        cp_model.INFEASIBLE: "Infeasible",
    }
    status = status_map.get(raw_status, "Unknown")
    if status not in ("Optimal", "Feasible"):
        return {
            "status": status,
            "values": [],
            "best_bound": None,
            "diagnostic": None,
        }

    values = [int(solver.value(v)) for v in cp_vars]
    best_bound = float(solver.best_objective_bound) if obj_terms else 0.0
    return {
        "status": status,
        "values": values,
        "best_bound": best_bound,
        "diagnostic": None,
    }


def run_worker() -> int:
    for line in sys.stdin:
        text = line.strip()
        if not text:
            continue
        try:
            payload = json.loads(text)
            result = solve_payload(payload)
        except Exception as exc:  # noqa: BLE001
            result = {
                "status": "ModelInvalid",
                "values": [],
                "best_bound": None,
                "diagnostic": f"{type(exc).__name__}: {exc}",
            }
        sys.stdout.write(json.dumps(result) + "\n")
        sys.stdout.flush()
    return 0


def main() -> int:
    if "--worker" in sys.argv[1:]:
        return run_worker()
    raw = sys.stdin.read()
    if not raw.strip():
        return 1
    payload = json.loads(raw)
    result = solve_payload(payload)
    sys.stdout.write(json.dumps(result))
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
