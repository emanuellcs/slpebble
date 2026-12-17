#!/usr/bin/env python3
"""JSON stdio bridge executing SLPebble ExactModel instances with OR-Tools CP-SAT."""

import json
import sys
from ortools.sat.python import cp_model


I64_MIN = -(1 << 63)
I64_MAX = (1 << 63) - 1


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
            cp_vars.append(cp.new_int_var(int(bounds["lb"]), int(bounds["ub"]), f"i{idx}"))
        else:
            raise ValueError(f"Unsupported VarSpec: {spec}")

    for c in model_json.get("constraints", []):
        terms = c["terms"]
        if not terms:
            lb = int(c["lb"])
            ub = int(c["ub"])
            if (lb != I64_MIN and 0 < lb) or (ub != I64_MAX and 0 > ub):
                return {"status": "Infeasible", "values": [], "best_bound": None}
            continue
        expr = sum(int(coef) * cp_vars[int(v)] for v, coef in terms)
        lb = int(c["lb"])
        ub = int(c["ub"])
        if lb == ub:
            cp.add(expr == lb)
        elif lb == I64_MIN:
            cp.add(expr <= ub)
        elif ub == I64_MAX:
            cp.add(expr >= lb)
        else:
            cp.add_linear_constraint(expr, lb, ub)

    obj_terms = model_json.get("obj_coeffs", [])
    if obj_terms:
        cp.minimize(sum(int(coef) * cp_vars[int(v)] for v, coef in obj_terms))

    for v, val in model_json.get("hints", []):
        cp.add_hint(cp_vars[int(v)], int(val))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max(0.01, float(cfg.get("time_limit_secs", 5.0)))
    solver.parameters.num_workers = max(1, int(cfg.get("num_workers", 4)))
    solver.parameters.random_seed = int(cfg.get("seed", 42))

    raw_status = solver.solve(cp)
    status_map = {
        cp_model.OPTIMAL: "Optimal",
        cp_model.FEASIBLE: "Feasible",
        cp_model.INFEASIBLE: "Infeasible",
    }
    status = status_map.get(raw_status, "Unknown")
    if status not in ("Optimal", "Feasible"):
        return {"status": status, "values": [], "best_bound": None}

    values = [int(solver.value(v)) for v in cp_vars]
    best_bound = float(solver.best_objective_bound) if obj_terms else 0.0
    return {"status": status, "values": values, "best_bound": best_bound}


def main() -> int:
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
