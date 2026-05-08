"""
ORIE 5135 Project - Natural ILP Formulation
Konrad Kopko (kk2239)

Exam scheduling problem solved with the natural (descriptive) ILP:
    min   sum_j y_j
    s.t.  sum_j x_{ij}        = 1      for all i in V
          sum_i r_i x_{ij}    <= R     for all j in T
          x_{ij}              <= y_j   for all i in V, j in T
          x_{ij} + x_{i'j}    <= 1     for all (i, i') in E, j in T
          x_{ij}, y_j         in {0,1}

Usage:
    py natural_formulation_A.py dataset1/instance_01.json 120
"""

import json
import sys
import time
from pathlib import Path

import gurobipy as gp
from gurobipy import GRB


# ---------------------------------------------------------------------------
# Instance I/O
# ---------------------------------------------------------------------------

def load_instance(path):
    """Load a problem instance from a JSON file.

    The JSON is expected to have keys: m, n, R, r (length m, 1-indexed in spec
    but stored as a 0-indexed list), edges (list of [i, i'] pairs, 1-indexed).
    """
    with open(path, "r") as f:
        data = json.load(f)
    # Basic sanity checks
    assert len(data["r"]) == data["m"], "r must have length m"
    for (a, b) in data["edges"]:
        assert 1 <= a <= data["m"] and 1 <= b <= data["m"], "edge out of range"
    return data


# ---------------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------------

def build_model(instance, time_limit=120, verbose=True):
    """Build the natural ILP for the exam scheduling problem.

    Returns (model, x, y) where x[i, j] and y[j] are the decision variables.
    Indices are 0-based internally; the JSON edge list is converted from
    1-based to 0-based.
    """
    m = instance["m"]
    n = instance["n"]
    R = instance["R"]
    r = instance["r"]
    edges = instance["edges"]

    model = gp.Model("exam_scheduling_natural")
    model.Params.TimeLimit = time_limit
    if not verbose:
        model.Params.OutputFlag = 0

    # -----------------------------------------------------------------------
    # Decision variables
    # -----------------------------------------------------------------------
    # x[i, j] = 1 if exam i is scheduled in time slot j
    x = model.addVars(m, n, vtype=GRB.BINARY, name="x")
    # y[j] = 1 if time slot j is used
    y = model.addVars(n, vtype=GRB.BINARY, name="y")

    # -----------------------------------------------------------------------
    # Objective: minimize the number of used time slots
    # -----------------------------------------------------------------------
    model.setObjective(gp.quicksum(y[j] for j in range(n)), GRB.MINIMIZE)

    # -----------------------------------------------------------------------
    # (1) Every exam must be assigned to exactly one time slot
    # -----------------------------------------------------------------------
    model.addConstrs(
        (gp.quicksum(x[i, j] for j in range(n)) == 1 for i in range(m)),
        name="assign",
    )

# -----------------------------------------------------------------------
    # (2) Proctor budget per slot (linked form)
    #     sum_i r_i x_{ij} <= R * y_j enforces capacity when y_j = 1 and
    #     forbids load when y_j = 0. Summing over j yields the LP bound
    #     sum_j y_j >= (sum_i r_i) / R, which is what makes the relaxation
    #     non-trivial; the un-linked variant <= R has LP relaxation = 1.
    # -----------------------------------------------------------------------

    model.addConstrs(
        (gp.quicksum(r[i] * x[i, j] for i in range(m)) <= R * y[j] for j in range(n)),
        name="proctor",
    )

    # -----------------------------------------------------------------------
    # (3) Linking constraint: a slot is "used" if any exam is in it
    # -----------------------------------------------------------------------
    model.addConstrs(
        (x[i, j] <= y[j] for i in range(m) for j in range(n)),
        name="link",
    )

    # -----------------------------------------------------------------------
    # (4) Conflict constraints: edges in G force exams into different slots
    # -----------------------------------------------------------------------
    # Edges are given 1-indexed in the JSON; convert to 0-indexed.
    edge_pairs = [(a - 1, b - 1) for (a, b) in edges]
    model.addConstrs(
        (x[i1, j] + x[i2, j] <= 1
         for (i1, i2) in edge_pairs
         for j in range(n)),
        name="conflict",
    )

    return model, x, y

def solve_lp_relaxation(model):
    """
    Solve the LP relaxation of a Gurobi model and return the objective value.
    """
    model.update()  
    lp = model.relax()
    lp.optimize()

    if lp.SolCount > 0:
        return float(lp.ObjVal)

    return None

# ---------------------------------------------------------------------------
# Solve and extract results
# ---------------------------------------------------------------------------

def solve_and_extract(instance, time_limit=120, verbose=True):
    """Build, solve, and extract a structured result dictionary."""
    m = instance["m"]
    n = instance["n"]

    wall_start = time.time()

    model, x, y = build_model(
    instance,
    time_limit=time_limit,
    verbose=verbose)

    lp_relaxation = solve_lp_relaxation(model)

    model.optimize()
    
    wall_elapsed = time.time() - wall_start

    result = {
        "status": int(model.Status),
        "status_name": _status_name(model.Status),
        "wall_time_sec": wall_elapsed,
        "gurobi_runtime_sec": model.Runtime,
        "num_vars": model.NumVars,
        "num_constrs": model.NumConstrs,
        "lp_relaxation": lp_relaxation,
        "bb_nodes": float(model.NodeCount),
        "solver_time_sec": float(model.Runtime),
        "solved_to_optimality": model.Status == GRB.OPTIMAL,
    }

    if model.SolCount > 0:
        result["objective"] = float(model.ObjVal)
        result["best_bound"] = float(model.ObjBound)
        result["mip_gap"] = float(model.MIPGap)

        # Extract schedule: slot -> list of exam indices (1-indexed)
        schedule = {}
        for j in range(n):
            assigned = [i + 1 for i in range(m) if x[i, j].X > 0.5]
            if assigned:
                schedule[j + 1] = assigned
        result["schedule"] = schedule

        # Verify feasibility as a sanity check
        result["feasible"] = _verify(instance, schedule)
    else:
        result["objective"] = None
        result["best_bound"] = float(model.ObjBound) if model.Status != GRB.INFEASIBLE else None
        result["mip_gap"] = None
        result["schedule"] = None
        result["feasible"] = None

    return result


def _status_name(status):
    """Map a Gurobi status code to a human-readable name."""
    names = {
        GRB.OPTIMAL: "OPTIMAL",
        GRB.TIME_LIMIT: "TIME_LIMIT",
        GRB.INFEASIBLE: "INFEASIBLE",
        GRB.UNBOUNDED: "UNBOUNDED",
        GRB.INF_OR_UNBD: "INF_OR_UNBD",
        GRB.SUBOPTIMAL: "SUBOPTIMAL",
        GRB.INTERRUPTED: "INTERRUPTED",
    }
    return names.get(status, f"STATUS_{status}")


def _verify(instance, schedule):
    """Sanity check: every exam appears once, capacity respected, no conflicts."""
    m = instance["m"]
    R = instance["R"]
    r = instance["r"]
    edges = set()
    for (a, b) in instance["edges"]:
        edges.add((min(a, b), max(a, b)))

    # Each exam appears exactly once
    seen = []
    for exams in schedule.values():
        seen.extend(exams)
    if sorted(seen) != list(range(1, m + 1)):
        return False

    # Per-slot capacity and conflict checks
    for exams in schedule.values():
        if sum(r[i - 1] for i in exams) > R:
            return False
        for i in range(len(exams)):
            for k in range(i + 1, len(exams)):
                pair = (min(exams[i], exams[k]), max(exams[i], exams[k]))
                if pair in edges:
                    return False
    return True


# ---------------------------------------------------------------------------
# Pretty-printing
# ---------------------------------------------------------------------------

def print_results(result):
    print()
    print("=" * 64)
    print(f"Status:           {result['status_name']}")
    print(f"Wall time:        {result['wall_time_sec']:.2f} s")
    print(f"Gurobi runtime:   {result['gurobi_runtime_sec']:.2f} s")
    print(f"Variables:        {result['num_vars']}")
    print(f"Constraints:      {result['num_constrs']}")
    if result["objective"] is not None:
        print(f"Objective:        {result['objective']:.0f} time slots")
        print(f"Best bound:       {result['best_bound']:.4f}")
        print(f"MIP gap:          {result['mip_gap']:.4%}")
        print(f"Feasibility OK:   {result['feasible']}")
        print()
        print("Schedule:")
        for slot, exams in sorted(result["schedule"].items()):
            print(f"  Slot {slot:>3}: exams {exams}")
    else:
        print("No feasible solution found.")
    print("=" * 64)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    if len(sys.argv) < 2:
        print("Usage: python natural_formulation.py <instance.json> [time_limit_sec]")
        sys.exit(1)

    instance_path = Path(sys.argv[1])
    time_limit = int(sys.argv[2]) if len(sys.argv) > 2 else 120

    print(f"Loading instance from {instance_path} ...")
    instance = load_instance(instance_path)
    print(
        f"  m = {instance['m']}, n = {instance['n']}, R = {instance['R']}, "
        f"|E| = {len(instance['edges'])}"
    )

    json_mode = "--json" in sys.argv

    result = solve_and_extract(
        instance,
        time_limit=time_limit,
        verbose=not json_mode
    )

    if json_mode:
        print(json.dumps(result))
    else:
        print_results(result)


if __name__ == "__main__":
    main()