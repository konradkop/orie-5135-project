"""
ORIE 5135 Project - Clique-Strengthened ILP Formulation (Part B)
Konrad Kopko (kk2239)

Same as the natural formulation, but the pairwise conflict constraints
    x_{ij} + x_{i'j} <= 1   for all (i, i') in E, j in T
are replaced by clique inequalities
    sum_{i in C} x_{ij} <= 1   for all C in calC, j in T
where calC is a collection of cliques of G that covers every edge.

We use the set of MAXIMAL cliques of G (computed via Bron-Kerbosch through
networkx.find_cliques). Every edge of G is contained in at least one maximal
clique, so this is a valid edge cover; and clique inequalities on maximal
cliques dominate those on any sub-clique, so this is the strongest LP cut
set among "clique-only" choices.

Usage:
    python natural_formulation_B.py <instance.json> [time_limit_seconds]

Example:
    py natural_formulation_B.py dataset1/instance_01.json 120
"""

import json
import sys
import time
from pathlib import Path

import gurobipy as gp
import networkx as nx
from gurobipy import GRB


# ---------------------------------------------------------------------------
# Instance I/O
# ---------------------------------------------------------------------------

def load_instance(path):
    """Load a problem instance from a JSON file."""
    with open(path, "r") as f:
        data = json.load(f)
    assert len(data["r"]) == data["m"], "r must have length m"
    for (a, b) in data["edges"]:
        assert 1 <= a <= data["m"] and 1 <= b <= data["m"], "edge out of range"
    return data


# ---------------------------------------------------------------------------
# Clique enumeration
# ---------------------------------------------------------------------------

def clique_edge_cover(m, edges):
    """Return a greedy clique edge cover.

    We first enumerate maximal cliques, then greedily select a subset
    whose union covers every conflict edge.

    Vertices are 0-indexed.
    """
    G = nx.Graph()
    G.add_nodes_from(range(m))
    G.add_edges_from((a - 1, b - 1) for (a, b) in edges)

    maximal = [list(C) for C in nx.find_cliques(G)]

    # all graph edges (0-indexed, canonical ordering)
    uncovered = {
        (min(a - 1, b - 1), max(a - 1, b - 1))
        for (a, b) in edges
    }

    # precompute which edges each clique covers
    clique_edges = []
    for C in maximal:
        C = sorted(C)
        covered = set()
        for i in range(len(C)):
            for k in range(i + 1, len(C)):
                u, v = C[i], C[k]
                if G.has_edge(u, v):
                    covered.add((u, v))
        if covered:
            clique_edges.append((C, covered))

    chosen = []

    while uncovered:
        best_idx = None
        best_gain = 0

        for idx, (_, covered) in enumerate(clique_edges):
            gain = len(covered & uncovered)
            if gain > best_gain:
                best_gain = gain
                best_idx = idx

        if best_idx is None:
            raise RuntimeError("Failed to cover all edges.")

        C, covered = clique_edges[best_idx]
        chosen.append(C)
        uncovered -= covered

    return chosen

def clique_summary(cliques):
    """Return summary statistics about a clique collection (for reporting)."""
    if not cliques:
        return {"num_cliques": 0, "max_size": 0, "mean_size": 0.0,
                "num_size_2": 0, "num_size_ge_3": 0}
    sizes = [len(C) for C in cliques]
    return {
        "num_cliques": len(cliques),
        "max_size": max(sizes),
        "mean_size": sum(sizes) / len(sizes),
        "num_size_2": sum(1 for s in sizes if s == 2),
        "num_size_ge_3": sum(1 for s in sizes if s >= 3),
    }


# ---------------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------------

def build_model(instance, time_limit=120, verbose=True):
    """Build the clique-strengthened ILP for the exam scheduling problem.

    Returns (model, x, y, cliques) where x[i, j], y[j] are the decision
    variables and `cliques` is the list of maximal cliques used.
    """
    m = instance["m"]
    n = instance["n"]
    R = instance["R"]
    r = instance["r"]
    edges = instance["edges"]

    model = gp.Model("exam_scheduling_clique")
    model.Params.TimeLimit = time_limit
    if not verbose:
        model.Params.OutputFlag = 0

    # -----------------------------------------------------------------------
    # Decision variables
    # -----------------------------------------------------------------------
    x = model.addVars(m, n, vtype=GRB.BINARY, name="x")
    y = model.addVars(n, vtype=GRB.BINARY, name="y")

    # -----------------------------------------------------------------------
    # Objective
    # -----------------------------------------------------------------------
    model.setObjective(gp.quicksum(y[j] for j in range(n)), GRB.MINIMIZE)

    # -----------------------------------------------------------------------
    # (1) Each exam assigned exactly once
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
    # (3) Linking constraint
    # -----------------------------------------------------------------------
    model.addConstrs(
        (x[i, j] <= y[j] for i in range(m) for j in range(n)),
        name="link",
    )

    # -----------------------------------------------------------------------
    # (4*) Clique inequalities (replacing pairwise conflict constraints)
    #
    #   For every maximal clique C in G and every time slot j:
    #       sum_{i in C} x_{ij} <= 1
    #
    # This dominates the pairwise constraints x_{ij} + x_{i'j} <= 1 on every
    # edge (i, i') in C, and strictly tightens the LP relaxation for cliques
    # of size >= 3.
    # -----------------------------------------------------------------------
    cliques = clique_edge_cover(m, edges)
    for c_idx, C in enumerate(cliques):
        for j in range(n):
            model.addConstr(
                gp.quicksum(x[i, j] for i in C) <= 1,
                name=f"clique_{c_idx}_{j}",
            )

    return model, x, y, cliques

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
    m = instance["m"]
    n = instance["n"]

    wall_start = time.time()
    model, x, y, cliques = build_model(
        instance, time_limit=time_limit, verbose=verbose
    )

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
        "clique_stats": clique_summary(cliques),
        "num_edges": len(instance["edges"]),
        "lp_relaxation": lp_relaxation,
        "bb_nodes": float(model.NodeCount),
        "solver_time_sec": float(model.Runtime),
        "solved_to_optimality": model.Status == GRB.OPTIMAL,
    }

    if model.SolCount > 0:
        result["objective"] = float(model.ObjVal)
        result["best_bound"] = float(model.ObjBound)
        result["mip_gap"] = float(model.MIPGap)

        schedule = {}
        for j in range(n):
            assigned = [i + 1 for i in range(m) if x[i, j].X > 0.5]
            if assigned:
                schedule[j + 1] = assigned
        result["schedule"] = schedule
        result["feasible"] = _verify(instance, schedule)
    else:
        result["objective"] = None
        result["best_bound"] = (
            float(model.ObjBound) if model.Status != GRB.INFEASIBLE else None
        )
        result["mip_gap"] = None
        result["schedule"] = None
        result["feasible"] = None

    return result


def _status_name(status):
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
    """Sanity check on the returned schedule."""
    m = instance["m"]
    R = instance["R"]
    r = instance["r"]
    edges = set()
    for (a, b) in instance["edges"]:
        edges.add((min(a, b), max(a, b)))

    seen = []
    for exams in schedule.values():
        seen.extend(exams)
    if sorted(seen) != list(range(1, m + 1)):
        return False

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
    cs = result["clique_stats"]
    print()
    print("=" * 64)
    print(f"Status:           {result['status_name']}")
    print(f"Wall time:        {result['wall_time_sec']:.2f} s")
    print(f"Gurobi runtime:   {result['gurobi_runtime_sec']:.2f} s")
    print(f"Variables:        {result['num_vars']}")
    print(f"Constraints:      {result['num_constrs']}")
    print()
    print("Clique stats (conflict graph G):")
    print(f"  |E|:                  {result['num_edges']}")
    print(f"  # maximal cliques:    {cs['num_cliques']}")
    print(f"    of size 2:          {cs['num_size_2']}")
    print(f"    of size >= 3:       {cs['num_size_ge_3']}")
    print(f"  Largest clique size:  {cs['max_size']}")
    print(f"  Mean clique size:     {cs['mean_size']:.2f}")
    if result["objective"] is not None:
        print()
        print(f"Objective:        {result['objective']:.0f} time slots")
        print(f"Best bound:       {result['best_bound']:.4f}")
        print(f"MIP gap:          {result['mip_gap']:.4%}")
        print(f"Feasibility OK:   {result['feasible']}")
        print()
        print("Schedule:")
        for slot, exams in sorted(result["schedule"].items()):
            print(f"  Slot {slot:>3}: exams {exams}")
    else:
        print("\nNo feasible solution found.")
    print("=" * 64)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    if len(sys.argv) < 2:
        print("Usage: python natural_formulation_B.py <instance.json> [time_limit_sec]")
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