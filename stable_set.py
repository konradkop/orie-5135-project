"""
ORIE 5135 Project - Stable Set Formulation (Part 2)
Konrad Kopko (kk2239)


Example:
    py stable_set.py dataset1/instance_01.json 120
"""

import json
import sys
import time
from itertools import combinations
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
# Feasible grouping enumeration
# ---------------------------------------------------------------------------
# had to set a max_k of 8 or else this thing blows up on the larger instances

# def enumerate_feasible_groupings(instance, max_k=8):
#     m = instance["m"]
#     R = instance["R"]
#     r = instance["r"]
#     edges = instance["edges"]

#     G = nx.Graph()
#     G.add_nodes_from(range(m))
#     G.add_edges_from((a - 1, b - 1) for (a, b) in edges)

#     groupings = []

#     for k in range(1, max_k + 1):
#         for S in combinations(range(m), k):

#             if sum(r[i] for i in S) > R:
#                 continue

#             feasible = True
#             for i in range(len(S)):
#                 for j in range(i + 1, len(S)):
#                     if G.has_edge(S[i], S[j]):
#                         feasible = False
#                         break
#                 if not feasible:
#                     break

#             if feasible:
#                 groupings.append(tuple(S))

#     return groupings


# maximal version
def enumerate_feasible_groupings(instance):
    """
    Enumerate feasible exam groupings much faster.

    We enumerate maximal stable sets of the conflict graph by
    finding maximal cliques in the complement graph, then
    keep only those that satisfy the proctor capacity.

    Exams are stored 0-indexed internally.
    """
    m = instance["m"]
    R = instance["R"]
    r = instance["r"]
    edges = instance["edges"]

    # conflict graph
    G = nx.Graph()
    G.add_nodes_from(range(m))
    G.add_edges_from((a - 1, b - 1) for (a, b) in edges)

    # complement graph
    Gc = nx.complement(G)

    groupings = []

    for S in nx.find_cliques(Gc):
        if sum(r[i] for i in S) <= R:
            groupings.append(tuple(sorted(S)))

    return groupings

# ---------------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------------

def build_model(instance, time_limit=120, verbose=True):
    m = instance["m"]

    groupings = enumerate_feasible_groupings(instance)

    model = gp.Model("exam_scheduling_extended")
    model.Params.TimeLimit = time_limit

    if not verbose:
        model.Params.OutputFlag = 0

    # decision variables
    z = model.addVars(len(groupings), vtype=GRB.BINARY, name="z")

    # objective
    model.setObjective(gp.quicksum(z[s] for s in range(len(groupings))),
                       GRB.MINIMIZE)

    # every exam covered exactly once
    model.addConstrs(
        (
            gp.quicksum(
                z[s] for s, S in enumerate(groupings) if i in S
            ) == 1
            for i in range(m)
        ),
        name="cover"
    )

    return model, z, groupings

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
# Solve and extract solution
# ---------------------------------------------------------------------------

def solve_and_extract(instance, time_limit=120, verbose=True):
    m = instance["m"]

    wall_start = time.time()

    model, z, groupings = build_model(
        instance,
        time_limit=time_limit,
        verbose=verbose
    )

    lp_relaxation = solve_lp_relaxation(model)

    model.optimize()

    wall_elapsed = time.time() - wall_start

    result = {
        "status": int(model.Status),
        "wall_time_sec": wall_elapsed,
        "runtime_sec": model.Runtime,
        "num_groupings": len(groupings),
        "num_vars": model.NumVars,
        "num_constrs": model.NumConstrs,
        "lp_relaxation": lp_relaxation,
        "bb_nodes": float(model.NodeCount),
        "solver_time_sec": float(model.Runtime),
        "solved_to_optimality": model.Status == GRB.OPTIMAL,
    }

    if model.SolCount > 0:
        result["objective"] = float(model.ObjVal)

        schedule = []
        for s, S in enumerate(groupings):
            if z[s].X > 0.5:
                schedule.append([i + 1 for i in S])

        result["schedule"] = schedule
    else:
        result["objective"] = None
        result["schedule"] = None

    return result


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------

def print_results(result):
    print()
    print("=" * 60)
    print(f"Wall time:       {result['wall_time_sec']:.2f} s")
    print(f"Gurobi runtime:  {result['runtime_sec']:.2f} s")
    print(f"Feasible groups: {result['num_groupings']}")
    print(f"Variables:       {result['num_vars']}")
    print(f"Constraints:     {result['num_constrs']}")

    if result["objective"] is not None:
        print(f"Objective:       {result['objective']:.0f} time slots")
        print()
        print("Schedule:")
        for t, exams in enumerate(result["schedule"], start=1):
            print(f"  Slot {t:>2}: exams {exams}")
    else:
        print("No feasible solution found.")

    print("=" * 60)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    if len(sys.argv) < 2:
        print("Usage: python extended_formulation.py <instance.json> [time_limit_sec]")
        sys.exit(1)

    instance_path = Path(sys.argv[1])
    time_limit = int(sys.argv[2]) if len(sys.argv) > 2 else 120

    instance = load_instance(instance_path)

    print(f"Loaded instance: m={instance['m']}, "
          f"n={instance['n']}, "
          f"R={instance['R']}")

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