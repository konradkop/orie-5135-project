import subprocess
import sys
import time
import json
import csv
from pathlib import Path

TIME_LIMIT = 120

FORMULATIONS = [
    ("Natural_A", "natural_formulation_A.py"),
    ("Natural_B", "natural_formulation_B_greedy.py"),
    ("Stable_Set", "stable_set.py"),
]

DATASET_DIR = Path("dataset1")
OUT_CSV = "results.csv"


# ---------------------------------------------------------------------
# Run one instance
# ---------------------------------------------------------------------
def run_instance(script, instance):
    cmd = [
        sys.executable,
        script,
        str(instance),
        str(TIME_LIMIT),
        "--json"
    ]

    start = time.time()

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=TIME_LIMIT + 30
        )

        wall_time = time.time() - start

        if proc.returncode != 0:
            return {
                "error": proc.stderr.strip(),
                "raw": proc.stdout.strip(),
                "wall_time": wall_time
            }

        # ---- CRITICAL FIX: extract LAST JSON line only ----
        lines = proc.stdout.strip().splitlines()
        json_line = None

        for line in reversed(lines):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                json_line = line
                break

        if not json_line:
            return {
                "error": "No JSON found in output",
                "raw": proc.stdout.strip(),
                "wall_time": wall_time
            }

        return json.loads(json_line)

    except Exception as e:
        return {
            "error": str(e),
            "raw": "",
            "wall_time": time.time() - start
        }


# ---------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------
def main():
    rows = []

    for i in range(1, 11):
        instance = DATASET_DIR / f"instance_{i:02d}.json"

        for name, script in FORMULATIONS:
            print(f"Running {name} on {instance.name}...")

            result = run_instance(script, instance)

            row = {
                "instance": instance.name,
                "formulation": name,
                "status": result.get("status", "FAILED"),
                "lp_relaxation": result.get("lp_relaxation"),
                "bb_nodes": result.get("bb_nodes"),
                "solver_time_sec": result.get("solver_time_sec"),
                "optimal": result.get("solved_to_optimality"),
                "objective": result.get("objective"),
                "error": result.get("error", "")
            }

            rows.append(row)

    # ---------------- write CSV ----------------
    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved results to {OUT_CSV}")


if __name__ == "__main__":
    main()