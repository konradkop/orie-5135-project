import subprocess
import sys
import time
from pathlib import Path


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

TIME_LIMIT = 120

FORMULATIONS = [
    ("Natural A", "natural_formulation_A.py"),
    ("Natural B (greedy clique)", "natural_formulation_B_greedy.py"),
    ("Stable set", "stable_set.py"),
]

DATASET_DIR = Path("dataset1")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def run_instance(script_path, instance_path, time_limit):
    """Run one formulation on one instance."""
    cmd = [
        sys.executable,
        str(script_path),
        str(instance_path),
        str(time_limit),
    ]

    wall_start = time.time()

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=time_limit + 10,
        )

        wall_elapsed = time.time() - wall_start

        return {
            "returncode": result.returncode,
            "wall_time": wall_elapsed,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "timed_out": False,
        }

    except subprocess.TimeoutExpired as e:
        wall_elapsed = time.time() - wall_start

        return {
            "returncode": None,
            "wall_time": wall_elapsed,
            "stdout": e.stdout or "",
            "stderr": e.stderr or "",
            "timed_out": True,
        }


# ---------------------------------------------------------------------------
# Main experiment loop
# ---------------------------------------------------------------------------

def main():
    print("=" * 80)
    print("ORIE 5135 - Dataset 1 Benchmark")
    print("=" * 80)

    for idx in range(1, 11):
        instance_name = f"instance_{idx:02d}.json"
        instance_path = DATASET_DIR / instance_name

        print()
        print("=" * 80)
        print(f"INSTANCE: {instance_name}")
        print("=" * 80)

        for formulation_name, script_name in FORMULATIONS:
            script_path = Path(script_name)

            print()
            print("-" * 80)
            print(f"{formulation_name}")
            print("-" * 80)

            if not script_path.exists():
                print(f"Script not found: {script_path}")
                continue

            result = run_instance(
                script_path,
                instance_path,
                TIME_LIMIT,
            )

            if result["timed_out"]:
                print(f"Timed out after {result['wall_time']:.2f} seconds")
                continue

            print(f"Wall time: {result['wall_time']:.2f} seconds")

            if result["returncode"] != 0:
                print("Run failed.")
                if result["stderr"]:
                    print(result["stderr"])
                continue

            print(result["stdout"])

            if result["stderr"]:
                print("stderr:")
                print(result["stderr"])

    
if __name__ == "__main__":
    main()