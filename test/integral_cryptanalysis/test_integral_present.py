import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from primitives.present import PRESENT_PERMUTATION
import attacks.attacks as attacks


# Example: Test the known 9-round two-subset integral distinguisher for PRESENT.
# OCP uses its own bit order for PRESENT variables; the constant bits and
# balanced bit below are written in that order.
def run_9_round_present_twosubset_integral(model_type):
    r = 9
    cipher = PRESENT_PERMUTATION(r=r)
    config_model = {
        "model_type": model_type,
        "constant_bits": [60, 61, 62, 63],
        "filename": str(ROOT / "files" / f"9round_PRESENT_PERM_INTEGRAL_TWOSUBSET_E2E_{model_type}_model.{'lp' if model_type == 'milp' else 'cnf'}"),
    }
    if model_type == "milp":  # polyhedron is a MILP tool
        config_model["model_params"] = {"PRESENT_Sbox": {"tool_type": "polyhedron"}}

    distinguishers = attacks.integral_attacks(
        cipher,
        goal="INTEGRAL_TWOSUBSET",
        constraints=["TWO_SUBSET_INIT"],
        objective_target="EXISTENCE",
        show_mode=1,
        config_model=config_model,
        config_solver={"solver": "DEFAULT", "solution_number": 1, "OutputFlag": 0},
    )

    assert len(distinguishers) == 1
    assert distinguishers[0].data["status"] == "found"
    assert distinguishers[0].data["balanced_bits"] == [63]
    print(f"[TEST] Successfully found the {r}-round PRESENT integral distinguisher using {model_type.upper()}.")


def test_9_round_present_twosubset_integral():
    for model_type in ("milp", "sat"):
        run_9_round_present_twosubset_integral(model_type)


if __name__ == "__main__":
    test_9_round_present_twosubset_integral()
