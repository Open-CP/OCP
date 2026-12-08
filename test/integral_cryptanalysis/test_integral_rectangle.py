import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from primitives.rectangle import RECTANGLE_PERMUTATION
import attacks.attacks as attacks


# Source: Xiang et al. Applying MILP Method to Searching Integral Distinguishers Based on Division Property for 6 Lightweight
# Block Ciphers (ASIACRYPT 2016, ePrint 2016/857), Appendix E.10. OCP bit 16r+j is row r, column j of the specification, and the
# paper writes column 15 first, so the character p of row r in the paper is OCP bit 16r+15-p: the constant column 15 is OCP bits
# 15, 31, 47, 63, and the balanced bits "bbb?b?bbbbbbbbbb" (row 0) and "?????????????b?b" (row 1) are OCP bits 0-9, 11, 13-16, 18.
def run_9_round_rectangle_twosubset_integral(model_type):
    r = 9
    cipher = RECTANGLE_PERMUTATION(r=r)
    config_model = {
        "model_type": model_type,
        "constant_bits": [15, 31, 47, 63],
        "filename": str(ROOT / "files" / f"9round_RECTANGLE_PERM_INTEGRAL_TWOSUBSET_E2E_{model_type}_model.{'lp' if model_type == 'milp' else 'cnf'}"),
    }
    if model_type == "milp":  # polyhedron is a MILP tool
        config_model["model_params"] = {"RECTANGLE_Sbox": {"tool_type": "polyhedron"}}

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
    assert distinguishers[0].data["balanced_bits"] == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 13, 14, 15, 16, 18]
    print(f"[TEST] Successfully found the {r}-round RECTANGLE integral distinguisher using {model_type.upper()}.")


def test_9_round_rectangle_twosubset_integral():
    for model_type in ("milp", "sat"):
        run_9_round_rectangle_twosubset_integral(model_type)


if __name__ == "__main__":
    test_9_round_rectangle_twosubset_integral()
