import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from primitives.twine import TWINE_PERMUTATION
import attacks.attacks as attacks


# Source: Xiang et al. Applying MILP Method to Searching Integral Distinguishers Based on Division Property for 6 Lightweight
# Block Ciphers (ASIACRYPT 2016, ePrint 2016/857), Appendix E.12; OCP bit i is the i-th character of the paper's strings.
def run_16_round_twine_twosubset_integral(model_type):
    r = 16
    cipher = TWINE_PERMUTATION(r=r)
    config_model = {
        "model_type": model_type,
        "constant_bits": [0],
        "filename": str(ROOT / "files" / f"16round_TWINE_PERM_INTEGRAL_TWOSUBSET_E2E_{model_type}_model.{'lp' if model_type == 'milp' else 'cnf'}"),
    }
    if model_type == "milp":  # polyhedron is a MILP tool
        config_model["model_params"] = {"TWINE_Sbox": {"tool_type": "polyhedron"}}

    distinguishers = attacks.integral_attacks(
        cipher,
        goal="INTEGRAL_TWOSUBSET",
        constraints=["TWO_SUBSET_INIT"],
        objective_target="EXISTENCE",
        show_mode=1,
        config_model=config_model,
        config_solver={"solver": "DEFAULT", "solution_number": 1, "OutputFlag": 0},
    )

    expected_balanced_bits = [
        4, 5, 6, 7, 12, 13, 14, 15,
        20, 21, 22, 23, 28, 29, 30, 31,
        36, 37, 38, 39, 44, 45, 46, 47,
        52, 53, 54, 55, 60, 61, 62, 63,
    ]
    assert len(distinguishers) == 1
    assert distinguishers[0].data["status"] == "found"
    assert distinguishers[0].data["balanced_bits"] == expected_balanced_bits
    print(f"[TEST] Successfully found the {r}-round TWINE integral distinguisher using {model_type.upper()}.")


def test_16_round_twine_twosubset_integral():
    for model_type in ("milp", "sat"):
        run_16_round_twine_twosubset_integral(model_type)


if __name__ == "__main__":
    test_16_round_twine_twosubset_integral()
