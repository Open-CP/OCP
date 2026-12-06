import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from primitives.skinny import SKINNY_PERMUTATION
import attacks.attacks as attacks


# The published SKINNY distinguishers use more precise models of the linear layer than copy-XOR, so they cannot serve
# as expected values: the balanced bits below are OCP's own results.
# Each input leaves some output bits unknown, so a model that loses division trails is detected.
SKINNY_INTEGRAL_TEST_CASES = [
    {
        "name": "SKINNY64-5r-2^4",
        "rounds": 5,
        "active_bits": range(0, 4),
        "expected_balanced_bits": [
            0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23,
            36, 37, 38, 39, 40, 41, 42, 43, 48, 49, 50, 51, 52, 53, 54, 55,
        ],
        "model_types": ("milp", "sat"),
    },
    {
        "name": "SKINNY64-7r-2^16",
        "rounds": 7,
        "active_bits": range(48, 64),
        "expected_balanced_bits": [
            0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29,
            32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
            48, 49, 52, 53, 56, 57, 60, 61,
        ],
        "model_types": ("milp", "sat"),
    },
]


def run_skinny_twosubset_integral(test_case, model_type):
    rounds = test_case["rounds"]
    cipher = SKINNY_PERMUTATION(r=rounds, version=64)
    config_model = {
        "model_type": model_type,
        "constant_bits": [b for b in range(64) if b not in test_case["active_bits"]],
        "filename": str(ROOT / "files" / f"{rounds}round_SKINNY64_PERM_INTEGRAL_TWOSUBSET_E2E_{model_type}_model.{'lp' if model_type == 'milp' else 'cnf'}"),
    }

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
    assert distinguishers[0].data["balanced_bits"] == test_case["expected_balanced_bits"]
    print(f"[TEST] Successfully found the {rounds}-round SKINNY64 integral distinguisher using {model_type.upper()}.")


def test_skinny_twosubset_integral():
    for test_case in SKINNY_INTEGRAL_TEST_CASES:
        for model_type in test_case["model_types"]:
            run_skinny_twosubset_integral(test_case, model_type)


if __name__ == "__main__":
    test_skinny_twosubset_integral()
