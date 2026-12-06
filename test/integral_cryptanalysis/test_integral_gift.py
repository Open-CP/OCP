import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from primitives.gift import GIFT_PERMUTATION
import attacks.attacks as attacks


# The 9-round distinguisher follows Banik et al. GIFT: A Small Present (CHES 2017, ePrint 2017/622), Section 4.2:
# only plaintext bit 2 is constant and the bits 4i, 4i+1 of the output are balanced ((UUBB)^16).
# OCP word w is the specification bit 63-w, so the constant bit is 61 and the balanced bits are 4i+2, 4i+3.
GIFT_INTEGRAL_TEST_CASES = [
    {
        "name": "GIFT64-9r-c61",
        "rounds": 9,
        "constant_bits": [61],
        "expected_balanced_bits": [b for i in range(16) for b in (4 * i + 2, 4 * i + 3)],
        "model_types": ("milp", "sat"),
    },
]


def run_gift_twosubset_integral(test_case, model_type):
    rounds = test_case["rounds"]
    cipher = GIFT_PERMUTATION(r=rounds, version=64)
    config_model = {
        "model_type": model_type,
        "constant_bits": test_case["constant_bits"],
        "filename": str(ROOT / "files" / f"{rounds}round_GIFT64_PERM_INTEGRAL_TWOSUBSET_E2E_{model_type}_model.{'lp' if model_type == 'milp' else 'cnf'}"),
    }
    if model_type == "milp":  # polyhedron is a MILP tool
        config_model["model_params"] = {"GIFT_Sbox": {"tool_type": "polyhedron"}}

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
    print(f"[TEST] Successfully found the {rounds}-round GIFT64 integral distinguisher using {model_type.upper()}.")


def test_gift_twosubset_integral():
    for test_case in GIFT_INTEGRAL_TEST_CASES:
        for model_type in test_case["model_types"]:
            run_gift_twosubset_integral(test_case, model_type)


if __name__ == "__main__":
    test_gift_twosubset_integral()
