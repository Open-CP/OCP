import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from primitives.led import LED_PERMUTATION
import attacks.attacks as attacks


# All expected results are from Sun, Wang, Wang. MILP-Aided Bit-Based Division Property for Primitives with
# Non-Bit-Permutation Linear Layers (ePrint 2016/811), which models MixColumns by copy-XOR as OCP does; the source of each
# case is given above it. All 64 output bits are balanced in each case.
# OCP word w is the nibble at row w%4, column w//4, and bit 0 of a nibble is its MSB, as in the paper.
LED_INTEGRAL_TEST_CASES = [
    # Source: Sun, Wang, Wang, Supplementary Material C.1, "3-Round Integral Distinguisher with Data Complexity 2^4" (and Table 4).
    {
        "name": "LED-3r-2^4",
        "rounds": 3,
        "active_bits": range(0, 4),
        "expected_balanced_bits": list(range(64)),
        "model_types": ("milp", "sat"),
    },
    # Source: Sun, Wang, Wang, Supplementary Material C.1, "4-Round Integral Distinguisher with Data Complexity 2^11" (and Table 4).
    # MILP takes about 20 minutes (SAT 7 s) and is not run.
    {
        "name": "LED-4r-2^11",
        "rounds": 4,
        "active_bits": list(range(0, 4)) + list(range(20, 24)) + list(range(40, 43)),
        "expected_balanced_bits": list(range(64)),
        "model_types": ("sat",),
    },
    # Source: Sun, Wang, Wang, Supplementary Material C.1, "5-Round Integral Distinguisher with Data Complexity 2^31" (and Table 4).
    # The paper does not state how it orders the nibbles, which matters only for this input. It is read column by column here;
    # read row by row, it also covers two diagonals except one bit, and all 64 bits are balanced as well.
    # SAT did not finish within 27 minutes (MILP 2 s) and is not run.
    {
        "name": "LED-5r-2^31",
        "rounds": 5,
        "active_bits": list(range(0, 4)) + list(range(12, 15)) + list(range(16, 24)) + list(range(36, 44)) + list(range(56, 64)),
        "expected_balanced_bits": list(range(64)),
        "model_types": ("milp",),
    },
]


def run_led_twosubset_integral(test_case, model_type):
    rounds = test_case["rounds"]
    cipher = LED_PERMUTATION(r=rounds)
    config_model = {
        "model_type": model_type,
        "active_bits": test_case["active_bits"],
        "filename": str(ROOT / "files" / f"{rounds}round_LED_PERM_INTEGRAL_TWOSUBSET_E2E_{model_type}_model.{'lp' if model_type == 'milp' else 'cnf'}"),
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
    assert distinguishers[0].data["balanced_bits"] == test_case["expected_balanced_bits"]
    print(f"[TEST] Successfully found the {rounds}-round LED integral distinguisher using {model_type.upper()}.")


def test_led_twosubset_integral():
    for test_case in LED_INTEGRAL_TEST_CASES:
        for model_type in test_case["model_types"]:
            run_led_twosubset_integral(test_case, model_type)


if __name__ == "__main__":
    test_led_twosubset_integral()
