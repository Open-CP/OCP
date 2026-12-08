import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from primitives.knot import KNOT_PERMUTATION
import attacks.attacks as attacks


# All expected results are from Ghosh, Dunkelman. Automatic Search for Bit-based Division Property (ePrint 2021/965); the
# source of each case is given above it. There a state bit (k, l) is row k, column l (row 3 is the S-box MSB),
# the columns rotate the other way, and r rounds end before the last ShiftRow. OCP word w is row w // cols,
# column w % cols; mirroring the columns maps a constant bit (k, l) to cols*k + (-l mod cols), and a balanced bit
# (k, l) to cols*k + ((c_k - l) mod cols) after OCP's final ShiftRow, with the row offsets c_k.
# MILP needs more than 9 hours for the first case, with the same result, and is not run.
KNOT_INTEGRAL_TEST_CASES = [
    # Source: Ghosh, Dunkelman, Appendix A.1, Table 12, first row: constant (0,0), (1,0), balanced row-2 bits 16 and 56.
    {
        "name": "KNOT256-17r-c(0,0)(1,0)",
        "version": (256, 'AEAD'),
        "rounds": 17,
        "constant_bits": [0, 64],
        "expected_balanced_bits": [144, 184],
        "model_types": ("sat",),
    },
    # Source: Ghosh, Dunkelman, Appendix A.1, the balanced bits listed for a^0 = in_(3,0) (only bit (3,0) constant).
    {
        "name": "KNOT256-17r-c(3,0)",
        "version": (256, 'AEAD'),
        "rounds": 17,
        "constant_bits": [192],
        "expected_balanced_bits": [
            0, 6, 7, 8, 14, 15, 16, 23, 24, 31, 32, 39, 40, 47, 48, 54, 55, 56, 63, 64,
            65, 71, 72, 73, 79, 80, 81, 88, 89, 95, 96, 97, 103, 104, 105, 111, 112, 113, 119, 120,
            121, 128, 134, 135, 136, 142, 143, 144, 150, 151, 152, 158, 159, 160, 166, 167, 168, 174, 175, 176,
            182, 183, 184, 190, 191, 192, 193, 199, 200, 201, 207, 208, 209, 215, 216, 217, 223, 224, 225, 231,
            232, 233, 239, 240, 241, 247, 248, 249, 255,
        ],
        "model_types": ("sat",),
    },
]


def run_knot_twosubset_integral(test_case, model_type):
    version = test_case["version"]
    rounds = test_case["rounds"]
    cipher = KNOT_PERMUTATION(r=rounds, version=version)
    config_model = {
        "model_type": model_type,
        "constant_bits": test_case["constant_bits"],
        "filename": str(ROOT / "files" / f"{rounds}round_KNOT{version[0]}_PERM_INTEGRAL_TWOSUBSET_E2E_{model_type}_model.{'lp' if model_type == 'milp' else 'cnf'}"),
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
    print(f"[TEST] Successfully found the {rounds}-round KNOT{version[0]} integral distinguisher using {model_type.upper()}.")


def test_knot_twosubset_integral():
    for test_case in KNOT_INTEGRAL_TEST_CASES:
        for model_type in test_case["model_types"]:
            run_knot_twosubset_integral(test_case, model_type)


if __name__ == "__main__":
    test_knot_twosubset_integral()
