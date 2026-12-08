import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from primitives.ascon import ASCON_PERMUTATION
import attacks.attacks as attacks


# All expected results are from Ghosh, Dunkelman. Automatic Search for Bit-based Division Property (LATINCRYPT 2021,
# ePrint 2021/965); the source of each case is given above it. The paper does not say how it models the linear layer, but the
# authors' code (Ascon_SAT/Linear_layer.py) copies each bit three times and XORs three copies, which is equivalent to OCP's
# represent_mode 0 (three copies and two 2-input XORs). represent_mode 1 uses N_XOR, which has no integral model.
# There a state bit (k, l) is row k, column l, and column 0 is the MSB of the row, as in OCP: (k, l) is OCP bit 64*k+l.
ASCON_INTEGRAL_TEST_CASES = [
    # Source: Ghosh, Dunkelman, Section 6 and Table 8: 5 rounds, the 12 active bits (0..4, 0), (0..4, 1), (0, 2), (1, 2), and
    # 2 balanced bits. The paper does not give the balanced bits; their positions (row 2, columns 3 and 61) are OCP's own result.
    # MILP did not finish within 20 minutes (SAT about 5 minutes) and is not run.
    {
        "name": "ASCON-5r-2^12",
        "rounds": 5,
        "active_bits": [0, 1, 2, 64, 65, 66, 128, 129, 192, 193, 256, 257],
        "expected_balanced_bits": [131, 189],
        "model_types": ("sat",),
    },
]


def run_ascon_twosubset_integral(test_case, model_type):
    rounds = test_case["rounds"]
    cipher = ASCON_PERMUTATION(r=rounds)
    config_model = {
        "model_type": model_type,
        "active_bits": test_case["active_bits"],
        "filename": str(ROOT / "files" / f"{rounds}round_ASCON_PERM_INTEGRAL_TWOSUBSET_E2E_{model_type}_model.{'lp' if model_type == 'milp' else 'cnf'}"),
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
    print(f"[TEST] Successfully found the {rounds}-round ASCON integral distinguisher using {model_type.upper()}.")


def test_ascon_twosubset_integral():
    for test_case in ASCON_INTEGRAL_TEST_CASES:
        for model_type in test_case["model_types"]:
            run_ascon_twosubset_integral(test_case, model_type)


if __name__ == "__main__":
    test_ascon_twosubset_integral()
