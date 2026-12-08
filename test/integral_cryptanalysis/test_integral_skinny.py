import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from primitives.skinny import SKINNY_PERMUTATION
import attacks.attacks as attacks


# OCP word w is the cell at row w//4, column w%4 (row by row, as in the SKINNY specification), and bit 0 of a cell is its MSB;
# with s-bit cells, word w is the bits s*w to s*w+s-1.
# The source of each expected result is given above its test case. "Zero-sum experiment" means: an independent SKINNY
# implementation (checked against OCP's full-round test vectors) sums the output over all values of the active cells, with the
# other cells and the round keys (rows 0-1) chosen at random; the expected balanced bits are exactly the bits that sum to zero
# in every trial. The experiment only confirms the balanced bits: a bit that sums to zero is not necessarily provable by the model.
# Each input leaves some output bits unknown, so a model that loses division trails is detected.
SKINNY_INTEGRAL_TEST_CASES = [
    # Source: Beierle et al. The SKINNY Family of Block Ciphers and Its Low-Latency Variant MANTIS (CRYPTO 2016, ePrint 2016/660),
    # Fig. 7, rounds 5 to 10: cell (1,0) active, cells (2,1) and (2,2) balanced. The figure is cell-based, so it holds for both
    # cell sizes; with s = 4, cell (1,0) (word 4) is the bits 16-19 and cells (2,1), (2,2) (words 9, 10) the bits 36-43.
    # OCP finds exactly these bits. Zero-sum experiment (64 trials): the same bits.
    {
        "name": "SKINNY64-6r-2^4",
        "version": 64,
        "rounds": 6,
        "active_bits": range(16, 20),
        "expected_balanced_bits": list(range(36, 44)),
        "model_types": ("milp", "sat"),
    },
    # Source: the same figure of Beierle et al. with s = 8: cell (1,0) is the bits 32-39 and cells (2,1), (2,2) the bits 72-87.
    # Bit 34 is OCP's own result, not in the paper: the bit-based model is finer than the cell-based figure.
    # Zero-sum experiment (64 trials): bits 33, 34 and 72-87. Bit 33 also sums to zero, but the model cannot prove it.
    {
        "name": "SKINNY128-6r-2^8",
        "version": 128,
        "rounds": 6,
        "active_bits": range(32, 40),
        "expected_balanced_bits": [34] + list(range(72, 88)),
        "model_types": ("milp", "sat"),
    },
]


def run_skinny_twosubset_integral(test_case, model_type):
    version = test_case["version"]
    rounds = test_case["rounds"]
    cipher = SKINNY_PERMUTATION(r=rounds, version=version)
    config_model = {
        "model_type": model_type,
        "active_bits": test_case["active_bits"],
        "filename": str(ROOT / "files" / f"{rounds}round_SKINNY{version}_PERM_INTEGRAL_TWOSUBSET_E2E_{model_type}_model.{'lp' if model_type == 'milp' else 'cnf'}"),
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
    print(f"[TEST] Successfully found the {rounds}-round SKINNY{version} integral distinguisher using {model_type.upper()}.")


def test_skinny_twosubset_integral():
    for test_case in SKINNY_INTEGRAL_TEST_CASES:
        for model_type in test_case["model_types"]:
            run_skinny_twosubset_integral(test_case, model_type)


if __name__ == "__main__":
    test_skinny_twosubset_integral()
