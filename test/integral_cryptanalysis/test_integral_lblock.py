import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from primitives.lblock import LBLOCK_PERMUTATION
import attacks.attacks as attacks


# In both cases one bit of the left half is constant; OCP words 0-31 are the left half, from the MSB.
# The source of each case is given above it.
LBLOCK_INTEGRAL_TEST_CASES = [
    # Source: Xiang et al. Applying MILP Method to Searching Integral Distinguishers Based on Division Property for 6 Lightweight
    # Block Ciphers (ASIACRYPT 2016, ePrint 2016/857), Appendix E.11; OCP bit i is the i-th character of the paper's strings.
    {
        "name": "LBlock-16r-c0",
        "rounds": 16,
        "constant_bits": [0],
        "expected_balanced_bits": list(range(32, 64)),
        "model_types": ("milp", "sat"),
    },
    # Source: Eskandari et al. Finding Integral Distinguishers with Ease (SAC 2018, ePrint 2018/688), Appendix B.5, Eq. (18):
    # bit 34 constant, bits 2, 3, 30, 31 balanced. There s0-s31 is the right and s32-s63 the left half, nibble 0 is the least
    # significant one and bit 0 of a nibble is its MSB, so bit 32+4n+j is the OCP word 4(7-n)+j, and bit 4n+j the OCP word
    # 32+4(7-n)+j.
    # MILP did not finish within 15 minutes (SAT about 21 s) and is not run.
    {
        "name": "LBlock-17r-c30",
        "rounds": 17,
        "constant_bits": [30],
        "expected_balanced_bits": [34, 35, 62, 63],
        "model_types": ("sat",),
    },
]


def run_lblock_twosubset_integral(test_case, model_type):
    r = test_case["rounds"]
    cipher = LBLOCK_PERMUTATION(r=r)
    config_model = {
        "model_type": model_type,
        "constant_bits": test_case["constant_bits"],
        "filename": str(ROOT / "files" / f"{r}round_LBLOCK_PERM_INTEGRAL_TWOSUBSET_E2E_{model_type}_model.{'lp' if model_type == 'milp' else 'cnf'}"),
    }
    if model_type == "milp":  # polyhedron is a MILP tool
        config_model["model_params"] = {"LBlock_Sbox" + str(i): {"tool_type": "polyhedron"} for i in range(8)}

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
    print(f"[TEST] Successfully found the {r}-round LBlock integral distinguisher using {model_type.upper()}.")


def test_lblock_twosubset_integral():
    for test_case in LBLOCK_INTEGRAL_TEST_CASES:
        for model_type in test_case["model_types"]:
            run_lblock_twosubset_integral(test_case, model_type)


if __name__ == "__main__":
    test_lblock_twosubset_integral()
