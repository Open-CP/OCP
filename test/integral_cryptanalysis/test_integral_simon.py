import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from primitives.simon import SIMON_PERMUTATION
import attacks.attacks as attacks


# All expected results are from Xiang et al. Applying MILP Method to Searching Integral Distinguishers Based on Division Property
# for 6 Lightweight Block Ciphers (ASIACRYPT 2016, ePrint 2016/857), Appendix E; the source of each case is given above it.
# OCP bit i is the i-th character of the paper's strings. Table 1 of the paper counts one more round, since each distinguisher
# can be extended by one round; the rounds below are those of Appendix E.
SIMON_INTEGRAL_TEST_CASES = [
    # Source: Xiang et al., Appendix E.1.
    {
        "name": "Simon32-13r-c0",
        "version": 32,
        "rounds": 13,
        "constant_bits": {0},
        "expected_balanced_bits": list(range(16, 32)),
        "model_types": ("milp", "sat"),
    },
    # Source: Xiang et al., Appendix E.2.
    {
        "name": "Simon48-15r-c0",
        "version": 48,
        "rounds": 15,
        "constant_bits": {0},
        "expected_balanced_bits": list(range(24, 48)),
        "model_types": ("sat",),
    },
    # Slow (about 13, 5 and 8 minutes with SAT):
    # Source: Xiang et al., Appendix E.3.
    # {
    #     "name": "Simon64-17r-c0",
    #     "version": 64,
    #     "rounds": 17,
    #     "constant_bits": {0},
    #     "expected_balanced_bits": [
    #         32, 33, 34, 35, 36, 37, 38, 39,
    #         40, 41, 42, 48, 54, 55, 56, 57,
    #         58, 59, 60, 61, 62, 63,
    #     ],
    #     "model_types": ("sat",),
    # },
    # Source: Xiang et al., Appendix E.4.
    # {
    #     "name": "Simon96-21r-c0",
    #     "version": 96,
    #     "rounds": 21,
    #     "constant_bits": {0},
    #     "expected_balanced_bits": [48, 50, 55, 89, 94],
    #     "model_types": ("sat",),
    # },
    # Source: Xiang et al., Appendix E.5.
    # {
    #     "name": "Simon128-25r-c0",
    #     "version": 128,
    #     "rounds": 25,
    #     "constant_bits": {0},
    #     "expected_balanced_bits": [64, 66, 126],
    #     "model_types": ("sat",),
    # },
]


def run_simon_twosubset_integral(test_case, model_type):
    version = test_case["version"]
    rounds = test_case["rounds"]
    constant_bits = test_case["constant_bits"]
    expected_balanced_bits = test_case["expected_balanced_bits"]
    cipher = SIMON_PERMUTATION(r=rounds, version=version)
    config_model = {
        "model_type": model_type,
        "constant_bits": sorted(constant_bits),
        "filename": str(ROOT / "files" / f"{rounds}round_SIMON{version}_PERM_INTEGRAL_TWOSUBSET_E2E_{model_type}_model.{'lp' if model_type == 'milp' else 'cnf'}"),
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
    assert distinguishers[0].data["balanced_bits"] == expected_balanced_bits
    print(f"[TEST] Successfully found the {rounds}-round SIMON{version} integral distinguisher using {model_type.upper()}.")


def test_simon_twosubset_integral():
    for test_case in SIMON_INTEGRAL_TEST_CASES:
        for model_type in test_case["model_types"]:
            run_simon_twosubset_integral(test_case, model_type)


if __name__ == "__main__":
    test_simon_twosubset_integral()
