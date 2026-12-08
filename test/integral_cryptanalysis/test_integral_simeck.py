import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from primitives.simeck import SIMECK_PERMUTATION
import attacks.attacks as attacks


# All expected results are from Xiang et al. Applying MILP Method to Searching Integral Distinguishers Based on Division Property
# for 6 Lightweight Block Ciphers (ASIACRYPT 2016, ePrint 2016/857), Appendix E; the source of each case is given above it.
# OCP bit i is the i-th character of the paper's strings. Table 1 of the paper counts one more round, since each distinguisher
# can be extended by one round; the rounds below are those of Appendix E.
SIMECK_INTEGRAL_TEST_CASES = [
    # Source: Xiang et al., Appendix E.6.
    {
        "name": "Simeck32-14r-c0",
        "version": 32,
        "rounds": 14,
        "constant_bits": {0},
        "expected_balanced_bits": [16, 17, 21, 22, 26, 27, 31],
        "model_types": ("milp", "sat"),
    },
    # Source: Xiang et al., Appendix E.7.
    {
        "name": "Simeck48-17r-c0",
        "version": 48,
        "rounds": 17,
        "constant_bits": {0},
        "expected_balanced_bits": [24, 28, 29, 43, 44],
        "model_types": ("milp", "sat"),
    },
    # Source: Xiang et al., Appendix E.8.
    {
        "name": "Simeck64-20r-c0",
        "version": 64,
        "rounds": 20,
        "constant_bits": {0},
        "expected_balanced_bits": [32, 33, 37, 59, 63],
        "model_types": ("milp", "sat"),
    },
]


def run_simeck_twosubset_integral(test_case, model_type):
    version = test_case["version"]
    rounds = test_case["rounds"]
    constant_bits = test_case["constant_bits"]
    expected_balanced_bits = test_case["expected_balanced_bits"]
    cipher = SIMECK_PERMUTATION(r=rounds, version=version)
    config_model = {
        "model_type": model_type,
        "constant_bits": sorted(constant_bits),
        "filename": str(ROOT / "files" / f"{rounds}round_SIMECK{version}_PERM_INTEGRAL_TWOSUBSET_E2E_{model_type}_model.{'lp' if model_type == 'milp' else 'cnf'}"),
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
    print(f"[TEST] Successfully found the {rounds}-round SIMECK{version} integral distinguisher using {model_type.upper()}.")


def test_simeck_twosubset_integral():
    for test_case in SIMECK_INTEGRAL_TEST_CASES:
        for model_type in test_case["model_types"]:
            run_simeck_twosubset_integral(test_case, model_type)


if __name__ == "__main__":
    test_simeck_twosubset_integral()
