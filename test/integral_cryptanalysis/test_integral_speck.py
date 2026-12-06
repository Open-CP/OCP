import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from primitives.speck import SPECK_PERMUTATION
import attacks.attacks as attacks


# The ModAdd model follows Sun, Wang, Liu, Wang. MILP-Aided Bit-Based Division Property for ARX-Based Block Cipher (ePrint 2016/1101).
# The rounds and data complexities (2^31 for SPECK32 and 2^45/2^61/2^93/2^125 for SPECK48-128, i.e. 1 or 3 constant bits)
# follow Sun, Wang, Wang, ASIACRYPT 2017 (ePrint 2017/860), Section 5.1, which does not give the bit positions:
# the constant bits and balanced bits below are OCP's own results.
SPECK_INTEGRAL_TEST_CASES = [
    {
        "name": "Speck32-6r-c26",
        "version": 32,
        "rounds": 6,
        "constant_bits": {26},
        "expected_balanced_bits": [15],
        "model_types": ("sat",),
    },
    {
        "name": "Speck48-6r-c40-41-42",
        "version": 48,
        "rounds": 6,
        "constant_bits": {40, 41, 42},
        "expected_balanced_bits": [23],
        "model_types": ("sat",),
    },
    {
        "name": "Speck64-6r-c56-57-58",
        "version": 64,
        "rounds": 6,
        "constant_bits": {56, 57, 58},
        "expected_balanced_bits": [31],
        "model_types": ("sat",),
    },
    {
        "name": "Speck96-6r-c88-89-90",
        "version": 96,
        "rounds": 6,
        "constant_bits": {88, 89, 90},
        "expected_balanced_bits": [47],
        "model_types": ("sat",),
    },
    {
        "name": "Speck128-6r-c120-121-122",
        "version": 128,
        "rounds": 6,
        "constant_bits": {120, 121, 122},
        "expected_balanced_bits": [63],
        "model_types": ("milp", "sat"),
    },
]


def run_speck_twosubset_integral(test_case, model_type):
    version = test_case["version"]
    rounds = test_case["rounds"]
    constant_bits = test_case["constant_bits"]
    expected_balanced_bits = test_case["expected_balanced_bits"]
    cipher = SPECK_PERMUTATION(r=rounds, version=version)
    config_model = {
        "model_type": model_type,
        "constant_bits": sorted(constant_bits),
        "filename": str(ROOT / "files" / f"{rounds}round_SPECK{version}_PERM_INTEGRAL_TWOSUBSET_E2E_{model_type}_model.{'lp' if model_type == 'milp' else 'cnf'}"),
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
    print(f"[TEST] Successfully found the {rounds}-round SPECK{version} integral distinguisher using {model_type.upper()}.")


def test_speck_twosubset_integral():
    for test_case in SPECK_INTEGRAL_TEST_CASES:
        for model_type in test_case["model_types"]:
            run_speck_twosubset_integral(test_case, model_type)


if __name__ == "__main__":
    test_speck_twosubset_integral()
