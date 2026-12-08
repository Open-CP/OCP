import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from primitives.aes import AES_PERMUTATION
import attacks.attacks as attacks


# All expected results are from Sun, Wang, Wang. MILP-Aided Bit-Based Division Property for Primitives with
# Non-Bit-Permutation Linear Layers (ePrint 2016/811), which models MixColumns by copy-XOR as OCP does; the source of each
# case is given above it. OCP word w is the byte at row w%4, column w//4.
AES_INTEGRAL_TEST_CASES = [
    # Source: Sun, Wang, Wang, Supplementary Material C.3, "3-Round Integral Distinguisher with Data Complexity 2^8".
    {
        "name": "AES-3r-2^8",
        "rounds": 3,
        "active_bits": range(0, 8),
        "expected_balanced_bits": list(range(128)),
        "model_types": ("milp", "sat"),
    },
    # Source: Sun, Wang, Wang, Supplementary Material C.3, "4-Round Integral Distinguisher with Data Complexity 2^32" (one active diagonal).
    {
        "name": "AES-4r-2^32",
        "rounds": 4,
        "active_bits": list(range(0, 8)) + list(range(40, 48)) + list(range(80, 88)) + list(range(120, 128)),
        "expected_balanced_bits": list(range(128)),
        "model_types": ("milp", "sat"),
    },
    # Source: Sun, Wang, Wang, Supplementary Material C.3, "4-Round Integral Distinguisher with Data Complexity 2^127".
    # SAT takes about 2.5 minutes (MILP 52 s) and is not run.
    {
        "name": "AES-4r-2^127",
        "rounds": 4,
        "constant_bits": [127],
        "expected_balanced_bits": list(range(128)),
        "model_types": ("milp",),
    },
    # Source: Sun, Wang, Wang, Section 4.1 ("Applications to Some AES-like Block Ciphers"): with only the last bit constant,
    # no bit is balanced after five rounds.
    # MILP takes about 4.5 minutes (SAT about 3 minutes) and is not run.
    {
        "name": "AES-5r-2^127",
        "rounds": 5,
        "constant_bits": [127],
        "expected_balanced_bits": [],
        "model_types": ("sat",),
    },
]


def run_aes_twosubset_integral(test_case, model_type):
    rounds = test_case["rounds"]
    cipher = AES_PERMUTATION(r=rounds)
    config_model = {
        "model_type": model_type,
        "constant_bits": test_case.get("constant_bits"),
        "active_bits": test_case.get("active_bits"),
        "filename": str(ROOT / "files" / f"{rounds}round_AES_PERM_INTEGRAL_TWOSUBSET_E2E_{model_type}_model.{'lp' if model_type == 'milp' else 'cnf'}"),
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

    if not test_case["expected_balanced_bits"]:
        assert distinguishers == []
        print(f"[TEST] No {rounds}-round AES integral distinguisher using {model_type.upper()}, as expected.")
        return
    assert len(distinguishers) == 1
    assert distinguishers[0].data["status"] == "found"
    assert distinguishers[0].data["balanced_bits"] == test_case["expected_balanced_bits"]
    print(f"[TEST] Successfully found the {rounds}-round AES integral distinguisher using {model_type.upper()}.")


def test_aes_twosubset_integral():
    for test_case in AES_INTEGRAL_TEST_CASES:
        for model_type in test_case["model_types"]:
            run_aes_twosubset_integral(test_case, model_type)


if __name__ == "__main__":
    test_aes_twosubset_integral()
