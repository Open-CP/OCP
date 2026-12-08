import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from primitives.speck import SPECK_PERMUTATION, SPECK_BLOCKCIPHER
import attacks.attacks as attacks


# The ModAdd model follows Sun, Wang, Liu, Wang. MILP-Aided Bit-Based Division Property for ARX-Based Block Cipher (ePrint 2016/1101).
# The expected results are from Hu, Yap. Perfect Monomial Prediction for Modular Addition (ePrint 2024/1335), Table 2. Its rows
# marked with a blue square are detectable with the two-subset division property of Sun, Wang, Wang (ASIACRYPT 2017, ePrint
# 2017/860), which decomposes the modular addition as OCP does; their data complexities 2^31/2^45/2^61/2^93/2^125 are those of
# Sun, Wang, Wang, Section 5.1. The paper writes the constant bits (the complement of the active bits), and its balanced bit n-1
# is the last bit of the left word, as in OCP. The source of each case is given above it. A case with "key_size" runs the block
# cipher SPECK<version>/<key_size>: the key is a constant, so its expected result is that of the same case on the permutation.
SPECK_INTEGRAL_TEST_CASES = [
    # Source: Hu, Yap, Table 2, row "Speck-32, complement of {26} -6R-> {15}" (blue square, detectable with Sun, Wang, Wang).
    {
        "name": "Speck32-6r-c26",
        "version": 32,
        "rounds": 6,
        "constant_bits": {26},
        "expected_balanced_bits": [15],
        "model_types": ("milp", "sat"),
    },
    # Source: the case Speck32-6r-c26 on the block cipher SPECK32/64. The key is a constant, whose division property is 0, so the
    # subkey XOR does not change the result.
    {
        "name": "Speck32-6r-c26-BC",
        "version": 32,
        "key_size": 64,
        "rounds": 6,
        "constant_bits": {26},
        "expected_balanced_bits": [15],
        "model_types": ("milp", "sat"),
    },
    # Source: Hu, Yap, Table 2, row "Speck-48, complement of {40, 41, 42} -6R-> {23}" (blue square, detectable with Sun, Wang, Wang).
    {
        "name": "Speck48-6r-c40-41-42",
        "version": 48,
        "rounds": 6,
        "constant_bits": {40, 41, 42},
        "expected_balanced_bits": [23],
        "model_types": ("milp", "sat"),
    },
    # Source: Hu, Yap, Table 2, row "Speck-64, complement of {56, 57, 58} -6R-> {31}" (blue square, detectable with Sun, Wang, Wang).
    {
        "name": "Speck64-6r-c56-57-58",
        "version": 64,
        "rounds": 6,
        "constant_bits": {56, 57, 58},
        "expected_balanced_bits": [31],
        "model_types": ("milp", "sat"),
    },
    # Source: Hu, Yap, Table 2, row "Speck-96, complement of {88, 89, 90} -6R-> {47}" (blue square, detectable with Sun, Wang, Wang).
    {
        "name": "Speck96-6r-c88-89-90",
        "version": 96,
        "rounds": 6,
        "constant_bits": {88, 89, 90},
        "expected_balanced_bits": [47],
        "model_types": ("milp", "sat"),
    },
    # Source: Hu, Yap, Table 2, row "Speck-128, complement of {120, 121, 122} -6R-> {63}" (blue square, detectable with Sun, Wang, Wang).
    {
        "name": "Speck128-6r-c120-121-122",
        "version": 128,
        "rounds": 6,
        "constant_bits": {120, 121, 122},
        "expected_balanced_bits": [63],
        "model_types": ("milp", "sat"),
    },
    # Source: Hu, Yap, Table 2, row "Speck-32, complement of {25} -6R-> {15}" (orange square): detectable with the three-subset
    # variant of Hu, Wang (CT-RSA 2019, ePrint 2018/1187), not with the two-subset division property. OCP finds no balanced bit.
    {
        "name": "Speck32-6r-c25",
        "version": 32,
        "rounds": 6,
        "constant_bits": {25},
        "expected_balanced_bits": [],
        "model_types": ("milp", "sat"),
    },
]


def run_speck_twosubset_integral(test_case, model_type):
    version = test_case["version"]
    rounds = test_case["rounds"]
    constant_bits = test_case["constant_bits"]
    expected_balanced_bits = test_case["expected_balanced_bits"]
    key_size = test_case.get("key_size")
    if key_size is None:
        cipher, label, cipher_name = SPECK_PERMUTATION(r=rounds, version=version), "PERM", f"SPECK{version}"
    else:
        cipher, label, cipher_name = SPECK_BLOCKCIPHER(r=rounds, version=[version, key_size]), "BC", f"SPECK{version}/{key_size} block cipher"
    config_model = {
        "model_type": model_type,
        "constant_bits": sorted(constant_bits),
        "filename": str(ROOT / "files" / f"{rounds}round_SPECK{version}_{label}_INTEGRAL_TWOSUBSET_E2E_{model_type}_model.{'lp' if model_type == 'milp' else 'cnf'}"),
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

    if not expected_balanced_bits:
        assert distinguishers == []
        print(f"[TEST] No {rounds}-round {cipher_name} integral distinguisher using {model_type.upper()}, as expected.")
        return
    assert len(distinguishers) == 1
    assert distinguishers[0].data["status"] == "found"
    assert distinguishers[0].data["balanced_bits"] == expected_balanced_bits
    print(f"[TEST] Successfully found the {rounds}-round {cipher_name} integral distinguisher using {model_type.upper()}.")


def test_speck_twosubset_integral():
    for test_case in SPECK_INTEGRAL_TEST_CASES:
        for model_type in test_case["model_types"]:
            run_speck_twosubset_integral(test_case, model_type)


if __name__ == "__main__":
    test_speck_twosubset_integral()
