import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from primitives.present import PRESENT_PERMUTATION, PRESENT_BLOCKCIPHER
import attacks.attacks as attacks


# Example: Test the known 9-round two-subset integral distinguisher for PRESENT.
# Source: Xiang et al. Applying MILP Method to Searching Integral Distinguishers Based on Division Property for 6 Lightweight
# Block Ciphers (ASIACRYPT 2016, ePrint 2016/857), Appendix E.9. OCP bit i is the specification bit 63-i, i.e. the i-th
# character of the paper's strings (written from bit 63 to bit 0), so the constant bits and the balanced bit are the paper's.
# The block cipher PRESENT-64/80 has the same expected result: the key is a constant, whose division property is 0, so the
# subkey XOR does not change the result.
def run_9_round_present_twosubset_integral(model_type, block_cipher):
    r = 9
    if block_cipher:
        cipher, label, cipher_name = PRESENT_BLOCKCIPHER(r=r, version=[64, 80]), "BC", "PRESENT-64/80 block cipher"
    else:
        cipher, label, cipher_name = PRESENT_PERMUTATION(r=r), "PERM", "PRESENT"
    config_model = {
        "model_type": model_type,
        "constant_bits": [60, 61, 62, 63],
        "filename": str(ROOT / "files" / f"9round_PRESENT_{label}_INTEGRAL_TWOSUBSET_E2E_{model_type}_model.{'lp' if model_type == 'milp' else 'cnf'}"),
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
    assert distinguishers[0].data["balanced_bits"] == [63]
    print(f"[TEST] Successfully found the {r}-round {cipher_name} integral distinguisher using {model_type.upper()}.")


def test_9_round_present_twosubset_integral():
    for block_cipher in (False, True):
        for model_type in ("milp", "sat"):
            run_9_round_present_twosubset_integral(model_type, block_cipher)


if __name__ == "__main__":
    test_9_round_present_twosubset_integral()
