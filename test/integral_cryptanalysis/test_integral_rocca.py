import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from primitives.rocca import ROCCA_AD_PERMUTATION
import attacks.attacks as attacks


# Consistency check, not literature results: represent_mode 0 (separate S-box, matrix and XOR layers) and
# represent_mode 1 (AESround) describe the same permutation, so they must give the same balanced bits.
# The state has 1024 bits, followed by 256 message bits per round; the message is constant here.
# Each input leaves some state bits unknown, so a model that loses division trails is detected.
ROCCA_INTEGRAL_TEST_CASES = [
    # Source: not from a paper. The two representations must agree; the number of balanced state bits (960) is OCP's own result.
    {
        "name": "Rocca-2r-2^2",
        "rounds": 2,
        "active_bits": range(0, 2),
        "expected_balanced_state_bits": 960,
        "model_types": ("milp", "sat"),
    },
    # Slow (about 7 minutes for the two modes with SAT, 10 minutes with MILP):
    # Source: not from a paper. The two representations must agree; the number of balanced state bits (864) is OCP's own result.
    # {
    #     "name": "Rocca-5r-2^8",
    #     "rounds": 5,
    #     "active_bits": range(0, 8),
    #     "expected_balanced_state_bits": 864,
    #     "model_types": ("sat",),
    # },
]


def run_rocca_twosubset_integral(test_case, represent_mode, model_type):
    rounds = test_case["rounds"]
    cipher = ROCCA_AD_PERMUTATION(r=rounds, represent_mode=represent_mode)
    config_model = {
        "model_type": model_type,
        "active_bits": test_case["active_bits"],
        "filename": str(ROOT / "files" / f"{rounds}round_ROCCA_AD_mode{represent_mode}_INTEGRAL_TWOSUBSET_E2E_{model_type}_model.{'lp' if model_type == 'milp' else 'cnf'}"),
    }

    distinguishers = attacks.integral_attacks(
        cipher,
        goal="INTEGRAL_TWOSUBSET",
        constraints=["TWO_SUBSET_INIT"],
        objective_target="EXISTENCE",
        show_mode=0,
        config_model=config_model,
        config_solver={"solver": "DEFAULT", "solution_number": 1, "OutputFlag": 0},
    )

    assert len(distinguishers) == 1
    assert distinguishers[0].data["status"] == "found"
    return distinguishers[0].data["balanced_bits"]


def test_rocca_twosubset_integral():
    for test_case in ROCCA_INTEGRAL_TEST_CASES:
        for model_type in test_case["model_types"]:
            balanced_bits = run_rocca_twosubset_integral(test_case, 0, model_type)
            assert len([b for b in balanced_bits if b < 1024]) == test_case["expected_balanced_state_bits"]
            assert run_rocca_twosubset_integral(test_case, 1, model_type) == balanced_bits
            print(f"[TEST] {test_case['name']}: represent_mode 0 and 1 give the same balanced bits using {model_type.upper()}.")


if __name__ == "__main__":
    test_rocca_twosubset_integral()
