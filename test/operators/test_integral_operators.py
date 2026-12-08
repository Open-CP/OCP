import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import variables.variables as var
from operators.operators import Shift, Equal, Rot, CopyOperator
from operators.Sbox import Sbox, AES_Sbox
from operators.AESround import AESround
from operators.boolean_operators import AND, OR, XOR, NOT, ConstantXOR
from operators.modular_operators import ModAdd
from operators.matrix import Matrix, GF2Linear_Trans
import tools.milp_search as milp_search
import tools.sat_search as sat_search
from tools.model_constraints import gen_predefined_constraints
import solving.solving as solving

FILES_DIR = ROOT / "files"
FILES_DIR.mkdir(parents=True, exist_ok=True)
MODEL_TYPES = ("milp", "sat")


# Exhaustive checks of the INTEGRAL_TWOSUBSET operator models on small word sizes.
# A trail k -> u is valid iff the ANF of pi_u(f(x)) has a monomial x^v with v >= k; for each
# input k the minimal reachable outputs u from the ANF are compared with those of the MILP and the SAT model.
# The copy-XOR model of a linear layer is conservative, so it is checked twice: its trails must equal
# those of the copy-XOR rule (a perfect matching between the active input and output bits), and they
# must cover every exact trail, so that no bit is wrongly reported balanced.
# Bit 0 of a word is its most significant bit, as in the OCP model variables.


def int_to_bits(value, n):
    return [(value >> (n - 1 - i)) & 1 for i in range(n)]


def bits_to_int(bits):
    value = 0
    for b in bits:
        value = (value << 1) | b
    return value


def minimal_masks(masks):
    return frozenset(u for u in masks if not any(w != u and (w & u) == w for w in masks))


def exact_trails(func, n_in, n_out):
    """Minimal outputs per input k, from the ANF of the reference function func (n_in bits -> n_out bits)."""
    outputs = [func(x) for x in range(2 ** n_in)]
    anf_terms = []
    for u in range(2 ** n_out):
        table = [1 if (y & u) == u else 0 for y in outputs]
        for i in range(n_in):  # Mobius transform
            for x in range(2 ** n_in):
                if (x >> i) & 1:
                    table[x] ^= table[x ^ (1 << i)]
        anf_terms.append([t for t in range(2 ** n_in) if table[t]])
    return {k: minimal_masks([u for u in range(2 ** n_out) if any((t & k) == k for t in anf_terms[u])]) for k in range(2 ** n_in)}


def fix_bits(names, value, model_type):
    """Constraints fixing the bits ``names`` to the integer ``value``."""
    bits = int_to_bits(value, len(names))
    if model_type == 'sat':
        return [name if bit else f"-{name}" for name, bit in zip(names, bits)]
    return [f"{name} = {bit}" for name, bit in zip(names, bits)]


def solve_model(constraints, name, model_type, solution_number=1, trail_var_names=None):
    """Solve the constraints and return ``(solutions, solver status)``."""
    config_solver = {"solution_number": solution_number, "solver_params": {"OutputFlag": 0}}
    if model_type == 'sat':
        filename = str(FILES_DIR / f"sat_{name}.cnf")
        config_solver["trail_var_names"] = trail_var_names
        model = sat_search.write_sat_model(constraints=constraints, filename=filename)
        solutions = solving.solve_sat(filename, model["variable_map"], config_solver)
    else:
        filename = str(FILES_DIR / f"milp_{name}.lp")
        milp_search.write_milp_model(constraints=constraints, filename=filename)
        solutions = solving.solve_milp(filename, config_solver)
    return solutions, config_solver["solver_status"]


def model_reach(op, in_names, out_names, model_type, extra_constraints=(), solution_number=1000000):
    """All outputs per input k, from all solutions of the operator's model."""
    constraints = op.generate_model(model_type=model_type) + list(extra_constraints)
    solutions, status = solve_model(constraints, f"{op.ID}_{op.model_version}", model_type, solution_number, in_names + out_names)
    assert status in ("SAT", "UNSAT"), status
    assert solution_number == 1 or len(solutions) < solution_number
    reach = defaultdict(set)
    for sol in solutions:
        k = bits_to_int([int(round(sol[v])) for v in in_names])
        reach[k].add(bits_to_int([int(round(sol[v])) for v in out_names]))
    return reach


def check_reference(op, func, in_sizes, out_sizes):
    """The reference function must equal OCP's own python implementation of the operator on every input."""
    namespace = {}
    unique = getattr(op, "generate_implementation_header_unique", None)
    for header in (unique('python') if unique else None, op.generate_implementation_header('python')):
        if header:
            exec("\n".join(header), namespace)
    code = "\n".join(op.generate_implementation('python', unroll=True))
    n_in = sum(in_sizes)
    inputs = range(2 ** n_in) if n_in <= 16 else [random.getrandbits(n_in) for _ in range(1000)]
    for x in inputs:
        shift = n_in
        for v, size in zip(op.input_vars, in_sizes):
            shift -= size
            namespace[v.ID] = (x >> shift) & (2 ** size - 1)
        exec(code, namespace)
        y = 0
        for v, size in zip(op.output_vars, out_sizes):
            y = (y << size) | namespace[v.ID]
        assert y == func(x), (op.ID, x, y, func(x))


def check_exact(op, func, in_names, out_names, in_sizes, out_sizes):
    op.model_version = op.__class__.__name__ + "_INTEGRAL_TWOSUBSET"
    check_reference(op, func, in_sizes, out_sizes)
    expected = exact_trails(func, len(in_names), len(out_names))
    reach = {model_type: model_reach(op, in_names, out_names, model_type) for model_type in MODEL_TYPES}
    assert reach["milp"] == reach["sat"], op.ID
    for k in expected:
        got = minimal_masks(reach["sat"][k])
        assert got == expected[k], (op.ID, k, sorted(got), sorted(expected[k]))


def bit_matrix_of(func, n_in, n_out):
    """Bit matrix M (rows = output bits, columns = input bits, bit 0 = MSB) of an affine function."""
    columns = [int_to_bits(func(1 << (n_in - 1 - j)) ^ func(0), n_out) for j in range(n_in)]
    return [[columns[j][i] for j in range(n_in)] for i in range(n_out)]


def has_perfect_matching(mat, k, u, n_in, n_out):
    """Copy-XOR rule: k -> u is kept iff the active input bits and the active output bits can be
    paired one to one along the 1 entries of mat."""
    ins = [j for j in range(n_in) if (k >> (n_in - 1 - j)) & 1]
    outs = [i for i in range(n_out) if (u >> (n_out - 1 - i)) & 1]
    if len(ins) != len(outs):
        return False
    match = {}  # output bit -> input bit

    def augment(j, seen):
        for i in outs:
            if mat[i][j] == 1 and i not in seen:
                seen.add(i)
                if i not in match or augment(match[i], seen):
                    match[i] = j
                    return True
        return False
    return all(augment(j, set()) for j in ins)


def check_copy_xor(op, func, in_names, out_names, in_sizes, out_sizes, check_impl=True):
    op.model_version = op.__class__.__name__ + "_INTEGRAL_TWOSUBSET"
    if check_impl:
        check_reference(op, func, in_sizes, out_sizes)
    n_in, n_out = len(in_names), len(out_names)
    mat = bit_matrix_of(func, n_in, n_out)
    # 1. Both models keep exactly the trails of the copy-XOR rule.
    for model_type in MODEL_TYPES:
        reach = model_reach(op, in_names, out_names, model_type)
        for k in range(2 ** n_in):
            rule = {u for u in range(2 ** n_out) if has_perfect_matching(mat, k, u, n_in, n_out)}
            assert reach[k] == rule, (op.ID, model_type, k, sorted(reach[k]), sorted(rule))
    # 2. Every exact trail is covered, so the models never report a wrongly balanced bit.
    extra = check_covers_exact(op, reach, exact_trails(func, n_in, n_out))
    print(f"[INFO] {op.ID}: copy-XOR keeps {extra} minimal trails that are not exact division trails.")


def check_covers_exact(op, reach, expected):
    """Every exact trail must be covered by the model; return the number of extra minimal trails it keeps."""
    extra = 0
    for k in expected:
        got = minimal_masks(reach[k])
        for u in expected[k]:
            assert any((w & u) == w for w in got), (op.ID, k, u, sorted(got))
        extra += len(got - expected[k])
    return extra


def gf_mul(a, b, poly, m):
    """Multiplication in GF(2^m) modulo x^m + poly, written independently of operators/matrix.py."""
    r = 0
    for i in range(m):
        if (b >> i) & 1:
            r ^= a << i
    for d in range(2 * m - 2, m - 1, -1):
        if (r >> d) & 1:
            r ^= ((1 << m) | poly) << (d - m)
    return r


def word_matrix_func(mat, m, poly=None):
    """out word i = sum_j mat[i][j] * in word j (over GF(2) when poly is None, else over GF(2^m))."""
    n = len(mat)
    def func(x):
        words = [(x >> (m * (n - 1 - j))) & (2 ** m - 1) for j in range(n)]
        y = 0
        for i in range(n):
            w = 0
            for j in range(n):
                if poly is None:
                    w ^= words[j] if mat[i][j] else 0
                else:
                    w ^= gf_mul(words[j], mat[i][j], poly, m)
            y = (y << m) | w
        return y
    return func


def bit_matrix_func(mat, constants=None):
    """out bit i = XOR of the input bits j with mat[i][j] = 1 (plus constants[i])."""
    n = len(mat)
    def func(x):
        bits = int_to_bits(x, n)
        out = [sum(mat[i][j] & bits[j] for j in range(n)) % 2 for i in range(n)]
        if constants is not None:
            out = [o ^ (constants[i] or 0) for i, o in enumerate(out)]
        return bits_to_int(out)
    return func


def matrix_names(op):
    in_names = sum((op.get_var_model("in", j) for j in range(len(op.input_vars))), [])
    out_names = sum((op.get_var_model("out", i) for i in range(len(op.output_vars))), [])
    return in_names, out_names


def test_and():
    # Existing AND model, as a check of the harness itself.
    n = 3
    op = AND([var.Variable(n, ID="in0"), var.Variable(n, ID="in1")], [var.Variable(n, ID="out")], ID="AND")
    check_exact(op, lambda x: (x >> n) & x & (2 ** n - 1),
                op.get_var_model("in", 0) + op.get_var_model("in", 1), op.get_var_model("out", 0), [n, n], [n])
    print("[TEST] AND model matches the exhaustive division trails (harness check).")


def test_or():
    n = 3
    op = OR([var.Variable(n, ID="in0"), var.Variable(n, ID="in1")], [var.Variable(n, ID="out")], ID="OR")
    check_exact(op, lambda x: ((x >> n) | x) & (2 ** n - 1),
                op.get_var_model("in", 0) + op.get_var_model("in", 1), op.get_var_model("out", 0), [n, n], [n])
    print("[TEST] OR model matches the exhaustive division trails.")


def test_not():
    for n in (3, 4):
        op = NOT([var.Variable(n, ID="in0")], [var.Variable(n, ID="out")], ID=f"NOT_{n}")
        check_exact(op, lambda x: x ^ (2 ** n - 1), op.get_var_model("in", 0), op.get_var_model("out", 0), [n], [n])
    print("[TEST] NOT model matches the exhaustive division trails.")


def test_constant_xor():
    for n, c in ((3, 0x0), (3, 0x5), (4, 0xa), (4, 0xf)):
        op = ConstantXOR([var.Variable(n, ID="in0")], [var.Variable(n, ID="out")], [[c]], round=1, ID=f"ConstantXOR_{n}_{c}")
        check_exact(op, lambda x: x ^ c, op.get_var_model("in", 0), op.get_var_model("out", 0), [n], [n])
    print("[TEST] ConstantXOR model matches the exhaustive division trails.")


def test_shift():
    for n in (3, 4):
        for direction in ('l', 'r'):
            for s in range(1, n):
                op = Shift([var.Variable(n, ID="in0")], [var.Variable(n, ID="out")], direction, s, ID=f"Shift_{n}_{direction}{s}")
                func = (lambda x: (x << s) & (2 ** n - 1)) if direction == 'l' else (lambda x: x >> s)
                check_exact(op, func, op.get_var_model("in", 0), op.get_var_model("out", 0), [n], [n])
    print("[TEST] Shift model matches the exhaustive division trails (both directions, all amounts).")


def test_equal():
    n = 3
    op = Equal([var.Variable(n, ID="in0")], [var.Variable(n, ID="out")], ID="Equal")
    check_exact(op, lambda x: x, op.get_var_model("in", 0), op.get_var_model("out", 0), [n], [n])
    print("[TEST] Equal model matches the exhaustive division trails.")


def test_rot():
    n = 4
    for direction in ('l', 'r'):
        for s in range(1, n):
            op = Rot([var.Variable(n, ID="in0")], [var.Variable(n, ID="out")], direction, s, ID=f"Rot_{direction}{s}")
            left = s if direction == 'l' else n - s
            check_exact(op, lambda x: ((x << left) | (x >> (n - left))) & (2 ** n - 1), op.get_var_model("in", 0), op.get_var_model("out", 0), [n], [n])
    print("[TEST] Rot model matches the exhaustive division trails (both directions, all amounts).")


def test_copy():
    n = 2
    for branches in (2, 3, 4):
        op = CopyOperator([var.Variable(n, ID="in0")], [var.Variable(n, ID=f"out{j}") for j in range(branches)], ID=f"Copy_{branches}")
        out_names = sum((op.get_var_model("out", j) for j in range(branches)), [])
        check_exact(op, lambda x: sum(x << (n * j) for j in range(branches)), op.get_var_model("in", 0), out_names, [n], [n] * branches)
    print("[TEST] CopyOperator model matches the exhaustive division trails (2, 3 and 4 branches).")


def test_xor():
    n = 3
    op = XOR([var.Variable(n, ID="in0"), var.Variable(n, ID="in1")], [var.Variable(n, ID="out")], ID="XOR")
    check_exact(op, lambda x: ((x >> n) ^ x) & (2 ** n - 1),
                op.get_var_model("in", 0) + op.get_var_model("in", 1), op.get_var_model("out", 0), [n, n], [n])
    print("[TEST] XOR model matches the exhaustive division trails.")


def test_modadd():
    # The carry chain is decomposed into COPY, AND and XOR, which may keep trails that are not exact.
    for n in (1, 2, 3, 4):
        op = ModAdd([var.Variable(n, ID="in0"), var.Variable(n, ID="in1")], [var.Variable(n, ID="out")], ID=f"ModAdd_{n}")
        op.model_version = "ModAdd_INTEGRAL_TWOSUBSET"
        func = lambda x: ((x >> n) + x) & (2 ** n - 1)
        check_reference(op, func, [n, n], [n])
        in_names, out_names = op.get_var_model("in", 0) + op.get_var_model("in", 1), op.get_var_model("out", 0)
        reach = {model_type: model_reach(op, in_names, out_names, model_type) for model_type in MODEL_TYPES}
        assert reach["milp"] == reach["sat"], op.ID
        extra = check_covers_exact(op, reach["sat"], exact_trails(func, 2 * n, n))
        print(f"[INFO] {op.ID}: the decomposition keeps {extra} minimal trails that are not exact division trails.")
    print("[TEST] ModAdd MILP and SAT models agree and cover all exact division trails.")


def clause_trails(op, in_names, out_names):
    """Minimal outputs per input k of a SAT model without auxiliary variables, by evaluating its clauses on all points."""
    n_in, names = len(in_names), in_names + out_names
    points = np.arange(2 ** len(names))
    valid = np.ones(len(points), dtype=bool)
    for clause in op.generate_model(model_type='sat'):
        satisfied = np.zeros(len(points), dtype=bool)
        for literal in clause.split():
            satisfied |= ((points >> (len(names) - 1 - names.index(literal.lstrip("-")))) & 1) == (0 if literal.startswith("-") else 1)
        valid &= satisfied
    reach = valid.reshape(2 ** n_in, -1)
    return {k: minimal_masks([int(u) for u in np.flatnonzero(reach[k])]) for k in range(2 ** n_in)}


def test_sbox():
    for sbox in Sbox.__subclasses__():
        n = 8 if sbox.__name__ in ("AES_Sbox", "Skinny_8bit_Sbox") else 5 if sbox.__name__ == "ASCON_Sbox" else 4
        op = sbox([var.Variable(n, ID="in0")], [var.Variable(n, ID="out")], ID=sbox.__name__)
        in_names, out_names = op.get_var_model("in", 0), op.get_var_model("out", 0)
        if n < 8:
            check_exact(op, lambda x: op.table[x], in_names, out_names, [n], [n])
        else:  # too many trails to enumerate with a solver: evaluate the SAT clauses on all 2^16 points
            op.model_version = sbox.__name__ + "_INTEGRAL_TWOSUBSET"
            assert clause_trails(op, in_names, out_names) == exact_trails(lambda x: op.table[x], n, n), op.ID
    print(f"[TEST] The models of all {len(Sbox.__subclasses__())} S-boxes match the exhaustive division trails (8-bit S-boxes: SAT only).")


def test_matrix():
    cases = [  # (ID, mat, word size, polynomial)
        ("Matrix_GF2_word", [[1, 1], [0, 1]], 2, None),
        ("Matrix_GF2_word_singular", [[1, 1], [1, 1]], 1, None),
        ("Matrix_GF2_word_3x3", [[1, 0, 1], [1, 1, 0], [0, 1, 1]], 2, None),
        ("Matrix_GF4", [[2, 3], [3, 2]], 2, 0x3),
        ("Matrix_GF8", [[1, 2], [3, 1]], 3, 0x3),
    ]
    for ID, mat, m, poly in cases:
        op = Matrix("mat_" + ID, [var.Variable(m, ID=f"in{j}") for j in range(len(mat))], [var.Variable(m, ID=f"out{i}") for i in range(len(mat))], mat, polynomial=poly, ID=ID)
        in_names, out_names = matrix_names(op)
        check_copy_xor(op, word_matrix_func(mat, m, poly), in_names, out_names, [m] * len(mat), [m] * len(mat))
    print("[TEST] Matrix copy-XOR model equals the copy-XOR rule and covers all exact division trails.")


def test_gf2linear_trans():
    # The python implementation of GF2Linear_Trans fails on an all-zero row (it emits "(() << i)"),
    # so the reference check is skipped for that case only.
    cases = [  # (ID, mat, constants, check_impl)
        ("GF2Linear_invertible", [[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1], [1, 0, 0, 0]], None, True),
        ("GF2Linear_constants", [[1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 0, 0], [0, 0, 0, 1]], [1, 0, 1, 1], True),
        ("GF2Linear_zero_column", [[1, 1, 0, 0], [0, 1, 0, 1], [1, 0, 0, 1], [0, 1, 0, 1]], None, True),
        ("GF2Linear_zero_row_column", [[1, 1, 0, 0], [0, 0, 0, 0], [1, 0, 0, 1], [0, 1, 0, 1]], None, False),
    ]
    for ID, mat, constants, check_impl in cases:
        n = len(mat)
        op = GF2Linear_Trans([var.Variable(n, ID="in0")], [var.Variable(n, ID="out")], mat, ID=ID, constants=constants)
        check_copy_xor(op, bit_matrix_func(mat, constants), op.get_var_model("in", 0), op.get_var_model("out", 0), [n], [n], check_impl)
    print("[TEST] GF2Linear_Trans copy-XOR model equals the copy-XOR rule and covers all exact division trails.")


def test_matrix_real_size(samples=20, seed=0):
    # Too large for the exhaustive check: sample (k, u) pairs, fix them in the model and compare its
    # feasibility with the copy-XOR rule. Half of the pairs are built from a random matching (kept by the rule).
    rng = random.Random(seed)
    random.seed(seed)
    cases = [  # the MixColumns matrices as used in primitives/aes.py, led.py, skinny.py
        ("Matrix_AES", [[2, 3, 1, 1], [1, 2, 3, 1], [1, 1, 2, 3], [3, 1, 1, 2]], 8, "0x1B", 0x1b),
        ("Matrix_LED", [[4, 1, 2, 2], [8, 6, 5, 6], [11, 14, 10, 9], [2, 2, 15, 11]], 4, "0x3", 0x3),
        ("Matrix_SKINNY64", [[1, 0, 1, 1], [1, 0, 0, 0], [0, 1, 1, 0], [1, 0, 1, 0]], 4, None, None),
        ("Matrix_SKINNY128", [[1, 0, 1, 1], [1, 0, 0, 0], [0, 1, 1, 0], [1, 0, 1, 0]], 8, None, None),
    ]
    for ID, mat, m, poly, poly_int in cases:
        op = Matrix("mat_" + ID, [var.Variable(m, ID=f"in{j}") for j in range(4)], [var.Variable(m, ID=f"out{i}") for i in range(4)], mat, polynomial=poly, ID=ID)
        op.model_version = "Matrix_INTEGRAL_TWOSUBSET"
        func = word_matrix_func(mat, m, poly_int)
        check_reference(op, func, [m] * 4, [m] * 4)
        in_names, out_names = matrix_names(op)
        n = len(in_names)
        bmat = bit_matrix_of(func, n, n)
        kept = 0
        for t in range(samples):
            w = rng.randint(1, n)
            ins = rng.sample(range(n), w)
            if t % 2 == 0:  # build u from a random greedy matching of ins
                outs = []
                for j in ins:
                    rows = [i for i in range(n) if bmat[i][j] == 1 and i not in outs]
                    if rows:
                        outs.append(rng.choice(rows))
                ins = ins[:len(outs)] if len(outs) < len(ins) else ins
            else:
                outs = rng.sample(range(n), w)
            k = bits_to_int([1 if j in ins else 0 for j in range(n)])
            u = bits_to_int([1 if i in outs else 0 for i in range(n)])
            expected = has_perfect_matching(bmat, k, u, n, n)
            for model_type in MODEL_TYPES:
                fixed = fix_bits(in_names, k, model_type) + fix_bits(out_names, u, model_type)
                got = len(model_reach(op, in_names, out_names, model_type, fixed, solution_number=1)[k]) > 0
                assert got == expected, (ID, model_type, hex(k), hex(u), got, expected)
            kept += expected
        print(f"[INFO] {ID}: {samples} sampled (k, u) pairs agree with the copy-XOR rule ({kept} kept).")
    print("[TEST] Real-size Matrix models agree with the copy-XOR rule on sampled trails.")


def test_aesround():
    # 128 bits are too many for the exhaustive check. AESround only delegates to its inner operators, so
    # (1) its constraints must equal those of the same operators built by hand, and (2) one round must keep
    # the classical integral property: one byte taking all values gives balanced output bits only.
    op = AESround([var.Variable(8, ID=f"in{i}") for i in range(16)], [var.Variable(8, ID=f"out{i}") for i in range(16)], ID="AESround")
    op.model_version = "AESround_INTEGRAL_TWOSUBSET"
    perm_s = [0, 5, 10, 15, 4, 9, 14, 3, 8, 13, 2, 7, 12, 1, 6, 11]
    mat = [[2, 3, 1, 1], [1, 2, 3, 1], [1, 1, 2, 3], [3, 1, 1, 2]]
    v = op.vars
    by_hand = [AES_Sbox([v[0][i]], [v[1][i]], f"AESround_SB_{i}") for i in range(16)]
    by_hand += [Equal([v[1][perm_s[i]]], [v[2][i]], f"AESround_SR_{i}") for i in range(16)]
    by_hand += [Matrix("aes_matrix", [v[2][x] for x in range(4 * c, 4 * c + 4)], [v[3][x] for x in range(4 * c, 4 * c + 4)], mat=mat, polynomial="0x1B", ID=f"AESround_MC_{c}") for c in range(4)]
    in_names = sum((op.get_var_model("in", i) for i in range(16)), [])
    out_names = sum((op.get_var_model("out", i) for i in range(16)), [])
    for model_type in MODEL_TYPES:
        constraints = op.generate_model(model_type=model_type)
        expected = []
        for cons in by_hand:
            cons.model_version = cons.__class__.__name__ + "_INTEGRAL_TWOSUBSET"
            expected += cons.generate_model(model_type=model_type)
        assert constraints == expected, model_type

        def unit_output_status(active_bits):  # SAT iff some output bit is not balanced
            fixed = fix_bits(in_names, sum(1 << (127 - i) for i in active_bits), model_type)
            fixed += gen_predefined_constraints(model_type, "SUM_EXACTLY", out_names, 1, bitwise=False)
            return solve_model(constraints + fixed, "AESround_INTEGRAL_TWOSUBSET_1round", model_type)[1]
        assert unit_output_status(range(8)) == "UNSAT", model_type  # byte 0 active, the others constant
        assert unit_output_status([0]) == "SAT", model_type  # control: a single active bit leaves unknown output bits
    print("[TEST] AESround integral model equals the models of its inner operators.")
    print("[TEST] One AESround with one active byte gives all 128 output bits balanced (control: one active bit does not).")


if __name__ == "__main__":
    test_and()
    test_or()
    test_not()
    test_constant_xor()
    test_shift()
    test_equal()
    test_rot()
    test_copy()
    test_xor()
    test_modadd()
    test_sbox()
    test_matrix()
    test_gf2linear_trans()
    test_matrix_real_size()
    test_aesround()
