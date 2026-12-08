"""The interface for integral attacks.

Provides:

1. search for bit-based two-subset division-property distinguishers
"""

import time
from attacks.attack_trace import IntegralDistinguisher
from primitives.primitives import Block_cipher
from tools.model_configuration import (fill_functions_rounds_layers_positions, normalize_model_type, normalize_solution_number,
                                       default_model_filename, gen_round_model_constraint_obj_fun, INTEGRAL_GOALS, OBJECTIVE_TARGETS)
from tools.model_constraints import gen_predefined_constraints, expand_var_ids
from tools.milp_search import modeling_solving_milp
from tools.sat_search import modeling_solving_sat


# Result-printing detail levels accepted by the integral search (0: brief, 1: full).
INTEGRAL_SHOW_MODES = (0, 1)


# ---------------------- Model and Solver Configuration ----------------------
def _validate_request(goal, constraints, objective_target, show_mode, config_model, config_solver):
    """Validate the public ``search_integral_distinguisher`` arguments, raising ``ValueError`` on any invalid one."""
    allowed_goals = list(INTEGRAL_GOALS)
    allowed_objective_targets = list(OBJECTIVE_TARGETS)
    allowed_show = list(INTEGRAL_SHOW_MODES)
    if goal not in allowed_goals:
        raise ValueError(f"Invalid goal: {goal}. Expected one of {allowed_goals}.")
    if not isinstance(constraints, list) or any(not isinstance(c, str) for c in constraints):
        raise ValueError(f"Invalid constraints: {constraints}. Expected a list of strings.")
    if not any(objective_target.startswith(prefix) for prefix in allowed_objective_targets):
        raise ValueError(f"Invalid objective_target: {objective_target}. Expected one of {allowed_objective_targets}.")
    if show_mode not in allowed_show:
        raise ValueError(f"Invalid show_mode: {show_mode}. Expected one of {allowed_show}.")
    if not (isinstance(config_model, dict) or config_model is None):
        raise ValueError(f"Invalid config_model: {config_model}. Expected a dictionary or None.")
    if not (isinstance(config_solver, dict) or config_solver is None):
        raise ValueError(f"Invalid config_solver: {config_solver}. Expected a dictionary or None.")
    if "TWO_SUBSET_INIT" not in constraints and config_model and any(config_model.get(key) is not None for key in ("constant_bits", "active_bits")):
        raise ValueError("constant_bits and active_bits are only used with 'TWO_SUBSET_INIT' in constraints.")


def _parse_and_set_configs(cipher, goal, objective_target, config_model, config_solver):
    """Fill in default model/solver configuration and return ``(config_model, config_solver)``."""
    # ===== Set Default config_model and config_solver =====
    config_model = config_model if config_model is not None else {}
    config_solver = config_solver if config_solver is not None else {}

    # Set "model_type": "milp" (default) or "sat".
    config_model["model_type"] = normalize_model_type(config_model.get("model_type", "milp"))

    # Set "functions", "rounds", "layers", "positions" for modeling.
    # A block cipher is modeled on PERMUTATION only: the key is a constant for the two-subset division property.
    functions, rounds, layers, positions = fill_functions_rounds_layers_positions(cipher, functions=["PERMUTATION"] if isinstance(cipher, Block_cipher) else None)
    config_model.setdefault("functions", functions)
    config_model.setdefault("rounds", rounds)
    config_model.setdefault("layers", layers)
    config_model.setdefault("positions", positions)

    # Set the model "filename".
    config_model.setdefault("filename", default_model_filename(cipher, goal, objective_target, config_model["model_type"]))

    # Set "solver" and "solution_number" for solving the model.
    config_solver.setdefault("solver", "DEFAULT")
    if config_model["model_type"] == "sat" and str(config_solver["solver"]).upper() == "DEFAULT":
        config_solver["solver"] = "Cadical153"  # much faster than PySAT's default solver on the harder division-property models
    config_solver["solution_number"] = normalize_solution_number(config_solver.get("solution_number", 1))
    return config_model, config_solver


# -------------------- Predefined Additional Constraints --------------------
def _get_initial_state_var_ids(cipher):
    """Return the per-bit variable IDs of the first-round input state of PERMUTATION."""
    func = cipher.functions["PERMUTATION"]
    return [var_id for var in func.vars[1][0][:func.nbr_words] for var_id in expand_var_ids(var, bitwise=True)]


def _get_final_state_var_ids(cipher):
    """Return the per-bit variable IDs of the last-round output state of PERMUTATION."""
    func = cipher.functions["PERMUTATION"]
    return [var_id for var in func.vars[func.nbr_rounds][func.nbr_layers][:func.nbr_words] for var_id in expand_var_ids(var, bitwise=True)]


def _get_subkey_var_ids(cipher):
    """Return the per-bit variable IDs of the subkeys that a block cipher adds to its state (last SUBKEYS layer of each round)."""
    func = cipher.functions["SUBKEYS"]
    return [var_id for r in range(1, func.nbr_rounds + 1) for var in func.vars[r][func.nbr_layers][:func.nbr_words] for var_id in expand_var_ids(var, bitwise=True)]


def _normalize_bit_positions(bit_positions, bit_size, name):
    """Return the sorted, de-duplicated bit positions, validating each is in ``[0, bit_size)``."""
    normalized = sorted(set(bit_positions))
    for bit in normalized:
        if bit < 0 or bit >= bit_size:
            raise ValueError(f"Invalid bit position {bit} in {name}. Expected 0 <= bit < {bit_size}.")
    return normalized


def _gen_initial_two_subset_constraints(cipher, model_type, constant_bits=None, active_bits=None):
    """Return the two-subset initial-state constraints (constant bits fixed to 0, active bits to 1).

    Every input bit is either constant or active, so one of ``constant_bits`` and ``active_bits`` is enough.
    """
    initial_var_ids = _get_initial_state_var_ids(cipher)
    bit_size = len(initial_var_ids)
    if constant_bits is None and active_bits is None:
        raise ValueError("TWO_SUBSET_INIT requires config_model['constant_bits'] or config_model['active_bits'].")
    if constant_bits is None:
        active = set(_normalize_bit_positions(active_bits, bit_size, "active_bits"))
    else:
        active = set(range(bit_size)) - set(_normalize_bit_positions(constant_bits, bit_size, "constant_bits"))
        if active_bits is not None and set(_normalize_bit_positions(active_bits, bit_size, "active_bits")) != active:
            raise ValueError(f"active_bits must be the complement of constant_bits in the {bit_size} input bits. Provide only one of them, or make them complementary.")

    constant_var_ids = [var_id for bit, var_id in enumerate(initial_var_ids) if bit not in active]
    active_var_ids = [var_id for bit, var_id in enumerate(initial_var_ids) if bit in active]

    constraints = []
    constraints += gen_predefined_constraints(model_type, "EXACTLY", constant_var_ids, 0, bitwise=False)
    constraints += gen_predefined_constraints(model_type, "EXACTLY", active_var_ids, 1, bitwise=False)
    if isinstance(cipher, Block_cipher):
        # The key is a constant: its division property is 0, so the subkey XOR passes the state unchanged.
        constraints += gen_predefined_constraints(model_type, "EXACTLY", _get_subkey_var_ids(cipher), 0, bitwise=False)
        print("[INFO] Block cipher: only PERMUTATION is modeled and the subkey bits are fixed to 0 (the key is a constant for the two-subset division property).")
    if model_type == "milp":
        constraints.append("Binary\n" + " ".join(initial_var_ids))
    return constraints


# ---------------- Two-Subset Balanced Bit Search Utilities -----------------
def _extract_unit_final_var(solution, final_var_ids):
    """Return the first final-state variable set to 1 in ``solution``, or None."""
    for var_id in final_var_ids:
        if int(round(solution.get(var_id, 0))) == 1:
            return var_id
    return None


def _check_balanced_bits_solver_status(config_solver):
    """Return the solver status of the last solve if it is conclusive ("SAT" = proven optimal, "UNSAT").

    Raises:
        RuntimeError: If the solve is inconclusive (e.g. a time limit), since no bit can be declared balanced.
    """
    status = config_solver.get("solver_status")
    if status in ("SAT", "UNSAT"):
        return status
    reason = config_solver.get("solver_status_reason", "no reason reported")
    raise RuntimeError(f"Integral balanced-bit search inconclusive: status={status!r}, reason={reason}")


def _search_balanced_bits(base_constraints, final_var_ids, config_model, config_solver):
    """Iteratively identify the balanced output bits via the two-subset MILP/SAT search.

    Each solve looks for a division trail to a final state of weight 1 among the bits not yet known to be
    reachable: MILP minimizes the weight, SAT fixes it to 1. Once there is none, the remaining bits are balanced.

    Returns:
        dict: ``{"status", "unknown_bits", "balanced_bits"}``.

    Raises:
        RuntimeError: If a solve is inconclusive (solver status other than "SAT" or "UNSAT"), or if the
            minimum weight of the final state is 0.
    """
    def result(status):
        return {
            "status": status,
            "unknown_bits": [i for i, var_id in enumerate(final_var_ids) if var_id in unknown_var_ids],
            "balanced_bits": [i for i, var_id in enumerate(final_var_ids) if var_id not in unknown_var_ids],
        }

    weight_0_error = "Integral balanced-bit search invalid: the final state can have weight 0. Either the input has no active bit, or the model loses division trails."
    model_type = config_model["model_type"]
    if model_type == "sat":  # fixing the weight to 1 hides a final state of weight 0, so it is checked first
        modeling_solving_sat("EXISTENCE", base_constraints + gen_predefined_constraints("sat", "SUM_EXACTLY", final_var_ids, 0, bitwise=False), [], config_model, config_solver)
        if _check_balanced_bits_solver_status(config_solver) == "SAT":
            raise RuntimeError(weight_0_error)
        base_constraints = base_constraints + gen_predefined_constraints("sat", "SUM_EXACTLY", final_var_ids, 1, bitwise=False)

    unknown_var_ids = []
    objective = [[" + ".join(final_var_ids)]]  # minimize the weight of the final state
    while len(unknown_var_ids) < len(final_var_ids):
        constraints = base_constraints + gen_predefined_constraints(model_type, "EXACTLY", unknown_var_ids, 0, bitwise=False)  # ban the unknown bits
        if model_type == "sat":
            solutions = modeling_solving_sat("EXISTENCE", constraints, objective, config_model, config_solver)
        else:
            solutions = modeling_solving_milp("OPTIMAL", constraints, objective, config_model, config_solver)
        if _check_balanced_bits_solver_status(config_solver) == "UNSAT":
            return result("found")

        solution = solutions[0]
        if int(round(solution["obj_fun_value"])) > 1:  # the objective is a sum of binaries: round off solver tolerance (e.g. 1.0000000000000002)
            return result("found")

        var_id = _extract_unit_final_var(solution, final_var_ids)
        if var_id is None: # A nonzero division property never propagates to 0, so no bit can be declared balanced.
            raise RuntimeError(weight_0_error)
        unknown_var_ids.append(var_id)
    return result("not_found")


# ------------------------ Integral Distinguisher Search ---------------------
def search_integral_distinguisher(
    cipher,
    goal="INTEGRAL_TWOSUBSET",
    constraints=None,
    objective_target="EXISTENCE",
    show_mode=0,
    config_model=None,
    config_solver=None,
):
    """Search for integral distinguishers of the given cipher (bit-based two-subset division property).

    The input is the first-round state of PERMUTATION and the output its last-round state, so a
    reduced-round search uses a cipher built with the wanted number of rounds (``config_model``
    "rounds"/"layers" must not narrow the model). For a block cipher only PERMUTATION is modeled
    and the subkey bits are fixed to 0, since the key is a constant for the division property.

    Args:
        cipher: The cipher object to analyze.
        goal (str): Cryptanalysis goal; currently only ``"INTEGRAL_TWOSUBSET"``.
        constraints (list, optional): Extra model constraints. ``"TWO_SUBSET_INIT"``
            auto-adds the two-subset initial-state constraints; entries may also be
            explicit variable constraints (e.g. ``"v_1_0_0 = 1"`` for MILP, the clause
            ``"v_1_0_0"`` for SAT) or any user-defined constraint. Defaults to ``["TWO_SUBSET_INIT"]``; without it,
            the constraints must fix the whole initial state themselves.
        objective_target (str): Only ``"EXISTENCE"``: the search asks, for each output bit, whether a
            division trail reaches it, so there is no objective to optimize. Other valid targets are
            overridden with a warning.
        show_mode (int): Result-printing detail level: 0 (brief) or 1 (full); see :meth:`IntegralDistinguisher.format_trail`.
        config_model (dict, optional): Advanced modeling options; see
            ``_parse_and_set_configs``. ``"model_type"`` is ``"milp"`` (default) or
            ``"sat"``; both give the same balanced bits. ``"TWO_SUBSET_INIT"`` reads the input bits from
            ``"constant_bits"`` or ``"active_bits"``: one is enough, and if both are given
            they must be complementary.
        config_solver (dict, optional): Advanced solver options; see
            ``_parse_and_set_configs``. The default ``"solver"`` is Gurobi for MILP and
            ``"Cadical153"`` for SAT.

    Returns:
        list: The integral distinguisher objects found.
    """

    t_start = time.time()  # Start of the whole search (for total_time).
    if constraints is None:
        constraints = ["TWO_SUBSET_INIT"]
    _validate_request(goal, constraints, objective_target, show_mode, config_model, config_solver)
    if objective_target != "EXISTENCE":
        print(f"[WARNING] goal='{goal}' supports only objective_target='EXISTENCE'; "
              f"overriding '{objective_target}' -> 'EXISTENCE'.")
        objective_target = "EXISTENCE"

    # Add a copy layer after each operator: division property fans out at branches.
    cipher.add_copy_operators()

    # Step 1. Parse and set model and solver configurations.
    config_model, config_solver = _parse_and_set_configs(cipher, goal, objective_target, config_model, config_solver)
    config_solver["solving_time"] = []  # Per-call solve times; pure-solver total = sum(solving_time).

    # Step 2. Generate round constraints for the cipher.
    round_constraints, _ = gen_round_model_constraint_obj_fun(cipher, goal, config_model)

    # Step 3. Process additional constraints.
    model_cons = []
    for cons in constraints:
        if cons == "TWO_SUBSET_INIT": # Deal with specific additional constraints.
            model_cons += _gen_initial_two_subset_constraints(
                cipher,
                config_model["model_type"],
                constant_bits=config_model.get("constant_bits"),
                active_bits=config_model.get("active_bits"),
            )
        else:
            model_cons += [cons]
    model_cons += round_constraints

    # Time 1: model generation (entry through Step 3: validation + config parsing + model building).
    t_step4 = time.time()
    config_solver["generation_time"] = round(t_step4 - t_start, 2)

    # Step 4. Search balanced bits.
    final_var_ids = _get_final_state_var_ids(cipher)
    search_result = _search_balanced_bits(model_cons, final_var_ids, config_model, config_solver)

    # Time 2: modeling + solving (Step 4: writing the model files and solving them, end-to-end).
    config_solver["modeling_solving_time"] = round(time.time() - t_step4, 2)

    if search_result["status"] == "found":
        distinguishers = _extract_and_format_integral_distinguishers(cipher, goal, config_model, config_solver, show_mode, search_result)
    else:
        print(f"[INFO] No balanced bit found: all {len(final_var_ids)} output bits are unknown.")
        distinguishers = []
    # Total time of the whole search (including post-processing).
    config_solver["total_time"] = round(time.time() - t_start, 2)
    print(f"--- [TIME] generation_time ---: {config_solver['generation_time']} s  (config setup + constraint/objective generation)")
    print(f"--- [TIME] modeling_solving_time ---: {config_solver['modeling_solving_time']} s  (write model + solve, of which pure solving = {round(sum(config_solver['solving_time']), 2)} s)")
    print(f"--- [TIME] total_time ---: {config_solver['total_time']} s  (whole search, incl. post-processing)")
    return distinguishers


# ---------------- Distinguisher Extraction and Visualization ----------------
def _extract_and_format_integral_distinguishers(cipher, goal, config_model, config_solver, show_mode, search_result):
    """Build, print, and save the :class:`IntegralDistinguisher` of a balanced-bit search result.

    Returns:
        list: The integral distinguisher objects.
    """
    data = {"cipher": f"{cipher.nbr_rounds}_round_{cipher.name}",
            "rounds": config_model["rounds"],
            "goal": goal,
            "status": search_result["status"],
            "balanced_bits": search_result["balanced_bits"],
            "unknown_bits": search_result["unknown_bits"],
            "config_model": config_model,
            "config_solver": config_solver}
    distinguisher = IntegralDistinguisher(data)
    distinguisher.print_trail(show_mode=show_mode)
    distinguisher.save_json()
    distinguisher.save_txt(show_mode=show_mode)
    return [distinguisher]
