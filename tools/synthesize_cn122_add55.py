#!/usr/bin/env python3
"""Synthesize and exactly certify a 55-addition schedule for cn122.

The source is Perminov's exact ternary rank-23 ``cr58_cn122`` scheme.  For
each of its three 23-by-9 factor maps this script performs an exhaustive
zero/one-auxiliary dependency search.  It constructs circuits of lengths
13, 14, and 14.  The last circuit is transposed by reverse accumulation,
giving a 28-addition output circuit.  Total: 13 + 14 + 28 = 55.

All synthesis, replay, and all 729 Brent checks use Python integers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import deque
from pathlib import Path
from typing import Iterable, Sequence


Vector = tuple[int, ...]


def require(condition: bool, message: str) -> None:
    """Raise an explicit verification error even when Python uses -O."""
    if not condition:
        raise RuntimeError(message)


def basis(dimension: int) -> list[Vector]:
    return [tuple(int(i == j) for i in range(dimension)) for j in range(dimension)]


def add_vectors(a: Vector, b: Vector, sa: int = 1, sb: int = 1) -> Vector:
    return tuple(sa * x + sb * y for x, y in zip(a, b))


def projective(vector: Sequence[int]) -> tuple[Vector, int]:
    """Return (canonical, sign), with vector == sign*canonical."""
    vector = tuple(vector)
    for coefficient in vector:
        if coefficient:
            if coefficient > 0:
                return vector, 1
            return tuple(-x for x in vector), -1
    return vector, 1


def transpose(rows: Sequence[Sequence[int]]) -> list[Vector]:
    return [tuple(row[column] for row in rows) for column in range(len(rows[0]))]


def sparse_program(
    base_dimension: int, fresh: Sequence[Sequence[dict]], outputs: Sequence[Sequence[dict]]
) -> tuple[list[Vector], list[Vector]]:
    vectors = basis(base_dimension)

    def expand(form: Sequence[dict]) -> Vector:
        require(bool(form), "source SLP contains an empty linear form")
        require(
            all(0 <= term["index"] < len(vectors) for term in form),
            "source SLP contains an invalid wire reference",
        )
        return tuple(
            sum(term["value"] * vectors[term["index"]][coordinate] for term in form)
            for coordinate in range(base_dimension)
        )

    for form in fresh:
        vectors.append(expand(form))
    expanded_outputs = [expand(form) for form in outputs]
    return vectors, expanded_outputs


def sparse_cost(fresh: Sequence[Sequence[dict]], outputs: Sequence[Sequence[dict]]) -> int:
    return sum(len(form) - 1 for form in fresh) + sum(len(form) - 1 for form in outputs)


def load_source(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    require(data["n"] == [3, 3, 3], "source dimensions are not 3x3x3")
    require(data["m"] == 23, "source rank is not 23")
    require(not data.get("z2", False), "source is characteristic-two only")
    return data


def expand_source(data: dict) -> dict[str, list[Vector]]:
    _, u = sparse_program(9, data["u_fresh"], data["u"])
    _, v = sparse_program(9, data["v_fresh"], data["v"])
    _, w_raw_outputs = sparse_program(23, data["w_fresh"], data["w"])
    w_factor_raw_coordinates = transpose(w_raw_outputs)
    # The source's third factor is flattened as (output-column, output-row).
    gamma_task = [
        w_raw_outputs[3 * output_column + output_row]
        for output_row in range(3)
        for output_column in range(3)
    ]
    require(
        all(
            coefficient in (-1, 0, 1)
            for matrix in (u, v, w_factor_raw_coordinates)
            for row in matrix
            for coefficient in row
        ),
        "expanded source contains a non-ternary coefficient",
    )
    return {
        "U": u,
        "V": v,
        "W_factor_raw_coordinates": w_factor_raw_coordinates,
        "W_output_raw_coordinates": w_raw_outputs,
        "gamma_task": gamma_task,
    }


def brent_residuals(u: Sequence[Vector], v: Sequence[Vector],
                    gamma: Sequence[Vector]) -> list[dict]:
    failures = []
    for ai in range(9):
        arow, inner_a = divmod(ai, 3)
        for bi in range(9):
            inner_b, bcol = divmod(bi, 3)
            for output in range(9):
                output_row, output_column = divmod(output, 3)
                actual = sum(
                    u[term][ai] * v[term][bi] * gamma[output][term]
                    for term in range(23)
                )
                expected = int(
                    inner_a == inner_b
                    and output_row == arow
                    and output_column == bcol
                )
                if actual != expected:
                    failures.append({
                        "a": ai,
                        "b": bi,
                        "output": output,
                        "actual": actual,
                        "expected": expected,
                    })
    return failures


def unique_targets(rows: Sequence[Vector], dimension: int) -> list[Vector]:
    basis_set = {projective(vector)[0] for vector in basis(dimension)}
    targets: list[Vector] = []
    for row in rows:
        canonical, _ = projective(row)
        if canonical not in basis_set and canonical not in targets:
            targets.append(canonical)
    return targets


def operation_for_result(
    forms: Sequence[Vector],
    left: int,
    right: int,
    left_sign: int,
    right_sign: int,
    desired: Vector,
    requirement: int,
) -> dict | None:
    raw = add_vectors(forms[left], forms[right], left_sign, right_sign)
    canonical, orientation = projective(raw)
    if canonical != desired:
        return None
    # raw = orientation*desired, so multiplying both operand signs by
    # orientation makes the gate's actual result exactly desired.
    return {
        "requirement": requirement,
        "left": left,
        "left_sign": left_sign * orientation,
        "right": right,
        "right_sign": right_sign * orientation,
    }


def dependency_options(targets: Sequence[Vector]) -> list[list[dict]]:
    forms = basis(9) + list(targets)
    masks = [0] * 9 + [1 << index for index in range(len(targets))]
    options: list[list[dict]] = []
    for target_index, target in enumerate(targets):
        target_options: list[dict] = []
        seen = set()
        for left in range(len(forms)):
            if masks[left] & (1 << target_index):
                continue
            for right in range(left):
                if masks[right] & (1 << target_index):
                    continue
                requirement = masks[left] | masks[right]
                for left_sign in (1, -1):
                    for right_sign in (1, -1):
                        option = operation_for_result(
                            forms, left, right, left_sign, right_sign,
                            target, requirement,
                        )
                        if option is None:
                            continue
                        key = tuple(option.values())
                        if key not in seen:
                            seen.add(key)
                            target_options.append(option)
        options.append(target_options)
    return options


def auxiliary_candidates(targets: Sequence[Vector]) -> dict[Vector, list[dict]]:
    forms = basis(9) + list(targets)
    masks = [0] * 9 + [1 << index for index in range(len(targets))]
    forbidden = {projective(vector)[0] for vector in basis(9)}
    forbidden.update(targets)
    candidates: dict[Vector, list[dict]] = {}
    for left in range(len(forms)):
        for right in range(left):
            requirement = masks[left] | masks[right]
            for left_sign in (1, -1):
                for right_sign in (1, -1):
                    raw = add_vectors(forms[left], forms[right], left_sign, right_sign)
                    candidate, orientation = projective(raw)
                    if not any(candidate) or candidate in forbidden:
                        continue
                    option = {
                        "requirement": requirement,
                        "left": left,
                        "left_sign": left_sign * orientation,
                        "right": right,
                        "right_sign": right_sign * orientation,
                    }
                    if option not in candidates.setdefault(candidate, []):
                        candidates[candidate].append(option)
    return candidates


def options_using_auxiliary(
    targets: Sequence[Vector], auxiliary: Vector
) -> list[list[dict]]:
    forms = basis(9) + list(targets) + [auxiliary]
    auxiliary_ref = len(forms) - 1
    auxiliary_bit = 1 << len(targets)
    masks = [0] * 9 + [1 << index for index in range(len(targets))] + [auxiliary_bit]
    result: list[list[dict]] = [[] for _ in targets]
    for target_index, target in enumerate(targets):
        for other in range(auxiliary_ref):
            if masks[other] & (1 << target_index):
                continue
            requirement = auxiliary_bit | masks[other]
            for auxiliary_sign in (1, -1):
                for other_sign in (1, -1):
                    option = operation_for_result(
                        forms,
                        auxiliary_ref,
                        other,
                        auxiliary_sign,
                        other_sign,
                        target,
                        requirement,
                    )
                    if option is not None and option not in result[target_index]:
                        result[target_index].append(option)
    return result


def reachable_path(options: Sequence[Sequence[dict]], target_count: int) -> list[tuple[int, dict]] | None:
    """Return a topological node/operation path; node target_count is the aux."""
    target_mask = (1 << target_count) - 1
    queue = deque([0])
    predecessor: dict[int, tuple[int, int, dict] | None] = {0: None}
    final_state = None
    while queue:
        state = queue.popleft()
        if state & target_mask == target_mask:
            final_state = state
            break
        for node, node_options in enumerate(options):
            if state & (1 << node):
                continue
            for option in node_options:
                if option["requirement"] & ~state:
                    continue
                next_state = state | (1 << node)
                if next_state not in predecessor:
                    predecessor[next_state] = (state, node, option)
                    queue.append(next_state)
                break
    if final_state is None:
        return None
    path: list[tuple[int, dict]] = []
    while final_state:
        item = predecessor[final_state]
        require(item is not None, "dependency-search predecessor is missing")
        previous, node, option = item
        path.append((node, option))
        final_state = previous
    path.reverse()
    return path


def synthesize_one_aux(rows: Sequence[Vector]) -> tuple[dict, dict]:
    targets = unique_targets(rows, 9)
    pure = dependency_options(targets)
    require(
        reachable_path(pure, len(targets)) is None,
        "a direction-floor circuit unexpectedly exists",
    )

    selected_auxiliary = None
    selected_path = None
    selected_aux_options = None
    candidates = auxiliary_candidates(targets)
    for auxiliary, auxiliary_options in candidates.items():
        with_aux = options_using_auxiliary(targets, auxiliary)
        all_options = [
            pure[index] + with_aux[index] for index in range(len(targets))
        ] + [auxiliary_options]
        path = reachable_path(all_options, len(targets))
        if path is not None:
            selected_auxiliary = auxiliary
            selected_path = path
            selected_aux_options = all_options
            break

    require(selected_auxiliary is not None, "no one-auxiliary circuit exists")
    require(selected_path is not None, "one-auxiliary path is missing")
    require(selected_aux_options is not None, "auxiliary options are missing")
    require(
        len(selected_path) == len(targets) + 1,
        "matching circuit does not have d(F)+1 gates",
    )

    form_vectors = basis(9) + list(targets) + [selected_auxiliary]
    auxiliary_ref = len(form_vectors) - 1
    target_slots: dict[int, int] = {}
    auxiliary_slot = None
    slot_vectors = basis(9)
    gates: list[dict] = []

    def resolve(reference: int) -> int:
        nonlocal auxiliary_slot
        if reference < 9:
            return reference
        if reference < 9 + len(targets):
            return target_slots[reference - 9]
        require(reference == auxiliary_ref, "invalid auxiliary reference")
        require(auxiliary_slot is not None, "auxiliary used before creation")
        return auxiliary_slot

    for node, option in selected_path:
        left = resolve(option["left"])
        right = resolve(option["right"])
        expanded = add_vectors(
            slot_vectors[left],
            slot_vectors[right],
            option["left_sign"],
            option["right_sign"],
        )
        desired = selected_auxiliary if node == len(targets) else targets[node]
        require(expanded == desired, "dependency witness replay failed")
        slot = len(slot_vectors)
        gates.append({
            "slot": slot,
            "left": left,
            "left_sign": option["left_sign"],
            "right": right,
            "right_sign": option["right_sign"],
        })
        slot_vectors.append(expanded)
        if node == len(targets):
            auxiliary_slot = slot
        else:
            target_slots[node] = slot

    basis_lookup = {vector: index for index, vector in enumerate(basis(9))}
    target_lookup = {target: index for index, target in enumerate(targets)}
    outputs = []
    for row in rows:
        canonical, sign = projective(row)
        if canonical in basis_lookup:
            slot = basis_lookup[canonical]
        else:
            slot = target_slots[target_lookup[canonical]]
        outputs.append({"slot": slot, "sign": sign})

    replay = [
        tuple(output["sign"] * coefficient for coefficient in slot_vectors[output["slot"]])
        for output in outputs
    ]
    require(replay == list(rows), "factor circuit does not reproduce its map")

    circuit = {
        "input_count": 9,
        "gate_count": len(gates),
        "gates": gates,
        "outputs": outputs,
    }
    proof = {
        "distinct_projective_nonbasis_targets": len(targets),
        "pure_target_only_circuit_exists": False,
        "one_auxiliary_circuit_exists": True,
        "selected_auxiliary": list(selected_auxiliary),
        "auxiliary_candidates_checked_before_hit": list(candidates).index(selected_auxiliary) + 1,
        "lower_bound": len(targets) + 1,
        "matching_upper_bound": len(gates),
    }
    return circuit, proof


def replay_circuit(circuit: dict) -> tuple[list[Vector], list[Vector]]:
    vectors = basis(circuit["input_count"])
    for gate in circuit["gates"]:
        require(gate["slot"] == len(vectors), "nonsequential circuit wire")
        vectors.append(add_vectors(
            vectors[gate["left"]],
            vectors[gate["right"]],
            gate["left_sign"],
            gate["right_sign"],
        ))
    outputs = [
        tuple(output["sign"] * x for x in vectors[output["slot"]])
        for output in circuit["outputs"]
    ]
    return vectors, outputs


def transpose_circuit(circuit: dict) -> dict:
    input_count = circuit["input_count"]
    gates = circuit["gates"]
    outputs = circuit["outputs"]
    original_node_count = input_count + len(gates)
    contributions: list[list[tuple[int, int]]] = [[] for _ in range(original_node_count)]

    transposed_vectors = basis(len(outputs))
    transposed_gates: list[dict] = []
    for transposed_input, output in enumerate(outputs):
        contributions[output["slot"]].append((transposed_input, output["sign"]))

    def accumulate(items: Sequence[tuple[int, int]]) -> tuple[int, int]:
        require(bool(items), "transposition encountered an inactive wire")
        accumulator = items[0]
        for right_slot, right_sign in items[1:]:
            left_slot, left_sign = accumulator
            slot = len(transposed_vectors)
            vector = add_vectors(
                transposed_vectors[left_slot],
                transposed_vectors[right_slot],
                left_sign,
                right_sign,
            )
            transposed_gates.append({
                "slot": slot,
                "left": left_slot,
                "left_sign": left_sign,
                "right": right_slot,
                "right_sign": right_sign,
            })
            transposed_vectors.append(vector)
            accumulator = slot, 1
        return accumulator

    for gate in reversed(gates):
        original_node = gate["slot"]
        adjoint_slot, adjoint_sign = accumulate(contributions[original_node])
        contributions[gate["left"]].append(
            (adjoint_slot, adjoint_sign * gate["left_sign"])
        )
        contributions[gate["right"]].append(
            (adjoint_slot, adjoint_sign * gate["right_sign"])
        )

    transposed_outputs = []
    for original_input in range(input_count):
        slot, sign = accumulate(contributions[original_input])
        transposed_outputs.append({"slot": slot, "sign": sign})

    result = {
        "input_count": len(outputs),
        "gate_count": len(transposed_gates),
        "gates": transposed_gates,
        "outputs": transposed_outputs,
    }
    require(
        result["gate_count"]
        == circuit["gate_count"] + len(outputs) - circuit["input_count"],
        "transposed circuit does not satisfy L+m-n",
    )
    return result


def hash_json(value: object) -> str:
    encoded = json.dumps(value, separators=(",", ":"), sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        type=Path,
        default=Path(
            "external/FastMatrixMultiplication/schemes/results/"
            "addition_reduced_ZT/3x3x3_m23_cr58_cn122_ZT_reduced.json"
        ),
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()

    source_bytes = args.source.read_bytes()
    source_sha256 = hashlib.sha256(source_bytes).hexdigest()
    data = load_source(args.source)
    expanded = expand_source(data)
    require(
        not brent_residuals(expanded["U"], expanded["V"], expanded["gamma_task"]),
        "source tensor fails the Brent identities",
    )

    u_circuit, u_proof = synthesize_one_aux(expanded["U"])
    v_circuit, v_proof = synthesize_one_aux(expanded["V"])
    w_factor_circuit, w_proof = synthesize_one_aux(
        expanded["W_factor_raw_coordinates"]
    )

    require(
        replay_circuit(u_circuit)[1] == expanded["U"],
        "U circuit replay mismatch",
    )
    require(
        replay_circuit(v_circuit)[1] == expanded["V"],
        "V circuit replay mismatch",
    )
    require(
        replay_circuit(w_factor_circuit)[1]
        == expanded["W_factor_raw_coordinates"],
        "W factor circuit replay mismatch",
    )

    w_output_raw_circuit = transpose_circuit(w_factor_circuit)
    _, replayed_w_raw = replay_circuit(w_output_raw_circuit)
    require(
        replayed_w_raw == expanded["W_output_raw_coordinates"],
        "raw transposed output circuit replay mismatch",
    )

    # Free output permutation from source coordinates (column,row) to the
    # task's ordinary row-major (row,column) convention.
    task_permutation = [
        3 * output_column + output_row
        for output_row in range(3)
        for output_column in range(3)
    ]
    w_output_task_circuit = {
        **w_output_raw_circuit,
        "outputs": [
            w_output_raw_circuit["outputs"][raw] for raw in task_permutation
        ],
    }
    _, replayed_gamma = replay_circuit(w_output_task_circuit)
    require(
        replayed_gamma == expanded["gamma_task"],
        "task-coordinate output circuit replay mismatch",
    )
    failures = brent_residuals(expanded["U"], expanded["V"], replayed_gamma)
    require(not failures, "55-addition circuit fails the Brent identities")

    gate_counts = {
        "U_input": u_circuit["gate_count"],
        "V_input": v_circuit["gate_count"],
        "W_output": w_output_task_circuit["gate_count"],
    }
    require(
        gate_counts == {"U_input": 13, "V_input": 14, "W_output": 28},
        f"unexpected gate counts: {gate_counts}",
    )
    require(sum(gate_counts.values()) == 55, "total gate count is not 55")

    source_costs = {
        "U": sparse_cost(data["u_fresh"], data["u"]),
        "V": sparse_cost(data["v_fresh"], data["v"]),
        "W": sparse_cost(data["w_fresh"], data["w"]),
    }
    require(
        source_costs == {"U": 14, "V": 15, "W": 29},
        f"unexpected source costs: {source_costs}",
    )

    certificate = {
        "format": "exact-additive-slp-certificate-v1",
        "coefficient_domain": "integers",
        "gate_model": "each gate is left_sign*x[left] + right_sign*x[right], signs in {-1,+1}",
        "source": {
            "path": str(args.source),
            "sha256": source_sha256,
            "declared_reduced_additions": data["complexity"]["reduced"],
            "replayed_side_costs": source_costs,
        },
        "rank": 23,
        "dimensions": [3, 3, 3],
        "factor_coefficients": {
            "alpha_U_23x9": [list(row) for row in expanded["U"]],
            "beta_V_23x9": [list(row) for row in expanded["V"]],
            "gamma_task_9x23": [list(row) for row in expanded["gamma_task"]],
        },
        "factor_hashes": {
            "alpha_U_23x9": hash_json(expanded["U"]),
            "beta_V_23x9": hash_json(expanded["V"]),
            "gamma_task_9x23": hash_json(expanded["gamma_task"]),
        },
        "circuits": {
            "U_input_9_to_23": u_circuit,
            "V_input_9_to_23": v_circuit,
            "W_factor_9_to_23_before_transposition": w_factor_circuit,
            "W_output_raw_23_to_9": w_output_raw_circuit,
            "W_output_task_23_to_9": w_output_task_circuit,
        },
        "lower_bound_searches_for_factor_maps": {
            "U": u_proof,
            "V": v_proof,
            "W_factor": w_proof,
        },
        "transposition": {
            "formula": "14 + 23 - 9 = 28",
            "raw_to_task_output_permutation": task_permutation,
            "raw_output_replay_exact": replayed_w_raw == expanded["W_output_raw_coordinates"],
            "task_output_replay_exact": replayed_gamma == expanded["gamma_task"],
        },
        "new_gate_counts": gate_counts,
        "total_additions": sum(gate_counts.values()),
        "all_729_Brent_identities": len(failures) == 0,
        "Brent_failure_count": len(failures),
    }

    text = json.dumps(certificate, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")

    if args.summary:
        print(
            "factor-map optimality: U=13 (floor 12 impossible), "
            "V=14 (floor 13 impossible), W=14 (floor 13 impossible)"
        )
        print(
            "cn122 exact add55: U=13, V=14, W=28, total=55; "
            "all 729 Brent identities pass",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
