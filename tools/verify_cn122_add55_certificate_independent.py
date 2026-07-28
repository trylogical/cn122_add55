#!/usr/bin/env python3
"""Clean-room exact verifier for the cn122 55-addition certificate.

This program imports no synthesis code.  Working only from the paper's
model, the frozen ``certificate.json``, and the pinned public source tensor,
it performs the following independent checks over the integers:

  1. Validate the certificate schema and metadata, read the pinned source JSON
     referenced by it, and confirm the source bytes match the declared SHA-256.
  2. Independently decode the source ternary tensor: expand its left, right,
     and output straight-line forms into the three coefficient arrays
     (alpha_U : 23x9, beta_V : 23x9, gamma_task : 9x23), applying the
     column-major -> row-major output permutation from the paper.
  3. Confirm every decoded coefficient is ternary and that the decoded
     arrays match, entry for entry, both the certificate's ``factor_coefficients``
     and their declared SHA-256 factor hashes.
  4. Replay all five stored circuits, including the raw output and
     pre-transposition W circuits; confirm their transpose and output-
     permutation relationships exactly.
  5. Independently recover the source costs 14 + 15 + 29 = 58 and confirm the
     task's 13 + 14 + 28 = 55 gate-count anatomy.
  6. Check all 3^6 = 729 Brent identities over Z, counting the 27 unit and
     702 zero identities.

On the first explicit mismatch the program prints that mismatch and exits
with a nonzero status.  On success it prints the counts and zero failures.

Only the Python standard library is used.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_CERT = ROOT / "search_runs" / "cn122_add55" / "certificate.json"
RAW_TO_TASK = [0, 3, 6, 1, 4, 7, 2, 5, 8]
TOP_LEVEL_KEYS = {
    "Brent_failure_count",
    "all_729_Brent_identities",
    "circuits",
    "coefficient_domain",
    "dimensions",
    "factor_coefficients",
    "factor_hashes",
    "format",
    "gate_model",
    "lower_bound_searches_for_factor_maps",
    "new_gate_counts",
    "rank",
    "source",
    "total_additions",
    "transposition",
}


class VerificationError(Exception):
    """Raised on the first explicit verification mismatch."""


Matrix = list[list[int]]


def is_exact_int(value: object) -> bool:
    """Return whether value is a JSON integer rather than a Boolean."""
    return isinstance(value, int) and not isinstance(value, bool)


def require_exact_keys(value: object, keys: set[str], context: str) -> dict:
    """Require a JSON object to have exactly the expected keys."""
    if not isinstance(value, dict):
        raise VerificationError(
            f"{context}: expected object, got {type(value).__name__}"
        )
    actual = set(value)
    if actual != keys:
        raise VerificationError(
            f"{context}: keys {sorted(actual)} != expected {sorted(keys)}"
        )
    return value


def validate_integer_matrix(
    matrix: object, rows: int, columns: int, context: str
) -> Matrix:
    """Validate the exact rectangular shape and integer entries of a matrix."""
    if not isinstance(matrix, list) or len(matrix) != rows:
        actual = len(matrix) if isinstance(matrix, list) else type(matrix).__name__
        raise VerificationError(
            f"{context}: row count/type {actual!r}, expected {rows} rows"
        )
    for row_index, row in enumerate(matrix):
        if not isinstance(row, list) or len(row) != columns:
            actual = len(row) if isinstance(row, list) else type(row).__name__
            raise VerificationError(
                f"{context}: row {row_index} length/type {actual!r}, "
                f"expected {columns}"
            )
        for column_index, coefficient in enumerate(row):
            if not is_exact_int(coefficient):
                raise VerificationError(
                    f"{context}: entry ({row_index},{column_index}) "
                    f"is not an exact integer: {coefficient!r}"
                )
    return matrix


def linear_combination(
    form: list[dict], wires: list[list[int]], dimension: int, context: str
) -> list[int]:
    """Expand one sparse linear form over already-available wires."""
    if not isinstance(form, list) or not form:
        raise VerificationError(f"{context}: empty linear form")
    accumulator = [0] * dimension
    for term_index, raw_term in enumerate(form):
        term = require_exact_keys(
            raw_term, {"index", "value"}, f"{context}: term {term_index}"
        )
        index = term.get("index")
        value = term.get("value")
        if not is_exact_int(index) or not (0 <= index < len(wires)):
            raise VerificationError(
                f"{context}: term references out-of-range wire {index!r} "
                f"(only {len(wires)} wires available)"
            )
        if not is_exact_int(value):
            raise VerificationError(
                f"{context}: term has non-integer coefficient {value!r}"
            )
        base = wires[index]
        for coordinate in range(dimension):
            accumulator[coordinate] += value * base[coordinate]
    return accumulator


def decode_source_map(
    dimension: int, fresh_forms: list[list[dict]], output_forms: list[list[dict]]
) -> tuple[Matrix, int]:
    """Replay a source SLP and count additions in all stored expressions."""
    if not isinstance(fresh_forms, list) or not isinstance(output_forms, list):
        raise VerificationError("source map forms must be lists")
    wires = [[int(i == j) for i in range(dimension)] for j in range(dimension)]
    addition_count = 0
    for position, form in enumerate(fresh_forms):
        addition_count += len(form) - 1 if isinstance(form, list) else 0
        wires.append(
            linear_combination(form, wires, dimension, f"fresh form {position}")
        )
    outputs = []
    for position, form in enumerate(output_forms):
        addition_count += len(form) - 1 if isinstance(form, list) else 0
        outputs.append(
            linear_combination(form, wires, dimension, f"output form {position}")
        )
    return outputs, addition_count


def decode_source_tensor(
    source: dict,
) -> tuple[dict[str, Matrix], Matrix, tuple[int, int, int]]:
    """Decode the pinned ternary tensor into the three coefficient arrays."""
    if source.get("n") != [3, 3, 3]:
        raise VerificationError(
            f"source dimensions are {source.get('n')!r}, expected [3, 3, 3]"
        )
    if source.get("m") != 23:
        raise VerificationError(
            f"source rank is {source.get('m')!r}, expected 23"
        )
    if source.get("z2") is not False:
        raise VerificationError("source must explicitly set z2 to false")

    alpha_u, u_cost = decode_source_map(9, source["u_fresh"], source["u"])
    beta_v, v_cost = decode_source_map(9, source["v_fresh"], source["v"])
    w_raw, w_cost = decode_source_map(23, source["w_fresh"], source["w"])

    if len(alpha_u) != 23:
        raise VerificationError(
            f"decoded left factor has {len(alpha_u)} rows, expected 23"
        )
    if len(beta_v) != 23:
        raise VerificationError(
            f"decoded right factor has {len(beta_v)} rows, expected 23"
        )
    if len(w_raw) != 9:
        raise VerificationError(
            f"decoded output factor has {len(w_raw)} rows, expected 9"
        )

    # The source flattens its output map in (output-column, output-row) order.
    # The permutation [0,3,6,1,4,7,2,5,8] restores ordinary row-major output
    # coordinates, matching Section 3.2 of the paper.
    gamma_task = [
        w_raw[3 * output_column + output_row]
        for output_row in range(3)
        for output_column in range(3)
    ]

    for name, matrix in (
        ("alpha_U_23x9", alpha_u),
        ("beta_V_23x9", beta_v),
        ("gamma_task_9x23", gamma_task),
    ):
        for row_index, row in enumerate(matrix):
            for column_index, coefficient in enumerate(row):
                if not is_exact_int(coefficient) or coefficient not in (-1, 0, 1):
                    raise VerificationError(
                        f"{name}: non-ternary coefficient {coefficient} at "
                        f"({row_index},{column_index})"
                    )

    return (
        {
            "alpha_U_23x9": alpha_u,
            "beta_V_23x9": beta_v,
            "gamma_task_9x23": gamma_task,
        },
        w_raw,
        (u_cost, v_cost, w_cost),
    )


def assert_arrays_equal(got: Matrix, want: Matrix, label: str) -> None:
    """Raise on the first entry-level mismatch between two integer matrices."""
    if len(got) != len(want):
        raise VerificationError(
            f"{label}: row count got {len(got)} want {len(want)}"
        )
    for row_index, (got_row, want_row) in enumerate(zip(got, want)):
        if len(got_row) != len(want_row):
            raise VerificationError(
                f"{label}: row {row_index} length got {len(got_row)} "
                f"want {len(want_row)}"
            )
        for column_index, (got_value, want_value) in enumerate(
            zip(got_row, want_row)
        ):
            if got_value != want_value:
                raise VerificationError(
                    f"{label}: first mismatch at ({row_index},{column_index}) "
                    f"got {got_value} want {want_value}"
                )


def replay_circuit(
    circuit: dict,
    name: str,
    expected_inputs: int,
    expected_outputs: int,
    expected_gates: int,
) -> Matrix:
    """Replay a signed add/subtract SLP into its integer output rows."""
    circuit = require_exact_keys(
        circuit, {"gate_count", "gates", "input_count", "outputs"}, name
    )
    dimension = circuit.get("input_count")
    if not is_exact_int(dimension) or dimension != expected_inputs:
        raise VerificationError(
            f"{name}: input_count {dimension!r}, expected {expected_inputs}"
        )

    wires = [[int(i == j) for i in range(dimension)] for j in range(dimension)]
    gates = circuit.get("gates")
    if not isinstance(gates, list):
        raise VerificationError(f"{name}: gates must be a list")
    for gate_index, raw_gate in enumerate(gates):
        gate = require_exact_keys(
            raw_gate,
            {"left", "left_sign", "right", "right_sign", "slot"},
            f"{name}: gate {gate_index}",
        )
        expected_slot = len(wires)
        slot = gate.get("slot")
        if not is_exact_int(slot) or slot != expected_slot:
            raise VerificationError(
                f"{name}: gate {gate_index} declares slot {slot!r} but the "
                f"next wire is {expected_slot}"
            )
        left = gate.get("left")
        right = gate.get("right")
        left_sign = gate.get("left_sign")
        right_sign = gate.get("right_sign")
        if not is_exact_int(left) or not (0 <= left < len(wires)):
            raise VerificationError(
                f"{name}: gate {gate_index} left operand {left!r} out of range"
            )
        if not is_exact_int(right) or not (0 <= right < len(wires)):
            raise VerificationError(
                f"{name}: gate {gate_index} right operand {right!r} out of range"
            )
        if (
            not is_exact_int(left_sign)
            or not is_exact_int(right_sign)
            or left_sign not in (-1, 1)
            or right_sign not in (-1, 1)
        ):
            raise VerificationError(
                f"{name}: gate {gate_index} has a non-unit sign "
                f"(left {left_sign!r}, right {right_sign!r})"
            )
        left_wire = wires[left]
        right_wire = wires[right]
        wires.append(
            [
                left_sign * left_wire[coordinate]
                + right_sign * right_wire[coordinate]
                for coordinate in range(dimension)
            ]
        )

    declared = circuit.get("gate_count")
    if (
        not is_exact_int(declared)
        or declared != len(gates)
        or declared != expected_gates
    ):
        raise VerificationError(
            f"{name}: gate count declared/list/expected "
            f"{declared!r}/{len(gates)}/{expected_gates}"
        )

    raw_outputs = circuit.get("outputs")
    if not isinstance(raw_outputs, list) or len(raw_outputs) != expected_outputs:
        actual = (
            len(raw_outputs)
            if isinstance(raw_outputs, list)
            else type(raw_outputs).__name__
        )
        raise VerificationError(
            f"{name}: output count/type {actual!r}, expected {expected_outputs}"
        )
    outputs: Matrix = []
    for output_index, raw_output in enumerate(raw_outputs):
        output = require_exact_keys(
            raw_output, {"sign", "slot"}, f"{name}: output {output_index}"
        )
        slot = output.get("slot")
        sign = output.get("sign")
        if not is_exact_int(slot) or not (0 <= slot < len(wires)):
            raise VerificationError(
                f"{name}: output {output_index} references invalid slot {slot!r}"
            )
        if not is_exact_int(sign) or sign not in (-1, 1):
            raise VerificationError(
                f"{name}: output {output_index} has a non-unit sign {sign!r}"
            )
        outputs.append([sign * value for value in wires[slot]])
    return outputs


def check_brent_identities(
    alpha: Matrix, beta: Matrix, gamma: Matrix
) -> tuple[int, int]:
    """Check all 729 Brent identities over Z; return (unit, zero) counts.

    Using row-major coordinates, C[i,j] = sum_k A[i,k] B[k,j].  Identity
    (i,j,k,l,m,n) with A index (i,j), B index (k,l), C index (m,n) must equal
    1 iff i==m, j==k, l==n.  Raises on the first violation.
    """
    if len(alpha) != 23 or len(beta) != 23 or len(gamma) != 9:
        raise VerificationError(
            f"factor shapes are alpha {len(alpha)}x?, beta {len(beta)}x?, "
            f"gamma {len(gamma)}x? ; expected 23, 23, 9 rows"
        )

    unit_count = 0
    zero_count = 0
    for a_index in range(9):
        a_row, a_col = divmod(a_index, 3)
        for b_index in range(9):
            b_row, b_col = divmod(b_index, 3)
            for c_index in range(9):
                c_row, c_col = divmod(c_index, 3)
                total = 0
                for product in range(23):
                    total += (
                        alpha[product][a_index]
                        * beta[product][b_index]
                        * gamma[c_index][product]
                    )
                expected = int(
                    a_row == c_row and a_col == b_row and b_col == c_col
                )
                if total != expected:
                    raise VerificationError(
                        "Brent identity failed at A"
                        f"({a_row},{a_col}) B({b_row},{b_col}) "
                        f"C({c_row},{c_col}): got {total} want {expected}"
                    )
                if expected:
                    unit_count += 1
                else:
                    zero_count += 1
    return unit_count, zero_count


def compact_hash(matrix: Matrix) -> str:
    return hashlib.sha256(
        json.dumps(matrix, separators=(",", ":")).encode()
    ).hexdigest()


def resolve_source_path(cert: dict) -> Path:
    source = cert.get("source")
    if isinstance(source, dict):
        raw_path = source.get("path")
    else:
        raw_path = source
    if not raw_path:
        raise VerificationError("certificate does not declare a source path")
    source_path = Path(raw_path)
    if not source_path.is_absolute():
        source_path = ROOT / source_path
    return source_path


def verify(cert_path: Path) -> None:
    if not cert_path.is_file():
        raise VerificationError(f"certificate not found: {cert_path}")
    cert_bytes = cert_path.read_bytes()
    cert = require_exact_keys(
        json.loads(cert_bytes.decode("utf-8")), TOP_LEVEL_KEYS, "certificate"
    )

    # (1) Certificate schema and the fixed model being certified.
    if cert["format"] != "exact-additive-slp-certificate-v1":
        raise VerificationError(f"unsupported format {cert['format']!r}")
    if cert["coefficient_domain"] != "integers":
        raise VerificationError("coefficient domain is not integers")
    if cert["dimensions"] != [3, 3, 3]:
        raise VerificationError(
            f"dimensions are {cert['dimensions']!r}, expected [3, 3, 3]"
        )
    if not is_exact_int(cert["rank"]) or cert["rank"] != 23:
        raise VerificationError(f"rank is {cert['rank']!r}, expected 23")
    expected_gate_model = (
        "each gate is left_sign*x[left] + right_sign*x[right], "
        "signs in {-1,+1}"
    )
    if cert["gate_model"] != expected_gate_model:
        raise VerificationError(f"unexpected gate model {cert['gate_model']!r}")

    # (2) Pinned source bytes and their declared hash.
    source_metadata = require_exact_keys(
        cert["source"],
        {
            "declared_reduced_additions",
            "path",
            "replayed_side_costs",
            "sha256",
        },
        "source metadata",
    )
    if not isinstance(source_metadata["path"], str):
        raise VerificationError("source path is not a string")
    if not isinstance(source_metadata["sha256"], str):
        raise VerificationError("source SHA-256 is not a string")
    source_path = resolve_source_path(cert)
    if not source_path.is_file():
        raise VerificationError(f"pinned source not found: {source_path}")
    source_bytes = source_path.read_bytes()
    source_hash = hashlib.sha256(source_bytes).hexdigest()
    declared_hash = source_metadata["sha256"]
    if declared_hash != source_hash:
        raise VerificationError(
            "source SHA-256 mismatch: "
            f"file {source_hash} != certificate {declared_hash}"
        )
    print(f"source sha256 verified = {source_hash}")

    source = json.loads(source_bytes.decode("utf-8"))
    if not isinstance(source, dict):
        raise VerificationError("source file is not a JSON object")

    # (3) Independently decode the tensor and recover its stored SLP costs.
    decoded, source_w_raw, source_costs = decode_source_tensor(source)
    print(
        "source decoded: alpha_U 23x9, beta_V 23x9, gamma_task 9x23 (ternary)"
    )
    if source_costs != (14, 15, 29):
        raise VerificationError(
            f"replayed source costs {source_costs}, expected (14, 15, 29)"
        )
    declared_source_costs = require_exact_keys(
        source_metadata["replayed_side_costs"], {"U", "V", "W"}, "source costs"
    )
    if declared_source_costs != {"U": 14, "V": 15, "W": 29}:
        raise VerificationError(
            f"declared source costs are {declared_source_costs!r}, "
            "expected {'U': 14, 'V': 15, 'W': 29}"
        )
    if (
        not is_exact_int(source_metadata["declared_reduced_additions"])
        or source_metadata["declared_reduced_additions"] != 58
        or sum(source_costs) != 58
    ):
        raise VerificationError(
            "source addition total is not the declared and replayed value 58"
        )
    print(
        f"source gate counts = {source_costs[0]} + {source_costs[1]} + "
        f"{source_costs[2]} = {sum(source_costs)}"
    )

    # (4) Tie the decoded arrays to exact certificate arrays and hashes.
    cert_factors = require_exact_keys(
        cert["factor_coefficients"],
        {"alpha_U_23x9", "beta_V_23x9", "gamma_task_9x23"},
        "factor coefficients",
    )
    cert_hashes = require_exact_keys(
        cert["factor_hashes"],
        {"alpha_U_23x9", "beta_V_23x9", "gamma_task_9x23"},
        "factor hashes",
    )
    factor_shapes = {
        "alpha_U_23x9": (23, 9),
        "beta_V_23x9": (23, 9),
        "gamma_task_9x23": (9, 23),
    }
    for name, (rows, columns) in factor_shapes.items():
        certificate_matrix = validate_integer_matrix(
            cert_factors[name], rows, columns, name
        )
        assert_arrays_equal(
            decoded[name],
            certificate_matrix,
            f"{name} (decoded source vs certificate array)",
        )
        computed_hash = compact_hash(decoded[name])
        if computed_hash != cert_hashes[name]:
            raise VerificationError(
                f"{name}: factor hash mismatch, decoded {computed_hash} != "
                f"certificate {cert_hashes[name]}"
            )
    print("factor arrays and SHA-256 factor hashes match certificate")

    # (5) Replay all five circuits, including the transposition chain.
    circuits = require_exact_keys(
        cert["circuits"],
        {
            "U_input_9_to_23",
            "V_input_9_to_23",
            "W_factor_9_to_23_before_transposition",
            "W_output_raw_23_to_9",
            "W_output_task_23_to_9",
        },
        "circuits",
    )
    circuit_specs = {
        "U_input_9_to_23": (9, 23, 13),
        "V_input_9_to_23": (9, 23, 14),
        "W_factor_9_to_23_before_transposition": (9, 23, 14),
        "W_output_raw_23_to_9": (23, 9, 28),
        "W_output_task_23_to_9": (23, 9, 28),
    }
    replayed_circuits = {
        name: replay_circuit(circuits[name], name, *spec)
        for name, spec in circuit_specs.items()
    }
    alpha = replayed_circuits["U_input_9_to_23"]
    beta = replayed_circuits["V_input_9_to_23"]
    w_factor = replayed_circuits["W_factor_9_to_23_before_transposition"]
    w_raw = replayed_circuits["W_output_raw_23_to_9"]
    gamma = replayed_circuits["W_output_task_23_to_9"]

    assert_arrays_equal(alpha, decoded["alpha_U_23x9"], "U circuit vs source")
    assert_arrays_equal(beta, decoded["beta_V_23x9"], "V circuit vs source")
    assert_arrays_equal(w_raw, source_w_raw, "raw W circuit vs source")
    assert_arrays_equal(gamma, decoded["gamma_task_9x23"], "task W vs source")
    assert_arrays_equal(
        [w_raw[index] for index in RAW_TO_TASK],
        gamma,
        "permuted raw W circuit vs task W circuit",
    )
    assert_arrays_equal(
        w_factor,
        [
            [w_raw[raw_output][product] for raw_output in range(9)]
            for product in range(23)
        ],
        "W factor circuit vs transpose of raw W circuit",
    )
    if (
        circuits["W_output_raw_23_to_9"]["gates"]
        != circuits["W_output_task_23_to_9"]["gates"]
    ):
        raise VerificationError("raw and task W circuits do not share 28 gates")

    transposition = require_exact_keys(
        cert["transposition"],
        {
            "formula",
            "raw_output_replay_exact",
            "raw_to_task_output_permutation",
            "task_output_replay_exact",
        },
        "transposition metadata",
    )
    if transposition != {
        "formula": "14 + 23 - 9 = 28",
        "raw_output_replay_exact": True,
        "raw_to_task_output_permutation": RAW_TO_TASK,
        "task_output_replay_exact": True,
    }:
        raise VerificationError(
            f"unexpected transposition metadata {transposition!r}"
        )
    print("all five circuits and W transposition/permutation relations verified")

    # (6) Gate-count anatomy: 13 + 14 + 28 = 55.
    gate_counts = [len(circuits[name]["gates"]) for name in (
        "U_input_9_to_23",
        "V_input_9_to_23",
        "W_output_task_23_to_9",
    )]
    total = sum(gate_counts)
    if gate_counts != [13, 14, 28]:
        raise VerificationError(
            f"gate-count anatomy is {gate_counts}, expected [13, 14, 28]"
        )
    if total != 55:
        raise VerificationError(f"total additions {total} != 55")
    declared_counts = require_exact_keys(
        cert["new_gate_counts"], {"U_input", "V_input", "W_output"}, "gate counts"
    )
    if declared_counts != {"U_input": 13, "V_input": 14, "W_output": 28}:
        raise VerificationError(f"unexpected declared gate counts {declared_counts}")
    declared_total = cert["total_additions"]
    if not is_exact_int(declared_total) or declared_total != total:
        raise VerificationError(
            f"certificate total_additions {declared_total} != computed {total}"
        )
    print(
        f"gate-count anatomy = {gate_counts[0]} + {gate_counts[1]} + "
        f"{gate_counts[2]} = {total}"
    )

    # (7) All 729 Brent identities over Z, from the replayed task circuits.
    unit_count, zero_count = check_brent_identities(alpha, beta, gamma)
    total_identities = unit_count + zero_count
    if total_identities != 729:
        raise VerificationError(
            f"checked {total_identities} Brent identities, expected 729"
        )
    if unit_count != 27:
        raise VerificationError(
            f"unit identities = {unit_count}, expected 27"
        )
    if zero_count != 702:
        raise VerificationError(
            f"zero identities = {zero_count}, expected 702"
        )
    if cert["Brent_failure_count"] != 0:
        raise VerificationError(
            f"certificate declares {cert['Brent_failure_count']!r} failures"
        )
    if cert["all_729_Brent_identities"] is not True:
        raise VerificationError("certificate does not declare all 729 identities")
    print(f"Brent identities checked = {total_identities}")
    print(f"unit identities = {unit_count}")
    print(f"zero identities = {zero_count}")
    print("Brent failures = 0")
    print(f"certificate sha256 = {hashlib.sha256(cert_bytes).hexdigest()}")
    print(f"verifier sha256 = {hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}")


def main(argv: list[str]) -> int:
    cert_path = Path(argv[1]).resolve() if len(argv) > 1 else DEFAULT_CERT
    try:
        verify(cert_path)
    except VerificationError as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as error:
        print(f"FAIL: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
