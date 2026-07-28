#!/usr/bin/env python3
"""Clean-room exact verifier for the cn122 55-addition certificate.

This program imports no synthesis code.  Working only from the paper's
model, the frozen ``certificate.json``, and the pinned public source tensor,
it performs the following independent checks over the integers:

  1. Read the certificate and the pinned source JSON referenced by it, and
     confirm the source bytes match the certificate's declared SHA-256.
  2. Independently decode the source ternary tensor: expand its left, right,
     and output straight-line forms into the three coefficient arrays
     (alpha_U : 23x9, beta_V : 23x9, gamma_task : 9x23), applying the
     column-major -> row-major output permutation from the paper.
  3. Confirm every decoded coefficient is ternary and that the decoded
     arrays match, entry for entry, both the certificate's ``factor_coefficients``
     and their declared SHA-256 factor hashes.
  4. Replay the three task linear circuits (U input, V input, W output) from
     the certificate's straight-line programs and confirm each reproduces the
     corresponding coefficient array exactly.
  5. Confirm the 13 + 14 + 28 = 55 gate-count anatomy.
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


class VerificationError(Exception):
    """Raised on the first explicit verification mismatch."""


Matrix = list[list[int]]


def linear_combination(
    form: list[dict], wires: list[list[int]], dimension: int, context: str
) -> list[int]:
    """Expand one sparse linear form over already-available wires."""
    if not form:
        raise VerificationError(f"{context}: empty linear form")
    accumulator = [0] * dimension
    for term in form:
        index = term.get("index")
        value = term.get("value")
        if not isinstance(index, int) or not (0 <= index < len(wires)):
            raise VerificationError(
                f"{context}: term references out-of-range wire {index!r} "
                f"(only {len(wires)} wires available)"
            )
        if not isinstance(value, int):
            raise VerificationError(
                f"{context}: term has non-integer coefficient {value!r}"
            )
        base = wires[index]
        for coordinate in range(dimension):
            accumulator[coordinate] += value * base[coordinate]
    return accumulator


def decode_source_map(
    dimension: int, fresh_forms: list[list[dict]], output_forms: list[list[dict]]
) -> Matrix:
    """Replay a source SLP: inputs, then fresh temporaries, then outputs."""
    wires = [[int(i == j) for i in range(dimension)] for j in range(dimension)]
    for position, form in enumerate(fresh_forms):
        wires.append(
            linear_combination(form, wires, dimension, f"fresh form {position}")
        )
    return [
        linear_combination(form, wires, dimension, f"output form {position}")
        for position, form in enumerate(output_forms)
    ]


def decode_source_tensor(source: dict) -> dict[str, Matrix]:
    """Decode the pinned ternary tensor into the three coefficient arrays."""
    if source.get("n") != [3, 3, 3]:
        raise VerificationError(
            f"source dimensions are {source.get('n')!r}, expected [3, 3, 3]"
        )
    if source.get("m") != 23:
        raise VerificationError(
            f"source rank is {source.get('m')!r}, expected 23"
        )
    if source.get("z2"):
        raise VerificationError("source is characteristic-two only (z2 set)")

    alpha_u = decode_source_map(9, source["u_fresh"], source["u"])
    beta_v = decode_source_map(9, source["v_fresh"], source["v"])
    w_raw = decode_source_map(23, source["w_fresh"], source["w"])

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
                if coefficient not in (-1, 0, 1):
                    raise VerificationError(
                        f"{name}: non-ternary coefficient {coefficient} at "
                        f"({row_index},{column_index})"
                    )

    return {
        "alpha_U_23x9": alpha_u,
        "beta_V_23x9": beta_v,
        "gamma_task_9x23": gamma_task,
    }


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


def replay_circuit(circuit: dict, name: str) -> Matrix:
    """Replay a signed add/subtract SLP into its integer output rows."""
    dimension = circuit.get("input_count")
    if not isinstance(dimension, int) or dimension < 1:
        raise VerificationError(f"{name}: invalid input_count {dimension!r}")

    wires = [[int(i == j) for i in range(dimension)] for j in range(dimension)]
    gates = circuit.get("gates", [])
    for gate_index, gate in enumerate(gates):
        expected_slot = len(wires)
        slot = gate.get("slot")
        if slot != expected_slot:
            raise VerificationError(
                f"{name}: gate {gate_index} declares slot {slot!r} but the "
                f"next wire is {expected_slot}"
            )
        left = gate.get("left")
        right = gate.get("right")
        left_sign = gate.get("left_sign")
        right_sign = gate.get("right_sign")
        if not isinstance(left, int) or not (0 <= left < len(wires)):
            raise VerificationError(
                f"{name}: gate {gate_index} left operand {left!r} out of range"
            )
        if not isinstance(right, int) or not (0 <= right < len(wires)):
            raise VerificationError(
                f"{name}: gate {gate_index} right operand {right!r} out of range"
            )
        if left_sign not in (-1, 1) or right_sign not in (-1, 1):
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
    if declared != len(gates):
        raise VerificationError(
            f"{name}: declared gate_count {declared!r} != {len(gates)} gates"
        )

    outputs: Matrix = []
    for output_index, output in enumerate(circuit.get("outputs", [])):
        slot = output.get("slot")
        sign = output.get("sign")
        if not isinstance(slot, int) or not (0 <= slot < len(wires)):
            raise VerificationError(
                f"{name}: output {output_index} references invalid slot {slot!r}"
            )
        if sign not in (-1, 1):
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
    cert = json.loads(cert_path.read_text(encoding="utf-8"))

    # (1) Pinned source bytes and their declared hash.
    source_path = resolve_source_path(cert)
    if not source_path.is_file():
        raise VerificationError(f"pinned source not found: {source_path}")
    source_bytes = source_path.read_bytes()
    source_hash = hashlib.sha256(source_bytes).hexdigest()
    declared_source = cert.get("source")
    if isinstance(declared_source, dict):
        declared_hash = declared_source.get("sha256")
        if declared_hash != source_hash:
            raise VerificationError(
                "source SHA-256 mismatch: "
                f"file {source_hash} != certificate {declared_hash}"
            )
    print(f"source sha256 verified = {source_hash}")

    source = json.loads(source_bytes.decode("utf-8"))

    # (2) Independently decode the ternary tensor from the source.
    decoded = decode_source_tensor(source)
    print(
        "source decoded: alpha_U 23x9, beta_V 23x9, gamma_task 9x23 (ternary)"
    )

    # (3) Tie the decoded arrays to the certificate's arrays and hashes.
    cert_factors = cert.get("factor_coefficients", {})
    cert_hashes = cert.get("factor_hashes", {})
    for name in ("alpha_U_23x9", "beta_V_23x9", "gamma_task_9x23"):
        assert_arrays_equal(
            decoded[name],
            cert_factors.get(name, []),
            f"{name} (decoded source vs certificate array)",
        )
        computed_hash = compact_hash(decoded[name])
        if computed_hash != cert_hashes.get(name):
            raise VerificationError(
                f"{name}: factor hash mismatch, decoded {computed_hash} != "
                f"certificate {cert_hashes.get(name)}"
            )
    print("factor arrays and SHA-256 factor hashes match certificate")

    # (4) Replay the three task circuits and confirm the coefficient arrays.
    circuits = cert.get("circuits", {})
    task_circuits = (
        ("U_input_9_to_23", "alpha_U_23x9", 13),
        ("V_input_9_to_23", "beta_V_23x9", 14),
        ("W_output_task_23_to_9", "gamma_task_9x23", 28),
    )
    gate_counts: list[int] = []
    for circuit_name, factor_name, expected_gates in task_circuits:
        if circuit_name not in circuits:
            raise VerificationError(f"certificate lacks circuit {circuit_name}")
        circuit = circuits[circuit_name]
        replayed = replay_circuit(circuit, circuit_name)
        assert_arrays_equal(
            replayed,
            decoded[factor_name],
            f"{circuit_name} replay vs decoded {factor_name}",
        )
        actual_gates = len(circuit.get("gates", []))
        if actual_gates != expected_gates:
            raise VerificationError(
                f"{circuit_name}: gate count {actual_gates} != "
                f"expected {expected_gates}"
            )
        gate_counts.append(actual_gates)
    print(f"task gate counts = {gate_counts}")

    # (5) Gate-count anatomy: 13 + 14 + 28 = 55.
    total = sum(gate_counts)
    if gate_counts != [13, 14, 28]:
        raise VerificationError(
            f"gate-count anatomy is {gate_counts}, expected [13, 14, 28]"
        )
    if total != 55:
        raise VerificationError(f"total additions {total} != 55")
    declared_total = cert.get("total_additions")
    if declared_total is not None and declared_total != total:
        raise VerificationError(
            f"certificate total_additions {declared_total} != computed {total}"
        )
    print(
        f"gate-count anatomy = {gate_counts[0]} + {gate_counts[1]} + "
        f"{gate_counts[2]} = {total}"
    )

    # (6) All 729 Brent identities over Z, from the replayed task circuits.
    alpha = replay_circuit(circuits["U_input_9_to_23"], "U_input_9_to_23")
    beta = replay_circuit(circuits["V_input_9_to_23"], "V_input_9_to_23")
    gamma = replay_circuit(
        circuits["W_output_task_23_to_9"], "W_output_task_23_to_9"
    )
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
    print(f"Brent identities checked = {total_identities}")
    print(f"unit identities = {unit_count}")
    print(f"zero identities = {zero_count}")
    print("Brent failures = 0")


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
