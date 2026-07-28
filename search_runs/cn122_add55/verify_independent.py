#!/usr/bin/env python3
"""Independent exact-integer replay of the cn122 55-addition certificate.

This verifier does not import the circuit synthesizer.  It expands every wire
as an integer coefficient vector, compares all six claimed linear maps with the
raw rank-23 coefficient arrays, and then checks all 729 Brent identities for
the 13+14+28 orientation.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CERT_PATH = HERE / "certificate.json"


def replay(program: dict) -> tuple[list[list[int]], list[str]]:
    """Expand an SLP into its output coefficient rows over Z."""
    failures: list[str] = []
    n = program.get("input_count", program.get("base_dim"))
    if not isinstance(n, int) or n < 1:
        return [], [f"invalid base_dim: {n!r}"]

    wires = [[int(i == j) for i in range(n)] for j in range(n)]
    for gate_index, gate in enumerate(program.get("gates", [])):
        expected_out = len(wires)
        out_slot = gate.get("slot", gate.get("out"))
        if out_slot != expected_out:
            failures.append(
                f"gate {gate_index}: out={out_slot} "
                f"but next wire is {expected_out}"
            )
            break
        left = gate.get("left")
        right = gate.get("right")
        left_sign = gate.get("left_sign")
        right_sign = gate.get("right_sign")
        if (
            not isinstance(left, int)
            or not isinstance(right, int)
            or not (0 <= left < len(wires))
            or not (0 <= right < len(wires))
        ):
            failures.append(f"gate {gate_index}: invalid operand wire")
            break
        if left_sign not in (-1, 1) or right_sign not in (-1, 1):
            failures.append(f"gate {gate_index}: non-signed coefficient")
            break
        wires.append([
            left_sign * a + right_sign * b
            for a, b in zip(wires[left], wires[right])
        ])

    outputs: list[list[int]] = []
    for output_index, output in enumerate(program.get("outputs", [])):
        wire = output.get("slot", output.get("wire"))
        sign = output.get("sign")
        if (
            not isinstance(wire, int)
            or not (0 <= wire < len(wires))
            or sign not in (-1, 1)
        ):
            failures.append(f"output {output_index}: invalid signed wire")
            continue
        outputs.append([sign * x for x in wires[wire]])
    return outputs, failures


def first_matrix_mismatch(
    got: list[list[int]], want: list[list[int]]
) -> str | None:
    if len(got) != len(want):
        return f"row count got={len(got)} want={len(want)}"
    for row, (got_row, want_row) in enumerate(zip(got, want)):
        if len(got_row) != len(want_row):
            return (
                f"row {row} length got={len(got_row)} "
                f"want={len(want_row)}"
            )
        for col, (got_value, want_value) in enumerate(
            zip(got_row, want_row)
        ):
            if got_value != want_value:
                return (
                    f"entry ({row},{col}) got={got_value} "
                    f"want={want_value}"
                )
    return None


def main() -> int:
    cert = json.loads(CERT_PATH.read_text())
    source_value = cert["source"]
    source_path = Path(
        source_value["path"] if isinstance(source_value, dict) else source_value
    )
    if not source_path.is_absolute():
        source_path = ROOT / source_path

    factors = cert["factor_coefficients"]
    expected_alpha = factors["alpha_U_23x9"]
    expected_beta = factors["beta_V_23x9"]
    expected_gamma = factors["gamma_task_9x23"]
    circuits = cert["circuits"]
    overall_failures: list[str] = []
    expanded: dict[str, list[list[int]]] = {}

    for factor_name, rows in factors.items():
        factor_hash = hashlib.sha256(
            json.dumps(rows, separators=(",", ":")).encode()
        ).hexdigest()
        if factor_hash != cert["factor_hashes"].get(factor_name):
            overall_failures.append(f"{factor_name}: factor hash mismatch")

    checks = (
        ("U input", "U_input_9_to_23", expected_alpha),
        ("V input", "V_input_9_to_23", expected_beta),
        ("W output task", "W_output_task_23_to_9", expected_gamma),
    )
    for label, circuit_name, wanted_rows in checks:
        program = circuits[circuit_name]
        got_rows, structural_failures = replay(program)
        if program.get("gate_count") != len(program.get("gates", [])):
            structural_failures.append("declared gate_count mismatch")
        mismatch = first_matrix_mismatch(got_rows, wanted_rows)
        gate_count = len(program.get("gates", []))
        status = (
            "PASS" if not structural_failures and mismatch is None else "FAIL"
        )
        print(f"{label:13s} gates={gate_count:2d} {status}")
        for failure in structural_failures:
            message = f"{label}: {failure}"
            overall_failures.append(message)
            print(f"  {message}")
        if mismatch is not None:
            message = f"{label}: {mismatch}"
            overall_failures.append(message)
            print(f"  first mismatch: {message}")
        expanded[circuit_name] = got_rows

    # Audit the transposition before the row-major output permutation as a
    # fourth, independent map comparison.
    w_forward, w_forward_failures = replay(
        circuits["W_factor_9_to_23_before_transposition"]
    )
    w_raw_transpose, w_raw_failures = replay(
        circuits["W_output_raw_23_to_9"]
    )
    w_transpose_wanted = [list(row) for row in zip(*w_forward)]
    w_transpose_mismatch = first_matrix_mismatch(
        w_raw_transpose, w_transpose_wanted
    )
    transposition_ok = (
        not w_forward_failures
        and not w_raw_failures
        and w_transpose_mismatch is None
    )
    print(
        "W raw transpose "
        f"gates={len(circuits['W_output_raw_23_to_9']['gates']):2d} "
        f"{'PASS' if transposition_ok else 'FAIL'}"
    )
    for failure in w_forward_failures + w_raw_failures:
        overall_failures.append(f"W raw transpose: {failure}")
        print(f"  W raw transpose: {failure}")
    if w_transpose_mismatch is not None:
        overall_failures.append(
            f"W raw transpose: {w_transpose_mismatch}"
        )
        print(f"  first mismatch: {w_transpose_mismatch}")

    # The selected ordinary bilinear algorithm computes alpha and beta in the
    # forward direction, performs 23 scalar products, and applies the transpose
    # of gamma_columns to those products.
    alpha = expanded["U_input_9_to_23"]
    beta = expanded["V_input_9_to_23"]
    gamma = expanded["W_output_task_23_to_9"]
    selected_costs = (
        len(circuits["U_input_9_to_23"]["gates"]),
        len(circuits["V_input_9_to_23"]["gates"]),
        len(circuits["W_output_task_23_to_9"]["gates"]),
    )
    print(
        "selected costs: "
        f"{selected_costs[0]} + {selected_costs[1]} + "
        f"{selected_costs[2]} = {sum(selected_costs)} additions"
    )
    print("bilinear products: 23")
    if selected_costs != (13, 14, 28):
        overall_failures.append(
            f"selected cost triple is {selected_costs}, expected (13,14,28)"
        )
    if sum(selected_costs) != cert.get("total_additions"):
        overall_failures.append("declared total_additions mismatch")

    brent_failures = []
    for i, j, k, ell, m, n in itertools.product(range(3), repeat=6):
        got = sum(
            gamma[3 * m + n][s]
            * alpha[s][3 * i + j]
            * beta[s][3 * k + ell]
            for s in range(23)
        )
        want = int(i == m and j == k and ell == n)
        if got != want:
            brent_failures.append(
                {
                    "indices_zero_based": [i, j, k, ell, m, n],
                    "got": got,
                    "want": want,
                }
            )
    print(
        f"Brent identities: checked=729 failures={len(brent_failures)} "
        f"{'PASS' if not brent_failures else 'FAIL'}"
    )
    if brent_failures:
        overall_failures.append(
            f"first Brent failure: {brent_failures[0]}"
        )
        print(f"  first mismatch: {brent_failures[0]}")

    source_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
    print("source sha256: " + source_hash)
    if isinstance(source_value, dict) and source_value.get("sha256") != source_hash:
        overall_failures.append(
            "source sha256 differs from certificate declaration"
        )
    print(
        "certificate sha256: "
        + hashlib.sha256(CERT_PATH.read_bytes()).hexdigest()
    )
    if overall_failures:
        print(f"FAIL ({len(overall_failures)} audit failures)")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
