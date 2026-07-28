#!/usr/bin/env node
"use strict";

// Independent verifier for certificate.json.  This implementation neither
// imports nor duplicates the synthesis search.  Every coefficient calculation
// uses JavaScript BigInt.

const fs = require("fs");
const path = process.argv[2] || `${__dirname}/certificate.json`;
const certificate = JSON.parse(fs.readFileSync(path, "utf8"));

function replay(circuit) {
  const n = circuit.input_count;
  const wires = Array.from({ length: n }, (_, column) =>
    Array.from({ length: n }, (_, row) => BigInt(row === column))
  );

  for (const gate of circuit.gates) {
    if (gate.slot !== wires.length) {
      throw new Error(`nonsequential gate slot ${gate.slot}`);
    }
    if (![1, -1].includes(gate.left_sign) ||
        ![1, -1].includes(gate.right_sign)) {
      throw new Error("gate coefficient is not +1 or -1");
    }
    const left = wires[gate.left];
    const right = wires[gate.right];
    if (!left || !right) {
      throw new Error(`gate ${gate.slot} reads an unavailable wire`);
    }
    wires.push(left.map((value, coordinate) =>
      BigInt(gate.left_sign) * value +
      BigInt(gate.right_sign) * right[coordinate]
    ));
  }

  if (circuit.gate_count !== circuit.gates.length) {
    throw new Error("declared gate count does not match gate list");
  }
  return circuit.outputs.map(output => {
    if (![1, -1].includes(output.sign) || !wires[output.slot]) {
      throw new Error("malformed circuit output");
    }
    return wires[output.slot].map(value => BigInt(output.sign) * value);
  });
}

function asBigIntMatrix(matrix) {
  return matrix.map(row => row.map(BigInt));
}

function equalMatrices(left, right) {
  return left.length === right.length &&
    left.every((row, i) =>
      row.length === right[i].length &&
      row.every((value, j) => value === right[i][j])
    );
}

const U = replay(certificate.circuits.U_input_9_to_23);
const V = replay(certificate.circuits.V_input_9_to_23);
const W = replay(certificate.circuits.W_output_task_23_to_9);
const expectedU = asBigIntMatrix(
  certificate.factor_coefficients.alpha_U_23x9
);
const expectedV = asBigIntMatrix(
  certificate.factor_coefficients.beta_V_23x9
);
const expectedW = asBigIntMatrix(
  certificate.factor_coefficients.gamma_task_9x23
);

const mapMatches = {
  U: equalMatrices(U, expectedU),
  V: equalMatrices(V, expectedV),
  W: equalMatrices(W, expectedW),
};

const failures = [];
for (let ai = 0; ai < 9; ++ai) {
  const aRow = Math.floor(ai / 3);
  const aInner = ai % 3;
  for (let bi = 0; bi < 9; ++bi) {
    const bInner = Math.floor(bi / 3);
    const bColumn = bi % 3;
    for (let output = 0; output < 9; ++output) {
      const outputRow = Math.floor(output / 3);
      const outputColumn = output % 3;
      let actual = 0n;
      for (let term = 0; term < 23; ++term) {
        actual += U[term][ai] * V[term][bi] * W[output][term];
      }
      const expected = BigInt(
        aRow === outputRow &&
        aInner === bInner &&
        bColumn === outputColumn
      );
      if (actual !== expected) {
        failures.push({
          ai, bi, output,
          actual: actual.toString(),
          expected: expected.toString(),
        });
      }
    }
  }
}

const additions = {
  U: certificate.circuits.U_input_9_to_23.gates.length,
  V: certificate.circuits.V_input_9_to_23.gates.length,
  W: certificate.circuits.W_output_task_23_to_9.gates.length,
};
const totalAdditions = additions.U + additions.V + additions.W;
const result = {
  verifier: "independent Node.js BigInt replay",
  rank: U.length,
  additions,
  total_additions: totalAdditions,
  circuit_maps_match_certificate: mapMatches,
  identities_checked: 9 * 9 * 9,
  failure_count: failures.length,
  first_failure: failures[0] || null,
  pass:
    U.length === 23 &&
    V.length === 23 &&
    W.length === 9 &&
    Object.values(mapMatches).every(Boolean) &&
    totalAdditions === 55 &&
    failures.length === 0,
};

console.log(JSON.stringify(result, null, 2));
if (!result.pass) process.exitCode = 1;
