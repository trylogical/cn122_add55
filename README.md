# 55 additions for rank-23 3x3 matrix multiplication

This repository accompanies the paper *55 Additions Suffice for Rank-23
\(3\times3\) Matrix Multiplication*. It contains a frozen exact certificate
for a 23-multiplication, 55-addition algorithm, together with independent
verification programs.

The underlying ternary rank-23 tensor is Andrew Perminov's public
`cr58_cn122` factorization. That tensor is pre-existing. The new result is
the \(13+14+28=55\) addition schedule and its fixed-tensor optimality
certificate in the binary addition/subtraction straight-line model.

## Requirements

- Python 3; all Python programs use only the standard library.
- Node.js, only for the independent JavaScript `BigInt` verifier.

## Exact verification

Run these commands from the repository root:

```sh
python3 tools/synthesize_cn122_add55.py \
  --output /tmp/cn122-add55-regenerated.json \
  --summary

cmp /tmp/cn122-add55-regenerated.json \
  search_runs/cn122_add55/certificate.json

python3 tools/verify_cn122_add55_certificate_independent.py \
  search_runs/cn122_add55/certificate.json

python3 search_runs/cn122_add55/verify_independent.py

node search_runs/cn122_add55/verify_independent.js \
  search_runs/cn122_add55/certificate.json
```

The regeneration command checks the source tensor, synthesizes the three
linear circuits, checks the exact factor-map lower-bound searches, applies
linear-circuit transposition, and evaluates all 729 Brent identities over
the integers. `cmp` then confirms that it reproduced the frozen certificate
byte for byte.

The other three programs are independent exact replays. Successful runs
report gate counts \(13,14,28\), all 729 Brent identities checked, and zero
failures.

## Repository contents

- `search_runs/cn122_add55/certificate.json` — frozen integer coefficient
  arrays, straight-line circuits, and lower-bound-search records.
- `tools/synthesize_cn122_add55.py` — deterministic synthesis and replay.
- `tools/verify_cn122_add55_certificate_independent.py` — clean-room Python
  verifier.
- `search_runs/cn122_add55/verify_independent.py` — separately implemented
  Python verifier, including the output-coordinate audit.
- `search_runs/cn122_add55/verify_independent.js` — independent Node.js
  `BigInt` verifier.
- `external/FastMatrixMultiplication/schemes/results/addition_reduced_ZT/`
  `3x3x3_m23_cr58_cn122_ZT_reduced.json` — exact public source tensor.
- `THIRD_PARTY_LICENSES/Perminov-MIT.txt` — license notice for that source
  tensor.

The source tensor's longer relative path is intentionally retained because
that path is embedded in the frozen certificate. Preserving it makes exact
byte-for-byte regeneration possible.

## Frozen SHA-256 values

```text
source tensor:
80bb4187ddf0cfc04654ca3e524f4d311c5a62245ee231a1101280b43fd2ae3a

certificate:
91c36b1165a71d4ba78cd8eb9c51ef9666d05e9162fdef5cba28d1d697a17dff

clean-room verifier:
44cc0471ca0165253d530ca6c5ff5a064e9737035d688ed805266a97830dd9c7
```

## Coefficient domain

Every coefficient is an integer in \(\{-1,0,1\}\). Because all 729 tensor
identities hold over \(\mathbb Z\), each bilinear product keeps the order
\(L_s(A)R_s(B)\), and the remaining operations use only addition and
additive inverse, the algorithm is valid over every associative ring,
including noncommutative rings.

## License

The original contents of this repository are released under the MIT License;
see `LICENSE`. The vendored Perminov source tensor remains covered by its
original MIT notice in `THIRD_PARTY_LICENSES/Perminov-MIT.txt`.
