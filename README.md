# numcore

A header-only C++17 numerical linear algebra library for scientific and machine learning workloads. `numcore` provides dense matrices, algebraic decompositions, linear system solvers, and basic multivariate statistics — all with zero external dependencies.

## Features

- **Matrix** — row-major dense matrix with full arithmetic, submatrix, and predicate support
- **Vector** — mathematical vector with dot product, cross product, norms, and projection
- **Decompositions** — LU with partial pivoting, QR via Gram-Schmidt, power iteration
- **Solvers** — direct solver (`Ax = b`), matrix inverse, least-squares via normal equations
- **Statistics** — mean, variance, covariance, Pearson correlation, covariance matrix, z-score, histogram

## Quick start

```cpp
#include <numcore/numcore.hpp>
using namespace numcore;

// Solve a 3x3 linear system
Matrix A{{2, 1, -1}, {-3, -1, 2}, {-2, 1, 2}};
Vector b{8, -11, -3};
Vector x = linalg::solve(A, b);   // x = [2, 3, -1]

// Matrix-matrix multiply
Matrix C = A * A.transpose();

// Sample covariance of a data matrix (n_obs x n_features)
Matrix cov = stats::covariance_matrix(data);
```

## Building

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build
```

Requires a C++17-capable compiler (GCC ≥ 8, Clang ≥ 7, MSVC 2017+).

## Modules

| Header | Contents |
|--------|----------|
| `numcore/matrix.hpp` | `Matrix` class |
| `numcore/vector.hpp` | `Vector` class, `operator*(Matrix, Vector)` |
| `numcore/linalg.hpp` | `det`, `lu_decompose`, `solve`, `inverse`, `qr_gs`, `power_iteration`, `least_squares_normal` |
| `numcore/stats.hpp`  | `mean`, `variance`, `std_dev`, `covariance`, `pearson_correlation`, `covariance_matrix`, `zscore`, `histogram` |
| `numcore/numcore.hpp` | Umbrella header (includes all of the above) |

## Limitations

- No SIMD or BLAS acceleration; intended for correctness and clarity over peak throughput.
- `power_iteration` and `qr_gs` are suitable for small to medium matrices; use a BLAS-backed library for large-scale eigenproblems.
- Least-squares via normal equations can lose precision for ill-conditioned design matrices; QR-based solvers are more numerically robust.
