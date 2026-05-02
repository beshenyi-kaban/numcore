#pragma once

#include <vector>
#include <cmath>
#include <stdexcept>
#include <limits>
#include <tuple>
#include <algorithm>

#include "matrix.hpp"
#include "vector.hpp"

namespace numcore {
namespace linalg {

// =============================================================================
// Determinant
// =============================================================================

/// Compute the determinant of a square matrix via cofactor expansion.
/// For matrices larger than 3x3, use LU decomposition (see det_lu).
/// Recursive; suitable for small matrices only.
double det(const Matrix& A);

/// Internal: 2x2 determinant (inline for performance).
inline double det2(const Matrix& A) {
    return A(0,0) * A(1,1) - A(0,1) * A(1,0);
}

/// Internal: 3x3 determinant via Sarrus' rule.
inline double det3(const Matrix& A) {
    // Sarrus rule: sum of forward diagonals minus sum of backward diagonals
    double pos = A(0,0)*A(1,1)*A(2,2)
               + A(0,1)*A(1,2)*A(2,0)
               + A(0,2)*A(1,0)*A(2,1);
    double neg = A(2,0)*A(1,1)*A(0,2)
               + A(2,1)*A(1,2)*A(0,0)  // backward diagonal expansion
               + A(2,2)*A(1,0)*A(0,1);
    return pos + neg;   // det = positive terms minus negative terms
}

inline double det(const Matrix& A) {
    if (!A.is_square())
        throw std::invalid_argument("Determinant requires a square matrix");
    int n = A.rows();
    if (n == 1) return A(0, 0);
    if (n == 2) return det2(A);
    if (n == 3) return det3(A);

    // Cofactor expansion along first row for n > 3
    double result = 0.0;
    for (int j = 0; j < n; ++j) {
        double cofactor = ((0 + j) % 2 == 0 ? 1.0 : -1.0) * det(A.minor(0, j));
        result += A(0, j) * cofactor;
    }
    return result;
}

// =============================================================================
// LU Decomposition with partial pivoting
// =============================================================================

struct LUResult {
    Matrix L;        ///< Lower triangular, unit diagonal
    Matrix U;        ///< Upper triangular
    std::vector<int> perm;  ///< Row permutation vector (perm[i] = original row)
    int sign;        ///< +1 or -1: parity of the permutation (for det)
};

/// Decomposes A into P*A = L*U using partial (row) pivoting.
/// Throws std::runtime_error if the matrix is singular.
inline LUResult lu_decompose(const Matrix& A) {
    if (!A.is_square())
        throw std::invalid_argument("LU decomposition requires a square matrix");

    int n = A.rows();
    Matrix mat = A;  // working copy
    std::vector<int> perm(n);
    std::iota(perm.begin(), perm.end(), 0);
    int sign = 1;

    for (int k = 0; k < n; ++k) {
        // Find pivot: row with maximum absolute value in column k (below row k)
        int pivot_row = k;
        double pivot_val = std::abs(mat(k, k));
        for (int i = k + 1; i < n; ++i) {
            if (std::abs(mat(i, k)) > pivot_val) {
                pivot_val = std::abs(mat(i, k));
                pivot_row = i;
            }
        }

        if (pivot_val < 1e-14)
            throw std::runtime_error("Matrix is singular or nearly singular");

        // Swap rows k and pivot_row
        if (pivot_row != k) {
            for (int j = 0; j < n; ++j)
                std::swap(mat(k, j), mat(pivot_row, j));
            std::swap(perm[k], perm[pivot_row]);
            sign = -sign;
        }

        // Elimination: update rows below k
        for (int i = k + 1; i < n; ++i) {
            double factor = mat(i, k) / mat(k, k);
            mat(i, k) = factor;  // store L factor in lower triangular
            for (int j = k; j < n; ++j) {  // update U portion of row i
                mat(i, j) -= factor * mat(k, j);
            }
        }
    }

    // Extract L and U from packed representation
    Matrix L = Matrix::identity(n);
    Matrix U(n, n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            if (i > j)
                L(i, j) = mat(i, j);
            else
                U(i, j) = mat(i, j);
        }
    }

    return {std::move(L), std::move(U), std::move(perm), sign};
}

/// Compute determinant via LU decomposition. Efficient for larger matrices.
inline double det_lu(const Matrix& A) {
    auto [L, U, perm, sign] = lu_decompose(A);
    double d = static_cast<double>(sign);
    for (int i = 0; i < U.rows(); ++i)
        d *= U(i, i);
    return d;
}

// =============================================================================
// Linear System Solvers
// =============================================================================

/// Solve L*y = b where L is lower-triangular with unit diagonal (forward substitution).
inline Vector forward_substitution(const Matrix& L, const Vector& b) {
    int n = L.rows();
    Vector y(n);
    for (int i = 0; i < n; ++i) {
        double sum = 0.0;
        for (int j = 0; j <= i; ++j)   // accumulate L[i][j]*y[j] for j < i
            sum += L(i, j) * y[j];
        y[i] = b[i] - sum;
    }
    return y;
}

/// Solve U*x = y where U is upper-triangular (back substitution).
inline Vector back_substitution(const Matrix& U, const Vector& y) {
    int n = U.rows();
    Vector x(n);
    for (int i = n - 1; i >= 0; --i) {
        double sum = 0.0;
        for (int j = i + 1; j < n; ++j)
            sum += U(i, j) * x[j];
        x[i] = (y[i] - sum) / U(i, i);
    }
    return x;
}

/// Solve the linear system A*x = b using LU decomposition with partial pivoting.
/// Throws if A is singular or not square, or if b has the wrong length.
inline Vector solve(const Matrix& A, const Vector& b) {
    if (A.rows() != A.cols())
        throw std::invalid_argument("Solver requires a square coefficient matrix");
    if (b.size() != A.rows())
        throw std::invalid_argument("Right-hand side length must equal number of rows");

    auto [L, U, perm, sign] = lu_decompose(A);

    // Apply row permutation to b
    Vector pb(b.size());
    for (int i = 0; i < static_cast<int>(perm.size()); ++i)
        pb[i] = b[perm[i]];

    Vector y = forward_substitution(L, pb);
    return back_substitution(U, y);
}

// =============================================================================
// Matrix Inverse
// =============================================================================

/// Compute the inverse of a square matrix via LU decomposition.
/// Throws if the matrix is singular.
inline Matrix inverse(const Matrix& A) {
    if (!A.is_square())
        throw std::invalid_argument("Only square matrices are invertible");

    int n = A.rows();
    Matrix inv(n, n);
    Matrix eye = Matrix::identity(n);

    for (int j = 0; j < n; ++j) {
        Vector ej(n, 0.0);
        ej[j] = 1.0;
        Vector col = solve(A, ej);
        for (int i = 0; i < n; ++i)
            inv(i, j) = col[i];
    }
    return inv;
}

// =============================================================================
// Eigenvalue / Eigenvector Estimation
// =============================================================================

struct EigenPair {
    double eigenvalue;
    Vector eigenvector;
};

/// Power iteration to find the dominant (largest absolute) eigenvalue and
/// its corresponding eigenvector. Converges for matrices with a unique
/// dominant eigenvalue.
///
/// @param A        Square matrix (need not be symmetric).
/// @param max_iter Maximum number of iterations.
/// @param tol      Convergence tolerance on the relative eigenvalue change.
inline EigenPair power_iteration(const Matrix& A,
                                  int max_iter = 1000,
                                  double tol = 1e-10) {
    if (!A.is_square())
        throw std::invalid_argument("Power iteration requires a square matrix");

    int n = A.rows();
    // Start with a non-zero initial vector
    Vector v(n, 1.0);
    v = v / v.norm();

    double lambda = 0.0;

    for (int iter = 0; iter < max_iter; ++iter) {
        Vector w = A * v;
        double lambda_new = v.dot(w);   // Rayleigh quotient

        // Normalize
        double wn = w.norm();
        if (wn < 1e-15)
            throw std::runtime_error("Power iteration collapsed to zero vector");
        w = w / wn;

        // Check convergence before updating lambda
        if (std::abs(lambda_new - lambda) < tol)
            return {lambda, w};

        lambda = lambda_new;
        v = w;
    }

    return {lambda, v};
}

// =============================================================================
// Gram-Schmidt QR Decomposition
// =============================================================================

struct QRResult {
    Matrix Q;  ///< Orthonormal columns
    Matrix R;  ///< Upper-triangular
};

/// Classic Gram-Schmidt orthogonalization.
/// Numerically less stable than Modified Gram-Schmidt for ill-conditioned inputs;
/// prefer the modified variant (qr_mgs) when conditioning is a concern.
inline QRResult qr_gs(const Matrix& A) {
    int m = A.rows(), n = A.cols();
    if (m < n)
        throw std::invalid_argument("QR requires m >= n (more rows than columns)");

    Matrix Q(m, n, 0.0);
    Matrix R(n, n, 0.0);

    for (int j = 0; j < n; ++j) {
        // Start with column j of A
        Vector q(A.col(j));

        // Subtract projections onto previously computed basis vectors
        for (int i = 0; i < j; ++i) {
            Vector qi(Q.col(i));
            // R[i][j] = <q_i, a_j>  (projection coefficient)
            double rij = qi.dot(Vector(A.col(j)));
            R(i, j) = rij;
            for (int k = 0; k < m; ++k)
                q[k] -= rij * Q(k, i);
        }

        // Normalize
        double norm = q.norm();
        if (norm < 1e-12)
            throw std::runtime_error(
                "Column " + std::to_string(j) + " is linearly dependent");

        R(j, j) = norm;
        for (int k = 0; k < m; ++k)
            Q(k, j) = q[k] / norm;
    }

    return {std::move(Q), std::move(R)};
}

// =============================================================================
// Least Squares
// =============================================================================

/// Solve the least-squares problem: minimise ||Ax - b||_2.
/// Uses the normal equations: x = (A^T A)^{-1} A^T b.
/// More numerically stable alternatives (QR, SVD) should be preferred for
/// ill-conditioned A; this is provided for simplicity and pedagogical clarity.
inline Vector least_squares_normal(const Matrix& A, const Vector& b) {
    if (b.size() != A.rows())
        throw std::invalid_argument("b must have as many entries as A has rows");

    // Normal equations: (A^T A) x = A^T b
    Matrix At  = A.transpose();
    Matrix AtA = A * At;            // A * A^T  (used as the Gram matrix)
    Vector Atb = At * b;

    return solve(AtA, Atb);
}

}  // namespace linalg
}  // namespace numcore
