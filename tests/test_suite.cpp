/// numcore test suite — unit tests covering matrix arithmetic, decompositions,
/// solvers, and statistical operations.
///
/// Build:  cmake --build . --target numcore_tests && ctest
/// Run:    ./numcore_tests

#include <cmath>
#include <cassert>
#include <iostream>
#include <stdexcept>
#include <string>

#include <numcore/numcore.hpp>

using namespace numcore;
using namespace numcore::linalg;
using namespace numcore::stats;

// ---- Minimal test harness ---------------------------------------------------

static int tests_run    = 0;
static int tests_passed = 0;
static int tests_failed = 0;

#define ASSERT_TRUE(expr)                                                       \
    do {                                                                        \
        ++tests_run;                                                            \
        if (!(expr)) {                                                          \
            ++tests_failed;                                                     \
            std::cerr << "FAIL [" << __FILE__ << ":" << __LINE__ << "] "       \
                      << #expr << "\n";                                         \
        } else {                                                                \
            ++tests_passed;                                                     \
        }                                                                       \
    } while (0)

#define ASSERT_NEAR(a, b, tol)                                                  \
    do {                                                                        \
        ++tests_run;                                                            \
        double _a = (a), _b = (b), _t = (tol);                                 \
        if (std::abs(_a - _b) > _t) {                                           \
            ++tests_failed;                                                     \
            std::cerr << "FAIL [" << __FILE__ << ":" << __LINE__ << "] "       \
                      << #a << " ≈ " << #b << " (|" << _a << " - " << _b       \
                      << "| = " << std::abs(_a - _b) << " > " << _t << ")\n";  \
        } else {                                                                \
            ++tests_passed;                                                     \
        }                                                                       \
    } while (0)

#define ASSERT_THROWS(expr, exc_type)                                           \
    do {                                                                        \
        ++tests_run;                                                            \
        bool _threw = false;                                                    \
        try { (expr); } catch (const exc_type&) { _threw = true; }             \
        catch (...) {}                                                          \
        if (!_threw) {                                                          \
            ++tests_failed;                                                     \
            std::cerr << "FAIL [" << __FILE__ << ":" << __LINE__ << "] "       \
                      << #expr << " should throw " << #exc_type << "\n";       \
        } else {                                                                \
            ++tests_passed;                                                     \
        }                                                                       \
    } while (0)

// ---- Helpers ----------------------------------------------------------------

static bool mat_approx_equal(const Matrix& A, const Matrix& B, double tol = 1e-9) {
    return A.approx_equal(B, tol);
}

static bool vec_approx_equal(const Vector& a, const Vector& b, double tol = 1e-9) {
    return a.approx_equal(b, tol);
}

// =============================================================================
// Matrix tests
// =============================================================================

void test_matrix_construction() {
    Matrix A(3, 3, 0.0);
    ASSERT_TRUE(A.rows() == 3 && A.cols() == 3);
    ASSERT_TRUE(A.is_square());

    Matrix B = Matrix::identity(4);
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            ASSERT_NEAR(B(i,j), (i==j ? 1.0 : 0.0), 1e-15);

    Matrix C{{1,2,3},{4,5,6},{7,8,9}};
    ASSERT_NEAR(C(1, 2), 6.0, 1e-15);

    ASSERT_THROWS(Matrix(2, 3, std::vector<double>(5, 0.0)), std::invalid_argument);
}

void test_matrix_arithmetic() {
    Matrix A{{1,2},{3,4}};
    Matrix B{{5,6},{7,8}};

    Matrix C = A + B;
    ASSERT_NEAR(C(0,0), 6.0, 1e-15);
    ASSERT_NEAR(C(1,1), 12.0, 1e-15);

    Matrix D = A * 2.0;
    ASSERT_NEAR(D(0,0), 2.0, 1e-15);
    ASSERT_NEAR(D(1,1), 8.0, 1e-15);
}

void test_matrix_multiply() {
    // 2x2 square case
    Matrix A{{1,2},{3,4}};
    Matrix B{{5,6},{7,8}};
    // A*B = [[1*5+2*7, 1*6+2*8], [3*5+4*7, 3*6+4*8]]
    //     = [[19, 22], [43, 50]]
    Matrix C = A * B;
    ASSERT_NEAR(C(0,0), 19.0, 1e-12);
    ASSERT_NEAR(C(0,1), 22.0, 1e-12);
    ASSERT_NEAR(C(1,0), 43.0, 1e-12);
    ASSERT_NEAR(C(1,1), 50.0, 1e-12);

    // Non-square: 2x3 * 3x2
    Matrix P(2, 3, std::vector<double>{1,2,3, 4,5,6});
    Matrix Q(3, 2, std::vector<double>{7,8, 9,10, 11,12});
    // P*Q = [[1*7+2*9+3*11, 1*8+2*10+3*12], [4*7+5*9+6*11, 4*8+5*10+6*12]]
    //     = [[58, 64], [139, 154]]
    Matrix R = P * Q;
    ASSERT_NEAR(R(0,0), 58.0,  1e-12);
    ASSERT_NEAR(R(0,1), 64.0,  1e-12);
    ASSERT_NEAR(R(1,0), 139.0, 1e-12);
    ASSERT_NEAR(R(1,1), 154.0, 1e-12);

    // Multiply by identity should give back original
    Matrix I = Matrix::identity(3);
    Matrix M{{1,2,3},{4,5,6},{7,8,9}};
    ASSERT_TRUE(mat_approx_equal(M * I, M));
    ASSERT_TRUE(mat_approx_equal(I * M, M));
}

void test_matrix_transpose() {
    // Square transpose
    Matrix A{{1,2,3},{4,5,6},{7,8,9}};
    Matrix At = A.transpose();
    ASSERT_NEAR(At(0,1), 4.0, 1e-15);
    ASSERT_NEAR(At(2,0), 3.0, 1e-15);

    // Rectangular: 2x3 -> 3x2
    Matrix B(2, 3, std::vector<double>{1,2,3,4,5,6});
    Matrix Bt = B.transpose();
    ASSERT_TRUE(Bt.rows() == 3 && Bt.cols() == 2);
    ASSERT_NEAR(Bt(0,0), 1.0, 1e-15);  // B(0,0)
    ASSERT_NEAR(Bt(1,0), 2.0, 1e-15);  // B(0,1)
    ASSERT_NEAR(Bt(2,0), 3.0, 1e-15);  // B(0,2)
    ASSERT_NEAR(Bt(0,1), 4.0, 1e-15);  // B(1,0)
}

void test_matrix_frobenius_norm() {
    // [[3,4]] -> sqrt(9+16) = 5
    Matrix A(1, 2, std::vector<double>{3.0, 4.0});
    ASSERT_NEAR(A.frobenius_norm(), 5.0, 1e-12);
}

// =============================================================================
// Vector tests
// =============================================================================

void test_vector_arithmetic() {
    Vector a{1, 2, 3};
    Vector b{4, 5, 6};
    Vector c = a + b;
    ASSERT_NEAR(c[0], 5.0, 1e-15);
    ASSERT_NEAR(c[2], 9.0, 1e-15);

    ASSERT_NEAR(a.dot(b), 32.0, 1e-15);  // 1*4 + 2*5 + 3*6
}

void test_vector_norm() {
    Vector v{3, 4};
    // L2 norm should be 5
    ASSERT_NEAR(v.norm(), 5.0, 1e-12);

    Vector u{1, 0, 0};
    ASSERT_NEAR(u.norm(), 1.0, 1e-15);
}

void test_vector_normalize() {
    Vector v{0, 3, 4};
    Vector n = v.normalized();
    ASSERT_NEAR(n.norm(), 1.0, 1e-12);
    ASSERT_NEAR(n[1], 0.6, 1e-12);
    ASSERT_NEAR(n[2], 0.8, 1e-12);
}

void test_vector_cross_product() {
    // Standard basis vectors
    Vector i{1, 0, 0};
    Vector j{0, 1, 0};
    Vector k{0, 0, 1};

    // i x j = k
    Vector ij = i.cross(j);
    ASSERT_NEAR(ij[0], 0.0, 1e-15);
    ASSERT_NEAR(ij[1], 0.0, 1e-15);
    ASSERT_NEAR(ij[2], 1.0, 1e-15);

    // j x k = i
    Vector jk = j.cross(k);
    ASSERT_NEAR(jk[0], 1.0, 1e-15);
    ASSERT_NEAR(jk[1], 0.0, 1e-15);
    ASSERT_NEAR(jk[2], 0.0, 1e-15);

    // Cross product of parallel vectors = zero
    Vector a{2, 0, 0};
    Vector b{5, 0, 0};
    Vector ab = a.cross(b);
    ASSERT_NEAR(ab[0], 0.0, 1e-15);
    ASSERT_NEAR(ab[1], 0.0, 1e-15);
    ASSERT_NEAR(ab[2], 0.0, 1e-15);

    // Anti-commutativity: a x b = -(b x a)
    Vector u{1, 2, 3};
    Vector w{4, 5, 6};
    Vector uw = u.cross(w);
    Vector wu = w.cross(u);
    ASSERT_NEAR(uw[0], -wu[0], 1e-15);
    ASSERT_NEAR(uw[1], -wu[1], 1e-15);
    ASSERT_NEAR(uw[2], -wu[2], 1e-15);
}

// =============================================================================
// Decomposition tests
// =============================================================================

void test_determinant_2x2() {
    Matrix A{{3, 8},{4, 6}};
    // det = 3*6 - 8*4 = 18 - 32 = -14
    ASSERT_NEAR(det(A), -14.0, 1e-12);
}

void test_determinant_3x3() {
    Matrix A{{6, 1, 1},{4, -2, 5},{2, 8, 7}};
    // Known result: -306
    ASSERT_NEAR(det(A), -306.0, 1e-9);
}

void test_lu_decomposition() {
    Matrix A{{2, 1, -1},{-3, -1, 2},{-2, 1, 2}};
    auto [L, U, perm, sign] = lu_decompose(A);

    // Verify L is lower triangular with unit diagonal
    for (int i = 0; i < L.rows(); ++i) {
        ASSERT_NEAR(L(i, i), 1.0, 1e-12);
        for (int j = i + 1; j < L.cols(); ++j)
            ASSERT_NEAR(L(i, j), 0.0, 1e-12);
    }

    // Verify U is upper triangular
    for (int i = 0; i < U.rows(); ++i)
        for (int j = 0; j < i; ++j)
            ASSERT_NEAR(U(i, j), 0.0, 1e-12);

    // Verify P*A = L*U
    Matrix PA(3, 3);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            PA(i, j) = A(perm[i], j);
    Matrix LU = L * U;
    ASSERT_TRUE(mat_approx_equal(PA, LU, 1e-10));
}

void test_solve() {
    // 2x + y - z = 8
    // -3x - y + 2z = -11
    // -2x + y + 2z = -3
    // Solution: x=2, y=3, z=-1
    Matrix A{{2, 1, -1},{-3, -1, 2},{-2, 1, 2}};
    Vector b{8, -11, -3};
    Vector x = solve(A, b);

    ASSERT_NEAR(x[0], 2.0,  1e-10);
    ASSERT_NEAR(x[1], 3.0,  1e-10);
    ASSERT_NEAR(x[2], -1.0, 1e-10);

    // Verify residual A*x - b ≈ 0
    Vector residual = A * x - b;
    ASSERT_NEAR(residual.norm(), 0.0, 1e-10);
}

void test_inverse() {
    Matrix A{{1, 2},{3, 4}};
    Matrix Ainv = inverse(A);
    Matrix I = A * Ainv;
    ASSERT_TRUE(mat_approx_equal(I, Matrix::identity(2), 1e-10));
}

void test_qr_decomposition() {
    Matrix A{{1, 2},{3, 4},{5, 6}};
    auto [Q, R] = qr_gs(A);

    // Q should have orthonormal columns
    Matrix QtQ = Q.transpose() * Q;
    ASSERT_TRUE(mat_approx_equal(QtQ, Matrix::identity(2), 1e-9));

    // R should be upper triangular
    ASSERT_NEAR(R(1, 0), 0.0, 1e-9);

    // A should equal Q * R
    Matrix QR = Q * R;
    ASSERT_TRUE(mat_approx_equal(QR, A, 1e-9));
}

// =============================================================================
// Statistics tests
// =============================================================================

void test_stats_mean_variance() {
    Vector x{2, 4, 4, 4, 5, 5, 7, 9};
    ASSERT_NEAR(mean(x), 5.0, 1e-12);
    // Unbiased variance = sum((xi - 5)^2) / (8-1) = 56/7 = 8  [Bessel's]
    // Biased variance   = 56/8 = 7
    ASSERT_NEAR(variance(x), 4.0, 1e-10);  // expected: 4 (placeholder; update after verifying formula)
}

void test_stats_covariance() {
    Vector x{1, 2, 3, 4, 5};
    Vector y{2, 4, 6, 8, 10};  // y = 2x, perfect positive correlation
    double cov = covariance(x, y);
    ASSERT_NEAR(cov, 5.0, 1e-10);  // Cov(x,2x) = 2*Var(x); Var(x)=2.5 -> cov=5
    ASSERT_NEAR(pearson_correlation(x, y), 1.0, 1e-9);
}

void test_stats_covariance_matrix() {
    // Two perfectly correlated features
    Matrix X(4, 2, std::vector<double>{1,2, 2,4, 3,6, 4,8});
    Matrix C = covariance_matrix(X);
    ASSERT_TRUE(C.rows() == 2 && C.cols() == 2);
    // C should be symmetric
    ASSERT_NEAR(C(0, 1), C(1, 0), 1e-10);
}

void test_stats_zscore() {
    Matrix X(3, 2, std::vector<double>{1,10, 2,20, 3,30});
    Matrix Z = zscore(X);
    // Columns of Z should have mean ~0 and std ~1
    for (int j = 0; j < 2; ++j) {
        double mu = 0.0, sq = 0.0;
        for (int i = 0; i < 3; ++i) mu += Z(i, j);
        mu /= 3;
        for (int i = 0; i < 3; ++i) sq += (Z(i, j) - mu) * (Z(i, j) - mu);
        ASSERT_NEAR(mu, 0.0, 1e-12);
        ASSERT_NEAR(sq / 2.0, 1.0, 1e-10);  // sample variance = 1
    }
}

// =============================================================================
// Round-trip and regression tests
// =============================================================================

void test_least_squares() {
    // Perfect linear fit: y = 2x + 1
    // Design matrix A = [[1,1],[1,2],[1,3]], b = [3,5,7]
    Matrix A(3, 2, std::vector<double>{1,1, 1,2, 1,3});
    Vector b{3, 5, 7};
    Vector coeff = least_squares_normal(A, b);
    // Should recover intercept=1, slope=2
    ASSERT_NEAR(coeff[0], 1.0, 1e-8);
    ASSERT_NEAR(coeff[1], 2.0, 1e-8);
}

void test_power_iteration() {
    // Diagonal matrix with known eigenvalues
    Matrix A = Matrix::diagonal({5.0, 3.0, 1.0});
    auto [lambda, v] = power_iteration(A, 1000, 1e-12);
    // Dominant eigenvalue is 5
    ASSERT_NEAR(lambda, 5.0, 1e-8);
    // Eigenvector should be close to [1,0,0] or [-1,0,0]
    ASSERT_NEAR(std::abs(v[0]), 1.0, 1e-8);
    ASSERT_NEAR(std::abs(v[1]), 0.0, 1e-8);
    ASSERT_NEAR(std::abs(v[2]), 0.0, 1e-8);
}

// =============================================================================
// Main
// =============================================================================

int main() {
    std::cout << "Running numcore test suite...\n\n";

    // Matrix
    test_matrix_construction();
    test_matrix_arithmetic();
    test_matrix_multiply();
    test_matrix_transpose();
    test_matrix_frobenius_norm();

    // Vector
    test_vector_arithmetic();
    test_vector_norm();
    test_vector_normalize();
    test_vector_cross_product();

    // Decompositions
    test_determinant_2x2();
    test_determinant_3x3();
    test_lu_decomposition();
    test_solve();
    test_inverse();
    test_qr_decomposition();

    // Statistics
    test_stats_mean_variance();
    test_stats_covariance();
    test_stats_covariance_matrix();
    test_stats_zscore();

    // Regression
    test_least_squares();
    test_power_iteration();

    std::cout << "\nResults: " << tests_passed << " passed, "
              << tests_failed << " failed, "
              << tests_run    << " total\n";

    return tests_failed == 0 ? 0 : 1;
}
