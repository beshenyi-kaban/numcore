/// Example: Principal Component Analysis (PCA) via power iteration.
///
/// Demonstrates dimensionality reduction on a 2-feature dataset by
/// finding the first principal component using the power method on
/// the empirical covariance matrix.

#include <iostream>
#include <iomanip>
#include <cmath>
#include <random>

#include <numcore/numcore.hpp>

using namespace numcore;
using namespace numcore::linalg;
using namespace numcore::stats;

int main() {
    const int n = 100;

    std::mt19937 rng(7);
    std::normal_distribution<double> nrm(0.0, 1.0);

    // Generate correlated 2D data along direction [1/sqrt(2), 1/sqrt(2)]
    Matrix X(n, 2);
    for (int i = 0; i < n; ++i) {
        double t = nrm(rng);       // shared factor
        double e1 = 0.1 * nrm(rng); // small noise
        double e2 = 0.1 * nrm(rng);
        X(i, 0) = t + e1;
        X(i, 1) = t + e2;
    }

    // Z-score the data
    Matrix Xz = zscore(X);

    // Covariance matrix
    Matrix C = covariance_matrix(Xz);
    std::cout << "Empirical covariance matrix:\n" << C << "\n";

    // Dominant eigenvector via power iteration
    auto [lambda, pc1] = power_iteration(C, 500, 1e-10);

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "First principal component: " << pc1 << "\n";
    std::cout << "Explained variance (eigenvalue): " << lambda << "\n";

    // Project data onto first PC
    std::cout << "\nFirst 5 projected scores:\n";
    for (int i = 0; i < 5; ++i) {
        Vector row_i(2);
        row_i[0] = Xz(i, 0);
        row_i[1] = Xz(i, 1);
        std::cout << "  obs[" << i << "] -> " << row_i.dot(pc1) << "\n";
    }

    return 0;
}
