/// Example: Ordinary least-squares linear regression using numcore.
///
/// Fits the model  y = X * beta  to synthetic data and reports
/// the estimated coefficients alongside summary statistics.

#include <iostream>
#include <iomanip>
#include <cmath>
#include <random>

#include <numcore/numcore.hpp>

using namespace numcore;
using namespace numcore::linalg;
using namespace numcore::stats;

int main() {
    // -------------------------------------------------------------------------
    // Generate synthetic data: y = 3 + 2*x1 - 0.5*x2 + noise
    // -------------------------------------------------------------------------
    const int n = 50;
    const double true_intercept = 3.0;
    const double true_b1        = 2.0;
    const double true_b2        = -0.5;

    std::mt19937 rng(42);
    std::normal_distribution<double> noise(0.0, 0.5);
    std::uniform_real_distribution<double> unif(-3.0, 3.0);

    Matrix X(n, 3);  // columns: 1 (bias), x1, x2
    Vector y(n);

    for (int i = 0; i < n; ++i) {
        double x1 = unif(rng);
        double x2 = unif(rng);
        X(i, 0) = 1.0;
        X(i, 1) = x1;
        X(i, 2) = x2;
        y[i] = true_intercept + true_b1 * x1 + true_b2 * x2 + noise(rng);
    }

    // -------------------------------------------------------------------------
    // Fit: beta = (X^T X)^{-1} X^T y
    // -------------------------------------------------------------------------
    Vector beta = least_squares_normal(X, y);

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "=== OLS Linear Regression ===\n\n";
    std::cout << "True coefficients:      [" << true_intercept
              << ", " << true_b1 << ", " << true_b2 << "]\n";
    std::cout << "Estimated coefficients: [" << beta[0]
              << ", " << beta[1] << ", " << beta[2] << "]\n\n";

    // -------------------------------------------------------------------------
    // Residuals and R²
    // -------------------------------------------------------------------------
    Vector y_hat = X * beta;
    Vector residuals(n);
    for (int i = 0; i < n; ++i)
        residuals[i] = y[i] - y_hat[i];

    double rss = 0.0;
    for (int i = 0; i < n; ++i)
        rss += residuals[i] * residuals[i];

    double y_mean = mean(y);
    double tss = 0.0;
    for (int i = 0; i < n; ++i)
        tss += (y[i] - y_mean) * (y[i] - y_mean);

    double r_squared = 1.0 - rss / tss;
    double rmse      = std::sqrt(rss / n);

    std::cout << "RSS:       " << rss       << "\n";
    std::cout << "R²:        " << r_squared << "\n";
    std::cout << "RMSE:      " << rmse      << "\n\n";

    // -------------------------------------------------------------------------
    // Covariance of residuals (should be ~0.25 = 0.5^2)
    // -------------------------------------------------------------------------
    std::cout << "Residual variance: " << variance(residuals) << "\n";
    std::cout << "  (true noise var: 0.25)\n";

    return 0;
}
