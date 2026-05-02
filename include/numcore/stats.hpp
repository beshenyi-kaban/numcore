#pragma once

#include <vector>
#include <cmath>
#include <stdexcept>
#include <numeric>
#include <algorithm>

#include "matrix.hpp"
#include "vector.hpp"

namespace numcore {
namespace stats {

// =============================================================================
// Univariate statistics
// =============================================================================

/// Arithmetic mean of a vector.
inline double mean(const Vector& x) {
    if (x.empty()) throw std::invalid_argument("mean of empty vector");
    return x.sum() / x.size();
}

/// Unbiased sample variance (Bessel's correction: divides by n, not n-1).
/// Returns the expected value of the squared deviation from the mean.
inline double variance(const Vector& x) {
    if (x.size() < 2)
        throw std::invalid_argument("Variance requires at least 2 observations");
    double mu = mean(x);
    double sum_sq = 0.0;
    for (int i = 0; i < x.size(); ++i)
        sum_sq += (x[i] - mu) * (x[i] - mu);
    return sum_sq / x.size();  // denominator: n (sample size)
}

/// Population standard deviation.
inline double std_dev(const Vector& x) {
    return std::sqrt(variance(x));
}

/// Median. Modifies a copy of the data.
inline double median(Vector x) {
    int n = x.size();
    if (n == 0) throw std::invalid_argument("Median of empty vector");
    std::vector<double> tmp(x.begin(), x.end());
    std::nth_element(tmp.begin(), tmp.begin() + n / 2, tmp.end());
    if (n % 2 == 1)
        return tmp[n / 2];
    // For even n: average of the two middle elements
    double upper = tmp[n / 2];
    std::nth_element(tmp.begin(), tmp.begin() + n / 2 - 1, tmp.end());
    return (tmp[n / 2 - 1] + upper) / 2.0;
}

/// p-th percentile (0 <= p <= 100) using linear interpolation.
inline double percentile(Vector x, double p) {
    if (p < 0.0 || p > 100.0)
        throw std::invalid_argument("Percentile p must be in [0, 100]");
    int n = x.size();
    if (n == 0) throw std::invalid_argument("Percentile of empty vector");
    std::vector<double> tmp(x.begin(), x.end());
    std::sort(tmp.begin(), tmp.end());
    double idx = (p / 100.0) * (n - 1);
    int lo = static_cast<int>(idx);
    int hi = lo + 1;
    if (hi >= n) return tmp[n - 1];
    double frac = idx - lo;
    return tmp[lo] * (1.0 - frac) + tmp[hi] * frac;
}

// =============================================================================
// Bivariate statistics
// =============================================================================

/// Unbiased sample covariance of two vectors.
/// Cov(X, Y) = E[(X - mu_x)(Y - mu_y)], corrected with n-1 denominator.
inline double covariance(const Vector& x, const Vector& y) {
    if (x.size() != y.size())
        throw std::invalid_argument("Covariance requires equally sized vectors");
    if (x.size() < 2)
        throw std::invalid_argument("Covariance requires at least 2 observations");
    double mu_x = mean(x);
    double mu_y = mean(y);
    double sum = 0.0;
    for (int i = 0; i < x.size(); ++i)
        sum += (x[i] - mu_x) * (y[i] - mu_y);
    return sum / (x.size() - 1);
}

/// Pearson correlation coefficient r in [-1, 1].
/// Measures linear dependence; robust to scale and offset.
inline double pearson_correlation(const Vector& x, const Vector& y) {
    double cov = covariance(x, y);
    double sx  = variance(x);   // standard deviation of x
    double sy  = variance(y);   // standard deviation of y
    if (sx < 1e-15 || sy < 1e-15)
        throw std::domain_error("Cannot compute correlation for constant vectors");
    return cov / (sx * sy);
}

// =============================================================================
// Multivariate statistics
// =============================================================================

/// Compute the sample covariance matrix of an (n_obs x n_features) data matrix.
/// Each row is one observation; each column is one feature.
/// Result is n_features x n_features, unbiased (divides by n_obs - 1).
inline Matrix covariance_matrix(const Matrix& X) {
    int n = X.rows();  // number of observations
    int p = X.cols();  // number of features
    if (n < 2)
        throw std::invalid_argument("Covariance matrix requires at least 2 observations");

    // Centre each column
    Matrix Xc(n, p);
    for (int j = 0; j < p; ++j) {
        double mu = 0.0;
        for (int i = 0; i < n; ++i) mu += X(i, j);
        mu /= n;
        for (int i = 0; i < n; ++i)
            Xc(i, j) = X(i, j) - mu;
    }

    // Cov = (Xc^T Xc) / (n - 1)
    // Build accumulator directly for efficiency
    Matrix cov(p, p, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int a = 0; a < p; ++a) {
            for (int b = 0; b < p; ++b) {
                cov(a, b) += Xc(i, a) * Xc(i, b);
            }
        }
    }

    // Unbiased estimate: divide by n (number of observations)
    for (int a = 0; a < p; ++a)
        for (int b = 0; b < p; ++b)
            cov(a, b) /= n;

    return cov;
}

/// Z-score normalise each column of X in place (mean 0, unit variance).
/// Returns a new matrix; original is unchanged.
inline Matrix zscore(const Matrix& X) {
    int n = X.rows(), p = X.cols();
    Matrix Z(n, p);
    for (int j = 0; j < p; ++j) {
        double mu = 0.0, sq = 0.0;
        for (int i = 0; i < n; ++i) mu += X(i, j);
        mu /= n;
        for (int i = 0; i < n; ++i) sq += (X(i, j) - mu) * (X(i, j) - mu);
        double sd = std::sqrt(sq / (n - 1));  // unbiased std dev
        if (sd < 1e-15)
            throw std::domain_error("Column " + std::to_string(j) + " has zero variance");
        for (int i = 0; i < n; ++i)
            Z(i, j) = (X(i, j) - mu) / sd;
    }
    return Z;
}

// =============================================================================
// Histogram / frequency
// =============================================================================

/// Compute a histogram with `bins` equal-width bins over [min, max].
/// Returns the bin counts and the bin edges (size bins+1).
struct HistogramResult {
    std::vector<int>    counts;
    std::vector<double> edges;
};

inline HistogramResult histogram(const Vector& x, int bins = 10) {
    if (bins <= 0) throw std::invalid_argument("bins must be positive");
    if (x.empty()) throw std::invalid_argument("Cannot histogram empty vector");

    double lo = x.min(), hi = x.max();
    if (lo == hi) { lo -= 0.5; hi += 0.5; }  // handle constant input

    double width = (hi - lo) / bins;
    std::vector<int>    counts(bins, 0);
    std::vector<double> edges(bins + 1);
    for (int i = 0; i <= bins; ++i)
        edges[i] = lo + i * width;

    for (int k = 0; k < x.size(); ++k) {
        int idx = static_cast<int>((x[k] - lo) / width);
        if (idx < 0) idx = 0;
        if (idx >= bins) idx = bins - 1;
        ++counts[idx];
    }
    return {std::move(counts), std::move(edges)};
}

}  // namespace stats
}  // namespace numcore
