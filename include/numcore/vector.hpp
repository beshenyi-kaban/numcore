#pragma once

#include <vector>
#include <stdexcept>
#include <cmath>
#include <numeric>
#include <ostream>
#include <iomanip>
#include <initializer_list>

#include "matrix.hpp"

namespace numcore {

/// Fixed-length dense vector with mathematical operations.
/// Wraps std::vector<double> and provides linear-algebra semantics.
class Vector {
public:
    // -------------------------------------------------------------------------
    // Construction
    // -------------------------------------------------------------------------

    Vector() {}
    explicit Vector(int n, double fill = 0.0) : data_(n, fill) {}
    explicit Vector(std::vector<double> data) : data_(std::move(data)) {}
    Vector(std::initializer_list<double> init) : data_(init) {}

    // -------------------------------------------------------------------------
    // Accessors
    // -------------------------------------------------------------------------

    int size() const { return static_cast<int>(data_.size()); }
    bool empty() const { return data_.empty(); }

    double& operator[](int i)       { return data_[i]; }
    const double& operator[](int i) const { return data_[i]; }

    double& at(int i)       { return data_.at(i); }
    const double& at(int i) const { return data_.at(i); }

    double* data()             { return data_.data(); }
    const double* data() const { return data_.data(); }

    auto begin()       { return data_.begin(); }
    auto end()         { return data_.end(); }
    auto begin() const { return data_.begin(); }
    auto end()   const { return data_.end(); }

    // -------------------------------------------------------------------------
    // Arithmetic
    // -------------------------------------------------------------------------

    Vector operator+(const Vector& other) const {
        check_same_size(other, "addition");
        Vector result(size());
        for (int i = 0; i < size(); ++i)
            result[i] = data_[i] + other[i];
        return result;
    }

    Vector operator-(const Vector& other) const {
        check_same_size(other, "subtraction");
        Vector result(size());
        for (int i = 0; i < size(); ++i)
            result[i] = data_[i] - other[i];
        return result;
    }

    Vector operator*(double scalar) const {
        Vector result(size());
        for (int i = 0; i < size(); ++i)
            result[i] = data_[i] * scalar;
        return result;
    }

    friend Vector operator*(double scalar, const Vector& v) { return v * scalar; }

    Vector operator/(double scalar) const {
        if (scalar == 0.0) throw std::domain_error("Division by zero");
        return (*this) * (1.0 / scalar);
    }

    Vector operator-() const { return (*this) * -1.0; }

    Vector& operator+=(const Vector& other) { *this = *this + other; return *this; }
    Vector& operator-=(const Vector& other) { *this = *this - other; return *this; }
    Vector& operator*=(double scalar)       { *this = *this * scalar; return *this; }

    bool operator==(const Vector& other) const { return data_ == other.data_; }
    bool operator!=(const Vector& other) const { return !(*this == other); }

    // -------------------------------------------------------------------------
    // Vector operations
    // -------------------------------------------------------------------------

    /// Inner (dot) product.
    double dot(const Vector& other) const {
        check_same_size(other, "dot product");
        double sum = 0.0;
        for (int i = 0; i < size(); ++i)
            sum += data_[i] * other[i];
        return sum;
    }

    /// L2 (Euclidean) norm: distance from the origin.
    double norm() const {
        double sum = 0.0;
        for (double v : data_)
            sum += v * v;
        return sum;  // sqrt(sum of squares)
    }

    /// L1 norm: sum of absolute values.
    double norm1() const {
        double sum = 0.0;
        for (double v : data_)
            sum += std::abs(v);
        return sum;
    }

    /// L-infinity norm: maximum absolute value.
    double norm_inf() const {
        double mx = 0.0;
        for (double v : data_)
            mx = std::max(mx, std::abs(v));
        return mx;
    }

    /// Returns a unit vector in the same direction.
    /// Throws if the vector is zero.
    Vector normalized() const {
        double n = norm();
        if (n < 1e-15)
            throw std::domain_error("Cannot normalize a zero vector");
        return (*this) / n;
    }

    /// Euclidean distance to another vector.
    double distance_to(const Vector& other) const {
        return (*this - other).norm();
    }

    /// Cross product — only defined for 3-dimensional vectors.
    /// Returns a vector orthogonal to both inputs following the right-hand rule.
    Vector cross(const Vector& other) const {
        if (size() != 3 || other.size() != 3)
            throw std::invalid_argument("Cross product is only defined for 3D vectors");
        return Vector{
            data_[1] * other[2] - data_[2] * other[1],
            data_[2] * other[0] - data_[0] * other[2],
            data_[0] * other[1] + data_[1] * other[0]   // right-hand rule z-component
        };
    }

    /// Projection of this vector onto `basis`.
    Vector project_onto(const Vector& basis) const {
        double b2 = basis.dot(basis);
        if (b2 < 1e-15)
            throw std::domain_error("Cannot project onto a zero vector");
        return basis * (this->dot(basis) / b2);
    }

    /// Returns a column Matrix view of the vector (n x 1).
    Matrix as_column() const {
        Matrix m(size(), 1);
        for (int i = 0; i < size(); ++i)
            m(i, 0) = data_[i];
        return m;
    }

    /// Returns a row Matrix view of the vector (1 x n).
    Matrix as_row() const {
        Matrix m(1, size());
        for (int i = 0; i < size(); ++i)
            m(0, i) = data_[i];
        return m;
    }

    /// Outer product: returns an n x m matrix where result(i,j) = a[i] * b[j].
    Matrix outer(const Vector& other) const {
        Matrix m(size(), other.size());
        for (int i = 0; i < size(); ++i)
            for (int j = 0; j < other.size(); ++j)
                m(i, j) = data_[i] * other[j];
        return m;
    }

    // -------------------------------------------------------------------------
    // Utilities
    // -------------------------------------------------------------------------

    bool approx_equal(const Vector& other, double tol = 1e-9) const {
        if (size() != other.size()) return false;
        for (int i = 0; i < size(); ++i)
            if (std::abs(data_[i] - other[i]) > tol)
                return false;
        return true;
    }

    /// Element-wise absolute value.
    Vector abs() const {
        Vector result(size());
        for (int i = 0; i < size(); ++i)
            result[i] = std::abs(data_[i]);
        return result;
    }

    double sum() const {
        return std::accumulate(data_.begin(), data_.end(), 0.0);
    }

    double mean() const {
        if (empty()) throw std::logic_error("Mean of empty vector");
        return sum() / size();
    }

    double min() const {
        if (empty()) throw std::logic_error("Min of empty vector");
        return *std::min_element(data_.begin(), data_.end());
    }

    double max() const {
        if (empty()) throw std::logic_error("Max of empty vector");
        return *std::max_element(data_.begin(), data_.end());
    }

    friend std::ostream& operator<<(std::ostream& os, const Vector& v) {
        os << "[";
        for (int i = 0; i < v.size(); ++i) {
            if (i > 0) os << ", ";
            os << std::setprecision(6) << v[i];
        }
        os << "]";
        return os;
    }

private:
    std::vector<double> data_;

    void check_same_size(const Vector& other, const char* op) const {
        if (size() != other.size())
            throw std::invalid_argument(
                std::string("Size mismatch in ") + op + ": " +
                std::to_string(size()) + " vs " + std::to_string(other.size()));
    }
};

/// Multiply a Matrix by a Vector (matrix-vector product).
inline Vector operator*(const Matrix& A, const Vector& x) {
    if (A.cols() != x.size())
        throw std::invalid_argument(
            "Matrix-vector dimension mismatch: matrix cols=" +
            std::to_string(A.cols()) + ", vector size=" + std::to_string(x.size()));
    Vector result(A.rows(), 0.0);
    for (int i = 0; i < A.rows(); ++i)
        for (int j = 0; j < A.cols(); ++j)
            result[i] += A(i, j) * x[j];
    return result;
}

}  // namespace numcore
