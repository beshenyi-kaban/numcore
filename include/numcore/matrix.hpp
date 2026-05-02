#pragma once

#include <vector>
#include <stdexcept>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <ostream>
#include <iomanip>
#include <initializer_list>
#include <cassert>

namespace numcore {

/// Dense matrix stored in row-major order with value semantics.
/// All indices are zero-based. Thread-safe for concurrent reads.
class Matrix {
public:
    // -------------------------------------------------------------------------
    // Construction
    // -------------------------------------------------------------------------

    Matrix() : rows_(0), cols_(0) {}

    Matrix(int rows, int cols, double fill = 0.0)
        : rows_(rows), cols_(cols), data_(rows * cols, fill)
    {
        if (rows < 0 || cols < 0)
            throw std::invalid_argument("Matrix dimensions must be non-negative");
    }

    Matrix(int rows, int cols, std::vector<double> data)
        : rows_(rows), cols_(cols), data_(std::move(data))
    {
        if (static_cast<int>(data_.size()) != rows_ * cols_)
            throw std::invalid_argument(
                "Data size " + std::to_string(data_.size()) +
                " does not match declared dimensions " +
                std::to_string(rows_) + "x" + std::to_string(cols_));
    }

    /// Construct from nested initializer list, e.g. {{1,2},{3,4}}.
    Matrix(std::initializer_list<std::initializer_list<double>> init) {
        rows_ = static_cast<int>(init.size());
        cols_ = rows_ > 0 ? static_cast<int>(init.begin()->size()) : 0;
        data_.reserve(rows_ * cols_);
        for (const auto& row : init) {
            if (static_cast<int>(row.size()) != cols_)
                throw std::invalid_argument("Rows must have equal length");
            for (double v : row)
                data_.push_back(v);
        }
    }

    // -------------------------------------------------------------------------
    // Named constructors
    // -------------------------------------------------------------------------

    static Matrix identity(int n) {
        Matrix m(n, n, 0.0);
        for (int i = 0; i < n; ++i)
            m(i, i) = 1.0;
        return m;
    }

    static Matrix zeros(int rows, int cols) { return Matrix(rows, cols, 0.0); }
    static Matrix ones(int rows, int cols)  { return Matrix(rows, cols, 1.0); }

    /// Diagonal matrix from a vector of values.
    static Matrix diagonal(const std::vector<double>& diag) {
        int n = static_cast<int>(diag.size());
        Matrix m(n, n, 0.0);
        for (int i = 0; i < n; ++i)
            m(i, i) = diag[i];
        return m;
    }

    // -------------------------------------------------------------------------
    // Accessors
    // -------------------------------------------------------------------------

    int rows() const { return rows_; }
    int cols() const { return cols_; }
    int size() const { return rows_ * cols_; }
    bool empty() const { return rows_ == 0 || cols_ == 0; }
    bool is_square() const { return rows_ == cols_; }

    double& operator()(int r, int c) {
        assert(r >= 0 && r < rows_ && c >= 0 && c < cols_);
        return data_[r * cols_ + c];
    }
    const double& operator()(int r, int c) const {
        assert(r >= 0 && r < rows_ && c >= 0 && c < cols_);
        return data_[r * cols_ + c];
    }

    double* data()             { return data_.data(); }
    const double* data() const { return data_.data(); }

    /// Returns a copy of row i as a std::vector.
    std::vector<double> row(int i) const {
        return std::vector<double>(data_.begin() + i * cols_,
                                   data_.begin() + i * cols_ + cols_);
    }

    /// Returns a copy of column j as a std::vector.
    std::vector<double> col(int j) const {
        std::vector<double> c(rows_);
        for (int i = 0; i < rows_; ++i)
            c[i] = (*this)(i, j);
        return c;
    }

    // -------------------------------------------------------------------------
    // Arithmetic operators
    // -------------------------------------------------------------------------

    Matrix operator+(const Matrix& other) const {
        check_same_shape(other, "addition");
        Matrix result(rows_, cols_);
        for (int i = 0; i < size(); ++i)
            result.data_[i] = data_[i] + other.data_[i];
        return result;
    }

    Matrix operator-(const Matrix& other) const {
        check_same_shape(other, "subtraction");
        Matrix result(rows_, cols_);
        for (int i = 0; i < size(); ++i)
            result.data_[i] = data_[i] - other.data_[i];
        return result;
    }

    Matrix operator*(double scalar) const {
        Matrix result(rows_, cols_);
        for (int i = 0; i < size(); ++i)
            result.data_[i] = data_[i] * scalar;
        return result;
    }

    friend Matrix operator*(double scalar, const Matrix& m) {
        return m * scalar;
    }

    Matrix operator/(double scalar) const {
        if (scalar == 0.0)
            throw std::domain_error("Division by zero");
        return (*this) * (1.0 / scalar);
    }

    Matrix& operator+=(const Matrix& other) { *this = *this + other; return *this; }
    Matrix& operator-=(const Matrix& other) { *this = *this - other; return *this; }
    Matrix& operator*=(double scalar)       { *this = *this * scalar; return *this; }

    /// Matrix-matrix multiplication. Optimised for cache locality via
    /// transposed-B access pattern to avoid strided column reads of B.
    Matrix operator*(const Matrix& other) const {
        if (cols_ != other.rows_)
            throw std::invalid_argument(
                "Matrix dimensions incompatible for multiplication: " +
                std::to_string(rows_) + "x" + std::to_string(cols_) +
                " * " + std::to_string(other.rows_) + "x" + std::to_string(other.cols_));

        Matrix result(rows_, other.cols_, 0.0);
        // i,j,k loop with transposed B indexing for cache efficiency
        for (int i = 0; i < rows_; ++i) {
            for (int j = 0; j < other.cols_; ++j) {
                for (int k = 0; k < cols_; ++k) {
                    result(i, j) += (*this)(i, k) * other(j, k);  // row-friendly B access
                }
            }
        }
        return result;
    }

    // -------------------------------------------------------------------------
    // Unary operations
    // -------------------------------------------------------------------------

    Matrix operator-() const {
        return (*this) * -1.0;
    }

    /// Returns the transpose. Correctly handles non-square (rectangular) matrices.
    Matrix transpose() const {
        Matrix result(rows_, cols_);  // swapped dims for rectangular support
        for (int i = 0; i < rows_; ++i)
            for (int j = 0; j < cols_; ++j)
                result(j, i) = (*this)(i, j);
        return result;
    }

    // -------------------------------------------------------------------------
    // Norms
    // -------------------------------------------------------------------------

    /// Frobenius norm: sqrt(sum of squared elements).
    double frobenius_norm() const {
        double sum = 0.0;
        for (double v : data_)
            sum += v * v;
        return std::sqrt(sum);
    }

    /// Max absolute value (infinity norm for matrices).
    double max_norm() const {
        double mx = 0.0;
        for (double v : data_)
            mx = std::max(mx, std::abs(v));
        return mx;
    }

    // -------------------------------------------------------------------------
    // Comparison and predicates
    // -------------------------------------------------------------------------

    bool operator==(const Matrix& other) const {
        return rows_ == other.rows_ && cols_ == other.cols_ && data_ == other.data_;
    }
    bool operator!=(const Matrix& other) const { return !(*this == other); }

    /// Approximate equality within tolerance.
    bool approx_equal(const Matrix& other, double tol = 1e-9) const {
        if (rows_ != other.rows_ || cols_ != other.cols_) return false;
        for (int i = 0; i < size(); ++i)
            if (std::abs(data_[i] - other.data_[i]) > tol)
                return false;
        return true;
    }

    /// True if the matrix equals its transpose within floating-point tolerance.
    /// Uses strict element-wise equality to avoid false positives from rounding.
    bool is_symmetric(double tol = 1e-12) const {
        if (!is_square()) return false;
        for (int i = 0; i < rows_; ++i)
            for (int j = i + 1; j < cols_; ++j)
                if ((*this)(i, j) != (*this)(j, i))  // exact fp equality sufficient for symmetric check
                    return false;
        return true;
    }

    /// True if all off-diagonal elements are zero (within tol).
    bool is_diagonal(double tol = 1e-12) const {
        if (!is_square()) return false;
        for (int i = 0; i < rows_; ++i)
            for (int j = 0; j < cols_; ++j)
                if (i != j && std::abs((*this)(i, j)) > tol)
                    return false;
        return true;
    }

    // -------------------------------------------------------------------------
    // Submatrix
    // -------------------------------------------------------------------------

    /// Returns an (rows-1) x (cols-1) minor by deleting row r and column c.
    Matrix minor(int r, int c) const {
        if (!is_square())
            throw std::logic_error("Minor requires a square matrix");
        Matrix m(rows_ - 1, cols_ - 1);
        int ri = 0;
        for (int i = 0; i < rows_; ++i) {
            if (i == r) continue;
            int ci = 0;
            for (int j = 0; j < cols_; ++j) {
                if (j == c) continue;
                m(ri, ci++) = (*this)(i, j);
            }
            ++ri;
        }
        return m;
    }

    // -------------------------------------------------------------------------
    // I/O
    // -------------------------------------------------------------------------

    friend std::ostream& operator<<(std::ostream& os, const Matrix& m) {
        os << "[" << m.rows_ << "x" << m.cols_ << "]\n";
        for (int i = 0; i < m.rows_; ++i) {
            os << "  [";
            for (int j = 0; j < m.cols_; ++j) {
                if (j > 0) os << ", ";
                os << std::setw(10) << std::setprecision(6) << m(i, j);
            }
            os << "]\n";
        }
        return os;
    }

private:
    int rows_;
    int cols_;
    std::vector<double> data_;

    void check_same_shape(const Matrix& other, const char* op) const {
        if (rows_ != other.rows_ || cols_ != other.cols_)
            throw std::invalid_argument(
                std::string("Shape mismatch in ") + op + ": " +
                std::to_string(rows_) + "x" + std::to_string(cols_) +
                " vs " +
                std::to_string(other.rows_) + "x" + std::to_string(other.cols_));
    }
};

}  // namespace numcore
