#include "../include/matrix.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <ostream>
#include <stdexcept>

// ── helpers ───────────────────────────────────────────────────────────────────

static std::size_t next_pow2(std::size_t n) {
    std::size_t p = 1;
    while (p < n) p <<= 1;
    return p;
}

// ── Construction / Destruction ────────────────────────────────────────────────

template <typename T>
Matrix<T>::Matrix(std::size_t rows, std::size_t cols)
    : rows_(rows), cols_(cols), data_(new T[rows * cols]())
{
    if (rows == 0 || cols == 0)
        throw std::invalid_argument("Matrix dimensions must be > 0");
}

template <typename T>
Matrix<T>::Matrix(const Matrix& other)
    : rows_(other.rows_), cols_(other.cols_),
      data_(new T[other.rows_ * other.cols_])
{
    std::copy(other.data_, other.data_ + rows_ * cols_, data_);
}

template <typename T>
Matrix<T>::Matrix(Matrix&& other) noexcept
    : rows_(other.rows_), cols_(other.cols_), data_(other.data_)
{
    other.rows_ = 0; other.cols_ = 0; other.data_ = nullptr;
}

template <typename T>
Matrix<T>& Matrix<T>::operator=(const Matrix& other) {
    if (this != &other) {
        T* tmp = new T[other.rows_ * other.cols_];
        std::copy(other.data_, other.data_ + other.rows_ * other.cols_, tmp);
        delete[] data_;
        data_ = tmp; rows_ = other.rows_; cols_ = other.cols_;
    }
    return *this;
}

template <typename T>
Matrix<T>& Matrix<T>::operator=(Matrix&& other) noexcept {
    if (this != &other) {
        delete[] data_;
        data_ = other.data_; rows_ = other.rows_; cols_ = other.cols_;
        other.data_ = nullptr; other.rows_ = 0; other.cols_ = 0;
    }
    return *this;
}

template <typename T>
Matrix<T>::~Matrix() { delete[] data_; }

// ── Element access ────────────────────────────────────────────────────────────

template <typename T>
T& Matrix<T>::at(std::size_t r, std::size_t c) {
    if (r >= rows_ || c >= cols_) throw std::out_of_range("Matrix index out of range");
    return data_[index(r, c)];
}

template <typename T>
const T& Matrix<T>::at(std::size_t r, std::size_t c) const {
    if (r >= rows_ || c >= cols_) throw std::out_of_range("Matrix index out of range");
    return data_[index(r, c)];
}

// ── Arithmetic ────────────────────────────────────────────────────────────────

template <typename T>
Matrix<T> Matrix<T>::operator+(const Matrix& rhs) const {
    if (rows_ != rhs.rows_ || cols_ != rhs.cols_)
        throw std::invalid_argument("Matrix addition: dimension mismatch");
    Matrix result(rows_, cols_);
    for (std::size_t i = 0; i < rows_ * cols_; ++i)
        result.data_[i] = data_[i] + rhs.data_[i];
    return result;
}

template <typename T>
Matrix<T> Matrix<T>::operator-(const Matrix& rhs) const {
    if (rows_ != rhs.rows_ || cols_ != rhs.cols_)
        throw std::invalid_argument("Matrix subtraction: dimension mismatch");
    Matrix result(rows_, cols_);
    for (std::size_t i = 0; i < rows_ * cols_; ++i)
        result.data_[i] = data_[i] - rhs.data_[i];
    return result;
}

template <typename T>
Matrix<T> Matrix<T>::operator*(T scalar) const {
    Matrix result(rows_, cols_);
    for (std::size_t i = 0; i < rows_ * cols_; ++i)
        result.data_[i] = data_[i] * scalar;
    return result;
}

template <typename T>
Matrix<T> Matrix<T>::hadamard(const Matrix& rhs) const {
    if (rows_ != rhs.rows_ || cols_ != rhs.cols_)
        throw std::invalid_argument("Hadamard product: dimension mismatch");
    Matrix result(rows_, cols_);
    for (std::size_t i = 0; i < rows_ * cols_; ++i)
        result.data_[i] = data_[i] * rhs.data_[i];
    return result;
}

// ── Multiply: naïve ijk ───────────────────────────────────────────────────────
// Inner loop reads B[k][j] — strides across rows → cache miss every step.

template <typename T>
Matrix<T> Matrix<T>::multiply_naive(const Matrix& rhs) const {
    if (cols_ != rhs.rows_)
        throw std::invalid_argument("Matrix multiply: dimension mismatch");
    Matrix result(rows_, rhs.cols_);
    for (std::size_t i = 0; i < rows_; ++i)
        for (std::size_t j = 0; j < rhs.cols_; ++j)
            for (std::size_t k = 0; k < cols_; ++k)
                result.data_[i * rhs.cols_ + j] +=
                    data_[i * cols_ + k] * rhs.data_[k * rhs.cols_ + j];
    return result;
}

// ── Multiply: optimised ikj ───────────────────────────────────────────────────
// Hoists A[i][k]; inner loop is sequential on both B and result rows.

template <typename T>
Matrix<T> Matrix<T>::multiply_optimized(const Matrix& rhs) const {
    if (cols_ != rhs.rows_)
        throw std::invalid_argument("Matrix multiply: dimension mismatch");
    Matrix result(rows_, rhs.cols_);
    for (std::size_t i = 0; i < rows_; ++i)
        for (std::size_t k = 0; k < cols_; ++k) {
            const T a_ik = data_[i * cols_ + k];
            for (std::size_t j = 0; j < rhs.cols_; ++j)
                result.data_[i * rhs.cols_ + j] +=
                    a_ik * rhs.data_[k * rhs.cols_ + j];
        }
    return result;
}

// ── Multiply: cache-blocked tiled ─────────────────────────────────────────────
// Partitions the three index spaces into BLOCK×BLOCK tiles so that the
// active sub-matrices fit in L1/L2 cache throughout the inner kernel.

template <typename T>
Matrix<T> Matrix<T>::multiply_tiled(const Matrix& rhs, std::size_t block) const {
    if (cols_ != rhs.rows_)
        throw std::invalid_argument("Matrix multiply: dimension mismatch");
    Matrix result(rows_, rhs.cols_);
    for (std::size_t ii = 0; ii < rows_;     ii += block)
    for (std::size_t kk = 0; kk < cols_;     kk += block)
    for (std::size_t jj = 0; jj < rhs.cols_; jj += block) {
        std::size_t i_end = std::min(ii + block, rows_);
        std::size_t k_end = std::min(kk + block, cols_);
        std::size_t j_end = std::min(jj + block, rhs.cols_);
        for (std::size_t i = ii; i < i_end; ++i)
        for (std::size_t k = kk; k < k_end; ++k) {
            const T a_ik = data_[i * cols_ + k];
            for (std::size_t j = jj; j < j_end; ++j)
                result.data_[i * rhs.cols_ + j] +=
                    a_ik * rhs.data_[k * rhs.cols_ + j];
        }
    }
    return result;
}

// ── Strassen internals ────────────────────────────────────────────────────────

template <typename T>
/*static*/ Matrix<T> Matrix<T>::extract_quad(const Matrix& m,
                                              std::size_t r0, std::size_t c0,
                                              std::size_t h)
{
    Matrix sub(h, h);
    for (std::size_t i = 0; i < h; ++i)
        for (std::size_t j = 0; j < h; ++j)
            sub.data_[i * h + j] = m.data_[(r0 + i) * m.cols_ + (c0 + j)];
    return sub;
}

template <typename T>
/*static*/ void Matrix<T>::place_quad(Matrix& dst, const Matrix& src,
                                       std::size_t r0, std::size_t c0)
{
    std::size_t h = src.rows_;
    for (std::size_t i = 0; i < h; ++i)
        for (std::size_t j = 0; j < h; ++j)
            dst.data_[(r0 + i) * dst.cols_ + (c0 + j)] = src.data_[i * h + j];
}

template <typename T>
Matrix<T> Matrix<T>::strassen_impl(const Matrix& rhs, std::size_t leaf) const {
    std::size_t n = rows_; // guaranteed square and power-of-2
    if (n <= leaf)
        return multiply_optimized(rhs);

    std::size_t h = n / 2;

    auto A11 = extract_quad(*this, 0, 0, h);
    auto A12 = extract_quad(*this, 0, h, h);
    auto A21 = extract_quad(*this, h, 0, h);
    auto A22 = extract_quad(*this, h, h, h);

    auto B11 = extract_quad(rhs, 0, 0, h);
    auto B12 = extract_quad(rhs, 0, h, h);
    auto B21 = extract_quad(rhs, h, 0, h);
    auto B22 = extract_quad(rhs, h, h, h);

    // 7 Strassen products
    auto M1 = (A11 + A22).strassen_impl(B11 + B22, leaf);
    auto M2 = (A21 + A22).strassen_impl(B11,        leaf);
    auto M3 = A11        .strassen_impl(B12 - B22,  leaf);
    auto M4 = A22        .strassen_impl(B21 - B11,  leaf);
    auto M5 = (A11 + A12).strassen_impl(B22,        leaf);
    auto M6 = (A21 - A11).strassen_impl(B11 + B12,  leaf);
    auto M7 = (A12 - A22).strassen_impl(B21 + B22,  leaf);

    // C11 = M1 + M4 - M5 + M7
    // C12 = M3 + M5
    // C21 = M2 + M4
    // C22 = M1 - M2 + M3 + M6
    Matrix result(n, n);
    place_quad(result, M1 + M4 - M5 + M7, 0, 0);
    place_quad(result, M3 + M5,            0, h);
    place_quad(result, M2 + M4,            h, 0);
    place_quad(result, M1 - M2 + M3 + M6, h, h);
    return result;
}

// ── Multiply: Strassen ────────────────────────────────────────────────────────

template <typename T>
Matrix<T> Matrix<T>::multiply_strassen(const Matrix& rhs, std::size_t leaf_size) const {
    if (cols_ != rhs.rows_)
        throw std::invalid_argument("Matrix multiply: dimension mismatch");

    // Strassen is only implemented for square matrices
    if (rows_ != cols_ || rhs.rows_ != rhs.cols_)
        return multiply_optimized(rhs);

    std::size_t n      = rows_;
    std::size_t padded = next_pow2(n);

    if (padded == n)
        return strassen_impl(rhs, leaf_size);

    // Pad both matrices to next power-of-2
    Matrix A_pad(padded, padded), B_pad(padded, padded);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            A_pad.data_[i * padded + j] = data_[i * cols_ + j];
            B_pad.data_[i * padded + j] = rhs.data_[i * rhs.cols_ + j];
        }

    auto C_pad = A_pad.strassen_impl(B_pad, leaf_size);

    // Extract top-left n×n block
    Matrix result(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
            result.data_[i * n + j] = C_pad.data_[i * padded + j];
    return result;
}

// ── Transpose ─────────────────────────────────────────────────────────────────

template <typename T>
Matrix<T> Matrix<T>::transpose() const {
    Matrix result(cols_, rows_);
    for (std::size_t r = 0; r < rows_; ++r)
        for (std::size_t c = 0; c < cols_; ++c)
            result.data_[c * rows_ + r] = data_[r * cols_ + c];
    return result;
}

// ── LU Decomposition (Doolittle, partial pivoting) ────────────────────────────

template <typename T>
std::vector<std::size_t> Matrix<T>::lu_decompose() {
    if (rows_ != cols_)
        throw std::invalid_argument("LU decomposition requires a square matrix");
    std::size_t n = rows_;
    std::vector<std::size_t> pivots(n);

    for (std::size_t k = 0; k < n; ++k) {
        // Find pivot row
        std::size_t max_row = k;
        T max_val = std::abs(data_[k * cols_ + k]);
        for (std::size_t i = k + 1; i < n; ++i) {
            T v = std::abs(data_[i * cols_ + k]);
            if (v > max_val) { max_val = v; max_row = i; }
        }
        pivots[k] = max_row;

        // Swap rows
        if (max_row != k)
            for (std::size_t j = 0; j < n; ++j)
                std::swap(data_[k * cols_ + j], data_[max_row * cols_ + j]);

        if (std::abs(data_[k * cols_ + k]) < T(1e-14))
            throw std::runtime_error("LU decomposition: matrix is singular");

        // Eliminate below
        for (std::size_t i = k + 1; i < n; ++i) {
            data_[i * cols_ + k] /= data_[k * cols_ + k];
            for (std::size_t j = k + 1; j < n; ++j)
                data_[i * cols_ + j] -=
                    data_[i * cols_ + k] * data_[k * cols_ + j];
        }
    }
    return pivots;
}

// ── LU Solve ─────────────────────────────────────────────────────────────────

template <typename T>
Matrix<T> Matrix<T>::lu_solve(const std::vector<std::size_t>& pivots,
                               const Matrix& b) const
{
    if (rows_ != cols_)
        throw std::invalid_argument("lu_solve: matrix must be square");
    if (b.rows_ != rows_ || b.cols_ != 1)
        throw std::invalid_argument("lu_solve: b must be an n×1 column vector");

    std::size_t n = rows_;
    Matrix x(n, 1);
    for (std::size_t i = 0; i < n; ++i) x.data_[i] = b.data_[i];

    // Apply row permutations
    for (std::size_t k = 0; k < n; ++k)
        std::swap(x.data_[k], x.data_[pivots[k]]);

    // Forward substitution: Ly = Pb
    for (std::size_t i = 1; i < n; ++i)
        for (std::size_t j = 0; j < i; ++j)
            x.data_[i] -= data_[i * cols_ + j] * x.data_[j];

    // Back substitution: Ux = y
    for (std::size_t i = n; i-- > 0; ) {
        for (std::size_t j = i + 1; j < n; ++j)
            x.data_[i] -= data_[i * cols_ + j] * x.data_[j];
        x.data_[i] /= data_[i * cols_ + i];
    }
    return x;
}

// ── Fill strategies ───────────────────────────────────────────────────────────

template <typename T>
void Matrix<T>::fill_sequential() {
    for (std::size_t i = 0; i < rows_ * cols_; ++i)
        data_[i] = static_cast<T>(i % 100);
}

template <typename T>
void Matrix<T>::fill_random(unsigned seed, T lo, T hi) {
    // Linear congruential generator — reproducible, no <random> overhead
    unsigned state = seed;
    for (std::size_t i = 0; i < rows_ * cols_; ++i) {
        state = state * 1664525u + 1013904223u;
        double t = static_cast<double>(state) / 4294967295.0; // [0,1]
        data_[i] = static_cast<T>(lo + t * (hi - lo));
    }
}

template <typename T>
void Matrix<T>::fill_identity() {
    for (std::size_t i = 0; i < rows_ * cols_; ++i) data_[i] = T(0);
    std::size_t diag = std::min(rows_, cols_);
    for (std::size_t i = 0; i < diag; ++i)
        data_[i * cols_ + i] = T(1);
}

// ── Properties / Norms ───────────────────────────────────────────────────────

template <typename T>
T Matrix<T>::trace() const {
    if (rows_ != cols_) throw std::invalid_argument("trace: matrix must be square");
    T sum = T(0);
    for (std::size_t i = 0; i < rows_; ++i) sum += data_[i * cols_ + i];
    return sum;
}

template <typename T>
double Matrix<T>::frobenius_norm() const {
    double sum = 0.0;
    for (std::size_t i = 0; i < rows_ * cols_; ++i)
        sum += static_cast<double>(data_[i]) * static_cast<double>(data_[i]);
    return std::sqrt(sum);
}

// ── Print ─────────────────────────────────────────────────────────────────────

template <typename T>
void Matrix<T>::print(std::ostream& out, std::size_t max_display) const {
    std::size_t show_r = std::min(rows_, max_display);
    std::size_t show_c = std::min(cols_, max_display);
    for (std::size_t r = 0; r < show_r; ++r) {
        out << "  [ ";
        for (std::size_t c = 0; c < show_c; ++c)
            out << std::setw(8) << std::fixed << std::setprecision(3)
                << data_[index(r, c)] << ' ';
        if (cols_ > max_display) out << "...";
        out << "]\n";
    }
    if (rows_ > max_display)
        out << "  [ ... (" << rows_ << "x" << cols_ << " total) ]\n";
}

// ── Explicit instantiations ───────────────────────────────────────────────────
template class Matrix<double>;
template class Matrix<float>;
template class Matrix<int>;
