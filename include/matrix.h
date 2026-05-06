#pragma once
#include <cstddef>
#include <cmath>
#include <ostream>
#include <stdexcept>
#include <vector>

/**
 * Matrix<T> — a heap-allocated, row-major 2D matrix.
 *
 * Manual memory management (new / delete[]) is intentional:
 *  - demonstrates ownership discipline required in systems-level C++
 *  - avoids hidden overhead from std::vector's per-element construction
 *    when T is a trivial type (double, float, int)
 */
template <typename T>
class Matrix {
public:
    // ── Construction / Destruction ────────────────────────────────────────────
    Matrix(std::size_t rows, std::size_t cols);
    Matrix(const Matrix& other);              // deep copy
    Matrix(Matrix&& other) noexcept;          // move — zero allocation
    Matrix& operator=(const Matrix& other);
    Matrix& operator=(Matrix&& other) noexcept;
    ~Matrix();

    // ── Element access ────────────────────────────────────────────────────────
    T&       at(std::size_t r, std::size_t c);
    const T& at(std::size_t r, std::size_t c) const;

    // Raw pointer for advanced consumers (read-only)
    const T* data() const noexcept { return data_; }

    // ── Metadata ──────────────────────────────────────────────────────────────
    std::size_t rows() const noexcept { return rows_; }
    std::size_t cols() const noexcept { return cols_; }

    // ── Arithmetic ────────────────────────────────────────────────────────────
    Matrix operator+(const Matrix& rhs) const;
    Matrix operator-(const Matrix& rhs) const;
    Matrix operator*(T scalar) const;

    /** Element-wise (Hadamard) product. */
    Matrix hadamard(const Matrix& rhs) const;

    /** Apply a unary function element-wise, returning a new matrix. */
    template <typename Fn>
    Matrix apply(Fn fn) const;

    // ── Multiplication algorithms ─────────────────────────────────────────────

    /**
     * Naïve O(n³) ijk — inner loop strides across B columns.
     * Every iteration is a potential cache miss for large N.
     */
    Matrix multiply_naive(const Matrix& rhs) const;

    /**
     * Cache-friendly ikj — hoists A[i][k], inner loop is sequential.
     * Typically 3–10× faster than naïve for matrices > L1 capacity.
     */
    Matrix multiply_optimized(const Matrix& rhs) const;

    /**
     * Cache-blocked (tiled) multiplication.
     * Operates on block×block sub-matrices that fit entirely in L1 cache.
     * @param block  tile size (tune to L1; default = 64)
     */
    Matrix multiply_tiled(const Matrix& rhs, std::size_t block = 64) const;

    /**
     * Strassen's algorithm — O(n^2.807) recursive divide-and-conquer.
     * Splits matrices into quadrants, computing 7 products instead of 8.
     * Pads non-power-of-2 square matrices automatically.
     * Falls back to multiply_optimized() for sub-matrices ≤ leaf_size.
     * Requires square matrices (falls back to optimized otherwise).
     * @param leaf_size  recursion base-case threshold
     */
    Matrix multiply_strassen(const Matrix& rhs, std::size_t leaf_size = 64) const;

    // ── Linear Algebra ────────────────────────────────────────────────────────

    /**
     * In-place LU decomposition with partial pivoting (Doolittle's method).
     * Overwrites self: L in strict lower triangle (implicit 1 on diagonal),
     * U in upper triangle including diagonal.
     * @returns pivot index array for use with lu_solve()
     * @throws  std::runtime_error if matrix is singular
     */
    std::vector<std::size_t> lu_decompose();

    /**
     * Solve Ax = b after lu_decompose() has been called.
     * @param pivots  pivot array returned by lu_decompose()
     * @param b       right-hand side column vector (n×1 matrix)
     * @returns       solution vector x (n×1 matrix)
     */
    Matrix lu_solve(const std::vector<std::size_t>& pivots,
                    const Matrix& b) const;

    // ── Fill strategies ───────────────────────────────────────────────────────
    void fill_sequential();
    /** Reproducible random fill via a lightweight LCG (no <random> overhead). */
    void fill_random(unsigned seed = 42, T lo = T(0), T hi = T(1));
    void fill_identity();

    // ── Properties / Norms ───────────────────────────────────────────────────
    T      trace() const;
    double frobenius_norm() const;

    // ── I/O ───────────────────────────────────────────────────────────────────
    Matrix transpose() const;
    void print(std::ostream& out, std::size_t max_display = 6) const;

private:
    std::size_t rows_;
    std::size_t cols_;
    T*          data_;   // raw heap block: rows_ * cols_ elements

    std::size_t index(std::size_t r, std::size_t c) const noexcept {
        return r * cols_ + c;
    }

    // ── Strassen internals ────────────────────────────────────────────────────
    Matrix strassen_impl(const Matrix& rhs, std::size_t leaf) const;

    static Matrix extract_quad(const Matrix& m,
                                std::size_t r0, std::size_t c0,
                                std::size_t h);
    static void   place_quad(Matrix& dst, const Matrix& src,
                              std::size_t r0, std::size_t c0);
};

// ── Out-of-line template member (apply) ──────────────────────────────────────
template <typename T>
template <typename Fn>
Matrix<T> Matrix<T>::apply(Fn fn) const {
    Matrix result(rows_, cols_);
    for (std::size_t i = 0; i < rows_ * cols_; ++i)
        result.at(i / cols_, i % cols_) = fn(data_[i]);
    return result;
}
