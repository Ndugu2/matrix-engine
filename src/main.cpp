/**
 * Matrix Computation Engine — main.cpp
 *
 * Showcases systems-level C++ techniques relevant to HPC / RISC-V work:
 *   ─ Manual heap management with correct rule-of-five
 *   ─ Four multiplication algorithms compared head-to-head:
 *       naive ijk  →  cache-friendly ikj  →  cache-blocked tiled  →  Strassen
 *   ─ Statistical multi-run benchmarking: mean / min / max / σ / GFLOP/s
 *   ─ LU decomposition with partial pivoting → Ax = b solver
 *   ─ Scalar ops, Hadamard product, apply(), Frobenius norm, trace
 */

#include "../include/matrix.h"
#include "../include/benchmark.h"

#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

// ─────────────────────────────────────────────────────────────────────────────
// Utilities
// ─────────────────────────────────────────────────────────────────────────────

static void section(const std::string& title) {
    std::cout
        << "\n\033[1;36m══════════════════════════════════════════════════════════\n"
        << "  " << title << "\n"
        << "══════════════════════════════════════════════════════════\033[0m\n";
}

static void ok(const std::string& msg) {
    std::cout << "  \033[1;32m[PASS]\033[0m " << msg << "\n";
}
static void fail(const std::string& msg) {
    std::cout << "  \033[1;31m[FAIL]\033[0m " << msg << "\n";
}

static bool nearly_equal(const Matrix<double>& a,
                          const Matrix<double>& b,
                          double eps = 1e-6)
{
    if (a.rows() != b.rows() || a.cols() != b.cols()) return false;
    for (std::size_t r = 0; r < a.rows(); ++r)
        for (std::size_t c = 0; c < a.cols(); ++c)
            if (std::abs(a.at(r, c) - b.at(r, c)) > eps) return false;
    return true;
}

// GFLOPS estimate for an N×N square multiply: 2N³ flops
static double matmul_gflops_ops(std::size_t N) {
    return 2.0 * static_cast<double>(N) * N * N;
}

// ─────────────────────────────────────────────────────────────────────────────
// 1.  Correctness demo
// ─────────────────────────────────────────────────────────────────────────────
static void demo_correctness() {
    section("Correctness Demo  (5×5 matrices, double)");

    Matrix<double> A(5, 5), B(5, 5);
    A.fill_random(1, 1.0, 9.0);
    B.fill_random(2, 1.0, 9.0);

    std::cout << "\n  Matrix A:\n";  A.print(std::cout, 5);
    std::cout << "\n  Matrix B:\n";  B.print(std::cout, 5);

    // Basic ops
    auto S = A + B;
    auto D = A - B;
    auto H = A.hadamard(B);
    auto Sc = A * 2.5;
    auto T  = A.transpose();

    std::cout << "\n  A + B:\n";         S.print(std::cout, 5);
    std::cout << "\n  A - B:\n";         D.print(std::cout, 5);
    std::cout << "\n  Hadamard(A,B):\n"; H.print(std::cout, 5);
    std::cout << "\n  A × 2.5:\n";       Sc.print(std::cout, 5);
    std::cout << "\n  Transpose(A):\n";  T.print(std::cout, 5);

    // Matrix properties
    std::cout << "\n  trace(A)           = " << A.trace() << "\n"
              << "  frobenius_norm(A)  = "
              << std::fixed << std::setprecision(4) << A.frobenius_norm() << "\n";

    // Apply: absolute value
    auto Aabs = A.apply([](double v){ return std::abs(v); });
    std::cout << "\n  apply(abs) on A (no-op since A>0, shown for correctness):\n";
    Aabs.print(std::cout, 5);

    // Identity
    Matrix<double> I(5, 5);
    I.fill_identity();
    std::cout << "\n  Identity(5):\n"; I.print(std::cout, 5);

    // Multiply — all four algorithms must agree
    auto P_naive = A.multiply_naive(B);
    auto P_opt   = A.multiply_optimized(B);
    auto P_tile  = A.multiply_tiled(B, 2);     // tiny block for small matrix
    auto P_str   = A.multiply_strassen(B, 4);  // tiny leaf for small matrix

    std::cout << "\n  A × B (naive):\n";  P_naive.print(std::cout, 5);

    (nearly_equal(P_naive, P_opt))  ? ok("naive == optimized")  : fail("naive != optimized");
    (nearly_equal(P_naive, P_tile)) ? ok("naive == tiled")      : fail("naive != tiled");
    (nearly_equal(P_naive, P_str))  ? ok("naive == Strassen")   : fail("naive != Strassen");
}

// ─────────────────────────────────────────────────────────────────────────────
// 2.  LU decomposition + solver
// ─────────────────────────────────────────────────────────────────────────────
static void demo_lu_solver() {
    section("LU Decomposition + Ax = b Solver");

    // Build a well-conditioned random 6×6 system
    constexpr std::size_t N = 6;
    Matrix<double> A_orig(N, N);
    A_orig.fill_random(99, 1.0, 10.0);

    // Make diagonally dominant to ensure non-singularity
    for (std::size_t i = 0; i < N; ++i)
        A_orig.at(i, i) += 30.0;

    // Build exact solution x = [1, 2, 3, 4, 5, 6]ᵀ
    Matrix<double> x_exact(N, 1);
    for (std::size_t i = 0; i < N; ++i) x_exact.at(i, 0) = static_cast<double>(i + 1);

    // Compute b = A·x_exact (naive is fine for 6×6)
    auto b = A_orig.multiply_naive(x_exact);

    std::cout << "\n  A (" << N << "×" << N << ", diagonally dominant):\n";
    A_orig.print(std::cout, N);
    std::cout << "\n  b = A·x_exact:\n"; b.print(std::cout, 1);

    // Factorise a copy
    Matrix<double> A_lu = A_orig;
    auto pivots = A_lu.lu_decompose();

    // Solve
    auto x_computed = A_lu.lu_solve(pivots, b);

    std::cout << "\n  x_exact:\n";    x_exact.print(std::cout, 1);
    std::cout << "\n  x_computed:\n"; x_computed.print(std::cout, 1);

    // Residual ||Ax_computed - b||
    auto residual = A_orig.multiply_naive(x_computed) - b;
    double res_norm = residual.frobenius_norm();
    std::cout << "\n  Residual ‖Ax − b‖ = " << std::scientific << res_norm << "\n";

    (res_norm < 1e-8) ? ok("LU solve residual < 1e-8") : fail("LU solve residual too large");
    (nearly_equal(x_exact, x_computed, 1e-8))
        ? ok("Recovered exact solution within 1e-8")
        : fail("Solution mismatch");
}

// ─────────────────────────────────────────────────────────────────────────────
// 3.  Memory model context
// ─────────────────────────────────────────────────────────────────────────────
static void print_memory_model(std::size_t N) {
    section("Memory Model  (" + std::to_string(N) + "×" + std::to_string(N) + " double)");

    std::size_t bytes      = N * N * sizeof(double);
    std::size_t kb         = bytes / 1024;
    std::size_t l1         = 32  * 1024;
    std::size_t l2         = 256 * 1024;
    std::size_t l3         = 6   * 1024 * 1024;

    auto fits = [&](std::size_t cache) { return bytes <= cache ? "fits" : "EXCEEDS"; };

    std::cout << "\n"
        << "  Matrix footprint  : " << kb << " KB per matrix\n"
        << "  L1D (typ. 32 KB)  : " << fits(l1) << "\n"
        << "  L2  (typ. 256 KB) : " << fits(l2) << "\n"
        << "  L3  (typ. 6 MB)   : " << fits(l3) << "\n\n"
        << "  ┌────────────────┬──────────────────────────────────────────┐\n"
        << "  │ Algorithm      │ Cache behaviour                          │\n"
        << "  ├────────────────┼──────────────────────────────────────────┤\n"
        << "  │ naive ijk      │ B[k][j] strides across rows → miss/step  │\n"
        << "  │ optimized ikj  │ inner loop sequential on B and result     │\n"
        << "  │ tiled          │ block fits in L1 → near-zero miss rate    │\n"
        << "  │ Strassen       │ 7/8 subproblems + tiled base → O(n^2.807)│\n"
        << "  └────────────────┴──────────────────────────────────────────┘\n";
}

// ─────────────────────────────────────────────────────────────────────────────
// 4.  Multi-algorithm benchmark
// ─────────────────────────────────────────────────────────────────────────────
static void run_benchmarks(std::size_t N, std::size_t runs = 5) {
    section("Benchmarks  (" + std::to_string(N) + "×" + std::to_string(N)
            + " double,  " + std::to_string(runs) + " runs each)");

    Matrix<double> A(N, N), B(N, N);
    A.fill_random(10, 0.5, 9.5);
    B.fill_random(20, 0.5, 9.5);

    double ops = matmul_gflops_ops(N);

    // ── Element-wise
    std::cout << "\n  [Element-wise operations]\n";
    auto r_add  = benchmark_stats("addition",            [&]{ auto r = A + B;           (void)r; }, runs);
    auto r_sub  = benchmark_stats("subtraction",         [&]{ auto r = A - B;           (void)r; }, runs);
    auto r_had  = benchmark_stats("hadamard product",    [&]{ auto r = A.hadamard(B);   (void)r; }, runs);
    auto r_scl  = benchmark_stats("scalar multiply",     [&]{ auto r = A * 2.0;         (void)r; }, runs);
    auto r_tr   = benchmark_stats("transpose",           [&]{ auto r = A.transpose();   (void)r; }, runs);
    auto r_frob = benchmark_stats("frobenius norm",      [&]{ (void)A.frobenius_norm(); }, runs);
    print_result(std::cout, r_add);
    print_result(std::cout, r_sub);
    print_result(std::cout, r_had);
    print_result(std::cout, r_scl);
    print_result(std::cout, r_tr);
    print_result(std::cout, r_frob);

    // ── Correctness gate before expensive matmuls
    std::cout << "\n  [Multiplication correctness gate]\n";
    auto ref  = A.multiply_naive(B);
    auto copt = A.multiply_optimized(B);
    auto ctil = A.multiply_tiled(B);
    auto cstr = A.multiply_strassen(B);
    (nearly_equal(ref, copt)) ? ok("naive == optimized") : fail("naive != optimized");
    (nearly_equal(ref, ctil)) ? ok("naive == tiled")     : fail("naive != tiled");
    (nearly_equal(ref, cstr)) ? ok("naive == Strassen")  : fail("naive != Strassen");

    // ── Multiplication benchmarks
    std::cout << "\n  [Multiplication — " << std::to_string(runs) << " runs, warm-up discarded]\n";
    auto r_naive = benchmark_stats("naive ijk",       [&]{ auto r = A.multiply_naive(B);      (void)r; }, runs, ops);
    auto r_opt   = benchmark_stats("optimized ikj",   [&]{ auto r = A.multiply_optimized(B);  (void)r; }, runs, ops);
    auto r_tile  = benchmark_stats("tiled (block=64)",[&]{ auto r = A.multiply_tiled(B, 64);  (void)r; }, runs, ops);
    auto r_str   = benchmark_stats("Strassen",        [&]{ auto r = A.multiply_strassen(B);   (void)r; }, runs, ops);

    print_result(std::cout, r_naive);
    print_result(std::cout, r_opt);
    print_result(std::cout, r_tile);
    print_result(std::cout, r_str);

    // ── Speedup table
    std::cout << "\n  [Speedup vs. naïve]\n";
    std::vector<BenchmarkResult> others;
    others.push_back(r_opt);
    others.push_back(r_tile);
    others.push_back(r_str);
    print_speedup_table(std::cout, r_naive, others);
}

// ─────────────────────────────────────────────────────────────────────────────
// 5.  Additional type demos (float, int)
// ─────────────────────────────────────────────────────────────────────────────
static void demo_types() {
    section("Multi-type Demonstration  (float and int)");

    // float
    Matrix<float> Af(4, 4), Bf(4, 4);
    Af.fill_random(5, 1.0f, 5.0f);
    Bf.fill_random(6, 1.0f, 5.0f);
    auto Cf = Af.multiply_optimized(Bf);
    std::cout << "\n  float 4×4 multiply result:\n"; Cf.print(std::cout, 4);

    // int
    Matrix<int> Ai(3, 3), Bi(3, 3);
    Ai.fill_sequential();
    Bi.fill_sequential();
    auto Ci = Ai.multiply_optimized(Bi);
    std::cout << "\n  int 3×3 multiply (sequential fill):\n"; Ci.print(std::cout, 3);

    std::cout << "\n  trace(int 3×3)  = " << Ci.trace() << "\n";
    std::cout << "  frobenius_norm  = "
              << std::fixed << std::setprecision(2) << Ci.frobenius_norm() << "\n";
}

// ─────────────────────────────────────────────────────────────────────────────
int main() {
    std::cout
        << "\n\033[1;35m"
        << "  ╔══════════════════════════════════════════════════════╗\n"
        << "  ║     C++ Matrix Computation Engine  v2.0             ║\n"
        << "  ║  manual memory · cache-blocked · Strassen · LU      ║\n"
        << "  ╚══════════════════════════════════════════════════════╝\n"
        << "\033[0m";

    demo_correctness();
    demo_lu_solver();

    constexpr std::size_t N    = 256;   // power-of-2: Strassen requires no padding
    constexpr std::size_t RUNS = 5;

    print_memory_model(N);
    run_benchmarks(N, RUNS);
    demo_types();

    std::cout << "\n\033[1;32m  All done.\033[0m\n\n";
    return 0;
}
