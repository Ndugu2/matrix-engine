#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <ostream>
#include <string>
#include <vector>

// ── Result struct ─────────────────────────────────────────────────────────────

struct BenchmarkResult {
    std::string label;
    double      mean_ms   = 0.0;
    double      min_ms    = 0.0;
    double      max_ms    = 0.0;
    double      stddev_ms = 0.0;
    double      gflops    = 0.0;   // 0 if ops not supplied
    std::size_t runs      = 0;
};

// ── Single-shot (backward-compatible) ────────────────────────────────────────

template <typename Fn>
BenchmarkResult benchmark(const std::string& label,
                           Fn fn,
                           bool warmup = true,
                           double ops  = 0.0)
{
    if (warmup) fn();
    auto t0 = std::chrono::high_resolution_clock::now();
    fn();
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double gf = (ops > 0.0) ? (ops / (ms * 1e-3) / 1e9) : 0.0;
    BenchmarkResult res;
    res.label      = label;
    res.mean_ms    = ms;
    res.min_ms     = ms;
    res.max_ms     = ms;
    res.stddev_ms  = 0.0;
    res.gflops     = gf;
    res.runs       = 1;
    return res;
}

// ── Multi-run statistical benchmark ──────────────────────────────────────────
/**
 * Runs `fn` `n_runs` times (plus one optional warm-up) and records timing
 * statistics: mean, min, max, std-dev, and GFLOPS if `ops` is supplied.
 *
 * @param label    Human-readable name shown in the report
 * @param fn       Callable to benchmark
 * @param n_runs   Number of timed iterations (default 5)
 * @param ops      Floating-point operation count (for GFLOPS; 0 = skip)
 * @param warmup   Run one untimed warm-up pass first (default true)
 */
template <typename Fn>
BenchmarkResult benchmark_stats(const std::string& label,
                                 Fn fn,
                                 std::size_t n_runs = 5,
                                 double      ops    = 0.0,
                                 bool        warmup = true)
{
    if (warmup) fn();

    std::vector<double> times(n_runs);
    for (std::size_t i = 0; i < n_runs; ++i) {
        auto t0  = std::chrono::high_resolution_clock::now();
        fn();
        auto t1  = std::chrono::high_resolution_clock::now();
        times[i] = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    double sum  = std::accumulate(times.begin(), times.end(), 0.0);
    double mean = sum / static_cast<double>(n_runs);
    double mn   = *std::min_element(times.begin(), times.end());
    double mx   = *std::max_element(times.begin(), times.end());

    double var  = 0.0;
    for (double t : times) var += (t - mean) * (t - mean);
    double sd   = std::sqrt(var / static_cast<double>(n_runs));

    // GFLOPS: use mean time
    double gf   = (ops > 0.0) ? (ops / (mean * 1e-3) / 1e9) : 0.0;

    BenchmarkResult res;
    res.label      = label;
    res.mean_ms    = mean;
    res.min_ms     = mn;
    res.max_ms     = mx;
    res.stddev_ms  = sd;
    res.gflops     = gf;
    res.runs       = n_runs;
    return res;
}

// ── Formatting helpers ────────────────────────────────────────────────────────
void print_result       (std::ostream& out, const BenchmarkResult& r);
void print_speedup_table(std::ostream& out,
                          const BenchmarkResult& baseline,
                          const std::vector<BenchmarkResult>& others);
