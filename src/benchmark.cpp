#include "../include/benchmark.h"
#include <iomanip>
#include <ostream>

void print_result(std::ostream& out, const BenchmarkResult& r) {
    out << "  " << std::left  << std::setw(30) << r.label
        << std::right
        << "  mean=" << std::setw(9) << std::fixed << std::setprecision(3) << r.mean_ms << " ms"
        << "  min="  << std::setw(9) << r.min_ms  << " ms"
        << "  max="  << std::setw(9) << r.max_ms  << " ms"
        << "  σ="    << std::setw(7) << r.stddev_ms << " ms";
    if (r.gflops > 0.0)
        out << "  " << std::setw(7) << std::setprecision(3) << r.gflops << " GFLOP/s";
    if (r.runs > 1)
        out << "  (n=" << r.runs << ")";
    out << "\n";
}

void print_speedup_table(std::ostream& out,
                          const BenchmarkResult& baseline,
                          const std::vector<BenchmarkResult>& others)
{
    out << "\n  ┌──────────────────────────────────┬────────────┬──────────┐\n"
        << "  │ Algorithm                        │  Mean (ms) │  Speedup │\n"
        << "  ├──────────────────────────────────┼────────────┼──────────┤\n";

    auto row = [&](const BenchmarkResult& r, double speedup) {
        out << "  │ " << std::left  << std::setw(32) << r.label << " │"
            << std::right << std::setw(11) << std::fixed << std::setprecision(2) << r.mean_ms << " │"
            << std::setw(8) << std::setprecision(2) << speedup << "x │\n";
    };

    row(baseline, 1.00);
    for (const auto& o : others)
        row(o, baseline.mean_ms / o.mean_ms);

    out << "  └──────────────────────────────────┴────────────┴──────────┘\n";
}
