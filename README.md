# Matrix Computation Engine

A systems-level C++ project demonstrating **HPC-relevant engineering skills**:

- **Manual heap management** — `new`/`delete[]` with correct rule-of-five (copy, move, destructor)
- **Cache-aware algorithm design** — naïve `ijk` vs optimised `ikj` matrix multiplication
- **High-resolution benchmarking** — `std::chrono::high_resolution_clock`
- **Correctness verification** — results compared element-wise before timing

---

## Project Structure

```
matrix-engine/
├── include/
│   ├── matrix.h        # Matrix<T> template declaration
│   └── benchmark.h     # Timing harness
├── src/
│   ├── matrix.cpp      # Implementation + explicit instantiations
│   ├── benchmark.cpp   # Print utilities
│   └── main.cpp        # Demo + benchmarks
├── CMakeLists.txt
└── README.md
```

---

## Build

### Prerequisites
- CMake ≥ 3.16
- A C++17 compiler (GCC, Clang, MSVC)

### Steps

```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build .
./matrix_engine        # Linux / macOS
.\matrix_engine.exe    # Windows
```

---

## Sample Output

```
  [Multiplication — correctness check before timing]
  naive == optimised: PASS

  naive ijk multiply              1240.500 ms
  optimised ikj multiply           185.320 ms

  Speedup (optimised ikj multiply vs naive ijk multiply): 6.70x
```

---

## Why the `ikj` loop is faster

| Loop order | Inner access pattern | Cache behaviour |
|---|---|---|
| `ijk` (naïve) | `B[k][j]` strides across rows | Cache miss every inner iteration |
| `ikj` (optimised) | `B[k][j]` and `result[i][j]` stride along one row | Sequential — hardware prefetcher keeps up |

For a 300×300 `double` matrix (703 KB) that far exceeds a typical 32 KB L1D cache,
the `ikj` order consistently delivers a **3–10× speedup** depending on CPU architecture.

This is directly applicable to RISC-V HPC work: smaller L1 caches on embedded RISC-V
cores make cache-friendly loop ordering even more important than on desktop x86.

---

## Key C++ Concepts Demonstrated

| Concept | Where |
|---|---|
| Rule of five | `Matrix<T>` constructor, copy/move, destructor |
| Template instantiation | Explicit `template class Matrix<double>` in `.cpp` |
| Move semantics | `Matrix(Matrix&&)` — no allocation on move |
| `std::chrono` timing | `benchmark.h` — `high_resolution_clock` |
| Cache-aware loops | `multiply_optimized()` — `ikj` order with hoisted load |
