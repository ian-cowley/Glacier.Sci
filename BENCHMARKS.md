# Benchmarks: Glacier.Sci (`v1.1.0`)

This report records empirical latency and managed heap allocation telemetry for `Glacier.Sci` in `Release` mode on `.NET 10`.

## Measurement Environment

- **Runtime:** `.NET 10.0` (`Release` build, `TieredPGO=true`, `ServerGarbageCollection=true`)
- **Measurement Harness:** `Glacier.Sci.Benchmarks` (`--quick` steady-state probe after 20-iteration JIT warmup)
- **Allocation Probe:** `GC.GetAllocatedBytesForCurrentThread()` delta around steady-state invocations

## Measured Throughput and Allocation Table

| Operation | Workload | Iterations | Mean Latency (us) | Steady-State Alloc (B) |
| :--- | :--- | ---: | ---: | ---: |
| `Fft.Forward` (Radix-2) | `N = 1024` split real/imag | 5,000 | 10.280 | 0 |
| `Fft.Forward` (Bluestein) | `N = 1000` non-power-of-2 | 500 | 71.654 | 0 |
| `DescriptiveStats.Variance` | `N = 100,000` SIMD two-pass | 2,000 | 45.816 | 0 |
| `DigitalFilters.FirConvolve` | `N = 1024`, 31-tap kernel | 5,000 | 28.565 | 0 |
| `DigitalFilters.FiltFilt` | `N = 1024`, 4th-order Butterworth | 2,000 | 22.306 | 0 |
| `CsrMatrix.Multiply` (SpMV) | `10,000 x 10,000`, ~30K nnz | 5,000 | 37.955 | 0 |
| `IterativeSolvers.ConjugateGradient` | `1,000 x 1,000` SPD Jacobi-CG | 200 | 103.381 | 0 |
| `CubicSplineInterpolator.Evaluate` | `10,000` query points | 1,000 | 102.455 | 0 |
| `Quadrature.IntegrateAdaptive` | G7-K15 on `sqrt(x)` over `[0, 1]` | 1,000 | 22.829 | 2,544 |
| `OdeSolver.Rk45` | Harmonic oscillator `[0, 2*pi]` | 500 | 20.484 | 4,920 |
| `BfgsMinimizer.Minimize` | 2D Rosenbrock (`[-1.2, 1.0]`) | 500 | 64.787 | 1,512 |
| `SpecialFunctions` Batch | 1,000 `Erf + LogGamma + BesselJ0` calls | 500 | 302.837 | 0 |

## Apple Silicon M6 ARM64 NEON (`AdvSimd.Arm64`, `v1.1.0`)

Measured in `Release` (`5` warmup / `40` timed iterations, `.NET 10.0.16` `Arm64`, `macOS 27.3.0`, Apple M6 12C, `32 GiB` UMA) using `AdvSimd.Arm64.FusedMultiplyAdd` sparse matrix-vector multiplication:

| Operation | Shape | Median (ms) | Mean (ms) | p95 (ms) | Memory Bandwidth | Compute Rate |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `CsrMatrix.Multiply` (`csr_matrix_multiply`) | `4096x4096 (nnz=167936, 1.00%)` | `0.0911` | `0.0913` | `0.0944` | **23.03 GB/s** | **3.689 GFLOPS** |

## Reproduce Measurements

1. Build the solution in `Release` mode.
2. Run the quick timing probe or the full `BenchmarkDotNet` suite.

```powershell
dotnet build Glacier.Sci.slnx -c Release
dotnet run --project benchmarks/Glacier.Sci.Benchmarks/Glacier.Sci.Benchmarks.csproj -c Release -- --quick
```
