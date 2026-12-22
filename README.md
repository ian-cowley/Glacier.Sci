![Glacier.Sci Banner](assets/banner.jpg)

# Glacier.Sci

[![NuGet CI](https://github.com/ian-cowley/Glacier.Sci/actions/workflows/publish-nuget.yml/badge.svg)](https://github.com/ian-cowley/Glacier.Sci/actions/workflows/publish-nuget.yml)
[![NuGet Version](https://img.shields.io/nuget/v/Glacier.Sci.svg)](https://www.nuget.org/packages/Glacier.Sci/)
[![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)](LICENSE)
[![.NET 10+](https://img.shields.io/badge/.NET-10%2B-512bd4.svg)](https://dotnet.microsoft.com/)
[![Native AOT](https://img.shields.io/badge/Native%20AOT-Ready-brightgreen.svg)](https://learn.microsoft.com/dotnet/core/deploying/native-aot/)
[![Website](https://img.shields.io/badge/Website-glaciersoftware.dev-06b6d4.svg)](https://glaciersoftware.dev/)
[![Glacier Ecosystem](https://img.shields.io/badge/Glacier-Ecosystem-0891b2.svg)](https://github.com/ian-cowley/Glacier.Ecosystem)

`Glacier.Sci` (`v1.1.0`) brings SciPy-class numerical computing—signal processing, FFTs, distributions, hypothesis tests, nonlinear optimization, ODE solvers, cubic splines, sparse linear algebra, and special functions—directly into pure C# on .NET 10+. You can filter sensor signals, solve sparse linear systems, or run L-BFGS fits without shelling out to Python or bundling native C/Fortran DLLs.

Every hot-path kernel writes into caller-owned `Span<double>` buffers or rents scratch workspace via `ArrayPool<double>.Shared`, dispatches across `Vector512<double>`, `Vector256<double>`, `Vector128<double>`, and ARM64 NEON (`AdvSimd.Arm64`) with portable scalar tails, and compiles cleanly under Native AOT (`IsAotCompatible=true`) with zero third-party dependencies.

![Glacier.Sci Overview](assets/overview.jpg)

## Quick Start

Install from NuGet:

```bash
dotnet add package Glacier.Sci
```

Compute SIMD descriptive statistics and an in-place Radix-2 FFT on preallocated spans:

```csharp
using Glacier.Sci.Signal;
using Glacier.Sci.Stats;

double[] samples = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
double mean = DescriptiveStats.Mean(samples);
double std = DescriptiveStats.StdDev(samples);

double[] real = new double[1024];
double[] imag = new double[1024];
real[0] = 1.0;
Fft.Forward(real, imag);

Console.WriteLine($"Mean={mean:F2}, StdDev={std:F2}, DC={real[0]:F2}");
```

## Key Capabilities

| Namespace | What It Covers | Mechanics |
| :--- | :--- | :--- |
| `Glacier.Sci.Signal` | Radix-2 & Bluestein FFT, windows, FIR convolution, Butterworth `FiltFilt`, Welch PSD, peaks | Split real/imag `Span<double>` + pooled edge padding |
| `Glacier.Sci.Stats` | Descriptive stats, 8 probability distributions, t-test/ANOVA/KS/Mann-Whitney, BH FDR | Two-pass SIMD variance; `0 B` steady-state allocation |
| `Glacier.Sci.Optimize` | L-BFGS (Wolfe line search), Nelder-Mead, Brent root/min, Newton-Raphson, Levenberg-Marquardt | Pooled workspace vectors (`ArrayPool<double>.Shared`) |
| `Glacier.Sci.Integrate` | Trapezoid, Simpson, Adaptive G7-K15 quadrature, RK4, Dormand-Prince RK45 | FSAL dense output and adaptive step sizing |
| `Glacier.Sci.Interpolate` | Linear, Natural & Not-a-Knot cubic splines, PCHIP, Akima splines | Tridiagonal Thomas solves without overshoot |
| `Glacier.Sci.Sparse` | CSR/CSC matrices, Conjugate Gradient, BiCGSTAB | AVX-512/AVX2/ARM64 NEON (`AdvSimd.Arm64`) FMA SpMV over 3 flat primitive arrays |
| `Glacier.Sci.Special` | `Erf`/`Erfc`/`InverseErf`, `Gamma`/`LogGamma`, `Beta`, incomplete Beta/Gamma, Bessel `J0`/`J1`/`I0` | Pure managed Cody rational & Lanczos approximations |

## Benchmarks

Measured in `Release` on `.NET 10.0` (`Glacier.Sci.Benchmarks --quick` after warmup):

| Operation | Workload | Mean Latency | Steady-State Alloc |
| :--- | :--- | ---: | ---: |
| `Fft.Forward` (Radix-2) | `N = 1024` split real/imag | `10.280 us` | **`0 B`** |
| `DescriptiveStats.Variance` | `N = 100,000` SIMD two-pass | `45.816 us` | **`0 B`** |
| `DigitalFilters.FiltFilt` | `N = 1024`, 4th-order Butterworth | `22.306 us` | **`0 B`** |
| `CsrMatrix.Multiply` (SpMV) | `10,000 x 10,000`, ~30K nnz (Windows x64) | `37.955 us` | **`0 B`** |
| `CsrMatrix.Multiply` (Apple M6 NEON) | `4096 x 4096`, `1%` nnz (`167,936`, `AdvSimd.Arm64`) | `0.0911 ms` (`23.03 GB/s`, `3.689 GFLOPS`) | **`0 B`** |
| `IterativeSolvers.ConjugateGradient` | `1,000 x 1,000` SPD Jacobi-CG | `103.381 us` | **`0 B`** |

See [BENCHMARKS.md](BENCHMARKS.md) for all 12 benchmarked operations and reproduction commands.

## Go Deeper

- [Tutorial: Getting Started](docs/tutorials/01_getting_started.md) — filter a noisy sine wave, detect peaks, and compute stats
- [Usage & How-To Recipes](USAGE.md) — recipes across signal processing, stats, optimization, ODEs, and sparse solvers
- [Architecture Specification](ARCHITECTURE.md) — Arc42 blueprint (`DMC-GLACIER-SCI-040-001`)
- [How-To Guides](docs/how-to/signal_filtering_and_fft.md), [Sparse Solvers](docs/how-to/sparse_linear_solvers.md), and [Zero-Alloc Stats](docs/how-to/zero_allocation_simd_stats.md)
- [API Reference](docs/reference/api_surface.md) and [Architecture Rationale](docs/explanation/architecture_rationale.md)
- [Sample Demo](samples/Glacier.Sci.Demo/Glacier.Sci.Demo.csproj) — runnable Butterworth `FiltFilt`, Radix-2 FFT (`0 B` alloc), and Welch t-test example

## Part of the Glacier Ecosystem

`Glacier.Sci` provides the numerical backbone across Pillar 2 of the [Glacier Ecosystem](https://github.com/ian-cowley/Glacier.Ecosystem), operating directly over contiguous spans shared with data, ML, and plotting libraries:

- [Glacier.Polaris](https://github.com/ian-cowley/Glacier.Polaris) — pass columnar `Float64Series` buffers directly into `Glacier.Sci`
- [Glacier.ML](https://github.com/ian-cowley/Glacier.ML) — classical regression, trees, PCA, and K-Means over `FeatureMatrix`
- [Glacier.Plot](https://github.com/ian-cowley/Glacier.Plot) — high-FPS rendering of FFT spectra and ODE trajectories
- [Glacier.Notebook](https://github.com/ian-cowley/Glacier.Notebook) — interactive C# notebooks featuring `Glacier.Sci` training labs

## Credits & Support

Created by **Ian Cowley** — **[Glacier Software](https://glaciersoftware.dev/)** · MIT License ([LICENSE](LICENSE))  
Developed with Antigravity (Google DeepMind) and Claude.

- **Website & Docs:** [glaciersoftware.dev](https://glaciersoftware.dev/)
- **All Repositories:** [github.com/ian-cowley](https://github.com/ian-cowley)
- **GitHub Sponsors:** [github.com/sponsors/ian-cowley](https://github.com/sponsors/ian-cowley)
- **Buy Me a Coffee:** [buymeacoffee.com/glaciersoftware](https://buymeacoffee.com/glaciersoftware)
