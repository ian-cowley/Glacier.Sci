![Glacier.Sci Banner](assets/banner.jpg)

# Glacier.Sci

[![NuGet CI](https://github.com/ian-cowley/Glacier.Sci/actions/workflows/publish-nuget.yml/badge.svg)](https://github.com/ian-cowley/Glacier.Sci/actions/workflows/publish-nuget.yml)
[![NuGet Version](https://img.shields.io/nuget/v/Glacier.Sci.svg)](https://www.nuget.org/packages/Glacier.Sci/)
[![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)](LICENSE)
[![.NET 10+](https://img.shields.io/badge/.NET-10%2B-512bd4.svg)](https://dotnet.microsoft.com/)
[![Native AOT](https://img.shields.io/badge/Native%20AOT-Ready-brightgreen.svg)](https://learn.microsoft.com/dotnet/core/deploying/native-aot/)

Pure C# .NET 10 scientific computing library engineered for zero-allocation execution, hardware SIMD acceleration, and Native AOT compatibility.

## Key Capabilities

- **Signal Processing (`Glacier.Sci.Signal`):** In-place Radix-2 and Bluestein arbitrary-length FFT, Hann/Hamming/Blackman/Kaiser windows, FIR convolution, Butterworth biquad filters, zero-phase `FiltFilt`, Periodogram, Welch PSD, and peak finding.
- **Statistics (`Glacier.Sci.Stats`):** SIMD-vectorized descriptive statistics, eight continuous and discrete probability distributions, parametric and non-parametric hypothesis tests, correlations, and Benjamini-Hochberg FDR adjustment.
- **Optimization (`Glacier.Sci.Optimize`):** L-BFGS with Wolfe line search, Nelder-Mead simplex, Brent scalar minimization and root finding, Newton-Raphson, and Levenberg-Marquardt nonlinear least squares.
- **Integration (`Glacier.Sci.Integrate`):** Composite Trapezoid, Composite Simpson, Adaptive Gauss-Kronrod G7-K15 quadrature, fixed-step RK4, and adaptive Dormand-Prince RK45 with quartic dense output.
- **Interpolation (`Glacier.Sci.Interpolate`):** Linear, Natural and Not-a-Knot cubic splines, monotonicity-preserving PCHIP, and outlier-resistant Akima splines.
- **Sparse Linear Algebra (`Glacier.Sci.Sparse`):** Flat primitive-array CSR and CSC matrices with AVX-512/AVX2 gather SpMV, Jacobi-preconditioned Conjugate Gradient, and BiCGSTAB solvers.
- **Special Functions (`Glacier.Sci.Special`):** Full-precision `Erf`, `Erfc`, `InverseErf`, `Gamma`, `LogGamma`, `Beta`, `RegularizedIncompleteBeta`, `RegularizedIncompleteGammaP`/`Q`, and Bessel `J0`, `J1`, `I0`.

## Quickstart

1. Add a project or package reference to `Glacier.Sci`.
2. Allocate input and output spans or reuse pooled arrays.
3. Call SIMD and span APIs directly without intermediate heap allocations.

```csharp
using Glacier.Sci.Signal;
using Glacier.Sci.Stats;

double[] samples = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
double mean = DescriptiveStats.Mean(samples);
double std = DescriptiveStats.StdDev(samples);

double[] real = new double[1024];
double[] imag = new double[1024];
Fft.Forward(real, imag);
```

## Documentation Map

- [Architecture Specification](ARCHITECTURE.md) (`DMC-GLACIER-SCI-040-001`)
- [Usage and How-To Recipes](USAGE.md)
- [Hardware Benchmarks](BENCHMARKS.md)
- [Tutorial: Getting Started](docs/tutorials/01_getting_started.md)
- [API Reference](docs/reference/api_surface.md)
- [Architecture Rationale](docs/explanation/architecture_rationale.md)
