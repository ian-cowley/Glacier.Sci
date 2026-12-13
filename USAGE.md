# Usage Guide: Glacier.Sci

This guide provides problem-oriented recipes for signal processing, statistics, optimization, integration, interpolation, and sparse solvers.

## Prerequisites

1. Install `.NET 10 SDK` or newer.
2. Add a reference to `Glacier.Sci`.
3. Import the target module namespace (`Glacier.Sci.Signal`, `Glacier.Sci.Stats`, `Glacier.Sci.Sparse`, or others).

## Recipe 1: Filter Noise with Zero Phase Shift

If your signal contains high-frequency noise, apply `DigitalFilters.FiltFilt` over Butterworth biquad sections.

1. Design the filter sections with `DigitalFilters.ButterworthLowPass`.
2. Allocate an output span matching the input length.
3. Call `DigitalFilters.FiltFilt` to filter forward and backward.

```csharp
using Glacier.Sci.Signal;

double fs = 1000.0;
BiquadSection[] sos = DigitalFilters.ButterworthLowPass(order: 4, cutoffHz: 40.0, sampleRateHz: fs);
double[] output = new double[signal.Length];
DigitalFilters.FiltFilt(signal, sos, output);
```

## Recipe 2: Compute Descriptive Statistics and Hypothesis Tests

1. Pass a `ReadOnlySpan<double>` directly to `DescriptiveStats` methods.
2. Call `HypothesisTests.WelchTTest` or `HypothesisTests.MannWhitneyU` to compare two groups.
3. Call `HypothesisTests.BenjaminiHochbergFdr` to adjust multiple p-values.

```csharp
using Glacier.Sci.Stats;

double mean = DescriptiveStats.Mean(groupA);
double std = DescriptiveStats.StdDev(groupA, ddof: 1);
HypothesisTestResult test = HypothesisTests.WelchTTest(groupA, groupB);
```

## Recipe 3: Minimize a Smooth Objective with L-BFGS

1. Define an objective delegate accepting `ReadOnlySpan<double>`.
2. Supply an analytic gradient delegate or omit it for central finite differences.
3. Call `BfgsMinimizer.Minimize` with an initial guess vector.

```csharp
using Glacier.Sci.Optimize;

OptimizationResult res = BfgsMinimizer.Minimize(
    x => (1.0 - x[0]) * (1.0 - x[0]) + 100.0 * Math.Pow(x[1] - x[0] * x[0], 2),
    initialGuess: [-1.2, 1.0]);
```

## Recipe 4: Integrate an ODE with Adaptive RK45

1. Define the right-hand side delegate `rhs(t, y, dy)`.
2. Call `OdeSolver.Rk45` with `denseOutput: true` if you need intermediate evaluations.
3. Query `solution.DenseOutput.Evaluate(t, buffer)` at any time inside `[t0, tEnd]`.

```csharp
using Glacier.Sci.Integrate;

OdeSolution sol = OdeSolver.Rk45(
    (t, y, dy) => { dy[0] = y[1]; dy[1] = -y[0]; },
    t0: 0.0, tEnd: 2.0 * Math.PI, y0: [1.0, 0.0], denseOutput: true);
double[] stateAtHalfPi = sol.DenseOutput!.Evaluate(Math.PI * 0.5);
```

## Recipe 5: Solve a Sparse Linear System

1. Construct a `CsrMatrix` from COO triplets via `CsrMatrix.FromTriplets`.
2. Call `IterativeSolvers.ConjugateGradient` for symmetric positive-definite matrices.
3. Call `IterativeSolvers.BiCgStab` for general non-symmetric matrices.

```csharp
using Glacier.Sci.Sparse;

CsrMatrix a = CsrMatrix.FromTriplets(n, n, rowIdx, colIdx, values);
LinearSolverResult solved = IterativeSolvers.ConjugateGradient(a, rhs, tolerance: 1e-10);
```

> [!CAUTION]
> Do not pass `Span<T>` buffers across `await` boundaries.
> Copy or store data in `Memory<T>` or arrays before an asynchronous call.
