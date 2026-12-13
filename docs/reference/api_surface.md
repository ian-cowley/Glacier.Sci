# API Reference: Glacier.Sci

This document catalogs the public types and primary methods exposed by `Glacier.Sci`.

## `Glacier.Sci.Signal`

| Type | Key Members | Notes |
| :--- | :--- | :--- |
| `Fft` | `Forward(Span<double>, Span<double>)`, `Inverse(...)`, `Forward(Span<Complex>)`, `Inverse(Span<Complex>)` | Radix-2 in-place (0 B); Bluestein for non-power-of-2 (`ArrayPool`) |
| `WindowFunctions` | `Hann`, `Hamming`, `Blackman`, `Kaiser`, `Apply` | Symmetric or periodic windows; SIMD `Apply` |
| `BiquadSection` | `(double B0, double B1, double B2, double A1, double A2)` | Normalized second-order IIR section |
| `DigitalFilters` | `FirConvolve`, `ButterworthLowPass`, `ButterworthHighPass`, `ButterworthBandPass`, `ApplyBiquadCascade`, `FiltFilt` | 0 B steady-state FIR/IIR filtering |
| `SpectralAnalysis` | `GetBinCount`, `Periodogram`, `Welch` | Window-normalized PSD estimation |
| `PeakFinder` | `FindPeaks` returning `PeakResult` (`Index, Height, Prominence, LeftBase, RightBase`) | Height, distance, and prominence filtering |

## `Glacier.Sci.Stats`

| Type | Key Members | Notes |
| :--- | :--- | :--- |
| `DescriptiveStats` | `Sum`, `Mean`, `Variance`, `StdDev`, `Skewness`, `Kurtosis`, `Min`, `Max`, `MinMax`, `Median`, `Quantile`, `QuantileInPlace`, `ZScore`, `Covariance` | `Vector512`/`Vector256`/`Vector128` SIMD |
| `IContinuousDistribution` | `Mean`, `Variance`, `Pdf`, `LogPdf`, `Cdf`, `Sf`, `Ppf` | Implemented by `NormalDistribution`, `StudentTDistribution`, `ChiSquaredDistribution`, `FDistribution`, `BetaDistribution`, `GammaDistribution` |
| `IDiscreteDistribution` | `Mean`, `Variance`, `Pmf`, `LogPmf`, `Cdf`, `Sf`, `Ppf` | Implemented by `PoissonDistribution`, `BinomialDistribution` |
| `HypothesisTests` | `OneSampleTTest`, `WelchTTest`, `PairedTTest`, `MannWhitneyU`, `KolmogorovSmirnov`, `KolmogorovSmirnovTwoSample`, `ChiSquareTest`, `ChiSquareContingency`, `OneWayAnova`, `PearsonCorrelation`, `SpearmanCorrelation`, `KendallCorrelation`, `BenjaminiHochbergFdr` | Returns `HypothesisTestResult` or `CorrelationResult` |

## `Glacier.Sci.Optimize`

| Type | Key Members | Notes |
| :--- | :--- | :--- |
| `BfgsMinimizer` | `Minimize(func, initialGuess, gradient?, historySize, gradTol, maxIterations)` | L-BFGS two-loop recursion + Wolfe line search |
| `NelderMeadMinimizer` | `Minimize(func, initialGuess, initialStep, xTol, fTol, maxIterations)` | Adaptive Gao-Han simplex |
| `BrentOptimizer` | `MinimizeScalar`, `BrentQ` | Returns `ScalarOptimizationResult` |
| `NewtonRaphson` | `FindRoot` (1D and N-D system overloads) | Analytic or finite-difference Jacobian |
| `LevenbergMarquardt` | `Minimize(residuals, residualCount, initialGuess, jacobian?, tolerance, maxIterations)` | Nonlinear least squares returning `LeastSquaresResult` |

## `Glacier.Sci.Integrate`

| Type | Key Members | Notes |
| :--- | :--- | :--- |
| `Quadrature` | `Trapezoid`, `Simpson`, `IntegrateAdaptive` | Adaptive Gauss-Kronrod G7-K15 |
| `OdeSolver` | `Rk4`, `Rk45` | Dormand-Prince DOPRI5 with optional `OdeDenseOutput` |

## `Glacier.Sci.Interpolate`

| Type | Key Members | Notes |
| :--- | :--- | :--- |
| `LinearInterpolator` | `Evaluate(double)`, `Evaluate(ReadOnlySpan<double>, Span<double>)`, `Derivative(double)` | Optional endpoint clamping |
| `CubicSplineInterpolator` | `Evaluate(...)`, `Derivative(double)` | `SplineBoundaryCondition.Natural` or `NotAKnot` |
| `PchipInterpolator` | `Evaluate(...)`, `Derivative(double)` | Fritsch-Carlson monotone Hermite cubic |
| `AkimaInterpolator` | `Evaluate(...)`, `Derivative(double)` | Outlier-resistant local C1 cubic |

## `Glacier.Sci.Sparse`

| Type | Key Members | Notes |
| :--- | :--- | :--- |
| `CsrMatrix` | `FromTriplets`, `FromDense`, `Multiply`, `MultiplyTranspose`, `ExtractDiagonal`, `ToCsc` | Flat primitive arrays + AVX-512/AVX2 gather SpMV |
| `CscMatrix` | `FromTriplets`, `Multiply`, `ToCsr` | Column-oriented sparse storage |
| `IterativeSolvers` | `ConjugateGradient`, `BiCgStab` | Optional Jacobi preconditioning; 0 B span overloads |

## `Glacier.Sci.Special`

| Type | Key Members | Notes |
| :--- | :--- | :--- |
| `SpecialFunctions` | `Erf`, `Erfc`, `InverseErf`, `InverseErfc`, `Gamma`, `LogGamma`, `Beta`, `LogBeta`, `RegularizedIncompleteBeta`, `RegularizedIncompleteGammaP`, `RegularizedIncompleteGammaQ`, `BesselJ0`, `BesselJ1`, `BesselI0` | Pure managed IEEE-754 double precision |
