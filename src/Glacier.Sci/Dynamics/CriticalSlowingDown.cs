using System.Buffers;
using Glacier.Sci.Internal;
using Glacier.Sci.Stats;

namespace Glacier.Sci.Dynamics;

/// <summary>
/// Rolling-window early-warning metrics at a single time position for critical slowing down analysis.
/// </summary>
public readonly record struct CriticalSlowingDownWindow(
    int WindowEndIndex,
    double AutocorrelationLag1,
    double Variance,
    double Susceptibility);

/// <summary>
/// Summary of rolling critical slowing down (CSD) and fluctuation-dissipation susceptibility analysis
/// inspired by statistical-mechanics phase-transition diagnostics.
/// </summary>
public sealed record CriticalSlowingDownResult(
    CriticalSlowingDownWindow[] Windows,
    double AutocorrelationTrendTau,
    double AutocorrelationTrendPValue,
    double VarianceTrendTau,
    double VarianceTrendPValue,
    double FinalAutocorrelation,
    double FinalVariance,
    double FinalSusceptibility,
    double PeakSusceptibility,
    int PeakSusceptibilityWindowIndex,
    double TippingPointScore,
    bool IsWarning);

/// <summary>
/// Critical slowing down (CSD) and susceptibility scaling estimator for detecting approaching
/// bifurcations, tipping points, and second-order phase transitions in time series.
/// </summary>
public static class CriticalSlowingDown
{
    /// <summary>
    /// Computes the sample lag-1 Pearson autocorrelation of <paramref name="data"/> using SIMD reductions.
    /// Returns 0.0 for constant series where variance is zero.
    /// </summary>
    public static double Lag1Autocorrelation(ReadOnlySpan<double> data)
    {
        int n = data.Length;
        if (n < 2)
        {
            throw new ArgumentException("At least 2 observations are required for lag-1 autocorrelation.", nameof(data));
        }

        ReadOnlySpan<double> x = data.Slice(0, n - 1);
        ReadOnlySpan<double> y = data.Slice(1, n - 1);
        int len = n - 1;

        double meanX = SimdOps.Sum(x) / len;
        double meanY = SimdOps.Sum(y) / len;
        double varX = SimdOps.SumSquaredDiff(x, meanX);
        double varY = SimdOps.SumSquaredDiff(y, meanY);
        double denom = Math.Sqrt(varX * varY);
        if (denom <= 0.0 || !double.IsFinite(denom))
        {
            return 0.0;
        }

        double cov = SimdOps.CenteredDotProduct(x, meanX, y, meanY);
        return Math.Clamp(cov / denom, -1.0, 1.0);
    }

    /// <summary>
    /// Computes the fluctuation-dissipation susceptibility chi = scaleFactor * (&lt;x^2&gt; - &lt;x&gt;^2)
    /// (for a lattice system of size N at inverse temperature beta, pass scaleFactor = beta * N).
    /// </summary>
    public static double Susceptibility(ReadOnlySpan<double> data, double scaleFactor = 1.0)
    {
        if (data.IsEmpty)
        {
            throw new ArgumentException("Input span must not be empty.", nameof(data));
        }
        if (scaleFactor <= 0.0 || !double.IsFinite(scaleFactor))
        {
            throw new ArgumentOutOfRangeException(nameof(scaleFactor), "Scale factor must be finite and positive.");
        }

        double mean = SimdOps.Sum(data) / data.Length;
        double popVar = SimdOps.SumSquaredDiff(data, mean) / data.Length;
        return scaleFactor * popVar;
    }

    /// <summary>
    /// Evaluates rolling lag-1 autocorrelation, population variance, and scaled susceptibility across
    /// <paramref name="series"/>, summarizes monotonic trends via Mann-Kendall tau, and emits a composite
    /// tipping-point score in [0, 1].
    /// </summary>
    /// <param name="series">Input scalar time series.</param>
    /// <param name="windowSize">Sliding window length (must be &gt;= 4 and &lt; series.Length so at least 2 windows exist).</param>
    /// <param name="step">Stride between consecutive windows (&gt;= 1).</param>
    /// <param name="susceptibilityScale">Positive scaling factor applied to population variance to yield susceptibility chi.</param>
    /// <param name="alertThreshold">Threshold in [0, 1] above which <see cref="CriticalSlowingDownResult.IsWarning"/> is true.</param>
    /// <param name="detrendLinear">If true, removes a per-window OLS linear trend prior to computing AR(1) and variance.</param>
    public static CriticalSlowingDownResult Analyze(
        ReadOnlySpan<double> series,
        int windowSize,
        int step = 1,
        double susceptibilityScale = 1.0,
        double alertThreshold = 0.7,
        bool detrendLinear = false)
    {
        if (windowSize < 4)
        {
            throw new ArgumentOutOfRangeException(nameof(windowSize), "Window size must be >= 4.");
        }
        if (step < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(step), "Step stride must be >= 1.");
        }
        if (series.Length < windowSize + step)
        {
            throw new ArgumentException($"Series length ({series.Length}) must allow at least 2 windows (minimum {windowSize + step}).", nameof(series));
        }
        if (susceptibilityScale <= 0.0 || !double.IsFinite(susceptibilityScale))
        {
            throw new ArgumentOutOfRangeException(nameof(susceptibilityScale), "Susceptibility scale must be finite and positive.");
        }
        if (alertThreshold < 0.0 || alertThreshold > 1.0 || double.IsNaN(alertThreshold))
        {
            throw new ArgumentOutOfRangeException(nameof(alertThreshold), "Alert threshold must be in [0, 1].");
        }

        int windowCount = ((series.Length - windowSize) / step) + 1;
        var windows = new CriticalSlowingDownWindow[windowCount];

        int poolSize = windowCount * 3 + (detrendLinear ? windowSize : 0);
        double[] pool = ArrayPool<double>.Shared.Rent(poolSize);
        try
        {
            Span<double> timeIdx = pool.AsSpan(0, windowCount);
            Span<double> ar1Vals = pool.AsSpan(windowCount, windowCount);
            Span<double> varVals = pool.AsSpan(windowCount * 2, windowCount);
            Span<double> detrended = detrendLinear ? pool.AsSpan(windowCount * 3, windowSize) : Span<double>.Empty;

            double peakChi = double.NegativeInfinity;
            int peakChiIdx = 0;

            for (int w = 0; w < windowCount; w++)
            {
                int start = w * step;
                ReadOnlySpan<double> raw = series.Slice(start, windowSize);
                ReadOnlySpan<double> eval = raw;

                if (detrendLinear)
                {
                    DetrendLinear(raw, detrended);
                    eval = detrended;
                }

                double mean = SimdOps.Sum(eval) / windowSize;
                double popVar = SimdOps.SumSquaredDiff(eval, mean) / windowSize;
                double chi = susceptibilityScale * popVar;
                double ar1 = Lag1Autocorrelation(eval);

                int endIdx = start + windowSize - 1;
                windows[w] = new CriticalSlowingDownWindow(endIdx, ar1, popVar, chi);

                timeIdx[w] = w;
                ar1Vals[w] = ar1;
                varVals[w] = popVar;

                if (chi > peakChi)
                {
                    peakChi = chi;
                    peakChiIdx = endIdx;
                }
            }

            // Reuse Glacier.Sci.Stats.HypothesisTests.KendallCorrelation (zero duplication)
            CorrelationResult ar1Trend = HypothesisTests.KendallCorrelation(timeIdx, ar1Vals);
            CorrelationResult varTrend = HypothesisTests.KendallCorrelation(timeIdx, varVals);

            double posAr1 = Math.Clamp(ar1Trend.Statistic, 0.0, 1.0);
            double posVar = Math.Clamp(varTrend.Statistic, 0.0, 1.0);
            double score = 0.5 * (posAr1 + posVar);

            var last = windows[^1];
            return new CriticalSlowingDownResult(
                Windows: windows,
                AutocorrelationTrendTau: ar1Trend.Statistic,
                AutocorrelationTrendPValue: ar1Trend.PValue,
                VarianceTrendTau: varTrend.Statistic,
                VarianceTrendPValue: varTrend.PValue,
                FinalAutocorrelation: last.AutocorrelationLag1,
                FinalVariance: last.Variance,
                FinalSusceptibility: last.Susceptibility,
                PeakSusceptibility: peakChi,
                PeakSusceptibilityWindowIndex: peakChiIdx,
                TippingPointScore: score,
                IsWarning: score >= alertThreshold);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(pool);
        }
    }

    private static void DetrendLinear(ReadOnlySpan<double> source, Span<double> destination)
    {
        int n = source.Length;
        double meanT = 0.5 * (n - 1);
        double meanY = SimdOps.Sum(source) / n;

        double sTT = 0.0;
        double sTY = 0.0;
        for (int i = 0; i < n; i++)
        {
            double dt = i - meanT;
            sTT += dt * dt;
            sTY += dt * (source[i] - meanY);
        }

        double slope = sTT > 0.0 ? sTY / sTT : 0.0;
        double intercept = meanY - slope * meanT;
        for (int i = 0; i < n; i++)
        {
            destination[i] = source[i] - (intercept + slope * i);
        }
    }
}
