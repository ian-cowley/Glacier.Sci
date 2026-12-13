using System.Buffers;
using Glacier.Sci.Internal;

namespace Glacier.Sci.Stats;

/// <summary>
/// SIMD-accelerated descriptive statistics operating over spans with zero steady-state allocations.
/// </summary>
public static class DescriptiveStats
{
    /// <summary>
    /// Computes the arithmetic sum of <paramref name="data"/> using SIMD vectorization.
    /// </summary>
    public static double Sum(ReadOnlySpan<double> data) => SimdOps.Sum(data);

    /// <summary>
    /// Computes the arithmetic mean of <paramref name="data"/> using SIMD vectorization.
    /// </summary>
    public static double Mean(ReadOnlySpan<double> data)
    {
        if (data.IsEmpty) throw new ArgumentException("Input span must not be empty.", nameof(data));
        return SimdOps.Sum(data) / data.Length;
    }

    /// <summary>
    /// Computes the variance of <paramref name="data"/> with delta degrees of freedom <paramref name="ddof"/> (default 1 = sample variance).
    /// </summary>
    public static double Variance(ReadOnlySpan<double> data, int ddof = 1)
    {
        if (data.Length <= ddof)
        {
            throw new ArgumentException($"Input length ({data.Length}) must exceed ddof ({ddof}).", nameof(data));
        }
        double mean = SimdOps.Sum(data) / data.Length;
        double ssd = SimdOps.SumSquaredDiff(data, mean);
        return ssd / (data.Length - ddof);
    }

    /// <summary>
    /// Computes the standard deviation of <paramref name="data"/> with delta degrees of freedom <paramref name="ddof"/>.
    /// </summary>
    public static double StdDev(ReadOnlySpan<double> data, int ddof = 1) => Math.Sqrt(Variance(data, ddof));

    /// <summary>
    /// Computes the sample or population Fisher-Pearson skewness of <paramref name="data"/>.
    /// </summary>
    public static double Skewness(ReadOnlySpan<double> data, bool bias = true)
    {
        int n = data.Length;
        if (n < 3 && !bias) throw new ArgumentException("Unbiased skewness requires at least 3 elements.", nameof(data));
        if (n == 0) throw new ArgumentException("Input span must not be empty.", nameof(data));

        double mean = SimdOps.Sum(data) / n;
        SimdOps.CentralMoments234(data, mean, out double s2, out double s3, out _);

        double m2 = s2 / n;
        double m3 = s3 / n;
        if (m2 <= 0.0) return 0.0;

        double g1 = m3 / Math.Pow(m2, 1.5);
        if (!bias)
        {
            g1 *= Math.Sqrt(n * (n - 1.0)) / (n - 2.0);
        }
        return g1;
    }

    /// <summary>
    /// Computes the kurtosis of <paramref name="data"/> (excess Fisher kurtosis when <paramref name="excess"/> is true).
    /// </summary>
    public static double Kurtosis(ReadOnlySpan<double> data, bool excess = true, bool bias = true)
    {
        int n = data.Length;
        if (n < 4 && !bias) throw new ArgumentException("Unbiased kurtosis requires at least 4 elements.", nameof(data));
        if (n == 0) throw new ArgumentException("Input span must not be empty.", nameof(data));

        double mean = SimdOps.Sum(data) / n;
        SimdOps.CentralMoments234(data, mean, out double s2, out _, out double s4);

        double m2 = s2 / n;
        double m4 = s4 / n;
        if (m2 <= 0.0) return excess ? -3.0 : 0.0;

        double k = m4 / (m2 * m2);
        if (!bias)
        {
            // SciPy / Joanes & Gill (1998) unbiased excess kurtosis
            double excessVal = ((n + 1.0) * (k - 3.0) + 6.0) * (n - 1.0) / ((n - 2.0) * (n - 3.0));
            return excess ? excessVal : excessVal + 3.0;
        }
        return excess ? k - 3.0 : k;
    }

    /// <summary>
    /// Computes the minimum value in <paramref name="data"/> using SIMD.
    /// </summary>
    public static double Min(ReadOnlySpan<double> data)
    {
        SimdOps.MinMax(data, out double min, out _);
        return min;
    }

    /// <summary>
    /// Computes the maximum value in <paramref name="data"/> using SIMD.
    /// </summary>
    public static double Max(ReadOnlySpan<double> data)
    {
        SimdOps.MinMax(data, out _, out double max);
        return max;
    }

    /// <summary>
    /// Computes both minimum and maximum values of <paramref name="data"/> in a single SIMD pass.
    /// </summary>
    public static (double Min, double Max) MinMax(ReadOnlySpan<double> data)
    {
        SimdOps.MinMax(data, out double min, out double max);
        return (min, max);
    }

    /// <summary>
    /// Computes the quantile at <paramref name="q"/> in [0, 1] using linear interpolation (type 7) without mutating <paramref name="data"/>.
    /// Uses ArrayPool&lt;double&gt;.Shared (0 B steady-state allocation).
    /// </summary>
    public static double Quantile(ReadOnlySpan<double> data, double q)
    {
        if (data.IsEmpty) throw new ArgumentException("Input span must not be empty.", nameof(data));
        if (q < 0.0 || q > 1.0 || double.IsNaN(q)) throw new ArgumentOutOfRangeException(nameof(q), "Quantile must be in [0, 1].");
        if (data.Length == 1) return data[0];

        int n = data.Length;
        double[] scratch = ArrayPool<double>.Shared.Rent(n);
        try
        {
            Span<double> span = scratch.AsSpan(0, n);
            data.CopyTo(span);
            span.Sort();
            return InterpolateSortedQuantile(span, q);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(scratch);
        }
    }

    /// <summary>
    /// Computes the quantile at <paramref name="q"/> in [0, 1] by sorting <paramref name="data"/> in-place (strictly 0 B heap allocation).
    /// </summary>
    public static double QuantileInPlace(Span<double> data, double q)
    {
        if (data.IsEmpty) throw new ArgumentException("Input span must not be empty.", nameof(data));
        if (q < 0.0 || q > 1.0 || double.IsNaN(q)) throw new ArgumentOutOfRangeException(nameof(q), "Quantile must be in [0, 1].");
        if (data.Length == 1) return data[0];

        data.Sort();
        return InterpolateSortedQuantile(data, q);
    }

    /// <summary>
    /// Computes the median of <paramref name="data"/> without mutating the input span.
    /// </summary>
    public static double Median(ReadOnlySpan<double> data) => Quantile(data, 0.5);

    /// <summary>
    /// Computes standardized Z-scores (x - mean) / stdDev into <paramref name="destination"/> using SIMD with 0 B allocation.
    /// </summary>
    public static void ZScore(ReadOnlySpan<double> data, Span<double> destination, int ddof = 0)
    {
        if (destination.Length < data.Length)
        {
            throw new ArgumentException("Destination span is shorter than input span.", nameof(destination));
        }
        if (data.Length <= ddof)
        {
            throw new ArgumentException($"Input length ({data.Length}) must exceed ddof ({ddof}).", nameof(data));
        }

        double mean = SimdOps.Sum(data) / data.Length;
        double ssd = SimdOps.SumSquaredDiff(data, mean);
        double std = Math.Sqrt(ssd / (data.Length - ddof));
        double invStd = std > 0.0 ? 1.0 / std : 0.0;
        SimdOps.SubtractAndScale(data, mean, invStd, destination);
    }

    /// <summary>
    /// Computes the covariance between <paramref name="x"/> and <paramref name="y"/> using SIMD.
    /// </summary>
    public static double Covariance(ReadOnlySpan<double> x, ReadOnlySpan<double> y, int ddof = 1)
    {
        if (x.Length != y.Length) throw new ArgumentException("Spans must have identical length.");
        if (x.Length <= ddof) throw new ArgumentException($"Input length ({x.Length}) must exceed ddof ({ddof}).");

        double meanX = SimdOps.Sum(x) / x.Length;
        double meanY = SimdOps.Sum(y) / y.Length;
        return SimdOps.CenteredDotProduct(x, meanX, y, meanY) / (x.Length - ddof);
    }

    private static double InterpolateSortedQuantile(ReadOnlySpan<double> sorted, double q)
    {
        double pos = q * (sorted.Length - 1);
        int lo = (int)Math.Floor(pos);
        int hi = (int)Math.Ceiling(pos);
        if (lo == hi) return sorted[lo];
        double frac = pos - lo;
        return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
    }
}
