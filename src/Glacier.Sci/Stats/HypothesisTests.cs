using System.Buffers;
using Glacier.Sci.Internal;

namespace Glacier.Sci.Stats;

/// <summary>
/// Alternative hypothesis specification for parametric and non-parametric tests.
/// </summary>
public enum AlternativeHypothesis
{
    TwoSided,
    Less,
    Greater
}

/// <summary>
/// Result of a statistical hypothesis test.
/// </summary>
public readonly record struct HypothesisTestResult(double Statistic, double PValue, double? DegreesOfFreedom = null);

/// <summary>
/// Result of a bivariate correlation test.
/// </summary>
public readonly record struct CorrelationResult(double Statistic, double PValue);

/// <summary>
/// Parametric and non-parametric hypothesis tests, correlations, and multiple-testing FDR correction.
/// </summary>
public static class HypothesisTests
{
    public static HypothesisTestResult OneSampleTTest(
        ReadOnlySpan<double> sample,
        double populationMean = 0.0,
        AlternativeHypothesis alternative = AlternativeHypothesis.TwoSided)
    {
        if (sample.Length < 2) throw new ArgumentException("Sample must contain at least 2 observations.", nameof(sample));
        int n = sample.Length;
        double mean = DescriptiveStats.Mean(sample);
        double var = DescriptiveStats.Variance(sample, ddof: 1);
        double se = Math.Sqrt(var / n);
        double t = (mean - populationMean) / se;
        double df = n - 1.0;
        double p = ComputeTTestPValue(t, df, alternative);
        return new HypothesisTestResult(t, p, df);
    }

    public static HypothesisTestResult WelchTTest(
        ReadOnlySpan<double> sample1,
        ReadOnlySpan<double> sample2,
        AlternativeHypothesis alternative = AlternativeHypothesis.TwoSided)
    {
        if (sample1.Length < 2 || sample2.Length < 2)
        {
            throw new ArgumentException("Each sample must contain at least 2 observations.");
        }

        int n1 = sample1.Length;
        int n2 = sample2.Length;
        double m1 = DescriptiveStats.Mean(sample1);
        double m2 = DescriptiveStats.Mean(sample2);
        double v1 = DescriptiveStats.Variance(sample1, ddof: 1);
        double v2 = DescriptiveStats.Variance(sample2, ddof: 1);

        double vn1 = v1 / n1;
        double vn2 = v2 / n2;
        double se = Math.Sqrt(vn1 + vn2);
        double t = (m1 - m2) / se;
        double num = (vn1 + vn2) * (vn1 + vn2);
        double den = (vn1 * vn1) / (n1 - 1.0) + (vn2 * vn2) / (n2 - 1.0);
        double df = num / den;
        double p = ComputeTTestPValue(t, df, alternative);
        return new HypothesisTestResult(t, p, df);
    }

    public static HypothesisTestResult PairedTTest(
        ReadOnlySpan<double> sample1,
        ReadOnlySpan<double> sample2,
        AlternativeHypothesis alternative = AlternativeHypothesis.TwoSided)
    {
        if (sample1.Length != sample2.Length) throw new ArgumentException("Paired samples must have equal length.");
        if (sample1.Length < 2) throw new ArgumentException("Paired samples must contain at least 2 observations.");

        int n = sample1.Length;
        double[] diff = ArrayPool<double>.Shared.Rent(n);
        try
        {
            Span<double> d = diff.AsSpan(0, n);
            for (int i = 0; i < n; i++)
            {
                d[i] = sample1[i] - sample2[i];
            }
            return OneSampleTTest(d, 0.0, alternative);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(diff);
        }
    }

    public static HypothesisTestResult MannWhitneyU(
        ReadOnlySpan<double> sample1,
        ReadOnlySpan<double> sample2,
        AlternativeHypothesis alternative = AlternativeHypothesis.TwoSided,
        bool useContinuityCorrection = true)
    {
        if (sample1.IsEmpty || sample2.IsEmpty) throw new ArgumentException("Both samples must be non-empty.");

        int n1 = sample1.Length;
        int n2 = sample2.Length;
        int total = n1 + n2;

        double[] values = ArrayPool<double>.Shared.Rent(total);
        int[] origin = ArrayPool<int>.Shared.Rent(total);
        try
        {
            sample1.CopyTo(values.AsSpan(0, n1));
            sample2.CopyTo(values.AsSpan(n1, n2));
            origin.AsSpan(0, n1).Fill(1);
            origin.AsSpan(n1, n2).Fill(2);

            values.AsSpan(0, total).Sort(origin.AsSpan(0, total));

            double rankSum1 = 0.0;
            double tieSum = 0.0;
            int i = 0;
            while (i < total)
            {
                int j = i + 1;
                while (j < total && values[j] == values[i])
                {
                    j++;
                }
                int t = j - i;
                double avgRank = 0.5 * (i + 1 + j);
                for (int k = i; k < j; k++)
                {
                    if (origin[k] == 1)
                    {
                        rankSum1 += avgRank;
                    }
                }
                if (t > 1)
                {
                    tieSum += (double)t * (t * (double)t - 1.0);
                }
                i = j;
            }

            double u1 = rankSum1 - 0.5 * n1 * (n1 + 1.0);
            double u2 = (double)n1 * n2 - u1;
            double meanU = 0.5 * n1 * n2;
            double varU = ((double)n1 * n2 / 12.0) * ((total + 1.0) - tieSum / ((double)total * (total - 1.0)));
            if (varU <= 0.0)
            {
                return new HypothesisTestResult(u1, 1.0);
            }
            double sd = Math.Sqrt(varU);
            var normal = new NormalDistribution();

            double p;
            if (alternative == AlternativeHypothesis.TwoSided)
            {
                double diff = Math.Abs(u1 - meanU);
                if (useContinuityCorrection) diff = Math.Max(0.0, diff - 0.5);
                double z = diff / sd;
                p = Math.Clamp(2.0 * normal.Sf(z), 0.0, 1.0);
            }
            else if (alternative == AlternativeHypothesis.Greater)
            {
                double diff = u1 - meanU;
                if (useContinuityCorrection) diff -= 0.5;
                p = Math.Clamp(normal.Sf(diff / sd), 0.0, 1.0);
            }
            else
            {
                double diff = u1 - meanU;
                if (useContinuityCorrection) diff += 0.5;
                p = Math.Clamp(normal.Cdf(diff / sd), 0.0, 1.0);
            }

            return new HypothesisTestResult(u1, p);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(values);
            ArrayPool<int>.Shared.Return(origin);
        }
    }

    public static HypothesisTestResult KolmogorovSmirnov(
        ReadOnlySpan<double> sample,
        Func<double, double> cdf,
        AlternativeHypothesis alternative = AlternativeHypothesis.TwoSided)
    {
        if (sample.IsEmpty) throw new ArgumentException("Sample must not be empty.", nameof(sample));
        ArgumentNullException.ThrowIfNull(cdf);

        int n = sample.Length;
        double[] sorted = ArrayPool<double>.Shared.Rent(n);
        try
        {
            Span<double> s = sorted.AsSpan(0, n);
            sample.CopyTo(s);
            s.Sort();

            double dPlus = 0.0;
            double dMinus = 0.0;
            for (int i = 0; i < n; i++)
            {
                double f = cdf(s[i]);
                dPlus = Math.Max(dPlus, (i + 1.0) / n - f);
                dMinus = Math.Max(dMinus, f - (double)i / n);
            }

            double stat = alternative switch
            {
                AlternativeHypothesis.Greater => dPlus,
                AlternativeHypothesis.Less => dMinus,
                _ => Math.Max(dPlus, dMinus)
            };

            double p = alternative == AlternativeHypothesis.TwoSided
                ? KolmogorovTwoSidedPValue(n, stat)
                : KolmogorovOneSidedPValue(n, stat);

            return new HypothesisTestResult(stat, p);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(sorted);
        }
    }

    public static HypothesisTestResult KolmogorovSmirnovTwoSample(
        ReadOnlySpan<double> sample1,
        ReadOnlySpan<double> sample2)
    {
        if (sample1.IsEmpty || sample2.IsEmpty) throw new ArgumentException("Both samples must be non-empty.");

        int n1 = sample1.Length;
        int n2 = sample2.Length;
        for (int k = 0; k < n1; k++)
        {
            if (double.IsNaN(sample1[k])) return new HypothesisTestResult(double.NaN, double.NaN);
        }
        for (int k = 0; k < n2; k++)
        {
            if (double.IsNaN(sample2[k])) return new HypothesisTestResult(double.NaN, double.NaN);
        }

        double[] s1 = ArrayPool<double>.Shared.Rent(n1);
        double[] s2 = ArrayPool<double>.Shared.Rent(n2);
        try
        {
            sample1.CopyTo(s1.AsSpan(0, n1));
            sample2.CopyTo(s2.AsSpan(0, n2));
            s1.AsSpan(0, n1).Sort();
            s2.AsSpan(0, n2).Sort();

            int i = 0, j = 0;
            double maxDiff = 0.0;
            while (i < n1 && j < n2)
            {
                double v = Math.Min(s1[i], s2[j]);
                while (i < n1 && s1[i] <= v) i++;
                while (j < n2 && s2[j] <= v) j++;
                double diff = Math.Abs((double)i / n1 - (double)j / n2);
                if (diff > maxDiff) maxDiff = diff;
            }

            double nEff = (double)n1 * n2 / (n1 + n2);
            double p = KolmogorovTwoSidedPValue(nEff, maxDiff);
            return new HypothesisTestResult(maxDiff, p);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(s1);
            ArrayPool<double>.Shared.Return(s2);
        }
    }

    public static HypothesisTestResult ChiSquareTest(ReadOnlySpan<double> observed, ReadOnlySpan<double> expected = default)
    {
        if (observed.Length < 2) throw new ArgumentException("At least 2 categories are required.", nameof(observed));
        bool useUniform = expected.IsEmpty;
        if (!useUniform && expected.Length != observed.Length)
        {
            throw new ArgumentException("Observed and expected spans must have identical length.");
        }

        double total = SimdOps.Sum(observed);
        double uniformExp = total / observed.Length;
        double stat = 0.0;
        for (int i = 0; i < observed.Length; i++)
        {
            double exp = useUniform ? uniformExp : expected[i];
            if (exp <= 0.0) throw new ArgumentException("Expected frequencies must be strictly positive.");
            double diff = observed[i] - exp;
            stat += (diff * diff) / exp;
        }

        double df = observed.Length - 1.0;
        double p = new ChiSquaredDistribution(df).Sf(stat);
        return new HypothesisTestResult(stat, p, df);
    }

    public static HypothesisTestResult ChiSquareContingency(ReadOnlySpan<double> table, int rows, int cols)
    {
        if (rows < 2 || cols < 2) throw new ArgumentOutOfRangeException(nameof(rows), "Contingency table must be at least 2x2.");
        if (table.Length != rows * cols) throw new ArgumentException("Table length must equal rows * cols.", nameof(table));

        double[] rowTotals = ArrayPool<double>.Shared.Rent(rows);
        double[] colTotals = ArrayPool<double>.Shared.Rent(cols);
        try
        {
            rowTotals.AsSpan(0, rows).Clear();
            colTotals.AsSpan(0, cols).Clear();
            double grandTotal = 0.0;

            for (int r = 0; r < rows; r++)
            {
                for (int c = 0; c < cols; c++)
                {
                    double v = table[r * cols + c];
                    rowTotals[r] += v;
                    colTotals[c] += v;
                    grandTotal += v;
                }
            }

            double stat = 0.0;
            for (int r = 0; r < rows; r++)
            {
                for (int c = 0; c < cols; c++)
                {
                    double exp = rowTotals[r] * colTotals[c] / grandTotal;
                    if (exp <= 0.0) throw new ArgumentException("Expected cell count must be strictly positive.");
                    double diff = table[r * cols + c] - exp;
                    stat += (diff * diff) / exp;
                }
            }

            double df = (rows - 1.0) * (cols - 1.0);
            double p = new ChiSquaredDistribution(df).Sf(stat);
            return new HypothesisTestResult(stat, p, df);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(rowTotals);
            ArrayPool<double>.Shared.Return(colTotals);
        }
    }

    public static HypothesisTestResult OneWayAnova(params double[][] groups)
    {
        if (groups is null || groups.Length < 2)
        {
            throw new ArgumentException("At least 2 groups are required for one-way ANOVA.", nameof(groups));
        }

        int k = groups.Length;
        int totalN = 0;
        double grandSum = 0.0;

        for (int g = 0; g < k; g++)
        {
            if (groups[g] is null || groups[g].Length == 0)
            {
                throw new ArgumentException("Each group must be non-empty.", nameof(groups));
            }
            totalN += groups[g].Length;
            grandSum += SimdOps.Sum(groups[g]);
        }

        double grandMean = grandSum / totalN;
        double ssBetween = 0.0;
        double ssWithin = 0.0;

        for (int g = 0; g < k; g++)
        {
            ReadOnlySpan<double> grp = groups[g];
            double gm = SimdOps.Sum(grp) / grp.Length;
            double dm = gm - grandMean;
            ssBetween += grp.Length * dm * dm;
            ssWithin += SimdOps.SumSquaredDiff(grp, gm);
        }

        double df1 = k - 1.0;
        double df2 = totalN - k;
        double msBetween = ssBetween / df1;
        double msWithin = ssWithin / df2;
        double f = msWithin > 0.0 ? msBetween / msWithin : double.PositiveInfinity;
        double p = double.IsFinite(f) ? new FDistribution(df1, df2).Sf(f) : 0.0;
        return new HypothesisTestResult(f, p, df1);
    }

    public static CorrelationResult PearsonCorrelation(ReadOnlySpan<double> x, ReadOnlySpan<double> y)
    {
        if (x.Length != y.Length) throw new ArgumentException("Input spans must have identical length.");
        if (x.Length < 2) throw new ArgumentException("At least 2 observations are required.");

        int n = x.Length;
        double mx = SimdOps.Sum(x) / n;
        double my = SimdOps.Sum(y) / n;
        double sxx = SimdOps.SumSquaredDiff(x, mx);
        double syy = SimdOps.SumSquaredDiff(y, my);
        double sxy = SimdOps.CenteredDotProduct(x, mx, y, my);

        double denom = Math.Sqrt(sxx * syy);
        if (denom <= 0.0) return new CorrelationResult(0.0, 1.0);

        double r = Math.Clamp(sxy / denom, -1.0, 1.0);
        if (n == 2) return new CorrelationResult(r, 1.0);
        if (Math.Abs(r) >= 1.0) return new CorrelationResult(r, 0.0);

        double df = n - 2.0;
        double t = r * Math.Sqrt(df / (1.0 - r * r));
        double p = ComputeTTestPValue(t, df, AlternativeHypothesis.TwoSided);
        return new CorrelationResult(r, p);
    }

    public static CorrelationResult SpearmanCorrelation(ReadOnlySpan<double> x, ReadOnlySpan<double> y)
    {
        if (x.Length != y.Length) throw new ArgumentException("Input spans must have identical length.");
        if (x.Length < 2) throw new ArgumentException("At least 2 observations are required.");

        int n = x.Length;
        double[] rx = ArrayPool<double>.Shared.Rent(n);
        double[] ry = ArrayPool<double>.Shared.Rent(n);
        try
        {
            ComputeAverageRanks(x, rx.AsSpan(0, n));
            ComputeAverageRanks(y, ry.AsSpan(0, n));
            return PearsonCorrelation(rx.AsSpan(0, n), ry.AsSpan(0, n));
        }
        finally
        {
            ArrayPool<double>.Shared.Return(rx);
            ArrayPool<double>.Shared.Return(ry);
        }
    }

    public static CorrelationResult KendallCorrelation(ReadOnlySpan<double> x, ReadOnlySpan<double> y)
    {
        if (x.Length != y.Length) throw new ArgumentException("Input spans must have identical length.");
        if (x.Length < 2) throw new ArgumentException("At least 2 observations are required.");

        int n = x.Length;
        long concordant = 0;
        long discordant = 0;
        long tiesX = 0;
        long tiesY = 0;

        for (int i = 0; i < n - 1; i++)
        {
            for (int j = i + 1; j < n; j++)
            {
                int cmpX = x[i].CompareTo(x[j]);
                int cmpY = y[i].CompareTo(y[j]);
                if (cmpX == 0 && cmpY == 0)
                {
                    continue;
                }
                if (cmpX == 0)
                {
                    tiesX++;
                }
                else if (cmpY == 0)
                {
                    tiesY++;
                }
                else if (cmpX == cmpY)
                {
                    concordant++;
                }
                else
                {
                    discordant++;
                }
            }
        }

        long diff = concordant - discordant;
        double n0 = 0.5 * n * (n - 1.0);
        double denom = Math.Sqrt((n0 - tiesX) * (n0 - tiesY));
        double tau = denom > 0.0 ? diff / denom : 0.0;

        // Asymptotic variance with tie correction
        double v0 = n * (n - 1.0) * (2.0 * n + 5.0);
        double sd = Math.Sqrt(v0 / 18.0);
        double z = sd > 0.0 ? diff / sd : 0.0;
        double p = Math.Clamp(2.0 * new NormalDistribution().Sf(Math.Abs(z)), 0.0, 1.0);
        return new CorrelationResult(tau, p);
    }

    /// <summary>
    /// Adjusts p-values for False Discovery Rate using the Benjamini-Hochberg step-up procedure.
    /// Uses ArrayPool (0 B steady-state allocation).
    /// </summary>
    public static void BenjaminiHochbergFdr(ReadOnlySpan<double> pValues, Span<double> adjustedPValues)
    {
        if (adjustedPValues.Length < pValues.Length)
        {
            throw new ArgumentException("Destination span is shorter than input p-values.", nameof(adjustedPValues));
        }
        int m = pValues.Length;
        if (m == 0) return;

        double[] sortedP = ArrayPool<double>.Shared.Rent(m);
        int[] indices = ArrayPool<int>.Shared.Rent(m);
        try
        {
            pValues.CopyTo(sortedP.AsSpan(0, m));
            for (int i = 0; i < m; i++) indices[i] = i;

            sortedP.AsSpan(0, m).Sort(indices.AsSpan(0, m));

            double runningMin = 1.0;
            for (int rank = m; rank >= 1; rank--)
            {
                int idx = indices[rank - 1];
                double raw = sortedP[rank - 1] * m / rank;
                runningMin = Math.Min(runningMin, raw);
                adjustedPValues[idx] = Math.Clamp(runningMin, 0.0, 1.0);
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(sortedP);
            ArrayPool<int>.Shared.Return(indices);
        }
    }

    private static void ComputeAverageRanks(ReadOnlySpan<double> values, Span<double> ranks)
    {
        int n = values.Length;
        double[] sorted = ArrayPool<double>.Shared.Rent(n);
        int[] indices = ArrayPool<int>.Shared.Rent(n);
        try
        {
            values.CopyTo(sorted.AsSpan(0, n));
            for (int idx = 0; idx < n; idx++) indices[idx] = idx;
            sorted.AsSpan(0, n).Sort(indices.AsSpan(0, n));

            int i = 0;
            while (i < n)
            {
                int j = i + 1;
                while (j < n && sorted[j] == sorted[i]) j++;
                double avgRank = 0.5 * (i + 1 + j);
                for (int k = i; k < j; k++)
                {
                    ranks[indices[k]] = avgRank;
                }
                i = j;
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(sorted);
            ArrayPool<int>.Shared.Return(indices);
        }
    }

    private static double ComputeTTestPValue(double t, double df, AlternativeHypothesis alternative)
    {
        var dist = new StudentTDistribution(df);
        return alternative switch
        {
            AlternativeHypothesis.Greater => Math.Clamp(dist.Sf(t), 0.0, 1.0),
            AlternativeHypothesis.Less => Math.Clamp(dist.Cdf(t), 0.0, 1.0),
            _ => Math.Clamp(2.0 * dist.Sf(Math.Abs(t)), 0.0, 1.0)
        };
    }

    private static double KolmogorovTwoSidedPValue(double n, double d)
    {
        if (d <= 0.0) return 1.0;
        double sqrtN = Math.Sqrt(n);
        double z = (sqrtN + 0.12 + 0.11 / sqrtN) * d;
        if (z < 0.05) return 1.0;

        double sum = 0.0;
        double z2 = -2.0 * z * z;
        for (int k = 1; k <= 100; k++)
        {
            double term = Math.Exp(z2 * k * k);
            sum += (k % 2 == 1 ? 1.0 : -1.0) * term;
            if (term < 1e-15) break;
        }
        return Math.Clamp(2.0 * sum, 0.0, 1.0);
    }

    private static double KolmogorovOneSidedPValue(double n, double d)
    {
        if (d <= 0.0) return 1.0;
        return Math.Clamp(Math.Exp(-2.0 * n * d * d), 0.0, 1.0);
    }
}
