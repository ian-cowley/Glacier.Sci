using Glacier.Sci.Internal;
using Glacier.Sci.Stats;
using Xunit;

namespace Glacier.Sci.Tests;

public sealed class StatsTests
{
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(4)]
    [InlineData(5)]
    [InlineData(7)]
    [InlineData(9)]
    [InlineData(17)]
    [InlineData(65)]
    public void DescriptiveStats_And_SimdOps_ExerciseAllVectorWidthsAndScalarTails(int n)
    {
        double[] a = new double[n];
        double[] b = new double[n];
        double[] dst = new double[n];
        for (int i = 0; i < n; i++)
        {
            a[i] = i + 1.0;
            b[i] = (i + 1.0) * 2.0;
        }

        double expectedMean = (n + 1.0) * 0.5;
        Assert.Equal(expectedMean * n, DescriptiveStats.Sum(a), 1e-11);
        Assert.Equal(expectedMean, DescriptiveStats.Mean(a), 1e-11);
        Assert.Equal(1.0, DescriptiveStats.Min(a), 1e-12);
        Assert.Equal(n, DescriptiveStats.Max(a), 1e-12);
        Assert.Equal((1.0, (double)n), DescriptiveStats.MinMax(a));

        double expectedDot = SimdOps.DotProduct(a, b);
        Assert.True(expectedDot > 0.0);
        SimdOps.Multiply(a, b, dst);
        for (int i = 0; i < n; i++) Assert.Equal(a[i] * b[i], dst[i], 1e-12);
        SimdOps.Axpy(0.5, a, dst);
        SimdOps.ScaleInPlace(dst, 2.0);
        Assert.True(SimdOps.CenteredDotProduct(a, expectedMean, b, expectedMean * 2.0) >= 0.0);

        if (n >= 2)
        {
            Assert.True(DescriptiveStats.Variance(a, ddof: 1) > 0.0);
            Assert.True(DescriptiveStats.Covariance(a, b, ddof: 1) > 0.0);
            DescriptiveStats.ZScore(a, dst, ddof: 1);
            Assert.Equal(0.0, DescriptiveStats.Mean(dst), 1e-11);
            Assert.True(double.IsFinite(DescriptiveStats.Skewness(a, bias: true)));
            Assert.True(double.IsFinite(DescriptiveStats.Kurtosis(a, excess: true, bias: true)));
        }
        if (n >= 4)
        {
            Assert.Equal(0.0, DescriptiveStats.Skewness(a, bias: false), 1e-11);
            Assert.True(double.IsFinite(DescriptiveStats.Kurtosis(a, excess: false, bias: false)));
        }

        double[] copy = (double[])a.Clone();
        Assert.Equal(DescriptiveStats.Quantile(a, 0.25), DescriptiveStats.QuantileInPlace(copy, 0.25), 1e-12);
    }

    [Fact]
    public void DescriptiveStats_EdgeCasesAndGuards()
    {
        Assert.Equal(0.0, SimdOps.Sum(ReadOnlySpan<double>.Empty));
        Assert.Equal(0.0, SimdOps.SumSquaredDiff(ReadOnlySpan<double>.Empty, 0.0));
        SimdOps.CentralMoments234(ReadOnlySpan<double>.Empty, 0.0, out double m2, out double m3, out double m4);
        Assert.Equal(0.0, m2 + m3 + m4);
        Assert.Equal(0.0, SimdOps.DotProduct(ReadOnlySpan<double>.Empty, ReadOnlySpan<double>.Empty));
        Assert.Equal(0.0, SimdOps.CenteredDotProduct(ReadOnlySpan<double>.Empty, 0.0, ReadOnlySpan<double>.Empty, 0.0));

        double[] constant = [5.0, 5.0, 5.0, 5.0];
        Assert.Equal(0.0, DescriptiveStats.Skewness(constant));
        Assert.Equal(-3.0, DescriptiveStats.Kurtosis(constant, excess: true));
        Assert.Equal(0.0, DescriptiveStats.Kurtosis(constant, excess: false));
        double[] zConst = new double[4];
        DescriptiveStats.ZScore(constant, zConst, ddof: 0);
        Assert.All(zConst, v => Assert.Equal(0.0, v));

        // NaN propagation in MinMax
        double[] withNan = [1.0, double.NaN, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        var mm = DescriptiveStats.MinMax(withNan);
        Assert.True(double.IsNaN(mm.Min) && double.IsNaN(mm.Max));

        Assert.Throws<ArgumentException>(() => DescriptiveStats.Mean(ReadOnlySpan<double>.Empty));
        Assert.Throws<ArgumentException>(() => DescriptiveStats.Variance([1.0], ddof: 1));
        Assert.Throws<ArgumentException>(() => DescriptiveStats.Skewness(ReadOnlySpan<double>.Empty));
        Assert.Throws<ArgumentException>(() => DescriptiveStats.Skewness([1.0, 2.0], bias: false));
        Assert.Throws<ArgumentException>(() => DescriptiveStats.Kurtosis(ReadOnlySpan<double>.Empty));
        Assert.Throws<ArgumentException>(() => DescriptiveStats.Kurtosis([1.0, 2.0, 3.0], bias: false));
        Assert.Throws<ArgumentException>(() => DescriptiveStats.Min(ReadOnlySpan<double>.Empty));
        Assert.Throws<ArgumentException>(() => DescriptiveStats.Quantile(ReadOnlySpan<double>.Empty, 0.5));
        Assert.Throws<ArgumentOutOfRangeException>(() => DescriptiveStats.Quantile([1.0, 2.0], 1.5));
        Assert.Throws<ArgumentException>(() => DescriptiveStats.QuantileInPlace(Span<double>.Empty, 0.5));
        Assert.Throws<ArgumentOutOfRangeException>(() => DescriptiveStats.QuantileInPlace([1.0, 2.0], -0.1));
        Assert.Throws<ArgumentException>(() => DescriptiveStats.ZScore([1.0, 2.0], new double[1]));
        Assert.Throws<ArgumentException>(() => DescriptiveStats.ZScore([1.0], new double[2], ddof: 1));
        Assert.Throws<ArgumentException>(() => DescriptiveStats.Covariance([1.0, 2.0], [1.0]));
        Assert.Throws<ArgumentException>(() => DescriptiveStats.Covariance([1.0], [1.0], ddof: 1));
    }

    [Fact]
    public void Distributions_CoverTailsBoundaryPointsMomentsAndGuards()
    {
        IContinuousDistribution[] continuous =
        [
            new NormalDistribution(2.5, 1.5),
            new StudentTDistribution(5.0),
            new ChiSquaredDistribution(6.0),
            new FDistribution(4.0, 12.0),
            new BetaDistribution(2.5, 5.0),
            new GammaDistribution(3.2, 1.7)
        ];

        double[] probs = [0.005, 0.1, 0.5, 0.85, 0.995];
        foreach (IContinuousDistribution dist in continuous)
        {
            Assert.True(double.IsFinite(dist.Mean));
            Assert.True(double.IsFinite(dist.Variance));
            Assert.Equal(1.0 - dist.Cdf(0.5), dist.Sf(0.5), 1e-12);
            foreach (double p in probs)
            {
                double x = dist.Ppf(p);
                Assert.Equal(p, dist.Cdf(x), 1e-10);
                Assert.True(dist.Pdf(x) > 0.0);
                Assert.Equal(Math.Log(dist.Pdf(x)), dist.LogPdf(x), 1e-10);
            }
            Assert.Throws<ArgumentOutOfRangeException>(() => dist.Ppf(-0.1));
            Assert.Throws<ArgumentOutOfRangeException>(() => dist.Ppf(1.1));
        }

        // Normal extremes
        var norm = new NormalDistribution();
        Assert.Equal(double.NegativeInfinity, norm.Ppf(0.0));
        Assert.Equal(double.PositiveInfinity, norm.Ppf(1.0));
        Assert.Equal(0.0, norm.Ppf(0.5));

        // StudentT moments & extremes
        var t1 = new StudentTDistribution(1.0);
        Assert.True(double.IsNaN(t1.Mean) && double.IsNaN(t1.Variance));
        var t15 = new StudentTDistribution(1.5);
        Assert.Equal(0.0, t15.Mean);
        Assert.True(double.IsPositiveInfinity(t15.Variance));
        Assert.Equal(double.NegativeInfinity, t15.Ppf(0.0));
        Assert.Equal(double.PositiveInfinity, t15.Ppf(1.0));
        Assert.Equal(0.0, t15.Ppf(0.5));
        Assert.Equal(0.0, t15.Cdf(double.NegativeInfinity));
        Assert.Equal(1.0, t15.Cdf(double.PositiveInfinity));
        Assert.Equal(0.5, t15.Cdf(0.0));
        Assert.Equal(t15.Cdf(-1.2), t15.Sf(1.2), 1e-14);

        // ChiSquared & F extremes
        var chi = new ChiSquaredDistribution(2.0);
        Assert.Equal(2.0, chi.Mean);
        Assert.Equal(4.0, chi.Variance);
        Assert.Equal(1.0, chi.Sf(-1.0));
        Assert.Equal(0.0, chi.Ppf(0.0));
        Assert.Equal(double.PositiveInfinity, chi.Ppf(1.0));

        var fLow = new FDistribution(2.0, 2.0);
        Assert.True(double.IsNaN(fLow.Mean) && double.IsNaN(fLow.Variance));
        var fMid = new FDistribution(2.0, 3.0);
        Assert.True(double.IsFinite(fMid.Mean) && double.IsNaN(fMid.Variance));
        Assert.Equal(0.0, fMid.Pdf(-1.0));
        Assert.Equal(double.NegativeInfinity, fMid.LogPdf(0.0));
        Assert.Equal(0.0, fMid.Cdf(0.0));
        Assert.Equal(1.0, fMid.Cdf(double.PositiveInfinity));
        Assert.Equal(1.0, fMid.Sf(0.0));
        Assert.Equal(0.0, fMid.Sf(double.PositiveInfinity));
        Assert.Equal(0.0, fMid.Ppf(0.0));
        Assert.Equal(double.PositiveInfinity, fMid.Ppf(1.0));

        // Beta boundary shapes
        var b1 = new BetaDistribution(1.0, 1.0);
        Assert.Equal(1.0, b1.Pdf(0.0));
        Assert.Equal(1.0, b1.Pdf(1.0));
        Assert.Equal(0.0, b1.Pdf(-0.1));
        Assert.Equal(double.NegativeInfinity, b1.LogPdf(0.0));
        Assert.Equal(1.0, b1.Sf(0.0));
        Assert.Equal(0.0, b1.Sf(1.0));
        Assert.Equal(0.25, b1.Sf(0.75), 1e-13);
        var bSmall = new BetaDistribution(0.5, 0.5);
        Assert.True(double.IsPositiveInfinity(bSmall.Pdf(0.0)) && double.IsPositiveInfinity(bSmall.Pdf(1.0)));

        // Gamma boundary shapes
        var g1 = new GammaDistribution(1.0, 2.0);
        Assert.Equal(0.5, g1.Pdf(0.0));
        Assert.Equal(0.0, g1.Pdf(-1.0));
        Assert.Equal(double.NegativeInfinity, g1.LogPdf(0.0));
        Assert.Equal(1.0, g1.Sf(0.0));
        Assert.Equal(0.0, g1.Sf(double.PositiveInfinity));
        Assert.Equal(0.0, g1.Cdf(0.0));
        Assert.Equal(1.0, g1.Cdf(double.PositiveInfinity));
        var gSmall = new GammaDistribution(0.5, 1.0);
        Assert.True(double.IsPositiveInfinity(gSmall.Pdf(0.0)));

        // Heavy-tail StudentT infinite-bound expansion + Poisson small-lambda PPF adjustment
        var tHeavy = new StudentTDistribution(1.2);
        double xTailHi = tHeavy.Ppf(0.999);
        double xTailLo = tHeavy.Ppf(0.001);
        Assert.Equal(0.999, tHeavy.Cdf(xTailHi), 1e-9);
        Assert.Equal(0.001, tHeavy.Cdf(xTailLo), 1e-9);
        var poissonSmall = new PoissonDistribution(0.5);
        int pkSmall = poissonSmall.Ppf(0.99);
        Assert.True(poissonSmall.Cdf(pkSmall) >= 0.99 && poissonSmall.Cdf(pkSmall - 1) < 0.99);
        Assert.Equal(0, poissonSmall.Ppf(0.01));

        var poisson = new PoissonDistribution(4.2);
        Assert.Equal(4.2, poisson.Mean, 1e-14);
        Assert.Equal(4.2, poisson.Variance, 1e-14);
        int pk = poisson.Ppf(0.75);
        Assert.True(poisson.Cdf(pk) >= 0.75 && poisson.Cdf(pk - 1) < 0.75);
        Assert.True(poisson.Pmf(3) > 0.0 && poisson.LogPmf(3) < 0.0);
        Assert.Equal(0.0, poisson.Pmf(-1));
        Assert.Equal(double.NegativeInfinity, poisson.LogPmf(-1));
        Assert.Equal(0.0, poisson.Cdf(-1));
        Assert.Equal(1.0 - poisson.Cdf(3), poisson.Sf(3), 1e-14);
        Assert.Equal(0, poisson.Ppf(0.0));
        Assert.Throws<ArgumentOutOfRangeException>(() => poisson.Ppf(1.0));
        Assert.Throws<ArgumentOutOfRangeException>(() => poisson.Ppf(-0.1));

        var bin0 = new BinomialDistribution(5, 0.0);
        Assert.Equal(1.0, bin0.Pmf(0)); Assert.Equal(0.0, bin0.Pmf(1));
        Assert.Equal(0.0, bin0.LogPmf(0)); Assert.Equal(double.NegativeInfinity, bin0.LogPmf(1));
        Assert.Equal(1.0, bin0.Cdf(0)); Assert.Equal(0, bin0.Ppf(0.5));

        var bin1 = new BinomialDistribution(5, 1.0);
        Assert.Equal(1.0, bin1.Pmf(5)); Assert.Equal(0.0, bin1.Pmf(4));
        Assert.Equal(0.0, bin1.LogPmf(5)); Assert.Equal(double.NegativeInfinity, bin1.LogPmf(4));
        Assert.Equal(0.0, bin1.Cdf(4)); Assert.Equal(1.0, bin1.Cdf(5)); Assert.Equal(5, bin1.Ppf(0.5));

        var binom = new BinomialDistribution(20, 0.35);
        Assert.Equal(7.0, binom.Mean, 1e-14);
        Assert.Equal(4.55, binom.Variance, 1e-14);
        int bk = binom.Ppf(0.90);
        Assert.True(binom.Cdf(bk) >= 0.90 && binom.Cdf(bk - 1) < 0.90);
        Assert.True(binom.Pmf(7) > 0.0 && binom.LogPmf(7) < 0.0);
        Assert.Equal(0.0, binom.Pmf(-1)); Assert.Equal(0.0, binom.Pmf(21));
        Assert.Equal(double.NegativeInfinity, binom.LogPmf(-1));
        Assert.Equal(0.0, binom.Cdf(-1)); Assert.Equal(1.0, binom.Cdf(20));
        Assert.Equal(1.0 - binom.Cdf(6), binom.Sf(6), 1e-14);
        Assert.Equal(0, binom.Ppf(0.0)); Assert.Equal(20, binom.Ppf(1.0));
        Assert.Throws<ArgumentOutOfRangeException>(() => binom.Ppf(1.2));

        // Constructor guards
        Assert.Throws<ArgumentOutOfRangeException>(() => new NormalDistribution(0.0, 0.0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new StudentTDistribution(0.0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new ChiSquaredDistribution(0.0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new FDistribution(0.0, 1.0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new FDistribution(1.0, 0.0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new BetaDistribution(0.0, 1.0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new BetaDistribution(1.0, 0.0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new GammaDistribution(0.0, 1.0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new GammaDistribution(1.0, 0.0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new PoissonDistribution(0.0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new BinomialDistribution(-1, 0.5));
        Assert.Throws<ArgumentOutOfRangeException>(() => new BinomialDistribution(5, 1.5));
    }

    [Fact]
    public void HypothesisTests_CoverAllAlternativesTiesUniformAndGuards()
    {
        double[] a = [10.1, 9.8, 10.4, 10.2, 9.9, 10.3];
        double[] b = [12.0, 11.8, 12.4, 11.9, 12.2, 12.1];

        Assert.True(HypothesisTests.OneSampleTTest(a, 10.0, AlternativeHypothesis.Greater).PValue < 0.5);
        Assert.True(HypothesisTests.OneSampleTTest(a, 10.0, AlternativeHypothesis.Less).PValue > 0.5);
        Assert.True(HypothesisTests.WelchTTest(a, b, AlternativeHypothesis.Less).PValue < 1e-6);
        Assert.True(HypothesisTests.WelchTTest(a, b, AlternativeHypothesis.Greater).PValue > 0.99);
        Assert.True(HypothesisTests.PairedTTest(a, b, AlternativeHypothesis.Less).PValue < 1e-5);

        // Mann-Whitney U with ties, Greater/Less, no continuity correction, and identical samples
        double[] t1 = [1.0, 2.0, 2.0, 3.0];
        double[] t2 = [2.0, 3.0, 4.0, 5.0];
        var mwuTwo = HypothesisTests.MannWhitneyU(t1, t2, AlternativeHypothesis.TwoSided, useContinuityCorrection: true);
        var mwuTwoNoCorr = HypothesisTests.MannWhitneyU(t1, t2, AlternativeHypothesis.TwoSided, useContinuityCorrection: false);
        var mwuG = HypothesisTests.MannWhitneyU(t1, t2, AlternativeHypothesis.Greater, useContinuityCorrection: false);
        var mwuGCorr = HypothesisTests.MannWhitneyU(t1, t2, AlternativeHypothesis.Greater, useContinuityCorrection: true);
        var mwuL = HypothesisTests.MannWhitneyU(t1, t2, AlternativeHypothesis.Less, useContinuityCorrection: true);
        var mwuLNoCorr = HypothesisTests.MannWhitneyU(t1, t2, AlternativeHypothesis.Less, useContinuityCorrection: false);
        Assert.True(mwuTwo.PValue < 0.5 && mwuTwoNoCorr.PValue < 0.5 && mwuG.PValue > 0.5 && mwuGCorr.PValue > 0.5 && mwuL.PValue < 0.5 && mwuLNoCorr.PValue < 0.5);
        var mwuFlat = HypothesisTests.MannWhitneyU([2.0, 2.0], [2.0, 2.0]);
        Assert.Equal(1.0, mwuFlat.PValue);

        // Kolmogorov-Smirnov 1-sample Greater/Less and 2-sample with ties
        var norm = new NormalDistribution();
        double[] normSample = [-1.2, -0.5, -0.1, 0.2, 0.6, 1.3];
        Assert.True(HypothesisTests.KolmogorovSmirnov(normSample, norm.Cdf, AlternativeHypothesis.Greater).PValue > 0.2);
        Assert.True(HypothesisTests.KolmogorovSmirnov(normSample, norm.Cdf, AlternativeHypothesis.Less).PValue > 0.2);
        var ks2 = HypothesisTests.KolmogorovSmirnovTwoSample(t1, t2);
        Assert.True(ks2.Statistic > 0.0 && ks2.PValue <= 1.0);

        // Chi-square goodness-of-fit, uniform, & contingency
        var chi2 = HypothesisTests.ChiSquareTest([16, 18, 16, 14, 12, 12], [16, 16, 16, 16, 16, 8]);
        Assert.Equal(3.5, chi2.Statistic, 1e-12);
        var cont = HypothesisTests.ChiSquareContingency([10, 20, 30, 20, 10, 10], 2, 3);
        Assert.Equal(2.0, cont.DegreesOfFreedom);
        Assert.True(cont.PValue < 0.01);
        var chiUniform = HypothesisTests.ChiSquareTest([10.0, 10.0, 10.0, 10.0]);
        Assert.Equal(0.0, chiUniform.Statistic, 1e-12);
        Assert.Equal(1.0, chiUniform.PValue, 1e-12);

        // ANOVA (standard + zero within-group variance)
        var anova = HypothesisTests.OneWayAnova([1.0, 2.0, 1.5], [5.0, 5.5, 6.0], [10.0, 10.5, 11.0]);
        Assert.True(anova.Statistic > 100.0 && anova.PValue < 1e-4);
        var anovaFlat = HypothesisTests.OneWayAnova([1.0, 1.0], [2.0, 2.0]);
        Assert.True(double.IsPositiveInfinity(anovaFlat.Statistic) && anovaFlat.PValue == 0.0);

        // Correlations: Pearson, Spearman (with ties), Kendall (with ties), FDR
        double[] cx = [1, 2, 3, 4, 5];
        double[] cy = [2, 4, 6, 8, 10];
        Assert.Equal(1.0, HypothesisTests.PearsonCorrelation(cx, cy).Statistic, 1e-12);
        var pNoisy = HypothesisTests.PearsonCorrelation([1, 2, 3, 4, 5], [2.1, 3.9, 6.2, 7.8, 9.5]);
        Assert.True(pNoisy.Statistic > 0.99 && pNoisy.PValue < 0.01);
        Assert.Equal(1.0, HypothesisTests.SpearmanCorrelation(cx, cy).Statistic, 1e-12);
        Assert.True(HypothesisTests.SpearmanCorrelation([1, 2, 2, 3], [2, 3, 3, 4]).Statistic > 0.9);
        Assert.Equal(1.0, HypothesisTests.KendallCorrelation(cx, cy).Statistic, 1e-12);
        Assert.Equal(1.0, HypothesisTests.PearsonCorrelation([1.0, 2.0], [3.0, 4.0]).PValue);
        Assert.Equal(0.0, HypothesisTests.PearsonCorrelation([2.0, 2.0, 2.0], [1.0, 2.0, 3.0]).Statistic);
        Assert.Equal(0.0, HypothesisTests.PearsonCorrelation([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]).PValue);
        var kTies = HypothesisTests.KendallCorrelation([1.0, 1.0, 2.0, 3.0, 2.0], [1.0, 1.0, 3.0, 2.0, 3.0]);
        Assert.True(double.IsFinite(kTies.Statistic) && kTies.PValue <= 1.0);
        Assert.Equal(1.0, HypothesisTests.KendallCorrelation([1.0, 1.0], [1.0, 1.0]).PValue);

        double[] rawP = [0.001, 0.04, 0.03, 0.5];
        double[] adjP = new double[4];
        HypothesisTests.BenjaminiHochbergFdr(rawP, adjP);
        Assert.Equal(0.004, adjP[0], 1e-12);
        Assert.Equal(0.05333333333333334, adjP[1], 1e-12);
        HypothesisTests.BenjaminiHochbergFdr(ReadOnlySpan<double>.Empty, Span<double>.Empty);

        // Guards
        Assert.Throws<ArgumentException>(() => HypothesisTests.OneSampleTTest([1.0]));
        Assert.Throws<ArgumentException>(() => HypothesisTests.WelchTTest([1.0], [1.0, 2.0]));
        Assert.Throws<ArgumentException>(() => HypothesisTests.PairedTTest([1.0, 2.0], [1.0]));
        Assert.Throws<ArgumentException>(() => HypothesisTests.PairedTTest([1.0], [1.0]));
        Assert.Throws<ArgumentException>(() => HypothesisTests.MannWhitneyU(ReadOnlySpan<double>.Empty, [1.0]));
        Assert.Throws<ArgumentException>(() => HypothesisTests.KolmogorovSmirnov(ReadOnlySpan<double>.Empty, norm.Cdf));
        Assert.Throws<ArgumentException>(() => HypothesisTests.KolmogorovSmirnovTwoSample(ReadOnlySpan<double>.Empty, [1.0]));
        Assert.Throws<ArgumentException>(() => HypothesisTests.ChiSquareTest([1.0]));
        Assert.Throws<ArgumentException>(() => HypothesisTests.ChiSquareTest([1.0, 2.0], [1.0]));
        Assert.Throws<ArgumentException>(() => HypothesisTests.ChiSquareTest([1.0, 2.0], [0.0, 1.0]));
        Assert.Throws<ArgumentOutOfRangeException>(() => HypothesisTests.ChiSquareContingency([1, 2], 1, 2));
        Assert.Throws<ArgumentException>(() => HypothesisTests.ChiSquareContingency([1, 2, 3], 2, 2));
        Assert.Throws<ArgumentException>(() => HypothesisTests.ChiSquareContingency([0, 0, 1, 1], 2, 2));
        Assert.Throws<ArgumentException>(() => HypothesisTests.OneWayAnova([1.0]));
        Assert.Throws<ArgumentException>(() => HypothesisTests.OneWayAnova([1.0], []));
        Assert.Throws<ArgumentException>(() => HypothesisTests.PearsonCorrelation([1.0], [1.0, 2.0]));
        Assert.Throws<ArgumentException>(() => HypothesisTests.PearsonCorrelation([1.0], [1.0]));
        Assert.Throws<ArgumentException>(() => HypothesisTests.SpearmanCorrelation([1.0], [1.0]));
        Assert.Throws<ArgumentException>(() => HypothesisTests.KendallCorrelation([1.0], [1.0]));
        Assert.Throws<ArgumentException>(() => HypothesisTests.BenjaminiHochbergFdr([0.1, 0.2], new double[1]));
    }

    [Fact]
    public void StatsHotPaths_AllocateZeroBytesInSteadyState()
    {
        double[] data = new double[4096];
        double[] z = new double[4096];
        double[] pVals = [0.01, 0.04, 0.2, 0.5];
        double[] adjP = new double[4];
        for (int i = 0; i < data.Length; i++) data[i] = Math.Sin(i * 0.05) + 2.0;

        _ = DescriptiveStats.Mean(data);
        _ = DescriptiveStats.Variance(data);
        _ = DescriptiveStats.Skewness(data);
        _ = DescriptiveStats.Kurtosis(data);
        _ = DescriptiveStats.Median(data);
        DescriptiveStats.ZScore(data, z);
        HypothesisTests.BenjaminiHochbergFdr(pVals, adjP);

        long before = GC.GetAllocatedBytesForCurrentThread();
        double m = DescriptiveStats.Mean(data);
        double v = DescriptiveStats.Variance(data);
        double sk = DescriptiveStats.Skewness(data);
        double ku = DescriptiveStats.Kurtosis(data);
        double med = DescriptiveStats.Median(data);
        DescriptiveStats.ZScore(data, z);
        HypothesisTests.BenjaminiHochbergFdr(pVals, adjP);
        long after = GC.GetAllocatedBytesForCurrentThread();

        Assert.True(m > 1.0 && v > 0.0 && double.IsFinite(sk) && double.IsFinite(ku) && double.IsFinite(med));
        Assert.Equal(0L, after - before);
    }
}
