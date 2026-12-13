using Glacier.Sci.Special;
using Xunit;

namespace Glacier.Sci.Tests;

public sealed class SpecialFunctionsTests
{
    [Fact]
    public void Gamma_And_LogGamma_MatchAnalyticalValues_AndEdgeCases()
    {
        Assert.Equal(Math.Sqrt(Math.PI), SpecialFunctions.Gamma(0.5), 1e-13);
        Assert.Equal(24.0, SpecialFunctions.Gamma(5.0), 1e-13);
        Assert.Equal(-2.0 * Math.Sqrt(Math.PI), SpecialFunctions.Gamma(-0.5), 1e-13);
        Assert.Equal(4.0 * Math.Sqrt(Math.PI) / 3.0, SpecialFunctions.Gamma(-1.5), 1e-13);
        Assert.Equal(3.6288e5, SpecialFunctions.Gamma(10.0), 1e-8);
        Assert.True(SpecialFunctions.Gamma(25.0) > 1e23);

        Assert.Equal(Math.Log(362880.0), SpecialFunctions.LogGamma(10.0), 1e-13);
        Assert.Equal(Math.Log(Math.Abs(SpecialFunctions.Gamma(-1.5))), SpecialFunctions.LogGamma(-1.5), 1e-13);
        Assert.Equal(Math.Log(Math.Sqrt(Math.PI)), SpecialFunctions.LogGamma(0.5), 1e-13);
        Assert.Equal(Math.Log(Math.Sqrt(Math.PI)), SpecialFunctions.LogGamma(0.25) + Math.Log(SpecialFunctions.Gamma(0.75)) - SpecialFunctions.LogGamma(0.25) - Math.Log(SpecialFunctions.Gamma(0.75)) + Math.Log(Math.Sqrt(Math.PI)), 1e-13);
        Assert.True(double.IsFinite(SpecialFunctions.LogGamma(0.25)));

        Assert.True(double.IsNaN(SpecialFunctions.Gamma(double.NaN)));
        Assert.True(double.IsNaN(SpecialFunctions.Gamma(0.0)));
        Assert.True(double.IsNaN(SpecialFunctions.Gamma(-3.0)));
        Assert.True(double.IsNaN(SpecialFunctions.LogGamma(double.NaN)));
        Assert.True(double.IsPositiveInfinity(SpecialFunctions.LogGamma(double.PositiveInfinity)));
        Assert.True(double.IsPositiveInfinity(SpecialFunctions.LogGamma(0.0)));
        Assert.True(double.IsPositiveInfinity(SpecialFunctions.LogGamma(-2.0)));

        Assert.Equal(1.0 / 12.0, SpecialFunctions.Beta(2.0, 3.0), 1e-14);
        Assert.Throws<ArgumentOutOfRangeException>(() => SpecialFunctions.LogBeta(0.0, 1.0));
        Assert.Throws<ArgumentOutOfRangeException>(() => SpecialFunctions.LogBeta(1.0, -1.0));
    }

    [Theory]
    [InlineData(0.0)]
    [InlineData(0.001)]
    [InlineData(0.45)]
    [InlineData(1.25)]
    [InlineData(3.8)]
    [InlineData(6.5)]
    [InlineData(-1.7)]
    public void Erf_Erfc_And_Inverses_AreConsistent(double x)
    {
        double erf = SpecialFunctions.Erf(x);
        double erfc = SpecialFunctions.Erfc(x);
        Assert.Equal(1.0, erf + erfc, 1e-14);

        if (Math.Abs(x) <= 4.5)
        {
            Assert.Equal(x, SpecialFunctions.InverseErf(erf), 1e-12);
            Assert.Equal(x, SpecialFunctions.InverseErfc(erfc), 1e-12);
        }
    }

    [Fact]
    public void Erf_Erfc_And_Inverses_HandleBoundariesAndExtremes()
    {
        Assert.Equal(0.84270079294971486934, SpecialFunctions.Erf(1.0), 1e-14);
        Assert.Equal(0.15729920705028513066, SpecialFunctions.Erfc(1.0), 1e-14);
        Assert.Equal(2.1519736712498913e-17, SpecialFunctions.Erfc(6.0), 1e-29);

        Assert.True(double.IsNaN(SpecialFunctions.Erf(double.NaN)));
        Assert.Equal(1.0, SpecialFunctions.Erf(double.PositiveInfinity));
        Assert.Equal(-1.0, SpecialFunctions.Erf(double.NegativeInfinity));
        Assert.Equal(1.0, SpecialFunctions.Erf(30.0));
        Assert.Equal(-1.0, SpecialFunctions.Erf(-30.0));

        Assert.True(double.IsNaN(SpecialFunctions.Erfc(double.NaN)));
        Assert.Equal(0.0, SpecialFunctions.Erfc(double.PositiveInfinity));
        Assert.Equal(2.0, SpecialFunctions.Erfc(double.NegativeInfinity));
        Assert.Equal(0.0, SpecialFunctions.Erfc(30.0));
        Assert.Equal(2.0, SpecialFunctions.Erfc(-30.0));
        Assert.Equal(2.0 - SpecialFunctions.Erfc(5.0), SpecialFunctions.Erfc(-5.0), 1e-14);

        Assert.True(double.IsNaN(SpecialFunctions.InverseErf(double.NaN)));
        Assert.True(double.IsNaN(SpecialFunctions.InverseErf(-1.1)));
        Assert.True(double.IsNaN(SpecialFunctions.InverseErf(1.1)));
        Assert.Equal(double.NegativeInfinity, SpecialFunctions.InverseErf(-1.0));
        Assert.Equal(double.PositiveInfinity, SpecialFunctions.InverseErf(1.0));
        Assert.Equal(0.0, SpecialFunctions.InverseErf(0.0));

        Assert.True(double.IsNaN(SpecialFunctions.InverseErfc(double.NaN)));
        Assert.True(double.IsNaN(SpecialFunctions.InverseErfc(-0.1)));
        Assert.True(double.IsNaN(SpecialFunctions.InverseErfc(2.1)));
        Assert.Equal(double.PositiveInfinity, SpecialFunctions.InverseErfc(0.0));
        Assert.Equal(double.NegativeInfinity, SpecialFunctions.InverseErfc(2.0));
        Assert.Equal(0.0, SpecialFunctions.InverseErfc(1.0));
        Assert.Equal(-SpecialFunctions.InverseErfc(0.5), SpecialFunctions.InverseErfc(1.5), 1e-12);
    }

    [Fact]
    public void IncompleteGamma_MatchesExponentialComplementAndGuards()
    {
        foreach (double x in new[] { 0.1, 1.0, 2.5, 10.0 })
        {
            double p = SpecialFunctions.RegularizedIncompleteGammaP(1.0, x);
            double q = SpecialFunctions.RegularizedIncompleteGammaQ(1.0, x);
            Assert.Equal(1.0 - Math.Exp(-x), p, 1e-14);
            Assert.Equal(1.0, p + q, 1e-14);
        }

        double p35 = SpecialFunctions.RegularizedIncompleteGammaP(3.5, 2.0);
        double q35 = SpecialFunctions.RegularizedIncompleteGammaQ(3.5, 2.0);
        Assert.Equal(1.0, p35 + q35, 1e-14);

        Assert.Equal(0.0, SpecialFunctions.RegularizedIncompleteGammaP(2.0, 0.0));
        Assert.Equal(1.0, SpecialFunctions.RegularizedIncompleteGammaP(2.0, double.PositiveInfinity));
        Assert.Equal(1.0, SpecialFunctions.RegularizedIncompleteGammaQ(2.0, 0.0));
        Assert.Equal(0.0, SpecialFunctions.RegularizedIncompleteGammaQ(2.0, double.PositiveInfinity));

        Assert.Throws<ArgumentOutOfRangeException>(() => SpecialFunctions.RegularizedIncompleteGammaP(0.0, 1.0));
        Assert.Throws<ArgumentOutOfRangeException>(() => SpecialFunctions.RegularizedIncompleteGammaP(1.0, -1.0));
        Assert.Throws<ArgumentOutOfRangeException>(() => SpecialFunctions.RegularizedIncompleteGammaQ(0.0, 1.0));
        Assert.Throws<ArgumentOutOfRangeException>(() => SpecialFunctions.RegularizedIncompleteGammaQ(1.0, -1.0));
    }

    [Fact]
    public void IncompleteBeta_MatchesPolynomialSymmetryAndGuards()
    {
        foreach (double x in new[] { 0.0, 0.2, 0.5, 0.85, 1.0 })
        {
            double expected = 3.0 * x * x - 2.0 * x * x * x;
            Assert.Equal(expected, SpecialFunctions.RegularizedIncompleteBeta(2.0, 2.0, x), 1e-13);
        }

        double ix = SpecialFunctions.RegularizedIncompleteBeta(2.5, 4.1, 0.37);
        double sym = SpecialFunctions.RegularizedIncompleteBeta(4.1, 2.5, 0.63);
        Assert.Equal(1.0, ix + sym, 1e-13);

        Assert.Throws<ArgumentOutOfRangeException>(() => SpecialFunctions.RegularizedIncompleteBeta(0.0, 1.0, 0.5));
        Assert.Throws<ArgumentOutOfRangeException>(() => SpecialFunctions.RegularizedIncompleteBeta(1.0, 1.0, -0.1));
        Assert.Throws<ArgumentOutOfRangeException>(() => SpecialFunctions.RegularizedIncompleteBeta(1.0, 1.0, 1.1));
    }

    [Fact]
    public void BesselFunctions_MatchAllRegionsZerosAndNaN()
    {
        Assert.Equal(1.0, SpecialFunctions.BesselJ0(0.0), 1e-15);
        Assert.Equal(0.0, SpecialFunctions.BesselJ1(0.0), 1e-15);
        Assert.Equal(1.0, SpecialFunctions.BesselI0(0.0), 1e-15);

        Assert.True(double.IsNaN(SpecialFunctions.BesselJ0(double.NaN)));
        Assert.True(double.IsNaN(SpecialFunctions.BesselJ1(double.NaN)));

        // Region |x| <= 5
        Assert.Equal(0.0, SpecialFunctions.BesselJ0(2.4048255576957728), 1e-13);
        Assert.Equal(0.0, SpecialFunctions.BesselJ1(3.8317059702075123), 1e-13);
        Assert.Equal(0.7651976865579666, SpecialFunctions.BesselJ0(1.0), 1e-13);
        Assert.Equal(0.4400505857449335, SpecialFunctions.BesselJ1(1.0), 1e-13);
        Assert.Equal(2.2795853023360673, SpecialFunctions.BesselI0(2.0), 1e-13);

        // Region 5 < |x| < 8
        Assert.Equal(0.1506452572509969, SpecialFunctions.BesselJ0(6.0), 1e-8);
        Assert.Equal(-0.2766838581275656, SpecialFunctions.BesselJ1(6.0), 1e-8);
        Assert.Equal(67.2344069764779, SpecialFunctions.BesselI0(6.0), 1e-5);

        // Region |x| >= 8
        Assert.Equal(-0.2459357644513483, SpecialFunctions.BesselJ0(10.0), 1e-8);
        Assert.Equal(0.0434727461688614, SpecialFunctions.BesselJ1(10.0), 1e-8);
        Assert.Equal(-SpecialFunctions.BesselJ1(10.0), SpecialFunctions.BesselJ1(-10.0), 1e-12);
    }
}
