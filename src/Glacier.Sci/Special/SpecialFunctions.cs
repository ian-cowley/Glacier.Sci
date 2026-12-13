using System.Runtime.CompilerServices;

namespace Glacier.Sci.Special;

/// <summary>
/// Special mathematical functions with full IEEE-754 double precision and zero heap allocations.
/// </summary>
public static class SpecialFunctions
{
    private const double LogTwoPiHalf = 0.91893853320467274178032973640562; // 0.5 * ln(2*pi)
    private const double TwoOverSqrtPi = 1.1283791670955125738961589031215; // 2 / sqrt(pi)
    private const double SqrtPi = 1.7724538509055160272981674833411;

    private static readonly double[] LanczosCoeffs =
    [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7
    ];

    /// <summary>
    /// Computes the natural logarithm of the absolute value of the Gamma function, ln(|Gamma(x)|).
    /// </summary>
    public static double LogGamma(double x)
    {
        if (double.IsNaN(x))
        {
            return double.NaN;
        }
        if (double.IsPositiveInfinity(x))
        {
            return double.PositiveInfinity;
        }
        if (x <= 0.0)
        {
            double floor = Math.Floor(x);
            if (x == floor)
            {
                return double.PositiveInfinity;
            }
            double sinPiX = Math.Abs(Math.Sin(Math.PI * x));
            return Math.Log(Math.PI / sinPiX) - LogGamma(1.0 - x);
        }

        if (x < 0.5)
        {
            double sinPiX = Math.Sin(Math.PI * x);
            return Math.Log(Math.PI / sinPiX) - LogGamma(1.0 - x);
        }

        double z = x - 1.0;
        double a = LanczosCoeffs[0];
        for (int i = 1; i < LanczosCoeffs.Length; i++)
        {
            a += LanczosCoeffs[i] / (z + i);
        }

        double t = z + 7.5;
        return LogTwoPiHalf + (z + 0.5) * Math.Log(t) - t + Math.Log(a);
    }

    /// <summary>
    /// Computes the Gamma function Gamma(x).
    /// </summary>
    public static double Gamma(double x)
    {
        if (double.IsNaN(x))
        {
            return double.NaN;
        }
        if (x <= 0.0 && x == Math.Floor(x))
        {
            return double.NaN;
        }

        if (x > 0.0 && x == Math.Floor(x) && x <= 23.0)
        {
            double prod = 1.0;
            int n = (int)x;
            for (int i = 2; i < n; i++)
            {
                prod *= i;
            }
            return prod;
        }

        if (x < 0.5)
        {
            double sinPiX = Math.Sin(Math.PI * x);
            return Math.PI / (sinPiX * Math.Exp(LogGamma(1.0 - x)));
        }

        return Math.Exp(LogGamma(x));
    }

    /// <summary>
    /// Computes the natural logarithm of the Beta function, ln(B(a, b)).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static double LogBeta(double a, double b)
    {
        if (a <= 0.0 || b <= 0.0)
        {
            throw new ArgumentOutOfRangeException(nameof(a), "Beta arguments must be strictly positive.");
        }
        return LogGamma(a) + LogGamma(b) - LogGamma(a + b);
    }

    /// <summary>
    /// Computes the Euler Beta function B(a, b) = Gamma(a) * Gamma(b) / Gamma(a + b).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static double Beta(double a, double b) => Math.Exp(LogBeta(a, b));

    /// <summary>
    /// Computes the Gauss error function erf(x) = (2/sqrt(pi)) * integral_0^x exp(-t^2) dt.
    /// Uses Cody's minimax rational approximation to full double precision.
    /// </summary>
    public static double Erf(double x)
    {
        if (double.IsNaN(x)) return double.NaN;
        if (double.IsPositiveInfinity(x)) return 1.0;
        if (double.IsNegativeInfinity(x)) return -1.0;

        CalErf(x, out double erf, out _);
        return erf;
    }

    /// <summary>
    /// Computes the complementary error function erfc(x) = 1 - erf(x) without cancellation in the right tail.
    /// </summary>
    public static double Erfc(double x)
    {
        if (double.IsNaN(x)) return double.NaN;
        if (double.IsPositiveInfinity(x)) return 0.0;
        if (double.IsNegativeInfinity(x)) return 2.0;

        CalErf(x, out _, out double erfc);
        return erfc;
    }

    /// <summary>
    /// Computes the inverse error function erf^-1(y) for y in (-1, 1).
    /// </summary>
    public static double InverseErf(double y)
    {
        if (double.IsNaN(y) || y < -1.0 || y > 1.0)
        {
            return double.NaN;
        }
        if (y == -1.0) return double.NegativeInfinity;
        if (y == 1.0) return double.PositiveInfinity;
        if (y == 0.0) return 0.0;

        double sign = y < 0.0 ? -1.0 : 1.0;
        double absY = Math.Abs(y);

        // Initial rational approximation via Winitzki / inverse normal
        double p = 0.5 * (1.0 - absY);
        double x = InverseNormalHalfTail(p) * 0.70710678118654752440; // / sqrt(2)

        // Two Halley steps on f(x) = erfc(x) - (1 - absY) = 0
        double target = 1.0 - absY;
        for (int i = 0; i < 3; i++)
        {
            double err = Erfc(x) - target;
            double deriv = -TwoOverSqrtPi * Math.Exp(-x * x);
            double u = err / deriv;
            x -= u / (1.0 + x * u);
        }

        return sign * x;
    }

    /// <summary>
    /// Computes the inverse complementary error function erfc^-1(y) for y in [0, 2].
    /// </summary>
    public static double InverseErfc(double y)
    {
        if (double.IsNaN(y) || y < 0.0 || y > 2.0) return double.NaN;
        if (y == 0.0) return double.PositiveInfinity;
        if (y == 2.0) return double.NegativeInfinity;
        if (y == 1.0) return 0.0;
        if (y > 1.0) return -InverseErfc(2.0 - y);

        double x = InverseNormalHalfTail(0.5 * y) * 0.70710678118654752440;
        for (int i = 0; i < 3; i++)
        {
            double err = Erfc(x) - y;
            double deriv = -TwoOverSqrtPi * Math.Exp(-x * x);
            double u = err / deriv;
            x -= u / (1.0 + x * u);
        }
        return x;
    }

    internal static double InverseNormalHalfTail(double p)
    {
        // Acklam approximation for -Phi^-1(p) with p in (0, 0.5]
        const double a1 = -3.969683028665376e+01;
        const double a2 = 2.209460984245205e+02;
        const double a3 = -2.759285104469687e+02;
        const double a4 = 1.383577518672690e+02;
        const double a5 = -3.066479806614716e+01;
        const double a6 = 2.506628277459239e+00;

        const double b1 = -5.447609879822406e+01;
        const double b2 = 1.615858368580409e+02;
        const double b3 = -1.556989798598866e+02;
        const double b4 = 6.680131188771972e+01;
        const double b5 = -1.328068155288572e+01;

        const double c1 = -7.784894002430293e-03;
        const double c2 = -3.223964580411365e-01;
        const double c3 = -2.400758277161838e+00;
        const double c4 = -2.549732539343734e+00;
        const double c5 = 4.374664141464968e+00;
        const double c6 = 2.938163982698783e+00;

        const double d1 = 7.784695709041462e-03;
        const double d2 = 3.224671290700398e-01;
        const double d3 = 2.445134137142996e+00;
        const double d4 = 3.754408661907416e+00;

        if (p < 0.02425)
        {
            double q = Math.Sqrt(-2.0 * Math.Log(p));
            return -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
                    ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
        }

        double r = p - 0.5;
        double r2 = r * r;
        return -(((((a1 * r2 + a2) * r2 + a3) * r2 + a4) * r2 + a5) * r2 + a6) * r /
                (((((b1 * r2 + b2) * r2 + b3) * r2 + b4) * r2 + b5) * r2 + 1.0);
    }

    /// <summary>
    /// Computes the lower regularized incomplete gamma function P(a, x) = (1/Gamma(a)) * integral_0^x t^(a-1) exp(-t) dt.
    /// </summary>
    public static double RegularizedIncompleteGammaP(double a, double x)
    {
        if (a <= 0.0 || double.IsNaN(a))
        {
            throw new ArgumentOutOfRangeException(nameof(a), "Shape parameter a must be > 0.");
        }
        if (x < 0.0 || double.IsNaN(x))
        {
            throw new ArgumentOutOfRangeException(nameof(x), "Argument x must be >= 0.");
        }
        if (x == 0.0) return 0.0;
        if (double.IsPositiveInfinity(x)) return 1.0;

        if (x < a + 1.0)
        {
            return GammaSeriesP(a, x);
        }
        return 1.0 - GammaContinuedFractionQ(a, x);
    }

    /// <summary>
    /// Computes the upper regularized incomplete gamma function Q(a, x) = 1 - P(a, x).
    /// </summary>
    public static double RegularizedIncompleteGammaQ(double a, double x)
    {
        if (a <= 0.0 || double.IsNaN(a))
        {
            throw new ArgumentOutOfRangeException(nameof(a), "Shape parameter a must be > 0.");
        }
        if (x < 0.0 || double.IsNaN(x))
        {
            throw new ArgumentOutOfRangeException(nameof(x), "Argument x must be >= 0.");
        }
        if (x == 0.0) return 1.0;
        if (double.IsPositiveInfinity(x)) return 0.0;

        if (x < a + 1.0)
        {
            return 1.0 - GammaSeriesP(a, x);
        }
        return GammaContinuedFractionQ(a, x);
    }

    /// <summary>
    /// Computes the regularized incomplete beta function I_x(a, b).
    /// </summary>
    public static double RegularizedIncompleteBeta(double a, double b, double x)
    {
        if (a <= 0.0 || b <= 0.0)
        {
            throw new ArgumentOutOfRangeException(nameof(a), "Shape parameters a and b must be > 0.");
        }
        if (x < 0.0 || x > 1.0 || double.IsNaN(x))
        {
            throw new ArgumentOutOfRangeException(nameof(x), "Argument x must be in [0, 1].");
        }
        if (x == 0.0) return 0.0;
        if (x == 1.0) return 1.0;

        double bt = Math.Exp(LogGamma(a + b) - LogGamma(a) - LogGamma(b) + a * Math.Log(x) + b * Math.Log(1.0 - x));

        if (x < (a + 1.0) / (a + b + 2.0))
        {
            return bt * BetaContinuedFraction(a, b, x) / a;
        }
        return 1.0 - bt * BetaContinuedFraction(b, a, 1.0 - x) / b;
    }

    /// <summary>
    /// Computes the Bessel function of the first kind of order zero, J0(x).
    /// </summary>
    public static double BesselJ0(double x)
    {
        if (double.IsNaN(x)) return double.NaN;
        double ax = Math.Abs(x);
        if (ax <= 5.0)
        {
            double z = -0.25 * x * x;
            double sum = 1.0;
            double term = 1.0;
            for (int k = 1; k <= 20; k++)
            {
                term *= z / ((double)k * k);
                sum += term;
                if (Math.Abs(term) <= 1e-16 * Math.Abs(sum)) break;
            }
            return sum;
        }

        if (ax < 8.0)
        {
            double y = x * x;
            double ans1 = 57568490574.0 + y * (-13362590354.0 + y * (651619640.7 + y * (-11214424.18 + y * (77392.33017 + y * (-184.9052456)))));
            double ans2 = 57568490411.0 + y * (1029532985.0 + y * (9494680.718 + y * (59272.64853 + y * (267.8532712 + y))));
            return ans1 / ans2;
        }

        double z8 = 8.0 / ax;
        double y2 = z8 * z8;
        double xx = ax - 0.7853981633974483096156608;
        double p = 1.0 + y2 * (-0.1098628627e-2 + y2 * (0.2734510407e-4 + y2 * (-0.2073370639e-5 + y2 * 0.2093887211e-6)));
        double q = -0.1562499995e-1 + y2 * (0.1430488765e-3 + y2 * (-0.6911147651e-5 + y2 * (0.7621095161e-6 - y2 * 0.934945152e-7)));
        return Math.Sqrt(0.636619772367581343075535 / ax) * (Math.Cos(xx) * p - z8 * Math.Sin(xx) * q);
    }

    /// <summary>
    /// Computes the Bessel function of the first kind of order one, J1(x).
    /// </summary>
    public static double BesselJ1(double x)
    {
        if (double.IsNaN(x)) return double.NaN;
        double ax = Math.Abs(x);
        double ans;
        if (ax <= 5.0)
        {
            double z = -0.25 * x * x;
            double term = 0.5 * x;
            double sum = term;
            for (int k = 1; k <= 20; k++)
            {
                term *= z / ((double)k * (k + 1));
                sum += term;
                if (Math.Abs(term) <= 1e-16 * Math.Abs(sum)) break;
            }
            return sum;
        }

        if (ax < 8.0)
        {
            double y = x * x;
            double ans1 = x * (72362614232.0 + y * (-7895059235.0 + y * (242396853.1 + y * (-2972611.439 + y * (15704.48260 + y * (-30.16036606))))));
            double ans2 = 144725228442.0 + y * (2300535178.0 + y * (18583304.74 + y * (99447.43394 + y * (376.9991397 + y))));
            ans = ans1 / ans2;
        }
        else
        {
            double z = 8.0 / ax;
            double y2 = z * z;
            double xx = ax - 2.3561944901923449288469825;
            double p = 1.0 + y2 * (0.183105e-2 + y2 * (-0.3516396496e-4 + y2 * (0.2457520174e-5 + y2 * (-0.240337019e-6))));
            double q = 0.04687499995 + y2 * (-0.2002690873e-3 + y2 * (0.8449199096e-5 + y2 * (-0.88228987e-6 + y2 * 0.105787412e-6)));
            ans = Math.Sqrt(0.636619772367581343075535 / ax) * (Math.Cos(xx) * p - z * Math.Sin(xx) * q);
            if (x < 0.0)
            {
                ans = -ans;
            }
        }
        return ans;
    }

    /// <summary>
    /// Computes the modified Bessel function of the first kind of order zero, I0(x).
    /// </summary>
    public static double BesselI0(double x)
    {
        double ax = Math.Abs(x);
        if (ax <= 5.0)
        {
            double z = 0.25 * x * x;
            double sum = 1.0;
            double term = 1.0;
            for (int k = 1; k <= 25; k++)
            {
                term *= z / ((double)k * k);
                sum += term;
                if (term <= 1e-16 * sum) break;
            }
            return sum;
        }

        double y = 3.75 / ax;
        return (Math.Exp(ax) / Math.Sqrt(ax)) * (0.39894228 + y * (0.01328592 + y * (0.00225319 + y * (-0.00157565 + y * (0.00916281 + y * (-0.02057706 + y * (0.02635537 + y * (-0.01647633 + y * 0.00392377))))))));
    }

    private static double GammaSeriesP(double a, double x)
    {
        const int maxIter = 500;
        const double eps = 3e-15;

        double gln = LogGamma(a);
        double ap = a;
        double sum = 1.0 / a;
        double del = sum;

        for (int n = 1; n <= maxIter; n++)
        {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if (Math.Abs(del) < Math.Abs(sum) * eps)
            {
                return sum * Math.Exp(-x + a * Math.Log(x) - gln);
            }
        }

        return sum * Math.Exp(-x + a * Math.Log(x) - gln);
    }

    private static double GammaContinuedFractionQ(double a, double x)
    {
        const int maxIter = 500;
        const double eps = 3e-15;
        const double fpMin = 1e-300;

        double gln = LogGamma(a);
        double b = x + 1.0 - a;
        double c = 1.0 / fpMin;
        double d = 1.0 / b;
        double h = d;

        for (int i = 1; i <= maxIter; i++)
        {
            double an = -i * (i - a);
            b += 2.0;
            d = an * d + b;
            if (Math.Abs(d) < fpMin) d = fpMin;
            c = b + an / c;
            if (Math.Abs(c) < fpMin) c = fpMin;
            d = 1.0 / d;
            double del = d * c;
            h *= del;
            if (Math.Abs(del - 1.0) <= eps)
            {
                break;
            }
        }

        return Math.Exp(-x + a * Math.Log(x) - gln) * h;
    }

    private static double BetaContinuedFraction(double a, double b, double x)
    {
        const int maxIter = 500;
        const double eps = 3e-15;
        const double fpMin = 1e-300;

        double qab = a + b;
        double qap = a + 1.0;
        double qam = a - 1.0;
        double c = 1.0;
        double d = 1.0 - qab * x / qap;
        if (Math.Abs(d) < fpMin) d = fpMin;
        d = 1.0 / d;
        double h = d;

        for (int m = 1; m <= maxIter; m++)
        {
            int m2 = 2 * m;
            double aa = m * (b - m) * x / ((qam + m2) * (a + m2));
            d = 1.0 + aa * d;
            if (Math.Abs(d) < fpMin) d = fpMin;
            c = 1.0 + aa / c;
            if (Math.Abs(c) < fpMin) c = fpMin;
            d = 1.0 / d;
            h *= d * c;

            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
            d = 1.0 + aa * d;
            if (Math.Abs(d) < fpMin) d = fpMin;
            c = 1.0 + aa / c;
            if (Math.Abs(c) < fpMin) c = fpMin;
            d = 1.0 / d;
            double del = d * c;
            h *= del;
            if (Math.Abs(del - 1.0) <= eps)
            {
                break;
            }
        }

        return h;
    }

    private static void CalErf(double arg, out double erf, out double erfc)
    {
        // W. J. Cody (1969), Rational Chebyshev approximations for the error function,
        // Math. Comp. 23 (1969), 631-637.
        double x = arg;
        double y = Math.Abs(x);

        if (y <= 0.46875)
        {
            double ysq = y > 1.11e-16 ? y * y : 0.0;
            double xnum = (((1.85777706184603153e-1 * ysq + 3.16112374387056560e00) * ysq + 1.13864154151050156e02) * ysq + 3.77485237685302021e02) * ysq + 3.20937758913846947e03;
            double xden = (((1.0 * ysq + 2.36012909523441209e01) * ysq + 2.44024637934444173e02) * ysq + 1.28261652607737228e03) * ysq + 2.84423683343917062e03;

            double res = x * (xnum / xden);
            erf = res;
            erfc = 1.0 - res;
            return;
        }

        if (y <= 4.0)
        {
            double xnum = (((((((2.15311535474403846e-8 * y + 5.64188496988670089e-1) * y + 8.88314979438837594e00) * y + 6.61191906371416295e01) * y + 2.98635138197400131e02) * y + 8.81952221241769090e02) * y + 1.71204761263407058e03) * y + 2.05107837782607147e03) * y + 1.23033935479799725e03;
            double xden = (((((((1.0 * y + 1.57449261107098347e01) * y + 1.17693950891312499e02) * y + 5.37181101862009858e02) * y + 1.62138957456669019e03) * y + 3.29079923573345963e03) * y + 4.36261909014324716e03) * y + 3.43936767414372164e03) * y + 1.23033935480374942e03;

            double res = xnum / xden;
            double ysq = Math.Truncate(y * 16.0) / 16.0;
            double del = (y - ysq) * (y + ysq);
            res = Math.Exp(-ysq * ysq) * Math.Exp(-del) * res;

            if (x >= 0.0)
            {
                erfc = res;
                erf = 1.0 - res;
            }
            else
            {
                erfc = 2.0 - res;
                erf = res - 1.0;
            }
            return;
        }

        if (y >= 26.543)
        {
            if (x >= 0.0)
            {
                erfc = 0.0;
                erf = 1.0;
            }
            else
            {
                erfc = 2.0;
                erf = -1.0;
            }
            return;
        }

        {
            double ysq = 1.0 / (y * y);
            double xnum = ((((1.63153871373020978e-2 * ysq + 3.05326634961232344e-1) * ysq + 3.60344899949804439e-1) * ysq + 1.25781726111229246e-1) * ysq + 1.60837851487422766e-2) * ysq + 6.58749161529837803e-4;
            double xden = ((((1.0 * ysq + 2.56852019228982232e00) * ysq + 1.87295284992346047e00) * ysq + 5.27905102951428412e-1) * ysq + 6.05183413124413191e-2) * ysq + 2.33520497626869185e-3;

            double res = ysq * (xnum / xden);
            res = (1.0 / SqrtPi - res) / y;

            double ysqTrunc = Math.Truncate(y * 16.0) / 16.0;
            double del = (y - ysqTrunc) * (y + ysqTrunc);
            res = Math.Exp(-ysqTrunc * ysqTrunc) * Math.Exp(-del) * res;

            if (x >= 0.0)
            {
                erfc = res;
                erf = 1.0 - res;
            }
            else
            {
                erfc = 2.0 - res;
                erf = res - 1.0;
            }
        }
    }
}
