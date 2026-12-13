using Glacier.Sci.Special;

namespace Glacier.Sci.Stats;

/// <summary>
/// Continuous probability distribution contract.
/// </summary>
public interface IContinuousDistribution
{
    double Mean { get; }
    double Variance { get; }
    double Pdf(double x);
    double LogPdf(double x);
    double Cdf(double x);
    double Sf(double x);
    double Ppf(double p);
}

/// <summary>
/// Discrete probability distribution contract.
/// </summary>
public interface IDiscreteDistribution
{
    double Mean { get; }
    double Variance { get; }
    double Pmf(int k);
    double LogPmf(int k);
    double Cdf(int k);
    double Sf(int k);
    int Ppf(double p);
}

internal static class DistributionSolver
{
    public static double InvertMonotoneCdf(Func<double, double> cdf, Func<double, double> pdf, double p, double lower, double upper, double guess)
    {
        if (double.IsNaN(p) || p < 0.0 || p > 1.0) throw new ArgumentOutOfRangeException(nameof(p), "Probability must be in [0, 1].");
        if (p == 0.0) return lower;
        if (p == 1.0) return upper;

        double lo = lower;
        double hi = upper;

        // Expand infinite bounds
        if (double.IsNegativeInfinity(lo))
        {
            lo = Math.Min(guess - 1.0, -1.0);
            while (cdf(lo) > p)
            {
                hi = lo;
                lo *= 2.0;
                if (lo < -1e100) break;
            }
        }
        if (double.IsPositiveInfinity(hi))
        {
            hi = Math.Max(guess + 1.0, 1.0);
            while (cdf(hi) < p)
            {
                lo = hi;
                hi *= 2.0;
                if (hi > 1e100) break;
            }
        }

        double x = double.IsFinite(guess) && guess > lo && guess < hi ? guess : 0.5 * (lo + hi);

        for (int iter = 0; iter < 100; iter++)
        {
            double fx = cdf(x) - p;
            if (Math.Abs(fx) <= 1e-14)
            {
                return x;
            }
            if (fx < 0.0) lo = x;
            else hi = x;

            if (hi - lo <= 1e-14 * (1.0 + Math.Abs(x)))
            {
                return 0.5 * (lo + hi);
            }

            double deriv = pdf(x);
            double next = deriv > 1e-300 ? x - fx / deriv : double.NaN;
            if (double.IsFinite(next) && next > lo && next < hi)
            {
                x = next;
            }
            else
            {
                x = 0.5 * (lo + hi);
            }
        }

        return 0.5 * (lo + hi);
    }
}

/// <summary>
/// Normal (Gaussian) distribution N(mu, sigma^2).
/// </summary>
public sealed class NormalDistribution : IContinuousDistribution
{
    private const double InvSqrt2Pi = 0.39894228040143267793994605993438;
    private const double InvSqrt2 = 0.70710678118654752440084436210485;
    private const double Sqrt2 = 1.4142135623730950488016887242097;
    private const double LogSqrt2Pi = 0.91893853320467274178032973640562;

    public double Location { get; }
    public double Scale { get; }
    public double Mean => Location;
    public double Variance => Scale * Scale;

    public NormalDistribution(double mean = 0.0, double stdDev = 1.0)
    {
        if (stdDev <= 0.0 || double.IsNaN(stdDev)) throw new ArgumentOutOfRangeException(nameof(stdDev), "Standard deviation must be > 0.");
        Location = mean;
        Scale = stdDev;
    }

    public double Pdf(double x)
    {
        double z = (x - Location) / Scale;
        return (InvSqrt2Pi / Scale) * Math.Exp(-0.5 * z * z);
    }

    public double LogPdf(double x)
    {
        double z = (x - Location) / Scale;
        return -0.5 * z * z - Math.Log(Scale) - LogSqrt2Pi;
    }

    public double Cdf(double x)
    {
        double z = (x - Location) / Scale;
        return 0.5 * SpecialFunctions.Erfc(-z * InvSqrt2);
    }

    public double Sf(double x)
    {
        double z = (x - Location) / Scale;
        return 0.5 * SpecialFunctions.Erfc(z * InvSqrt2);
    }

    public double Ppf(double p)
    {
        if (double.IsNaN(p) || p < 0.0 || p > 1.0) throw new ArgumentOutOfRangeException(nameof(p), "Probability must be in [0, 1].");
        if (p == 0.0) return double.NegativeInfinity;
        if (p == 1.0) return double.PositiveInfinity;
        if (p == 0.5) return Location;
        double z = -Sqrt2 * SpecialFunctions.InverseErfc(2.0 * p);
        return Location + Scale * z;
    }
}

/// <summary>
/// Student's t-distribution with nu degrees of freedom.
/// </summary>
public sealed class StudentTDistribution : IContinuousDistribution
{
    public double DegreesOfFreedom { get; }
    public double Mean => DegreesOfFreedom > 1.0 ? 0.0 : double.NaN;
    public double Variance => DegreesOfFreedom > 2.0
        ? DegreesOfFreedom / (DegreesOfFreedom - 2.0)
        : (DegreesOfFreedom > 1.0 ? double.PositiveInfinity : double.NaN);

    private readonly double _logNorm;

    public StudentTDistribution(double degreesOfFreedom)
    {
        if (degreesOfFreedom <= 0.0 || double.IsNaN(degreesOfFreedom))
        {
            throw new ArgumentOutOfRangeException(nameof(degreesOfFreedom), "Degrees of freedom must be > 0.");
        }
        DegreesOfFreedom = degreesOfFreedom;
        _logNorm = SpecialFunctions.LogGamma(0.5 * (degreesOfFreedom + 1.0))
                 - SpecialFunctions.LogGamma(0.5 * degreesOfFreedom)
                 - 0.5 * Math.Log(degreesOfFreedom * Math.PI);
    }

    public double Pdf(double x) => Math.Exp(LogPdf(x));

    public double LogPdf(double x)
    {
        return _logNorm - 0.5 * (DegreesOfFreedom + 1.0) * Math.Log(1.0 + (x * x) / DegreesOfFreedom);
    }

    public double Cdf(double x)
    {
        if (double.IsNegativeInfinity(x)) return 0.0;
        if (double.IsPositiveInfinity(x)) return 1.0;
        if (x == 0.0) return 0.5;

        double t2 = x * x;
        double z = DegreesOfFreedom / (DegreesOfFreedom + t2);
        double ib = SpecialFunctions.RegularizedIncompleteBeta(0.5 * DegreesOfFreedom, 0.5, z);
        return x > 0.0 ? 1.0 - 0.5 * ib : 0.5 * ib;
    }

    public double Sf(double x) => Cdf(-x);

    public double Ppf(double p)
    {
        if (double.IsNaN(p) || p < 0.0 || p > 1.0) throw new ArgumentOutOfRangeException(nameof(p), "Probability must be in [0, 1].");
        if (p == 0.0) return double.NegativeInfinity;
        if (p == 1.0) return double.PositiveInfinity;
        if (p == 0.5) return 0.0;

        double z = new NormalDistribution().Ppf(p);
        double df = DegreesOfFreedom;
        double g1 = (z * z * z + z) / 4.0;
        double guess = z + g1 / df;
        return DistributionSolver.InvertMonotoneCdf(Cdf, Pdf, p, double.NegativeInfinity, double.PositiveInfinity, guess);
    }
}

/// <summary>
/// Chi-squared distribution with k degrees of freedom.
/// </summary>
public sealed class ChiSquaredDistribution : IContinuousDistribution
{
    public double DegreesOfFreedom { get; }
    public double Mean => DegreesOfFreedom;
    public double Variance => 2.0 * DegreesOfFreedom;

    private readonly GammaDistribution _gamma;

    public ChiSquaredDistribution(double degreesOfFreedom)
    {
        if (degreesOfFreedom <= 0.0 || double.IsNaN(degreesOfFreedom))
        {
            throw new ArgumentOutOfRangeException(nameof(degreesOfFreedom), "Degrees of freedom must be > 0.");
        }
        DegreesOfFreedom = degreesOfFreedom;
        _gamma = new GammaDistribution(0.5 * degreesOfFreedom, 2.0);
    }

    public double Pdf(double x) => _gamma.Pdf(x);
    public double LogPdf(double x) => _gamma.LogPdf(x);
    public double Cdf(double x) => _gamma.Cdf(x);
    public double Sf(double x) => _gamma.Sf(x);
    public double Ppf(double p) => _gamma.Ppf(p);
}

/// <summary>
/// Fisher-Snedecor F-distribution with (d1, d2) degrees of freedom.
/// </summary>
public sealed class FDistribution : IContinuousDistribution
{
    public double D1 { get; }
    public double D2 { get; }
    public double Mean => D2 > 2.0 ? D2 / (D2 - 2.0) : double.NaN;
    public double Variance => D2 > 4.0
        ? (2.0 * D2 * D2 * (D1 + D2 - 2.0)) / (D1 * (D2 - 2.0) * (D2 - 2.0) * (D2 - 4.0))
        : double.NaN;

    private readonly double _logConst;

    public FDistribution(double d1, double d2)
    {
        if (d1 <= 0.0 || double.IsNaN(d1)) throw new ArgumentOutOfRangeException(nameof(d1));
        if (d2 <= 0.0 || double.IsNaN(d2)) throw new ArgumentOutOfRangeException(nameof(d2));
        D1 = d1;
        D2 = d2;
        _logConst = 0.5 * (d1 * Math.Log(d1) + d2 * Math.Log(d2)) - SpecialFunctions.LogBeta(0.5 * d1, 0.5 * d2);
    }

    public double Pdf(double x)
    {
        if (x <= 0.0) return 0.0;
        return Math.Exp(LogPdf(x));
    }

    public double LogPdf(double x)
    {
        if (x <= 0.0) return double.NegativeInfinity;
        return _logConst + (0.5 * D1 - 1.0) * Math.Log(x) - 0.5 * (D1 + D2) * Math.Log(D1 * x + D2);
    }

    public double Cdf(double x)
    {
        if (x <= 0.0) return 0.0;
        if (double.IsPositiveInfinity(x)) return 1.0;
        double u = (D1 * x) / (D1 * x + D2);
        return SpecialFunctions.RegularizedIncompleteBeta(0.5 * D1, 0.5 * D2, u);
    }

    public double Sf(double x)
    {
        if (x <= 0.0) return 1.0;
        if (double.IsPositiveInfinity(x)) return 0.0;
        double u = D2 / (D1 * x + D2);
        return SpecialFunctions.RegularizedIncompleteBeta(0.5 * D2, 0.5 * D1, u);
    }

    public double Ppf(double p)
    {
        if (double.IsNaN(p) || p < 0.0 || p > 1.0) throw new ArgumentOutOfRangeException(nameof(p), "Probability must be in [0, 1].");
        if (p == 0.0) return 0.0;
        if (p == 1.0) return double.PositiveInfinity;

        double betaPpf = new BetaDistribution(0.5 * D1, 0.5 * D2).Ppf(p);
        return (D2 * betaPpf) / (D1 * (1.0 - betaPpf));
    }
}

/// <summary>
/// Beta distribution Beta(alpha, beta) on [0, 1].
/// </summary>
public sealed class BetaDistribution : IContinuousDistribution
{
    public double Alpha { get; }
    public double Beta { get; }
    public double Mean => Alpha / (Alpha + Beta);
    public double Variance => (Alpha * Beta) / ((Alpha + Beta) * (Alpha + Beta) * (Alpha + Beta + 1.0));

    private readonly double _logBeta;

    public BetaDistribution(double alpha, double beta)
    {
        if (alpha <= 0.0 || double.IsNaN(alpha)) throw new ArgumentOutOfRangeException(nameof(alpha));
        if (beta <= 0.0 || double.IsNaN(beta)) throw new ArgumentOutOfRangeException(nameof(beta));
        Alpha = alpha;
        Beta = beta;
        _logBeta = SpecialFunctions.LogBeta(alpha, beta);
    }

    public double Pdf(double x)
    {
        if (x < 0.0 || x > 1.0) return 0.0;
        if (x == 0.0) return Alpha > 1.0 ? 0.0 : (Alpha == 1.0 ? Beta : double.PositiveInfinity);
        if (x == 1.0) return Beta > 1.0 ? 0.0 : (Beta == 1.0 ? Alpha : double.PositiveInfinity);
        return Math.Exp(LogPdf(x));
    }

    public double LogPdf(double x)
    {
        if (x <= 0.0 || x >= 1.0) return double.NegativeInfinity;
        return (Alpha - 1.0) * Math.Log(x) + (Beta - 1.0) * Math.Log(1.0 - x) - _logBeta;
    }

    public double Cdf(double x)
    {
        if (x <= 0.0) return 0.0;
        if (x >= 1.0) return 1.0;
        return SpecialFunctions.RegularizedIncompleteBeta(Alpha, Beta, x);
    }

    public double Sf(double x)
    {
        if (x <= 0.0) return 1.0;
        if (x >= 1.0) return 0.0;
        return SpecialFunctions.RegularizedIncompleteBeta(Beta, Alpha, 1.0 - x);
    }

    public double Ppf(double p)
    {
        return DistributionSolver.InvertMonotoneCdf(Cdf, Pdf, p, 0.0, 1.0, Mean);
    }
}

/// <summary>
/// Gamma distribution Gamma(shape k, scale theta) on [0, +infinity).
/// </summary>
public sealed class GammaDistribution : IContinuousDistribution
{
    public double Shape { get; }
    public double Scale { get; }
    public double Mean => Shape * Scale;
    public double Variance => Shape * Scale * Scale;

    private readonly double _logNorm;

    public GammaDistribution(double shape, double scale = 1.0)
    {
        if (shape <= 0.0 || double.IsNaN(shape)) throw new ArgumentOutOfRangeException(nameof(shape));
        if (scale <= 0.0 || double.IsNaN(scale)) throw new ArgumentOutOfRangeException(nameof(scale));
        Shape = shape;
        Scale = scale;
        _logNorm = -SpecialFunctions.LogGamma(shape) - shape * Math.Log(scale);
    }

    public double Pdf(double x)
    {
        if (x < 0.0) return 0.0;
        if (x == 0.0) return Shape > 1.0 ? 0.0 : (Shape == 1.0 ? 1.0 / Scale : double.PositiveInfinity);
        return Math.Exp(LogPdf(x));
    }

    public double LogPdf(double x)
    {
        if (x <= 0.0) return double.NegativeInfinity;
        return _logNorm + (Shape - 1.0) * Math.Log(x) - x / Scale;
    }

    public double Cdf(double x)
    {
        if (x <= 0.0) return 0.0;
        if (double.IsPositiveInfinity(x)) return 1.0;
        return SpecialFunctions.RegularizedIncompleteGammaP(Shape, x / Scale);
    }

    public double Sf(double x)
    {
        if (x <= 0.0) return 1.0;
        if (double.IsPositiveInfinity(x)) return 0.0;
        return SpecialFunctions.RegularizedIncompleteGammaQ(Shape, x / Scale);
    }

    public double Ppf(double p)
    {
        if (double.IsNaN(p) || p < 0.0 || p > 1.0) throw new ArgumentOutOfRangeException(nameof(p), "Probability must be in [0, 1].");
        if (p == 0.0) return 0.0;
        if (p == 1.0) return double.PositiveInfinity;

        // Wilson-Hilferty approximation for initial guess
        double z = new NormalDistribution().Ppf(p);
        double t = 1.0 - 1.0 / (9.0 * Shape) + z * Math.Sqrt(1.0 / (9.0 * Shape));
        double guess = t > 0.0 ? Shape * Scale * t * t * t : Mean;
        return DistributionSolver.InvertMonotoneCdf(Cdf, Pdf, p, 0.0, double.PositiveInfinity, guess);
    }
}

/// <summary>
/// Discrete Poisson distribution Poisson(lambda).
/// </summary>
public sealed class PoissonDistribution : IDiscreteDistribution
{
    public double Lambda { get; }
    public double Mean => Lambda;
    public double Variance => Lambda;

    public PoissonDistribution(double lambda)
    {
        if (lambda <= 0.0 || double.IsNaN(lambda)) throw new ArgumentOutOfRangeException(nameof(lambda));
        Lambda = lambda;
    }

    public double Pmf(int k) => k < 0 ? 0.0 : Math.Exp(LogPmf(k));

    public double LogPmf(int k)
    {
        if (k < 0) return double.NegativeInfinity;
        return k * Math.Log(Lambda) - Lambda - SpecialFunctions.LogGamma(k + 1.0);
    }

    public double Cdf(int k)
    {
        if (k < 0) return 0.0;
        return SpecialFunctions.RegularizedIncompleteGammaQ(k + 1.0, Lambda);
    }

    public double Sf(int k) => 1.0 - Cdf(k);

    public int Ppf(double p)
    {
        if (double.IsNaN(p) || p < 0.0 || p > 1.0) throw new ArgumentOutOfRangeException(nameof(p), "Probability must be in [0, 1].");
        if (p == 0.0) return 0;
        if (p == 1.0) throw new ArgumentOutOfRangeException(nameof(p), "Poisson PPF at p=1 is infinite.");

        double z = new NormalDistribution().Ppf(p);
        int k = Math.Max(0, (int)Math.Floor(Lambda + z * Math.Sqrt(Lambda)));
        while (Cdf(k) < p)
        {
            k++;
        }
        while (k > 0 && Cdf(k - 1) >= p)
        {
            k--;
        }
        return k;
    }
}

/// <summary>
/// Discrete Binomial distribution B(n, p).
/// </summary>
public sealed class BinomialDistribution : IDiscreteDistribution
{
    public int Trials { get; }
    public double Probability { get; }
    public double Mean => Trials * Probability;
    public double Variance => Trials * Probability * (1.0 - Probability);

    public BinomialDistribution(int trials, double probability)
    {
        if (trials < 0) throw new ArgumentOutOfRangeException(nameof(trials));
        if (probability < 0.0 || probability > 1.0 || double.IsNaN(probability)) throw new ArgumentOutOfRangeException(nameof(probability));
        Trials = trials;
        Probability = probability;
    }

    public double Pmf(int k)
    {
        if (k < 0 || k > Trials) return 0.0;
        if (Probability == 0.0) return k == 0 ? 1.0 : 0.0;
        if (Probability == 1.0) return k == Trials ? 1.0 : 0.0;
        return Math.Exp(LogPmf(k));
    }

    public double LogPmf(int k)
    {
        if (k < 0 || k > Trials) return double.NegativeInfinity;
        if (Probability == 0.0) return k == 0 ? 0.0 : double.NegativeInfinity;
        if (Probability == 1.0) return k == Trials ? 0.0 : double.NegativeInfinity;
        return SpecialFunctions.LogGamma(Trials + 1.0)
             - SpecialFunctions.LogGamma(k + 1.0)
             - SpecialFunctions.LogGamma(Trials - k + 1.0)
             + k * Math.Log(Probability)
             + (Trials - k) * Math.Log(1.0 - Probability);
    }

    public double Cdf(int k)
    {
        if (k < 0) return 0.0;
        if (k >= Trials) return 1.0;
        if (Probability == 0.0) return 1.0;
        if (Probability == 1.0) return 0.0;
        return SpecialFunctions.RegularizedIncompleteBeta(Trials - k, k + 1.0, 1.0 - Probability);
    }

    public double Sf(int k) => 1.0 - Cdf(k);

    public int Ppf(double p)
    {
        if (double.IsNaN(p) || p < 0.0 || p > 1.0) throw new ArgumentOutOfRangeException(nameof(p), "Probability must be in [0, 1].");
        if (p == 0.0) return 0;
        if (p == 1.0) return Trials;
        if (Probability == 0.0) return 0;
        if (Probability == 1.0) return Trials;

        int lo = 0;
        int hi = Trials;
        while (lo < hi)
        {
            int mid = lo + (hi - lo) / 2;
            if (Cdf(mid) < p)
            {
                lo = mid + 1;
            }
            else
            {
                hi = mid;
            }
        }
        return lo;
    }
}
