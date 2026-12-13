namespace Glacier.Sci.Optimize;

/// <summary>
/// Brent's 1D bounded minimization and Brent-Dekker bracketed root finding.
/// </summary>
public static class BrentOptimizer
{
    private const double GoldenRatioComplement = 0.38196601125010515179541316563436; // (3 - sqrt(5)) / 2

    /// <summary>
    /// Minimizes a univariate scalar function over [<paramref name="lower"/>, <paramref name="upper"/>] using Brent's method.
    /// </summary>
    public static ScalarOptimizationResult MinimizeScalar(
        Func<double, double> func,
        double lower,
        double upper,
        double tolerance = 1e-10,
        int maxIterations = 500)
    {
        ArgumentNullException.ThrowIfNull(func);
        if (lower >= upper) throw new ArgumentException("Lower bound must be strictly less than upper bound.");
        if (tolerance <= 0.0) throw new ArgumentOutOfRangeException(nameof(tolerance));

        double a = lower;
        double b = upper;
        double x = a + GoldenRatioComplement * (b - a);
        double w = x;
        double v = x;
        double fx = func(x);
        double fw = fx;
        double fv = fx;
        int evals = 1;

        double d = 0.0;
        double e = 0.0;
        const double eps = 1.4901161193847656e-8; // sqrt(machine epsilon)

        for (int iter = 1; iter <= maxIterations; iter++)
        {
            double xm = 0.5 * (a + b);
            double tol1 = eps * Math.Abs(x) + tolerance;
            double tol2 = 2.0 * tol1;

            if (Math.Abs(x - xm) <= tol2 - 0.5 * (b - a))
            {
                return new ScalarOptimizationResult(x, fx, iter - 1, evals, true);
            }

            bool useGolden = true;
            double u = 0.0;

            if (Math.Abs(e) > tol1)
            {
                double r = (x - w) * (fx - fv);
                double q = (x - v) * (fx - fw);
                double p = (x - v) * q - (x - w) * r;
                q = 2.0 * (q - r);
                if (q > 0.0) p = -p;
                q = Math.Abs(q);
                double eTemp = e;
                e = d;

                if (Math.Abs(p) < Math.Abs(0.5 * q * eTemp) && p > q * (a - x) && p < q * (b - x))
                {
                    d = p / q;
                    u = x + d;
                    if (u - a < tol2 || b - u < tol2)
                    {
                        d = x < xm ? tol1 : -tol1;
                    }
                    useGolden = false;
                }
            }

            if (useGolden)
            {
                e = x >= xm ? a - x : b - x;
                d = GoldenRatioComplement * e;
            }

            u = Math.Abs(d) >= tol1 ? x + d : x + (d >= 0.0 ? tol1 : -tol1);
            double fu = func(u);
            evals++;

            if (fu <= fx)
            {
                if (u >= x) a = x;
                else b = x;
                v = w; fv = fw;
                w = x; fw = fx;
                x = u; fx = fu;
            }
            else
            {
                if (u < x) a = u;
                else b = u;
                if (fu <= fw || w == x)
                {
                    v = w; fv = fw;
                    w = u; fw = fu;
                }
                else if (fu <= fv || v == x || v == w)
                {
                    v = u; fv = fu;
                }
            }
        }

        return new ScalarOptimizationResult(x, fx, maxIterations, evals, false);
    }

    /// <summary>
    /// Finds a root of <paramref name="func"/> inside the bracketing interval [<paramref name="a"/>, <paramref name="b"/>] using Brent-Dekker.
    /// </summary>
    public static ScalarOptimizationResult BrentQ(
        Func<double, double> func,
        double a,
        double b,
        double tolerance = 1e-12,
        int maxIterations = 200)
    {
        ArgumentNullException.ThrowIfNull(func);
        if (tolerance <= 0.0) throw new ArgumentOutOfRangeException(nameof(tolerance));

        double fa = func(a);
        double fb = func(b);
        int evals = 2;

        if (fa == 0.0) return new ScalarOptimizationResult(a, fa, 0, evals, true);
        if (fb == 0.0) return new ScalarOptimizationResult(b, fb, 0, evals, true);
        if ((fa > 0.0 && fb > 0.0) || (fa < 0.0 && fb < 0.0))
        {
            throw new ArgumentException("Function values at bracket endpoints must have opposite signs.");
        }

        double c = a;
        double fc = fa;
        double d = b - a;
        double e = d;
        const double machineEps = 2.2204460492503131e-16;

        for (int iter = 1; iter <= maxIterations; iter++)
        {
            if ((fb > 0.0 && fc > 0.0) || (fb < 0.0 && fc < 0.0))
            {
                c = a;
                fc = fa;
                e = d = b - a;
            }

            if (Math.Abs(fc) < Math.Abs(fb))
            {
                a = b; b = c; c = a;
                fa = fb; fb = fc; fc = fa;
            }

            double tol1 = 2.0 * machineEps * Math.Abs(b) + 0.5 * tolerance;
            double xm = 0.5 * (c - b);

            if (Math.Abs(xm) <= tol1 || fb == 0.0)
            {
                return new ScalarOptimizationResult(b, fb, iter - 1, evals, true);
            }

            if (Math.Abs(e) >= tol1 && Math.Abs(fa) > Math.Abs(fb))
            {
                double s = fb / fa;
                double p, q;
                if (a == c)
                {
                    p = 2.0 * xm * s;
                    q = 1.0 - s;
                }
                else
                {
                    q = fa / fc;
                    double r = fb / fc;
                    p = s * (2.0 * xm * q * (q - r) - (b - a) * (r - 1.0));
                    q = (q - 1.0) * (r - 1.0) * (s - 1.0);
                }

                if (p > 0.0) q = -q;
                p = Math.Abs(p);

                double min1 = 3.0 * xm * q - Math.Abs(tol1 * q);
                double min2 = Math.Abs(e * q);
                if (2.0 * p < Math.Min(min1, min2))
                {
                    e = d;
                    d = p / q;
                }
                else
                {
                    d = xm;
                    e = d;
                }
            }
            else
            {
                d = xm;
                e = d;
            }

            a = b;
            fa = fb;
            b += Math.Abs(d) > tol1 ? d : (xm >= 0.0 ? tol1 : -tol1);
            fb = func(b);
            evals++;
        }

        return new ScalarOptimizationResult(b, fb, maxIterations, evals, false);
    }
}
