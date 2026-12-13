namespace Glacier.Sci.Integrate;

/// <summary>
/// Result of numerical quadrature integration.
/// </summary>
public readonly record struct QuadratureResult(double Value, double EstimatedError, int Evaluations, bool Converged);

/// <summary>
/// Numerical integration via Composite Trapezoid, Composite Simpson, and Adaptive Gauss-Kronrod (G7-K15).
/// </summary>
public static class Quadrature
{
    private static readonly double[] Xgk =
    [
        0.991455371120812639206854697526329,
        0.949107912342758524526189684047851,
        0.864864423359769072789712788640926,
        0.741531185599394439863864773280788,
        0.586087235467691130294144838258730,
        0.405845151377397166906606412076961,
        0.207784955007898467600689403773245,
        0.000000000000000000000000000000000
    ];

    private static readonly double[] Wg =
    [
        0.129484966168869693270611432679082,
        0.279705391489276667901467771423780,
        0.381830050505118944950369775488975,
        0.417959183673469387755102040816327
    ];

    private static readonly double[] Wgk =
    [
        0.022935322010529224963732008058970,
        0.063092092629978553290700663189204,
        0.104790010322250183839876322541518,
        0.140653259715525918745189590510238,
        0.169004726639267902826583426598550,
        0.190350578064785409913256402421014,
        0.204432940075298892414161999234649,
        0.209482141084727828012999174891714
    ];

    /// <summary>
    /// Integrates uniformly spaced samples <paramref name="y"/> with spacing <paramref name="dx"/> using the composite trapezoidal rule.
    /// </summary>
    public static double Trapezoid(ReadOnlySpan<double> y, double dx = 1.0)
    {
        if (y.Length < 2) return 0.0;
        double sum = 0.5 * (y[0] + y[^1]);
        if (y.Length > 2)
        {
            sum += Internal.SimdOps.Sum(y.Slice(1, y.Length - 2));
        }
        return sum * dx;
    }

    /// <summary>
    /// Integrates non-uniformly spaced samples (<paramref name="x"/>, <paramref name="y"/>) using the composite trapezoidal rule.
    /// </summary>
    public static double Trapezoid(ReadOnlySpan<double> x, ReadOnlySpan<double> y)
    {
        if (x.Length != y.Length) throw new ArgumentException("Spans must have equal length.");
        if (x.Length < 2) return 0.0;

        double sum = 0.0;
        for (int i = 1; i < x.Length; i++)
        {
            sum += 0.5 * (y[i] + y[i - 1]) * (x[i] - x[i - 1]);
        }
        return sum;
    }

    /// <summary>
    /// Integrates uniformly spaced samples <paramref name="y"/> using composite Simpson's 1/3 rule (with trapezoidal end correction for even sample counts).
    /// </summary>
    public static double Simpson(ReadOnlySpan<double> y, double dx = 1.0)
    {
        int n = y.Length;
        if (n < 2) return 0.0;
        if (n == 2) return 0.5 * (y[0] + y[1]) * dx;

        int oddIntervals = n - 1;
        int evenEnd = (oddIntervals & 1) == 0 ? n - 1 : n - 2;

        double sum = y[0] + y[evenEnd];
        for (int i = 1; i < evenEnd; i += 2)
        {
            sum += 4.0 * y[i];
        }
        for (int i = 2; i < evenEnd; i += 2)
        {
            sum += 2.0 * y[i];
        }
        double result = sum * (dx / 3.0);

        if ((oddIntervals & 1) == 1)
        {
            result += 0.5 * (y[n - 2] + y[n - 1]) * dx;
        }
        return result;
    }

    /// <summary>
    /// Integrates non-uniformly spaced samples (<paramref name="x"/>, <paramref name="y"/>) using composite parabolic Simpson's rule.
    /// </summary>
    public static double Simpson(ReadOnlySpan<double> x, ReadOnlySpan<double> y)
    {
        if (x.Length != y.Length) throw new ArgumentException("Spans must have equal length.");
        int n = x.Length;
        if (n < 2) return 0.0;
        if (n == 2) return 0.5 * (y[0] + y[1]) * (x[1] - x[0]);

        double result = 0.0;
        int pairs = (n - 1) / 2;
        for (int p = 0; p < pairs; p++)
        {
            int i = 2 * p;
            double h0 = x[i + 1] - x[i];
            double h1 = x[i + 2] - x[i + 1];
            double hSum = h0 + h1;
            result += (hSum / 6.0) * (
                (2.0 - h1 / h0) * y[i] +
                (hSum * hSum / (h0 * h1)) * y[i + 1] +
                (2.0 - h0 / h1) * y[i + 2]);
        }

        if (((n - 1) & 1) == 1)
        {
            result += 0.5 * (y[n - 2] + y[n - 1]) * (x[n - 1] - x[n - 2]);
        }
        return result;
    }

    /// <summary>
    /// Integrates <paramref name="func"/> over [<paramref name="a"/>, <paramref name="b"/>] using Adaptive Gauss-Kronrod G7-K15 quadrature.
    /// </summary>
    public static QuadratureResult IntegrateAdaptive(
        Func<double, double> func,
        double a,
        double b,
        double absTol = 1e-10,
        double relTol = 1e-10,
        int maxSubdivisions = 500)
    {
        ArgumentNullException.ThrowIfNull(func);
        if (absTol <= 0.0 || relTol <= 0.0) throw new ArgumentOutOfRangeException(nameof(absTol), "Tolerances must be positive.");
        if (maxSubdivisions < 1) throw new ArgumentOutOfRangeException(nameof(maxSubdivisions));

        if (a == b) return new QuadratureResult(0.0, 0.0, 0, true);
        double sign = 1.0;
        if (a > b)
        {
            (a, b) = (b, a);
            sign = -1.0;
        }

        int evals = 0;
        (double val0, double err0) = GaussKronrod15(func, a, b, ref evals);

        var pq = new PriorityQueue<(double A, double B, double Val, double Err), double>();
        pq.Enqueue((a, b, val0, err0), -err0);

        double totalVal = val0;
        double totalErr = err0;

        for (int sub = 1; sub < maxSubdivisions; sub++)
        {
            double targetErr = Math.Max(absTol, relTol * Math.Abs(totalVal));
            if (totalErr <= targetErr)
            {
                return new QuadratureResult(sign * totalVal, totalErr, evals, true);
            }

            if (!pq.TryDequeue(out var interval, out _))
            {
                break;
            }

            double mid = 0.5 * (interval.A + interval.B);
            if (mid == interval.A || mid == interval.B)
            {
                // Reached floating-point resolution limit
                pq.Enqueue(interval, -interval.Err);
                break;
            }

            (double vL, double eL) = GaussKronrod15(func, interval.A, mid, ref evals);
            (double vR, double eR) = GaussKronrod15(func, mid, interval.B, ref evals);

            totalVal = totalVal - interval.Val + vL + vR;
            totalErr = Math.Max(0.0, totalErr - interval.Err + eL + eR);

            pq.Enqueue((interval.A, mid, vL, eL), -eL);
            pq.Enqueue((mid, interval.B, vR, eR), -eR);
        }

        double finalTol = Math.Max(absTol, relTol * Math.Abs(totalVal));
        return new QuadratureResult(sign * totalVal, totalErr, evals, totalErr <= finalTol);
    }

    private static (double Value, double Error) GaussKronrod15(Func<double, double> func, double a, double b, ref int evals)
    {
        double center = 0.5 * (a + b);
        double halfLength = 0.5 * (b - a);

        double fCenter = func(center);
        evals++;

        double resG = Wg[3] * fCenter;
        double resK = Wgk[7] * fCenter;
        double resAbs = Wgk[7] * Math.Abs(fCenter);

        for (int j = 0; j < 7; j++)
        {
            double abscissa = halfLength * Xgk[j];
            double f1 = func(center - abscissa);
            double f2 = func(center + abscissa);
            evals += 2;

            double fSum = f1 + f2;
            resK += Wgk[j] * fSum;
            resAbs += Wgk[j] * (Math.Abs(f1) + Math.Abs(f2));

            if ((j & 1) == 1)
            {
                resG += Wg[j >> 1] * fSum;
            }
        }

        double val = resK * halfLength;
        double mean = 0.5 * resK;
        double resAsc = Wgk[7] * Math.Abs(fCenter - mean);
        // Scale error using QUADPACK heuristic
        double err = Math.Abs((resK - resG) * halfLength);
        double absVal = resAbs * halfLength;
        if (absVal > 0.0 && err > 0.0)
        {
            double scale = Math.Max(resAsc * halfLength, absVal);
            double ratio = 200.0 * err / scale;
            if (ratio < 1.0)
            {
                err = scale * Math.Pow(ratio, 1.5);
            }
        }
        return (val, err);
    }
}
