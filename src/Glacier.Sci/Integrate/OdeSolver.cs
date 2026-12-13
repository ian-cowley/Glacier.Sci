namespace Glacier.Sci.Integrate;

/// <summary>
/// Quartic C1 dense output interpolant produced by the Dormand-Prince RK45 solver.
/// </summary>
public sealed class OdeDenseOutput
{
    private readonly double[] _t;
    private readonly double[][] _r1;
    private readonly double[][] _r2;
    private readonly double[][] _r3;
    private readonly double[][] _r4;
    private readonly double[][] _r5;
    private readonly int _dim;

    internal OdeDenseOutput(double[] t, double[][] r1, double[][] r2, double[][] r3, double[][] r4, double[][] r5, int dim)
    {
        _t = t;
        _r1 = r1;
        _r2 = r2;
        _r3 = r3;
        _r4 = r4;
        _r5 = r5;
        _dim = dim;
    }

    public int Dimension => _dim;

    /// <summary>
    /// Evaluates the ODE state vector at time <paramref name="t"/> into <paramref name="yOut"/> with 0 B heap allocation.
    /// </summary>
    public void Evaluate(double t, Span<double> yOut)
    {
        if (yOut.Length < _dim) throw new ArgumentException("Output span is smaller than ODE dimension.", nameof(yOut));
        int segments = _r1.Length;
        if (segments == 0) throw new InvalidOperationException("No dense output segments are available.");

        bool forward = _t[^1] >= _t[0];
        int seg = FindSegment(t, forward);
        double t0 = _t[seg];
        double h = _t[seg + 1] - t0;
        double theta = h != 0.0 ? (t - t0) / h : 0.0;
        double oneMinusTheta = 1.0 - theta;

        double[] r1 = _r1[seg];
        double[] r2 = _r2[seg];
        double[] r3 = _r3[seg];
        double[] r4 = _r4[seg];
        double[] r5 = _r5[seg];

        for (int i = 0; i < _dim; i++)
        {
            yOut[i] = r1[i] + theta * (r2[i] + oneMinusTheta * (r3[i] + theta * (r4[i] + oneMinusTheta * r5[i])));
        }
    }

    /// <summary>
    /// Evaluates the ODE state vector at time <paramref name="t"/>, returning a new array.
    /// </summary>
    public double[] Evaluate(double t)
    {
        double[] res = new double[_dim];
        Evaluate(t, res);
        return res;
    }

    private int FindSegment(double t, bool forward)
    {
        int n = _t.Length;
        if (forward)
        {
            if (t <= _t[0]) return 0;
            if (t >= _t[n - 1]) return n - 2;
            int idx = Array.BinarySearch(_t, t);
            if (idx >= 0) return Math.Min(idx, n - 2);
            return Math.Clamp(~idx - 1, 0, n - 2);
        }

        // Backward integration: _t is strictly decreasing
        if (t >= _t[0]) return 0;
        if (t <= _t[n - 1]) return n - 2;
        int lo = 0, hi = n - 2;
        while (lo <= hi)
        {
            int mid = lo + (hi - lo) / 2;
            if (t <= _t[mid] && t >= _t[mid + 1]) return mid;
            if (t > _t[mid]) hi = mid - 1;
            else lo = mid + 1;
        }
        return Math.Clamp(lo, 0, n - 2);
    }
}

/// <summary>
/// Solution trajectory from a numerical ODE integration.
/// </summary>
public sealed record OdeSolution(
    double[] T,
    double[][] Y,
    int StepCount,
    int Evaluations,
    bool Success,
    OdeDenseOutput? DenseOutput = null);

/// <summary>
/// Explicit Runge-Kutta ODE initial-value solvers: fixed-step RK4 and adaptive Dormand-Prince RK45 with dense output.
/// </summary>
public static class OdeSolver
{
    // Dormand-Prince DOPRI5 Butcher tableau
    private const double A21 = 1.0 / 5.0;
    private const double A31 = 3.0 / 40.0, A32 = 9.0 / 40.0;
    private const double A41 = 44.0 / 45.0, A42 = -56.0 / 15.0, A43 = 32.0 / 9.0;
    private const double A51 = 19372.0 / 6561.0, A52 = -25360.0 / 2187.0, A53 = 64448.0 / 6561.0, A54 = -212.0 / 729.0;
    private const double A61 = 9017.0 / 3168.0, A62 = -355.0 / 33.0, A63 = 46732.0 / 5247.0, A64 = 49.0 / 176.0, A65 = -5103.0 / 18656.0;
    private const double A71 = 35.0 / 384.0, A73 = 500.0 / 1113.0, A74 = 125.0 / 192.0, A75 = -2187.0 / 6784.0, A76 = 11.0 / 84.0;

    // 5th-order minus 4th-order error estimator weights
    private const double E1 = 71.0 / 57600.0;
    private const double E3 = -71.0 / 16695.0;
    private const double E4 = 71.0 / 1920.0;
    private const double E5 = -17253.0 / 339200.0;
    private const double E6 = 22.0 / 525.0;
    private const double E7 = -1.0 / 40.0;

    // Quartic dense output coefficients (Hairer-Norsett-Wanner DOPRI5)
    private const double D1 = -12715105075.0 / 11282082432.0;
    private const double D3 = 87487479700.0 / 32700410799.0;
    private const double D4 = -10690763975.0 / 1880347072.0;
    private const double D5 = 701980252875.0 / 199316789632.0;
    private const double D6 = -1453857185.0 / 822651844.0;
    private const double D7 = 69997945.0 / 29380423.0;

    /// <summary>
    /// Integrates dy/dt = rhs(t, y) from <paramref name="t0"/> to <paramref name="tEnd"/> using fixed-step 4th-order Runge-Kutta.
    /// </summary>
    public static OdeSolution Rk4(
        Action<double, ReadOnlySpan<double>, Span<double>> rhs,
        double t0,
        double tEnd,
        ReadOnlySpan<double> y0,
        int steps)
    {
        ArgumentNullException.ThrowIfNull(rhs);
        if (steps < 1) throw new ArgumentOutOfRangeException(nameof(steps), "Step count must be >= 1.");
        int dim = y0.Length;
        if (dim == 0) throw new ArgumentException("Initial state must not be empty.", nameof(y0));

        double h = (tEnd - t0) / steps;
        double[] ts = new double[steps + 1];
        double[][] ys = new double[steps + 1][];
        ts[0] = t0;
        ys[0] = y0.ToArray();

        double[] k1 = new double[dim];
        double[] k2 = new double[dim];
        double[] k3 = new double[dim];
        double[] k4 = new double[dim];
        double[] tmp = new double[dim];

        double t = t0;
        int evals = 0;

        for (int s = 0; s < steps; s++)
        {
            double[] yCur = ys[s];
            rhs(t, yCur, k1);
            for (int i = 0; i < dim; i++) tmp[i] = yCur[i] + 0.5 * h * k1[i];
            rhs(t + 0.5 * h, tmp, k2);
            for (int i = 0; i < dim; i++) tmp[i] = yCur[i] + 0.5 * h * k2[i];
            rhs(t + 0.5 * h, tmp, k3);
            for (int i = 0; i < dim; i++) tmp[i] = yCur[i] + h * k3[i];
            rhs(t + h, tmp, k4);
            evals += 4;

            double[] yNext = new double[dim];
            double h6 = h / 6.0;
            for (int i = 0; i < dim; i++)
            {
                yNext[i] = yCur[i] + h6 * (k1[i] + 2.0 * (k2[i] + k3[i]) + k4[i]);
            }

            t = (s == steps - 1) ? tEnd : t0 + (s + 1) * h;
            ts[s + 1] = t;
            ys[s + 1] = yNext;
        }

        return new OdeSolution(ts, ys, steps, evals, true);
    }

    /// <summary>
    /// Integrates dy/dt = rhs(t, y) using adaptive Dormand-Prince RK45 with optional quartic dense output.
    /// </summary>
    public static OdeSolution Rk45(
        Action<double, ReadOnlySpan<double>, Span<double>> rhs,
        double t0,
        double tEnd,
        ReadOnlySpan<double> y0,
        double relTol = 1e-6,
        double absTol = 1e-9,
        double maxStep = double.PositiveInfinity,
        bool denseOutput = false,
        int maxSteps = 100000)
    {
        ArgumentNullException.ThrowIfNull(rhs);
        if (relTol <= 0.0 || absTol <= 0.0) throw new ArgumentOutOfRangeException(nameof(relTol), "Tolerances must be positive.");
        int dim = y0.Length;
        if (dim == 0) throw new ArgumentException("Initial state must not be empty.", nameof(y0));

        if (t0 == tEnd)
        {
            return new OdeSolution([t0], [y0.ToArray()], 0, 0, true);
        }

        double dir = Math.Sign(tEnd - t0);
        double[] y = y0.ToArray();
        double[] k1 = new double[dim];
        double[] k2 = new double[dim];
        double[] k3 = new double[dim];
        double[] k4 = new double[dim];
        double[] k5 = new double[dim];
        double[] k6 = new double[dim];
        double[] k7 = new double[dim];
        double[] yTmp = new double[dim];
        double[] yNext = new double[dim];

        rhs(t0, y, k1);
        int evals = 1;

        // Hairer-Norsett-Wanner initial step size estimation
        double scale0 = 0.0;
        double d0 = 0.0, d1 = 0.0;
        for (int i = 0; i < dim; i++)
        {
            scale0 = absTol + Math.Abs(y[i]) * relTol;
            d0 += (y[i] / scale0) * (y[i] / scale0);
            d1 += (k1[i] / scale0) * (k1[i] / scale0);
        }
        d0 = Math.Sqrt(d0 / dim);
        d1 = Math.Sqrt(d1 / dim);
        double hAbs = (d0 < 1e-5 || d1 < 1e-5) ? 1e-6 : 0.01 * (d0 / d1);
        hAbs = Math.Min(hAbs, Math.Min(Math.Abs(tEnd - t0), maxStep));

        var tList = new List<double> { t0 };
        var yList = new List<double[]> { y0.ToArray() };
        var r1List = denseOutput ? new List<double[]>() : null;
        var r2List = denseOutput ? new List<double[]>() : null;
        var r3List = denseOutput ? new List<double[]>() : null;
        var r4List = denseOutput ? new List<double[]>() : null;
        var r5List = denseOutput ? new List<double[]>() : null;

        double t = t0;
        int steps = 0;
        const double minStepFactor = 1e-12;

        while (dir * (tEnd - t) > 0.0 && steps < maxSteps)
        {
            double rem = Math.Abs(tEnd - t);
            if (hAbs > rem) hAbs = rem;
            if (hAbs > maxStep) hAbs = maxStep;

            bool stepAccepted = false;
            for (int attempt = 0; attempt < 25; attempt++)
            {
                double h = dir * hAbs;

                for (int i = 0; i < dim; i++) yTmp[i] = y[i] + h * A21 * k1[i];
                rhs(t + h * 0.2, yTmp, k2);

                for (int i = 0; i < dim; i++) yTmp[i] = y[i] + h * (A31 * k1[i] + A32 * k2[i]);
                rhs(t + h * 0.3, yTmp, k3);

                for (int i = 0; i < dim; i++) yTmp[i] = y[i] + h * (A41 * k1[i] + A42 * k2[i] + A43 * k3[i]);
                rhs(t + h * 0.8, yTmp, k4);

                for (int i = 0; i < dim; i++) yTmp[i] = y[i] + h * (A51 * k1[i] + A52 * k2[i] + A53 * k3[i] + A54 * k4[i]);
                rhs(t + h * (8.0 / 9.0), yTmp, k5);

                for (int i = 0; i < dim; i++) yTmp[i] = y[i] + h * (A61 * k1[i] + A62 * k2[i] + A63 * k3[i] + A64 * k4[i] + A65 * k5[i]);
                rhs(t + h, yTmp, k6);

                for (int i = 0; i < dim; i++) yNext[i] = y[i] + h * (A71 * k1[i] + A73 * k3[i] + A74 * k4[i] + A75 * k5[i] + A76 * k6[i]);
                double tNext = (hAbs == rem) ? tEnd : t + h;
                rhs(tNext, yNext, k7);
                evals += 6;

                // Scaled RMS error norm
                double errSum = 0.0;
                for (int i = 0; i < dim; i++)
                {
                    double errI = h * (E1 * k1[i] + E3 * k3[i] + E4 * k4[i] + E5 * k5[i] + E6 * k6[i] + E7 * k7[i]);
                    double sc = absTol + Math.Max(Math.Abs(y[i]), Math.Abs(yNext[i])) * relTol;
                    double ratio = errI / sc;
                    errSum += ratio * ratio;
                }
                double errNorm = Math.Sqrt(errSum / dim);

                if (errNorm <= 1.0)
                {
                    if (denseOutput)
                    {
                        double[] r1 = (double[])y.Clone();
                        double[] r2 = new double[dim];
                        double[] r3 = new double[dim];
                        double[] r4 = new double[dim];
                        double[] r5 = new double[dim];
                        for (int i = 0; i < dim; i++)
                        {
                            double yDiff = yNext[i] - y[i];
                            r2[i] = yDiff;
                            r3[i] = h * k1[i] - yDiff;
                            r4[i] = yDiff - h * k7[i] - r3[i];
                            r5[i] = h * (D1 * k1[i] + D3 * k3[i] + D4 * k4[i] + D5 * k5[i] + D6 * k6[i] + D7 * k7[i]);
                        }
                        r1List!.Add(r1);
                        r2List!.Add(r2);
                        r3List!.Add(r3);
                        r4List!.Add(r4);
                        r5List!.Add(r5);
                    }

                    t = tNext;
                    Array.Copy(yNext, y, dim);
                    Array.Copy(k7, k1, dim); // FSAL reuse
                    tList.Add(t);
                    yList.Add((double[])y.Clone());
                    steps++;
                    stepAccepted = true;

                    double factor = errNorm == 0.0 ? 5.0 : Math.Clamp(0.9 * Math.Pow(errNorm, -0.2), 0.2, 5.0);
                    hAbs = Math.Min(maxStep, hAbs * factor);
                    break;
                }

                double shrink = Math.Max(0.2, 0.9 * Math.Pow(errNorm, -0.25));
                hAbs *= shrink;
                if (hAbs <= minStepFactor * Math.Max(1.0, Math.Abs(t)))
                {
                    return new OdeSolution(
                        tList.ToArray(),
                        yList.ToArray(),
                        steps,
                        evals,
                        false,
                        denseOutput ? new OdeDenseOutput(tList.ToArray(), r1List!.ToArray(), r2List!.ToArray(), r3List!.ToArray(), r4List!.ToArray(), r5List!.ToArray(), dim) : null);
                }
            }

            if (!stepAccepted)
            {
                return new OdeSolution(
                    tList.ToArray(),
                    yList.ToArray(),
                    steps,
                    evals,
                    false,
                    denseOutput ? new OdeDenseOutput(tList.ToArray(), r1List!.ToArray(), r2List!.ToArray(), r3List!.ToArray(), r4List!.ToArray(), r5List!.ToArray(), dim) : null);
            }
        }

        bool success = dir * (tEnd - t) <= 1e-14 * Math.Max(1.0, Math.Abs(tEnd));
        OdeDenseOutput? dense = denseOutput
            ? new OdeDenseOutput(tList.ToArray(), r1List!.ToArray(), r2List!.ToArray(), r3List!.ToArray(), r4List!.ToArray(), r5List!.ToArray(), dim)
            : null;
        return new OdeSolution(tList.ToArray(), yList.ToArray(), steps, evals, success, dense);
    }
}
