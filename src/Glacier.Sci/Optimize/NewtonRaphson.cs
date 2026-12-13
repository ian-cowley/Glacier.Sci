namespace Glacier.Sci.Optimize;

/// <summary>
/// Scalar and multivariate Newton-Raphson root finders.
/// </summary>
public static class NewtonRaphson
{
    /// <summary>
    /// Finds a scalar root f(x) = 0 using analytic derivative.
    /// </summary>
    public static ScalarOptimizationResult FindRoot(
        Func<double, double> func,
        Func<double, double> derivative,
        double initialGuess,
        double tolerance = 1e-12,
        int maxIterations = 100)
    {
        ArgumentNullException.ThrowIfNull(func);
        ArgumentNullException.ThrowIfNull(derivative);

        double x = initialGuess;
        int evals = 0;

        for (int iter = 1; iter <= maxIterations; iter++)
        {
            double fx = func(x);
            evals++;
            if (Math.Abs(fx) <= tolerance)
            {
                return new ScalarOptimizationResult(x, fx, iter - 1, evals, true);
            }

            double dfx = derivative(x);
            if (Math.Abs(dfx) < 1e-15 || double.IsNaN(dfx))
            {
                return new ScalarOptimizationResult(x, fx, iter - 1, evals, false);
            }

            double step = fx / dfx;
            x -= step;
            if (Math.Abs(step) <= tolerance * (1.0 + Math.Abs(x)))
            {
                double fFinal = func(x);
                evals++;
                return new ScalarOptimizationResult(x, fFinal, iter, evals, Math.Abs(fFinal) <= tolerance * 100.0);
            }
        }

        double fEnd = func(x);
        evals++;
        return new ScalarOptimizationResult(x, fEnd, maxIterations, evals, Math.Abs(fEnd) <= tolerance);
    }

    /// <summary>
    /// Finds a scalar root f(x) = 0 using central finite-difference derivatives.
    /// </summary>
    public static ScalarOptimizationResult FindRoot(
        Func<double, double> func,
        double initialGuess,
        double tolerance = 1e-12,
        int maxIterations = 100)
    {
        ArgumentNullException.ThrowIfNull(func);
        return FindRoot(
            func,
            x =>
            {
                double h = 1e-6 * Math.Max(1.0, Math.Abs(x));
                return (func(x + h) - func(x - h)) / (2.0 * h);
            },
            initialGuess,
            tolerance,
            maxIterations);
    }

    /// <summary>
    /// Solves a multivariate nonlinear system F(x) = 0 with damped Newton steps and optional Jacobian.
    /// </summary>
    public static OptimizationResult FindRoot(
        Action<ReadOnlySpan<double>, Span<double>> residual,
        ReadOnlySpan<double> initialGuess,
        Action<ReadOnlySpan<double>, Span<double>>? jacobian = null,
        double tolerance = 1e-10,
        int maxIterations = 100)
    {
        ArgumentNullException.ThrowIfNull(residual);
        int n = initialGuess.Length;
        if (n == 0) throw new ArgumentException("Initial guess must not be empty.", nameof(initialGuess));

        double[] x = initialGuess.ToArray();
        double[] f = new double[n];
        double[] fTrial = new double[n];
        double[] xTrial = new double[n];
        double[] jac = new double[n * n];
        double[] rhs = new double[n];
        double[] fPlus = new double[n];
        int evals = 0;

        residual(x, f);
        evals++;

        for (int iter = 0; iter < maxIterations; iter++)
        {
            double normInf = MaxAbs(f);
            if (normInf <= tolerance)
            {
                return new OptimizationResult(x, 0.5 * DotSelf(f), iter, evals, true, "Converged to root.");
            }

            if (jacobian is not null)
            {
                jacobian(x, jac);
            }
            else
            {
                for (int j = 0; j < n; j++)
                {
                    double orig = x[j];
                    double h = 1.4901161193847656e-8 * Math.Max(1.0, Math.Abs(orig));
                    x[j] = orig + h;
                    residual(x, fPlus);
                    evals++;
                    x[j] = orig;
                    for (int i = 0; i < n; i++)
                    {
                        jac[i * n + j] = (fPlus[i] - f[i]) / h;
                    }
                }
            }

            for (int i = 0; i < n; i++) rhs[i] = -f[i];
            if (!DenseLinearSolver.Solve(jac, rhs, n))
            {
                return new OptimizationResult(x, 0.5 * DotSelf(f), iter, evals, false, "Singular Jacobian encountered.");
            }

            double fNorm2 = DotSelf(f);
            double alpha = 1.0;
            bool accepted = false;
            for (int ls = 0; ls < 12; ls++)
            {
                for (int i = 0; i < n; i++) xTrial[i] = x[i] + alpha * rhs[i];
                residual(xTrial, fTrial);
                evals++;
                if (DotSelf(fTrial) < fNorm2 * (1.0 - 1e-4 * alpha) || MaxAbs(fTrial) <= tolerance)
                {
                    accepted = true;
                    break;
                }
                alpha *= 0.5;
            }

            Array.Copy(xTrial, x, n);
            Array.Copy(fTrial, f, n);

            if (!accepted && MaxAbs(rhs) < tolerance)
            {
                return new OptimizationResult(x, 0.5 * DotSelf(f), iter + 1, evals, MaxAbs(f) <= tolerance, "Step size below tolerance.");
            }
        }

        return new OptimizationResult(x, 0.5 * DotSelf(f), maxIterations, evals, MaxAbs(f) <= tolerance, "Maximum iterations reached.");
    }

    private static double MaxAbs(ReadOnlySpan<double> v)
    {
        double m = 0.0;
        for (int i = 0; i < v.Length; i++) m = Math.Max(m, Math.Abs(v[i]));
        return m;
    }

    private static double DotSelf(ReadOnlySpan<double> v)
    {
        double s = 0.0;
        for (int i = 0; i < v.Length; i++) s += v[i] * v[i];
        return s;
    }
}
