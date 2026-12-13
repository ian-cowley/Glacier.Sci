using Glacier.Sci.Internal;

namespace Glacier.Sci.Optimize;

/// <summary>
/// Limited-memory BFGS (L-BFGS) quasi-Newton minimizer with Armijo-Wolfe backtracking line search.
/// </summary>
public static class BfgsMinimizer
{
    public static OptimizationResult Minimize(
        Func<ReadOnlySpan<double>, double> func,
        ReadOnlySpan<double> initialGuess,
        Action<ReadOnlySpan<double>, Span<double>>? gradient = null,
        int historySize = 10,
        double gradTol = 1e-7,
        int maxIterations = 1000)
    {
        ArgumentNullException.ThrowIfNull(func);
        int n = initialGuess.Length;
        if (n == 0) throw new ArgumentException("Initial guess must not be empty.", nameof(initialGuess));
        if (historySize < 1) throw new ArgumentOutOfRangeException(nameof(historySize));

        double[] x = initialGuess.ToArray();
        double[] g = new double[n];
        double[] q = new double[n];
        double[] dir = new double[n];
        double[] xNext = new double[n];
        double[] gNext = new double[n];

        double[][] sHist = new double[historySize][];
        double[][] yHist = new double[historySize][];
        double[] rhoHist = new double[historySize];
        double[] alphaHist = new double[historySize];
        for (int i = 0; i < historySize; i++)
        {
            sHist[i] = new double[n];
            yHist[i] = new double[n];
        }

        int evals = 0;
        double f = func(x);
        evals++;
        EvaluateGradient(func, gradient, x, g, ref evals);

        int histCount = 0;
        int histHead = 0;
        double gamma = 1.0;

        for (int iter = 0; iter < maxIterations; iter++)
        {
            double gInf = MaxAbs(g);
            if (gInf <= gradTol)
            {
                return new OptimizationResult(x, f, iter, evals, true, "Gradient tolerance reached.");
            }

            // L-BFGS two-loop recursion
            Array.Copy(g, q, n);
            int count = Math.Min(histCount, historySize);
            for (int k = 0; k < count; k++)
            {
                int idx = (histHead - 1 - k + historySize) % historySize;
                double a = rhoHist[idx] * SimdOps.DotProduct(sHist[idx], q);
                alphaHist[k] = a;
                SimdOps.Axpy(-a, yHist[idx], q);
            }

            for (int i = 0; i < n; i++) dir[i] = gamma * q[i];

            for (int k = count - 1; k >= 0; k--)
            {
                int idx = (histHead - 1 - k + historySize) % historySize;
                double b = rhoHist[idx] * SimdOps.DotProduct(yHist[idx], dir);
                SimdOps.Axpy(alphaHist[k] - b, sHist[idx], dir);
            }

            // Search direction p = -dir
            for (int i = 0; i < n; i++) dir[i] = -dir[i];

            double dg = SimdOps.DotProduct(dir, g);
            if (dg >= 0.0 || double.IsNaN(dg))
            {
                // Fallback to steepest descent
                for (int i = 0; i < n; i++) dir[i] = -g[i];
                dg = -SimdOps.DotProduct(g, g);
                histCount = 0;
                gamma = 1.0;
            }

            // Armijo + curvature (weak/strong Wolfe) line search
            double step = iter == 0 && histCount == 0 ? Math.Min(1.0, 1.0 / Math.Max(1.0, gInf)) : 1.0;
            if (!WolfeLineSearch(func, gradient, x, f, dg, dir, xNext, gNext, ref step, out double fNext, ref evals))
            {
                // If line search stalls near minimum, return current best
                bool ok = MaxAbs(g) <= gradTol * 100.0;
                return new OptimizationResult(x, f, iter, evals, ok, ok ? "Converged (line search step limit)." : "Line search failed to find descent step.");
            }

            double[] sSlot = sHist[histHead];
            double[] ySlot = yHist[histHead];
            for (int i = 0; i < n; i++)
            {
                sSlot[i] = xNext[i] - x[i];
                ySlot[i] = gNext[i] - g[i];
            }

            double sy = SimdOps.DotProduct(sSlot, ySlot);
            double yy = SimdOps.DotProduct(ySlot, ySlot);
            if (sy > 1e-12 * Math.Sqrt(SimdOps.DotProduct(sSlot, sSlot) * yy))
            {
                rhoHist[histHead] = 1.0 / sy;
                gamma = sy / yy;
                histHead = (histHead + 1) % historySize;
                if (histCount < historySize) histCount++;
            }

            Array.Copy(xNext, x, n);
            Array.Copy(gNext, g, n);
            f = fNext;
        }

        return new OptimizationResult(x, f, maxIterations, evals, MaxAbs(g) <= gradTol, "Maximum iterations reached.");
    }

    private static bool WolfeLineSearch(
        Func<ReadOnlySpan<double>, double> func,
        Action<ReadOnlySpan<double>, Span<double>>? gradient,
        double[] x,
        double f0,
        double dg0,
        double[] dir,
        double[] xNext,
        double[] gNext,
        ref double alpha,
        out double fNext,
        ref int evals)
    {
        const double c1 = 1e-4;
        const double c2 = 0.9;
        int n = x.Length;

        double lo = 0.0;
        double hi = double.PositiveInfinity;
        fNext = f0;

        for (int ls = 0; ls < 30; ls++)
        {
            for (int i = 0; i < n; i++) xNext[i] = x[i] + alpha * dir[i];
            fNext = func(xNext);
            evals++;

            if (double.IsNaN(fNext) || double.IsInfinity(fNext) || fNext > f0 + c1 * alpha * dg0)
            {
                hi = alpha;
                alpha = 0.5 * (lo + hi);
                continue;
            }

            EvaluateGradient(func, gradient, xNext, gNext, ref evals);
            double dgNext = SimdOps.DotProduct(dir, gNext);
            if (dgNext >= c2 * dg0)
            {
                return true;
            }

            lo = alpha;
            alpha = double.IsPositiveInfinity(hi) ? alpha * 2.0 : 0.5 * (lo + hi);
        }

        // Accept Armijo-satisfying point if curvature check was tight
        EvaluateGradient(func, gradient, xNext, gNext, ref evals);
        return fNext < f0;
    }

    private static void EvaluateGradient(
        Func<ReadOnlySpan<double>, double> func,
        Action<ReadOnlySpan<double>, Span<double>>? gradient,
        double[] x,
        double[] g,
        ref int evals)
    {
        if (gradient is not null)
        {
            gradient(x, g);
            return;
        }

        int n = x.Length;
        for (int i = 0; i < n; i++)
        {
            double orig = x[i];
            double h = 1e-6 * Math.Max(1.0, Math.Abs(orig));
            x[i] = orig + h;
            double fp = func(x);
            x[i] = orig - h;
            double fm = func(x);
            x[i] = orig;
            g[i] = (fp - fm) / (2.0 * h);
            evals += 2;
        }
    }

    private static double MaxAbs(ReadOnlySpan<double> v)
    {
        double m = 0.0;
        for (int i = 0; i < v.Length; i++) m = Math.Max(m, Math.Abs(v[i]));
        return m;
    }
}
