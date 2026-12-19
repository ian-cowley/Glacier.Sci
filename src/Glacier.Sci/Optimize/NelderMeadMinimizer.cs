namespace Glacier.Sci.Optimize;

/// <summary>
/// Derivative-free Nelder-Mead downhill simplex minimizer.
/// </summary>
public static class NelderMeadMinimizer
{
    public static OptimizationResult Minimize(
        Func<ReadOnlySpan<double>, double> func,
        ReadOnlySpan<double> initialGuess,
        double initialStep = 0.05,
        double xTol = 1e-8,
        double fTol = 1e-8,
        int maxIterations = 2000)
    {
        ArgumentNullException.ThrowIfNull(func);
        int n = initialGuess.Length;
        if (n == 0) throw new ArgumentException("Initial guess must not be empty.", nameof(initialGuess));

        // Adaptive Gao & Han (2012) coefficients (with standard 0.5 shrink floor for 1D so simplex does not collapse)
        double alpha = 1.0;
        double gamma = 1.0 + 2.0 / n;
        double rho = 0.75 - 1.0 / (2.0 * n);
        double sigma = n == 1 ? 0.5 : 1.0 - 1.0 / n;

        static double Sanitize(double v) => double.IsNaN(v) ? double.PositiveInfinity : v;

        int m = n + 1;
        double[][] simplex = new double[m][];
        double[] fVals = new double[m];
        int evals = 0;

        simplex[0] = initialGuess.ToArray();
        fVals[0] = Sanitize(func(simplex[0]));
        evals++;

        for (int i = 0; i < n; i++)
        {
            double[] v = initialGuess.ToArray();
            v[i] = v[i] != 0.0 ? v[i] * (1.0 + initialStep) : initialStep * 0.05;
            simplex[i + 1] = v;
            fVals[i + 1] = Sanitize(func(v));
            evals++;
        }

        double[] centroid = new double[n];
        double[] xr = new double[n];
        double[] xe = new double[n];
        double[] xc = new double[n];

        for (int iter = 0; iter < maxIterations; iter++)
        {
            Array.Sort(fVals, simplex);

            double fSpread = Math.Abs(fVals[n] - fVals[0]);
            double maxXDiff = 0.0;
            for (int i = 1; i < m; i++)
            {
                for (int j = 0; j < n; j++)
                {
                    maxXDiff = Math.Max(maxXDiff, Math.Abs(simplex[i][j] - simplex[0][j]));
                }
            }

            if (!double.IsFinite(fVals[0]))
            {
                return new OptimizationResult(simplex[0], double.NaN, iter, evals, false, "Objective returned non-finite value at all simplex vertices.");
            }

            if (fSpread <= fTol && maxXDiff <= xTol)
            {
                return new OptimizationResult(simplex[0], fVals[0], iter, evals, true, "Simplex converged.");
            }

            // Centroid of best n vertices
            Array.Clear(centroid);
            for (int i = 0; i < n; i++)
            {
                for (int j = 0; j < n; j++)
                {
                    centroid[j] += simplex[i][j];
                }
            }
            for (int j = 0; j < n; j++) centroid[j] /= n;

            // Reflection
            for (int j = 0; j < n; j++) xr[j] = centroid[j] + alpha * (centroid[j] - simplex[n][j]);
            double fr = Sanitize(func(xr));
            evals++;

            if (fr >= fVals[0] && fr < fVals[n - 1])
            {
                Array.Copy(xr, simplex[n], n);
                fVals[n] = fr;
                continue;
            }

            // Expansion
            if (fr < fVals[0])
            {
                for (int j = 0; j < n; j++) xe[j] = centroid[j] + gamma * (xr[j] - centroid[j]);
                double fe = Sanitize(func(xe));
                evals++;
                if (fe < fr)
                {
                    Array.Copy(xe, simplex[n], n);
                    fVals[n] = fe;
                }
                else
                {
                    Array.Copy(xr, simplex[n], n);
                    fVals[n] = fr;
                }
                continue;
            }

            // Contraction
            if (fr < fVals[n])
            {
                // Outside contraction
                for (int j = 0; j < n; j++) xc[j] = centroid[j] + rho * (xr[j] - centroid[j]);
                double fc = Sanitize(func(xc));
                evals++;
                if (fc <= fr)
                {
                    Array.Copy(xc, simplex[n], n);
                    fVals[n] = fc;
                    continue;
                }
            }
            else
            {
                // Inside contraction
                for (int j = 0; j < n; j++) xc[j] = centroid[j] - rho * (centroid[j] - simplex[n][j]);
                double fc = Sanitize(func(xc));
                evals++;
                if (fc < fVals[n])
                {
                    Array.Copy(xc, simplex[n], n);
                    fVals[n] = fc;
                    continue;
                }
            }

            // Shrink toward best vertex
            for (int i = 1; i < m; i++)
            {
                for (int j = 0; j < n; j++)
                {
                    simplex[i][j] = simplex[0][j] + sigma * (simplex[i][j] - simplex[0][j]);
                }
                fVals[i] = Sanitize(func(simplex[i]));
                evals++;
            }
        }

        Array.Sort(fVals, simplex);
        return new OptimizationResult(simplex[0], fVals[0], maxIterations, evals, false, "Maximum iterations reached.");
    }
}
