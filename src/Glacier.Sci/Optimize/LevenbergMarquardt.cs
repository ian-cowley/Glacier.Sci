using Glacier.Sci.Internal;

namespace Glacier.Sci.Optimize;

/// <summary>
/// Levenberg-Marquardt nonlinear least squares curve-fitting solver minimizing 0.5 * ||r(x)||^2.
/// </summary>
public static class LevenbergMarquardt
{
    public static LeastSquaresResult Minimize(
        Action<ReadOnlySpan<double>, Span<double>> residuals,
        int residualCount,
        ReadOnlySpan<double> initialGuess,
        Action<ReadOnlySpan<double>, Span<double>>? jacobian = null,
        double tolerance = 1e-10,
        int maxIterations = 500)
    {
        ArgumentNullException.ThrowIfNull(residuals);
        int n = initialGuess.Length;
        int m = residualCount;
        if (n == 0) throw new ArgumentException("Initial guess must not be empty.", nameof(initialGuess));
        if (m < n) throw new ArgumentException("Residual count must be >= parameter count.", nameof(residualCount));

        double[] x = initialGuess.ToArray();
        double[] r = new double[m];
        double[] rTrial = new double[m];
        double[] rPlus = new double[m];
        double[] xTrial = new double[n];
        double[] jac = new double[m * n];
        double[] jtj = new double[n * n];
        double[] mat = new double[n * n];
        double[] grad = new double[n];
        double[] step = new double[n];

        int evals = 0;
        residuals(x, r);
        evals++;
        double cost = 0.5 * SimdOps.DotProduct(r, r);

        double lambda = 1e-3;
        double nu = 2.0;

        for (int iter = 0; iter < maxIterations; iter++)
        {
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
                    residuals(x, rPlus);
                    evals++;
                    x[j] = orig;
                    for (int i = 0; i < m; i++)
                    {
                        jac[i * n + j] = (rPlus[i] - r[i]) / h;
                    }
                }
            }

            // Compute J^T * J and g = J^T * r
            Array.Clear(jtj);
            Array.Clear(grad);
            for (int i = 0; i < m; i++)
            {
                int rowOff = i * n;
                double ri = r[i];
                for (int j = 0; j < n; j++)
                {
                    double jij = jac[rowOff + j];
                    grad[j] += jij * ri;
                    for (int k = j; k < n; k++)
                    {
                        jtj[j * n + k] += jij * jac[rowOff + k];
                    }
                }
            }
            for (int j = 0; j < n; j++)
            {
                for (int k = 0; k < j; k++)
                {
                    jtj[j * n + k] = jtj[k * n + j];
                }
            }

            double gInf = 0.0;
            for (int j = 0; j < n; j++) gInf = Math.Max(gInf, Math.Abs(grad[j]));
            if (gInf <= tolerance)
            {
                return new LeastSquaresResult(x, cost, r, iter, evals, true, "Gradient tolerance reached.");
            }

            if (iter == 0)
            {
                double maxDiag = 1.0;
                for (int j = 0; j < n; j++) maxDiag = Math.Max(maxDiag, jtj[j * n + j]);
                lambda = 1e-3 * maxDiag;
            }

            bool accepted = false;
            for (int inner = 0; inner < 15; inner++)
            {
                Array.Copy(jtj, mat, n * n);
                for (int j = 0; j < n; j++)
                {
                    double diag = Math.Max(jtj[j * n + j], 1e-8);
                    mat[j * n + j] += lambda * diag;
                    step[j] = -grad[j];
                }

                if (!DenseLinearSolver.Solve(mat, step, n))
                {
                    lambda *= nu;
                    nu *= 2.0;
                    continue;
                }

                double stepNorm = Math.Sqrt(SimdOps.DotProduct(step, step));
                double xNorm = Math.Sqrt(SimdOps.DotProduct(x, x));
                if (stepNorm <= tolerance * (xNorm + tolerance))
                {
                    return new LeastSquaresResult(x, cost, r, iter, evals, true, "Step tolerance reached.");
                }

                for (int j = 0; j < n; j++) xTrial[j] = x[j] + step[j];
                residuals(xTrial, rTrial);
                evals++;
                double trialCost = 0.5 * SimdOps.DotProduct(rTrial, rTrial);

                // Predicted reduction = -0.5 * step^T * (g - lambda*diag*step)
                double predRed = 0.0;
                for (int j = 0; j < n; j++)
                {
                    double diag = Math.Max(jtj[j * n + j], 1e-8);
                    predRed += step[j] * (lambda * diag * step[j] - grad[j]);
                }
                predRed *= 0.5;

                double actualRed = cost - trialCost;
                double rho = predRed > 0.0 ? actualRed / predRed : -1.0;

                if (rho > 0.0)
                {
                    Array.Copy(xTrial, x, n);
                    Array.Copy(rTrial, r, m);
                    double prevCost = cost;
                    cost = trialCost;
                    lambda *= Math.Max(1.0 / 3.0, 1.0 - Math.Pow(2.0 * rho - 1.0, 3));
                    nu = 2.0;
                    accepted = true;

                    if (Math.Abs(prevCost - cost) <= tolerance * (1.0 + cost) && stepNorm <= Math.Sqrt(tolerance))
                    {
                        return new LeastSquaresResult(x, cost, r, iter + 1, evals, true, "Cost change tolerance reached.");
                    }
                    break;
                }

                lambda *= nu;
                nu *= 2.0;
            }

            if (!accepted && lambda > 1e16)
            {
                return new LeastSquaresResult(x, cost, r, iter + 1, evals, cost <= tolerance, "Damping factor exceeded limit.");
            }
        }

        return new LeastSquaresResult(x, cost, r, maxIterations, evals, false, "Maximum iterations reached.");
    }
}
