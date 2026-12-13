namespace Glacier.Sci.Optimize;

/// <summary>
/// Result of a multivariate optimization or root-finding routine.
/// </summary>
public sealed record OptimizationResult(
    double[] Solution,
    double FunctionValue,
    int Iterations,
    int FunctionEvaluations,
    bool Converged,
    string Message);

/// <summary>
/// Result of a 1D scalar minimization or root-finding routine.
/// </summary>
public readonly record struct ScalarOptimizationResult(
    double Point,
    double FunctionValue,
    int Iterations,
    int FunctionEvaluations,
    bool Converged);

/// <summary>
/// Result of nonlinear least squares curve fitting.
/// </summary>
public sealed record LeastSquaresResult(
    double[] Solution,
    double Cost,
    double[] Residuals,
    int Iterations,
    int FunctionEvaluations,
    bool Converged,
    string Message);

internal static class DenseLinearSolver
{
    /// <summary>
    /// Solves A * x = b in-place using Gaussian elimination with partial pivoting.
    /// Matrix A is row-major (n x n) and overwritten; b is overwritten with x.
    /// </summary>
    public static bool Solve(Span<double> a, Span<double> b, int n)
    {
        for (int col = 0; col < n; col++)
        {
            int pivotRow = col;
            double maxVal = Math.Abs(a[col * n + col]);
            for (int r = col + 1; r < n; r++)
            {
                double v = Math.Abs(a[r * n + col]);
                if (v > maxVal)
                {
                    maxVal = v;
                    pivotRow = r;
                }
            }

            if (maxVal < 1e-18 || double.IsNaN(maxVal))
            {
                return false;
            }

            if (pivotRow != col)
            {
                for (int c = col; c < n; c++)
                {
                    (a[col * n + c], a[pivotRow * n + c]) = (a[pivotRow * n + c], a[col * n + c]);
                }
                (b[col], b[pivotRow]) = (b[pivotRow], b[col]);
            }

            double diag = a[col * n + col];
            for (int r = col + 1; r < n; r++)
            {
                double factor = a[r * n + col] / diag;
                if (factor == 0.0) continue;
                a[r * n + col] = 0.0;
                for (int c = col + 1; c < n; c++)
                {
                    a[r * n + c] -= factor * a[col * n + c];
                }
                b[r] -= factor * b[col];
            }
        }

        for (int r = n - 1; r >= 0; r--)
        {
            double sum = b[r];
            for (int c = r + 1; c < n; c++)
            {
                sum -= a[r * n + c] * b[c];
            }
            b[r] = sum / a[r * n + r];
        }

        return true;
    }
}
