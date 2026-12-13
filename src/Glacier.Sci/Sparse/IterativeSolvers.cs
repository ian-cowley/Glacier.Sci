using System.Buffers;
using Glacier.Sci.Internal;

namespace Glacier.Sci.Sparse;

/// <summary>
/// Status returned by zero-allocation span-based iterative sparse linear solvers.
/// </summary>
public readonly record struct IterativeSolveStatus(int Iterations, double ResidualNorm, bool Converged);

/// <summary>
/// Result returned by array-allocating iterative sparse linear solver overloads.
/// </summary>
public sealed record LinearSolverResult(double[] Solution, int Iterations, double ResidualNorm, bool Converged);

/// <summary>
/// Iterative Krylov subspace linear solvers (Conjugate Gradient and BiCGSTAB) with optional Jacobi preconditioning.
/// </summary>
public static class IterativeSolvers
{
    /// <summary>
    /// Solves symmetric positive-definite system A * x = b using Jacobi-preconditioned Conjugate Gradient.
    /// Operates in-place on <paramref name="x"/> (initial guess on entry, solution on exit) using ArrayPool (0 B steady-state).
    /// </summary>
    public static IterativeSolveStatus ConjugateGradient(
        CsrMatrix a,
        ReadOnlySpan<double> b,
        Span<double> x,
        double tolerance = 1e-10,
        int maxIterations = 0,
        bool useJacobiPreconditioner = true)
    {
        ArgumentNullException.ThrowIfNull(a);
        if (a.Rows != a.Cols) throw new ArgumentException("Matrix must be square.", nameof(a));
        int n = a.Rows;
        if (b.Length != n || x.Length < n) throw new ArgumentException("Vector lengths must match matrix dimension.");
        if (n == 0) return new IterativeSolveStatus(0, 0.0, true);

        int maxIter = maxIterations > 0 ? maxIterations : Math.Max(n * 2, 1000);
        double bNorm = Math.Sqrt(SimdOps.DotProduct(b, b));
        double absTol = tolerance * Math.Max(1.0, bNorm);

        // Rent 5 vectors of size n: r, z, p, ap, invDiag
        double[] pool = ArrayPool<double>.Shared.Rent(n * 5);
        try
        {
            Span<double> r = pool.AsSpan(0, n);
            Span<double> z = pool.AsSpan(n, n);
            Span<double> p = pool.AsSpan(2 * n, n);
            Span<double> ap = pool.AsSpan(3 * n, n);
            Span<double> invDiag = pool.AsSpan(4 * n, n);

            if (useJacobiPreconditioner)
            {
                a.ExtractDiagonal(invDiag);
                for (int i = 0; i < n; i++)
                {
                    invDiag[i] = Math.Abs(invDiag[i]) > 1e-30 ? 1.0 / invDiag[i] : 1.0;
                }
            }
            else
            {
                invDiag.Fill(1.0);
            }

            // r = b - A*x
            a.Multiply(x.Slice(0, n), ap);
            for (int i = 0; i < n; i++) r[i] = b[i] - ap[i];

            double rNorm = Math.Sqrt(SimdOps.DotProduct(r, r));
            if (rNorm <= absTol)
            {
                return new IterativeSolveStatus(0, rNorm, true);
            }

            SimdOps.Multiply(invDiag, r, z);
            z.CopyTo(p);
            double rzOld = SimdOps.DotProduct(r, z);

            for (int iter = 1; iter <= maxIter; iter++)
            {
                a.Multiply(p, ap);
                double pAp = SimdOps.DotProduct(p, ap);
                if (pAp <= 0.0 || double.IsNaN(pAp))
                {
                    return new IterativeSolveStatus(iter - 1, rNorm, false);
                }

                double alpha = rzOld / pAp;
                SimdOps.Axpy(alpha, p, x.Slice(0, n));
                SimdOps.Axpy(-alpha, ap, r);

                rNorm = Math.Sqrt(SimdOps.DotProduct(r, r));
                if (rNorm <= absTol)
                {
                    return new IterativeSolveStatus(iter, rNorm, true);
                }

                SimdOps.Multiply(invDiag, r, z);
                double rzNew = SimdOps.DotProduct(r, z);
                double beta = rzNew / rzOld;
                for (int i = 0; i < n; i++)
                {
                    p[i] = z[i] + beta * p[i];
                }
                rzOld = rzNew;
            }

            return new IterativeSolveStatus(maxIter, rNorm, rNorm <= absTol);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(pool);
        }
    }

    public static LinearSolverResult ConjugateGradient(
        CsrMatrix a,
        ReadOnlySpan<double> b,
        double tolerance = 1e-10,
        int maxIterations = 0,
        bool useJacobiPreconditioner = true)
    {
        double[] x = new double[a.Cols];
        var status = ConjugateGradient(a, b, x, tolerance, maxIterations, useJacobiPreconditioner);
        return new LinearSolverResult(x, status.Iterations, status.ResidualNorm, status.Converged);
    }

    /// <summary>
    /// Solves general (possibly non-symmetric) sparse system A * x = b using Jacobi-preconditioned BiCGSTAB.
    /// Uses ArrayPool (0 B steady-state allocation).
    /// </summary>
    public static IterativeSolveStatus BiCgStab(
        CsrMatrix a,
        ReadOnlySpan<double> b,
        Span<double> x,
        double tolerance = 1e-10,
        int maxIterations = 0,
        bool useJacobiPreconditioner = true)
    {
        ArgumentNullException.ThrowIfNull(a);
        if (a.Rows != a.Cols) throw new ArgumentException("Matrix must be square.", nameof(a));
        int n = a.Rows;
        if (b.Length != n || x.Length < n) throw new ArgumentException("Vector lengths must match matrix dimension.");
        if (n == 0) return new IterativeSolveStatus(0, 0.0, true);

        int maxIter = maxIterations > 0 ? maxIterations : Math.Max(n * 2, 1000);
        double bNorm = Math.Sqrt(SimdOps.DotProduct(b, b));
        double absTol = tolerance * Math.Max(1.0, bNorm);

        // 9 vectors: r, rHat, p, v, s, t, y, z, invDiag
        double[] pool = ArrayPool<double>.Shared.Rent(n * 9);
        try
        {
            Span<double> r = pool.AsSpan(0, n);
            Span<double> rHat = pool.AsSpan(n, n);
            Span<double> p = pool.AsSpan(2 * n, n);
            Span<double> v = pool.AsSpan(3 * n, n);
            Span<double> s = pool.AsSpan(4 * n, n);
            Span<double> t = pool.AsSpan(5 * n, n);
            Span<double> y = pool.AsSpan(6 * n, n);
            Span<double> z = pool.AsSpan(7 * n, n);
            Span<double> invDiag = pool.AsSpan(8 * n, n);

            if (useJacobiPreconditioner)
            {
                a.ExtractDiagonal(invDiag);
                for (int i = 0; i < n; i++)
                {
                    invDiag[i] = Math.Abs(invDiag[i]) > 1e-30 ? 1.0 / invDiag[i] : 1.0;
                }
            }
            else
            {
                invDiag.Fill(1.0);
            }

            a.Multiply(x.Slice(0, n), v);
            for (int i = 0; i < n; i++) r[i] = b[i] - v[i];
            r.CopyTo(rHat);

            double rNorm = Math.Sqrt(SimdOps.DotProduct(r, r));
            if (rNorm <= absTol)
            {
                return new IterativeSolveStatus(0, rNorm, true);
            }

            p.Clear();
            v.Clear();
            double rhoOld = 1.0, alpha = 1.0, omega = 1.0;

            for (int iter = 1; iter <= maxIter; iter++)
            {
                double rhoNew = SimdOps.DotProduct(rHat, r);
                if (Math.Abs(rhoNew) < 1e-30 || double.IsNaN(rhoNew))
                {
                    return new IterativeSolveStatus(iter - 1, rNorm, false);
                }

                double beta = (rhoNew / rhoOld) * (alpha / omega);
                for (int i = 0; i < n; i++)
                {
                    p[i] = r[i] + beta * (p[i] - omega * v[i]);
                }

                SimdOps.Multiply(invDiag, p, y);
                a.Multiply(y, v);

                double rHatV = SimdOps.DotProduct(rHat, v);
                if (Math.Abs(rHatV) < 1e-30 || double.IsNaN(rHatV))
                {
                    return new IterativeSolveStatus(iter - 1, rNorm, false);
                }

                alpha = rhoNew / rHatV;
                for (int i = 0; i < n; i++)
                {
                    s[i] = r[i] - alpha * v[i];
                }

                double sNorm = Math.Sqrt(SimdOps.DotProduct(s, s));
                if (sNorm <= absTol)
                {
                    SimdOps.Axpy(alpha, y, x.Slice(0, n));
                    return new IterativeSolveStatus(iter, sNorm, true);
                }

                SimdOps.Multiply(invDiag, s, z);
                a.Multiply(z, t);

                double tt = SimdOps.DotProduct(t, t);
                double ts = SimdOps.DotProduct(t, s);
                omega = tt > 0.0 ? ts / tt : 0.0;
                if (Math.Abs(omega) < 1e-30)
                {
                    SimdOps.Axpy(alpha, y, x.Slice(0, n));
                    return new IterativeSolveStatus(iter, sNorm, sNorm <= absTol);
                }

                for (int i = 0; i < n; i++)
                {
                    x[i] += alpha * y[i] + omega * z[i];
                    r[i] = s[i] - omega * t[i];
                }

                rNorm = Math.Sqrt(SimdOps.DotProduct(r, r));
                if (rNorm <= absTol)
                {
                    return new IterativeSolveStatus(iter, rNorm, true);
                }

                rhoOld = rhoNew;
            }

            return new IterativeSolveStatus(maxIter, rNorm, rNorm <= absTol);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(pool);
        }
    }

    public static LinearSolverResult BiCgStab(
        CsrMatrix a,
        ReadOnlySpan<double> b,
        double tolerance = 1e-10,
        int maxIterations = 0,
        bool useJacobiPreconditioner = true)
    {
        double[] x = new double[a.Cols];
        var status = BiCgStab(a, b, x, tolerance, maxIterations, useJacobiPreconditioner);
        return new LinearSolverResult(x, status.Iterations, status.ResidualNorm, status.Converged);
    }
}
