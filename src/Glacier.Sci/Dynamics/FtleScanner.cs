using System.Buffers;

namespace Glacier.Sci.Dynamics;

/// <summary>
/// Two-dimensional Finite-Time Lyapunov Exponent (FTLE) sensitivity field stored in row-major order.
/// </summary>
public sealed class FtleField2D
{
    public double[] Values { get; }
    public int Width { get; }
    public int Height { get; }
    public double XMin { get; }
    public double XMax { get; }
    public double YMin { get; }
    public double YMax { get; }

    public FtleField2D(double[] values, int width, int height, double xMin, double xMax, double yMin, double yMax)
    {
        ArgumentNullException.ThrowIfNull(values);
        if (width < 1 || height < 1) throw new ArgumentOutOfRangeException(nameof(width), "Grid dimensions must be >= 1.");
        if (values.Length != width * height) throw new ArgumentException("Values length must equal width * height.", nameof(values));

        Values = values;
        Width = width;
        Height = height;
        XMin = xMin;
        XMax = xMax;
        YMin = yMin;
        YMax = yMax;
    }

    public double this[int row, int col] => Values[row * Width + col];

    /// <summary>
    /// Returns the fraction of finite grid points whose FTLE exceeds <paramref name="threshold"/>.
    /// </summary>
    public double FractionAbove(double threshold)
    {
        int finite = 0;
        int above = 0;
        for (int i = 0; i < Values.Length; i++)
        {
            double v = Values[i];
            if (double.IsFinite(v))
            {
                finite++;
                if (v > threshold) above++;
            }
        }
        return finite > 0 ? (double)above / finite : double.NaN;
    }

    /// <summary>
    /// Computes the minimum and maximum finite FTLE values in the field.
    /// </summary>
    public (double Min, double Max) FiniteRange()
    {
        double min = double.PositiveInfinity;
        double max = double.NegativeInfinity;
        for (int i = 0; i < Values.Length; i++)
        {
            double v = Values[i];
            if (!double.IsFinite(v)) continue;
            if (v < min) min = v;
            if (v > max) max = v;
        }
        return finiteCheck(min, max);

        static (double, double) finiteCheck(double lo, double hi)
            => double.IsFinite(lo) && double.IsFinite(hi) ? (lo, hi) : (double.NaN, double.NaN);
    }
}

/// <summary>
/// Finite-Time Lyapunov Exponent (FTLE) sensitivity scanners via the right Cauchy-Green deformation tensor
/// and Benettin maximal Lyapunov exponent estimators for continuous flows and discrete 1D maps.
/// </summary>
public static class FtleScanner
{
    private const double MinEigenvalueFloor = 1e-300;
    private const double MinDerivativeFloor = 1e-300;

    /// <summary>
    /// Computes the FTLE sigma = ln(sqrt(lambda_max(F^T F))) / |T| at <paramref name="x0"/> for an arbitrary
    /// flow map <paramref name="flowMap"/> over horizon <paramref name="integrationTime"/>.
    /// </summary>
    public static double ComputePoint(
        Action<ReadOnlySpan<double>, Span<double>> flowMap,
        ReadOnlySpan<double> x0,
        double integrationTime,
        double epsilon = 1e-6)
    {
        ArgumentNullException.ThrowIfNull(flowMap);
        int dim = x0.Length;
        if (dim == 0) throw new ArgumentException("Initial state must not be empty.", nameof(x0));
        if (integrationTime == 0.0 || !double.IsFinite(integrationTime))
        {
            throw new ArgumentOutOfRangeException(nameof(integrationTime), "Integration time must be finite and non-zero.");
        }
        if (epsilon <= 0.0 || !double.IsFinite(epsilon))
        {
            throw new ArgumentOutOfRangeException(nameof(epsilon), "Perturbation epsilon must be finite and positive.");
        }

        // Layout: xPert[dim], yPlus[dim], yMinus[dim], F[dim*dim], C[dim*dim]
        int totalScratch = dim * 3 + dim * dim * 2;
        double[] pool = ArrayPool<double>.Shared.Rent(totalScratch);
        try
        {
            Span<double> xPert = pool.AsSpan(0, dim);
            Span<double> yPlus = pool.AsSpan(dim, dim);
            Span<double> yMinus = pool.AsSpan(dim * 2, dim);
            Span<double> jacobian = pool.AsSpan(dim * 3, dim * dim);
            Span<double> cauchyGreen = pool.AsSpan(dim * 3 + dim * dim, dim * dim);

            return ComputePointCore(flowMap, x0, integrationTime, epsilon, xPert, yPlus, yMinus, jacobian, cauchyGreen);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(pool);
        }
    }

    /// <summary>
    /// Computes the FTLE at <paramref name="x0"/> for a continuous ODE dy/dt = rhs(t, y) integrated over
    /// [<paramref name="t0"/>, <paramref name="t0"/> + <paramref name="integrationTime"/>] with fixed-step RK4.
    /// </summary>
    public static double ComputePointFromVectorField(
        Action<double, ReadOnlySpan<double>, Span<double>> rhs,
        ReadOnlySpan<double> x0,
        double t0,
        double integrationTime,
        int rk4Steps,
        double epsilon = 1e-6)
    {
        ArgumentNullException.ThrowIfNull(rhs);
        int dim = x0.Length;
        if (dim == 0) throw new ArgumentException("Initial state must not be empty.", nameof(x0));
        if (rk4Steps < 1) throw new ArgumentOutOfRangeException(nameof(rk4Steps), "RK4 step count must be >= 1.");
        if (integrationTime == 0.0 || !double.IsFinite(integrationTime))
        {
            throw new ArgumentOutOfRangeException(nameof(integrationTime), "Integration time must be finite and non-zero.");
        }
        if (epsilon <= 0.0 || !double.IsFinite(epsilon))
        {
            throw new ArgumentOutOfRangeException(nameof(epsilon), "Perturbation epsilon must be finite and positive.");
        }

        double[] rkScratch = ArrayPool<double>.Shared.Rent(dim * 5);
        try
        {
            return ComputePoint((input, output) =>
            {
                IntegrateRk4InPlace(rhs, t0, integrationTime, input, output, rk4Steps, rkScratch.AsSpan(0, dim * 5));
            }, x0, integrationTime, epsilon);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(rkScratch);
        }
    }

    /// <summary>
    /// Scans a uniform 2D grid of initial conditions under <paramref name="flowMap"/> and returns the FTLE field.
    /// </summary>
    public static FtleField2D ScanGrid2D(
        Action<ReadOnlySpan<double>, Span<double>> flowMap,
        double xMin,
        double xMax,
        int nx,
        double yMin,
        double yMax,
        int ny,
        double integrationTime,
        double epsilon = 1e-6)
    {
        ArgumentNullException.ThrowIfNull(flowMap);
        if (nx < 1 || ny < 1) throw new ArgumentOutOfRangeException(nameof(nx), "Grid resolution must be >= 1.");
        if (!double.IsFinite(xMin) || !double.IsFinite(xMax) || !double.IsFinite(yMin) || !double.IsFinite(yMax))
        {
            throw new ArgumentOutOfRangeException(nameof(xMin), "Grid bounds must be finite.");
        }
        if (integrationTime == 0.0 || !double.IsFinite(integrationTime))
        {
            throw new ArgumentOutOfRangeException(nameof(integrationTime), "Integration time must be finite and non-zero.");
        }
        if (epsilon <= 0.0 || !double.IsFinite(epsilon))
        {
            throw new ArgumentOutOfRangeException(nameof(epsilon), "Perturbation epsilon must be finite and positive.");
        }

        double[] values = new double[nx * ny];
        Span<double> x0 = stackalloc double[2];
        Span<double> xPert = stackalloc double[2];
        Span<double> yPlus = stackalloc double[2];
        Span<double> yMinus = stackalloc double[2];
        Span<double> jacobian = stackalloc double[4];
        Span<double> cauchyGreen = stackalloc double[4];

        double dx = nx > 1 ? (xMax - xMin) / (nx - 1) : 0.0;
        double dy = ny > 1 ? (yMax - yMin) / (ny - 1) : 0.0;

        for (int row = 0; row < ny; row++)
        {
            x0[1] = yMin + row * dy;
            int offset = row * nx;
            for (int col = 0; col < nx; col++)
            {
                x0[0] = xMin + col * dx;
                values[offset + col] = ComputePointCore(flowMap, x0, integrationTime, epsilon, xPert, yPlus, yMinus, jacobian, cauchyGreen);
            }
        }

        return new FtleField2D(values, nx, ny, xMin, xMax, yMin, yMax);
    }

    /// <summary>
    /// Scans a uniform 2D grid of initial conditions under a continuous ODE dy/dt = rhs(t, y) integrated with RK4.
    /// </summary>
    public static FtleField2D ScanGrid2DFromVectorField(
        Action<double, ReadOnlySpan<double>, Span<double>> rhs,
        double xMin,
        double xMax,
        int nx,
        double yMin,
        double yMax,
        int ny,
        double t0,
        double integrationTime,
        int rk4Steps,
        double epsilon = 1e-6)
    {
        ArgumentNullException.ThrowIfNull(rhs);
        if (rk4Steps < 1) throw new ArgumentOutOfRangeException(nameof(rk4Steps), "RK4 step count must be >= 1.");

        double[] rkScratch = ArrayPool<double>.Shared.Rent(10); // 2 * 5
        try
        {
            return ScanGrid2D(
                (input, output) => IntegrateRk4InPlace(rhs, t0, integrationTime, input, output, rk4Steps, rkScratch.AsSpan(0, 10)),
                xMin, xMax, nx, yMin, yMax, ny, integrationTime, epsilon);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(rkScratch);
        }
    }

    /// <summary>
    /// Estimates the maximal Lyapunov exponent of a continuous ODE dy/dt = rhs(t, y) using Benettin's
    /// periodic renormalization algorithm over fixed-step RK4 trajectories.
    /// </summary>
    public static double MaximalLyapunovExponent(
        Action<double, ReadOnlySpan<double>, Span<double>> rhs,
        ReadOnlySpan<double> x0,
        double t0 = 0.0,
        double renormalizeInterval = 0.1,
        int rk4StepsPerInterval = 10,
        int burnInIntervals = 50,
        int measuredIntervals = 500,
        double epsilon = 1e-7)
    {
        ArgumentNullException.ThrowIfNull(rhs);
        int dim = x0.Length;
        if (dim == 0) throw new ArgumentException("Initial state must not be empty.", nameof(x0));
        if (renormalizeInterval <= 0.0 || !double.IsFinite(renormalizeInterval))
        {
            throw new ArgumentOutOfRangeException(nameof(renormalizeInterval), "Renormalization interval must be finite and positive.");
        }
        if (rk4StepsPerInterval < 1) throw new ArgumentOutOfRangeException(nameof(rk4StepsPerInterval));
        if (burnInIntervals < 0) throw new ArgumentOutOfRangeException(nameof(burnInIntervals));
        if (measuredIntervals < 1) throw new ArgumentOutOfRangeException(nameof(measuredIntervals));
        if (epsilon <= 0.0 || !double.IsFinite(epsilon)) throw new ArgumentOutOfRangeException(nameof(epsilon));

        // Layout: baseState, pertState, nextBase, nextPert, rkScratch(5*dim)
        double[] pool = ArrayPool<double>.Shared.Rent(dim * 9);
        try
        {
            Span<double> x = pool.AsSpan(0, dim);
            Span<double> xp = pool.AsSpan(dim, dim);
            Span<double> xNext = pool.AsSpan(dim * 2, dim);
            Span<double> xpNext = pool.AsSpan(dim * 3, dim);
            Span<double> rkScratch = pool.AsSpan(dim * 4, dim * 5);

            x0.CopyTo(x);
            x0.CopyTo(xp);
            xp[0] += epsilon;

            double t = t0;
            for (int k = 0; k < burnInIntervals; k++)
            {
                IntegrateRk4InPlace(rhs, t, renormalizeInterval, x, xNext, rk4StepsPerInterval, rkScratch);
                xNext.CopyTo(x);
                t += renormalizeInterval;
                if (!AllFinite(x)) return double.NaN;
            }

            // Initialize tangent perturbation on attractor along unit e0
            x.CopyTo(xp);
            xp[0] += epsilon;

            double lyapSum = 0.0;
            for (int k = 0; k < measuredIntervals; k++)
            {
                IntegrateRk4InPlace(rhs, t, renormalizeInterval, x, xNext, rk4StepsPerInterval, rkScratch);
                IntegrateRk4InPlace(rhs, t, renormalizeInterval, xp, xpNext, rk4StepsPerInterval, rkScratch);
                t += renormalizeInterval;

                double norm2 = 0.0;
                for (int i = 0; i < dim; i++)
                {
                    double d = xpNext[i] - xNext[i];
                    if (!double.IsFinite(xNext[i]) || !double.IsFinite(d)) return double.NaN;
                    norm2 += d * d;
                }

                double dist = Math.Sqrt(norm2);
                if (dist <= 0.0)
                {
                    return double.NegativeInfinity;
                }

                lyapSum += Math.Log(dist / epsilon);

                double scale = epsilon / dist;
                for (int i = 0; i < dim; i++)
                {
                    double diff = xpNext[i] - xNext[i];
                    x[i] = xNext[i];
                    xp[i] = xNext[i] + scale * diff;
                }
            }

            return lyapSum / (measuredIntervals * renormalizeInterval);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(pool);
        }
    }

    /// <summary>
    /// Computes the Lyapunov exponent lambda = mean(ln |f'(x_k)|) for a 1D discrete map orbit.
    /// </summary>
    public static double ComputeScalarMapLyapunov(Func<double, double> derivative, ReadOnlySpan<double> orbit)
    {
        ArgumentNullException.ThrowIfNull(derivative);
        if (orbit.IsEmpty) throw new ArgumentException("Orbit must not be empty.", nameof(orbit));

        double sum = 0.0;
        for (int i = 0; i < orbit.Length; i++)
        {
            double d = Math.Abs(derivative(orbit[i]));
            if (!double.IsFinite(d)) return double.NaN;
            sum += Math.Log(Math.Max(d, MinDerivativeFloor));
        }
        return sum / orbit.Length;
    }

    private static double ComputePointCore(
        Action<ReadOnlySpan<double>, Span<double>> flowMap,
        ReadOnlySpan<double> x0,
        double integrationTime,
        double epsilon,
        Span<double> xPert,
        Span<double> yPlus,
        Span<double> yMinus,
        Span<double> jacobian,
        Span<double> cauchyGreen)
    {
        int dim = x0.Length;
        double invTwoEps = 0.5 / epsilon;

        for (int j = 0; j < dim; j++)
        {
            x0.CopyTo(xPert);
            xPert[j] = x0[j] + epsilon;
            flowMap(xPert, yPlus);

            xPert[j] = x0[j] - epsilon;
            flowMap(xPert, yMinus);

            for (int i = 0; i < dim; i++)
            {
                double diff = (yPlus[i] - yMinus[i]) * invTwoEps;
                if (!double.IsFinite(diff))
                {
                    return double.NaN;
                }
                jacobian[i * dim + j] = diff;
            }
        }

        // Right Cauchy-Green deformation tensor C = F^T * F
        for (int r = 0; r < dim; r++)
        {
            for (int c = r; c < dim; c++)
            {
                double dot = 0.0;
                for (int i = 0; i < dim; i++)
                {
                    dot += jacobian[i * dim + r] * jacobian[i * dim + c];
                }
                cauchyGreen[r * dim + c] = dot;
                cauchyGreen[c * dim + r] = dot;
            }
        }

        double maxEigenvalue = LargestSymmetricEigenvalue(cauchyGreen, dim);
        if (!double.IsFinite(maxEigenvalue))
        {
            return double.NaN;
        }

        double clamped = Math.Max(maxEigenvalue, MinEigenvalueFloor);
        return 0.5 * Math.Log(clamped) / Math.Abs(integrationTime);
    }

    internal static double LargestSymmetricEigenvalue(Span<double> matrix, int dim)
    {
        if (dim == 1)
        {
            return matrix[0];
        }

        if (dim == 2)
        {
            double a = matrix[0];
            double b = matrix[1];
            double d = matrix[3];
            double halfTrace = 0.5 * (a + d);
            double halfDiff = 0.5 * (a - d);
            return halfTrace + Math.Sqrt(halfDiff * halfDiff + b * b);
        }

        // Classical Jacobi eigenvalue sweeps for real symmetric matrices (dim >= 3)
        int maxSweeps = 50 * dim * dim;
        for (int iter = 0; iter < maxSweeps; iter++)
        {
            int p = 0, q = 1;
            double maxOffDiag = 0.0;
            double maxAbsDiag = 0.0;
            for (int i = 0; i < dim; i++)
            {
                int row = i * dim;
                double dAbs = Math.Abs(matrix[row + i]);
                if (dAbs > maxAbsDiag) maxAbsDiag = dAbs;
                for (int j = i + 1; j < dim; j++)
                {
                    double val = Math.Abs(matrix[row + j]);
                    if (val > maxOffDiag)
                    {
                        maxOffDiag = val;
                        p = i;
                        q = j;
                    }
                }
            }

            double scale = Math.Max(maxAbsDiag, maxOffDiag);
            if (maxOffDiag == 0.0 || maxOffDiag <= 1e-13 * scale)
            {
                break;
            }

            double app = matrix[p * dim + p];
            double aqq = matrix[q * dim + q];
            double apq = matrix[p * dim + q];

            double tau = (aqq - app) / (2.0 * apq);
            double t = tau >= 0.0
                ? 1.0 / (tau + Math.Sqrt(1.0 + tau * tau))
                : -1.0 / (-tau + Math.Sqrt(1.0 + tau * tau));
            double c = 1.0 / Math.Sqrt(1.0 + t * t);
            double s = t * c;

            matrix[p * dim + p] = app - t * apq;
            matrix[q * dim + q] = aqq + t * apq;
            matrix[p * dim + q] = 0.0;
            matrix[q * dim + p] = 0.0;

            for (int r = 0; r < dim; r++)
            {
                if (r == p || r == q) continue;
                double arp = matrix[r * dim + p];
                double arq = matrix[r * dim + q];
                double newRp = c * arp - s * arq;
                double newRq = s * arp + c * arq;
                matrix[r * dim + p] = newRp;
                matrix[p * dim + r] = newRp;
                matrix[r * dim + q] = newRq;
                matrix[q * dim + r] = newRq;
            }
        }

        double maxDiag = matrix[0];
        for (int i = 1; i < dim; i++)
        {
            double diag = matrix[i * dim + i];
            if (diag > maxDiag)
            {
                maxDiag = diag;
            }
        }
        return maxDiag;
    }

    private static void IntegrateRk4InPlace(
        Action<double, ReadOnlySpan<double>, Span<double>> rhs,
        double t0,
        double duration,
        ReadOnlySpan<double> y0,
        Span<double> yOut,
        int steps,
        Span<double> scratch)
    {
        int dim = y0.Length;
        Span<double> k1 = scratch.Slice(0, dim);
        Span<double> k2 = scratch.Slice(dim, dim);
        Span<double> k3 = scratch.Slice(dim * 2, dim);
        Span<double> k4 = scratch.Slice(dim * 3, dim);
        Span<double> tmp = scratch.Slice(dim * 4, dim);

        y0.CopyTo(yOut);
        double h = duration / steps;
        double halfH = 0.5 * h;
        double h6 = h / 6.0;
        double t = t0;

        for (int s = 0; s < steps; s++)
        {
            rhs(t, yOut, k1);
            for (int i = 0; i < dim; i++) tmp[i] = yOut[i] + halfH * k1[i];
            rhs(t + halfH, tmp, k2);
            for (int i = 0; i < dim; i++) tmp[i] = yOut[i] + halfH * k2[i];
            rhs(t + halfH, tmp, k3);
            for (int i = 0; i < dim; i++) tmp[i] = yOut[i] + h * k3[i];
            rhs(t + h, tmp, k4);

            for (int i = 0; i < dim; i++)
            {
                yOut[i] += h6 * (k1[i] + 2.0 * (k2[i] + k3[i]) + k4[i]);
            }
            t = (s == steps - 1) ? t0 + duration : t0 + (s + 1) * h;
        }
    }

    private static bool AllFinite(ReadOnlySpan<double> values)
    {
        for (int i = 0; i < values.Length; i++)
        {
            if (!double.IsFinite(values[i])) return false;
        }
        return true;
    }
}
