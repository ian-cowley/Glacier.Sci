using System.Buffers;
using System.Runtime.CompilerServices;

namespace Glacier.Sci.Interpolate;

/// <summary>
/// Boundary condition options for cubic spline interpolation.
/// </summary>
public enum SplineBoundaryCondition
{
    Natural,
    NotAKnot
}

internal static class PiecewiseHelpers
{
    public static void ValidateNodes(ReadOnlySpan<double> x, ReadOnlySpan<double> y, int minCount)
    {
        if (x.Length != y.Length)
        {
            throw new ArgumentException("x and y spans must have equal length.");
        }
        if (x.Length < minCount)
        {
            throw new ArgumentException($"At least {minCount} data points are required.", nameof(x));
        }
        for (int i = 1; i < x.Length; i++)
        {
            if (!(x[i] > x[i - 1]))
            {
                throw new ArgumentException("x values must be strictly increasing.", nameof(x));
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int FindInterval(double[] xs, double x)
    {
        int n = xs.Length;
        if (x <= xs[0]) return 0;
        if (x >= xs[n - 1]) return n - 2;

        int lo = 0;
        int hi = n - 2;
        while (lo <= hi)
        {
            int mid = lo + ((hi - lo) >> 1);
            if (x < xs[mid])
            {
                hi = mid - 1;
            }
            else if (x >= xs[mid + 1])
            {
                lo = mid + 1;
            }
            else
            {
                return mid;
            }
        }
        return Math.Clamp(lo, 0, n - 2);
    }

    public static void BuildHermiteCoefficients(
        ReadOnlySpan<double> x,
        ReadOnlySpan<double> y,
        ReadOnlySpan<double> slopes,
        out double[] a,
        out double[] b,
        out double[] c,
        out double[] d)
    {
        int segs = x.Length - 1;
        a = new double[segs];
        b = new double[segs];
        c = new double[segs];
        d = new double[segs];

        for (int i = 0; i < segs; i++)
        {
            double h = x[i + 1] - x[i];
            double dy = y[i + 1] - y[i];
            double m0 = slopes[i];
            double m1 = slopes[i + 1];

            a[i] = y[i];
            b[i] = m0;
            c[i] = (3.0 * dy / h - 2.0 * m0 - m1) / h;
            d[i] = (m0 + m1 - 2.0 * dy / h) / (h * h);
        }
    }
}

/// <summary>
/// Piecewise linear 1D interpolator with zero-allocation evaluation.
/// </summary>
public sealed class LinearInterpolator
{
    private readonly double[] _x;
    private readonly double[] _y;
    private readonly double[] _slopes;
    private readonly bool _clampEndpoints;

    public LinearInterpolator(ReadOnlySpan<double> x, ReadOnlySpan<double> y, bool clampEndpoints = false)
    {
        PiecewiseHelpers.ValidateNodes(x, y, 2);
        _x = x.ToArray();
        _y = y.ToArray();
        _clampEndpoints = clampEndpoints;
        _slopes = new double[_x.Length - 1];
        for (int i = 0; i < _slopes.Length; i++)
        {
            _slopes[i] = (_y[i + 1] - _y[i]) / (_x[i + 1] - _x[i]);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public double Evaluate(double x)
    {
        if (_clampEndpoints)
        {
            if (x <= _x[0]) return _y[0];
            if (x >= _x[^1]) return _y[^1];
        }
        int i = PiecewiseHelpers.FindInterval(_x, x);
        return _y[i] + _slopes[i] * (x - _x[i]);
    }

    public void Evaluate(ReadOnlySpan<double> xs, Span<double> destination)
    {
        if (destination.Length < xs.Length) throw new ArgumentException("Destination span is shorter than input.");
        for (int i = 0; i < xs.Length; i++)
        {
            destination[i] = Evaluate(xs[i]);
        }
    }

    public double Derivative(double x)
    {
        if (_clampEndpoints && (x < _x[0] || x > _x[^1])) return 0.0;
        int i = PiecewiseHelpers.FindInterval(_x, x);
        return _slopes[i];
    }
}

/// <summary>
/// C2-continuous piecewise cubic spline interpolator supporting Natural and Not-a-Knot boundaries.
/// </summary>
public sealed class CubicSplineInterpolator
{
    private readonly double[] _x;
    private readonly double[] _a;
    private readonly double[] _b;
    private readonly double[] _c;
    private readonly double[] _d;

    public CubicSplineInterpolator(
        ReadOnlySpan<double> x,
        ReadOnlySpan<double> y,
        SplineBoundaryCondition boundary = SplineBoundaryCondition.NotAKnot)
    {
        PiecewiseHelpers.ValidateNodes(x, y, 2);
        int n = x.Length;
        _x = x.ToArray();
        int segs = n - 1;
        _a = new double[segs];
        _b = new double[segs];
        _c = new double[segs];
        _d = new double[segs];

        if (n == 2)
        {
            _a[0] = y[0];
            _b[0] = (y[1] - y[0]) / (x[1] - x[0]);
            return;
        }

        double[] h = ArrayPool<double>.Shared.Rent(segs);
        double[] slope = ArrayPool<double>.Shared.Rent(segs);
        double[] m = ArrayPool<double>.Shared.Rent(n);
        try
        {
            for (int i = 0; i < segs; i++)
            {
                h[i] = x[i + 1] - x[i];
                slope[i] = (y[i + 1] - y[i]) / h[i];
            }

            if (n == 3 && boundary == SplineBoundaryCondition.NotAKnot)
            {
                double mConst = 2.0 * (slope[1] - slope[0]) / (h[0] + h[1]);
                m[0] = mConst;
                m[1] = mConst;
                m[2] = mConst;
            }
            else
            {
                int inner = n - 2;
                double[] sub = ArrayPool<double>.Shared.Rent(inner);
                double[] diag = ArrayPool<double>.Shared.Rent(inner);
                double[] sup = ArrayPool<double>.Shared.Rent(inner);
                double[] rhs = ArrayPool<double>.Shared.Rent(inner);
                try
                {
                    for (int i = 0; i < inner; i++)
                    {
                        int k = i + 1;
                        sub[i] = h[k - 1];
                        diag[i] = 2.0 * (h[k - 1] + h[k]);
                        sup[i] = h[k];
                        rhs[i] = 6.0 * (slope[k] - slope[k - 1]);
                    }

                    if (boundary == SplineBoundaryCondition.Natural)
                    {
                        sub[0] = 0.0;
                        sup[inner - 1] = 0.0;
                    }
                    else
                    {
                        // Not-a-knot substitution at left and right ends
                        double h0 = h[0], h1 = h[1];
                        sub[0] = 0.0;
                        diag[0] = (h0 + h1) * (h0 + 2.0 * h1);
                        sup[0] = h1 * h1 - h0 * h0;
                        rhs[0] = 6.0 * h1 * (slope[1] - slope[0]);

                        double hm2 = h[n - 3], hm1 = h[n - 2];
                        sub[inner - 1] = hm2 * hm2 - hm1 * hm1;
                        diag[inner - 1] = (hm2 + hm1) * (2.0 * hm2 + hm1);
                        sup[inner - 1] = 0.0;
                        rhs[inner - 1] = 6.0 * hm2 * (slope[n - 2] - slope[n - 3]);
                    }

                    // Thomas algorithm
                    for (int i = 1; i < inner; i++)
                    {
                        double w = sub[i] / diag[i - 1];
                        diag[i] -= w * sup[i - 1];
                        rhs[i] -= w * rhs[i - 1];
                    }

                    m[n - 2] = rhs[inner - 1] / diag[inner - 1];
                    for (int i = inner - 2; i >= 0; i--)
                    {
                        m[i + 1] = (rhs[i] - sup[i] * m[i + 2]) / diag[i];
                    }

                    if (boundary == SplineBoundaryCondition.Natural)
                    {
                        m[0] = 0.0;
                        m[n - 1] = 0.0;
                    }
                    else
                    {
                        m[0] = ((h[0] + h[1]) * m[1] - h[0] * m[2]) / h[1];
                        m[n - 1] = ((h[n - 3] + h[n - 2]) * m[n - 2] - h[n - 2] * m[n - 3]) / h[n - 3];
                    }
                }
                finally
                {
                    ArrayPool<double>.Shared.Return(sub);
                    ArrayPool<double>.Shared.Return(diag);
                    ArrayPool<double>.Shared.Return(sup);
                    ArrayPool<double>.Shared.Return(rhs);
                }
            }

            for (int i = 0; i < segs; i++)
            {
                _a[i] = y[i];
                _b[i] = slope[i] - h[i] * (2.0 * m[i] + m[i + 1]) / 6.0;
                _c[i] = 0.5 * m[i];
                _d[i] = (m[i + 1] - m[i]) / (6.0 * h[i]);
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(h);
            ArrayPool<double>.Shared.Return(slope);
            ArrayPool<double>.Shared.Return(m);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public double Evaluate(double x)
    {
        int i = PiecewiseHelpers.FindInterval(_x, x);
        double t = x - _x[i];
        return _a[i] + t * (_b[i] + t * (_c[i] + t * _d[i]));
    }

    public void Evaluate(ReadOnlySpan<double> xs, Span<double> destination)
    {
        if (destination.Length < xs.Length) throw new ArgumentException("Destination span is shorter than input.");
        for (int i = 0; i < xs.Length; i++) destination[i] = Evaluate(xs[i]);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public double Derivative(double x)
    {
        int i = PiecewiseHelpers.FindInterval(_x, x);
        double t = x - _x[i];
        return _b[i] + t * (2.0 * _c[i] + 3.0 * t * _d[i]);
    }
}

/// <summary>
/// Monotonicity-preserving Fritsch-Carlson PCHIP (Piecewise Cubic Hermite Interpolating Polynomial).
/// </summary>
public sealed class PchipInterpolator
{
    private readonly double[] _x;
    private readonly double[] _a;
    private readonly double[] _b;
    private readonly double[] _c;
    private readonly double[] _d;

    public PchipInterpolator(ReadOnlySpan<double> x, ReadOnlySpan<double> y)
    {
        PiecewiseHelpers.ValidateNodes(x, y, 2);
        int n = x.Length;
        _x = x.ToArray();

        double[] slopes = ArrayPool<double>.Shared.Rent(n);
        try
        {
            if (n == 2)
            {
                double s = (y[1] - y[0]) / (x[1] - x[0]);
                slopes[0] = s;
                slopes[1] = s;
            }
            else
            {
                for (int k = 1; k < n - 1; k++)
                {
                    double hPrev = x[k] - x[k - 1];
                    double hNext = x[k + 1] - x[k];
                    double mPrev = (y[k] - y[k - 1]) / hPrev;
                    double mNext = (y[k + 1] - y[k]) / hNext;

                    if (mPrev == 0.0 || mNext == 0.0 || Math.Sign(mPrev) != Math.Sign(mNext))
                    {
                        slopes[k] = 0.0;
                    }
                    else
                    {
                        double w1 = 2.0 * hNext + hPrev;
                        double w2 = hNext + 2.0 * hPrev;
                        slopes[k] = (w1 + w2) / (w1 / mPrev + w2 / mNext);
                    }
                }

                double h0 = x[1] - x[0];
                double h1 = x[2] - x[1];
                double m0 = (y[1] - y[0]) / h0;
                double m1 = (y[2] - y[1]) / h1;
                slopes[0] = EdgeSlope(h0, h1, m0, m1);

                double hn2 = x[n - 1] - x[n - 2];
                double hn3 = x[n - 2] - x[n - 3];
                double mn2 = (y[n - 1] - y[n - 2]) / hn2;
                double mn3 = (y[n - 2] - y[n - 3]) / hn3;
                slopes[n - 1] = EdgeSlope(hn2, hn3, mn2, mn3);
            }

            PiecewiseHelpers.BuildHermiteCoefficients(x, y, slopes.AsSpan(0, n), out _a, out _b, out _c, out _d);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(slopes);
        }
    }

    private static double EdgeSlope(double h0, double h1, double m0, double m1)
    {
        double d = ((2.0 * h0 + h1) * m0 - h0 * m1) / (h0 + h1);
        if (Math.Sign(d) != Math.Sign(m0)) return 0.0;
        if (Math.Sign(m0) != Math.Sign(m1) && Math.Abs(d) > 3.0 * Math.Abs(m0))
        {
            return 3.0 * m0;
        }
        return d;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public double Evaluate(double x)
    {
        int i = PiecewiseHelpers.FindInterval(_x, x);
        double t = x - _x[i];
        return _a[i] + t * (_b[i] + t * (_c[i] + t * _d[i]));
    }

    public void Evaluate(ReadOnlySpan<double> xs, Span<double> destination)
    {
        if (destination.Length < xs.Length) throw new ArgumentException("Destination span is shorter than input.");
        for (int i = 0; i < xs.Length; i++) destination[i] = Evaluate(xs[i]);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public double Derivative(double x)
    {
        int i = PiecewiseHelpers.FindInterval(_x, x);
        double t = x - _x[i];
        return _b[i] + t * (2.0 * _c[i] + 3.0 * t * _d[i]);
    }
}

/// <summary>
/// Akima (1970) C1-continuous local piecewise cubic interpolator resistant to outlier overshoot.
/// </summary>
public sealed class AkimaInterpolator
{
    private readonly double[] _x;
    private readonly double[] _a;
    private readonly double[] _b;
    private readonly double[] _c;
    private readonly double[] _d;

    public AkimaInterpolator(ReadOnlySpan<double> x, ReadOnlySpan<double> y)
    {
        PiecewiseHelpers.ValidateNodes(x, y, 2);
        int n = x.Length;
        _x = x.ToArray();

        double[] nodeSlopes = ArrayPool<double>.Shared.Rent(n);
        try
        {
            if (n == 2)
            {
                double m0 = (y[1] - y[0]) / (x[1] - x[0]);
                nodeSlopes[0] = m0;
                nodeSlopes[1] = m0;
            }
            else
            {
                int segs = n - 1;
                int extLen = segs + 4;
                double[] mExt = ArrayPool<double>.Shared.Rent(extLen);
                try
                {
                    // Actual segment slopes sit at mExt[2 .. 2 + segs - 1]
                    for (int i = 0; i < segs; i++)
                    {
                        mExt[i + 2] = (y[i + 1] - y[i]) / (x[i + 1] - x[i]);
                    }

                    mExt[1] = 2.0 * mExt[2] - mExt[3];
                    mExt[0] = 2.0 * mExt[1] - mExt[2];
                    mExt[segs + 2] = 2.0 * mExt[segs + 1] - mExt[segs];
                    mExt[segs + 3] = 2.0 * mExt[segs + 2] - mExt[segs + 1];

                    for (int i = 0; i < n; i++)
                    {
                        // mExt index corresponding to segment i is i + 2
                        double mMinus2 = mExt[i];
                        double mMinus1 = mExt[i + 1];
                        double m0 = mExt[i + 2];
                        double mPlus1 = mExt[i + 3];

                        double w1 = Math.Abs(mPlus1 - m0);
                        double w2 = Math.Abs(mMinus1 - mMinus2);
                        double denom = w1 + w2;
                        nodeSlopes[i] = denom > 0.0
                            ? (w1 * mMinus1 + w2 * m0) / denom
                            : 0.5 * (mMinus1 + m0);
                    }
                }
                finally
                {
                    ArrayPool<double>.Shared.Return(mExt);
                }
            }

            PiecewiseHelpers.BuildHermiteCoefficients(x, y, nodeSlopes.AsSpan(0, n), out _a, out _b, out _c, out _d);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(nodeSlopes);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public double Evaluate(double x)
    {
        int i = PiecewiseHelpers.FindInterval(_x, x);
        double t = x - _x[i];
        return _a[i] + t * (_b[i] + t * (_c[i] + t * _d[i]));
    }

    public void Evaluate(ReadOnlySpan<double> xs, Span<double> destination)
    {
        if (destination.Length < xs.Length) throw new ArgumentException("Destination span is shorter than input.");
        for (int i = 0; i < xs.Length; i++) destination[i] = Evaluate(xs[i]);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public double Derivative(double x)
    {
        int i = PiecewiseHelpers.FindInterval(_x, x);
        double t = x - _x[i];
        return _b[i] + t * (2.0 * _c[i] + 3.0 * t * _d[i]);
    }
}
