using Glacier.Sci.Internal;
using Glacier.Sci.Special;

namespace Glacier.Sci.Signal;

/// <summary>
/// Allocation-free window generation and SIMD window application functions.
/// </summary>
public static class WindowFunctions
{
    /// <summary>
    /// Fills <paramref name="window"/> with a Hann window.
    /// </summary>
    public static void Hann(Span<double> window, bool periodic = false)
    {
        int n = window.Length;
        if (n == 0) return;
        if (n == 1) { window[0] = 1.0; return; }

        double denom = periodic ? n : n - 1;
        double step = 2.0 * Math.PI / denom;
        for (int i = 0; i < n; i++)
        {
            window[i] = 0.5 * (1.0 - Math.Cos(step * i));
        }
    }

    /// <summary>
    /// Fills <paramref name="window"/> with a Hamming window.
    /// </summary>
    public static void Hamming(Span<double> window, bool periodic = false)
    {
        int n = window.Length;
        if (n == 0) return;
        if (n == 1) { window[0] = 1.0; return; }

        double denom = periodic ? n : n - 1;
        double step = 2.0 * Math.PI / denom;
        for (int i = 0; i < n; i++)
        {
            window[i] = 0.54 - 0.46 * Math.Cos(step * i);
        }
    }

    /// <summary>
    /// Fills <paramref name="window"/> with a Blackman window.
    /// </summary>
    public static void Blackman(Span<double> window, bool periodic = false)
    {
        int n = window.Length;
        if (n == 0) return;
        if (n == 1) { window[0] = 1.0; return; }

        double denom = periodic ? n : n - 1;
        double step = 2.0 * Math.PI / denom;
        for (int i = 0; i < n; i++)
        {
            double angle = step * i;
            window[i] = 0.42 - 0.5 * Math.Cos(angle) + 0.08 * Math.Cos(2.0 * angle);
        }
    }

    /// <summary>
    /// Fills <paramref name="window"/> with a Kaiser window parameterized by <paramref name="beta"/>.
    /// </summary>
    public static void Kaiser(Span<double> window, double beta, bool periodic = false)
    {
        if (beta < 0.0 || double.IsNaN(beta))
        {
            throw new ArgumentOutOfRangeException(nameof(beta), "Kaiser beta must be non-negative.");
        }
        int n = window.Length;
        if (n == 0) return;
        if (n == 1) { window[0] = 1.0; return; }

        double denom = periodic ? n : n - 1;
        double alpha = 0.5 * denom;
        double invI0Beta = 1.0 / SpecialFunctions.BesselI0(beta);

        for (int i = 0; i < n; i++)
        {
            double r = (i - alpha) / alpha;
            double arg = Math.Max(0.0, 1.0 - r * r);
            window[i] = SpecialFunctions.BesselI0(beta * Math.Sqrt(arg)) * invI0Beta;
        }
    }

    /// <summary>
    /// Multiplies <paramref name="signal"/> element-wise by <paramref name="window"/> into <paramref name="destination"/> using SIMD.
    /// </summary>
    public static void Apply(ReadOnlySpan<double> signal, ReadOnlySpan<double> window, Span<double> destination)
    {
        if (signal.Length != window.Length || destination.Length < signal.Length)
        {
            throw new ArgumentException("Spans must match in length.");
        }
        SimdOps.Multiply(signal, window, destination);
    }
}
