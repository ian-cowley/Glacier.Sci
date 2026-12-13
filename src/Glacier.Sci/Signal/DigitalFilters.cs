using System.Buffers;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Glacier.Sci.Signal;

/// <summary>
/// Normalized second-order IIR biquad section:
/// H(z) = (B0 + B1 z^-1 + B2 z^-2) / (1 + A1 z^-1 + A2 z^-2).
/// </summary>
public readonly record struct BiquadSection(double B0, double B1, double B2, double A1, double A2);

/// <summary>
/// Zero-allocation FIR convolution, Butterworth IIR biquad cascade design, and zero-phase FiltFilt filtering.
/// </summary>
public static class DigitalFilters
{
    /// <summary>
    /// Applies a causal direct-form FIR filter y[n] = sum_{k=0}^{min(n, M-1)} kernel[k] * signal[n - k]
    /// with strictly 0 B heap allocation.
    /// </summary>
    public static void FirConvolve(ReadOnlySpan<double> signal, ReadOnlySpan<double> kernel, Span<double> destination)
    {
        if (destination.Length < signal.Length)
        {
            throw new ArgumentException("Destination span is shorter than input signal.", nameof(destination));
        }

        int n = signal.Length;
        int m = kernel.Length;
        if (n == 0 || m == 0)
        {
            destination.Slice(0, n).Clear();
            return;
        }

        ref double px = ref MemoryMarshal.GetReference(signal);
        ref double ph = ref MemoryMarshal.GetReference(kernel);
        ref double py = ref MemoryMarshal.GetReference(destination);

        int warmup = Math.Min(n, m - 1);
        for (int i = 0; i < warmup; i++)
        {
            double acc = 0.0;
            for (int k = 0; k <= i; k++)
            {
                acc += Unsafe.Add(ref ph, k) * Unsafe.Add(ref px, i - k);
            }
            Unsafe.Add(ref py, i) = acc;
        }

        for (int i = warmup; i < n; i++)
        {
            double acc = 0.0;
            int k = 0;
            // Unroll 4-way for instruction-level parallelism with zero allocation
            int limit = m - 3;
            for (; k < limit; k += 4)
            {
                acc += Unsafe.Add(ref ph, k) * Unsafe.Add(ref px, i - k)
                     + Unsafe.Add(ref ph, k + 1) * Unsafe.Add(ref px, i - k - 1)
                     + Unsafe.Add(ref ph, k + 2) * Unsafe.Add(ref px, i - k - 2)
                     + Unsafe.Add(ref ph, k + 3) * Unsafe.Add(ref px, i - k - 3);
            }
            for (; k < m; k++)
            {
                acc += Unsafe.Add(ref ph, k) * Unsafe.Add(ref px, i - k);
            }
            Unsafe.Add(ref py, i) = acc;
        }
    }

    /// <summary>
    /// Designs a digital Butterworth low-pass filter as a cascade of biquad sections.
    /// </summary>
    public static BiquadSection[] ButterworthLowPass(int order, double cutoffHz, double sampleRateHz)
    {
        int count = GetLowHighPassSectionCount(order);
        var sections = new BiquadSection[count];
        ButterworthLowPass(order, cutoffHz, sampleRateHz, sections);
        return sections;
    }

    /// <summary>
    /// Writes Butterworth low-pass biquad sections into <paramref name="sections"/> and returns the section count.
    /// </summary>
    public static int ButterworthLowPass(int order, double cutoffHz, double sampleRateHz, Span<BiquadSection> sections)
    {
        ValidateFilterParams(order, cutoffHz, sampleRateHz);
        int count = GetLowHighPassSectionCount(order);
        if (sections.Length < count)
        {
            throw new ArgumentException($"Destination span must hold at least {count} sections.", nameof(sections));
        }

        double k = Math.Tan(Math.PI * cutoffHz / sampleRateHz);
        double k2 = k * k;
        int pairs = order / 2;
        int idx = 0;

        for (int i = 0; i < pairs; i++)
        {
            double theta = Math.PI * (2 * i + 1) / (2.0 * order);
            double sigma = Math.Sin(theta);
            double a0 = 1.0 + 2.0 * sigma * k + k2;
            double b0 = k2 / a0;
            sections[idx++] = new BiquadSection(
                b0,
                2.0 * b0,
                b0,
                2.0 * (k2 - 1.0) / a0,
                (1.0 - 2.0 * sigma * k + k2) / a0);
        }

        if ((order & 1) == 1)
        {
            double a0 = 1.0 + k;
            double b0 = k / a0;
            sections[idx++] = new BiquadSection(b0, b0, 0.0, (k - 1.0) / a0, 0.0);
        }

        return idx;
    }

    /// <summary>
    /// Designs a digital Butterworth high-pass filter as a cascade of biquad sections.
    /// </summary>
    public static BiquadSection[] ButterworthHighPass(int order, double cutoffHz, double sampleRateHz)
    {
        int count = GetLowHighPassSectionCount(order);
        var sections = new BiquadSection[count];
        ButterworthHighPass(order, cutoffHz, sampleRateHz, sections);
        return sections;
    }

    /// <summary>
    /// Writes Butterworth high-pass biquad sections into <paramref name="sections"/> and returns the section count.
    /// </summary>
    public static int ButterworthHighPass(int order, double cutoffHz, double sampleRateHz, Span<BiquadSection> sections)
    {
        ValidateFilterParams(order, cutoffHz, sampleRateHz);
        int count = GetLowHighPassSectionCount(order);
        if (sections.Length < count)
        {
            throw new ArgumentException($"Destination span must hold at least {count} sections.", nameof(sections));
        }

        double k = Math.Tan(Math.PI * cutoffHz / sampleRateHz);
        double k2 = k * k;
        int pairs = order / 2;
        int idx = 0;

        for (int i = 0; i < pairs; i++)
        {
            double theta = Math.PI * (2 * i + 1) / (2.0 * order);
            double sigma = Math.Sin(theta);
            double a0 = 1.0 + 2.0 * sigma * k + k2;
            double b0 = 1.0 / a0;
            sections[idx++] = new BiquadSection(
                b0,
                -2.0 * b0,
                b0,
                2.0 * (k2 - 1.0) / a0,
                (1.0 - 2.0 * sigma * k + k2) / a0);
        }

        if ((order & 1) == 1)
        {
            double a0 = 1.0 + k;
            double b0 = 1.0 / a0;
            sections[idx++] = new BiquadSection(b0, -b0, 0.0, (k - 1.0) / a0, 0.0);
        }

        return idx;
    }

    /// <summary>
    /// Designs a digital Butterworth band-pass filter of order <paramref name="order"/> (producing <paramref name="order"/> biquad sections).
    /// </summary>
    public static BiquadSection[] ButterworthBandPass(int order, double lowCutoffHz, double highCutoffHz, double sampleRateHz)
    {
        if (order <= 0) throw new ArgumentOutOfRangeException(nameof(order), "Order must be positive.");
        var sections = new BiquadSection[order];
        ButterworthBandPass(order, lowCutoffHz, highCutoffHz, sampleRateHz, sections);
        return sections;
    }

    /// <summary>
    /// Writes Butterworth band-pass biquad sections into <paramref name="sections"/> and returns the section count.
    /// </summary>
    public static int ButterworthBandPass(int order, double lowCutoffHz, double highCutoffHz, double sampleRateHz, Span<BiquadSection> sections)
    {
        if (order <= 0) throw new ArgumentOutOfRangeException(nameof(order), "Order must be positive.");
        if (sampleRateHz <= 0.0) throw new ArgumentOutOfRangeException(nameof(sampleRateHz), "Sample rate must be positive.");
        if (lowCutoffHz <= 0.0 || highCutoffHz <= lowCutoffHz || highCutoffHz >= 0.5 * sampleRateHz)
        {
            throw new ArgumentOutOfRangeException(nameof(lowCutoffHz), "Cutoffs must satisfy 0 < low < high < sampleRate / 2.");
        }
        if (sections.Length < order)
        {
            throw new ArgumentException($"Destination span must hold at least {order} sections.", nameof(sections));
        }

        double omega1 = Math.Tan(Math.PI * lowCutoffHz / sampleRateHz);
        double omega2 = Math.Tan(Math.PI * highCutoffHz / sampleRateHz);
        double omega0Sq = omega1 * omega2;
        double bw = omega2 - omega1;

        int pairs = order / 2;
        int idx = 0;

        for (int i = 0; i < pairs; i++)
        {
            double theta = Math.PI * (2 * i + 1) / (2.0 * order);
            Complex p = new(-Math.Sin(theta), Math.Cos(theta));
            Complex pb = p * bw;
            Complex disc = Complex.Sqrt(pb * pb - 4.0 * omega0Sq);
            Complex r1 = 0.5 * (pb + disc);
            Complex r2 = 0.5 * (pb - disc);

            sections[idx++] = BilinearBandPassBiquad(r1, bw);
            sections[idx++] = BilinearBandPassBiquad(r2, bw);
        }

        if ((order & 1) == 1)
        {
            // Real prototype pole p = -1 maps to s^2 + bw*s + omega0^2 = 0
            double alpha = bw;
            double beta = omega0Sq;
            double a0 = 1.0 + alpha + beta;
            double b0 = bw / a0;
            sections[idx++] = new BiquadSection(
                b0,
                0.0,
                -b0,
                2.0 * (beta - 1.0) / a0,
                (1.0 - alpha + beta) / a0);
        }

        return idx;
    }

    private static BiquadSection BilinearBandPassBiquad(Complex pole, double bw)
    {
        double alpha = -2.0 * pole.Real;
        double beta = pole.Real * pole.Real + pole.Imaginary * pole.Imaginary;
        double a0 = 1.0 + alpha + beta;
        double b0 = bw / a0;
        return new BiquadSection(
            b0,
            0.0,
            -b0,
            2.0 * (beta - 1.0) / a0,
            (1.0 - alpha + beta) / a0);
    }

    /// <summary>
    /// Applies a biquad cascade in-place or to <paramref name="destination"/> using Direct Form II Transposed (0 B heap allocation).
    /// </summary>
    public static void ApplyBiquadCascade(ReadOnlySpan<double> signal, ReadOnlySpan<BiquadSection> sections, Span<double> destination)
    {
        if (destination.Length < signal.Length)
        {
            throw new ArgumentException("Destination span is shorter than signal.", nameof(destination));
        }

        int n = signal.Length;
        signal.CopyTo(destination);
        if (n == 0 || sections.Length == 0)
        {
            return;
        }

        ref double py = ref MemoryMarshal.GetReference(destination);
        for (int s = 0; s < sections.Length; s++)
        {
            BiquadSection sec = sections[s];
            double z1 = 0.0;
            double z2 = 0.0;
            for (int i = 0; i < n; i++)
            {
                double x = Unsafe.Add(ref py, i);
                double y = sec.B0 * x + z1;
                z1 = sec.B1 * x - sec.A1 * y + z2;
                z2 = sec.B2 * x - sec.A2 * y;
                Unsafe.Add(ref py, i) = y;
            }
        }
    }

    /// <summary>
    /// Applies zero-phase forward-backward IIR filtering across <paramref name="sections"/> with odd-symmetric edge reflection
    /// and steady-state initial conditions. Uses ArrayPool&lt;double&gt;.Shared (0 B steady-state allocation).
    /// </summary>
    public static void FiltFilt(ReadOnlySpan<double> signal, ReadOnlySpan<BiquadSection> sections, Span<double> destination)
    {
        if (destination.Length < signal.Length)
        {
            throw new ArgumentException("Destination span is shorter than signal.", nameof(destination));
        }

        int n = signal.Length;
        if (n == 0 || sections.Length == 0)
        {
            signal.CopyTo(destination);
            return;
        }
        if (n == 1)
        {
            destination[0] = signal[0];
            return;
        }

        int padLen = Math.Min(n - 1, 3 * (sections.Length * 2 + 1));
        int extLen = n + 2 * padLen;
        double[] pool = ArrayPool<double>.Shared.Rent(extLen);
        try
        {
            Span<double> ext = pool.AsSpan(0, extLen);
            double x0 = signal[0];
            double xLast = signal[n - 1];

            for (int i = 0; i < padLen; i++)
            {
                ext[i] = 2.0 * x0 - signal[padLen - i];
            }
            signal.CopyTo(ext.Slice(padLen, n));
            for (int i = 0; i < padLen; i++)
            {
                ext[padLen + n + i] = 2.0 * xLast - signal[n - 2 - i];
            }

            // Forward pass with steady-state zi per biquad
            for (int s = 0; s < sections.Length; s++)
            {
                ApplyBiquadSteadyStateInPlace(ext, sections[s]);
            }

            // Reverse extended buffer
            ext.Reverse();

            // Backward pass with steady-state zi per biquad
            for (int s = 0; s < sections.Length; s++)
            {
                ApplyBiquadSteadyStateInPlace(ext, sections[s]);
            }

            // Reverse back and copy middle slice
            ext.Reverse();
            ext.Slice(padLen, n).CopyTo(destination);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(pool);
        }
    }

    private static void ApplyBiquadSteadyStateInPlace(Span<double> data, BiquadSection sec)
    {
        double denom = 1.0 + sec.A1 + sec.A2;
        double z1 = 0.0;
        double z2 = 0.0;

        // Solve (I - F) * zi = (b - a * b0) for DF-II transposed steady state at x[0]
        if (Math.Abs(denom) > 1e-12)
        {
            double x0 = data[0];
            double sumB = sec.B0 + sec.B1 + sec.B2;
            double dcGain = sumB / denom;
            z2 = (sec.B2 - sec.A2 * dcGain) * x0;
            z1 = (sec.B1 - sec.A1 * dcGain) * x0 + z2;
        }

        ref double py = ref MemoryMarshal.GetReference(data);
        int n = data.Length;
        for (int i = 0; i < n; i++)
        {
            double x = Unsafe.Add(ref py, i);
            double y = sec.B0 * x + z1;
            z1 = sec.B1 * x - sec.A1 * y + z2;
            z2 = sec.B2 * x - sec.A2 * y;
            Unsafe.Add(ref py, i) = y;
        }
    }

    private static int GetLowHighPassSectionCount(int order)
    {
        if (order <= 0) throw new ArgumentOutOfRangeException(nameof(order), "Filter order must be positive.");
        return (order + 1) / 2;
    }

    private static void ValidateFilterParams(int order, double cutoffHz, double sampleRateHz)
    {
        if (order <= 0) throw new ArgumentOutOfRangeException(nameof(order), "Order must be positive.");
        if (sampleRateHz <= 0.0) throw new ArgumentOutOfRangeException(nameof(sampleRateHz), "Sample rate must be positive.");
        if (cutoffHz <= 0.0 || cutoffHz >= 0.5 * sampleRateHz)
        {
            throw new ArgumentOutOfRangeException(nameof(cutoffHz), "Cutoff must satisfy 0 < cutoffHz < sampleRateHz / 2.");
        }
    }
}
