using System.Buffers;
using Glacier.Sci.Internal;

namespace Glacier.Sci.Signal;

/// <summary>
/// Power Spectral Density (PSD) estimators using Periodogram and Welch's averaged modified periodograms.
/// </summary>
public static class SpectralAnalysis
{
    /// <summary>
    /// Computes the number of frequency bins emitted for an FFT length <paramref name="fftLength"/>.
    /// </summary>
    public static int GetBinCount(int fftLength, bool oneSided = true)
    {
        if (fftLength <= 0) throw new ArgumentOutOfRangeException(nameof(fftLength));
        return oneSided ? (fftLength / 2) + 1 : fftLength;
    }

    /// <summary>
    /// Computes the periodogram PSD estimate of <paramref name="signal"/> using <paramref name="window"/>.
    /// Returns the number of frequency bins written.
    /// </summary>
    public static int Periodogram(
        ReadOnlySpan<double> signal,
        double sampleRateHz,
        ReadOnlySpan<double> window,
        Span<double> frequencies,
        Span<double> psd,
        bool detrendMean = true,
        bool oneSided = true)
    {
        if (signal.Length == 0) throw new ArgumentException("Signal must not be empty.", nameof(signal));
        if (sampleRateHz <= 0.0) throw new ArgumentOutOfRangeException(nameof(sampleRateHz));
        if (window.Length != signal.Length) throw new ArgumentException("Window length must match signal length.", nameof(window));

        int n = signal.Length;
        int bins = GetBinCount(n, oneSided);
        if (frequencies.Length < bins || psd.Length < bins)
        {
            throw new ArgumentException("Output spans are smaller than required bin count.");
        }

        double winPower = SimdOps.DotProduct(window, window);
        double scale = 1.0 / (sampleRateHz * winPower);
        double mean = detrendMean ? SimdOps.Sum(signal) / n : 0.0;

        double[] pool = ArrayPool<double>.Shared.Rent(n * 2);
        try
        {
            Span<double> re = pool.AsSpan(0, n);
            Span<double> im = pool.AsSpan(n, n);
            im.Clear();

            if (detrendMean)
            {
                for (int i = 0; i < n; i++)
                {
                    re[i] = (signal[i] - mean) * window[i];
                }
            }
            else
            {
                SimdOps.Multiply(signal, window, re);
            }

            Fft.Forward(re, im);

            double df = sampleRateHz / n;
            for (int k = 0; k < bins; k++)
            {
                frequencies[k] = k * df;
                double mag2 = re[k] * re[k] + im[k] * im[k];
                double val = mag2 * scale;
                if (oneSided && k > 0 && !(n % 2 == 0 && k == n / 2))
                {
                    val *= 2.0;
                }
                psd[k] = val;
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(pool);
        }

        return bins;
    }

    /// <summary>
    /// Computes Welch's averaged periodogram PSD estimate across overlapping segments.
    /// Returns the number of frequency bins written.
    /// </summary>
    public static int Welch(
        ReadOnlySpan<double> signal,
        double sampleRateHz,
        int segmentLength,
        int overlap,
        ReadOnlySpan<double> window,
        Span<double> frequencies,
        Span<double> psd,
        bool detrendMean = true,
        bool oneSided = true)
    {
        if (signal.Length == 0) throw new ArgumentException("Signal must not be empty.", nameof(signal));
        if (sampleRateHz <= 0.0) throw new ArgumentOutOfRangeException(nameof(sampleRateHz));
        if (segmentLength <= 0 || segmentLength > signal.Length)
        {
            throw new ArgumentOutOfRangeException(nameof(segmentLength), "Segment length must be in (0, signal.Length].");
        }
        if (overlap < 0 || overlap >= segmentLength)
        {
            throw new ArgumentOutOfRangeException(nameof(overlap), "Overlap must be in [0, segmentLength).");
        }
        if (window.Length != segmentLength)
        {
            throw new ArgumentException("Window length must match segment length.", nameof(window));
        }

        int bins = GetBinCount(segmentLength, oneSided);
        if (frequencies.Length < bins || psd.Length < bins)
        {
            throw new ArgumentException("Output spans are smaller than required bin count.");
        }

        int step = segmentLength - overlap;
        double winPower = SimdOps.DotProduct(window, window);
        double scale = 1.0 / (sampleRateHz * winPower);
        double df = sampleRateHz / segmentLength;

        psd.Slice(0, bins).Clear();
        for (int k = 0; k < bins; k++)
        {
            frequencies[k] = k * df;
        }

        double[] pool = ArrayPool<double>.Shared.Rent(segmentLength * 2);
        int segCount = 0;
        try
        {
            Span<double> re = pool.AsSpan(0, segmentLength);
            Span<double> im = pool.AsSpan(segmentLength, segmentLength);

            for (int start = 0; start + segmentLength <= signal.Length; start += step)
            {
                ReadOnlySpan<double> seg = signal.Slice(start, segmentLength);
                im.Clear();
                if (detrendMean)
                {
                    double segMean = SimdOps.Sum(seg) / segmentLength;
                    for (int i = 0; i < segmentLength; i++)
                    {
                        re[i] = (seg[i] - segMean) * window[i];
                    }
                }
                else
                {
                    SimdOps.Multiply(seg, window, re);
                }

                Fft.Forward(re, im);

                for (int k = 0; k < bins; k++)
                {
                    double mag2 = re[k] * re[k] + im[k] * im[k];
                    double val = mag2 * scale;
                    if (oneSided && k > 0 && !(segmentLength % 2 == 0 && k == segmentLength / 2))
                    {
                        val *= 2.0;
                    }
                    psd[k] += val;
                }
                segCount++;
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(pool);
        }

        if (segCount > 1)
        {
            SimdOps.ScaleInPlace(psd.Slice(0, bins), 1.0 / segCount);
        }

        return bins;
    }
}
