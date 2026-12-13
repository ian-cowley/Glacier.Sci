using System.Buffers;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Glacier.Sci.Signal;

/// <summary>
/// High-performance in-place Fast Fourier Transform (Radix-2 Cooley-Tukey for powers of 2,
/// Bluestein chirp-z transform via pooled scratch buffers for arbitrary lengths).
/// </summary>
public static class Fft
{
    /// <summary>
    /// Computes the in-place forward DFT: X[k] = sum_{n=0}^{N-1} x[n] * exp(-i * 2 * pi * k * n / N).
    /// Power-of-2 lengths run with strictly 0 B heap allocation. Arbitrary lengths use ArrayPool&lt;double&gt;.Shared.
    /// </summary>
    public static void Forward(Span<double> real, Span<double> imag)
    {
        if (real.Length != imag.Length)
        {
            throw new ArgumentException("Real and imaginary spans must have identical length.");
        }
        int n = real.Length;
        if (n <= 1)
        {
            return;
        }

        if (BitOperations.IsPow2((uint)n))
        {
            Radix2Split(real, imag, inverse: false);
        }
        else
        {
            BluesteinSplit(real, imag, inverse: false);
        }
    }

    /// <summary>
    /// Computes the in-place inverse DFT: x[n] = (1/N) * sum_{k=0}^{N-1} X[k] * exp(+i * 2 * pi * k * n / N).
    /// Power-of-2 lengths run with strictly 0 B heap allocation. Arbitrary lengths use ArrayPool&lt;double&gt;.Shared.
    /// </summary>
    public static void Inverse(Span<double> real, Span<double> imag)
    {
        if (real.Length != imag.Length)
        {
            throw new ArgumentException("Real and imaginary spans must have identical length.");
        }
        int n = real.Length;
        if (n <= 1)
        {
            return;
        }

        if (BitOperations.IsPow2((uint)n))
        {
            Radix2Split(real, imag, inverse: true);
        }
        else
        {
            BluesteinSplit(real, imag, inverse: true);
        }

        double invN = 1.0 / n;
        Internal.SimdOps.ScaleInPlace(real, invN);
        Internal.SimdOps.ScaleInPlace(imag, invN);
    }

    /// <summary>
    /// Computes the in-place forward DFT over a span of Complex values.
    /// </summary>
    public static void Forward(Span<Complex> buffer)
    {
        int n = buffer.Length;
        if (n <= 1)
        {
            return;
        }

        if (BitOperations.IsPow2((uint)n))
        {
            Radix2Complex(buffer, inverse: false);
        }
        else
        {
            double[] scratch = ArrayPool<double>.Shared.Rent(n * 2);
            try
            {
                Span<double> real = scratch.AsSpan(0, n);
                Span<double> imag = scratch.AsSpan(n, n);
                for (int i = 0; i < n; i++)
                {
                    real[i] = buffer[i].Real;
                    imag[i] = buffer[i].Imaginary;
                }
                BluesteinSplit(real, imag, inverse: false);
                for (int i = 0; i < n; i++)
                {
                    buffer[i] = new Complex(real[i], imag[i]);
                }
            }
            finally
            {
                ArrayPool<double>.Shared.Return(scratch);
            }
        }
    }

    /// <summary>
    /// Computes the in-place inverse DFT over a span of Complex values.
    /// </summary>
    public static void Inverse(Span<Complex> buffer)
    {
        int n = buffer.Length;
        if (n <= 1)
        {
            return;
        }

        if (BitOperations.IsPow2((uint)n))
        {
            Radix2Complex(buffer, inverse: true);
            double invN = 1.0 / n;
            Span<double> raw = MemoryMarshal.Cast<Complex, double>(buffer);
            Internal.SimdOps.ScaleInPlace(raw, invN);
        }
        else
        {
            double[] scratch = ArrayPool<double>.Shared.Rent(n * 2);
            try
            {
                Span<double> real = scratch.AsSpan(0, n);
                Span<double> imag = scratch.AsSpan(n, n);
                for (int i = 0; i < n; i++)
                {
                    real[i] = buffer[i].Real;
                    imag[i] = buffer[i].Imaginary;
                }
                BluesteinSplit(real, imag, inverse: true);
                double invN = 1.0 / n;
                for (int i = 0; i < n; i++)
                {
                    buffer[i] = new Complex(real[i] * invN, imag[i] * invN);
                }
            }
            finally
            {
                ArrayPool<double>.Shared.Return(scratch);
            }
        }
    }

    private static void Radix2Split(Span<double> real, Span<double> imag, bool inverse)
    {
        int n = real.Length;
        ref double pr = ref MemoryMarshal.GetReference(real);
        ref double pi = ref MemoryMarshal.GetReference(imag);

        // Bit-reversal permutation
        int j = 0;
        for (int i = 1; i < n; i++)
        {
            int bit = n >> 1;
            while ((j & bit) != 0)
            {
                j ^= bit;
                bit >>= 1;
            }
            j ^= bit;
            if (i < j)
            {
                (Unsafe.Add(ref pr, i), Unsafe.Add(ref pr, j)) = (Unsafe.Add(ref pr, j), Unsafe.Add(ref pr, i));
                (Unsafe.Add(ref pi, i), Unsafe.Add(ref pi, j)) = (Unsafe.Add(ref pi, j), Unsafe.Add(ref pi, i));
            }
        }

        double sign = inverse ? 1.0 : -1.0;

        for (int len = 2; len <= n; len <<= 1)
        {
            int half = len >> 1;
            double angle = sign * (2.0 * Math.PI / len);
            double wtemp = Math.Sin(0.5 * angle);
            double wpr = -2.0 * wtemp * wtemp;
            double wpi = Math.Sin(angle);
            double wr = 1.0;
            double wi = 0.0;

            for (int m = 0; m < half; m++)
            {
                for (int i = m; i < n; i += len)
                {
                    int k = i + half;
                    double tr = wr * Unsafe.Add(ref pr, k) - wi * Unsafe.Add(ref pi, k);
                    double ti = wr * Unsafe.Add(ref pi, k) + wi * Unsafe.Add(ref pr, k);

                    double ur = Unsafe.Add(ref pr, i);
                    double ui = Unsafe.Add(ref pi, i);

                    Unsafe.Add(ref pr, k) = ur - tr;
                    Unsafe.Add(ref pi, k) = ui - ti;
                    Unsafe.Add(ref pr, i) = ur + tr;
                    Unsafe.Add(ref pi, i) = ui + ti;
                }

                double wNextR = wr + (wr * wpr - wi * wpi);
                double wNextI = wi + (wi * wpr + wr * wpi);
                wr = wNextR;
                wi = wNextI;
            }
        }
    }

    private static void Radix2Complex(Span<Complex> buffer, bool inverse)
    {
        int n = buffer.Length;
        ref Complex pb = ref MemoryMarshal.GetReference(buffer);

        int j = 0;
        for (int i = 1; i < n; i++)
        {
            int bit = n >> 1;
            while ((j & bit) != 0)
            {
                j ^= bit;
                bit >>= 1;
            }
            j ^= bit;
            if (i < j)
            {
                (Unsafe.Add(ref pb, i), Unsafe.Add(ref pb, j)) = (Unsafe.Add(ref pb, j), Unsafe.Add(ref pb, i));
            }
        }

        double sign = inverse ? 1.0 : -1.0;

        for (int len = 2; len <= n; len <<= 1)
        {
            int half = len >> 1;
            double angle = sign * (2.0 * Math.PI / len);
            double wtemp = Math.Sin(0.5 * angle);
            double wpr = -2.0 * wtemp * wtemp;
            double wpi = Math.Sin(angle);
            double wr = 1.0;
            double wi = 0.0;

            for (int m = 0; m < half; m++)
            {
                for (int i = m; i < n; i += len)
                {
                    int k = i + half;
                    Complex uk = Unsafe.Add(ref pb, k);
                    double tr = wr * uk.Real - wi * uk.Imaginary;
                    double ti = wr * uk.Imaginary + wi * uk.Real;

                    Complex ui = Unsafe.Add(ref pb, i);
                    Unsafe.Add(ref pb, k) = new Complex(ui.Real - tr, ui.Imaginary - ti);
                    Unsafe.Add(ref pb, i) = new Complex(ui.Real + tr, ui.Imaginary + ti);
                }

                double wNextR = wr + (wr * wpr - wi * wpi);
                double wNextI = wi + (wi * wpr + wr * wpi);
                wr = wNextR;
                wi = wNextI;
            }
        }
    }

    private static void BluesteinSplit(Span<double> real, Span<double> imag, bool inverse)
    {
        int n = real.Length;
        int m = (int)BitOperations.RoundUpToPowerOf2((uint)(2 * n - 1));

        // 6 arrays of length m: ar, ai, br, bi, wr, wi (chirp)
        double[] pool = ArrayPool<double>.Shared.Rent(m * 6);
        try
        {
            Span<double> ar = pool.AsSpan(0, m);
            Span<double> ai = pool.AsSpan(m, m);
            Span<double> br = pool.AsSpan(2 * m, m);
            Span<double> bi = pool.AsSpan(3 * m, m);
            Span<double> wr = pool.AsSpan(4 * m, n);
            Span<double> wi = pool.AsSpan(5 * m, n);

            ar.Clear();
            ai.Clear();
            br.Clear();
            bi.Clear();

            double sign = inverse ? 1.0 : -1.0;
            double piOverN = Math.PI / n;

            for (int k = 0; k < n; k++)
            {
                long k2 = (long)k * k % (2L * n);
                double angle = sign * piOverN * k2;
                (double s, double c) = Math.SinCos(angle);
                wr[k] = c;
                wi[k] = s;

                double xr = real[k];
                double xi = imag[k];
                ar[k] = xr * c - xi * s;
                ai[k] = xr * s + xi * c;
            }

            br[0] = wr[0];
            bi[0] = -wi[0];
            for (int k = 1; k < n; k++)
            {
                double cr = wr[k];
                double ci = -wi[k];
                br[k] = cr;
                bi[k] = ci;
                br[m - k] = cr;
                bi[m - k] = ci;
            }

            Radix2Split(ar, ai, inverse: false);
            Radix2Split(br, bi, inverse: false);

            for (int k = 0; k < m; k++)
            {
                double arK = ar[k];
                double aiK = ai[k];
                double brK = br[k];
                double biK = bi[k];
                ar[k] = arK * brK - aiK * biK;
                ai[k] = arK * biK + aiK * brK;
            }

            Radix2Split(ar, ai, inverse: true);
            double invM = 1.0 / m;

            for (int k = 0; k < n; k++)
            {
                double cr = ar[k] * invM;
                double ci = ai[k] * invM;
                double wReal = wr[k];
                double wImag = wi[k];
                real[k] = cr * wReal - ci * wImag;
                imag[k] = cr * wImag + ci * wReal;
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(pool);
        }
    }
}
