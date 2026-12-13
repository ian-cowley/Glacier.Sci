using System.Numerics;
using Glacier.Sci.Signal;
using Xunit;

namespace Glacier.Sci.Tests;

public sealed class SignalTests
{
    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(16)]
    [InlineData(64)]
    [InlineData(1024)]
    [InlineData(17)]
    [InlineData(100)]
    public void Fft_ForwardAndInverse_RoundTripAndParseval(int n)
    {
        double[] reOrig = new double[n];
        double[] imOrig = new double[n];
        double[] re = new double[n];
        double[] im = new double[n];

        for (int i = 0; i < n; i++)
        {
            reOrig[i] = Math.Sin(2.0 * Math.PI * 3 * i / Math.Max(1, n)) + 0.5 * Math.Cos(2.0 * Math.PI * 5 * i / Math.Max(1, n));
            imOrig[i] = 0.25 * Math.Sin(2.0 * Math.PI * 2 * i / Math.Max(1, n));
        }
        Array.Copy(reOrig, re, n);
        Array.Copy(imOrig, im, n);

        Fft.Forward(re, im);

        if (n > 0)
        {
            double timeEnergy = 0.0;
            double freqEnergy = 0.0;
            for (int i = 0; i < n; i++)
            {
                timeEnergy += reOrig[i] * reOrig[i] + imOrig[i] * imOrig[i];
                freqEnergy += re[i] * re[i] + im[i] * im[i];
            }
            Assert.Equal(timeEnergy, freqEnergy / n, 1e-9);
        }

        Fft.Inverse(re, im);
        for (int i = 0; i < n; i++)
        {
            Assert.Equal(reOrig[i], re[i], 1e-10);
            Assert.Equal(imOrig[i], im[i], 1e-10);
        }
    }

    [Fact]
    public void Fft_ComplexOverloads_AndGuards_WorkForPow2AndArbitraryLengths()
    {
        Assert.Throws<ArgumentException>(() => Fft.Forward(new double[4], new double[5]));
        Assert.Throws<ArgumentException>(() => Fft.Inverse(new double[4], new double[5]));

        Fft.Forward(Span<Complex>.Empty);
        Fft.Inverse(Span<Complex>.Empty);

        // Pow2 Complex
        const int nPow2 = 64;
        var buf = new Complex[nPow2];
        for (int i = 0; i < nPow2; i++)
        {
            buf[i] = new Complex(Math.Cos(2.0 * Math.PI * 7 * i / nPow2), 0.0);
        }
        Fft.Forward(buf);
        Assert.Equal(32.0, buf[7].Magnitude, 1e-11);
        Fft.Inverse(buf);
        for (int i = 0; i < nPow2; i++)
        {
            Assert.Equal(Math.Cos(2.0 * Math.PI * 7 * i / nPow2), buf[i].Real, 1e-11);
        }

        // Prime Bluestein Complex
        const int nPrime = 17;
        var pBuf = new Complex[nPrime];
        var pOrig = new Complex[nPrime];
        for (int i = 0; i < nPrime; i++)
        {
            pOrig[i] = new Complex(Math.Sin(2.0 * Math.PI * 3 * i / nPrime), 0.1 * i);
            pBuf[i] = pOrig[i];
        }
        Fft.Forward(pBuf);
        Fft.Inverse(pBuf);
        for (int i = 0; i < nPrime; i++)
        {
            Assert.Equal(pOrig[i].Real, pBuf[i].Real, 1e-11);
            Assert.Equal(pOrig[i].Imaginary, pBuf[i].Imaginary, 1e-11);
        }
    }

    [Fact]
    public void WindowFunctions_ProduceExpectedValuesPeriodicAndApply()
    {
        // n=0 and n=1 edge cases
        Span<double> one = stackalloc double[1];
        WindowFunctions.Hann(Span<double>.Empty);
        WindowFunctions.Hamming(Span<double>.Empty);
        WindowFunctions.Blackman(Span<double>.Empty);
        WindowFunctions.Kaiser(Span<double>.Empty, 4.0);

        WindowFunctions.Hann(one); Assert.Equal(1.0, one[0]);
        WindowFunctions.Hamming(one); Assert.Equal(1.0, one[0]);
        WindowFunctions.Blackman(one); Assert.Equal(1.0, one[0]);
        WindowFunctions.Kaiser(one, 4.0); Assert.Equal(1.0, one[0]);

        Assert.Throws<ArgumentOutOfRangeException>(() => WindowFunctions.Kaiser(new double[8], -1.0));
        Assert.Throws<ArgumentException>(() => WindowFunctions.Apply(new double[4], new double[5], new double[5]));
        Assert.Throws<ArgumentException>(() => WindowFunctions.Apply(new double[5], new double[5], new double[3]));

        double[] hann = new double[65];
        double[] hamming = new double[65];
        double[] blackman = new double[65];
        double[] kaiser = new double[65];

        WindowFunctions.Hann(hann);
        WindowFunctions.Hamming(hamming);
        WindowFunctions.Blackman(blackman);
        WindowFunctions.Kaiser(kaiser, beta: 8.6);

        Assert.Equal(0.0, hann[0], 1e-14);
        Assert.Equal(1.0, hann[32], 1e-14);
        Assert.Equal(0.08, hamming[0], 1e-14);
        Assert.Equal(0.0, blackman[0], 1e-13);
        Assert.Equal(1.0, kaiser[32], 1e-14);

        // Periodic variants
        double[] pWin = new double[16];
        WindowFunctions.Hann(pWin, periodic: true);
        Assert.Equal(0.0, pWin[0], 1e-14);
        Assert.True(pWin[15] > 0.0);
        WindowFunctions.Hamming(pWin, periodic: true);
        WindowFunctions.Blackman(pWin, periodic: true);
        WindowFunctions.Kaiser(pWin, 5.0, periodic: true);

        double[] sig = new double[16];
        double[] dst = new double[16];
        Array.Fill(sig, 2.0);
        WindowFunctions.Apply(sig, pWin, dst);
        for (int i = 0; i < 16; i++) Assert.Equal(2.0 * pWin[i], dst[i], 1e-14);
    }

    [Fact]
    public void DigitalFilters_CoverFirLowHighBandPassFiltFiltAndGuards()
    {
        const double fs = 1000.0;
        const int n = 1000;
        double[] x = new double[n];
        double[] lowRef = new double[n];
        double[] highRef = new double[n];
        double[] y = new double[n];

        for (int i = 0; i < n; i++)
        {
            double t = i / fs;
            lowRef[i] = Math.Sin(2.0 * Math.PI * 10.0 * t);
            highRef[i] = Math.Sin(2.0 * Math.PI * 250.0 * t);
            x[i] = lowRef[i] + highRef[i];
        }

        // Low-pass even & odd orders
        BiquadSection[] lp4 = DigitalFilters.ButterworthLowPass(4, 40.0, fs);
        BiquadSection[] lp3 = DigitalFilters.ButterworthLowPass(3, 40.0, fs);
        Assert.Equal(2, lp3.Length);
        DigitalFilters.FiltFilt(x, lp4, y);
        for (int i = 150; i < n - 150; i++) Assert.InRange(Math.Abs(y[i] - lowRef[i]), 0.0, 0.01);

        // High-pass even & odd orders
        BiquadSection[] hp4 = DigitalFilters.ButterworthHighPass(4, 80.0, fs);
        BiquadSection[] hp3 = DigitalFilters.ButterworthHighPass(3, 80.0, fs);
        Assert.Equal(2, hp3.Length);
        DigitalFilters.FiltFilt(x, hp4, y);
        for (int i = 150; i < n - 150; i++) Assert.InRange(Math.Abs(y[i] - highRef[i]), 0.0, 0.02);

        // Band-pass odd & even orders
        BiquadSection[] bp3 = DigitalFilters.ButterworthBandPass(3, 60.0, 150.0, fs);
        BiquadSection[] bp4 = DigitalFilters.ButterworthBandPass(4, 60.0, 150.0, fs);
        Assert.Equal(3, bp3.Length);
        Assert.Equal(4, bp4.Length);
        DigitalFilters.ApplyBiquadCascade(x, bp3, y);

        // FIR direct convolution with impulse and boxcar
        double[] imp = [1.0, 2.0, 3.0, 4.0, 5.0];
        double[] kern = [0.5, 0.25, 0.25];
        double[] firOut = new double[5];
        DigitalFilters.FirConvolve(imp, kern, firOut);
        Assert.Equal(0.5, firOut[0], 1e-14);
        Assert.Equal(1.25, firOut[1], 1e-14);
        Assert.Equal(2.25, firOut[2], 1e-14);
        DigitalFilters.FirConvolve(imp, Span<double>.Empty, firOut);
        Assert.Equal(0.0, firOut[0]);

        // Edge lengths for cascade & FiltFilt
        double[] s1 = [3.5];
        double[] d1 = new double[1];
        DigitalFilters.FiltFilt(s1, lp3, d1);
        Assert.Equal(3.5, d1[0]);
        DigitalFilters.FiltFilt(imp, Span<BiquadSection>.Empty, firOut);
        Assert.Equal(imp, firOut);
        DigitalFilters.ApplyBiquadCascade(Span<double>.Empty, lp3, d1);

        // Guard exceptions
        Assert.Throws<ArgumentException>(() => DigitalFilters.FirConvolve(imp, kern, new double[2]));
        Assert.Throws<ArgumentException>(() => DigitalFilters.ApplyBiquadCascade(imp, lp3, new double[2]));
        Assert.Throws<ArgumentException>(() => DigitalFilters.FiltFilt(imp, lp3, new double[2]));
        Assert.Throws<ArgumentOutOfRangeException>(() => DigitalFilters.ButterworthLowPass(0, 40.0, fs));
        Assert.Throws<ArgumentOutOfRangeException>(() => DigitalFilters.ButterworthLowPass(2, 40.0, 0.0));
        Assert.Throws<ArgumentOutOfRangeException>(() => DigitalFilters.ButterworthLowPass(2, 600.0, fs));
        Assert.Throws<ArgumentException>(() => DigitalFilters.ButterworthLowPass(4, 40.0, fs, new BiquadSection[1]));
        Assert.Throws<ArgumentException>(() => DigitalFilters.ButterworthHighPass(4, 40.0, fs, new BiquadSection[1]));
        Assert.Throws<ArgumentOutOfRangeException>(() => DigitalFilters.ButterworthBandPass(0, 40.0, 80.0, fs));
        Assert.Throws<ArgumentOutOfRangeException>(() => DigitalFilters.ButterworthBandPass(2, 40.0, 80.0, 0.0));
        Assert.Throws<ArgumentOutOfRangeException>(() => DigitalFilters.ButterworthBandPass(2, 100.0, 80.0, fs));
        Assert.Throws<ArgumentException>(() => DigitalFilters.ButterworthBandPass(4, 40.0, 80.0, fs, new BiquadSection[2]));
    }

    [Fact]
    public void SpectralAnalysis_PeriodogramAndWelch_CoverOneAndTwoSidedAndGuards()
    {
        const double fs = 512.0;
        const int n = 512;
        double[] signal = new double[n];
        for (int i = 0; i < n; i++)
        {
            signal[i] = 2.0 * Math.Sin(2.0 * Math.PI * 64.0 * i / fs) + 1.0;
        }

        double[] winFull = new double[n];
        WindowFunctions.Hann(winFull);

        int bins1 = SpectralAnalysis.GetBinCount(n, oneSided: true);
        int bins2 = SpectralAnalysis.GetBinCount(n, oneSided: false);
        double[] freqs1 = new double[bins1];
        double[] psd1 = new double[bins1];
        double[] freqs2 = new double[bins2];
        double[] psd2 = new double[bins2];

        Assert.Equal(bins1, SpectralAnalysis.Periodogram(signal, fs, winFull, freqs1, psd1, detrendMean: true, oneSided: true));
        Assert.Equal(bins2, SpectralAnalysis.Periodogram(signal, fs, winFull, freqs2, psd2, detrendMean: false, oneSided: false));

        int maxBin = 0;
        for (int i = 1; i < bins1; i++) if (psd1[i] > psd1[maxBin]) maxBin = i;
        Assert.Equal(64.0, freqs1[maxBin], 1e-6);

        // Welch with overlap = 0 and two-sided
        const int segLen = 128;
        double[] wSeg = new double[segLen];
        WindowFunctions.Hann(wSeg);
        int wBins = SpectralAnalysis.GetBinCount(segLen, oneSided: false);
        double[] wf = new double[wBins];
        double[] wp = new double[wBins];
        Assert.Equal(wBins, SpectralAnalysis.Welch(signal, fs, segLen, overlap: 0, wSeg, wf, wp, detrendMean: false, oneSided: false));

        // Guard clauses
        Assert.Throws<ArgumentOutOfRangeException>(() => SpectralAnalysis.GetBinCount(0));
        Assert.Throws<ArgumentException>(() => SpectralAnalysis.Periodogram(Span<double>.Empty, fs, winFull, freqs1, psd1));
        Assert.Throws<ArgumentOutOfRangeException>(() => SpectralAnalysis.Periodogram(signal, 0.0, winFull, freqs1, psd1));
        Assert.Throws<ArgumentException>(() => SpectralAnalysis.Periodogram(signal, fs, new double[4], freqs1, psd1));
        Assert.Throws<ArgumentException>(() => SpectralAnalysis.Periodogram(signal, fs, winFull, new double[4], psd1));

        Assert.Throws<ArgumentException>(() => SpectralAnalysis.Welch(Span<double>.Empty, fs, segLen, 0, wSeg, wf, wp));
        Assert.Throws<ArgumentOutOfRangeException>(() => SpectralAnalysis.Welch(signal, 0.0, segLen, 0, wSeg, wf, wp));
        Assert.Throws<ArgumentOutOfRangeException>(() => SpectralAnalysis.Welch(signal, fs, n + 1, 0, wSeg, wf, wp));
        Assert.Throws<ArgumentOutOfRangeException>(() => SpectralAnalysis.Welch(signal, fs, segLen, segLen, wSeg, wf, wp));
        Assert.Throws<ArgumentException>(() => SpectralAnalysis.Welch(signal, fs, segLen, 0, new double[4], wf, wp));
        Assert.Throws<ArgumentException>(() => SpectralAnalysis.Welch(signal, fs, segLen, 0, wSeg, new double[2], wp));
    }

    [Fact]
    public void PeakFinder_CoversPlateausEmptySmallAndGuards()
    {
        Assert.Empty(PeakFinder.FindPeaks([1.0, 2.0]));
        Assert.Empty(PeakFinder.FindPeaks([1.0, 2.0, 3.0])); // monotone increasing, no local max

        // Flat plateau peak midpoint at index 3
        double[] plateau = [0.0, 2.0, 5.0, 5.0, 5.0, 1.0, 0.0, 3.0, 0.0];
        PeakResult[] peaks = PeakFinder.FindPeaks(plateau, minHeight: 2.0, minDistance: 2, minProminence: 4.0);
        Assert.Single(peaks);
        Assert.Equal(3, peaks[0].Index);

        Assert.Throws<ArgumentOutOfRangeException>(() => PeakFinder.FindPeaks(plateau, minDistance: 0));
        Assert.Throws<ArgumentException>(() => PeakFinder.FindPeaks(plateau, new PeakResult[1], minDistance: 1));
    }

    [Fact]
    public void SignalHotPaths_AllocateZeroBytesInSteadyState()
    {
        double[] re = new double[512];
        double[] im = new double[512];
        for (int i = 0; i < re.Length; i++) re[i] = Math.Sin(i * 0.1);

        Fft.Forward(re, im);
        Fft.Inverse(re, im);
        Assert.Equal(0L, MeasureAllocBytes(() => { Fft.Forward(re, im); Fft.Inverse(re, im); }));

        double[] reB = new double[300];
        double[] imB = new double[300];
        Fft.Forward(reB, imB);
        Fft.Inverse(reB, imB);
        Assert.Equal(0L, MeasureAllocBytes(() => { Fft.Forward(reB, imB); Fft.Inverse(reB, imB); }));

        double[] sig = new double[1024];
        double[] kernel = new double[31];
        double[] dst = new double[1024];
        for (int i = 0; i < sig.Length; i++) sig[i] = i * 0.01;
        for (int i = 0; i < kernel.Length; i++) kernel[i] = 1.0 / kernel.Length;

        DigitalFilters.FirConvolve(sig, kernel, dst);
        Assert.Equal(0L, MeasureAllocBytes(() => DigitalFilters.FirConvolve(sig, kernel, dst)));

        BiquadSection[] sos = DigitalFilters.ButterworthLowPass(4, 50.0, 1000.0);
        DigitalFilters.ApplyBiquadCascade(sig, sos, dst);
        DigitalFilters.FiltFilt(sig, sos, dst);
        Assert.Equal(0L, MeasureAllocBytes(() =>
        {
            DigitalFilters.ApplyBiquadCascade(sig, sos, dst);
            DigitalFilters.FiltFilt(sig, sos, dst);
        }));
    }

    private static long MeasureAllocBytes(Action action)
    {
        long before = GC.GetAllocatedBytesForCurrentThread();
        action();
        long after = GC.GetAllocatedBytesForCurrentThread();
        return after - before;
    }
}
