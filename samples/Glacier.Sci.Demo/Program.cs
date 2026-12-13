using System;
using Glacier.Sci.Signal;
using Glacier.Sci.Stats;

const int n = 1024;
const double fs = 500.0;

double[] noisy = new double[n];
double[] clean = new double[n];
double[] fftReal = new double[n];
double[] fftImag = new double[n];

for (int i = 0; i < n; i++)
{
    double t = i / fs;
    noisy[i] = Math.Sin(2.0 * Math.PI * 5.0 * t) + 0.35 * Math.Sin(2.0 * Math.PI * 120.0 * t);
}

BiquadSection[] sos = DigitalFilters.ButterworthLowPass(4, cutoffHz: 20.0, sampleRateHz: fs);

// Warm up JIT before checking steady-state allocations
DigitalFilters.FiltFilt(noisy, sos, clean);
double mean = DescriptiveStats.Mean(clean);
double std = DescriptiveStats.StdDev(clean);
Array.Copy(clean, fftReal, n);
Fft.Forward(fftReal, fftImag);

long beforeBytes = GC.GetAllocatedBytesForCurrentThread();
double steadyMean = DescriptiveStats.Mean(clean);
double steadyStd = DescriptiveStats.StdDev(clean);
Array.Clear(fftImag);
Array.Copy(clean, fftReal, n);
Fft.Forward(fftReal, fftImag);
long steadyAlloc = GC.GetAllocatedBytesForCurrentThread() - beforeBytes;

double[] control = [4.9, 5.1, 5.0, 4.8, 5.2, 5.0];
double[] treated = [6.1, 6.4, 5.9, 6.2, 6.3, 6.0];
HypothesisTestResult welch = HypothesisTests.WelchTTest(control, treated);

Console.WriteLine($"Filtered signal: Mean={steadyMean:F5}, StdDev={steadyStd:F5}");
Console.WriteLine($"Steady-state Stats + Radix-2 FFT alloc: {steadyAlloc} B");
Console.WriteLine($"Welch t-test: t={welch.Statistic:F3}, p={welch.PValue:E2}, df={welch.DegreesOfFreedom:F2}");
