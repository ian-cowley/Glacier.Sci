# Tutorial 01: Getting Started with Glacier.Sci

This tutorial walks you through creating a small scientific pipeline in `.NET 10` using `Glacier.Sci`.

## What You Build

You generate a noisy sine wave, remove high-frequency noise, detect peaks, and compute summary statistics.

## Step 1: Create the Project

1. Open a terminal in your workspace directory.
2. Create a new console project.
3. Add a reference to `Glacier.Sci.csproj`.

```powershell
dotnet new console -n SciQuickstart
dotnet add SciQuickstart reference ../Glacier.Sci/src/Glacier.Sci/Glacier.Sci.csproj
```

## Step 2: Generate a Noisy Signal

1. Open `Program.cs` in your editor.
2. Create arrays for time samples and a 5 Hz plus 120 Hz signal.

```csharp
using Glacier.Sci.Signal;
using Glacier.Sci.Stats;

const double fs = 500.0;
const int n = 500;
double[] signal = new double[n];

for (int i = 0; i < n; i++)
{
    double t = i / fs;
    signal[i] = Math.Sin(2.0 * Math.PI * 5.0 * t) + 0.4 * Math.Sin(2.0 * Math.PI * 120.0 * t);
}
```

## Step 3: Filter and Inspect the Signal

1. Design a 4th-order Butterworth low-pass filter at 20 Hz.
2. Filter the signal with zero phase delay using `DigitalFilters.FiltFilt`.
3. Detect local maxima with `PeakFinder.FindPeaks`.
4. Compute the filtered signal mean and standard deviation.

```csharp
BiquadSection[] sos = DigitalFilters.ButterworthLowPass(4, cutoffHz: 20.0, sampleRateHz: fs);
double[] clean = new double[n];
DigitalFilters.FiltFilt(signal, sos, clean);

PeakResult[] peaks = PeakFinder.FindPeaks(clean, minHeight: 0.5, minDistance: 20);
double mean = DescriptiveStats.Mean(clean);
double std = DescriptiveStats.StdDev(clean);

Console.WriteLine($"Peaks: {peaks.Length}, Mean: {mean:F4}, StdDev: {std:F4}");
```

## Step 4: Run the Program

1. Run `dotnet run -c Release` in the terminal (or run the bundled demo: `dotnet run --project samples/Glacier.Sci.Demo/Glacier.Sci.Demo.csproj -c Release`).
2. Confirm that the output reports 5 peaks near unit height and a near-zero mean.

## Next Steps

- Read [Signal Filtering and FFT](../../docs/how-to/signal_filtering_and_fft.md) for spectral PSD recipes.
- Read [Zero-Allocation SIMD Stats](../../docs/how-to/zero_allocation_simd_stats.md) for allocation-free loops.
