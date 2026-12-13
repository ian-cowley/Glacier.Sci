# How-To: Signal Filtering and Spectral Analysis

Use this guide to run zero-allocation FFT transforms, FIR filters, IIR filters, and Welch PSD estimation.

## Prerequisites

- Reference `Glacier.Sci` and import `Glacier.Sci.Signal`.
- Pre-allocate input and output buffers before entering tight loops.

## Compute an In-Place FFT

1. Prepare split `real` and `imag` spans of equal length.
2. Call `Fft.Forward(real, imag)` to transform into the frequency domain.
3. Call `Fft.Inverse(real, imag)` to transform back to the time domain.

> [!NOTE]
> Power-of-2 lengths use in-place Radix-2 with strictly 0 B heap allocation.
> Arbitrary lengths use Bluestein's algorithm with pooled arrays from `ArrayPool<double>.Shared`.

## Estimate Power Spectral Density with Welch

1. Fill a window buffer using `WindowFunctions.Hann`.
2. Allocate `frequencies` and `psd` spans of length `SpectralAnalysis.GetBinCount(segmentLength)`.
3. Call `SpectralAnalysis.Welch` with your chosen segment length and overlap.

```csharp
int segLen = 256;
double[] window = new double[segLen];
WindowFunctions.Hann(window);

int bins = SpectralAnalysis.GetBinCount(segLen);
double[] freqs = new double[bins];
double[] psd = new double[bins];
SpectralAnalysis.Welch(signal, sampleRateHz: 512.0, segLen, overlap: 128, window, freqs, psd);
```

## Apply a Causal FIR Filter

1. Prepare your impulse-response `kernel` span.
2. Call `DigitalFilters.FirConvolve(signal, kernel, destination)` with zero heap allocations.
