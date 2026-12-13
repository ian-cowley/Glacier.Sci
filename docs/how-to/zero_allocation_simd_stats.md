# How-To: Zero-Allocation SIMD Statistics

Use this guide to compute moments, quantiles, and standardized z-scores with zero GC pressure.

## Prerequisites

- Store numeric series in contiguous `double[]` arrays or `Span<double>` slices.
- Pre-allocate destination buffers for element-wise transforms such as `ZScore`.

## Compute Descriptive Moments

1. Pass `ReadOnlySpan<double>` directly to `DescriptiveStats.Mean`, `Variance`, `Skewness`, or `Kurtosis`.
2. Reuse the same pre-allocated `destination` span when calling `DescriptiveStats.ZScore`.

```csharp
double mean = DescriptiveStats.Mean(values);
double variance = DescriptiveStats.Variance(values, ddof: 1);
DescriptiveStats.ZScore(values, destination, ddof: 0);
```

## Compute Quantiles Without Mutating Input

1. Call `DescriptiveStats.Median(values)` or `DescriptiveStats.Quantile(values, 0.95)`.
2. If you can mutate the input span, call `DescriptiveStats.QuantileInPlace(mutableSpan, 0.95)` for 0 B cold-start allocation.

## Control False Discovery Rate

1. Allocate an `adjustedPValues` span matching your p-value count.
2. Call `HypothesisTests.BenjaminiHochbergFdr(rawPValues, adjustedPValues)`.
