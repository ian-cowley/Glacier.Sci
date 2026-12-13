# Architecture Rationale: Glacier.Sci

This document explains the memory layout, SIMD dispatch, and numerical trade-offs behind `Glacier.Sci`.

## Why Span Contracts Replace Array Allocations

Scientific pipelines frequently run inside tight simulation loops or real-time telemetry callbacks. Allocating temporary arrays on every FFT frame or vector variance triggers Gen0 and Large Object Heap garbage collection pauses. Accepting `ReadOnlySpan<double>` and writing into caller-owned `Span<double>` buffers keeps hot paths completely free of heap allocations.

When an algorithm requires multi-pass scratch space (such as Bluestein FFT or `FiltFilt` edge reflection), it rents contiguous buffers from `ArrayPool<double>.Shared` and returns them inside a `finally` block. After pool warmup, steady-state execution allocates zero bytes.

## Why Split Real/Imaginary Spans Complement `Complex`

Interleaved `Complex` arrays separate real and imaginary components across alternating 64-bit lanes. Loading split `real` and `imag` spans allows `SimdOps` to apply `Vector512<double>` and `Vector256<double>` arithmetic directly across 8 or 4 real elements without shuffle overhead. Providing both split-span and `Span<Complex>` overloads supports both high-throughput columnar engines and standard .NET numeric code.

## Why Flat Primitive Arrays Power Sparse Matrices

Graph-based or dictionary-based sparse matrices scatter node objects across the managed heap and defeat CPU prefetching. `CsrMatrix` and `CscMatrix` store only three contiguous primitive arrays (`Values`, index array, and pointer array). This layout enables hardware `Avx2.GatherVector256` instructions inside `CsrMatrix.Multiply` while keeping the object graph trivial for Native AOT trimming.

## Why Pure Managed Special Functions Matter

Binding native C libraries like `libm` or `SciPy` wrappers introduces platform-specific packaging, P/Invoke overhead, and Native AOT linking friction. `Glacier.Sci` implements Cody's rational approximations, Lanczos `LogGamma`, Bessel Taylor series, and Lentz continued fractions directly in C#. These pure managed routines deliver 1e-13 to 1e-15 accuracy across Windows, Linux, and macOS with zero native dependencies.
