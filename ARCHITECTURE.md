# Architecture Specification: Glacier.Sci
**DMC:** DMC-GLACIER-SCI-040-001  
**Standard:** Arc42 Version 8.2  

## 1. Introduction and Goals

`Glacier.Sci` delivers a pure C# .NET 10 scientific computing library covering signal processing, statistics, optimization, quadrature, ODE integration, interpolation, sparse solvers, and special functions. It replaces external Python and native C dependencies with deterministic, SIMD-vectorized, Native AOT-compatible managed kernels.

| Priority | Quality Goal | Engineering Target | Verification Method |
| :--- | :--- | :--- | :--- |
| **1** | Zero Steady-State Allocation | 0 B managed allocation on FFT, SIMD stats, SpMV, and FIR hot paths | `GC.GetAllocatedBytesForCurrentThread()` tests |
| **2** | Hardware SIMD Throughput | `Vector512<double>`, `Vector256<double>`, and `Vector128<double>` dispatch with scalar fallback | BenchmarkDotNet and release timing probes |
| **3** | Numerical Precision | IEEE-754 double precision matching analytical references to 1e-10 or tighter | Analytical xUnit verification suite |
| **4** | Native AOT & Zero Dependencies | Zero upstream NuGet packages and clean trimming analysis | `IsAotCompatible=true` and `TreatWarningsAsErrors=true` |

| Stakeholder | Role | Primary Concern |
| :--- | :--- | :--- |
| Quant and ML Engineers | Library Consumers | Numerical accuracy, zero GC pauses, and deterministic latency |
| Notebook and Studio Teams | Ecosystem Integrators | Clean span and array APIs with Native AOT compatibility |
| Maintainers | Core Authors | Modular namespaces, zero external bloat, and full test coverage |

## 2. Architecture Constraints

- **Runtime and Language:** Pure C# on `.NET 10`, with `Nullable` enabled, `AllowUnsafeBlocks` enabled, `IsAotCompatible` set to `true`, and `TreatWarningsAsErrors` set to `true`.
- **Zero External Dependencies:** The library project references zero third-party or upstream NuGet packages.
- **Central Package Management:** All test and benchmark dependencies inherit versions from `Directory.Packages.props`.
- **Platform Support:** Runs on Windows 11 x64, Linux x64, and macOS Apple Silicon ARM64 with automatic SIMD width selection.

## 3. Context and Scope

`Glacier.Sci` operates as a Tier 2 foundational compute library inside the Glacier .NET 10 ecosystem. Host applications, interactive notebooks, and domain services call `Glacier.Sci` directly over contiguous `Span<double>` and `ReadOnlySpan<double>` memory views.

```mermaid
%%{init: {'theme': 'dark', 'themeVariables': { 'darkMode': true }}}%%
flowchart TD
    User["Developer / Quant Engineer"] -->|Calls Span & Solver APIs| Sci["Glacier.Sci\n(Pure .NET 10 Scientific Kernels)"]
    Notebook["Glacier.Notebook\n(Interactive C# Kernel)"] -->|Runs Scientific Workflows| Sci
    Polaris["Glacier.Polaris\n(Columnar DataFrames)"] -->|Exposes Contiguous Double Columns| Sci
    Plot["Glacier.Plot\n(High-Speed Charting)"] -->|Renders Spectra & ODE Curves| Sci
    Cpu["CPU Hardware\n(AVX-512 / AVX2 / ARM Neon)"] -->|Executes Vector Intrinsics| Sci

    style Sci fill:#1f6feb,stroke:#58a6ff,stroke-width:2px,color:#ffffff
    style Notebook fill:#1f6feb,stroke:#58a6ff,stroke-width:2px,color:#ffffff
    style Polaris fill:#238636,stroke:#3fb950,stroke-width:2px,color:#ffffff
    style Plot fill:#8957e5,stroke:#bc8cff,stroke-width:2px,color:#ffffff
    style Cpu fill:#8957e5,stroke:#bc8cff,stroke-width:2px,color:#ffffff
    style User fill:#30363d,stroke:#8b949e,stroke-width:2px,color:#ffffff
```

## 4. Solution Strategy

- **Contiguous Span Contracts:** Hot-path routines accept `ReadOnlySpan<double>` and write into caller-owned `Span<double>` buffers.
- **Pooled Scratch Buffers:** Multi-pass routines rent temporary arrays from `ArrayPool<double>.Shared` and return them inside `finally` blocks.
- **Hierarchical SIMD Dispatch:** Internal helpers select `Vector512<double>`, `Vector256<double>`, `Vector128<double>`, or unrolled scalar tails at JIT compile time.
- **Flat Sparse Storage:** `CsrMatrix` and `CscMatrix` store only three primitive arrays (`Values`, index array, pointer array) with zero per-node objects.

## 5. Building Block View

### Level 2 Container Diagram

```mermaid
%%{init: {'theme': 'dark', 'themeVariables': { 'darkMode': true }}}%%
flowchart TD
    subgraph SciPkg["Glacier.Sci Assembly (Level 2 Container)"]
        Special["Special\n(Erf, Gamma, Beta, Bessel)"]
        Signal["Signal\n(FFT, Filters, Welch, Peaks)"]
        Stats["Stats\n(SIMD Stats, Distributions, Tests)"]
        Optimize["Optimize\n(L-BFGS, Brent, LM, Newton)"]
        Integrate["Integrate\n(G7-K15, RK4, RK45)"]
        Interpolate["Interpolate\n(Spline, PCHIP, Akima)"]
        Sparse["Sparse\n(CSR, CSC, CG, BiCGSTAB)"]
        Simd["Internal.SimdOps\n(Vector512 / 256 / 128 Kernels)"]
    end

    Signal -->|Uses I0 & SimdOps| Special
    Signal --> Simd
    Stats -->|Uses Gamma, Beta, Erf| Special
    Stats --> Simd
    Optimize --> Simd
    Integrate --> Simd
    Sparse --> Simd

    style Special fill:#1f6feb,stroke:#58a6ff,stroke-width:2px,color:#ffffff
    style Signal fill:#1f6feb,stroke:#58a6ff,stroke-width:2px,color:#ffffff
    style Stats fill:#1f6feb,stroke:#58a6ff,stroke-width:2px,color:#ffffff
    style Optimize fill:#1f6feb,stroke:#58a6ff,stroke-width:2px,color:#ffffff
    style Integrate fill:#1f6feb,stroke:#58a6ff,stroke-width:2px,color:#ffffff
    style Interpolate fill:#238636,stroke:#3fb950,stroke-width:2px,color:#ffffff
    style Sparse fill:#238636,stroke:#3fb950,stroke-width:2px,color:#ffffff
    style Simd fill:#8957e5,stroke:#bc8cff,stroke-width:2px,color:#ffffff
```

### Level 3 Component Diagram (Sparse and Signal Pipelines)

```mermaid
%%{init: {'theme': 'dark', 'themeVariables': { 'darkMode': true }}}%%
flowchart TD
    subgraph Internals["Zero-Alloc Execution Internals (Level 3 Component)"]
        FftEngine["Fft\n(Radix-2 In-Place + Bluestein)"]
        Biquad["DigitalFilters\n(Biquad Cascade + FiltFilt)"]
        Csr["CsrMatrix\n(AVX-512 / AVX2 Gather SpMV)"]
        Pool["ArrayPool<double>.Shared\n(Zero-Alloc Scratch Workspace)"]
        Fallback["Scalar Tail & Non-AVX2 Path\n(Portable Fallback)"]
    end

    FftEngine -->|Power-of-2 Direct| FftEngine
    FftEngine -->|Arbitrary Length Scratch| Pool
    Biquad -->|Edge Reflection Pad| Pool
    Csr -->|AVX2 / AVX-512 Supported| Csr
    Csr -->|Unsupported CPU| Fallback

    style FftEngine fill:#1f6feb,stroke:#58a6ff,stroke-width:2px,color:#ffffff
    style Biquad fill:#1f6feb,stroke:#58a6ff,stroke-width:2px,color:#ffffff
    style Csr fill:#8957e5,stroke:#bc8cff,stroke-width:2px,color:#ffffff
    style Pool fill:#238636,stroke:#3fb950,stroke-width:2px,color:#ffffff
    style Fallback fill:#da3633,stroke:#f85149,stroke-width:2px,color:#ffffff
```

> **Visual Metaphor:** `CsrMatrix` stores sparse entries like a compact railroad timetable. Instead of keeping an empty seat chart for every station pair, it packs all active departures into one flat `Values` lane and marks where each row starts in `RowPointers`.
>
> **Scientific Citations:**
> 1. Cooley, J. W., & Tukey, J. W. (1965). *An algorithm for the machine calculation of complex Fourier series.* Mathematics of Computation, 19(90), 297-301. [https://doi.org/10.1090/S0025-5718-1965-0178586-1](https://doi.org/10.1090/S0025-5718-1965-0178586-1)
> 2. Dormand, J. R., & Prince, P. J. (1980). *A family of embedded Runge-Kutta formulae.* Journal of Computational and Applied Mathematics, 6(1), 19-26. [https://doi.org/10.1016/0771-050X(80)90013-3](https://doi.org/10.1016/0771-050X(80)90013-3)

### Level 4 Code and Struct Memory Layout

```mermaid
classDiagram
    direction TB
    class CsrMatrix {
        +int Rows : 4 Bytes
        +int Cols : 4 Bytes
        +double[] Values : Contiguous NNZ Array
        +int[] ColIndices : Contiguous NNZ Array
        +int[] RowPointers : Rows + 1 Offsets
        -- Zero Per-Node Object Overhead --
    }
    class BiquadSection {
        +double B0 : 8 Bytes (Offset 0)
        +double B1 : 8 Bytes (Offset 8)
        +double B2 : 8 Bytes (Offset 16)
        +double A1 : 8 Bytes (Offset 24)
        +double A2 : 8 Bytes (Offset 32)
        -- Value-Type Struct: 40 Bytes --
    }
```

## 6. Runtime View

```mermaid
sequenceDiagram
    participant Caller as Application Caller
    participant Solver as IterativeSolvers.ConjugateGradient
    participant Pool as ArrayPool<double>.Shared
    participant Matrix as CsrMatrix.Multiply

    Caller->>Solver: Pass CsrMatrix A, b, and preallocated x
    Solver->>Pool: Rent 5 contiguous work vectors
    Solver->>Matrix: Compute initial residual r = b - A*x
    loop Until ||r|| <= tolerance
        Solver->>Matrix: Compute Ap = A * p (AVX2/AVX-512 Gather)
        Solver->>Solver: Update x and r via SimdOps.Axpy
    end
    Solver->>Pool: Return pooled arrays in finally block
    Solver-->>Caller: Return IterativeSolveStatus (0 B steady-state)
```

## 7. Deployment View

- **Minimum Tier:** Any 64-bit CPU supporting `.NET 10` (`Vector128<double>` or scalar fallback).
- **Recommended Tier:** x64 CPU with `AVX2` and `FMA` or `AVX-512F` for 4-wide and 8-wide double-precision vector throughput.
- **Packaging:** Ships as a single self-contained IL and Native AOT-compatible assembly (`Glacier.Sci.dll`).

## 8. Cross-Cutting Concepts

- **Zero-Allocation Hot Paths:** Power-of-2 `Fft.Forward`, `DescriptiveStats`, `DigitalFilters.FirConvolve`, and `CsrMatrix.Multiply` allocate zero bytes. Pooled algorithms reach 0 B steady-state allocation after initial warmup.
- **SIMD Kernel Selection:** `SimdOps` inspects `Vector512.IsHardwareAccelerated`, `Vector256.IsHardwareAccelerated`, and `Vector128.IsHardwareAccelerated` so the JIT eliminates dead branches.
- **Numerical Stability:** Two-pass centered variance avoids catastrophic cancellation, and Cody's rational Chebyshev approximation preserves tail precision in `Erfc`.

## 9. Architecture Decisions (ADRs)

- **ADR-001: Split Real/Imaginary Spans alongside Complex Overloads in FFT.** Split spans enable direct vector operations and zero-copy interop with columnar data buffers.
- **ADR-002: Flat Primitive CSR/CSC Arrays over Dictionary or Linked-List Matrices.** Three flat primitive arrays preserve cache locality and allow hardware SIMD gather instructions.
- **ADR-003: Cody Rational Approximation and Lanczos Series for Special Functions.** Pure managed rational approximations achieve 1e-13 to 1e-15 accuracy without calling native `libm` or `cephes` DLLs.

## 10. Quality Requirements

| Quality Metric | Target | Verified Implementation |
| :--- | :--- | :--- |
| Steady-State Heap Allocation (FFT, Stats, SpMV, FIR) | `0 B` | Explicit `GC.GetAllocatedBytesForCurrentThread()` tests |
| Analytical Accuracy (Special, Distributions, Quadrature, ODE) | `< 1e-10` error | xUnit validation against closed-form solutions |
| Compiler and Trimming Hygiene | `0` warnings | `TreatWarningsAsErrors=true` and `IsAotCompatible=true` |

## 11. Risks and Technical Debt

- **Stiff ODE Systems:** Explicit `Rk45` steps shrink on stiff equations. Add an implicit Radau or BDF solver if stiff chemical kinetics become a primary workload.
- **Direct Sparse Factorization:** Iterative CG and BiCGSTAB target large diagonally dominant or SPD systems. Add sparse LU or Cholesky only if direct indefinite solves are requested.

## 12. Glossary

| Term | Definition |
| :--- | :--- |
| **Biquad Section** | Second-order IIR digital filter block with three numerator and two normalized denominator coefficients. |
| **Bluestein Algorithm** | Chirp-z transform reformulating an arbitrary-length DFT into a power-of-2 linear convolution. |
| **CSR / CSC** | Compressed Sparse Row and Compressed Sparse Column flat-array matrix storage formats. |
| **FSAL** | First Same As Last optimization reusing the final stage derivative of Dormand-Prince RK45 for the next step. |
| **PCHIP** | Piecewise Cubic Hermite Interpolating Polynomial that preserves data monotonicity without overshoot. |
| **SpMV** | Sparse matrix-vector multiplication (`y = A * x`). |
