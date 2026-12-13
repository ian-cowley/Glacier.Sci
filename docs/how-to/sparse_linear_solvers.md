# How-To: Sparse Linear Solvers

Use this guide to build flat CSR/CSC matrices and solve large sparse linear systems.

## Prerequisites

- Collect non-zero matrix entries as parallel `rowIndices`, `colIndices`, and `values` spans.
- Pre-allocate solution and right-hand-side vectors.

## Build and Multiply a CSR Matrix

1. Call `CsrMatrix.FromTriplets(rows, cols, rowIdx, colIdx, values)`.
2. Call `matrix.Multiply(x, y)` to compute `y = A * x` with zero allocations.
3. Call `matrix.ToCsc()` if your downstream workflow needs column-major sparse access.

## Solve Large Linear Systems with Zero Steady-State Allocation

1. Pre-allocate the solution buffer `x` and clear or initialize it with an initial guess.
2. If `A` is symmetric positive-definite, call `IterativeSolvers.ConjugateGradient(a, b, x)`.
3. If `A` is non-symmetric, call `IterativeSolvers.BiCgStab(a, b, x)`.

```csharp
Array.Clear(x);
IterativeSolveStatus status = IterativeSolvers.ConjugateGradient(
    csrMatrix, rhs, x, tolerance: 1e-10, useJacobiPreconditioner: true);
```

> [!NOTE]
> Both iterative solvers rent temporary Krylov vectors from `ArrayPool<double>.Shared` and return them before exiting.
