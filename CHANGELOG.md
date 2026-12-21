# Changelog

All notable changes to `Glacier.Sci` are documented here.

## v1.1.0 (2026-12-21)

- Added ARM64 NEON (`AdvSimd.Arm64`) SIMD hot path using `FusedMultiplyAdd` for `CsrMatrix` sparse matrix-vector multiplication, with Apple M6 parity tests (`Arm64NeonParityTests.cs`).
- Apple M6 NEON benchmark (`.NET 10.0.16`, `macOS 27.3.0`): `csr_matrix_multiply` (`4096x4096`, `nnz=167,936`, `1.00%` density) at `0.0864 ms` median (`3.887 GFLOPS`, `24.27 GB/s`).
