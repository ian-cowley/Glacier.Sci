# Changelog

All notable changes to `Glacier.Sci` are documented here.

## v1.2.0 (2026-12-31)

- **Wi-Fi CSI/SAR 3D Bounce Imager & Gimbal CAD (`PR #28`):** Added `Glacier.Sci.RfImaging` pure `.NET 10` Native AOT engine (`Esp32CsiFrame` zero-regex parser, `CsiPhaseCalibrator` CFO/SFO unwrapping + conjugate reference calibration [`+38.91 dB` SNR], SIMD `WifiSar3DReconstructor` backprojection [`8.3 cm` fine 3D error], OBJ/PLY/PNG `SarExporters`) plus 31-part watertight Sculta 5 GHz ESP32-C5 pan-tilt gimbal CAD (`0` lint warnings).
- *(Also added symplectic integrators, FTLE/Lyapunov scanner, and CSD estimator on `2026-12-25` in `PR #25`.)*

## v1.1.0 (2026-12-21)

- Added ARM64 NEON (`AdvSimd.Arm64`) SIMD hot path using `FusedMultiplyAdd` for `CsrMatrix` sparse matrix-vector multiplication, with Apple M6 parity tests (`Arm64NeonParityTests.cs`).
- Apple M6 NEON benchmark (`.NET 10.0.16`, `macOS 27.3.0`): `csr_matrix_multiply` (`4096x4096`, `nnz=167,936`, `1.00%` density) at `0.0864 ms` median (`3.887 GFLOPS`, `24.27 GB/s`).
