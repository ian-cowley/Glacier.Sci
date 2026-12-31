using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

namespace Glacier.Sci.RfImaging;

/// <summary>
/// 3D voxel grid specification for Wi-Fi SAR backprojection reconstruction.
/// </summary>
public sealed record SarGridSpec(
    Vector3 MinBounds,
    Vector3 MaxBounds,
    int Nx,
    int Ny,
    int Nz)
{
    public int TotalVoxels => Nx * Ny * Nz;

    public float StepX => Nx > 1 ? (MaxBounds.X - MinBounds.X) / (Nx - 1) : 0f;
    public float StepY => Ny > 1 ? (MaxBounds.Y - MinBounds.Y) / (Ny - 1) : 0f;
    public float StepZ => Nz > 1 ? (MaxBounds.Z - MinBounds.Z) / (Nz - 1) : 0f;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector3 VoxelCenter(int ix, int iy, int iz) => new(
        MinBounds.X + ix * StepX,
        MinBounds.Y + iy * StepY,
        MinBounds.Z + iz * StepZ);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public int FlatIndex(int ix, int iy, int iz) => (iz * Ny + iy) * Nx + ix;
}

/// <summary>
/// Options controlling SAR backprojection geometry and execution.
/// </summary>
public sealed record SarReconstructOptions(
    bool IsMonostaticTwoWay = true,
    Vector3? BistaticTxPosition = null,
    bool EnableDirectionalBeamWeighting = true,
    bool UseParallelSlices = true,
    int SubcarrierStride = 1);

/// <summary>
/// Single localized RF reflector peak extracted from a reconstructed <see cref="SarVolume3D"/>.
/// </summary>
public sealed record SarPeak(Vector3 Position, float Intensity, int Ix, int Iy, int Iz);

/// <summary>
/// Reconstructed 3D Wi-Fi SAR bounce-intensity voxel volume.
/// </summary>
public sealed class SarVolume3D
{
    public SarGridSpec Grid { get; }
    public float[] Intensity { get; }
    public float PeakValue { get; }
    public Vector3 PeakPosition { get; }
    public float NoiseFloor { get; }
    public float SnrDb { get; }

    public SarVolume3D(SarGridSpec grid, float[] intensity)
    {
        ArgumentNullException.ThrowIfNull(grid);
        ArgumentNullException.ThrowIfNull(intensity);
        if (intensity.Length != grid.TotalVoxels)
        {
            throw new ArgumentException($"Intensity length ({intensity.Length}) does not match grid total ({grid.TotalVoxels}).");
        }

        Grid = grid;
        Intensity = intensity;

        float peak = 0f;
        int peakIdx = 0;
        for (int i = 0; i < intensity.Length; i++)
        {
            float v = intensity[i];
            if (v > peak)
            {
                peak = v;
                peakIdx = i;
            }
        }

        PeakValue = peak;
        int ix = peakIdx % grid.Nx;
        int rem = peakIdx / grid.Nx;
        int iy = rem % grid.Ny;
        int iz = rem / grid.Ny;
        PeakPosition = grid.VoxelCenter(ix, iy, iz);

        // Estimate noise floor from median intensity (robust to sparse bright reflectors).
        float[] copy = new float[intensity.Length];
        Array.Copy(intensity, copy, intensity.Length);
        Array.Sort(copy);
        float median = copy.Length > 0 ? copy[copy.Length / 2] : 1e-6f;
        NoiseFloor = MathF.Max(median, 1e-6f);
        SnrDb = 20f * MathF.Log10(MathF.Max(peak, 1e-6f) / NoiseFloor);
    }

    /// <summary>
    /// Extracts up to <paramref name="maxPeaks"/> non-maximum-suppressed local 3D peaks.
    /// </summary>
    public List<SarPeak> ExtractLocalPeaks(
        int maxPeaks = 5,
        float minRelativeThreshold = 0.45f,
        float minSeparationMeters = 0.25f)
    {
        var candidates = new List<SarPeak>();
        float threshold = PeakValue * minRelativeThreshold;
        int nx = Grid.Nx;
        int ny = Grid.Ny;
        int nz = Grid.Nz;

        for (int iz = 0; iz < nz; iz++)
        {
            for (int iy = 0; iy < ny; iy++)
            {
                for (int ix = 0; ix < nx; ix++)
                {
                    float val = Intensity[Grid.FlatIndex(ix, iy, iz)];
                    if (val < threshold) continue;

                    bool isLocalMax = true;
                    for (int dz = -1; dz <= 1 && isLocalMax; dz++)
                    {
                        int z2 = iz + dz;
                        if ((uint)z2 >= (uint)nz) continue;
                        for (int dy = -1; dy <= 1 && isLocalMax; dy++)
                        {
                            int y2 = iy + dy;
                            if ((uint)y2 >= (uint)ny) continue;
                            for (int dx = -1; dx <= 1; dx++)
                            {
                                if (dx == 0 && dy == 0 && dz == 0) continue;
                                int x2 = ix + dx;
                                if ((uint)x2 >= (uint)nx) continue;
                                if (Intensity[Grid.FlatIndex(x2, y2, z2)] > val)
                                {
                                    isLocalMax = false;
                                    break;
                                }
                            }
                        }
                    }

                    if (isLocalMax)
                    {
                        candidates.Add(new SarPeak(Grid.VoxelCenter(ix, iy, iz), val, ix, iy, iz));
                    }
                }
            }
        }

        candidates.Sort((a, b) => b.Intensity.CompareTo(a.Intensity));
        var selected = new List<SarPeak>(Math.Min(maxPeaks, candidates.Count));
        float minSepSq = minSeparationMeters * minSeparationMeters;

        for (int i = 0; i < candidates.Count && selected.Count < maxPeaks; i++)
        {
            SarPeak p = candidates[i];
            bool tooClose = false;
            for (int j = 0; j < selected.Count; j++)
            {
                if (Vector3.DistanceSquared(p.Position, selected[j].Position) < minSepSq)
                {
                    tooClose = true;
                    break;
                }
            }
            if (!tooClose)
            {
                selected.Add(p);
            }
        }

        return selected;
    }
}

/// <summary>
/// Single pan-tilt antenna measurement ready for <see cref="WifiSar3DReconstructor"/>.
/// </summary>
public sealed record SarMeasurement(
    Vector3 AntennaPosition,
    Vector3 LookDirection,
    double CenterFrequencyHz,
    double SubcarrierSpacingHz,
    float[] SubcarrierRe,
    float[] SubcarrierIm,
    float BeamwidthSigmaRad = 0.55f)
{
    public static SarMeasurement FromCsiFrame(Esp32CsiFrame frame, float beamwidthSigmaRad = 0.55f)
    {
        float cosEl = MathF.Cos(frame.ElevationRad);
        Vector3 look = new(
            cosEl * MathF.Sin(frame.AzimuthRad),
            cosEl * MathF.Cos(frame.AzimuthRad),
            MathF.Sin(frame.ElevationRad));

        return new SarMeasurement(
            frame.AntennaPosition,
            Vector3.Normalize(look),
            frame.CenterFrequencyHz,
            frame.SubcarrierSpacingHz,
            frame.Real,
            frame.Imag,
            beamwidthSigmaRad);
    }
}

/// <summary>
/// SIMD-accelerated pure-.NET 10 3D Synthetic Aperture Radar (SAR) / matched-filter
/// backprojection reconstructor for pan-tilt ESP32-C5 Wi-Fi CSI sweeps.
/// Zero external dependencies, Native AOT compatible.
/// </summary>
public static class WifiSar3DReconstructor
{
    /// <summary>
    /// Reconstructs a 3D RF bounce intensity volume using SIMD-vectorized backprojection.
    /// </summary>
    public static SarVolume3D Reconstruct(
        SarGridSpec grid,
        IReadOnlyList<SarMeasurement> measurements,
        SarReconstructOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(grid);
        ArgumentNullException.ThrowIfNull(measurements);
        if (measurements.Count == 0)
        {
            return new SarVolume3D(grid, new float[grid.TotalVoxels]);
        }

        SarReconstructOptions opts = options ?? new SarReconstructOptions();
        int stride = Math.Max(1, opts.SubcarrierStride);
        int nx = grid.Nx;
        int ny = grid.Ny;
        int nz = grid.Nz;
        float stepX = grid.StepX;
        float stepY = grid.StepY;
        float stepZ = grid.StepZ;
        float minX = grid.MinBounds.X;
        float minY = grid.MinBounds.Y;
        float minZ = grid.MinBounds.Z;

        // Precompute wavenumber k_f = 2*pi*f/c and normalized unit look directions for fast inner loop.
        int mCount = measurements.Count;
        var posX = new float[mCount];
        var posY = new float[mCount];
        var posZ = new float[mCount];
        var lookX = new float[mCount];
        var lookY = new float[mCount];
        var lookZ = new float[mCount];
        var invTwoSigmaSq = new float[mCount];
        var kWaves = new float[mCount][];
        var measRe = new float[mCount][];
        var measIm = new float[mCount][];

        for (int m = 0; m < mCount; m++)
        {
            SarMeasurement meas = measurements[m];
            posX[m] = meas.AntennaPosition.X;
            posY[m] = meas.AntennaPosition.Y;
            posZ[m] = meas.AntennaPosition.Z;
            Vector3 look = meas.LookDirection.LengthSquared() > 1e-12f
                ? Vector3.Normalize(meas.LookDirection)
                : Vector3.UnitY;
            lookX[m] = look.X;
            lookY[m] = look.Y;
            lookZ[m] = look.Z;
            float sigma = MathF.Max(0.05f, meas.BeamwidthSigmaRad);
            invTwoSigmaSq[m] = 1f / (2f * sigma * sigma);

            int nSub = Math.Min(meas.SubcarrierRe.Length, meas.SubcarrierIm.Length);
            int packedCount = (nSub + stride - 1) / stride;
            var kw = new float[packedCount];
            var mr = new float[packedCount];
            var mi = new float[packedCount];
            double half = (nSub - 1) * 0.5;
            int outIdx = 0;
            for (int k = 0; k < nSub; k += stride)
            {
                double fk = meas.CenterFrequencyHz + (k - half) * meas.SubcarrierSpacingHz;
                kw[outIdx] = (float)(2.0 * Math.PI * fk / Esp32CsiFrame.SpeedOfLightMps);
                mr[outIdx] = meas.SubcarrierRe[k];
                mi[outIdx] = meas.SubcarrierIm[k];
                outIdx++;
            }
            kWaves[m] = kw;
            measRe[m] = mr;
            measIm[m] = mi;
        }

        // Precompute X coordinates for SIMD row loads.
        var xCoords = new float[nx];
        for (int ix = 0; ix < nx; ix++)
        {
            xCoords[ix] = minX + ix * stepX;
        }

        bool useMonostatic = opts.IsMonostaticTwoWay;
        Vector3 txPos = opts.BistaticTxPosition ?? Vector3.Zero;
        bool useBeam = opts.EnableDirectionalBeamWeighting;
        var intensity = new float[grid.TotalVoxels];

        void ComputeSlice(int iz)
        {
            float z = minZ + iz * stepZ;
            var accRe = new float[nx];
            var accIm = new float[nx];
            var accW = new float[nx];
            var distBuf = new float[nx];
            var weightBuf = new float[nx];

            for (int iy = 0; iy < ny; iy++)
            {
                float y = minY + iy * stepY;
                Array.Clear(accRe, 0, nx);
                Array.Clear(accIm, 0, nx);
                Array.Clear(accW, 0, nx);

                for (int m = 0; m < mCount; m++)
                {
                    float mx = posX[m];
                    float my = posY[m];
                    float mz = posZ[m];
                    float dz = z - mz;
                    float dy = y - my;
                    float dyzSq = dy * dy + dz * dz;
                    float lx = lookX[m];
                    float ly = lookY[m];
                    float lz = lookZ[m];
                    float inv2s = invTwoSigmaSq[m];
                    float dotYZ = dy * ly + dz * lz;

                    float txDy = y - txPos.Y;
                    float txDz = z - txPos.Z;
                    float txDyzSq = txDy * txDy + txDz * txDz;

                    // Vectorized distance & directional patch antenna gain across X row.
                    int ix = 0;
                    if (Vector.IsHardwareAccelerated && nx >= Vector<float>.Count)
                    {
                        var vMx = new Vector<float>(mx);
                        var vDyzSq = new Vector<float>(dyzSq);
                        var vTxMx = new Vector<float>(txPos.X);
                        var vTxDyzSq = new Vector<float>(txDyzSq);
                        var vLx = new Vector<float>(lx);
                        var vDotYZ = new Vector<float>(dotYZ);
                        var vInv2s = new Vector<float>(inv2s);
                        var vOne = Vector<float>.One;
                        var vNegOne = new Vector<float>(-1f);
                        var vEps = new Vector<float>(1e-6f);
                        var vTwo = new Vector<float>(2f);
                        int limit = nx - Vector<float>.Count;

                        for (; ix <= limit; ix += Vector<float>.Count)
                        {
                            var vx = new Vector<float>(xCoords, ix);
                            var dx = vx - vMx;
                            var r = Vector.SquareRoot(Vector.Max(dx * dx + vDyzSq, vEps));
                            Vector<float> dPath;
                            if (useMonostatic)
                            {
                                dPath = r * vTwo;
                            }
                            else
                            {
                                var tdx = vx - vTxMx;
                                var rTx = Vector.SquareRoot(Vector.Max(tdx * tdx + vTxDyzSq, vEps));
                                dPath = r + rTx;
                            }
                            dPath.CopyTo(distBuf, ix);

                            if (useBeam)
                            {
                                var cosAng = Vector.Min(vOne, Vector.Max(vNegOne, (dx * vLx + vDotYZ) / r));
                                // Small-angle/chordal Gaussian beam approximation: 2*(1-cos(a)) ~ a^2
                                var alphaSq = Vector.Max(Vector<float>.Zero, (vOne - cosAng) * vTwo);
                                for (int lane = 0; lane < Vector<float>.Count; lane++)
                                {
                                    weightBuf[ix + lane] = MathF.Exp(-alphaSq[lane] * inv2s);
                                }
                            }
                            else
                            {
                                vOne.CopyTo(weightBuf, ix);
                            }
                        }
                    }

                    for (; ix < nx; ix++)
                    {
                        float dx = xCoords[ix] - mx;
                        float r = MathF.Sqrt(MathF.Max(dx * dx + dyzSq, 1e-6f));
                        if (useMonostatic)
                        {
                            distBuf[ix] = 2f * r;
                        }
                        else
                        {
                            float tdx = xCoords[ix] - txPos.X;
                            distBuf[ix] = r + MathF.Sqrt(MathF.Max(tdx * tdx + txDyzSq, 1e-6f));
                        }

                        if (useBeam)
                        {
                            float cosAng = Math.Clamp((dx * lx + dotYZ) / r, -1f, 1f);
                            float alphaSq = MathF.Max(0f, 2f * (1f - cosAng));
                            weightBuf[ix] = MathF.Exp(-alphaSq * inv2s);
                        }
                        else
                        {
                            weightBuf[ix] = 1f;
                        }
                    }

                    // Matched-filter coherent sum across subcarriers.
                    float[] kw = kWaves[m];
                    float[] mr = measRe[m];
                    float[] mi = measIm[m];
                    int kCount = kw.Length;

                    for (int x = 0; x < nx; x++)
                    {
                        float w = weightBuf[x];
                        if (w < 1e-4f) continue;

                        float d = distBuf[x];
                        float reSum = accRe[x];
                        float imSum = accIm[x];
                        for (int k = 0; k < kCount; k++)
                        {
                            float phase = kw[k] * d;
                            (float s, float c) = MathF.SinCos(phase);
                            float hr = mr[k];
                            float hi = mi[k];
                            reSum += w * (hr * c - hi * s);
                            imSum += w * (hr * s + hi * c);
                        }
                        accRe[x] = reSum;
                        accIm[x] = imSum;
                        accW[x] += w * kCount;
                    }
                }

                int rowOffset = (iz * ny + iy) * nx;
                for (int x = 0; x < nx; x++)
                {
                    float re = accRe[x];
                    float im = accIm[x];
                    float norm = MathF.Max(accW[x], 1e-6f);
                    intensity[rowOffset + x] = MathF.Sqrt(re * re + im * im) / norm;
                }
            }
        }

        if (opts.UseParallelSlices && nz > 1)
        {
            Parallel.For(0, nz, ComputeSlice);
        }
        else
        {
            for (int iz = 0; iz < nz; iz++)
            {
                ComputeSlice(iz);
            }
        }

        return new SarVolume3D(grid, intensity);
    }

    /// <summary>
    /// Simple unvectorized reference backprojection used to assert SIMD == scalar numerical parity.
    /// </summary>
    public static SarVolume3D ReconstructScalar(
        SarGridSpec grid,
        IReadOnlyList<SarMeasurement> measurements,
        SarReconstructOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(grid);
        ArgumentNullException.ThrowIfNull(measurements);
        SarReconstructOptions opts = options ?? new SarReconstructOptions();
        int stride = Math.Max(1, opts.SubcarrierStride);
        var intensity = new float[grid.TotalVoxels];
        Vector3 txPos = opts.BistaticTxPosition ?? Vector3.Zero;

        for (int iz = 0; iz < grid.Nz; iz++)
        {
            for (int iy = 0; iy < grid.Ny; iy++)
            {
                for (int ix = 0; ix < grid.Nx; ix++)
                {
                    Vector3 p = grid.VoxelCenter(ix, iy, iz);
                    float accRe = 0f;
                    float accIm = 0f;
                    float accW = 0f;

                    for (int m = 0; m < measurements.Count; m++)
                    {
                        SarMeasurement meas = measurements[m];
                        Vector3 diff = p - meas.AntennaPosition;
                        float r = MathF.Sqrt(MathF.Max(diff.LengthSquared(), 1e-6f));
                        float d = opts.IsMonostaticTwoWay
                            ? 2f * r
                            : r + MathF.Sqrt(MathF.Max(Vector3.DistanceSquared(p, txPos), 1e-6f));

                        float w = 1f;
                        if (opts.EnableDirectionalBeamWeighting)
                        {
                            Vector3 look = meas.LookDirection.LengthSquared() > 1e-12f
                                ? Vector3.Normalize(meas.LookDirection)
                                : Vector3.UnitY;
                            float cosAng = Math.Clamp(Vector3.Dot(diff, look) / r, -1f, 1f);
                            float alphaSq = MathF.Max(0f, 2f * (1f - cosAng));
                            float sigma = MathF.Max(0.05f, meas.BeamwidthSigmaRad);
                            w = MathF.Exp(-alphaSq / (2f * sigma * sigma));
                        }
                        if (w < 1e-4f) continue;

                        int nSub = Math.Min(meas.SubcarrierRe.Length, meas.SubcarrierIm.Length);
                        double half = (nSub - 1) * 0.5;
                        for (int k = 0; k < nSub; k += stride)
                        {
                            double fk = meas.CenterFrequencyHz + (k - half) * meas.SubcarrierSpacingHz;
                            float kw = (float)(2.0 * Math.PI * fk / Esp32CsiFrame.SpeedOfLightMps);
                            (float s, float c) = MathF.SinCos(kw * d);
                            float hr = meas.SubcarrierRe[k];
                            float hi = meas.SubcarrierIm[k];
                            accRe += w * (hr * c - hi * s);
                            accIm += w * (hr * s + hi * c);
                            accW += w;
                        }
                    }

                    float norm = MathF.Max(accW, 1e-6f);
                    intensity[grid.FlatIndex(ix, iy, iz)] = MathF.Sqrt(accRe * accRe + accIm * accIm) / norm;
                }
            }
        }

        return new SarVolume3D(grid, intensity);
    }
}

/// <summary>
/// Point reflector target placed inside a synthetic room for SAR validation.
/// </summary>
public sealed record SyntheticReflector(Vector3 Position, float Reflectivity = 1.0f);

/// <summary>
/// Generates realistic multi-subcarrier ESP32-C5 5 GHz pan-tilt CSI sweeps (with optional
/// reference node, CFO/SFO phase corruption, directional patch gain, and AWGN noise).
/// </summary>
public static class WifiSarRoomSimulator
{
    public static (Esp32CsiFrame[] ScanFrames, Esp32CsiFrame[] ReferenceFrames) SimulatePanTiltSweep(
        IReadOnlyList<SyntheticReflector> reflectors,
        int numAzimuth = 17,
        int numElevation = 7,
        float azimuthSpanRad = 1.4f,
        float elevationSpanRad = 0.6f,
        float apertureRadiusMeters = 0.14f,
        int numSubcarriers = 52,
        double centerFreqHz = Esp32CsiFrame.DefaultFreq5GHz,
        double subcarrierSpacingHz = Esp32CsiFrame.DefaultSubcarrierSpacingHz,
        float beamwidthSigmaRad = 0.55f,
        double cfoJitterRadStd = 0.0,
        double noiseStd = 0.01,
        int seed = 42)
    {
        var rng = new Random(seed);
        int total = numAzimuth * numElevation;
        var scanFrames = new Esp32CsiFrame[total];
        var refFrames = new Esp32CsiFrame[total];
        double half = (numSubcarriers - 1) * 0.5;
        Vector3 refPos = new(-0.20f, 0f, 0f);

        int idx = 0;
        for (int ie = 0; ie < numElevation; ie++)
        {
            float el = numElevation == 1
                ? 0f
                : (-0.5f + (float)ie / (numElevation - 1)) * elevationSpanRad;
            for (int ia = 0; ia < numAzimuth; ia++)
            {
                float az = numAzimuth == 1
                    ? 0f
                    : (-0.5f + (float)ia / (numAzimuth - 1)) * azimuthSpanRad;

                float cosEl = MathF.Cos(el);
                Vector3 look = Vector3.Normalize(new Vector3(cosEl * MathF.Sin(az), cosEl * MathF.Cos(az), MathF.Sin(el)));
                Vector3 antPos = look * apertureRadiusMeters;

                double packetCfoPhase = cfoJitterRadStd > 0.0 ? NextGaussian(rng) * cfoJitterRadStd : 0.0;
                double cosCfo = Math.Cos(packetCfoPhase);
                double sinCfo = Math.Sin(packetCfoPhase);

                var sRe = new float[numSubcarriers];
                var sIm = new float[numSubcarriers];
                var rRe = new float[numSubcarriers];
                var rIm = new float[numSubcarriers];

                for (int k = 0; k < numSubcarriers; k++)
                {
                    double fk = centerFreqHz + (k - half) * subcarrierSpacingHz;
                    double kWave = 2.0 * Math.PI * fk / Esp32CsiFrame.SpeedOfLightMps;

                    double sumRe = 0.0;
                    double sumIm = 0.0;
                    for (int t = 0; t < reflectors.Count; t++)
                    {
                        SyntheticReflector refl = reflectors[t];
                        Vector3 diff = refl.Position - antPos;
                        float dist = MathF.Max(diff.Length(), 0.05f);
                        float cosAng = Math.Clamp(Vector3.Dot(diff, look) / dist, -1f, 1f);
                        float alphaSq = MathF.Max(0f, 2f * (1f - cosAng));
                        float gain = MathF.Exp(-alphaSq / (2f * beamwidthSigmaRad * beamwidthSigmaRad));
                        double amp = refl.Reflectivity * gain / dist;
                        double phase = -kWave * (2.0 * dist);
                        sumRe += amp * Math.Cos(phase);
                        sumIm += amp * Math.Sin(phase);
                    }

                    // Inject shared oscillator CFO/jitter onto both scan and reference nodes.
                    double noisyRe = sumRe + NextGaussian(rng) * noiseStd;
                    double noisyIm = sumIm + NextGaussian(rng) * noiseStd;
                    sRe[k] = (float)(noisyRe * cosCfo - noisyIm * sinCfo);
                    sIm[k] = (float)(noisyRe * sinCfo + noisyIm * cosCfo);

                    // Reference node experiences the same packet CFO/jitter (stationary baseline).
                    double refNoiseRe = 1.0 + NextGaussian(rng) * (noiseStd * 0.25);
                    double refNoiseIm = NextGaussian(rng) * (noiseStd * 0.25);
                    rRe[k] = (float)(refNoiseRe * cosCfo - refNoiseIm * sinCfo);
                    rIm[k] = (float)(refNoiseRe * sinCfo + refNoiseIm * cosCfo);
                }

                scanFrames[idx] = new Esp32CsiFrame
                {
                    SequenceId = idx,
                    TimestampUs = idx * 20_000L,
                    MacAddress = "AA:BB:CC:DD:EE:01",
                    Band = centerFreqHz >= 4.9e9 ? WifiBand.Band5GHz : WifiBand.Band24GHz,
                    CenterFrequencyHz = centerFreqHz,
                    SubcarrierSpacingHz = subcarrierSpacingHz,
                    RssiDbm = -48,
                    AzimuthRad = az,
                    ElevationRad = el,
                    AntennaPosition = antPos,
                    IsReferenceNode = false,
                    Real = sRe,
                    Imag = sIm
                };

                refFrames[idx] = new Esp32CsiFrame
                {
                    SequenceId = idx,
                    TimestampUs = idx * 20_000L,
                    MacAddress = "AA:BB:CC:DD:EE:FF",
                    Band = centerFreqHz >= 4.9e9 ? WifiBand.Band5GHz : WifiBand.Band24GHz,
                    CenterFrequencyHz = centerFreqHz,
                    SubcarrierSpacingHz = subcarrierSpacingHz,
                    RssiDbm = -42,
                    AzimuthRad = 0f,
                    ElevationRad = 0f,
                    AntennaPosition = refPos,
                    IsReferenceNode = true,
                    Real = rRe,
                    Imag = rIm
                };

                idx++;
            }
        }

        return (scanFrames, refFrames);
    }

    private static double NextGaussian(Random rng)
    {
        double u1 = Math.Max(1e-12, rng.NextDouble());
        double u2 = rng.NextDouble();
        return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
    }
}
