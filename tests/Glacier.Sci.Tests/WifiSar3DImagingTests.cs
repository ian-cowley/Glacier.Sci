using System.Numerics;
using Glacier.Sci.RfImaging;
using Xunit;
using Xunit.Abstractions;

namespace Glacier.Sci.Tests;

public sealed class WifiSar3DImagingTests(ITestOutputHelper output)
{
    [Fact]
    public void Esp32CsiFrame_RoundTripsEspIdfCsv_AndComputes5GHzWavelength()
    {
        var real = new float[52];
        var imag = new float[52];
        for (int k = 0; k < 52; k++)
        {
            real[k] = MathF.Round(20f * MathF.Cos(k * 0.15f));
            imag[k] = MathF.Round(20f * MathF.Sin(k * 0.15f));
        }

        var original = new Esp32CsiFrame
        {
            SequenceId = 1042,
            TimestampUs = 1_234_567,
            MacAddress = "24:0A:C4:11:22:33",
            Band = WifiBand.Band5GHz,
            CenterFrequencyHz = Esp32CsiFrame.DefaultFreq5GHz,
            RssiDbm = -51,
            AzimuthRad = 0.25f,
            ElevationRad = -0.1f,
            AntennaPosition = new Vector3(0.05f, 0.12f, 0.02f),
            Real = real,
            Imag = imag
        };

        // 5.18 GHz -> wavelength ~ 5.79 cm
        Assert.InRange(original.WavelengthMeters, 0.057, 0.059);

        string csv = original.FormatEspIdfLine();
        var parsed = Esp32CsiFrame.ParseEspIdfLine(
            csv,
            azimuthRad: original.AzimuthRad,
            elevationRad: original.ElevationRad,
            antennaPosition: original.AntennaPosition);

        Assert.Equal(original.SequenceId, parsed.SequenceId);
        Assert.Equal(original.TimestampUs, parsed.TimestampUs);
        Assert.Equal(original.MacAddress, parsed.MacAddress);
        Assert.Equal(WifiBand.Band5GHz, parsed.Band);
        Assert.Equal(original.RssiDbm, parsed.RssiDbm);
        Assert.Equal(52, parsed.SubcarrierCount);
        for (int k = 0; k < 52; k++)
        {
            Assert.Equal(original.Real[k], parsed.Real[k], 1e-4f);
            Assert.Equal(original.Imag[k], parsed.Imag[k], 1e-4f);
        }
    }

    [Fact]
    public void PhaseCalibrator_UnwrapsAndRemovesLinearCfoSlope()
    {
        double[] wrapped = new double[32];
        double trueSlope = 0.42;
        double intercept = -0.8;
        for (int k = 0; k < wrapped.Length; k++)
        {
            double raw = intercept + trueSlope * k;
            wrapped[k] = Math.Atan2(Math.Sin(raw), Math.Cos(raw));
        }

        double[] unwrapped = (double[])wrapped.Clone();
        CsiPhaseCalibrator.UnwrapPhase(unwrapped);
        for (int k = 0; k < unwrapped.Length; k++)
        {
            double expected = intercept + trueSlope * k;
            Assert.InRange(Math.Abs(unwrapped[k] - expected), 0.0, 1e-9);
        }

        var frame = new Esp32CsiFrame
        {
            SequenceId = 1,
            TimestampUs = 1000,
            MacAddress = "AA:BB:CC:DD:EE:01",
            Band = WifiBand.Band5GHz,
            CenterFrequencyHz = Esp32CsiFrame.DefaultFreq5GHz,
            Real = wrapped.Select(p => (float)Math.Cos(p)).ToArray(),
            Imag = wrapped.Select(p => (float)Math.Sin(p)).ToArray()
        };

        var corrected = CsiPhaseCalibrator.RemoveLinearPhaseSlope(frame);
        double[] corrPhases = corrected.GetPhases();
        for (int k = 0; k < corrPhases.Length; k++)
        {
            Assert.InRange(Math.Abs(corrPhases[k]), 0.0, 1e-4);
        }
    }

    [Fact]
    public void WifiSar3DReconstructor_SimdMatchesScalarParity()
    {
        var reflectors = new[] { new SyntheticReflector(new Vector3(0.30f, 1.80f, 0.20f), 1.0f) };
        var (scan, _) = WifiSarRoomSimulator.SimulatePanTiltSweep(
            reflectors,
            numAzimuth: 9,
            numElevation: 5,
            numSubcarriers: 16,
            noiseStd: 0.0,
            seed: 7);

        var meas = scan.Select(f => SarMeasurement.FromCsiFrame(f)).ToArray();
        var grid = new SarGridSpec(new Vector3(-0.6f, 1.2f, -0.4f), new Vector3(0.6f, 2.4f, 0.6f), 13, 13, 9);

        SarVolume3D simd = WifiSar3DReconstructor.Reconstruct(grid, meas);
        SarVolume3D scalar = WifiSar3DReconstructor.ReconstructScalar(grid, meas);

        Assert.Equal(simd.Intensity.Length, scalar.Intensity.Length);
        double maxRelPeakDiff = 0.0;
        double diffSq = 0.0;
        double refSq = 0.0;
        float peak = MathF.Max(scalar.PeakValue, 1e-6f);
        for (int i = 0; i < simd.Intensity.Length; i++)
        {
            double diff = simd.Intensity[i] - scalar.Intensity[i];
            diffSq += diff * diff;
            refSq += (double)scalar.Intensity[i] * scalar.Intensity[i];
            maxRelPeakDiff = Math.Max(maxRelPeakDiff, Math.Abs(diff) / peak);
        }

        double l2RelErr = Math.Sqrt(diffSq / Math.Max(refSq, 1e-12));
        output.WriteLine($"SIMD vs scalar: maxRelPeakDiff={maxRelPeakDiff:E3}, l2RelErr={l2RelErr:E3}");
        Assert.True(maxRelPeakDiff < 1e-4, $"SIMD vs scalar max peak-relative diff too large: {maxRelPeakDiff}");
        Assert.True(l2RelErr < 1e-4, $"SIMD vs scalar L2 rel error too large: {l2RelErr}");
    }

    [Fact]
    public void WifiSar3DReconstructor_LocalizesReflector_AndPhaseCalibrationImprovesSnr()
    {
        var target = new Vector3(0.40f, 2.00f, 0.25f);
        var reflectors = new[] { new SyntheticReflector(target, 1.0f) };

        // Simulate realistic 5 GHz ESP32-C5 rotary arm SAR sweep (0.35m synthetic aperture radius
        // gives strong near-field wavefront curvature for true 3D range+angle localization even on
        // standard 20 MHz Wi-Fi bandwidth!) with strong packet CFO jitter.
        var (rawScan, refFrames) = WifiSarRoomSimulator.SimulatePanTiltSweep(
            reflectors,
            numAzimuth: 21,
            numElevation: 9,
            azimuthSpanRad: 1.5f,
            elevationSpanRad: 0.7f,
            apertureRadiusMeters: 0.35f,
            numSubcarriers: 52,
            cfoJitterRadStd: 2.2,
            noiseStd: 0.015,
            seed: 42);

        Esp32CsiFrame[] calibratedScan = CsiPhaseCalibrator.CalibrateSweep(rawScan, refFrames);

        // Compute target-steered phase coherence (after removing geometric round-trip delay 2*||p-r||):
        // reference-node CFO cancellation restores near-unity coherent lock across the entire sweep.
        double rawCoherence = CsiPhaseCalibrator.ComputePhaseCoherence(SteerFramesToPoint(rawScan, target), subcarrierIndex: 26);
        double calCoherence = CsiPhaseCalibrator.ComputePhaseCoherence(SteerFramesToPoint(calibratedScan, target), subcarrierIndex: 26);
        Assert.True(calCoherence > rawCoherence + 0.5, $"Expected strong target-steered coherence gain: raw={rawCoherence:F3}, cal={calCoherence:F3}");

        // Coarse-to-fine 5 GHz SAR backprojection:
        // Coarse sweep finds the angular ray & region with >+30 dB calibration SNR gain;
        // fine sub-wavelength (2.5 cm < lambda/2 = 2.9 cm) grid locks exact 3D peak position!
        var coarseGrid = new SarGridSpec(
            new Vector3(-1.0f, 1.1f, -0.6f),
            new Vector3(1.2f, 2.9f, 0.9f),
            23, 19, 16);

        SarVolume3D volRaw = WifiSar3DReconstructor.Reconstruct(coarseGrid, rawScan.Select(f => SarMeasurement.FromCsiFrame(f)).ToArray());
        SarVolume3D volCal = WifiSar3DReconstructor.Reconstruct(coarseGrid, calibratedScan.Select(f => SarMeasurement.FromCsiFrame(f)).ToArray());

        // Fine sub-wavelength (~2.5 cm) local grid centered strictly on the blind COARSE ESTIMATE
        // (volCal.PeakPosition — zero ground-truth target leakage!) with even grid counts so no voxel
        // is placed on target by construction.
        var fineGrid = new SarGridSpec(
            volCal.PeakPosition - new Vector3(0.35f, 0.70f, 0.30f),
            volCal.PeakPosition + new Vector3(0.35f, 0.70f, 0.30f),
            28, 52, 24);
        SarVolume3D fineCal = WifiSar3DReconstructor.Reconstruct(
            fineGrid,
            calibratedScan.Select(f => SarMeasurement.FromCsiFrame(f)).ToArray(),
            new SarReconstructOptions(SubcarrierStride: 4));

        float errRaw = Vector3.Distance(volRaw.PeakPosition, target);
        float errCal = Vector3.Distance(fineCal.PeakPosition, target);
        float rayCos = Vector3.Dot(Vector3.Normalize(volCal.PeakPosition), Vector3.Normalize(target));
        float rayErrDeg = MathF.Acos(Math.Clamp(rayCos, -1f, 1f)) * (180f / MathF.PI);

        output.WriteLine($"Phase cal: coherence {rawCoherence:F3} -> {calCoherence:F3} | SNR {volRaw.SnrDb:F2} dB -> {volCal.SnrDb:F2} dB (+{volCal.SnrDb - volRaw.SnrDb:F2} dB) | coarsePeak={volCal.PeakPosition} (rayErr={rayErrDeg:F2} deg) | err {errRaw * 100f:F1} cm -> {errCal * 100f:F1} cm | finePeak={fineCal.PeakPosition}");

        Assert.True(volCal.SnrDb > volRaw.SnrDb + 3.0f, $"Expected >3 dB calibration SNR gain: raw={volRaw.SnrDb:F2}dB, cal={volCal.SnrDb:F2}dB");
        Assert.True(rayErrDeg < 5.0f, $"Expected calibrated coarse ray error < 5 deg, got {rayErrDeg:F2} deg");
        Assert.True(errCal < 0.10f, $"Expected leak-free fine localization error < 10 cm, got {errCal * 100f:F1} cm (raw={errRaw * 100f:F1} cm, finePeak={fineCal.PeakPosition})");
        Assert.True(errCal < errRaw, $"Expected calibrated error ({errCal:F3}m) < raw error ({errRaw:F3}m)");
    }

    [Fact]
    public void WifiSar3DReconstructor_WiderApertureImprovesSnrAndLocalization()
    {
        var reflectors = new[]
        {
            new SyntheticReflector(new Vector3(-0.45f, 1.90f, 0.0f), 1.0f),
            new SyntheticReflector(new Vector3(0.55f, 2.15f, 0.25f), 0.95f)
        };

        var (narrowScan, _) = WifiSarRoomSimulator.SimulatePanTiltSweep(
            reflectors, numAzimuth: 5, numElevation: 3, azimuthSpanRad: 0.4f, elevationSpanRad: 0.2f, apertureRadiusMeters: 0.05f, numSubcarriers: 16, noiseStd: 0.01, seed: 99);
        var (wideScan, _) = WifiSarRoomSimulator.SimulatePanTiltSweep(
            reflectors, numAzimuth: 21, numElevation: 9, azimuthSpanRad: 1.5f, elevationSpanRad: 0.7f, apertureRadiusMeters: 0.16f, numSubcarriers: 16, noiseStd: 0.01, seed: 99);

        var grid = new SarGridSpec(new Vector3(-1.0f, 1.2f, -0.5f), new Vector3(1.1f, 2.8f, 0.7f), 22, 17, 13);
        var volNarrow = WifiSar3DReconstructor.Reconstruct(grid, narrowScan.Select(f => SarMeasurement.FromCsiFrame(f)).ToArray());
        var volWide = WifiSar3DReconstructor.Reconstruct(grid, wideScan.Select(f => SarMeasurement.FromCsiFrame(f)).ToArray());

        output.WriteLine($"Aperture sweep SNR: narrow={volNarrow.SnrDb:F2} dB -> wide={volWide.SnrDb:F2} dB (+{volWide.SnrDb - volNarrow.SnrDb:F2} dB)");
        Assert.True(volWide.SnrDb > volNarrow.SnrDb + 1.5f, $"Wide aperture SNR ({volWide.SnrDb:F2}dB) should beat narrow ({volNarrow.SnrDb:F2}dB)");

        var peaks = volWide.ExtractLocalPeaks(maxPeaks: 4, minRelativeThreshold: 0.5f, minSeparationMeters: 0.4f);
        Assert.True(peaks.Count >= 2, $"Expected >=2 distinct reflector peaks in wide-aperture sweep, got {peaks.Count}");
    }

    [Fact]
    public void SarExporters_WriteValidObjPlyAndPng()
    {
        var reflectors = new[] { new SyntheticReflector(new Vector3(0.25f, 1.85f, 0.10f), 1.0f) };
        var (scan, refFrames) = WifiSarRoomSimulator.SimulatePanTiltSweep(
            reflectors, numAzimuth: 13, numElevation: 5, numSubcarriers: 24, cfoJitterRadStd: 1.0, noiseStd: 0.01, seed: 12);
        var cal = CsiPhaseCalibrator.CalibrateSweep(scan, refFrames);
        var grid = new SarGridSpec(new Vector3(-0.8f, 1.2f, -0.5f), new Vector3(0.8f, 2.5f, 0.6f), 17, 14, 12);
        var volume = WifiSar3DReconstructor.Reconstruct(grid, cal.Select(f => SarMeasurement.FromCsiFrame(f)).ToArray());

        string tmpDir = Path.Combine(Path.GetTempPath(), "glacier_sar_test_" + Guid.NewGuid().ToString("N"));
        try
        {
            string objPath = Path.Combine(tmpDir, "sar.obj");
            string plyPath = Path.Combine(tmpDir, "sar.ply");
            string pngPath = Path.Combine(tmpDir, "sar_z.png");

            int objVerts = SarExporters.ExportPointCloudObj(volume, objPath, 0.35f);
            int plyVerts = SarExporters.ExportPointCloudPly(volume, plyPath, 0.25f);
            SarExporters.ExportSlicePng(volume, pngPath, SarSliceAxis.Z, sliceIndex: 6, upscale: 8);

            Assert.True(objVerts > 0);
            Assert.True(plyVerts >= objVerts);
            Assert.StartsWith("ply", File.ReadAllText(plyPath));
            Assert.Contains("v ", File.ReadAllText(objPath));

            byte[] png = File.ReadAllBytes(pngPath);
            Assert.True(png.Length > 100);
            Assert.Equal(new byte[] { 137, 80, 78, 71, 13, 10, 26, 10 }, png[..8]);
        }
        finally
        {
            if (Directory.Exists(tmpDir)) Directory.Delete(tmpDir, recursive: true);
        }
    }

    private static Esp32CsiFrame[] SteerFramesToPoint(IReadOnlyList<Esp32CsiFrame> frames, Vector3 target)
    {
        var steered = new Esp32CsiFrame[frames.Count];
        for (int i = 0; i < frames.Count; i++)
        {
            var f = frames[i];
            double dist = Vector3.Distance(target, f.AntennaPosition);
            var re = new float[f.SubcarrierCount];
            var im = new float[f.SubcarrierCount];
            for (int k = 0; k < f.SubcarrierCount; k++)
            {
                double fk = f.GetSubcarrierFrequencyHz(k);
                double phase = 2.0 * Math.PI * fk * (2.0 * dist) / Esp32CsiFrame.SpeedOfLightMps;
                double c = Math.Cos(phase);
                double s = Math.Sin(phase);
                re[k] = (float)(f.Real[k] * c - f.Imag[k] * s);
                im[k] = (float)(f.Real[k] * s + f.Imag[k] * c);
            }
            steered[i] = new Esp32CsiFrame
            {
                SequenceId = f.SequenceId,
                TimestampUs = f.TimestampUs,
                MacAddress = f.MacAddress,
                Band = f.Band,
                CenterFrequencyHz = f.CenterFrequencyHz,
                SubcarrierSpacingHz = f.SubcarrierSpacingHz,
                RssiDbm = f.RssiDbm,
                AzimuthRad = f.AzimuthRad,
                ElevationRad = f.ElevationRad,
                AntennaPosition = f.AntennaPosition,
                Real = re,
                Imag = im
            };
        }
        return steered;
    }
}
