namespace Glacier.Sci.RfImaging;

/// <summary>
/// Phase-coherence calibration utilities for ESP32 / ESP32-C5 Wi-Fi CSI frames:
/// subcarrier phase unwrapping, linear CFO/SFO slope removal, and conjugate
/// reference-node phase calibration for coherent 3D SAR backprojection.
/// </summary>
public static class CsiPhaseCalibrator
{
    /// <summary>
    /// Unwraps phase discontinuities exceeding +/-pi in-place (equivalent to MATLAB/NumPy unwrap).
    /// </summary>
    public static void UnwrapPhase(Span<double> phases)
    {
        if (phases.Length <= 1) return;

        double offset = 0.0;
        double prev = phases[0];
        for (int i = 1; i < phases.Length; i++)
        {
            double cur = phases[i];
            double delta = cur - prev;
            if (delta > Math.PI)
            {
                offset -= 2.0 * Math.PI;
            }
            else if (delta < -Math.PI)
            {
                offset += 2.0 * Math.PI;
            }
            phases[i] = cur + offset;
            prev = cur;
        }
    }

    /// <summary>
    /// Removes linear Carrier/Sampling Frequency Offset (CFO/SFO) phase slope and constant
    /// timing offset via closed-form least-squares fit on unwrapped subcarrier phases.
    /// </summary>
    public static Esp32CsiFrame RemoveLinearPhaseSlope(Esp32CsiFrame frame)
    {
        ArgumentNullException.ThrowIfNull(frame);
        int n = frame.SubcarrierCount;
        if (n < 2)
        {
            return frame;
        }

        double[] phases = frame.GetPhases();
        UnwrapPhase(phases);

        // Least-squares fit: phi[k] ~ slope * k + intercept
        double meanK = (n - 1) * 0.5;
        double meanP = 0.0;
        for (int k = 0; k < n; k++) meanP += phases[k];
        meanP /= n;

        double num = 0.0;
        double den = 0.0;
        for (int k = 0; k < n; k++)
        {
            double dk = k - meanK;
            num += dk * (phases[k] - meanP);
            den += dk * dk;
        }

        double slope = den > 1e-18 ? num / den : 0.0;
        double intercept = meanP - slope * meanK;

        var calRe = new float[n];
        var calIm = new float[n];
        for (int k = 0; k < n; k++)
        {
            double corr = -(slope * k + intercept);
            double c = Math.Cos(corr);
            double s = Math.Sin(corr);
            double re = frame.Real[k];
            double im = frame.Imag[k];
            calRe[k] = (float)(re * c - im * s);
            calIm[k] = (float)(re * s + im * c);
        }

        return new Esp32CsiFrame
        {
            SequenceId = frame.SequenceId,
            TimestampUs = frame.TimestampUs,
            MacAddress = frame.MacAddress,
            Band = frame.Band,
            CenterFrequencyHz = frame.CenterFrequencyHz,
            SubcarrierSpacingHz = frame.SubcarrierSpacingHz,
            RssiDbm = frame.RssiDbm,
            AzimuthRad = frame.AzimuthRad,
            ElevationRad = frame.ElevationRad,
            AntennaPosition = frame.AntennaPosition,
            IsReferenceNode = frame.IsReferenceNode,
            Real = calRe,
            Imag = calIm
        };
    }

    /// <summary>
    /// Performs conjugate phase calibration of a scanning gimbal CSI frame against a stationary
    /// reference ESP32 node: H_cal[k] = H_scan[k] * conj(H_ref[k]) / |H_ref[k]|.
    /// Cancels shared packet CFO, PLL phase drift, and sampling-time jitter while preserving
    /// spatial bounce phase across the pan-tilt synthetic aperture.
    /// </summary>
    public static Esp32CsiFrame CalibrateAgainstReference(Esp32CsiFrame scanFrame, Esp32CsiFrame referenceFrame)
    {
        ArgumentNullException.ThrowIfNull(scanFrame);
        ArgumentNullException.ThrowIfNull(referenceFrame);

        int n = Math.Min(scanFrame.SubcarrierCount, referenceFrame.SubcarrierCount);
        var calRe = new float[n];
        var calIm = new float[n];

        for (int k = 0; k < n; k++)
        {
            double rRe = referenceFrame.Real[k];
            double rIm = referenceFrame.Imag[k];
            double rMag = Math.Sqrt(rRe * rRe + rIm * rIm);
            if (rMag < 1e-12)
            {
                calRe[k] = scanFrame.Real[k];
                calIm[k] = scanFrame.Imag[k];
                continue;
            }

            double ur = rRe / rMag;
            double ui = -rIm / rMag; // conjugate unit phasor
            double sRe = scanFrame.Real[k];
            double sIm = scanFrame.Imag[k];

            calRe[k] = (float)(sRe * ur - sIm * ui);
            calIm[k] = (float)(sRe * ui + sIm * ur);
        }

        return new Esp32CsiFrame
        {
            SequenceId = scanFrame.SequenceId,
            TimestampUs = scanFrame.TimestampUs,
            MacAddress = scanFrame.MacAddress,
            Band = scanFrame.Band,
            CenterFrequencyHz = scanFrame.CenterFrequencyHz,
            SubcarrierSpacingHz = scanFrame.SubcarrierSpacingHz,
            RssiDbm = scanFrame.RssiDbm,
            AzimuthRad = scanFrame.AzimuthRad,
            ElevationRad = scanFrame.ElevationRad,
            AntennaPosition = scanFrame.AntennaPosition,
            IsReferenceNode = false,
            Real = calRe,
            Imag = calIm
        };
    }

    /// <summary>
    /// Batch-calibrates paired scan and reference CSI frame streams.
    /// </summary>
    public static Esp32CsiFrame[] CalibrateSweep(
        IReadOnlyList<Esp32CsiFrame> scanFrames,
        IReadOnlyList<Esp32CsiFrame> referenceFrames)
    {
        ArgumentNullException.ThrowIfNull(scanFrames);
        ArgumentNullException.ThrowIfNull(referenceFrames);
        if (scanFrames.Count != referenceFrames.Count)
        {
            throw new ArgumentException($"Scan frame count ({scanFrames.Count}) must match reference frame count ({referenceFrames.Count}).");
        }

        var result = new Esp32CsiFrame[scanFrames.Count];
        for (int i = 0; i < scanFrames.Count; i++)
        {
            result[i] = CalibrateAgainstReference(scanFrames[i], referenceFrames[i]);
        }
        return result;
    }

    /// <summary>
    /// Computes normalized inter-frame phase coherence in [0, 1] (mean resultant vector length).
    /// Values near 1.0 indicate tightly locked phase; values near 0.0 indicate random CFO jitter.
    /// </summary>
    public static double ComputePhaseCoherence(IReadOnlyList<Esp32CsiFrame> frames, int subcarrierIndex = 0)
    {
        ArgumentNullException.ThrowIfNull(frames);
        if (frames.Count == 0) return 0.0;

        double sumCos = 0.0;
        double sumSin = 0.0;
        int valid = 0;
        for (int i = 0; i < frames.Count; i++)
        {
            Esp32CsiFrame f = frames[i];
            if ((uint)subcarrierIndex >= (uint)f.SubcarrierCount) continue;
            double re = f.Real[subcarrierIndex];
            double im = f.Imag[subcarrierIndex];
            double mag = Math.Sqrt(re * re + im * im);
            if (mag < 1e-12) continue;
            sumCos += re / mag;
            sumSin += im / mag;
            valid++;
        }

        if (valid == 0) return 0.0;
        return Math.Sqrt(sumCos * sumCos + sumSin * sumSin) / valid;
    }
}
