using System.Globalization;
using System.Numerics;
using System.Text;

namespace Glacier.Sci.RfImaging;

/// <summary>
/// Wi-Fi band identifier for ESP32 / ESP32-C5 CSI capture frames.
/// </summary>
public enum WifiBand
{
    Band24GHz,
    Band5GHz
}

/// <summary>
/// Parsed Channel State Information (CSI) capture frame from an ESP32-S3 (2.4 GHz) or
/// ESP32-C5 (2.4/5 GHz, lambda ~ 5.79 cm at 5.18 GHz) node mounted on a pan-tilt gimbal
/// or acting as a stationary phase-coherence reference.
/// </summary>
public sealed class Esp32CsiFrame
{
    /// <summary>Speed of light in vacuum (m/s).</summary>
    public const double SpeedOfLightMps = 299_792_458.0;

    /// <summary>Default 2.4 GHz Wi-Fi channel 6 center frequency (Hz).</summary>
    public const double DefaultFreq24GHz = 2.437e9;

    /// <summary>Default 5 GHz Wi-Fi channel 36 center frequency (Hz, lambda ~ 5.79 cm).</summary>
    public const double DefaultFreq5GHz = 5.180e9;

    /// <summary>Standard OFDM HT/HE subcarrier spacing (312.5 kHz).</summary>
    public const double DefaultSubcarrierSpacingHz = 312_500.0;

    public required long SequenceId { get; init; }
    public required long TimestampUs { get; init; }
    public required string MacAddress { get; init; }
    public required WifiBand Band { get; init; }
    public required double CenterFrequencyHz { get; init; }
    public double SubcarrierSpacingHz { get; init; } = DefaultSubcarrierSpacingHz;
    public int RssiDbm { get; init; }
    public float AzimuthRad { get; init; }
    public float ElevationRad { get; init; }
    public Vector3 AntennaPosition { get; init; }
    public bool IsReferenceNode { get; init; }
    public required float[] Real { get; init; }
    public required float[] Imag { get; init; }

    public int SubcarrierCount => Math.Min(Real.Length, Imag.Length);

    /// <summary>Carrier wavelength in meters (c / f).</summary>
    public double WavelengthMeters => SpeedOfLightMps / CenterFrequencyHz;

    /// <summary>
    /// Computes the frequency (Hz) of subcarrier index <paramref name="index"/> centered around <see cref="CenterFrequencyHz"/>.
    /// </summary>
    public double GetSubcarrierFrequencyHz(int index)
    {
        double half = (SubcarrierCount - 1) * 0.5;
        return CenterFrequencyHz + (index - half) * SubcarrierSpacingHz;
    }

    /// <summary>
    /// Computes raw amplitude |H[k]| for each subcarrier.
    /// </summary>
    public float[] GetAmplitudes()
    {
        int n = SubcarrierCount;
        var amps = new float[n];
        for (int i = 0; i < n; i++)
        {
            float re = Real[i];
            float im = Imag[i];
            amps[i] = MathF.Sqrt(re * re + im * im);
        }
        return amps;
    }

    /// <summary>
    /// Computes wrapped phase atan2(Im, Re) in radians [-pi, pi] for each subcarrier.
    /// </summary>
    public double[] GetPhases()
    {
        int n = SubcarrierCount;
        var phases = new double[n];
        for (int i = 0; i < n; i++)
        {
            phases[i] = Math.Atan2(Imag[i], Real[i]);
        }
        return phases;
    }

    /// <summary>
    /// Parses a zero-reflection Espressif ESP-IDF <c>CSI_DATA</c> CSV line containing
    /// interleaved signed <c>int8</c>/<c>int</c> pairs <c>[im0 re0 im1 re1 ...]</c> (or custom bracketed payload).
    /// Supports both 2.4 GHz and 5 GHz frames via channel frequency detection or explicit band override.
    /// </summary>
    public static Esp32CsiFrame ParseEspIdfLine(
        ReadOnlySpan<char> csvLine,
        float azimuthRad = 0f,
        float elevationRad = 0f,
        Vector3 antennaPosition = default,
        bool isReferenceNode = false,
        double? centerFrequencyHzOverride = null,
        double subcarrierSpacingHz = DefaultSubcarrierSpacingHz)
    {
        ReadOnlySpan<char> trimmed = csvLine.Trim();
        if (!trimmed.StartsWith("CSI_DATA,".AsSpan(), StringComparison.OrdinalIgnoreCase))
        {
            throw new FormatException("Line does not start with 'CSI_DATA,'.");
        }

        int bracketOpen = trimmed.IndexOf('[');
        int bracketClose = trimmed.LastIndexOf(']');
        if (bracketOpen < 0 || bracketClose <= bracketOpen)
        {
            throw new FormatException("CSI_DATA line is missing bracketed IQ array '[...]'.");
        }

        // Split header CSV fields strictly before '[' (zero regex, zero reflection).
        ReadOnlySpan<char> header = trimmed[..bracketOpen];
        Span<Range> fieldRanges = stackalloc Range[32];
        int fieldCount = header.Split(fieldRanges, ',');
        if (fieldCount < 5)
        {
            throw new FormatException($"CSI_DATA header has too few fields ({fieldCount}).");
        }

        long seq = ParseLongField(header[fieldRanges[1]], "sequenceId");
        string mac = header[fieldRanges[2]].Trim().ToString();
        int rssi = (int)ParseLongField(header[fieldRanges[3]], "rssi");

        int channel = 0;
        long timestampUs = seq * 10_000;
        if (fieldCount > 13 && long.TryParse(header[fieldRanges[13]].Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out long chVal))
        {
            channel = (int)chVal;
        }
        if (fieldCount > 16 && long.TryParse(header[fieldRanges[16]].Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out long tsVal))
        {
            timestampUs = tsVal;
        }

        double centerFreqHz = centerFrequencyHzOverride ?? ChannelToFrequencyHz(channel);
        WifiBand band = centerFreqHz >= 4.9e9 ? WifiBand.Band5GHz : WifiBand.Band24GHz;

        // Parse bracketed IQ integer array: ESP-IDF order is [imag0 real0 imag1 real1 ...].
        ReadOnlySpan<char> payload = trimmed[(bracketOpen + 1)..bracketClose].Trim();
        var rawInts = new List<float>(128);
        int idx = 0;
        while (idx < payload.Length)
        {
            while (idx < payload.Length && (payload[idx] == ' ' || payload[idx] == ',' || payload[idx] == '\t'))
            {
                idx++;
            }
            if (idx >= payload.Length) break;

            int start = idx;
            while (idx < payload.Length && payload[idx] != ' ' && payload[idx] != ',' && payload[idx] != '\t')
            {
                idx++;
            }
            ReadOnlySpan<char> tok = payload[start..idx];
            if (!float.TryParse(tok, NumberStyles.Float | NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out float val))
            {
                throw new FormatException($"Invalid IQ sample token '{tok.ToString()}' in CSI_DATA payload.");
            }
            rawInts.Add(val);
        }

        if (rawInts.Count < 2 || (rawInts.Count & 1) != 0)
        {
            throw new FormatException($"CSI_DATA IQ array must contain a non-empty even number of values (got {rawInts.Count}).");
        }

        int nSub = rawInts.Count / 2;
        var re = new float[nSub];
        var im = new float[nSub];
        for (int k = 0; k < nSub; k++)
        {
            im[k] = rawInts[2 * k];
            re[k] = rawInts[2 * k + 1];
        }

        return new Esp32CsiFrame
        {
            SequenceId = seq,
            TimestampUs = timestampUs,
            MacAddress = mac,
            Band = band,
            CenterFrequencyHz = centerFreqHz,
            SubcarrierSpacingHz = subcarrierSpacingHz,
            RssiDbm = rssi,
            AzimuthRad = azimuthRad,
            ElevationRad = elevationRad,
            AntennaPosition = antennaPosition,
            IsReferenceNode = isReferenceNode,
            Real = re,
            Imag = im
        };
    }

    /// <summary>
    /// Formats a frame into an ESP-IDF-compatible <c>CSI_DATA</c> CSV line (round-trip helper).
    /// </summary>
    public string FormatEspIdfLine()
    {
        int ch = FrequencyHzToChannel(CenterFrequencyHz);
        var sb = new StringBuilder(256);
        sb.Append(CultureInfo.InvariantCulture, $"CSI_DATA,{SequenceId},{MacAddress},{RssiDbm},11,1,0,1,0,0,0,0,0,{ch},0,0,{TimestampUs},0,0,0,0,0,");
        sb.Append(CultureInfo.InvariantCulture, $"{SubcarrierCount * 2},[");
        for (int k = 0; k < SubcarrierCount; k++)
        {
            if (k > 0) sb.Append(' ');
            int qi = (int)MathF.Round(Imag[k]);
            int ri = (int)MathF.Round(Real[k]);
            sb.Append(CultureInfo.InvariantCulture, $"{qi} {ri}");
        }
        sb.Append(']');
        return sb.ToString();
    }

    /// <summary>
    /// Converts a Wi-Fi channel number (2.4 GHz ch 1-14 or 5 GHz ch 36-165) to center frequency in Hz.
    /// </summary>
    public static double ChannelToFrequencyHz(int channel)
    {
        if (channel >= 1 && channel <= 13)
        {
            return (2407 + channel * 5) * 1e6;
        }
        if (channel == 14)
        {
            return 2484e6;
        }
        if (channel >= 36 && channel <= 177)
        {
            return (5000 + channel * 5) * 1e6;
        }
        return DefaultFreq5GHz;
    }

    private static int FrequencyHzToChannel(double freqHz)
    {
        double mhz = freqHz * 1e-6;
        if (mhz >= 2412.0 && mhz <= 2472.0)
        {
            return (int)Math.Round((mhz - 2407.0) / 5.0);
        }
        if (Math.Abs(mhz - 2484.0) < 2.0)
        {
            return 14;
        }
        if (mhz >= 5180.0 && mhz <= 5885.0)
        {
            return (int)Math.Round((mhz - 5000.0) / 5.0);
        }
        return 36;
    }

    private static long ParseLongField(ReadOnlySpan<char> span, string fieldName)
    {
        if (!long.TryParse(span.Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out long value))
        {
            throw new FormatException($"Invalid integer for field '{fieldName}': '{span.ToString()}'.");
        }
        return value;
    }
}
