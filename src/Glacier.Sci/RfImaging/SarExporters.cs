using System.Buffers.Binary;
using System.Globalization;
using System.IO.Compression;
using System.Text;

namespace Glacier.Sci.RfImaging;

/// <summary>
/// Orthogonal slice axis for 2D heatmap PNG export from a <see cref="SarVolume3D"/>.
/// </summary>
public enum SarSliceAxis
{
    X,
    Y,
    Z
}

/// <summary>
/// Zero-dependency pure-.NET 10 exporters for reconstructed <see cref="SarVolume3D"/> volumes:
/// Wavefront <c>.obj</c> point cloud, colored ASCII <c>.ply</c> point cloud, and RGBA8 <c>.png</c> slice heatmaps.
/// </summary>
public static class SarExporters
{
    private static readonly byte[] s_pngSignature = [137, 80, 78, 71, 13, 10, 26, 10];
    private static readonly uint[] s_crcTable = BuildCrc32Table();

    /// <summary>
    /// Exports thresholded voxels as a Wavefront <c>.obj</c> point cloud (<c>v x y z r g b</c>).
    /// </summary>
    public static int ExportPointCloudObj(SarVolume3D volume, string path, float relativeThreshold = 0.35f)
    {
        ArgumentNullException.ThrowIfNull(volume);
        ArgumentException.ThrowIfNullOrWhiteSpace(path);

        string? dir = Path.GetDirectoryName(Path.GetFullPath(path));
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);

        float peak = MathF.Max(volume.PeakValue, 1e-6f);
        float thresh = peak * relativeThreshold;
        int count = 0;

        using var writer = new StreamWriter(path, false, new UTF8Encoding(false));
        writer.WriteLine("# Glacier.Sci.RfImaging 3D Wi-Fi SAR bounce point cloud");
        writer.WriteLine(string.Create(CultureInfo.InvariantCulture, $"# Peak={volume.PeakValue:F4} SNR={volume.SnrDb:F2}dB"));

        SarGridSpec g = volume.Grid;
        for (int iz = 0; iz < g.Nz; iz++)
        {
            for (int iy = 0; iy < g.Ny; iy++)
            {
                for (int ix = 0; ix < g.Nx; ix++)
                {
                    float val = volume.Intensity[g.FlatIndex(ix, iy, iz)];
                    if (val < thresh) continue;
                    var p = g.VoxelCenter(ix, iy, iz);
                    float t = Math.Clamp(val / peak, 0f, 1f);
                    (byte r, byte gr, byte b) = HeatmapColor(t);
                    writer.WriteLine(string.Create(CultureInfo.InvariantCulture, $"v {p.X:F4} {p.Y:F4} {p.Z:F4} {r / 255f:F3} {gr / 255f:F3} {b / 255f:F3}"));
                    count++;
                }
            }
        }
        return count;
    }

    /// <summary>
    /// Exports thresholded voxels as a colored ASCII <c>.ply</c> point cloud with intensity scalar.
    /// </summary>
    public static int ExportPointCloudPly(SarVolume3D volume, string path, float relativeThreshold = 0.25f)
    {
        ArgumentNullException.ThrowIfNull(volume);
        ArgumentException.ThrowIfNullOrWhiteSpace(path);

        string? dir = Path.GetDirectoryName(Path.GetFullPath(path));
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);

        float peak = MathF.Max(volume.PeakValue, 1e-6f);
        float thresh = peak * relativeThreshold;
        var points = new List<(float X, float Y, float Z, byte R, byte G, byte B, float Norm)>();

        SarGridSpec g = volume.Grid;
        for (int iz = 0; iz < g.Nz; iz++)
        {
            for (int iy = 0; iy < g.Ny; iy++)
            {
                for (int ix = 0; ix < g.Nx; ix++)
                {
                    float val = volume.Intensity[g.FlatIndex(ix, iy, iz)];
                    if (val < thresh) continue;
                    var p = g.VoxelCenter(ix, iy, iz);
                    float t = Math.Clamp(val / peak, 0f, 1f);
                    (byte r, byte gr, byte b) = HeatmapColor(t);
                    points.Add((p.X, p.Y, p.Z, r, gr, b, t));
                }
            }
        }

        using var writer = new StreamWriter(path, false, new UTF8Encoding(false));
        writer.WriteLine("ply");
        writer.WriteLine("format ascii 1.0");
        writer.WriteLine(string.Create(CultureInfo.InvariantCulture, $"element vertex {points.Count}"));
        writer.WriteLine("property float x");
        writer.WriteLine("property float y");
        writer.WriteLine("property float z");
        writer.WriteLine("property uchar red");
        writer.WriteLine("property uchar green");
        writer.WriteLine("property uchar blue");
        writer.WriteLine("property float intensity");
        writer.WriteLine("end_header");

        for (int i = 0; i < points.Count; i++)
        {
            var pt = points[i];
            writer.WriteLine(string.Create(CultureInfo.InvariantCulture, $"{pt.X:F4} {pt.Y:F4} {pt.Z:F4} {pt.R} {pt.G} {pt.B} {pt.Norm:F4}"));
        }

        return points.Count;
    }

    /// <summary>
    /// Exports a 2D slice heatmap PNG using a zero-dependency pure-.NET RGBA8 PNG encoder
    /// (upscaled cleanly with subtle crosshair markers at the slice maximum).
    /// </summary>
    public static void ExportSlicePng(
        SarVolume3D volume,
        string path,
        SarSliceAxis axis = SarSliceAxis.Z,
        int? sliceIndex = null,
        int upscale = 6)
    {
        ArgumentNullException.ThrowIfNull(volume);
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        upscale = Math.Clamp(upscale, 1, 32);

        string? dir = Path.GetDirectoryName(Path.GetFullPath(path));
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);

        SarGridSpec g = volume.Grid;
        int wCells;
        int hCells;
        int axisLen;
        switch (axis)
        {
            case SarSliceAxis.X:
                wCells = g.Ny;
                hCells = g.Nz;
                axisLen = g.Nx;
                break;
            case SarSliceAxis.Y:
                wCells = g.Nx;
                hCells = g.Nz;
                axisLen = g.Ny;
                break;
            default:
                wCells = g.Nx;
                hCells = g.Ny;
                axisLen = g.Nz;
                break;
        }

        int sIdx = Math.Clamp(sliceIndex ?? (axisLen / 2), 0, axisLen - 1);
        float peak = MathF.Max(volume.PeakValue, 1e-6f);
        float sliceMax = 0f;
        int bestU = 0;
        int bestV = 0;

        for (int v = 0; v < hCells; v++)
        {
            for (int u = 0; u < wCells; u++)
            {
                float val = axis switch
                {
                    SarSliceAxis.X => volume.Intensity[g.FlatIndex(sIdx, u, v)],
                    SarSliceAxis.Y => volume.Intensity[g.FlatIndex(u, sIdx, v)],
                    _ => volume.Intensity[g.FlatIndex(u, v, sIdx)]
                };
                if (val > sliceMax)
                {
                    sliceMax = val;
                    bestU = u;
                    bestV = v;
                }
            }
        }

        int imgW = wCells * upscale;
        int imgH = hCells * upscale;
        byte[] raw = new byte[imgH * (1 + imgW * 4)];

        for (int py = 0; py < imgH; py++)
        {
            int rowStart = py * (1 + imgW * 4);
            raw[rowStart] = 0; // PNG filter type: None
            int v = hCells - 1 - (py / upscale); // origin at bottom-left
            for (int px = 0; px < imgW; px++)
            {
                int u = px / upscale;
                float val = axis switch
                {
                    SarSliceAxis.X => volume.Intensity[g.FlatIndex(sIdx, u, v)],
                    SarSliceAxis.Y => volume.Intensity[g.FlatIndex(u, sIdx, v)],
                    _ => volume.Intensity[g.FlatIndex(u, v, sIdx)]
                };
                float t = Math.Clamp(val / peak, 0f, 1f);
                (byte r, byte gr, byte b) = HeatmapColor(t);

                // Subtle white crosshair on slice peak cell center.
                bool onCross = (u == bestU && Math.Abs((py % upscale) - upscale / 2) == 0 && Math.Abs(v - bestV) <= 1) ||
                               (v == bestV && Math.Abs((px % upscale) - upscale / 2) == 0 && Math.Abs(u - bestU) <= 1);
                if (onCross && upscale >= 4)
                {
                    r = 255; gr = 255; b = 255;
                }

                int off = rowStart + 1 + px * 4;
                raw[off] = r;
                raw[off + 1] = gr;
                raw[off + 2] = b;
                raw[off + 3] = 255;
            }
        }

        WritePngRgba8(path, imgW, imgH, raw);
    }

    private static (byte R, byte G, byte B) HeatmapColor(float t)
    {
        // Smooth scientific colormap: deep navy -> cyan -> amber -> bright white-hot.
        t = Math.Clamp(t, 0f, 1f);
        if (t < 0.35f)
        {
            float s = t / 0.35f;
            return ((byte)(10 + 18 * s), (byte)(20 + 150 * s), (byte)(50 + 170 * s));
        }
        if (t < 0.70f)
        {
            float s = (t - 0.35f) / 0.35f;
            return ((byte)(28 + 215 * s), (byte)(170 + 35 * s), (byte)(220 - 170 * s));
        }
        {
            float s = (t - 0.70f) / 0.30f;
            return ((byte)(243 + 12 * s), (byte)(205 + 50 * s), (byte)(50 + 190 * s));
        }
    }

    private static void WritePngRgba8(string path, int width, int height, byte[] filteredScanlines)
    {
        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None);
        fs.Write(s_pngSignature);

        Span<byte> ihdr = stackalloc byte[13];
        BinaryPrimitives.WriteInt32BigEndian(ihdr[0..4], width);
        BinaryPrimitives.WriteInt32BigEndian(ihdr[4..8], height);
        ihdr[8] = 8; // bit depth
        ihdr[9] = 6; // RGBA
        ihdr[10] = 0; // compression
        ihdr[11] = 0; // filter
        ihdr[12] = 0; // interlace
        WriteChunk(fs, "IHDR"u8, ihdr);

        using var compressed = new MemoryStream();
        using (var zlib = new ZLibStream(compressed, CompressionLevel.Fastest, leaveOpen: true))
        {
            zlib.Write(filteredScanlines);
        }
        WriteChunk(fs, "IDAT"u8, compressed.GetBuffer().AsSpan(0, (int)compressed.Length));
        WriteChunk(fs, "IEND"u8, ReadOnlySpan<byte>.Empty);
    }

    private static void WriteChunk(Stream s, ReadOnlySpan<byte> type, ReadOnlySpan<byte> data)
    {
        Span<byte> lenBuf = stackalloc byte[4];
        BinaryPrimitives.WriteInt32BigEndian(lenBuf, data.Length);
        s.Write(lenBuf);
        s.Write(type);
        if (!data.IsEmpty)
        {
            s.Write(data);
        }
        uint crc = 0xFFFF_FFFFu;
        crc = UpdateCrc(crc, type);
        crc = UpdateCrc(crc, data);
        crc ^= 0xFFFF_FFFFu;
        Span<byte> crcBuf = stackalloc byte[4];
        BinaryPrimitives.WriteUInt32BigEndian(crcBuf, crc);
        s.Write(crcBuf);
    }

    private static uint[] BuildCrc32Table()
    {
        var table = new uint[256];
        for (uint n = 0; n < 256; n++)
        {
            uint c = n;
            for (int k = 0; k < 8; k++)
            {
                c = (c & 1) != 0 ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            table[n] = c;
        }
        return table;
    }

    private static uint UpdateCrc(uint crc, ReadOnlySpan<byte> data)
    {
        for (int i = 0; i < data.Length; i++)
        {
            crc = s_crcTable[(crc ^ data[i]) & 0xFF] ^ (crc >> 8);
        }
        return crc;
    }
}
