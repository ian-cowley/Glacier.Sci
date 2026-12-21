namespace Glacier.Sci.Tests;

using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.Arm;
using Glacier.Sci.Sparse;
using Xunit;
using Xunit.Abstractions;

public sealed class Arm64NeonParityTests
{
    private readonly ITestOutputHelper _output;

    public Arm64NeonParityTests(ITestOutputHelper output)
    {
        _output = output;
    }

    [Fact]
    public void Architecture_ReportsExpectedArm64NeonSupport()
    {
        if (RuntimeInformation.ProcessArchitecture == Architecture.Arm64)
        {
            Assert.True(AdvSimd.IsSupported, "Expected AdvSimd.IsSupported on ARM64.");
            Assert.True(AdvSimd.Arm64.IsSupported, "Expected AdvSimd.Arm64.IsSupported on ARM64.");
        }

        _output.WriteLine($"[PARITY] Architecture={RuntimeInformation.ProcessArchitecture}, AdvSimd={AdvSimd.IsSupported}, AdvSimd.Arm64={AdvSimd.Arm64.IsSupported}");
    }

    [Fact]
    public void CsrMatrix_Multiply_MatchesScalarReferenceAcrossRowLengths()
    {
        var rng = new Random(31415);
        int cols = 64;
        // Row lengths covering 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 33, 64
        int[] rowLengths = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 33, 64];
        int rows = rowLengths.Length;

        var rIdx = new List<int>();
        var cIdx = new List<int>();
        var vals = new List<double>();

        for (int r = 0; r < rows; r++)
        {
            int count = rowLengths[r];
            for (int j = 0; j < count; j++)
            {
                int c = (j * 7 + r * 3) % cols;
                rIdx.Add(r);
                cIdx.Add(c);
                vals.Add(rng.NextDouble() * 10.0 - 5.0);
            }
        }

        CsrMatrix csr = CsrMatrix.FromTriplets(rows, cols, rIdx.ToArray(), cIdx.ToArray(), vals.ToArray());

        double[] x = new double[cols];
        for (int c = 0; c < cols; c++)
            x[c] = rng.NextDouble() * 4.0 - 2.0;

        double[] actual = new double[rows];
        csr.Multiply(x, actual);

        double[] expected = new double[rows];
        double maxAbsErr = 0.0;
        double dot = 0.0, normA = 0.0, normB = 0.0;

        for (int r = 0; r < rows; r++)
        {
            double sum = 0.0;
            for (int k = csr.RowPointers[r]; k < csr.RowPointers[r + 1]; k++)
                sum += csr.Values[k] * x[csr.ColIndices[k]];
            expected[r] = sum;

            Assert.False(double.IsNaN(actual[r]) || double.IsInfinity(actual[r]));
            double err = Math.Abs(expected[r] - actual[r]);
            if (err > maxAbsErr) maxAbsErr = err;
            Assert.True(err <= 1e-12, $"SpMV mismatch at row={r}: expected={expected[r]}, actual={actual[r]}, err={err}");

            dot += expected[r] * actual[r];
            normA += expected[r] * expected[r];
            normB += actual[r] * actual[r];
        }

        double cosSim = dot / (Math.Sqrt(normA) * Math.Sqrt(normB));
        Assert.True(cosSim >= 0.999999999999);
        _output.WriteLine($"[PARITY] CsrMatrix.Multiply (row sweep): maxAbsErr={maxAbsErr:E3}, cosSim={cosSim:F12}");
    }

    [Fact]
    public void CsrMatrix_Multiply_LargeRandomSparse_MatchesScalarReference()
    {
        var rng = new Random(271828);
        const int n = 256;
        var rIdx = new List<int>(n * 17);
        var cIdx = new List<int>(n * 17);
        var vals = new List<double>(n * 17);

        for (int r = 0; r < n; r++)
        {
            int nnzRow = 1 + (r % 23);
            for (int j = 0; j < nnzRow; j++)
            {
                rIdx.Add(r);
                cIdx.Add(rng.Next(n));
                vals.Add(rng.NextDouble() * 6.0 - 3.0);
            }
        }

        CsrMatrix csr = CsrMatrix.FromTriplets(n, n, rIdx.ToArray(), cIdx.ToArray(), vals.ToArray());
        double[] x = new double[n];
        for (int i = 0; i < n; i++)
            x[i] = rng.NextDouble() * 2.0 - 1.0;

        double[] actual = new double[n];
        csr.Multiply(x, actual);

        double maxAbsErr = 0.0;
        double dot = 0.0, normA = 0.0, normB = 0.0;
        for (int r = 0; r < n; r++)
        {
            double expected = 0.0;
            for (int k = csr.RowPointers[r]; k < csr.RowPointers[r + 1]; k++)
                expected += csr.Values[k] * x[csr.ColIndices[k]];

            Assert.False(double.IsNaN(actual[r]) || double.IsInfinity(actual[r]));
            double err = Math.Abs(expected - actual[r]);
            if (err > maxAbsErr) maxAbsErr = err;
            Assert.True(err <= 1e-12, $"Large SpMV mismatch at row={r}: expected={expected}, actual={actual[r]}, err={err}");

            dot += expected * actual[r];
            normA += expected * expected;
            normB += actual[r] * actual[r];
        }

        double cosSim = dot / (Math.Sqrt(normA) * Math.Sqrt(normB));
        Assert.True(cosSim >= 0.999999999999);
        _output.WriteLine($"[PARITY] CsrMatrix.Multiply (256x256 sparse): maxAbsErr={maxAbsErr:E3}, cosSim={cosSim:F12}");
    }
}
