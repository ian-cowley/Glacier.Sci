using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

namespace Glacier.Sci.Sparse;

/// <summary>
/// Compressed Sparse Row (CSR) matrix backed exclusively by flat primitive arrays with zero per-node heap objects.
/// </summary>
public sealed class CsrMatrix
{
    public int Rows { get; }
    public int Cols { get; }
    public int NonZeroCount => Values.Length;
    public double[] Values { get; }
    public int[] ColIndices { get; }
    public int[] RowPointers { get; }

    public CsrMatrix(int rows, int cols, double[] values, int[] colIndices, int[] rowPointers)
    {
        if (rows < 0 || cols < 0) throw new ArgumentOutOfRangeException(nameof(rows), "Matrix dimensions must be non-negative.");
        ArgumentNullException.ThrowIfNull(values);
        ArgumentNullException.ThrowIfNull(colIndices);
        ArgumentNullException.ThrowIfNull(rowPointers);
        if (values.Length != colIndices.Length) throw new ArgumentException("Values and ColIndices must have identical length.");
        if (rowPointers.Length != rows + 1) throw new ArgumentException("RowPointers length must equal Rows + 1.");
        if (rowPointers[0] != 0 || rowPointers[rows] != values.Length)
        {
            throw new ArgumentException("RowPointers endpoints must match 0 and NonZeroCount.");
        }

        for (int r = 0; r < rows; r++)
        {
            if (rowPointers[r + 1] < rowPointers[r])
            {
                throw new ArgumentException("RowPointers must be non-decreasing.");
            }
        }
        for (int k = 0; k < colIndices.Length; k++)
        {
            if ((uint)colIndices[k] >= (uint)cols)
            {
                throw new ArgumentOutOfRangeException(nameof(colIndices), "Column index out of range.");
            }
        }

        Rows = rows;
        Cols = cols;
        Values = values;
        ColIndices = colIndices;
        RowPointers = rowPointers;
    }

    /// <summary>
    /// Builds a sorted CSR matrix from COO triplets, summing duplicate entries.
    /// </summary>
    public static CsrMatrix FromTriplets(
        int rows,
        int cols,
        ReadOnlySpan<int> rowIndices,
        ReadOnlySpan<int> colIndices,
        ReadOnlySpan<double> values)
    {
        if (rows < 0 || cols < 0) throw new ArgumentOutOfRangeException(nameof(rows));
        if (rowIndices.Length != colIndices.Length || rowIndices.Length != values.Length)
        {
            throw new ArgumentException("Triplet spans must have equal length.");
        }

        int nnzRaw = values.Length;
        int[] rowPtr = new int[rows + 1];
        for (int k = 0; k < nnzRaw; k++)
        {
            int r = rowIndices[k];
            int c = colIndices[k];
            if ((uint)r >= (uint)rows || (uint)c >= (uint)cols)
            {
                throw new ArgumentOutOfRangeException(nameof(rowIndices), "Triplet index out of matrix bounds.");
            }
            rowPtr[r + 1]++;
        }

        for (int r = 0; r < rows; r++)
        {
            rowPtr[r + 1] += rowPtr[r];
        }

        int[] tempCols = ArrayPool<int>.Shared.Rent(Math.Max(1, nnzRaw));
        double[] tempVals = ArrayPool<double>.Shared.Rent(Math.Max(1, nnzRaw));
        int[] cursor = ArrayPool<int>.Shared.Rent(rows + 1);
        try
        {
            Array.Copy(rowPtr, cursor, rows + 1);
            for (int k = 0; k < nnzRaw; k++)
            {
                int r = rowIndices[k];
                int dest = cursor[r]++;
                tempCols[dest] = colIndices[k];
                tempVals[dest] = values[k];
            }

            // Sort each row by column index and merge duplicates in-place
            int writePos = 0;
            int[] outPtr = new int[rows + 1];
            for (int r = 0; r < rows; r++)
            {
                int start = rowPtr[r];
                int count = rowPtr[r + 1] - start;
                if (count > 0)
                {
                    tempCols.AsSpan(start, count).Sort(tempVals.AsSpan(start, count));
                    int curCol = tempCols[start];
                    double curVal = tempVals[start];
                    for (int idx = start + 1; idx < start + count; idx++)
                    {
                        if (tempCols[idx] == curCol)
                        {
                            curVal += tempVals[idx];
                        }
                        else
                        {
                            tempCols[writePos] = curCol;
                            tempVals[writePos] = curVal;
                            writePos++;
                            curCol = tempCols[idx];
                            curVal = tempVals[idx];
                        }
                    }
                    tempCols[writePos] = curCol;
                    tempVals[writePos] = curVal;
                    writePos++;
                }
                outPtr[r + 1] = writePos;
            }

            int[] finalCols = new int[writePos];
            double[] finalVals = new double[writePos];
            Array.Copy(tempCols, finalCols, writePos);
            Array.Copy(tempVals, finalVals, writePos);
            return new CsrMatrix(rows, cols, finalVals, finalCols, outPtr);
        }
        finally
        {
            ArrayPool<int>.Shared.Return(tempCols);
            ArrayPool<double>.Shared.Return(tempVals);
            ArrayPool<int>.Shared.Return(cursor);
        }
    }

    /// <summary>
    /// Converts a row-major dense matrix into CSR format, dropping entries with |val| &lt;= <paramref name="dropTolerance"/>.
    /// </summary>
    public static CsrMatrix FromDense(ReadOnlySpan<double> denseRowMajor, int rows, int cols, double dropTolerance = 0.0)
    {
        if (rows < 0 || cols < 0) throw new ArgumentOutOfRangeException(nameof(rows));
        if (denseRowMajor.Length != rows * cols) throw new ArgumentException("Dense span length must equal rows * cols.");

        int nnz = 0;
        for (int i = 0; i < denseRowMajor.Length; i++)
        {
            if (Math.Abs(denseRowMajor[i]) > dropTolerance) nnz++;
        }

        double[] vals = new double[nnz];
        int[] colsOut = new int[nnz];
        int[] rowPtr = new int[rows + 1];
        int pos = 0;

        for (int r = 0; r < rows; r++)
        {
            int rowOff = r * cols;
            for (int c = 0; c < cols; c++)
            {
                double v = denseRowMajor[rowOff + c];
                if (Math.Abs(v) > dropTolerance)
                {
                    vals[pos] = v;
                    colsOut[pos] = c;
                    pos++;
                }
            }
            rowPtr[r + 1] = pos;
        }

        return new CsrMatrix(rows, cols, vals, colsOut, rowPtr);
    }

    /// <summary>
    /// Computes y = A * x using SIMD hardware gather intrinsics (when supported) with strictly 0 B heap allocation.
    /// </summary>
    public unsafe void Multiply(ReadOnlySpan<double> x, Span<double> y)
    {
        if (x.Length < Cols) throw new ArgumentException("Input vector x is shorter than matrix column count.", nameof(x));
        if (y.Length < Rows) throw new ArgumentException("Output vector y is shorter than matrix row count.", nameof(y));
        if (Rows == 0) return;

        ValidateRuntimeBounds();

        fixed (double* px = &MemoryMarshal.GetReference(x))
        fixed (double* pVal = Values)
        fixed (int* pCol = ColIndices)
        fixed (int* pRow = RowPointers)
        fixed (double* py = &MemoryMarshal.GetReference(y))
        {
            if (Avx512F.IsSupported && Avx2.IsSupported)
            {
                for (int r = 0; r < Rows; r++)
                {
                    int start = pRow[r];
                    int end = pRow[r + 1];
                    int k = start;
                    Vector512<double> acc = Vector512<double>.Zero;
                    int limit = end - 8;
                    for (; k <= limit; k += 8)
                    {
                        Vector128<int> idxLo = Vector128.Load(pCol + k);
                        Vector128<int> idxHi = Vector128.Load(pCol + k + 4);
                        Vector512<double> vx = Vector512.Create(
                            Avx2.GatherVector256(px, idxLo, 8),
                            Avx2.GatherVector256(px, idxHi, 8));
                        Vector512<double> vv = Vector512.Load(pVal + k);
                        acc = Avx512F.FusedMultiplyAdd(vv, vx, acc);
                    }
                    double sum = Vector512.Sum(acc);
                    for (; k < end; k++)
                    {
                        sum += pVal[k] * px[pCol[k]];
                    }
                    py[r] = sum;
                }
            }
            else if (Avx2.IsSupported)
            {
                for (int r = 0; r < Rows; r++)
                {
                    int start = pRow[r];
                    int end = pRow[r + 1];
                    int k = start;
                    Vector256<double> acc = Vector256<double>.Zero;
                    int limit = end - 4;
                    for (; k <= limit; k += 4)
                    {
                        Vector128<int> idx = Vector128.Load(pCol + k);
                        Vector256<double> vx = Avx2.GatherVector256(px, idx, 8);
                        Vector256<double> vv = Vector256.Load(pVal + k);
                        acc = Fma.IsSupported ? Fma.MultiplyAdd(vv, vx, acc) : acc + vv * vx;
                    }
                    double sum = Vector256.Sum(acc);
                    for (; k < end; k++)
                    {
                        sum += pVal[k] * px[pCol[k]];
                    }
                    py[r] = sum;
                }
            }
            else if (AdvSimd.Arm64.IsSupported)
            {
                for (int r = 0; r < Rows; r++)
                {
                    int start = pRow[r];
                    int end = pRow[r + 1];
                    int k = start;
                    Vector128<double> acc0 = Vector128<double>.Zero;
                    Vector128<double> acc1 = Vector128<double>.Zero;
                    int limit4 = end - 4;
                    for (; k <= limit4; k += 4)
                    {
                        Vector128<double> vx0 = Vector128.Create(px[pCol[k]], px[pCol[k + 1]]);
                        Vector128<double> vv0 = Vector128.Load(pVal + k);
                        acc0 = AdvSimd.Arm64.FusedMultiplyAdd(acc0, vv0, vx0);

                        Vector128<double> vx1 = Vector128.Create(px[pCol[k + 2]], px[pCol[k + 3]]);
                        Vector128<double> vv1 = Vector128.Load(pVal + k + 2);
                        acc1 = AdvSimd.Arm64.FusedMultiplyAdd(acc1, vv1, vx1);
                    }
                    Vector128<double> acc = AdvSimd.Arm64.Add(acc0, acc1);
                    int limit2 = end - 2;
                    for (; k <= limit2; k += 2)
                    {
                        Vector128<double> vx = Vector128.Create(px[pCol[k]], px[pCol[k + 1]]);
                        Vector128<double> vv = Vector128.Load(pVal + k);
                        acc = AdvSimd.Arm64.FusedMultiplyAdd(acc, vv, vx);
                    }
                    double sum = AdvSimd.Arm64.AddPairwiseScalar(acc).ToScalar();
                    for (; k < end; k++)
                    {
                        sum += pVal[k] * px[pCol[k]];
                    }
                    py[r] = sum;
                }
            }
            else
            {
                for (int r = 0; r < Rows; r++)
                {
                    int start = pRow[r];
                    int end = pRow[r + 1];
                    int k = start;
                    double sum0 = 0.0, sum1 = 0.0, sum2 = 0.0, sum3 = 0.0;
                    int limit = end - 4;
                    for (; k <= limit; k += 4)
                    {
                        sum0 += pVal[k] * px[pCol[k]];
                        sum1 += pVal[k + 1] * px[pCol[k + 1]];
                        sum2 += pVal[k + 2] * px[pCol[k + 2]];
                        sum3 += pVal[k + 3] * px[pCol[k + 3]];
                    }
                    double sum = (sum0 + sum1) + (sum2 + sum3);
                    for (; k < end; k++)
                    {
                        sum += pVal[k] * px[pCol[k]];
                    }
                    py[r] = sum;
                }
            }
        }
    }

    /// <summary>
    /// Computes y = A^T * x with strictly 0 B heap allocation.
    /// </summary>
    public void MultiplyTranspose(ReadOnlySpan<double> x, Span<double> y)
    {
        if (x.Length < Rows) throw new ArgumentException("Input vector x is shorter than matrix row count.", nameof(x));
        if (y.Length < Cols) throw new ArgumentException("Output vector y is shorter than matrix column count.", nameof(y));
        if (Rows == 0)
        {
            y.Slice(0, Cols).Clear();
            return;
        }

        ValidateRuntimeBounds();

        y.Slice(0, Cols).Clear();
        ref double py = ref MemoryMarshal.GetReference(y);

        for (int r = 0; r < Rows; r++)
        {
            double xr = x[r];
            if (xr == 0.0) continue;
            int start = RowPointers[r];
            int end = RowPointers[r + 1];
            for (int k = start; k < end; k++)
            {
                Unsafe.Add(ref py, ColIndices[k]) += Values[k] * xr;
            }
        }
    }

    /// <summary>
    /// Extracts the main diagonal of the matrix into <paramref name="diagonal"/> with 0 B allocation.
    /// </summary>
    public void ExtractDiagonal(Span<double> diagonal)
    {
        int n = Math.Min(Rows, Cols);
        if (diagonal.Length < n) throw new ArgumentException("Destination span is shorter than min(Rows, Cols).", nameof(diagonal));

        diagonal.Slice(0, n).Clear();
        for (int r = 0; r < n; r++)
        {
            int start = RowPointers[r];
            int end = RowPointers[r + 1];
            int idx = Array.BinarySearch(ColIndices, start, end - start, r);
            if (idx >= 0)
            {
                diagonal[r] = Values[idx];
            }
        }
    }

    private void ValidateRuntimeBounds()
    {
        int nnz = Values.Length;
        if (ColIndices.Length != nnz || RowPointers.Length != Rows + 1)
            throw new InvalidOperationException("CSR matrix backing arrays were mutated to inconsistent lengths.");
        int prev = RowPointers[0];
        if (prev < 0 || prev > nnz || RowPointers[Rows] != nnz)
            throw new InvalidOperationException("CSR matrix RowPointers bounds are invalid.");
        for (int r = 1; r <= Rows; r++)
        {
            int cur = RowPointers[r];
            if (cur < prev || cur > nnz)
                throw new InvalidOperationException("CSR matrix RowPointers are non-monotonic or out of bounds.");
            prev = cur;
        }
        for (int k = 0; k < nnz; k++)
        {
            if ((uint)ColIndices[k] >= (uint)Cols)
                throw new InvalidOperationException($"CSR matrix column index {ColIndices[k]} at {k} is out of range [0, {Cols}).");
        }
    }

    /// <summary>
    /// Converts this CSR matrix into Compressed Sparse Column (CSC) format.
    /// </summary>
    public CscMatrix ToCsc()
    {
        int nnz = NonZeroCount;
        int[] colPtr = new int[Cols + 1];
        for (int k = 0; k < nnz; k++)
        {
            colPtr[ColIndices[k] + 1]++;
        }
        for (int c = 0; c < Cols; c++)
        {
            colPtr[c + 1] += colPtr[c];
        }

        int[] rowIdx = new int[nnz];
        double[] vals = new double[nnz];
        int[] cursor = ArrayPool<int>.Shared.Rent(Cols + 1);
        try
        {
            Array.Copy(colPtr, cursor, Cols + 1);
            for (int r = 0; r < Rows; r++)
            {
                for (int k = RowPointers[r]; k < RowPointers[r + 1]; k++)
                {
                    int c = ColIndices[k];
                    int dest = cursor[c]++;
                    rowIdx[dest] = r;
                    vals[dest] = Values[k];
                }
            }
            return new CscMatrix(Rows, Cols, vals, rowIdx, colPtr);
        }
        finally
        {
            ArrayPool<int>.Shared.Return(cursor);
        }
    }
}
