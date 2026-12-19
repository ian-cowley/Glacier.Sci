using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Glacier.Sci.Sparse;

/// <summary>
/// Compressed Sparse Column (CSC) matrix backed exclusively by flat primitive arrays with zero per-node objects.
/// </summary>
public sealed class CscMatrix
{
    public int Rows { get; }
    public int Cols { get; }
    public int NonZeroCount => Values.Length;
    public double[] Values { get; }
    public int[] RowIndices { get; }
    public int[] ColPointers { get; }

    public CscMatrix(int rows, int cols, double[] values, int[] rowIndices, int[] colPointers)
    {
        if (rows < 0 || cols < 0) throw new ArgumentOutOfRangeException(nameof(rows), "Matrix dimensions must be non-negative.");
        ArgumentNullException.ThrowIfNull(values);
        ArgumentNullException.ThrowIfNull(rowIndices);
        ArgumentNullException.ThrowIfNull(colPointers);
        if (values.Length != rowIndices.Length) throw new ArgumentException("Values and RowIndices must have identical length.");
        if (colPointers.Length != cols + 1) throw new ArgumentException("ColPointers length must equal Cols + 1.");
        if (colPointers[0] != 0 || colPointers[cols] != values.Length)
        {
            throw new ArgumentException("ColPointers endpoints must match 0 and NonZeroCount.");
        }

        for (int c = 0; c < cols; c++)
        {
            if (colPointers[c + 1] < colPointers[c])
            {
                throw new ArgumentException("ColPointers must be non-decreasing.");
            }
        }
        for (int k = 0; k < rowIndices.Length; k++)
        {
            if ((uint)rowIndices[k] >= (uint)rows)
            {
                throw new ArgumentOutOfRangeException(nameof(rowIndices), "Row index out of range.");
            }
        }

        Rows = rows;
        Cols = cols;
        Values = values;
        RowIndices = rowIndices;
        ColPointers = colPointers;
    }

    /// <summary>
    /// Builds a sorted CSC matrix from COO triplets, summing duplicate entries.
    /// </summary>
    public static CscMatrix FromTriplets(
        int rows,
        int cols,
        ReadOnlySpan<int> rowIndices,
        ReadOnlySpan<int> colIndices,
        ReadOnlySpan<double> values)
    {
        return CsrMatrix.FromTriplets(rows, cols, rowIndices, colIndices, values).ToCsc();
    }

    /// <summary>
    /// Computes y = A * x with strictly 0 B heap allocation.
    /// </summary>
    public void Multiply(ReadOnlySpan<double> x, Span<double> y)
    {
        if (x.Length < Cols) throw new ArgumentException("Input vector x is shorter than matrix column count.", nameof(x));
        if (y.Length < Rows) throw new ArgumentException("Output vector y is shorter than matrix row count.", nameof(y));

        int nnz = Values.Length;
        if (RowIndices.Length != nnz || ColPointers.Length != Cols + 1)
            throw new InvalidOperationException("CSC matrix backing arrays were mutated to inconsistent lengths.");
        int prev = ColPointers[0];
        if (prev < 0 || prev > nnz || ColPointers[Cols] != nnz)
            throw new InvalidOperationException("CSC matrix ColPointers bounds are invalid.");
        for (int c = 1; c <= Cols; c++)
        {
            int cur = ColPointers[c];
            if (cur < prev || cur > nnz)
                throw new InvalidOperationException("CSC matrix ColPointers are non-monotonic or out of bounds.");
            prev = cur;
        }
        for (int k = 0; k < nnz; k++)
        {
            if ((uint)RowIndices[k] >= (uint)Rows)
                throw new InvalidOperationException($"CSC matrix row index {RowIndices[k]} at {k} is out of range [0, {Rows}).");
        }

        y.Slice(0, Rows).Clear();
        ref double py = ref MemoryMarshal.GetReference(y);

        for (int c = 0; c < Cols; c++)
        {
            double xc = x[c];
            if (xc == 0.0) continue;
            int start = ColPointers[c];
            int end = ColPointers[c + 1];
            for (int k = start; k < end; k++)
            {
                Unsafe.Add(ref py, RowIndices[k]) += Values[k] * xc;
            }
        }
    }

    /// <summary>
    /// Converts this CSC matrix back to CSR format.
    /// </summary>
    public CsrMatrix ToCsr()
    {
        int nnz = NonZeroCount;
        int[] rowPtr = new int[Rows + 1];
        for (int k = 0; k < nnz; k++)
        {
            rowPtr[RowIndices[k] + 1]++;
        }
        for (int r = 0; r < Rows; r++)
        {
            rowPtr[r + 1] += rowPtr[r];
        }

        int[] colIdx = new int[nnz];
        double[] vals = new double[nnz];
        int[] cursor = ArrayPool<int>.Shared.Rent(Rows + 1);
        try
        {
            Array.Copy(rowPtr, cursor, Rows + 1);
            for (int c = 0; c < Cols; c++)
            {
                for (int k = ColPointers[c]; k < ColPointers[c + 1]; k++)
                {
                    int r = RowIndices[k];
                    int dest = cursor[r]++;
                    colIdx[dest] = c;
                    vals[dest] = Values[k];
                }
            }
            return new CsrMatrix(Rows, Cols, vals, colIdx, rowPtr);
        }
        finally
        {
            ArrayPool<int>.Shared.Return(cursor);
        }
    }
}
