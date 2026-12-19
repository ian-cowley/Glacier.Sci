using Glacier.Sci.Optimize;
using Glacier.Sci.Sparse;
using Glacier.Sci.Stats;
using Xunit;

namespace Glacier.Sci.Tests;

public sealed class Wave1bHardeningTests
{
    [Fact]
    public void KolmogorovSmirnovTwoSample_ReturnsNaN_InsteadOfHanging_OnNaNInput()
    {
        double[] a = [1.0, double.NaN, 3.0];
        double[] b = [1.0, 2.0, 3.0];
        var res = HypothesisTests.KolmogorovSmirnovTwoSample(a, b);
        Assert.True(double.IsNaN(res.Statistic));
        Assert.True(double.IsNaN(res.PValue));
    }

    [Fact]
    public void NelderMead_1D_Converges_Without_Collapsing_And_Handles_NaN()
    {
        var result = NelderMeadMinimizer.Minimize(
            x => (x[0] - 3.0) * (x[0] - 3.0),
            [0.0],
            initialStep: 0.5,
            xTol: 1e-8,
            fTol: 1e-8,
            maxIterations: 500);
        Assert.True(result.Converged);
        Assert.InRange(result.Solution[0], 2.9999, 3.0001);

        var nanResult = NelderMeadMinimizer.Minimize(
            x => x[0] < 0.0 ? double.NaN : (x[0] - 2.0) * (x[0] - 2.0),
            [1.0],
            initialStep: 0.5,
            maxIterations: 200);
        Assert.True(double.IsFinite(nanResult.FunctionValue));
    }

    [Fact]
    public void CsrMatrix_And_CscMatrix_Reject_Mutated_OutOfBounds_Indices()
    {
        var csr = CsrMatrix.FromTriplets(2, 2, [0, 1], [0, 1], [2.0, 3.0]);
        csr.ColIndices[0] = 99;
        double[] x = [1.0, 1.0];
        double[] y = new double[2];
        Assert.Throws<InvalidOperationException>(() => csr.Multiply(x, y));
        Assert.Throws<InvalidOperationException>(() => csr.MultiplyTranspose(x, y));

        var csc = CscMatrix.FromTriplets(2, 2, [0, 1], [0, 1], [2.0, 3.0]);
        csc.RowIndices[0] = 99;
        Assert.Throws<InvalidOperationException>(() => csc.Multiply(x, y));
    }
}
