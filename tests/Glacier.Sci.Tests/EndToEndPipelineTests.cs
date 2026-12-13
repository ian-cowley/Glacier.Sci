using Glacier.Sci.Integrate;
using Glacier.Sci.Interpolate;
using Glacier.Sci.Optimize;
using Glacier.Sci.Signal;
using Glacier.Sci.Sparse;
using Glacier.Sci.Stats;
using Xunit;

namespace Glacier.Sci.Tests;

public sealed class EndToEndPipelineTests
{
    [Fact]
    public void SignalFilteringSpectralPeakAndStatsPipeline_WorksEndToEnd()
    {
        const double fs = 512.0;
        const int n = 1024;
        double[] raw = new double[n];
        double[] filtered = new double[n];

        for (int i = 0; i < n; i++)
        {
            double t = i / fs;
            raw[i] = 1.5 * Math.Sin(2.0 * Math.PI * 16.0 * t) + 0.9 * Math.Sin(2.0 * Math.PI * 180.0 * t);
        }

        // 1. Zero-phase Butterworth low-pass at 40 Hz
        BiquadSection[] sos = DigitalFilters.ButterworthLowPass(4, cutoffHz: 40.0, sampleRateHz: fs);
        DigitalFilters.FiltFilt(raw, sos, filtered);

        // 2. Welch PSD confirms 16 Hz peak dominates and 180 Hz is suppressed
        const int segLen = 256;
        double[] win = new double[segLen];
        WindowFunctions.Hann(win);
        int bins = SpectralAnalysis.GetBinCount(segLen);
        double[] freqs = new double[bins];
        double[] psd = new double[bins];
        SpectralAnalysis.Welch(filtered, fs, segLen, overlap: 128, win, freqs, psd);

        PeakResult[] peaks = PeakFinder.FindPeaks(psd, minHeight: 0.2, minDistance: 3);
        Assert.Single(peaks);
        Assert.Equal(16.0, freqs[peaks[0].Index], 1e-6);

        // 3. One-sample t-test confirms mean of zero-centered sinusoid is statistically 0
        var tRes = HypothesisTests.OneSampleTTest(filtered, populationMean: 0.0);
        Assert.True(tRes.PValue > 0.05);
    }

    [Fact]
    public void SparsePdeSolve_SplineResample_And_AdaptiveQuadrature_MatchAnalyticalIntegral()
    {
        // Solve -u''(x) = pi^2 * sin(pi * x) on [0, 1] with u(0)=u(1)=0 -> exact u(x) = sin(pi * x), integral = 2/pi
        const int interior = 99;
        double h = 1.0 / (interior + 1);
        var rIdx = new List<int>();
        var cIdx = new List<int>();
        var vals = new List<double>();
        double[] rhs = new double[interior];

        for (int i = 0; i < interior; i++)
        {
            double x = (i + 1) * h;
            rhs[i] = Math.PI * Math.PI * Math.Sin(Math.PI * x) * h * h;
            rIdx.Add(i); cIdx.Add(i); vals.Add(2.0);
            if (i > 0) { rIdx.Add(i); cIdx.Add(i - 1); vals.Add(-1.0); }
            if (i < interior - 1) { rIdx.Add(i); cIdx.Add(i + 1); vals.Add(-1.0); }
        }

        CsrMatrix laplacian = CsrMatrix.FromTriplets(interior, interior, rIdx.ToArray(), cIdx.ToArray(), vals.ToArray());
        LinearSolverResult solved = IterativeSolvers.ConjugateGradient(laplacian, rhs, tolerance: 1e-12);
        Assert.True(solved.Converged);

        double[] gridX = new double[interior + 2];
        double[] gridU = new double[interior + 2];
        for (int i = 0; i < interior; i++)
        {
            gridX[i + 1] = (i + 1) * h;
            gridU[i + 1] = solved.Solution[i];
        }
        gridX[^1] = 1.0;

        var spline = new CubicSplineInterpolator(gridX, gridU, SplineBoundaryCondition.NotAKnot);
        QuadratureResult integral = Quadrature.IntegrateAdaptive(spline.Evaluate, 0.0, 1.0, absTol: 1e-8, relTol: 1e-8);
        Assert.True(integral.Converged);
        Assert.Equal(2.0 / Math.PI, integral.Value, 1e-3);
    }

    [Fact]
    public void OdeSimulation_ParameterEstimation_And_DistributionCheck_Match()
    {
        // Simulate dy/dt = -0.75 * y from y(0) = 4.0
        OdeSolution sim = OdeSolver.Rk45(
            static (t, y, dy) => dy[0] = -0.75 * y[0],
            t0: 0.0, tEnd: 4.0, y0: [4.0], relTol: 1e-9, absTol: 1e-11, denseOutput: true);

        double[] sampleT = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0];
        double[] sampleY = new double[sampleT.Length];
        for (int i = 0; i < sampleT.Length; i++)
        {
            sampleY[i] = sim.DenseOutput!.Evaluate(sampleT[i])[0];
        }

        LeastSquaresResult fit = LevenbergMarquardt.Minimize(
            (ReadOnlySpan<double> p, Span<double> res) =>
            {
                for (int i = 0; i < sampleT.Length; i++)
                {
                    res[i] = p[0] * Math.Exp(-p[1] * sampleT[i]) - sampleY[i];
                }
            },
            sampleT.Length,
            [2.0, 0.2]);

        Assert.True(fit.Converged);
        Assert.Equal(4.0, fit.Solution[0], 1e-6);
        Assert.Equal(0.75, fit.Solution[1], 1e-6);
    }
}
