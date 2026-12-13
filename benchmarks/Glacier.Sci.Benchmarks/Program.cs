using System.Diagnostics;
using BenchmarkDotNet.Attributes;
using BenchmarkDotNet.Running;
using Glacier.Sci.Integrate;
using Glacier.Sci.Interpolate;
using Glacier.Sci.Optimize;
using Glacier.Sci.Signal;
using Glacier.Sci.Sparse;
using Glacier.Sci.Special;
using Glacier.Sci.Stats;

namespace Glacier.Sci.Benchmarks;

public static class Program
{
    public static void Main(string[] args)
    {
        if (args.Contains("--quick", StringComparer.OrdinalIgnoreCase))
        {
            RunQuickTimingProbe();
            return;
        }

        BenchmarkRunner.Run<SciBenchmarks>();
    }

    private static void RunQuickTimingProbe()
    {
        var bench = new SciBenchmarks();
        bench.GlobalSetup();

        // Warmup JIT
        for (int i = 0; i < 20; i++)
        {
            bench.FftRadix2_1024();
            bench.FftBluestein_1000();
            bench.SimdMeanVariance_100K();
            bench.FirConvolve_1024_31();
            bench.ButterworthFiltFilt_1024();
            bench.SparseCsrSpMv_10K();
            bench.ConjugateGradient_1K();
            bench.CubicSplineEval_10K();
            bench.QuadratureG7K15();
            bench.OdeRk45Harmonic();
            bench.BfgsRosenbrock();
            bench.SpecialFunctionsBatch();
        }

        Console.WriteLine("| Operation | Size / Params | Iterations | Mean (us) | Alloc (B) |");
        Console.WriteLine("| :--- | :--- | ---: | ---: | ---: |");
        Measure("Fft.Forward (Radix-2)", "N=1024", 5000, bench.FftRadix2_1024);
        Measure("Fft.Forward (Bluestein)", "N=1000", 500, bench.FftBluestein_1000);
        Measure("DescriptiveStats (Mean+Var)", "N=100,000", 2000, () => _ = bench.SimdMeanVariance_100K());
        Measure("DigitalFilters.FirConvolve", "N=1024, M=31", 5000, bench.FirConvolve_1024_31);
        Measure("DigitalFilters.FiltFilt", "N=1024, 4th-order", 2000, bench.ButterworthFiltFilt_1024);
        Measure("CsrMatrix.Multiply (SpMV)", "10K x 10K, ~30K nnz", 5000, bench.SparseCsrSpMv_10K);
        Measure("IterativeSolvers.CG (Jacobi)", "1K x 1K SPD", 200, () => _ = bench.ConjugateGradient_1K());
        Measure("CubicSplineInterpolator.Eval", "10,000 points", 1000, bench.CubicSplineEval_10K);
        Measure("Quadrature.IntegrateAdaptive", "G7-K15 sqrt(x)", 1000, () => _ = bench.QuadratureG7K15());
        Measure("OdeSolver.Rk45", "Harmonic [0, 2pi]", 500, () => _ = bench.OdeRk45Harmonic());
        Measure("BfgsMinimizer.Minimize", "2D Rosenbrock", 500, () => _ = bench.BfgsRosenbrock());
        Measure("SpecialFunctions (Erf+Gamma+J0)", "1,000 evals", 500, () => _ = bench.SpecialFunctionsBatch());
    }

    private static void Measure(string name, string size, int iters, Action action)
    {
        long allocBefore = GC.GetAllocatedBytesForCurrentThread();
        action();
        long allocAfter = GC.GetAllocatedBytesForCurrentThread();
        long alloc = allocAfter - allocBefore;

        var sw = Stopwatch.StartNew();
        for (int i = 0; i < iters; i++)
        {
            action();
        }
        sw.Stop();

        double meanUs = sw.Elapsed.TotalMicroseconds / iters;
        Console.WriteLine($"| {name} | {size} | {iters} | {meanUs:F3} | {alloc} |");
    }
}

[MemoryDiagnoser]
public class SciBenchmarks
{
    private double[] _fftRe1024 = null!;
    private double[] _fftIm1024 = null!;
    private double[] _fftRe1000 = null!;
    private double[] _fftIm1000 = null!;
    private double[] _stats100K = null!;
    private double[] _sig1024 = null!;
    private double[] _firKernel31 = null!;
    private double[] _sigOut1024 = null!;
    private BiquadSection[] _sos4 = null!;
    private CsrMatrix _csr10K = null!;
    private double[] _x10K = null!;
    private double[] _y10K = null!;
    private CsrMatrix _csr1K = null!;
    private double[] _b1K = null!;
    private double[] _x1K = null!;
    private CubicSplineInterpolator _spline = null!;
    private double[] _evalXs = null!;
    private double[] _evalYs = null!;

    [GlobalSetup]
    public void GlobalSetup()
    {
        _fftRe1024 = new double[1024];
        _fftIm1024 = new double[1024];
        for (int i = 0; i < 1024; i++) _fftRe1024[i] = Math.Sin(i * 0.05);

        _fftRe1000 = new double[1000];
        _fftIm1000 = new double[1000];
        for (int i = 0; i < 1000; i++) _fftRe1000[i] = Math.Sin(i * 0.05);

        _stats100K = new double[100_000];
        for (int i = 0; i < _stats100K.Length; i++) _stats100K[i] = Math.Sin(i * 0.01) + 1.5;

        _sig1024 = new double[1024];
        _sigOut1024 = new double[1024];
        for (int i = 0; i < 1024; i++) _sig1024[i] = Math.Sin(i * 0.1) + 0.5 * Math.Cos(i * 0.8);
        _firKernel31 = new double[31];
        Array.Fill(_firKernel31, 1.0 / 31.0);
        _sos4 = DigitalFilters.ButterworthLowPass(4, 50.0, 1000.0);

        _csr10K = BuildTridiagonal(10_000, 4.0, -1.0);
        _x10K = new double[10_000];
        _y10K = new double[10_000];
        Array.Fill(_x10K, 1.0);

        _csr1K = BuildTridiagonal(1000, 4.0, -1.0);
        _b1K = new double[1000];
        _x1K = new double[1000];
        Array.Fill(_b1K, 2.0);

        double[] sx = new double[100];
        double[] sy = new double[100];
        for (int i = 0; i < 100; i++)
        {
            sx[i] = i * 0.1;
            sy[i] = Math.Sin(sx[i]);
        }
        _spline = new CubicSplineInterpolator(sx, sy);
        _evalXs = new double[10_000];
        _evalYs = new double[10_000];
        for (int i = 0; i < _evalXs.Length; i++) _evalXs[i] = i * (9.9 / 10_000.0);
    }

    private static CsrMatrix BuildTridiagonal(int n, double diag, double off)
    {
        int nnz = 3 * n - 2;
        int[] r = new int[nnz];
        int[] c = new int[nnz];
        double[] v = new double[nnz];
        int p = 0;
        for (int i = 0; i < n; i++)
        {
            r[p] = i; c[p] = i; v[p] = diag; p++;
            if (i > 0) { r[p] = i; c[p] = i - 1; v[p] = off; p++; }
            if (i < n - 1) { r[p] = i; c[p] = i + 1; v[p] = off; p++; }
        }
        return CsrMatrix.FromTriplets(n, n, r, c, v);
    }

    [Benchmark]
    public void FftRadix2_1024() => Fft.Forward(_fftRe1024, _fftIm1024);

    [Benchmark]
    public void FftBluestein_1000() => Fft.Forward(_fftRe1000, _fftIm1000);

    [Benchmark]
    public double SimdMeanVariance_100K() => DescriptiveStats.Variance(_stats100K);

    [Benchmark]
    public void FirConvolve_1024_31() => DigitalFilters.FirConvolve(_sig1024, _firKernel31, _sigOut1024);

    [Benchmark]
    public void ButterworthFiltFilt_1024() => DigitalFilters.FiltFilt(_sig1024, _sos4, _sigOut1024);

    [Benchmark]
    public void SparseCsrSpMv_10K() => _csr10K.Multiply(_x10K, _y10K);

    [Benchmark]
    public IterativeSolveStatus ConjugateGradient_1K()
    {
        Array.Clear(_x1K);
        return IterativeSolvers.ConjugateGradient(_csr1K, _b1K, _x1K, tolerance: 1e-10);
    }

    [Benchmark]
    public void CubicSplineEval_10K() => _spline.Evaluate(_evalXs, _evalYs);

    [Benchmark]
    public QuadratureResult QuadratureG7K15() => Quadrature.IntegrateAdaptive(Math.Sqrt, 0.0, 1.0);

    [Benchmark]
    public OdeSolution OdeRk45Harmonic() =>
        OdeSolver.Rk45(static (t, y, dy) => { dy[0] = y[1]; dy[1] = -y[0]; }, 0.0, 2.0 * Math.PI, [1.0, 0.0]);

    [Benchmark]
    public OptimizationResult BfgsRosenbrock() =>
        BfgsMinimizer.Minimize(
            static x => { double a = 1.0 - x[0]; double b = x[1] - x[0] * x[0]; return a * a + 100.0 * b * b; },
            [-1.2, 1.0],
            static (x, g) => { double t1 = x[1] - x[0] * x[0]; g[0] = -2.0 * (1.0 - x[0]) - 400.0 * x[0] * t1; g[1] = 200.0 * t1; });

    [Benchmark]
    public double SpecialFunctionsBatch()
    {
        double acc = 0.0;
        for (int i = 1; i <= 1000; i++)
        {
            double x = i * 0.01;
            acc += SpecialFunctions.Erf(x) + SpecialFunctions.LogGamma(x + 1.0) + SpecialFunctions.BesselJ0(x);
        }
        return acc;
    }
}
