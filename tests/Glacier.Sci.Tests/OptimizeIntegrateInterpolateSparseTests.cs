using Glacier.Sci.Integrate;
using Glacier.Sci.Interpolate;
using Glacier.Sci.Optimize;
using Glacier.Sci.Sparse;
using Xunit;

namespace Glacier.Sci.Tests;

public sealed class OptimizeIntegrateInterpolateSparseTests
{
    [Fact]
    public void Bfgs_And_NelderMead_CoverFiniteDiffAndEdgeCases()
    {
        static double Quadratic(ReadOnlySpan<double> x) => (x[0] - 2.0) * (x[0] - 2.0) + 4.0 * (x[1] + 1.0) * (x[1] + 1.0);

        // Finite-difference L-BFGS (gradient: null) + Rosenbrock triggering Wolfe line-search zoom & message properties
        var bfgsFd = BfgsMinimizer.Minimize(Quadratic, [0.0, 0.0]);
        Assert.True(bfgsFd.Converged);
        Assert.Equal(2.0, bfgsFd.Solution[0], 1e-5);
        Assert.Equal(-1.0, bfgsFd.Solution[1], 1e-5);
        Assert.True(bfgsFd.FunctionEvaluations > 0 && bfgsFd.Iterations >= 0 && bfgsFd.Message.Length > 0);

        var bfgsRosen = BfgsMinimizer.Minimize(
            static x => (1.0 - x[0]) * (1.0 - x[0]) + 100.0 * (x[1] - x[0] * x[0]) * (x[1] - x[0] * x[0]),
            [-1.2, 1.0],
            gradTol: 1e-8);
        Assert.True(bfgsRosen.Converged);
        Assert.Equal(1.0, bfgsRosen.Solution[0], 1e-4);

        // L-BFGS steepest-descent fallback & Wolfe zoom (non-convex / wall objective)
        var bfgsWall = BfgsMinimizer.Minimize(
            static x => x[0] > 5.0 ? double.NaN : (x[0] - 1.0) * (x[0] - 1.0) + (x[1] + 2.0) * (x[1] + 2.0),
            [0.0, 0.0],
            static (x, g) => { g[0] = 2.0 * (x[0] - 1.0); g[1] = 2.0 * (x[1] + 2.0); });
        Assert.True(bfgsWall.Converged);

        var bfgsBadGrad = BfgsMinimizer.Minimize(
            Quadratic,
            [2.5, -1.0],
            static (x, g) => { g[0] = -(x[0] - 2.0); g[1] = -(x[1] + 1.0); }, // ascent gradient forces steepest descent reset + line search fail
            maxIterations: 3);
        Assert.False(bfgsBadGrad.Converged);

        // MaxIterations = 1 returns non-converged cleanly
        var bfgsNoConv = BfgsMinimizer.Minimize(Quadratic, [5.0, 5.0], maxIterations: 1, gradTol: 1e-15);
        Assert.False(bfgsNoConv.Converged);

        Assert.Throws<ArgumentException>(() => BfgsMinimizer.Minimize(Quadratic, ReadOnlySpan<double>.Empty));
        Assert.Throws<ArgumentOutOfRangeException>(() => BfgsMinimizer.Minimize(Quadratic, [1.0], historySize: 0));

        // Nelder-Mead starting at zero + shrink on quantized step surface + maxIterations limit
        var nmZero = NelderMeadMinimizer.Minimize(Quadratic, [0.0, 0.0]);
        Assert.True(nmZero.Converged);
        var nmNoConv = NelderMeadMinimizer.Minimize(Quadratic, [10.0, 10.0], maxIterations: 3);
        Assert.False(nmNoConv.Converged);
        var nmShrink = NelderMeadMinimizer.Minimize(x => Math.Abs(x[0] - 1.0) + Math.Abs(x[1] - 2.0) + ((Math.Abs(x[0]) > 0.02 && Math.Abs(x[1]) > 0.02) ? 0.0 : 100.0), [0.0, 0.0], initialStep: 0.2, maxIterations: 500);
        Assert.True(double.IsFinite(nmShrink.FunctionValue));
        Assert.Throws<ArgumentException>(() => NelderMeadMinimizer.Minimize(Quadratic, ReadOnlySpan<double>.Empty));
    }

    [Fact]
    public void Brent_Newton_And_LevenbergMarquardt_CoverAllPathsAndGuards()
    {
        var min1d = BrentOptimizer.MinimizeScalar(x => (x - 2.3) * (x - 2.3) + 1.5, -5.0, 5.0);
        Assert.True(min1d.Converged);
        Assert.Equal(2.3, min1d.Point, 1e-9);
        Assert.Equal(1.5, min1d.FunctionValue, 1e-12);
        Assert.True(min1d.Iterations > 0 && min1d.FunctionEvaluations > 0);

        // BrentQ inverse quadratic interpolation & bisection branches
        var bqCubic = BrentOptimizer.BrentQ(x => x * x * x - 2.0 * x - 5.0, 2.0, 3.0);
        Assert.True(bqCubic.Converged);
        Assert.Equal(2.0945514815423265, bqCubic.Point, 1e-11);
        var bqSteep = BrentOptimizer.BrentQ(x => Math.Exp(20.0 * (x - 0.8)) - 1.0, 0.0, 1.0);
        Assert.True(bqSteep.Converged);
        Assert.Equal(0.8, bqSteep.Point, 1e-10);

        Assert.False(BrentOptimizer.MinimizeScalar(x => x * x, -5.0, 5.0, maxIterations: 1).Converged);
        Assert.Throws<ArgumentException>(() => BrentOptimizer.MinimizeScalar(x => x, 5.0, 5.0));
        Assert.Throws<ArgumentOutOfRangeException>(() => BrentOptimizer.MinimizeScalar(x => x, 0.0, 1.0, tolerance: 0.0));

        // BrentQ endpoint roots & non-convergence & opposite-sign guard
        Assert.Equal(0.0, BrentOptimizer.BrentQ(x => x, 0.0, 1.0).Point);
        Assert.Equal(1.0, BrentOptimizer.BrentQ(x => x - 1.0, 0.0, 1.0).Point);
        Assert.False(BrentOptimizer.BrentQ(x => Math.Cos(x) - x, 0.0, 1.0, maxIterations: 1).Converged);
        Assert.Throws<ArgumentException>(() => BrentOptimizer.BrentQ(x => x * x + 1.0, -1.0, 1.0));
        Assert.Throws<ArgumentOutOfRangeException>(() => BrentOptimizer.BrentQ(x => x, -1.0, 1.0, tolerance: 0.0));

        // 1D Newton FD overload, zero-derivative stall, maxIter
        var nrFd = NewtonRaphson.FindRoot(x => x * x * x - 2.0, 1.5);
        Assert.True(nrFd.Converged);
        Assert.Equal(Math.Cbrt(2.0), nrFd.Point, 1e-10);
        Assert.False(NewtonRaphson.FindRoot(x => x * x + 1.0, x => 0.0, 0.0).Converged);
        Assert.False(NewtonRaphson.FindRoot(x => Math.Sin(x) - 0.5, x => Math.Cos(x), 0.0, maxIterations: 1, tolerance: 1e-15).Converged);

        // 2D Newton with analytic Jacobian & singular Jacobian
        var nr2d = NewtonRaphson.FindRoot(
            (ReadOnlySpan<double> v, Span<double> f) => { f[0] = v[0] * v[0] + v[1] * v[1] - 4.0; f[1] = v[0] - v[1]; },
            [2.0, 0.5],
            (ReadOnlySpan<double> v, Span<double> j) => { j[0] = 2.0 * v[0]; j[1] = 2.0 * v[1]; j[2] = 1.0; j[3] = -1.0; });
        Assert.True(nr2d.Converged);
        var nrSing = NewtonRaphson.FindRoot(
            (ReadOnlySpan<double> v, Span<double> f) => { f[0] = v[0] + 1.0; f[1] = v[0] + 2.0; },
            [1.0, 1.0]);
        Assert.False(nrSing.Converged);
        Assert.Throws<ArgumentException>(() => NewtonRaphson.FindRoot((v, f) => { }, ReadOnlySpan<double>.Empty));

        // Levenberg-Marquardt with analytic Jacobian + guards
        double[] tData = [0, 1, 2, 3];
        double[] yData = [2.0, 4.0, 6.0, 8.0];
        var lmAnalytic = LevenbergMarquardt.Minimize(
            (ReadOnlySpan<double> p, Span<double> r) =>
            {
                for (int i = 0; i < 4; i++) r[i] = p[0] * tData[i] + p[1] - yData[i];
            },
            4,
            [0.5, 0.5],
            (ReadOnlySpan<double> p, Span<double> j) =>
            {
                for (int i = 0; i < 4; i++) { j[i * 2] = tData[i]; j[i * 2 + 1] = 1.0; }
            });
        Assert.True(lmAnalytic.Converged);
        Assert.Equal(2.0, lmAnalytic.Solution[0], 1e-7);
        Assert.Equal(2.0, lmAnalytic.Solution[1], 1e-7);
        Assert.True(lmAnalytic.Cost < 1e-12 && lmAnalytic.Residuals.Length == 4 && lmAnalytic.Iterations >= 0 && lmAnalytic.FunctionEvaluations > 0 && lmAnalytic.Message.Length > 0);

        // LM singular Jacobian + maxIterations non-convergence
        var lmSingular = LevenbergMarquardt.Minimize((p, r) => { r[0] = 1.0; r[1] = 2.0; }, 2, [0.5], maxIterations: 2, tolerance: 1e-15);
        Assert.Single(lmSingular.Solution);
        var lmNoConv = LevenbergMarquardt.Minimize(
            (p, r) => { r[0] = Math.Exp(p[0]) - 2.0; r[1] = p[0] * p[0] - 1.0; },
            2, [5.0], maxIterations: 1, tolerance: 1e-15);
        Assert.False(lmNoConv.Converged);
        Assert.Throws<ArgumentException>(() => LevenbergMarquardt.Minimize((p, r) => { }, 2, ReadOnlySpan<double>.Empty));
        Assert.Throws<ArgumentException>(() => LevenbergMarquardt.Minimize((p, r) => { }, 1, [1.0, 2.0]));
    }

    [Fact]
    public void Quadrature_And_OdeSolver_CoverNonUniformBackwardAndEdgeCases()
    {
        // Uniform & non-uniform Trapezoid / Simpson edge lengths
        Assert.Equal(0.0, Quadrature.Trapezoid([1.0]));
        Assert.Equal(0.0, Quadrature.Trapezoid([0.0], [1.0]));
        Assert.Equal(4.0, Quadrature.Trapezoid([0.0, 1.0, 2.0], [1.0, 2.0, 3.0]), 1e-12);
        Assert.Throws<ArgumentException>(() => Quadrature.Trapezoid([0.0, 1.0], [1.0]));

        Assert.Equal(0.0, Quadrature.Simpson([1.0]));
        Assert.Equal(1.5, Quadrature.Simpson([1.0, 2.0], dx: 1.0), 1e-12);
        Assert.Equal(1.9166666666666665, Quadrature.Simpson([0.0, 1.0, 2.0, 3.0], [0.5, 0.5, 1.0, 0.5]), 1e-12); // even count non-uniform
        Assert.Equal(1.8333333333333333, Quadrature.Simpson([0.0, 0.5, 1.0, 2.0], [0.0, 1.0, 1.0, 1.0]), 1e-12);
        Assert.Equal(1.5, Quadrature.Simpson([0.0, 1.0], [1.0, 2.0]), 1e-12);
        Assert.Equal(0.0, Quadrature.Simpson([0.0], [1.0]));
        Assert.Throws<ArgumentException>(() => Quadrature.Simpson([0.0, 1.0], [1.0]));

        // Uniform Simpson for n=2, 4 (even), 5 (odd) and Harmonic OdeSolver (Rk4 + Rk45 forward)
        double[] xs = new double[101];
        double[] ys = new double[101];
        for (int i = 0; i < 101; i++) { xs[i] = i * Math.PI / 100.0; ys[i] = Math.Sin(xs[i]); }
        Assert.Equal(2.0, Quadrature.Trapezoid(ys, Math.PI / 100.0), 1e-3);
        Assert.Equal(2.0, Quadrature.Simpson(ys, Math.PI / 100.0), 1e-7);
        Assert.Equal(13.0 / 6.0, Quadrature.Simpson([0.0, 1.0, 1.0, 0.0], dx: 1.0), 1e-12);

        static void Harmonic(double t, ReadOnlySpan<double> y, Span<double> dy) { dy[0] = y[1]; dy[1] = -y[0]; }
        var rk4 = OdeSolver.Rk4(Harmonic, 0.0, 2.0 * Math.PI, [1.0, 0.0], steps: 200);
        Assert.Equal(1.0, rk4.Y[^1][0], 1e-6);
        var rk45 = OdeSolver.Rk45(Harmonic, 0.0, 2.0 * Math.PI, [1.0, 0.0], relTol: 1e-9, absTol: 1e-11, denseOutput: true);
        Assert.True(rk45.Success);
        Assert.Equal(1, rk45.DenseOutput!.Dimension - 1);
        Assert.Equal(0.5, rk45.DenseOutput.Evaluate(Math.PI / 3.0)[0], 1e-7);

        // Sharp pulse forcing RK45 step rejection & shrink
        var pulse = OdeSolver.Rk45(
            static (t, y, dy) => dy[0] = -200.0 * (t - 0.5) * Math.Exp(-100.0 * (t - 0.5) * (t - 0.5)),
            0.0, 1.0, [Math.Exp(-25.0)], relTol: 1e-7, absTol: 1e-9, maxStep: 0.25);
        Assert.True(pulse.Success);
        Assert.Equal(Math.Exp(-25.0), pulse.Y[^1][0], 1e-5);

        // Adaptive quadrature: a == b, a > b, maxSubdivisions non-conv, invalid guards
        Assert.Equal(0.0, Quadrature.IntegrateAdaptive(Math.Sin, 1.0, 1.0).Value);
        Assert.Equal(-2.0, Quadrature.IntegrateAdaptive(Math.Sin, Math.PI, 0.0).Value, 1e-10);
        Assert.False(Quadrature.IntegrateAdaptive(x => Math.Sin(50.0 * x), 0.0, 10.0, absTol: 1e-14, relTol: 1e-14, maxSubdivisions: 2).Converged);
        Assert.Throws<ArgumentOutOfRangeException>(() => Quadrature.IntegrateAdaptive(Math.Sin, 0.0, 1.0, absTol: 0.0));
        Assert.Throws<ArgumentOutOfRangeException>(() => Quadrature.IntegrateAdaptive(Math.Sin, 0.0, 1.0, maxSubdivisions: 0));

        // ODE edge cases: t0 == tEnd, backward integration + dense output span overload
        static void Decay(double t, ReadOnlySpan<double> y, Span<double> dy) => dy[0] = -y[0];
        var sameT = OdeSolver.Rk45(Decay, 1.0, 1.0, [2.0]);
        Assert.True(sameT.Success && sameT.StepCount == 0);

        var backward = OdeSolver.Rk45(Decay, 1.0, 0.0, [Math.Exp(-1.0)], relTol: 1e-8, absTol: 1e-10, denseOutput: true);
        Assert.True(backward.Success);
        Assert.Equal(1.0, backward.Y[^1][0], 1e-7);
        Span<double> outBuf = stackalloc double[1];
        backward.DenseOutput!.Evaluate(0.5, outBuf);
        Assert.Equal(Math.Exp(-0.5), outBuf[0], 1e-6);
        backward.DenseOutput.Evaluate(2.0, outBuf); // clamped to t0=1.0
        backward.DenseOutput.Evaluate(-1.0, outBuf); // clamped to tEnd=0.0

        Assert.False(OdeSolver.Rk45(Decay, 0.0, 10.0, [1.0], maxSteps: 1).Success);
        // Step-size collapse to minStepFactor on NaN discontinuity
        var nanOde = OdeSolver.Rk45(static (t, y, dy) => dy[0] = t > 0.05 ? double.NaN : 1.0, 0.0, 1.0, [1.0], denseOutput: true);
        Assert.False(nanOde.Success);
        Assert.Throws<ArgumentOutOfRangeException>(() => OdeSolver.Rk4(Decay, 0.0, 1.0, [1.0], steps: 0));
        Assert.Throws<ArgumentException>(() => OdeSolver.Rk4(Decay, 0.0, 1.0, ReadOnlySpan<double>.Empty, steps: 5));
        Assert.Throws<ArgumentOutOfRangeException>(() => OdeSolver.Rk45(Decay, 0.0, 1.0, [1.0], relTol: 0.0));
        Assert.Throws<ArgumentException>(() => OdeSolver.Rk45(Decay, 0.0, 1.0, ReadOnlySpan<double>.Empty));
    }

    [Fact]
    public void Interpolators_Cover2And3PointsExtrapolationDerivativesAndGuards()
    {
        // n == 2 across all 4 interpolators
        double[] x2 = [0.0, 2.0];
        double[] y2 = [1.0, 5.0];
        var lin2 = new LinearInterpolator(x2, y2, clampEndpoints: true);
        Assert.Equal(1.0, lin2.Evaluate(-1.0));
        Assert.Equal(5.0, lin2.Evaluate(3.0));
        Assert.Equal(0.0, lin2.Derivative(-1.0));
        Assert.Equal(2.0, lin2.Derivative(1.0));

        var cs2 = new CubicSplineInterpolator(x2, y2);
        var pchip2 = new PchipInterpolator(x2, y2);
        var akima2 = new AkimaInterpolator(x2, y2);
        double[] q = [-1.0, 1.0, 3.0];
        double[] outBuf = new double[3];
        lin2.Evaluate(q, outBuf);
        cs2.Evaluate(q, outBuf); Assert.Equal(3.0, outBuf[1], 1e-12);
        pchip2.Evaluate(q, outBuf); Assert.Equal(3.0, outBuf[1], 1e-12);
        akima2.Evaluate(q, outBuf); Assert.Equal(3.0, outBuf[1], 1e-12);
        Assert.Equal(2.0, cs2.Derivative(1.0), 1e-12);
        Assert.Equal(2.0, pchip2.Derivative(1.0), 1e-12);
        Assert.Equal(2.0, akima2.Derivative(1.0), 1e-12);

        // n == 3 NotAKnot quadratic reproduction + n == 6 Natural/NotAKnot/Pchip/Akima
        double[] x3 = [0.0, 1.0, 2.0];
        double[] y3 = [0.0, 1.0, 4.0];
        var cs3 = new CubicSplineInterpolator(x3, y3, SplineBoundaryCondition.NotAKnot);
        Assert.Equal(2.25, cs3.Evaluate(1.5), 1e-12);

        double[] xc = [0.0, 0.5, 1.5, 3.0, 4.5, 6.0];
        double[] yc = new double[xc.Length];
        for (int i = 0; i < xc.Length; i++) yc[i] = 2.0 * xc[i] * xc[i] * xc[i] - 3.0 * xc[i] * xc[i] + xc[i] - 5.0;
        var csNat = new CubicSplineInterpolator(xc, yc, SplineBoundaryCondition.Natural);
        var csNot = new CubicSplineInterpolator(xc, yc, SplineBoundaryCondition.NotAKnot);
        Assert.Equal(yc[2], csNat.Evaluate(xc[2]), 1e-12);
        Assert.Equal(24.0 - 12.0 + 1.0, csNot.Derivative(2.0), 1e-11);
        var akima6 = new AkimaInterpolator(xc, yc);
        Assert.Equal(yc[3], akima6.Evaluate(xc[3]), 1e-12);
        Assert.True(double.IsFinite(akima6.Derivative(2.5)));

        double[] sx = [0, 1, 2, 3, 4, 5];
        double[] sy = [0, 0, 0, 1, 1, 1];
        var pchip = new PchipInterpolator(sx, sy);
        for (double pt = 0.0; pt <= 5.0; pt += 0.25) Assert.InRange(pchip.Evaluate(pt), -1e-12, 1.0 + 1e-12);
        Assert.True(double.IsFinite(pchip.Derivative(2.5)));
        var pchipDesc = new PchipInterpolator([0, 1, 2, 3], [5.0, 4.0, 4.1, 1.0]);
        Assert.True(double.IsFinite(pchipDesc.Evaluate(1.5)));

        double[] xFlat = [0, 1, 2, 3, 4];
        double[] yFlat = [1, 1, 1, 1, 1];
        var akimaFlat = new AkimaInterpolator(xFlat, yFlat);
        Assert.Equal(1.0, akimaFlat.Evaluate(2.5), 1e-12);

        // Node validation errors
        Assert.Throws<ArgumentException>(() => new LinearInterpolator([0.0, 1.0], [1.0]));
        Assert.Throws<ArgumentException>(() => new LinearInterpolator([0.0], [1.0]));
        Assert.Throws<ArgumentException>(() => new LinearInterpolator([1.0, 1.0], [0.0, 1.0]));
    }

    [Fact]
    public void SparseMatrices_And_IterativeSolvers_CoverDenseTransposePrecondOffAndGuards()
    {
        double[] dense =
        [
            4.0, -1.0, 0.0,
            -1.0, 4.0, -1.0,
            0.0, -1.0, 4.0
        ];
        CsrMatrix csr = CsrMatrix.FromDense(dense, 3, 3);
        CscMatrix csc = CscMatrix.FromTriplets(3, 3, [0, 1, 2], [0, 1, 2], [2.0, 2.0, 2.0]);
        Assert.Equal(3, csc.NonZeroCount);
        CsrMatrix cscBack = csr.ToCsc().ToCsr();
        Assert.Equal(csr.NonZeroCount, cscBack.NonZeroCount);

        // Non-symmetric BiCGSTAB with Jacobi preconditioner
        CsrMatrix nonSym = CsrMatrix.FromTriplets(3, 3, [0, 0, 1, 1, 1, 2, 2], [0, 1, 0, 1, 2, 1, 2], [4.0, -0.5, -1.5, 4.0, -0.5, -1.5, 4.0]);
        double[] nsB = [1.0, 2.0, 3.0];
        var nsRes = IterativeSolvers.BiCgStab(nonSym, nsB, tolerance: 1e-12);
        Assert.True(nsRes.Converged);

        // Duplicate triplet summing
        CsrMatrix dup = CsrMatrix.FromTriplets(2, 2, [0, 0, 1], [0, 0, 1], [1.5, 2.5, 3.0]);
        Assert.Equal(2, dup.NonZeroCount);
        Assert.Equal(4.0, dup.Values[0], 1e-12);

        double[] x = [1.0, 2.0, 3.0];
        double[] yt = new double[3];
        csr.MultiplyTranspose(x, yt);
        Assert.Equal(2.0, yt[0], 1e-12);
        Assert.Equal(4.0, yt[1], 1e-12);
        Assert.Equal(10.0, yt[2], 1e-12);

        double[] b = new double[3];
        csr.Multiply(x, b);

        // CG & BiCGSTAB with Jacobi OFF, already-converged initial guess, and maxIter=1
        var cgNoJac = IterativeSolvers.ConjugateGradient(csr, b, useJacobiPreconditioner: false);
        Assert.True(cgNoJac.Converged);
        var bicgNoJac = IterativeSolvers.BiCgStab(csr, b, useJacobiPreconditioner: false);
        Assert.True(bicgNoJac.Converged);

        double[] xReady = (double[])x.Clone();
        Assert.Equal(0, IterativeSolvers.ConjugateGradient(csr, b, xReady).Iterations);
        Assert.Equal(0, IterativeSolvers.BiCgStab(csr, b, xReady).Iterations);

        // Empty 0x0 matrix + CG/BiCGSTAB failure paths
        CsrMatrix empty = CsrMatrix.FromDense([], 0, 0);
        empty.Multiply(ReadOnlySpan<double>.Empty, Span<double>.Empty);
        Assert.True(IterativeSolvers.ConjugateGradient(empty, ReadOnlySpan<double>.Empty, Span<double>.Empty).Converged);
        Assert.True(IterativeSolvers.BiCgStab(empty, ReadOnlySpan<double>.Empty, Span<double>.Empty).Converged);

        CsrMatrix indef = CsrMatrix.FromDense([-2.0, 0.0, 0.0, -2.0], 2, 2);
        Assert.False(IterativeSolvers.ConjugateGradient(indef, [1.0, 1.0]).Converged);
        CsrMatrix zeroMat = CsrMatrix.FromDense([0.0, 0.0, 0.0, 0.0], 2, 2);
        Assert.False(IterativeSolvers.BiCgStab(zeroMat, [1.0, 1.0]).Converged);
        Assert.False(IterativeSolvers.BiCgStab(csr, [1.0, 2.0, 3.0], maxIterations: 1, tolerance: 1e-15).Converged);

        // Validation guards
        Assert.Throws<ArgumentException>(() => CsrMatrix.FromDense(dense, 3, 2));
        Assert.Throws<ArgumentOutOfRangeException>(() => CsrMatrix.FromTriplets(2, 2, [2], [0], [1.0]));
        Assert.Throws<ArgumentException>(() => csr.Multiply(new double[2], new double[3]));
        Assert.Throws<ArgumentException>(() => csr.Multiply(new double[3], new double[2]));
        Assert.Throws<ArgumentException>(() => csr.MultiplyTranspose(new double[2], new double[3]));
        Assert.Throws<ArgumentException>(() => csr.MultiplyTranspose(new double[3], new double[2]));
        Assert.Throws<ArgumentException>(() => csr.ExtractDiagonal(new double[2]));
        Assert.Throws<ArgumentException>(() => csc.Multiply(new double[2], new double[3]));
        Assert.Throws<ArgumentException>(() => csc.Multiply(new double[3], new double[2]));

        CsrMatrix rect = CsrMatrix.FromDense([1.0, 2.0], 1, 2);
        Assert.Throws<ArgumentException>(() => IterativeSolvers.ConjugateGradient(rect, [1.0]));
        Assert.Throws<ArgumentException>(() => IterativeSolvers.BiCgStab(rect, [1.0]));

        // Constructor validation for CsrMatrix and CscMatrix
        Assert.Throws<ArgumentOutOfRangeException>(() => new CsrMatrix(-1, 1, [], [], [0]));
        Assert.Throws<ArgumentException>(() => new CsrMatrix(1, 1, [1.0], [], [0, 1]));
        Assert.Throws<ArgumentException>(() => new CsrMatrix(1, 1, [1.0], [0], [0]));
        Assert.Throws<ArgumentException>(() => new CsrMatrix(1, 1, [1.0], [0], [1, 1]));
        Assert.Throws<ArgumentException>(() => new CsrMatrix(2, 2, [1.0], [0], [0, 2, 1]));
        Assert.Throws<ArgumentOutOfRangeException>(() => new CsrMatrix(1, 1, [1.0], [2], [0, 1]));

        Assert.Throws<ArgumentOutOfRangeException>(() => new CscMatrix(-1, 1, [], [], [0]));
        Assert.Throws<ArgumentException>(() => new CscMatrix(1, 1, [1.0], [], [0, 1]));
        Assert.Throws<ArgumentException>(() => new CscMatrix(1, 1, [1.0], [0], [0]));
        Assert.Throws<ArgumentException>(() => new CscMatrix(1, 1, [1.0], [0], [1, 1]));
        Assert.Throws<ArgumentException>(() => new CscMatrix(2, 2, [1.0], [0], [0, 2, 1]));
        Assert.Throws<ArgumentOutOfRangeException>(() => new CscMatrix(1, 1, [1.0], [2], [0, 1]));
    }

    [Fact]
    public void SparseAndInterpolateHotPaths_AllocateZeroBytesInSteadyState()
    {
        const int n = 256;
        int[] rIdx = new int[n * 3 - 2];
        int[] cIdx = new int[n * 3 - 2];
        double[] vals = new double[n * 3 - 2];
        int p = 0;
        for (int i = 0; i < n; i++)
        {
            rIdx[p] = i; cIdx[p] = i; vals[p] = 4.0; p++;
            if (i > 0) { rIdx[p] = i; cIdx[p] = i - 1; vals[p] = -1.0; p++; }
            if (i < n - 1) { rIdx[p] = i; cIdx[p] = i + 1; vals[p] = -1.0; p++; }
        }

        CsrMatrix csr = CsrMatrix.FromTriplets(n, n, rIdx, cIdx, vals);
        CscMatrix csc = csr.ToCsc();
        double[] x = new double[n];
        double[] y = new double[n];
        double[] b = new double[n];
        for (int i = 0; i < n; i++) { x[i] = 1.0; b[i] = 2.0; }

        double[] sx = [0.0, 1.0, 2.0, 3.0, 4.0];
        double[] sy = [0.0, 1.0, 4.0, 9.0, 16.0];
        var spline = new CubicSplineInterpolator(sx, sy);
        double[] qx = [0.5, 1.5, 2.5, 3.5];
        double[] qy = new double[4];

        csr.Multiply(x, y);
        csc.Multiply(x, y);
        Array.Clear(x);
        _ = IterativeSolvers.ConjugateGradient(csr, b, x, tolerance: 1e-10);
        spline.Evaluate(qx, qy);

        long before = GC.GetAllocatedBytesForCurrentThread();
        csr.Multiply(x, y);
        csc.Multiply(x, y);
        Array.Clear(x);
        var status = IterativeSolvers.ConjugateGradient(csr, b, x, tolerance: 1e-10);
        spline.Evaluate(qx, qy);
        long after = GC.GetAllocatedBytesForCurrentThread();

        Assert.True(status.Converged);
        Assert.Equal(0L, after - before);
    }
}
