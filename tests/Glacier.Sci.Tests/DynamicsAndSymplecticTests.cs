using Glacier.Sci.Dynamics;
using Glacier.Sci.Integrate;
using Xunit;

namespace Glacier.Sci.Tests;

public sealed class DynamicsAndSymplecticTests
{
    private static void HarmonicAccel(double t, ReadOnlySpan<double> q, Span<double> a)
    {
        for (int i = 0; i < q.Length; i++)
        {
            a[i] = -q[i];
        }
    }

    private static double HarmonicEnergy(ReadOnlySpan<double> q, ReadOnlySpan<double> p)
    {
        double e = 0.0;
        for (int i = 0; i < q.Length; i++)
        {
            e += 0.5 * (p[i] * p[i] + q[i] * q[i]);
        }
        return e;
    }

    private static void KeplerAccel(double t, ReadOnlySpan<double> q, Span<double> a)
    {
        double r2 = q[0] * q[0] + q[1] * q[1];
        double invR3 = 1.0 / (r2 * Math.Sqrt(r2));
        a[0] = -q[0] * invR3;
        a[1] = -q[1] * invR3;
    }

    private static double KeplerEnergy(ReadOnlySpan<double> q, ReadOnlySpan<double> p)
    {
        double r = Math.Sqrt(q[0] * q[0] + q[1] * q[1]);
        return 0.5 * (p[0] * p[0] + p[1] * p[1]) - 1.0 / r;
    }

    private static void HenonHeilesAccel(double t, ReadOnlySpan<double> q, Span<double> a)
    {
        double x = q[0];
        double y = q[1];
        a[0] = -x - 2.0 * x * y;
        a[1] = -y - x * x + y * y;
    }

    private static double HenonHeilesEnergy(ReadOnlySpan<double> q, ReadOnlySpan<double> p)
    {
        double x = q[0], y = q[1], px = p[0], py = p[1];
        return 0.5 * (px * px + py * py + x * x + y * y) + x * x * y - (y * y * y) / 3.0;
    }

    [Fact]
    public void Yoshida4_KeplerEccentricOrbit_ConservesEnergyAndAngularMomentumVsRk4()
    {
        // Eccentricity e = 0.6, semi-major axis a = 1, period = 2*pi
        const double e = 0.6;
        double[] q0 = [1.0 - e, 0.0];
        double[] p0 = [0.0, Math.Sqrt((1.0 + e) / (1.0 - e))];
        double l0 = q0[0] * p0[1] - q0[1] * p0[0];

        const double tEnd = 20.0 * 2.0 * Math.PI;
        const int steps = 80000; // dt ~= 0.00157

        var yoshida = SymplecticSolver.Yoshida4(KeplerAccel, 0.0, tEnd, q0, p0, steps, recordEvery: 40);
        Assert.True(yoshida.Success);
        Assert.Equal(steps, yoshida.StepCount);
        Assert.Equal(steps * 3, yoshida.Evaluations);

        double maxRelE = SymplecticSolver.MaxRelativeEnergyError(yoshida, KeplerEnergy);
        Assert.True(maxRelE < 1e-9, $"Yoshida4 Kepler max |dE/E0| expected < 1e-9, got {maxRelE:E3}");

        double maxRelL = 0.0;
        for (int k = 0; k < yoshida.Q.Length; k++)
        {
            double l = yoshida.Q[k][0] * yoshida.P[k][1] - yoshida.Q[k][1] * yoshida.P[k][0];
            double rel = Math.Abs(l - l0) / Math.Abs(l0);
            if (rel > maxRelL) maxRelL = rel;
        }
        Assert.True(maxRelL < 1e-11, $"Symplectic angular momentum drift expected < 1e-11, got {maxRelL:E3}");

        // Compare against fixed-step RK4 with the same evaluation budget (steps*3/4 = 30000 steps)
        // or same step size (much coarser step dt ~= 0.0314 magnifies secular drift cleanly)
        const int coarseSteps = 6000;
        var yCoarse = SymplecticSolver.Yoshida4(KeplerAccel, 0.0, tEnd, q0, p0, coarseSteps, recordEvery: 10);
        var rk4 = OdeSolver.Rk4(
            static (t, y, dy) =>
            {
                double r2 = y[0] * y[0] + y[1] * y[1];
                double invR3 = 1.0 / (r2 * Math.Sqrt(r2));
                dy[0] = y[2];
                dy[1] = y[3];
                dy[2] = -y[0] * invR3;
                dy[3] = -y[1] * invR3;
            },
            0.0, tEnd, [q0[0], q0[1], p0[0], p0[1]], coarseSteps);

        double e0 = KeplerEnergy(q0, p0);
        double[] rkFinal = rk4.Y[^1];
        double rkFinalRelE = Math.Abs(KeplerEnergy(rkFinal.AsSpan(0, 2), rkFinal.AsSpan(2, 2)) - e0) / Math.Abs(e0);
        double yCoarseFinalRelE = Math.Abs(KeplerEnergy(yCoarse.Q[^1], yCoarse.P[^1]) - e0) / Math.Abs(e0);

        Assert.True(yCoarseFinalRelE < rkFinalRelE * 0.05,
            $"Expected Yoshida4 final energy error ({yCoarseFinalRelE:E3}) << RK4 drift ({rkFinalRelE:E3})");
    }

    [Fact]
    public void SymplecticSolvers_VerifyConvergenceOrdersAndTimeReversibility()
    {
        // Use 1D harmonic oscillator so circular-orbit symmetry does not cancel the O(h^2) term in Velocity Verlet
        double[] q0 = [1.0];
        double[] p0 = [0.0];
        const double tEnd = 100.0;

        double vv1 = SymplecticSolver.MaxRelativeEnergyError(
            SymplecticSolver.VelocityVerlet(HarmonicAccel, 0.0, tEnd, q0, p0, 1000), HarmonicEnergy);
        double vv2 = SymplecticSolver.MaxRelativeEnergyError(
            SymplecticSolver.VelocityVerlet(HarmonicAccel, 0.0, tEnd, q0, p0, 2000), HarmonicEnergy);
        double vvRatio = vv1 / vv2;
        Assert.InRange(vvRatio, 3.5, 4.5);

        double y1 = SymplecticSolver.MaxRelativeEnergyError(
            SymplecticSolver.Yoshida4(HarmonicAccel, 0.0, tEnd, q0, p0, 500), HarmonicEnergy);
        double y2 = SymplecticSolver.MaxRelativeEnergyError(
            SymplecticSolver.Yoshida4(HarmonicAccel, 0.0, tEnd, q0, p0, 1000), HarmonicEnergy);
        double yRatio = y1 / y2;
        Assert.InRange(yRatio, 12.0, 20.0);

        // Exact time reversibility on a bound Hénon-Heiles orbit (E < 1/6 escape threshold)
        double[] q = [0.0, 0.1];
        double[] p = [0.4, 0.0];
        const double dt = 0.05;
        const int nSteps = 400;
        for (int i = 0; i < nSteps; i++) SymplecticSolver.StepYoshida4(HenonHeilesAccel, i * dt, dt, q, p);
        for (int i = nSteps - 1; i >= 0; i--) SymplecticSolver.StepYoshida4(HenonHeilesAccel, (i + 1) * dt, -dt, q, p);

        Assert.Equal(0.0, q[0], 1e-11);
        Assert.Equal(0.1, q[1], 1e-11);
        Assert.Equal(0.4, p[0], 1e-11);
        Assert.Equal(0.0, p[1], 1e-11);
    }

    [Fact]
    public void Yoshida4_HenonHeiles_And_NonUnitMass_And_Guards()
    {
        // Hénon-Heiles at E = 1/8
        const double eTarget = 0.125;
        const double y0 = 0.1, py0 = 0.0;
        double px0 = Math.Sqrt(2.0 * (eTarget - 0.5 * y0 * y0 + (y0 * y0 * y0) / 3.0));
        var hh = SymplecticSolver.Yoshida4(HenonHeilesAccel, 0.0, 200.0, [0.0, y0], [px0, py0], 40000, recordEvery: 200);
        Assert.True(hh.Success);
        double hhErr = SymplecticSolver.MaxRelativeEnergyError(hh, HenonHeilesEnergy);
        Assert.True(hhErr < 1e-9, $"Hénon-Heiles max |dE/E0| expected < 1e-9, got {hhErr:E3}");

        // Non-unit mass harmonic oscillator: H = p^2 / (2m) + q^2 / 2
        double[] invMass = [0.5, 2.0]; // m = [2.0, 0.5]
        var weighted = SymplecticSolver.Yoshida4(HarmonicAccel, 0.0, 50.0, [1.0, -0.5], [0.0, 1.0], 10000, invMass);
        Assert.True(weighted.Success);
        double wErr = SymplecticSolver.MaxRelativeEnergyError(
            weighted,
            (q, p) => 0.5 * (p[0] * p[0] * 0.5 + p[1] * p[1] * 2.0 + q[0] * q[0] + q[1] * q[1]));
        Assert.True(wErr < 1e-9, $"Weighted harmonic max |dE/E0| expected < 1e-9, got {wErr:E3}");

        // Diverging acceleration sets Success = false
        var bad = SymplecticSolver.VelocityVerlet(
            (t, q, a) => { a[0] = double.NaN; },
            0.0, 1.0, [1.0], [0.0], 10);
        Assert.False(bad.Success);

        // Input guards
        Assert.Throws<ArgumentException>(() => SymplecticSolver.Yoshida4(HarmonicAccel, 0.0, 1.0, [], [], 10));
        Assert.Throws<ArgumentException>(() => SymplecticSolver.Yoshida4(HarmonicAccel, 0.0, 1.0, [1.0], [1.0, 2.0], 10));
        Assert.Throws<ArgumentException>(() => SymplecticSolver.Yoshida4(HarmonicAccel, 0.0, 1.0, [1.0], [1.0], 10, [1.0, 2.0]));
        Assert.Throws<ArgumentOutOfRangeException>(() => SymplecticSolver.Yoshida4(HarmonicAccel, 0.0, 1.0, [1.0], [1.0], 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => SymplecticSolver.Yoshida4(HarmonicAccel, 0.0, 1.0, [1.0], [1.0], 10, default, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => SymplecticSolver.MaxRelativeEnergyError(hh, HenonHeilesEnergy, 0.0));
    }

    [Fact]
    public void FtleScanner_MatchesExactLinearSaddleRotationAnd3DJacobiEigenvalue()
    {
        // 2D saddle: dx/dt = 1.3 x, dy/dt = -0.7 y
        static void SaddleRhs(double t, ReadOnlySpan<double> y, Span<double> dy)
        {
            dy[0] = 1.3 * y[0];
            dy[1] = -0.7 * y[1];
        }

        double fwd = FtleScanner.ComputePointFromVectorField(SaddleRhs, [0.2, -0.3], 0.0, 2.0, 200);
        Assert.Equal(1.3, fwd, 1e-6);

        double bwd = FtleScanner.ComputePointFromVectorField(SaddleRhs, [0.2, -0.3], 0.0, -2.0, 200);
        Assert.Equal(0.7, bwd, 1e-6);

        // Harmonic oscillator is a pure rotation (isometry) -> FTLE = 0
        static void OscRhs(double t, ReadOnlySpan<double> y, Span<double> dy)
        {
            dy[0] = y[1];
            dy[1] = -y[0];
        }
        double oscFtle = FtleScanner.ComputePointFromVectorField(OscRhs, [1.0, 0.0], 0.0, Math.PI, 200);
        Assert.Equal(0.0, oscFtle, 1e-6);

        // 3D rotated linear flow exercising Jacobi symmetric eigensolver
        const double theta = 0.7;
        double ct = Math.Cos(theta), st = Math.Sin(theta);
        const double l1 = 0.9, l2 = 0.2, l3 = -0.5;
        const double T = 1.5;

        double ftle3d = FtleScanner.ComputePoint((x, y) =>
        {
            // Rotate into eigenbasis, scale by exp(l_i * T), rotate back
            double u0 = ct * x[0] + st * x[1];
            double u1 = -st * x[0] + ct * x[1];
            double u2 = x[2];
            u0 *= Math.Exp(l1 * T);
            u1 *= Math.Exp(l2 * T);
            u2 *= Math.Exp(l3 * T);
            y[0] = ct * u0 - st * u1;
            y[1] = st * u0 + ct * u1;
            y[2] = u2;
        }, [0.1, -0.2, 0.3], T);
        Assert.Equal(l1, ftle3d, 1e-6);

        // Pure 3D contraction returns exact negative FTLE
        double negFtle = FtleScanner.ComputePoint((x, y) =>
        {
            double s = Math.Exp(-0.8 * T);
            y[0] = s * x[0];
            y[1] = s * x[1];
            y[2] = Math.Exp(-1.4 * T) * x[2];
        }, [0.0, 0.0, 0.0], T);
        Assert.Equal(-0.8, negFtle, 1e-6);
    }

    [Fact]
    public void FtleScanner_LogisticLorenzAndPendulumGrid_DistinguishChaosFromStability()
    {
        // Logistic map r = 4.0 -> exact lambda = ln(2) ~= 0.693147
        const int burnIn = 500;
        const int samples = 4000;
        double x = 0.371234;
        for (int i = 0; i < burnIn; i++) x = 4.0 * x * (1.0 - x);
        double[] orbit4 = new double[samples];
        for (int i = 0; i < samples; i++)
        {
            orbit4[i] = x;
            x = 4.0 * x * (1.0 - x);
        }
        double lam4 = FtleScanner.ComputeScalarMapLyapunov(v => 4.0 * (1.0 - 2.0 * v), orbit4);
        Assert.Equal(Math.Log(2.0), lam4, 0.03);

        // Logistic map r = 2.5 -> stable fixed point x* = 0.6, exact lambda = -ln(2)
        double[] orbitStable = Enumerable.Repeat(0.6, 50).ToArray();
        double lamStable = FtleScanner.ComputeScalarMapLyapunov(v => 2.5 * (1.0 - 2.0 * v), orbitStable);
        Assert.Equal(-Math.Log(2.0), lamStable, 1e-10);

        // Lorenz-63 Benettin maximal Lyapunov exponent (literature ~= 0.9056)
        static void LorenzRhs(double t, ReadOnlySpan<double> y, Span<double> dy)
        {
            const double sigma = 10.0, rho = 28.0, beta = 8.0 / 3.0;
            dy[0] = sigma * (y[1] - y[0]);
            dy[1] = y[0] * (rho - y[2]) - y[1];
            dy[2] = y[0] * y[1] - beta * y[2];
        }
        double lorenzLam = FtleScanner.MaximalLyapunovExponent(
            LorenzRhs, [1.0, 1.0, 1.0],
            t0: 0.0, renormalizeInterval: 0.1, rk4StepsPerInterval: 10,
            burnInIntervals: 100, measuredIntervals: 1500, epsilon: 1e-7);
        Assert.InRange(lorenzLam, 0.80, 1.02);

        // Negative control: harmonic oscillator maximal Lyapunov exponent ~= 0
        static void OscRhs(double t, ReadOnlySpan<double> y, Span<double> dy)
        {
            dy[0] = y[1];
            dy[1] = -y[0];
        }
        double oscLam = FtleScanner.MaximalLyapunovExponent(
            OscRhs, [1.0, 0.0],
            renormalizeInterval: 0.2, rk4StepsPerInterval: 10,
            burnInIntervals: 10, measuredIntervals: 200);
        Assert.InRange(oscLam, -0.02, 0.02);

        // Pendulum 2D FTLE scan: hyperbolic separatrix saddle (pi, 0) >> elliptic center (0, 0)
        static void PendulumRhs(double t, ReadOnlySpan<double> y, Span<double> dy)
        {
            dy[0] = y[1];
            dy[1] = -Math.Sin(y[0]);
        }
        var grid = FtleScanner.ScanGrid2DFromVectorField(
            PendulumRhs, 0.0, Math.PI, 5, -0.5, 0.5, 3,
            t0: 0.0, integrationTime: 4.0, rk4Steps: 120);
        double centerFtle = grid[1, 0]; // (theta=0, omega=0)
        double saddleFtle = grid[1, 4]; // (theta=pi, omega=0)
        Assert.True(saddleFtle > centerFtle + 0.5,
            $"Expected pendulum saddle FTLE ({saddleFtle:F3}) >> elliptic center ({centerFtle:F3})");
        var (minV, maxV) = grid.FiniteRange();
        Assert.True(maxV >= saddleFtle && minV <= centerFtle);
        Assert.InRange(grid.FractionAbove(0.5), 0.05, 1.0);

        // Non-finite flow returns NaN cleanly
        double nanFtle = FtleScanner.ComputePoint((inp, outp) => { outp[0] = double.PositiveInfinity; }, [1.0], 1.0);
        Assert.True(double.IsNaN(nanFtle));
        Assert.Throws<ArgumentOutOfRangeException>(() => FtleScanner.ComputePoint((i, o) => { }, [1.0], 0.0));
        Assert.Throws<ArgumentOutOfRangeException>(() => FtleScanner.ComputePoint((i, o) => { }, [1.0], 1.0, -1e-6));
    }

    [Fact]
    public void CriticalSlowingDown_DetectsApproachingBifurcationAndRejectsControls()
    {
        // Deterministic PRNG via Box-Muller for reproducible test
        var rng = new Random(42);
        double NextNormal()
        {
            double u1 = 1.0 - rng.NextDouble();
            double u2 = rng.NextDouble();
            return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
        }

        // 1. AR(1) approaching critical bifurcation: phi ramps 0.1 -> 0.96
        const int n = 800;
        double[] tipping = new double[n];
        for (int i = 1; i < n; i++)
        {
            double phi = 0.1 + 0.86 * (i / (double)(n - 1));
            tipping[i] = phi * tipping[i - 1] + 0.2 * NextNormal();
        }

        var csdWarn = CriticalSlowingDown.Analyze(tipping, windowSize: 120, step: 20, susceptibilityScale: 100.0, alertThreshold: 0.7);
        Assert.True(csdWarn.IsWarning, $"Expected CSD warning; score={csdWarn.TippingPointScore:F3}, ar1Tau={csdWarn.AutocorrelationTrendTau:F3}, varTau={csdWarn.VarianceTrendTau:F3}");
        Assert.True(csdWarn.AutocorrelationTrendTau > 0.6);
        Assert.True(csdWarn.VarianceTrendTau > 0.6);
        Assert.True(csdWarn.AutocorrelationTrendPValue < 0.01);
        Assert.True(csdWarn.VarianceTrendPValue < 0.01);
        Assert.True(csdWarn.FinalAutocorrelation > csdWarn.Windows[0].AutocorrelationLag1 + 0.3);
        Assert.Equal(csdWarn.FinalVariance * 100.0, csdWarn.FinalSusceptibility, 1e-10);
        Assert.True(csdWarn.PeakSusceptibility >= csdWarn.FinalSusceptibility);

        // 2. Negative control: stationary white noise does NOT trigger warning
        double[] white = new double[n];
        for (int i = 0; i < n; i++) white[i] = NextNormal();
        var csdNoise = CriticalSlowingDown.Analyze(white, windowSize: 120, step: 20, alertThreshold: 0.7);
        Assert.False(csdNoise.IsWarning, $"White noise should not trigger CSD warning; score={csdNoise.TippingPointScore:F3}");
        Assert.True(csdNoise.TippingPointScore < 0.5);

        // 3. Linear drift suppression via detrendLinear: true
        double[] driftPlusNoise = new double[400];
        for (int i = 0; i < driftPlusNoise.Length; i++)
        {
            driftPlusNoise[i] = 0.08 * i + 0.2 * NextNormal();
        }
        double rawAr1 = CriticalSlowingDown.Lag1Autocorrelation(driftPlusNoise);
        var detrended = CriticalSlowingDown.Analyze(driftPlusNoise, windowSize: 100, step: 20, detrendLinear: true);
        Assert.True(rawAr1 > 0.95);
        Assert.True(Math.Abs(detrended.FinalAutocorrelation) < 0.35,
            $"Linear detrending should suppress drift-induced AR(1), got {detrended.FinalAutocorrelation:F3}");

        // 4. Exact susceptibility scaling & constant series edge case
        double[] sample = [1.0, -1.0, 1.0, -1.0];
        Assert.Equal(64.0, CriticalSlowingDown.Susceptibility(sample, scaleFactor: 64.0), 1e-12);
        Assert.Equal(0.0, CriticalSlowingDown.Lag1Autocorrelation([5.0, 5.0, 5.0, 5.0]));

        // 5. Guards
        Assert.Throws<ArgumentException>(() => CriticalSlowingDown.Lag1Autocorrelation([1.0]));
        Assert.Throws<ArgumentException>(() => CriticalSlowingDown.Susceptibility([]));
        Assert.Throws<ArgumentOutOfRangeException>(() => CriticalSlowingDown.Susceptibility([1.0, 2.0], 0.0));
        Assert.Throws<ArgumentOutOfRangeException>(() => CriticalSlowingDown.Analyze(white, windowSize: 3));
        Assert.Throws<ArgumentOutOfRangeException>(() => CriticalSlowingDown.Analyze(white, windowSize: 20, step: 0));
        Assert.Throws<ArgumentException>(() => CriticalSlowingDown.Analyze([1.0, 2.0, 3.0, 4.0], windowSize: 4, step: 1));
    }
}
