using System.Buffers;

namespace Glacier.Sci.Integrate;

/// <summary>
/// Computes the acceleration (force per unit mass, or -grad V(q)) for a separable Hamiltonian system
/// H(q, p) = T(p) + V(q) where dq/dt = M^-1 p and dp/dt = acceleration(t, q).
/// </summary>
public delegate void AccelerationDelegate(double t, ReadOnlySpan<double> q, Span<double> acceleration);

/// <summary>
/// Solution trajectory from a symplectic Hamiltonian integration.
/// </summary>
public sealed record SymplecticSolution(
    double[] T,
    double[][] Q,
    double[][] P,
    int StepCount,
    int Evaluations,
    bool Success);

/// <summary>
/// Time-reversible, volume-preserving symplectic integrators for separable Hamiltonian systems
/// H(q, p) = sum(p_i^2 / (2 m_i)) + V(q): 2nd-order Velocity Verlet and 4th-order Yoshida triple-jump.
/// </summary>
public static class SymplecticSolver
{
    // Exact 4th-order Yoshida (1990) / Forest-Ruth triple-jump coefficients:
    //   2 * W1^3 + W0^3 = 0,   2 * W1 + W0 = 1
    private static readonly double TwoCbrt = Math.Cbrt(2.0);
    private static readonly double W1 = 1.0 / (2.0 - TwoCbrt);
    private static readonly double W0 = -TwoCbrt / (2.0 - TwoCbrt);

    private static readonly double C1 = 0.5 * W1;
    private static readonly double C2 = 0.5 * (W0 + W1);
    private static readonly double C3 = 0.5 * (W0 + W1);
    private static readonly double C4 = 0.5 * W1;

    private static readonly double D1 = W1;
    private static readonly double D2 = W0;
    private static readonly double D3 = W1;

    /// <summary>
    /// Advances a separable Hamiltonian state (<paramref name="q"/>, <paramref name="p"/>) in-place by one
    /// 2nd-order Velocity Verlet (drift-kick-drift) step of size <paramref name="dt"/>.
    /// Uses <see cref="ArrayPool{T}.Shared"/> for scratch storage (0 B steady-state allocation).
    /// </summary>
    public static void StepVelocityVerlet(
        AccelerationDelegate acceleration,
        double t,
        double dt,
        Span<double> q,
        Span<double> p,
        ReadOnlySpan<double> inverseMass = default)
    {
        ArgumentNullException.ThrowIfNull(acceleration);
        int dim = ValidateStateAndMass(q, p, inverseMass);
        double[] scratch = ArrayPool<double>.Shared.Rent(dim);
        try
        {
            StepVelocityVerletCore(acceleration, t, dt, q, p, inverseMass, scratch.AsSpan(0, dim));
        }
        finally
        {
            ArrayPool<double>.Shared.Return(scratch);
        }
    }

    /// <summary>
    /// Advances a separable Hamiltonian state (<paramref name="q"/>, <paramref name="p"/>) in-place by one
    /// 4th-order Yoshida triple-jump symplectic step of size <paramref name="dt"/>.
    /// Uses <see cref="ArrayPool{T}.Shared"/> for scratch storage (0 B steady-state allocation).
    /// </summary>
    public static void StepYoshida4(
        AccelerationDelegate acceleration,
        double t,
        double dt,
        Span<double> q,
        Span<double> p,
        ReadOnlySpan<double> inverseMass = default)
    {
        ArgumentNullException.ThrowIfNull(acceleration);
        int dim = ValidateStateAndMass(q, p, inverseMass);
        double[] scratch = ArrayPool<double>.Shared.Rent(dim);
        try
        {
            StepYoshida4Core(acceleration, t, dt, q, p, inverseMass, scratch.AsSpan(0, dim));
        }
        finally
        {
            ArrayPool<double>.Shared.Return(scratch);
        }
    }

    /// <summary>
    /// Integrates a separable Hamiltonian system from <paramref name="t0"/> to <paramref name="tEnd"/> using
    /// the 2nd-order symplectic Velocity Verlet scheme (1 force evaluation per step in DKD form).
    /// </summary>
    public static SymplecticSolution VelocityVerlet(
        AccelerationDelegate acceleration,
        double t0,
        double tEnd,
        ReadOnlySpan<double> q0,
        ReadOnlySpan<double> p0,
        int steps,
        ReadOnlySpan<double> inverseMass = default,
        int recordEvery = 1)
    {
        return IntegrateInternal(acceleration, t0, tEnd, q0, p0, steps, inverseMass, recordEvery, useYoshida4: false);
    }

    /// <summary>
    /// Integrates a separable Hamiltonian system from <paramref name="t0"/> to <paramref name="tEnd"/> using
    /// the 4th-order symplectic Yoshida triple-jump scheme (3 force evaluations per step).
    /// </summary>
    public static SymplecticSolution Yoshida4(
        AccelerationDelegate acceleration,
        double t0,
        double tEnd,
        ReadOnlySpan<double> q0,
        ReadOnlySpan<double> p0,
        int steps,
        ReadOnlySpan<double> inverseMass = default,
        int recordEvery = 1)
    {
        return IntegrateInternal(acceleration, t0, tEnd, q0, p0, steps, inverseMass, recordEvery, useYoshida4: true);
    }

    /// <summary>
    /// Computes the maximum relative energy error max_k |H(q_k, p_k) - H(q_0, p_0)| / max(|H(q_0, p_0)|, <paramref name="scaleFloor"/>)
    /// across a recorded <see cref="SymplecticSolution"/>.
    /// </summary>
    public static double MaxRelativeEnergyError(
        SymplecticSolution solution,
        Func<ReadOnlySpan<double>, ReadOnlySpan<double>, double> hamiltonian,
        double scaleFloor = 1e-12)
    {
        ArgumentNullException.ThrowIfNull(solution);
        ArgumentNullException.ThrowIfNull(hamiltonian);
        if (solution.Q.Length == 0 || solution.P.Length != solution.Q.Length)
        {
            throw new ArgumentException("Solution must contain matching non-empty Q and P trajectories.", nameof(solution));
        }
        if (scaleFloor <= 0.0 || !double.IsFinite(scaleFloor))
        {
            throw new ArgumentOutOfRangeException(nameof(scaleFloor), "Scale floor must be finite and positive.");
        }

        double e0 = hamiltonian(solution.Q[0], solution.P[0]);
        double denom = Math.Max(Math.Abs(e0), scaleFloor);
        double maxRel = 0.0;

        for (int k = 1; k < solution.Q.Length; k++)
        {
            double e = hamiltonian(solution.Q[k], solution.P[k]);
            double rel = Math.Abs(e - e0) / denom;
            if (double.IsNaN(rel))
            {
                return double.NaN;
            }
            if (rel > maxRel)
            {
                maxRel = rel;
            }
        }

        return maxRel;
    }

    private static SymplecticSolution IntegrateInternal(
        AccelerationDelegate acceleration,
        double t0,
        double tEnd,
        ReadOnlySpan<double> q0,
        ReadOnlySpan<double> p0,
        int steps,
        ReadOnlySpan<double> inverseMass,
        int recordEvery,
        bool useYoshida4)
    {
        ArgumentNullException.ThrowIfNull(acceleration);
        int dim = ValidateStateAndMass(q0, p0, inverseMass);
        if (!double.IsFinite(t0) || !double.IsFinite(tEnd))
        {
            throw new ArgumentOutOfRangeException(nameof(tEnd), "Integration bounds must be finite.");
        }
        if (steps < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(steps), "Step count must be >= 1.");
        }
        if (recordEvery < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(recordEvery), "Record stride must be >= 1.");
        }

        double dt = (tEnd - t0) / steps;
        int estimatedRecords = (steps / recordEvery) + 2;
        var tList = new List<double>(estimatedRecords) { t0 };
        var qList = new List<double[]>(estimatedRecords) { q0.ToArray() };
        var pList = new List<double[]>(estimatedRecords) { p0.ToArray() };

        double[] scratch = ArrayPool<double>.Shared.Rent(dim * 3);
        try
        {
            Span<double> q = scratch.AsSpan(0, dim);
            Span<double> p = scratch.AsSpan(dim, dim);
            Span<double> a = scratch.AsSpan(dim * 2, dim);
            q0.CopyTo(q);
            p0.CopyTo(p);

            int evalsPerStep = useYoshida4 ? 3 : 1;
            int evals = 0;
            bool success = true;
            double t = t0;

            for (int s = 1; s <= steps; s++)
            {
                if (useYoshida4)
                {
                    StepYoshida4Core(acceleration, t, dt, q, p, inverseMass, a);
                }
                else
                {
                    StepVelocityVerletCore(acceleration, t, dt, q, p, inverseMass, a);
                }
                evals += evalsPerStep;
                t = (s == steps) ? tEnd : t0 + s * dt;

                if (!AllFinite(q) || !AllFinite(p))
                {
                    tList.Add(t);
                    qList.Add(q.ToArray());
                    pList.Add(p.ToArray());
                    success = false;
                    return new SymplecticSolution(tList.ToArray(), qList.ToArray(), pList.ToArray(), s, evals, success);
                }

                if (s % recordEvery == 0 || s == steps)
                {
                    tList.Add(t);
                    qList.Add(q.ToArray());
                    pList.Add(p.ToArray());
                }
            }

            return new SymplecticSolution(tList.ToArray(), qList.ToArray(), pList.ToArray(), steps, evals, success);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(scratch);
        }
    }

    private static void StepVelocityVerletCore(
        AccelerationDelegate acceleration,
        double t,
        double dt,
        Span<double> q,
        Span<double> p,
        ReadOnlySpan<double> inverseMass,
        Span<double> a)
    {
        double halfDt = 0.5 * dt;
        Drift(q, p, inverseMass, halfDt);
        acceleration(t + halfDt, q, a);
        Kick(p, a, dt);
        Drift(q, p, inverseMass, halfDt);
    }

    private static void StepYoshida4Core(
        AccelerationDelegate acceleration,
        double t,
        double dt,
        Span<double> q,
        Span<double> p,
        ReadOnlySpan<double> inverseMass,
        Span<double> a)
    {
        // Symmetric triple-jump composition S2(w1*dt) o S2(w0*dt) o S2(w1*dt)
        Drift(q, p, inverseMass, C1 * dt);
        acceleration(t + C1 * dt, q, a);
        Kick(p, a, D1 * dt);

        Drift(q, p, inverseMass, C2 * dt);
        acceleration(t + 0.5 * dt, q, a);
        Kick(p, a, D2 * dt);

        Drift(q, p, inverseMass, C3 * dt);
        acceleration(t + (1.0 - C1) * dt, q, a);
        Kick(p, a, D3 * dt);

        Drift(q, p, inverseMass, C4 * dt);
    }

    private static void Drift(Span<double> q, ReadOnlySpan<double> p, ReadOnlySpan<double> inverseMass, double step)
    {
        if (inverseMass.IsEmpty)
        {
            for (int i = 0; i < q.Length; i++)
            {
                q[i] += step * p[i];
            }
        }
        else
        {
            for (int i = 0; i < q.Length; i++)
            {
                q[i] += step * p[i] * inverseMass[i];
            }
        }
    }

    private static void Kick(Span<double> p, ReadOnlySpan<double> a, double step)
    {
        for (int i = 0; i < p.Length; i++)
        {
            p[i] += step * a[i];
        }
    }

    private static int ValidateStateAndMass(
        ReadOnlySpan<double> q,
        ReadOnlySpan<double> p,
        ReadOnlySpan<double> inverseMass)
    {
        int dim = q.Length;
        if (dim == 0)
        {
            throw new ArgumentException("Position state must not be empty.", nameof(q));
        }
        if (p.Length != dim)
        {
            throw new ArgumentException("Momentum state length must match position state length.", nameof(p));
        }
        if (!inverseMass.IsEmpty && inverseMass.Length != dim)
        {
            throw new ArgumentException("Inverse mass length must match state dimension.", nameof(inverseMass));
        }
        return dim;
    }

    private static bool AllFinite(ReadOnlySpan<double> values)
    {
        for (int i = 0; i < values.Length; i++)
        {
            if (!double.IsFinite(values[i]))
            {
                return false;
            }
        }
        return true;
    }
}
