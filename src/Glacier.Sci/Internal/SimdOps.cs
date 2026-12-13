using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace Glacier.Sci.Internal;

internal static class SimdOps
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static double Sum(ReadOnlySpan<double> data)
    {
        int len = data.Length;
        if (len == 0)
        {
            return 0.0;
        }

        ref double ptr = ref MemoryMarshal.GetReference(data);
        int i = 0;
        double sum = 0.0;

        if (Vector512.IsHardwareAccelerated && len >= Vector512<double>.Count)
        {
            Vector512<double> acc = Vector512<double>.Zero;
            int limit = len - Vector512<double>.Count;
            for (; i <= limit; i += Vector512<double>.Count)
            {
                acc += Vector512.LoadUnsafe(ref ptr, (nuint)i);
            }
            sum = Vector512.Sum(acc);
        }
        else if (Vector256.IsHardwareAccelerated && len >= Vector256<double>.Count)
        {
            Vector256<double> acc = Vector256<double>.Zero;
            int limit = len - Vector256<double>.Count;
            for (; i <= limit; i += Vector256<double>.Count)
            {
                acc += Vector256.LoadUnsafe(ref ptr, (nuint)i);
            }
            sum = Vector256.Sum(acc);
        }
        else if (Vector128.IsHardwareAccelerated && len >= Vector128<double>.Count)
        {
            Vector128<double> acc = Vector128<double>.Zero;
            int limit = len - Vector128<double>.Count;
            for (; i <= limit; i += Vector128<double>.Count)
            {
                acc += Vector128.LoadUnsafe(ref ptr, (nuint)i);
            }
            sum = Vector128.Sum(acc);
        }

        for (; i < len; i++)
        {
            sum += Unsafe.Add(ref ptr, i);
        }

        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static double SumSquaredDiff(ReadOnlySpan<double> data, double mean)
    {
        int len = data.Length;
        if (len == 0)
        {
            return 0.0;
        }

        ref double ptr = ref MemoryMarshal.GetReference(data);
        int i = 0;
        double sum = 0.0;

        if (Vector512.IsHardwareAccelerated && len >= Vector512<double>.Count)
        {
            Vector512<double> vMean = Vector512.Create(mean);
            Vector512<double> acc = Vector512<double>.Zero;
            int limit = len - Vector512<double>.Count;
            for (; i <= limit; i += Vector512<double>.Count)
            {
                Vector512<double> d = Vector512.LoadUnsafe(ref ptr, (nuint)i) - vMean;
                acc += d * d;
            }
            sum = Vector512.Sum(acc);
        }
        else if (Vector256.IsHardwareAccelerated && len >= Vector256<double>.Count)
        {
            Vector256<double> vMean = Vector256.Create(mean);
            Vector256<double> acc = Vector256<double>.Zero;
            int limit = len - Vector256<double>.Count;
            for (; i <= limit; i += Vector256<double>.Count)
            {
                Vector256<double> d = Vector256.LoadUnsafe(ref ptr, (nuint)i) - vMean;
                acc += d * d;
            }
            sum = Vector256.Sum(acc);
        }
        else if (Vector128.IsHardwareAccelerated && len >= Vector128<double>.Count)
        {
            Vector128<double> vMean = Vector128.Create(mean);
            Vector128<double> acc = Vector128<double>.Zero;
            int limit = len - Vector128<double>.Count;
            for (; i <= limit; i += Vector128<double>.Count)
            {
                Vector128<double> d = Vector128.LoadUnsafe(ref ptr, (nuint)i) - vMean;
                acc += d * d;
            }
            sum = Vector128.Sum(acc);
        }

        for (; i < len; i++)
        {
            double d = Unsafe.Add(ref ptr, i) - mean;
            sum += d * d;
        }

        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void CentralMoments234(ReadOnlySpan<double> data, double mean, out double m2, out double m3, out double m4)
    {
        int len = data.Length;
        m2 = 0.0;
        m3 = 0.0;
        m4 = 0.0;
        if (len == 0)
        {
            return;
        }

        ref double ptr = ref MemoryMarshal.GetReference(data);
        int i = 0;

        if (Vector512.IsHardwareAccelerated && len >= Vector512<double>.Count)
        {
            Vector512<double> vMean = Vector512.Create(mean);
            Vector512<double> acc2 = Vector512<double>.Zero;
            Vector512<double> acc3 = Vector512<double>.Zero;
            Vector512<double> acc4 = Vector512<double>.Zero;
            int limit = len - Vector512<double>.Count;
            for (; i <= limit; i += Vector512<double>.Count)
            {
                Vector512<double> d = Vector512.LoadUnsafe(ref ptr, (nuint)i) - vMean;
                Vector512<double> d2 = d * d;
                acc2 += d2;
                acc3 += d2 * d;
                acc4 += d2 * d2;
            }
            m2 = Vector512.Sum(acc2);
            m3 = Vector512.Sum(acc3);
            m4 = Vector512.Sum(acc4);
        }
        else if (Vector256.IsHardwareAccelerated && len >= Vector256<double>.Count)
        {
            Vector256<double> vMean = Vector256.Create(mean);
            Vector256<double> acc2 = Vector256<double>.Zero;
            Vector256<double> acc3 = Vector256<double>.Zero;
            Vector256<double> acc4 = Vector256<double>.Zero;
            int limit = len - Vector256<double>.Count;
            for (; i <= limit; i += Vector256<double>.Count)
            {
                Vector256<double> d = Vector256.LoadUnsafe(ref ptr, (nuint)i) - vMean;
                Vector256<double> d2 = d * d;
                acc2 += d2;
                acc3 += d2 * d;
                acc4 += d2 * d2;
            }
            m2 = Vector256.Sum(acc2);
            m3 = Vector256.Sum(acc3);
            m4 = Vector256.Sum(acc4);
        }
        else if (Vector128.IsHardwareAccelerated && len >= Vector128<double>.Count)
        {
            Vector128<double> vMean = Vector128.Create(mean);
            Vector128<double> acc2 = Vector128<double>.Zero;
            Vector128<double> acc3 = Vector128<double>.Zero;
            Vector128<double> acc4 = Vector128<double>.Zero;
            int limit = len - Vector128<double>.Count;
            for (; i <= limit; i += Vector128<double>.Count)
            {
                Vector128<double> d = Vector128.LoadUnsafe(ref ptr, (nuint)i) - vMean;
                Vector128<double> d2 = d * d;
                acc2 += d2;
                acc3 += d2 * d;
                acc4 += d2 * d2;
            }
            m2 = Vector128.Sum(acc2);
            m3 = Vector128.Sum(acc3);
            m4 = Vector128.Sum(acc4);
        }

        for (; i < len; i++)
        {
            double d = Unsafe.Add(ref ptr, i) - mean;
            double d2 = d * d;
            m2 += d2;
            m3 += d2 * d;
            m4 += d2 * d2;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static double DotProduct(ReadOnlySpan<double> a, ReadOnlySpan<double> b)
    {
        int len = Math.Min(a.Length, b.Length);
        if (len == 0)
        {
            return 0.0;
        }

        ref double pa = ref MemoryMarshal.GetReference(a);
        ref double pb = ref MemoryMarshal.GetReference(b);
        int i = 0;
        double sum = 0.0;

        if (Vector512.IsHardwareAccelerated && len >= Vector512<double>.Count)
        {
            Vector512<double> acc = Vector512<double>.Zero;
            int limit = len - Vector512<double>.Count;
            for (; i <= limit; i += Vector512<double>.Count)
            {
                acc += Vector512.LoadUnsafe(ref pa, (nuint)i) * Vector512.LoadUnsafe(ref pb, (nuint)i);
            }
            sum = Vector512.Sum(acc);
        }
        else if (Vector256.IsHardwareAccelerated && len >= Vector256<double>.Count)
        {
            Vector256<double> acc = Vector256<double>.Zero;
            int limit = len - Vector256<double>.Count;
            for (; i <= limit; i += Vector256<double>.Count)
            {
                acc += Vector256.LoadUnsafe(ref pa, (nuint)i) * Vector256.LoadUnsafe(ref pb, (nuint)i);
            }
            sum = Vector256.Sum(acc);
        }
        else if (Vector128.IsHardwareAccelerated && len >= Vector128<double>.Count)
        {
            Vector128<double> acc = Vector128<double>.Zero;
            int limit = len - Vector128<double>.Count;
            for (; i <= limit; i += Vector128<double>.Count)
            {
                acc += Vector128.LoadUnsafe(ref pa, (nuint)i) * Vector128.LoadUnsafe(ref pb, (nuint)i);
            }
            sum = Vector128.Sum(acc);
        }

        for (; i < len; i++)
        {
            sum += Unsafe.Add(ref pa, i) * Unsafe.Add(ref pb, i);
        }

        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static double CenteredDotProduct(ReadOnlySpan<double> x, double meanX, ReadOnlySpan<double> y, double meanY)
    {
        int len = Math.Min(x.Length, y.Length);
        if (len == 0)
        {
            return 0.0;
        }

        ref double px = ref MemoryMarshal.GetReference(x);
        ref double py = ref MemoryMarshal.GetReference(y);
        int i = 0;
        double sum = 0.0;

        if (Vector512.IsHardwareAccelerated && len >= Vector512<double>.Count)
        {
            Vector512<double> mx = Vector512.Create(meanX);
            Vector512<double> my = Vector512.Create(meanY);
            Vector512<double> acc = Vector512<double>.Zero;
            int limit = len - Vector512<double>.Count;
            for (; i <= limit; i += Vector512<double>.Count)
            {
                acc += (Vector512.LoadUnsafe(ref px, (nuint)i) - mx) * (Vector512.LoadUnsafe(ref py, (nuint)i) - my);
            }
            sum = Vector512.Sum(acc);
        }
        else if (Vector256.IsHardwareAccelerated && len >= Vector256<double>.Count)
        {
            Vector256<double> mx = Vector256.Create(meanX);
            Vector256<double> my = Vector256.Create(meanY);
            Vector256<double> acc = Vector256<double>.Zero;
            int limit = len - Vector256<double>.Count;
            for (; i <= limit; i += Vector256<double>.Count)
            {
                acc += (Vector256.LoadUnsafe(ref px, (nuint)i) - mx) * (Vector256.LoadUnsafe(ref py, (nuint)i) - my);
            }
            sum = Vector256.Sum(acc);
        }
        else if (Vector128.IsHardwareAccelerated && len >= Vector128<double>.Count)
        {
            Vector128<double> mx = Vector128.Create(meanX);
            Vector128<double> my = Vector128.Create(meanY);
            Vector128<double> acc = Vector128<double>.Zero;
            int limit = len - Vector128<double>.Count;
            for (; i <= limit; i += Vector128<double>.Count)
            {
                acc += (Vector128.LoadUnsafe(ref px, (nuint)i) - mx) * (Vector128.LoadUnsafe(ref py, (nuint)i) - my);
            }
            sum = Vector128.Sum(acc);
        }

        for (; i < len; i++)
        {
            sum += (Unsafe.Add(ref px, i) - meanX) * (Unsafe.Add(ref py, i) - meanY);
        }

        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void Multiply(ReadOnlySpan<double> a, ReadOnlySpan<double> b, Span<double> destination)
    {
        int len = a.Length;
        ref double pa = ref MemoryMarshal.GetReference(a);
        ref double pb = ref MemoryMarshal.GetReference(b);
        ref double pd = ref MemoryMarshal.GetReference(destination);
        int i = 0;

        if (Vector512.IsHardwareAccelerated && len >= Vector512<double>.Count)
        {
            int limit = len - Vector512<double>.Count;
            for (; i <= limit; i += Vector512<double>.Count)
            {
                Vector512<double> prod = Vector512.LoadUnsafe(ref pa, (nuint)i) * Vector512.LoadUnsafe(ref pb, (nuint)i);
                prod.StoreUnsafe(ref pd, (nuint)i);
            }
        }
        else if (Vector256.IsHardwareAccelerated && len >= Vector256<double>.Count)
        {
            int limit = len - Vector256<double>.Count;
            for (; i <= limit; i += Vector256<double>.Count)
            {
                Vector256<double> prod = Vector256.LoadUnsafe(ref pa, (nuint)i) * Vector256.LoadUnsafe(ref pb, (nuint)i);
                prod.StoreUnsafe(ref pd, (nuint)i);
            }
        }
        else if (Vector128.IsHardwareAccelerated && len >= Vector128<double>.Count)
        {
            int limit = len - Vector128<double>.Count;
            for (; i <= limit; i += Vector128<double>.Count)
            {
                Vector128<double> prod = Vector128.LoadUnsafe(ref pa, (nuint)i) * Vector128.LoadUnsafe(ref pb, (nuint)i);
                prod.StoreUnsafe(ref pd, (nuint)i);
            }
        }

        for (; i < len; i++)
        {
            Unsafe.Add(ref pd, i) = Unsafe.Add(ref pa, i) * Unsafe.Add(ref pb, i);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void SubtractAndScale(ReadOnlySpan<double> source, double offset, double scale, Span<double> destination)
    {
        int len = source.Length;
        ref double ps = ref MemoryMarshal.GetReference(source);
        ref double pd = ref MemoryMarshal.GetReference(destination);
        int i = 0;

        if (Vector512.IsHardwareAccelerated && len >= Vector512<double>.Count)
        {
            Vector512<double> vOff = Vector512.Create(offset);
            Vector512<double> vScale = Vector512.Create(scale);
            int limit = len - Vector512<double>.Count;
            for (; i <= limit; i += Vector512<double>.Count)
            {
                Vector512<double> res = (Vector512.LoadUnsafe(ref ps, (nuint)i) - vOff) * vScale;
                res.StoreUnsafe(ref pd, (nuint)i);
            }
        }
        else if (Vector256.IsHardwareAccelerated && len >= Vector256<double>.Count)
        {
            Vector256<double> vOff = Vector256.Create(offset);
            Vector256<double> vScale = Vector256.Create(scale);
            int limit = len - Vector256<double>.Count;
            for (; i <= limit; i += Vector256<double>.Count)
            {
                Vector256<double> res = (Vector256.LoadUnsafe(ref ps, (nuint)i) - vOff) * vScale;
                res.StoreUnsafe(ref pd, (nuint)i);
            }
        }
        else if (Vector128.IsHardwareAccelerated && len >= Vector128<double>.Count)
        {
            Vector128<double> vOff = Vector128.Create(offset);
            Vector128<double> vScale = Vector128.Create(scale);
            int limit = len - Vector128<double>.Count;
            for (; i <= limit; i += Vector128<double>.Count)
            {
                Vector128<double> res = (Vector128.LoadUnsafe(ref ps, (nuint)i) - vOff) * vScale;
                res.StoreUnsafe(ref pd, (nuint)i);
            }
        }

        for (; i < len; i++)
        {
            Unsafe.Add(ref pd, i) = (Unsafe.Add(ref ps, i) - offset) * scale;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void ScaleInPlace(Span<double> data, double scale)
    {
        int len = data.Length;
        ref double p = ref MemoryMarshal.GetReference(data);
        int i = 0;

        if (Vector512.IsHardwareAccelerated && len >= Vector512<double>.Count)
        {
            Vector512<double> vScale = Vector512.Create(scale);
            int limit = len - Vector512<double>.Count;
            for (; i <= limit; i += Vector512<double>.Count)
            {
                (Vector512.LoadUnsafe(ref p, (nuint)i) * vScale).StoreUnsafe(ref p, (nuint)i);
            }
        }
        else if (Vector256.IsHardwareAccelerated && len >= Vector256<double>.Count)
        {
            Vector256<double> vScale = Vector256.Create(scale);
            int limit = len - Vector256<double>.Count;
            for (; i <= limit; i += Vector256<double>.Count)
            {
                (Vector256.LoadUnsafe(ref p, (nuint)i) * vScale).StoreUnsafe(ref p, (nuint)i);
            }
        }
        else if (Vector128.IsHardwareAccelerated && len >= Vector128<double>.Count)
        {
            Vector128<double> vScale = Vector128.Create(scale);
            int limit = len - Vector128<double>.Count;
            for (; i <= limit; i += Vector128<double>.Count)
            {
                (Vector128.LoadUnsafe(ref p, (nuint)i) * vScale).StoreUnsafe(ref p, (nuint)i);
            }
        }

        for (; i < len; i++)
        {
            Unsafe.Add(ref p, i) *= scale;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void MinMax(ReadOnlySpan<double> data, out double min, out double max)
    {
        int len = data.Length;
        if (len == 0)
        {
            throw new ArgumentException("Input span must not be empty.", nameof(data));
        }

        ref double ptr = ref MemoryMarshal.GetReference(data);
        min = ptr;
        max = ptr;
        int i = 1;

        if (Vector512.IsHardwareAccelerated && len >= Vector512<double>.Count)
        {
            Vector512<double> vMin = Vector512.LoadUnsafe(ref ptr, 0);
            Vector512<double> vMax = vMin;
            i = Vector512<double>.Count;
            int limit = len - Vector512<double>.Count;
            for (; i <= limit; i += Vector512<double>.Count)
            {
                Vector512<double> v = Vector512.LoadUnsafe(ref ptr, (nuint)i);
                vMin = Vector512.Min(vMin, v);
                vMax = Vector512.Max(vMax, v);
            }
            for (int lane = 0; lane < Vector512<double>.Count; lane++)
            {
                double lv = vMin.GetElement(lane);
                double hv = vMax.GetElement(lane);
                if (lv < min || double.IsNaN(lv)) min = lv;
                if (hv > max || double.IsNaN(hv)) max = hv;
            }
        }
        else if (Vector256.IsHardwareAccelerated && len >= Vector256<double>.Count)
        {
            Vector256<double> vMin = Vector256.LoadUnsafe(ref ptr, 0);
            Vector256<double> vMax = vMin;
            i = Vector256<double>.Count;
            int limit = len - Vector256<double>.Count;
            for (; i <= limit; i += Vector256<double>.Count)
            {
                Vector256<double> v = Vector256.LoadUnsafe(ref ptr, (nuint)i);
                vMin = Vector256.Min(vMin, v);
                vMax = Vector256.Max(vMax, v);
            }
            for (int lane = 0; lane < Vector256<double>.Count; lane++)
            {
                double lv = vMin.GetElement(lane);
                double hv = vMax.GetElement(lane);
                if (lv < min || double.IsNaN(lv)) min = lv;
                if (hv > max || double.IsNaN(hv)) max = hv;
            }
        }
        else if (Vector128.IsHardwareAccelerated && len >= Vector128<double>.Count)
        {
            Vector128<double> vMin = Vector128.LoadUnsafe(ref ptr, 0);
            Vector128<double> vMax = vMin;
            i = Vector128<double>.Count;
            int limit = len - Vector128<double>.Count;
            for (; i <= limit; i += Vector128<double>.Count)
            {
                Vector128<double> v = Vector128.LoadUnsafe(ref ptr, (nuint)i);
                vMin = Vector128.Min(vMin, v);
                vMax = Vector128.Max(vMax, v);
            }
            for (int lane = 0; lane < Vector128<double>.Count; lane++)
            {
                double lv = vMin.GetElement(lane);
                double hv = vMax.GetElement(lane);
                if (lv < min || double.IsNaN(lv)) min = lv;
                if (hv > max || double.IsNaN(hv)) max = hv;
            }
        }

        for (; i < len; i++)
        {
            double v = Unsafe.Add(ref ptr, i);
            if (v < min || double.IsNaN(v)) min = v;
            if (v > max || double.IsNaN(v)) max = v;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void Axpy(double alpha, ReadOnlySpan<double> x, Span<double> y)
    {
        int len = Math.Min(x.Length, y.Length);
        ref double px = ref MemoryMarshal.GetReference(x);
        ref double py = ref MemoryMarshal.GetReference(y);
        int i = 0;

        if (Vector512.IsHardwareAccelerated && len >= Vector512<double>.Count)
        {
            Vector512<double> va = Vector512.Create(alpha);
            int limit = len - Vector512<double>.Count;
            for (; i <= limit; i += Vector512<double>.Count)
            {
                Vector512<double> res = Vector512.LoadUnsafe(ref py, (nuint)i) + va * Vector512.LoadUnsafe(ref px, (nuint)i);
                res.StoreUnsafe(ref py, (nuint)i);
            }
        }
        else if (Vector256.IsHardwareAccelerated && len >= Vector256<double>.Count)
        {
            Vector256<double> va = Vector256.Create(alpha);
            int limit = len - Vector256<double>.Count;
            for (; i <= limit; i += Vector256<double>.Count)
            {
                Vector256<double> res = Vector256.LoadUnsafe(ref py, (nuint)i) + va * Vector256.LoadUnsafe(ref px, (nuint)i);
                res.StoreUnsafe(ref py, (nuint)i);
            }
        }
        else if (Vector128.IsHardwareAccelerated && len >= Vector128<double>.Count)
        {
            Vector128<double> va = Vector128.Create(alpha);
            int limit = len - Vector128<double>.Count;
            for (; i <= limit; i += Vector128<double>.Count)
            {
                Vector128<double> res = Vector128.LoadUnsafe(ref py, (nuint)i) + va * Vector128.LoadUnsafe(ref px, (nuint)i);
                res.StoreUnsafe(ref py, (nuint)i);
            }
        }

        for (; i < len; i++)
        {
            Unsafe.Add(ref py, i) += alpha * Unsafe.Add(ref px, i);
        }
    }
}
