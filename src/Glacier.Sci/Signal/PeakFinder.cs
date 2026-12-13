using System.Buffers;

namespace Glacier.Sci.Signal;

/// <summary>
/// Detected local maximum peak with height, prominence, and base indices.
/// </summary>
public readonly record struct PeakResult(int Index, double Height, double Prominence, int LeftBase, int RightBase);

/// <summary>
/// Local maxima detection with height, minimum-distance suppression, and topographic prominence filtering.
/// </summary>
public static class PeakFinder
{
    /// <summary>
    /// Finds local maxima in <paramref name="signal"/> matching optional height, distance, and prominence thresholds.
    /// </summary>
    public static PeakResult[] FindPeaks(
        ReadOnlySpan<double> signal,
        double? minHeight = null,
        int minDistance = 1,
        double? minProminence = null)
    {
        if (signal.Length < 3)
        {
            return [];
        }

        PeakResult[] buffer = ArrayPool<PeakResult>.Shared.Rent(signal.Length / 2 + 1);
        try
        {
            int count = FindPeaks(signal, buffer, minHeight, minDistance, minProminence);
            return buffer.AsSpan(0, count).ToArray();
        }
        finally
        {
            ArrayPool<PeakResult>.Shared.Return(buffer);
        }
    }

    /// <summary>
    /// Finds local maxima into <paramref name="destination"/> and returns the number of peaks written.
    /// </summary>
    public static int FindPeaks(
        ReadOnlySpan<double> signal,
        Span<PeakResult> destination,
        double? minHeight = null,
        int minDistance = 1,
        double? minProminence = null)
    {
        if (minDistance < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(minDistance), "Minimum distance must be >= 1.");
        }

        int n = signal.Length;
        if (n < 3)
        {
            return 0;
        }

        int[] candidateIdx = ArrayPool<int>.Shared.Rent(n / 2 + 1);
        byte[] keep = ArrayPool<byte>.Shared.Rent(n / 2 + 1);
        int candCount = 0;

        try
        {
            // 1. Detect local maxima (handles flat plateaus by choosing midpoint)
            int i = 1;
            while (i < n - 1)
            {
                if (signal[i - 1] < signal[i])
                {
                    int iAhead = i + 1;
                    while (iAhead < n && signal[iAhead] == signal[i])
                    {
                        iAhead++;
                    }

                    if (iAhead < n && signal[iAhead] < signal[i])
                    {
                        int peakIdx = (i + iAhead - 1) / 2;
                        double height = signal[peakIdx];
                        if (!minHeight.HasValue || height >= minHeight.Value)
                        {
                            candidateIdx[candCount] = peakIdx;
                            keep[candCount] = 1;
                            candCount++;
                        }
                        i = iAhead;
                        continue;
                    }
                    i = iAhead;
                }
                else
                {
                    i++;
                }
            }

            if (candCount == 0)
            {
                return 0;
            }

            // 2. Greedy highest-peak-first minimum-distance suppression
            if (minDistance > 1 && candCount > 1)
            {
                int[] order = ArrayPool<int>.Shared.Rent(candCount);
                double[] negHeights = ArrayPool<double>.Shared.Rent(candCount);
                try
                {
                    for (int c = 0; c < candCount; c++)
                    {
                        order[c] = c;
                        negHeights[c] = -signal[candidateIdx[c]];
                    }
                    negHeights.AsSpan(0, candCount).Sort(order.AsSpan(0, candCount));

                    for (int oi = 0; oi < candCount; oi++)
                    {
                        int c = order[oi];
                        if (keep[c] == 0) continue;

                        int pos = candidateIdx[c];
                        // Suppress neighbors within minDistance - 1
                        for (int left = c - 1; left >= 0 && pos - candidateIdx[left] < minDistance; left--)
                        {
                            keep[left] = 0;
                        }
                        for (int right = c + 1; right < candCount && candidateIdx[right] - pos < minDistance; right++)
                        {
                            keep[right] = 0;
                        }
                    }
                }
                finally
                {
                    ArrayPool<int>.Shared.Return(order);
                    ArrayPool<double>.Shared.Return(negHeights);
                }
            }

            // 3. Compute topographic prominence & emit
            int outCount = 0;
            for (int c = 0; c < candCount; c++)
            {
                if (keep[c] == 0) continue;

                int peak = candidateIdx[c];
                double peakVal = signal[peak];

                int leftMinIdx = peak;
                double leftMin = peakVal;
                for (int l = peak - 1; l >= 0; l--)
                {
                    double v = signal[l];
                    if (v > peakVal) break;
                    if (v < leftMin)
                    {
                        leftMin = v;
                        leftMinIdx = l;
                    }
                }

                int rightMinIdx = peak;
                double rightMin = peakVal;
                for (int r = peak + 1; r < n; r++)
                {
                    double v = signal[r];
                    if (v > peakVal) break;
                    if (v < rightMin)
                    {
                        rightMin = v;
                        rightMinIdx = r;
                    }
                }

                double refLevel = Math.Max(leftMin, rightMin);
                double prominence = peakVal - refLevel;

                if (minProminence.HasValue && prominence < minProminence.Value)
                {
                    continue;
                }

                if (outCount >= destination.Length)
                {
                    throw new ArgumentException("Destination span is too small to hold all detected peaks.", nameof(destination));
                }

                destination[outCount++] = new PeakResult(peak, peakVal, prominence, leftMinIdx, rightMinIdx);
            }

            return outCount;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(candidateIdx);
            ArrayPool<byte>.Shared.Return(keep);
        }
    }
}
