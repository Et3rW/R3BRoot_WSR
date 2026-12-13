/******************************************************************************
 *   Copyright (C) 2026 GSI Helmholtzzentrum für Schwerionenforschung GmbH    *
 *   Copyright (C) 2026 Members of R3B Collaboration                          *
 *                                                                            *
 *             This software is distributed under the terms of the            *
 *                 GNU General Public Licence (GPL) version 3,                *
 *                    copied verbatim in the file "LICENSE".                  *
 *                                                                            *
 * In applying this license GSI does not waive the privileges and immunities  *
 * granted to it by virtue of its status as an Intergovernmental Organization *
 * or submit itself to any jurisdiction.                                      *
 ******************************************************************************/

// -------------------------------------------------------------------------
// -----                   R3BActafChargeGeneral                       -----
// -----          Created 13/12/26 by S. Wang                          -----
// -------------------------------------------------------------------------

#include "R3BActafChargeGeneral.h"
#include "R3BActafChargeZC2.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace R3BActafChargeGeneral
{
    namespace
    {
        constexpr int kMinSamples = 50;
        constexpr int kRoughBlocks = 40;
        // Tolerance on window edges (fraction of dt): an edge that coincides with a
        // sample must not be decided by floating-point rounding.
        constexpr double kEdge = 1e-6;

        int RoundToEven(double x) { return static_cast<int>(std::nearbyint(x)); }

        int SgWindow(double dt, const Params& p) { return std::max(5, RoundToEven(p.sgWidth / dt) | 1); }

        // Exact median (average of middle two for even size) in O(n).
        double MedianInPlace(std::vector<double>& a)
        {
            const std::size_t n = a.size();
            if (n == 0)
            {
                return 0.;
            }
            const std::size_t mid = n / 2;
            std::nth_element(a.begin(), a.begin() + static_cast<std::ptrdiff_t>(mid), a.end());
            const double upper = a[mid];
            if (n % 2 == 1)
            {
                return upper;
            }
            const double lower = *std::max_element(a.begin(), a.begin() + static_cast<std::ptrdiff_t>(mid));
            return 0.5 * (lower + upper);
        }

        int ArgMax(const std::vector<double>& x, int from = 0, int to = -1)
        {
            if (to < 0)
            {
                to = static_cast<int>(x.size());
            }
            int best = from;
            for (int i = from + 1; i < to; ++i)
            {
                if (x[i] > x[best])
                {
                    best = i; // first maximum, as numpy.argmax
                }
            }
            return best;
        }

        double Cross(const std::vector<double>& t, const std::vector<double>& u, int i, double level)
        {
            if (u[i + 1] == u[i])
            {
                return t[i];
            }
            return t[i] + (level - u[i]) / (u[i + 1] - u[i]) * (t[i + 1] - t[i]);
        }

        bool ValidInput(const std::vector<double>& t, const std::vector<double>& v, const Params& p)
        {
            const int n = static_cast<int>(v.size());
            if (static_cast<int>(t.size()) != n || n < kMinSamples)
            {
                return false;
            }
            const double dt = t[1] - t[0];
            if (!std::isfinite(dt) || dt <= 0.)
            {
                return false;
            }
            const int sgWin = SgWindow(dt, p);
            if (p.sgOrder < 0 || p.sgOrder >= sgWin || n < sgWin)
            {
                return false;
            }
            return true;
        }
    } // namespace

    // ---------------------------------------------------------------- tools
    double NoiseOf(const std::vector<double>& x)
    {
        if (x.empty())
        {
            return 0.;
        }
        std::vector<double> buf(x);
        const double med = MedianInPlace(buf);
        for (double& val : buf)
        {
            val = std::abs(val - med);
        }
        return 1.4826 * MedianInPlace(buf);
    }

    std::vector<double> MovingAverage(const std::vector<double>& v, double dt, double width)
    {
        const int m = static_cast<int>(v.size());
        if (m == 0 || !std::isfinite(dt) || dt <= 0.)
        {
            return {};
        }
        const int h = std::max(1, RoundToEven(width / dt) | 1) / 2;

        // Prefix sums of the mean-subtracted trace keep the precision with a large offset.
        double mean = 0.;
        for (const double x : v)
        {
            mean += x;
        }
        mean /= m;
        std::vector<double> sum(m + 1, 0.);
        for (int i = 0; i < m; ++i)
        {
            sum[i + 1] = sum[i] + (v[i] - mean);
        }

        // At the ends only the existing samples are averaged. Padding with the end value
        // would amplify its noise and fake pulses at the edges of empty traces.
        std::vector<double> out(m);
        for (int i = 0; i < m; ++i)
        {
            const int lo = std::max(0, i - h);
            const int hi = std::min(m, i + h + 1);
            out[i] = mean + (sum[hi] - sum[lo]) / (hi - lo);
        }
        return out;
    }

    std::vector<double> RoughBaseline(const std::vector<double>& t, const std::vector<double>& v, int nb)
    {
        const int n = static_cast<int>(v.size());
        if (static_cast<int>(t.size()) != n || nb < 2 || n < nb)
        {
            return {};
        }

        // Partition indices identically to numpy.array_split(n, nb).
        const int base = n / nb;
        const int rem = n % nb;
        std::vector<double> x(nb);
        std::vector<double> y(nb);
        std::vector<double> seg;
        seg.reserve(static_cast<std::size_t>(base + 1));

        int start = 0;
        for (int k = 0; k < nb; ++k)
        {
            const int len = base + (k < rem ? 1 : 0);
            double tSum = 0.;
            seg.resize(static_cast<std::size_t>(len));
            for (int j = 0; j < len; ++j)
            {
                tSum += t[start + j];
                seg[j] = v[start + j];
            }
            x[k] = tSum / len;
            y[k] = MedianInPlace(seg);
            start += len;
        }

        std::vector<double> slopes;
        slopes.reserve(static_cast<std::size_t>(nb * (nb - 1) / 2));
        for (int i = 0; i < nb; ++i)
        {
            for (int j = i + 1; j < nb; ++j)
            {
                slopes.push_back((y[j] - y[i]) / (x[j] - x[i]));
            }
        }
        const double a = MedianInPlace(slopes);

        std::vector<double> resid(nb);
        for (int k = 0; k < nb; ++k)
        {
            resid[k] = y[k] - a * x[k];
        }
        const double b = MedianInPlace(resid);

        std::vector<double> out(n);
        for (int k = 0; k < n; ++k)
        {
            out[k] = v[k] - a * t[k] - b;
        }
        return out;
    }

    std::pair<double, double> HalfHeight(const std::vector<double>& t, const std::vector<double>& u, int ip)
    {
        const int n = static_cast<int>(u.size());
        if (static_cast<int>(t.size()) != n || n < 2 || ip < 0 || ip >= n)
        {
            const double nan = std::numeric_limits<double>::quiet_NaN();
            return { nan, nan };
        }
        const double h = 0.5 * u[ip];
        int i = ip;
        while (i > 0 && u[i] > h)
        {
            --i;
        }
        int j = ip;
        while (j < n - 1 && u[j] > h)
        {
            ++j;
        }
        const int il = std::min(i, n - 2);
        const int ir = std::max(j - 1, 0);
        const double left = Cross(t, u, il, h);
        const double right = Cross(t, u, ir, h);
        return { left, right - left };
    }

    int FindStart(const std::vector<double>& u, int ip, double level, int nQuiet)
    {
        const int n = static_cast<int>(u.size());
        if (n == 0 || ip < 0)
        {
            return 0;
        }
        ip = std::min(ip, n - 1);
        int k = ip;
        for (int i = ip; i >= 0 && k - i <= nQuiet; --i)
        {
            if (std::abs(u[i]) > level)
            {
                k = i;
            }
        }
        return k;
    }

    double NoiseInAbs(double u, double s0)
    {
        constexpr double kSqrt2OverPi = 0.79788456080286535587989211986876;
        constexpr double kInvSqrt2 = 0.70710678118654752440084436210485;
        const double denom = std::max(s0, 1e-30);
        double x = std::abs(u) / denom;
        if (x < 0.)
        {
            x = 0.;
        }
        else if (x > 8.)
        {
            x = 8.;
        }
        return s0 * kSqrt2OverPi * std::exp(-0.5 * x * x) + s0 * x * (std::erf(x * kInvSqrt2) - 1.);
    }

    std::vector<double> NoiseInAbs(const std::vector<double>& u, double s0)
    {
        std::vector<double> out(u.size());
        for (std::size_t i = 0; i < u.size(); ++i)
        {
            out[i] = NoiseInAbs(u[i], s0);
        }
        return out;
    }

    // ---------------------------------------------------------------- per-event steps
    bool FindPulse(const std::vector<double>& t,
                   const std::vector<double>& v,
                   const Channel& ch,
                   const Params& p,
                   std::vector<double>& u,
                   std::vector<double>& b,
                   double& sigma,
                   int& ip)
    {
        if (!ValidInput(t, v, p) || !ch.ok || ch.polarity == 0. || !(ch.width > 0.))
        {
            return false;
        }
        const int n = static_cast<int>(v.size());
        const double dt = t[1] - t[0];

        std::vector<double> d = RoughBaseline(t, v, kRoughBlocks);
        if (d.empty())
        {
            return false;
        }
        for (double& val : d)
        {
            val *= ch.polarity;
        }

        b = MovingAverage(d, dt, ch.width);
        const int ib = ArgMax(b);
        if (b[ib] <= p.nSigma * NoiseOf(b))
        {
            return false;
        }

        u = R3BActafChargeZC2::SavitzkyGolay(d, SgWindow(dt, p), p.sgOrder);
        if (u.empty())
        {
            return false;
        }

        const int h = RoundToEven(ch.width / dt);
        const int lo = std::max(0, ib - h);
        const int hi = std::min(n, ib + h + 1);
        if (lo >= hi)
        {
            return false;
        }
        ip = ArgMax(u, lo, hi);
        if (u[ip] <= 0.)
        {
            return false;
        }
        sigma = NoiseOf(u);
        return true;
    }

    void FindWindow(const std::vector<double>& t,
                    const std::vector<double>& u,
                    int ip,
                    double sigma,
                    const Channel& ch,
                    const Params& p,
                    double& t50,
                    double& t0,
                    double& tStart,
                    double& tStop)
    {
        const double dt = t[1] - t[0];
        t50 = HalfHeight(t, u, ip).first;
        const double level = std::max(0.1 * u[ip], 3. * sigma);
        const int i0 = FindStart(u, ip, level, RoundToEven(p.quiet / dt));
        t0 = std::min(t50 - ch.lead, t[i0]);
        tStart = t0 - p.pre;
        tStop = t50 + ch.duration;
    }

    std::vector<double> FixBaseline(const std::vector<double>& t,
                                    const std::vector<double>& v,
                                    double t50,
                                    double t0,
                                    double tStop,
                                    Baseline baseline,
                                    const Params& p,
                                    unsigned& flags,
                                    double& slope,
                                    double& intercept,
                                    std::vector<std::uint8_t>& front)
    {
        const int n = static_cast<int>(v.size());
        const double dt = t[1] - t[0];
        const double eps = kEdge * dt;
        const double e1 = t0 - p.gap;
        const double frontLo = e1 - p.frontMax;
        const double backLo = t.back() - p.backFrac * (t.back() - t.front());

        front.assign(static_cast<std::size_t>(n), 0u);
        std::vector<std::uint8_t> back(static_cast<std::size_t>(n), 0u);
        int frontCount = 0;
        bool hasBack = false;
        for (int i = 0; i < n; ++i)
        {
            if (t[i] < e1 - eps && t[i] >= frontLo - eps)
            {
                front[i] = 1u;
                ++frontCount;
            }
            if (t[i] >= backLo - eps && t[i] > tStop + eps)
            {
                back[i] = 1u;
                hasBack = true;
            }
        }

        const bool isShort = static_cast<double>(frontCount) * dt < p.frontMin - eps;
        if (isShort)
        {
            flags |= kShortBaseline;
            if (frontCount < 5)
            {
                frontCount = 0;
                const double fallbackHi = t.front() + 5. * dt - eps;
                for (int i = 0; i < n; ++i)
                {
                    if (t[i] < fallbackHi)
                    {
                        front[i] = 1u;
                        ++frontCount;
                    }
                    else
                    {
                        front[i] = 0u;
                    }
                }
            }
        }

        std::vector<double> w(n);
        const bool onlyFront = (baseline == Baseline::kFront) || !hasBack;
        if (baseline == Baseline::kConst || (onlyFront && isShort))
        {
            double sum = 0.;
            for (int i = 0; i < n; ++i)
            {
                if (front[i])
                {
                    sum += v[i];
                }
            }
            slope = 0.;
            intercept = (frontCount > 0) ? (sum / frontCount) : 0.;
            for (int i = 0; i < n; ++i)
            {
                w[i] = v[i] - intercept;
            }
            return w;
        }

        const bool useBack = (baseline != Baseline::kFront);
        double xm = 0.;
        double ym = 0.;
        int count = 0;
        for (int i = 0; i < n; ++i)
        {
            if (front[i] || (useBack && back[i]))
            {
                xm += t[i] - t50;
                ym += v[i];
                ++count;
            }
        }
        if (count == 0)
        {
            slope = 0.;
            intercept = 0.;
            return v;
        }
        xm /= count;
        ym /= count;

        double sxx = 0.;
        double sxy = 0.;
        for (int i = 0; i < n; ++i)
        {
            if (front[i] || (useBack && back[i]))
            {
                const double dx = (t[i] - t50) - xm;
                const double dy = v[i] - ym;
                sxx += dx * dx;
                sxy += dx * dy;
            }
        }
        slope = (sxx > 0.) ? (sxy / sxx) : 0.;
        intercept = ym - slope * xm;
        for (int i = 0; i < n; ++i)
        {
            w[i] = v[i] - (slope * (t[i] - t50) + intercept);
        }
        return w;
    }

    void Check(const std::vector<double>& t,
               const std::vector<double>& v,
               const std::vector<double>& b,
               const Channel& ch,
               double t0,
               double tStop,
               const Params& p,
               unsigned& flags)
    {
        const int n = static_cast<int>(v.size());
        if (n < 2)
        {
            return;
        }

        const double eps = kEdge * (t[1] - t[0]);
        if (tStop > t.back() + eps)
        {
            flags |= kTruncated;
        }

        double rMax = v[0] * ch.polarity;
        for (int i = 1; i < n; ++i)
        {
            const double val = v[i] * ch.polarity;
            if (val > rMax)
            {
                rMax = val;
            }
        }
        int run = 0;
        for (int i = 0; i < n; ++i)
        {
            if (v[i] * ch.polarity == rMax)
            {
                if (++run >= 4)
                {
                    flags |= kSaturated;
                    break;
                }
            }
            else
            {
                run = 0;
            }
        }

        const double leftLim = t0 - p.gap;
        bool hasOutside = false;
        double outMaxAbs = 0.;
        double bMax = b[0];
        for (int i = 0; i < n; ++i)
        {
            if (b[i] > bMax)
            {
                bMax = b[i];
            }
            if (t[i] < leftLim - eps || t[i] > tStop + eps)
            {
                const double ab = std::abs(b[i]);
                if (!hasOutside || ab > outMaxAbs)
                {
                    outMaxAbs = ab;
                    hasOutside = true;
                }
            }
        }
        if (hasOutside && outMaxAbs > 0.2 * bMax && outMaxAbs > p.nSigma * NoiseOf(b))
        {
            flags |= kExtraPulse;
        }
    }

    // ---------------------------------------------------------------- whole chain
    Channel Learn(const std::vector<double>& t, const std::vector<double>& avg, const Params& p)
    {
        Channel ch;
        if (!ValidInput(t, avg, p))
        {
            return ch;
        }
        const int n = static_cast<int>(avg.size());
        const double dt = t[1] - t[0];

        const std::vector<double> rb = RoughBaseline(t, avg, kRoughBlocks);
        std::vector<double> s = R3BActafChargeZC2::SavitzkyGolay(rb, SgWindow(dt, p), p.sgOrder);
        if (s.empty())
        {
            return ch;
        }

        int ip = 0;
        double maxAbs = std::abs(s[0]);
        for (int i = 1; i < n; ++i)
        {
            const double ab = std::abs(s[i]);
            if (ab > maxAbs)
            {
                maxAbs = ab;
                ip = i;
            }
        }
        if (s[ip] == 0. || !std::isfinite(s[ip]))
        {
            return ch;
        }

        const double pol = (s[ip] > 0.) ? 1. : -1.;
        for (double& val : s)
        {
            val *= pol;
        }

        const auto hh = HalfHeight(t, s, ip);
        const double t50 = hh.first;
        const double width = hh.second;
        if (!std::isfinite(t50) || !std::isfinite(width) || !(width > 0.))
        {
            return ch;
        }

        const int i0 = FindStart(s, ip, 0.1 * s[ip], RoundToEven(p.quiet / dt));
        const double tailLevel = p.tailFrac * s[ip];
        int last = -1;
        for (int i = n - 1; i >= 0; --i)
        {
            if (std::abs(s[i]) > tailLevel)
            {
                last = i;
                break;
            }
        }
        if (last < 0)
        {
            return ch;
        }

        ch.ok = true;
        ch.polarity = pol;
        ch.width = width;
        ch.lead = t50 - t[i0];
        ch.duration = t[last] - t50;
        ch.ratio = 0.;

        const Result r = Charge(t, avg, ch, Baseline::kBoth, p);
        if (!r.ok)
        {
            ch.ok = false;
            return ch;
        }
        if (r.peak > 0. && std::isfinite(r.chargeAbsCorr))
        {
            ch.ratio = r.chargeAbsCorr / r.peak;
        }
        return ch;
    }

    Result Charge(const std::vector<double>& t,
                  const std::vector<double>& v,
                  const Channel& ch,
                  Baseline baseline,
                  const Params& p)
    {
        Result r;
        if (!ValidInput(t, v, p) || !ch.ok || ch.polarity == 0. || !(ch.width > 0.))
        {
            return r;
        }

        const int n = static_cast<int>(v.size());
        const double dt = t[1] - t[0];

        std::vector<double> u;
        std::vector<double> b;
        double sig = 0.;
        int ip = -1;
        if (!FindPulse(t, v, ch, p, u, b, sig, ip))
        {
            r.flags = kNoPulse;
            return r;
        }

        unsigned flags = 0u;
        double t50 = 0.;
        double t0 = 0.;
        double tStart = 0.;
        double tStop = 0.;
        FindWindow(t, u, ip, sig, ch, p, t50, t0, tStart, tStop);

        double slope = 0.;
        double intercept = 0.;
        std::vector<std::uint8_t> front;
        std::vector<double> w = FixBaseline(t, v, t50, t0, tStop, baseline, p, flags, slope, intercept, front);
        Check(t, v, b, ch, t0, tStop, p, flags);

        for (double& val : w)
        {
            val *= ch.polarity;
        }
        const std::vector<double> uw = R3BActafChargeZC2::SavitzkyGolay(w, SgWindow(dt, p), p.sgOrder);

        int frontCount = 0;
        double frontSum = 0.;
        for (int i = 0; i < n; ++i)
        {
            if (front[i])
            {
                frontSum += w[i];
                ++frontCount;
            }
        }
        double s0 = sig;
        if (frontCount > 20)
        {
            const double mean = frontSum / frontCount;
            double sq = 0.;
            for (int i = 0; i < n; ++i)
            {
                if (front[i])
                {
                    const double diff = w[i] - mean;
                    sq += diff * diff;
                }
            }
            s0 = std::sqrt(sq / frontCount);
        }

        const double eps = kEdge * dt;
        double sumS = 0.;
        double sumA = 0.;
        double sumNoise = 0.;
        for (int i = 0; i < n; ++i)
        {
            if (t[i] >= tStart - eps && t[i] <= tStop + eps)
            {
                sumS += w[i];
                sumA += std::abs(w[i]);
                sumNoise += NoiseInAbs(uw[i], s0);
            }
        }

        const double chargeSigned = sumS * dt;
        const double chargeAbs = sumA * dt;
        const double chargeAbsCorr = chargeAbs - sumNoise * dt;

        r.ok = true;
        r.flags = flags;
        r.chargeSigned = chargeSigned;
        r.chargeAbs = chargeAbs;
        r.chargeAbsCorr = chargeAbsCorr;
        r.peak = uw[ip];
        r.t50 = t50;
        r.tStart = tStart;
        r.tStop = tStop;
        r.slope = slope;
        r.intercept = intercept;

        if (ch.ratio > 0.)
        {
            const double areaOverPeak =
                (r.peak > 0.) ? (r.chargeAbsCorr / r.peak) : std::numeric_limits<double>::quiet_NaN();
            if (std::abs(areaOverPeak / ch.ratio - 1.) > p.shapeTol)
            {
                r.flags |= kOddShape;
            }
        }
        return r;
    }
} // namespace R3BActafChargeGeneral
