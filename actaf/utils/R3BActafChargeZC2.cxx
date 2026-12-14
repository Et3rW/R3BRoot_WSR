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

#include "R3BActafChargeZC2.h"

#include <algorithm>
#include <cmath>
// #include <set> // (ZC2)

namespace R3BActafChargeZC2
{
    namespace
    {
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

        // Weights w such that the least-squares polynomial of degree `order` through (u_j, y_j),
        // evaluated at u0, equals sum_j w_j * y_j. Thin QR by modified Gram-Schmidt (applied twice).
        std::vector<double> LeastSquaresWeights(const std::vector<double>& u, int order, double u0)
        {
            const int m = static_cast<int>(u.size());
            const int k = order + 1;
            std::vector<std::vector<double>> q(k, std::vector<double>(m));
            std::vector<std::vector<double>> r(k, std::vector<double>(k, 0.));
            for (int c = 0; c < k; ++c)
            {
                for (int j = 0; j < m; ++j)
                {
                    q[c][j] = std::pow(u[j], c);
                }
                for (int pass = 0; pass < 2; ++pass)
                {
                    for (int prev = 0; prev < c; ++prev)
                    {
                        double dot = 0.;
                        for (int j = 0; j < m; ++j)
                        {
                            dot += q[prev][j] * q[c][j];
                        }
                        r[prev][c] += dot;
                        for (int j = 0; j < m; ++j)
                        {
                            q[c][j] -= dot * q[prev][j];
                        }
                    }
                }
                double norm = 0.;
                for (int j = 0; j < m; ++j)
                {
                    norm += q[c][j] * q[c][j];
                }
                norm = std::sqrt(norm);
                r[c][c] = norm;
                for (int j = 0; j < m; ++j)
                {
                    q[c][j] /= norm;
                }
            }
            // R^T z = phi(u0), then w = Q z
            std::vector<double> z(k);
            for (int i = 0; i < k; ++i)
            {
                double rhs = std::pow(u0, i);
                for (int j = 0; j < i; ++j)
                {
                    rhs -= r[j][i] * z[j];
                }
                z[i] = rhs / r[i][i];
            }
            std::vector<double> w(m, 0.);
            for (int c = 0; c < k; ++c)
            {
                for (int j = 0; j < m; ++j)
                {
                    w[j] += q[c][j] * z[c];
                }
            }
            return w;
        }

        double Interpolate(const std::vector<double>& t, const std::vector<double>& s, int i, double level)
        {
            if (s[i + 1] == s[i])
            {
                return t[i + 1];
            }
            return t[i] + (level - s[i]) * (t[i + 1] - t[i]) / (s[i + 1] - s[i]);
        }
    } // namespace

    // ---------------------------------------------------------------- step 1
    double MeanOfFirst(const std::vector<double>& v, int n)
    {
        n = std::min<int>(n, static_cast<int>(v.size()));
        if (n <= 0)
        {
            return 0.;
        }
        double sum = 0.;
        for (int i = 0; i < n; ++i)
        {
            sum += v[i];
        }
        return sum / n;
    }

    // ---------------------------------------------------------------- step 2
    int CoarseT10Index(const std::vector<double>& v0)
    {
        if (v0.empty())
        {
            return -1;
        }
        const int ip = ArgMax(v0);
        const double vp = v0[ip];
        int i90 = 0;
        for (int i = 1; i <= ip; ++i)
        {
            if (std::abs(v0[i] - 0.9 * vp) < std::abs(v0[i90] - 0.9 * vp))
            {
                i90 = i; // first minimum, as numpy.argmin
            }
        }
        int i = i90;
        while (v0[i] >= 0.1 * vp && i > 0)
        {
            --i;
        }
        return i;
    }

    // ---------------------------------------------------------------- step 3
    bool FitTwoWindowBaseline(const std::vector<double>& t,
                              const std::vector<double>& v0,
                              int idx10,
                              const Params& p,
                              double& a,
                              double& b,
                              int& n)
    {
        a = b = 0.;
        n = 0;
        if (t.empty() || idx10 < 0 || idx10 >= static_cast<int>(t.size()))
        {
            return false;
        }
        const double tFirst = t.front();
        const double tLast = t.back();
        const double len = p.windowLength > 0. ? p.windowLength : p.windowFrac * (tLast - tFirst);
        const double end1 = t[idx10] - p.gap;
        const double start1 = std::max(tFirst, end1 - len);

        std::vector<double> x, y;
        for (std::size_t i = 0; i < t.size(); ++i)
        {
            const bool in1 = t[i] >= start1 && t[i] < end1;
            const bool in2 = t[i] >= tLast - len;
            if (in1 || in2)
            {
                x.push_back(t[i]);
                y.push_back(v0[i]);
            }
        }
        n = static_cast<int>(x.size());
        if (n < 2)
        {
            return false;
        }
        double xm = 0., ym = 0.;
        for (int i = 0; i < n; ++i)
        {
            xm += x[i];
            ym += y[i];
        }
        xm /= n;
        ym /= n;
        double sxy = 0., sxx = 0.;
        for (int i = 0; i < n; ++i)
        {
            sxy += (x[i] - xm) * (y[i] - ym);
            sxx += (x[i] - xm) * (x[i] - xm);
        }
        if (sxx <= 0.)
        {
            return false;
        }
        a = sxy / sxx;
        b = ym - a * xm;
        return true;
    }

    // ---------------------------------------------------------------- step 4
    std::vector<double> SavitzkyGolay(const std::vector<double>& v, int window, int order)
    {
        const int n = static_cast<int>(v.size());
        if (window <= 1)
        {
            return v;
        }
        if (window % 2 == 0 || order >= window || order < 0 || n < window)
        {
            return {};
        }
        const int h = window / 2;
        std::vector<double> u(window);
        for (int j = 0; j < window; ++j)
        {
            u[j] = static_cast<double>(j - h) / h; // scaled to [-1, 1]
        }
        std::vector<double> out(n);

        // interior: least-squares value at the window centre
        const std::vector<double> c = LeastSquaresWeights(u, order, 0.);
        for (int i = h; i < n - h; ++i)
        {
            double sum = 0.;
            for (int j = 0; j < window; ++j)
            {
                sum += c[j] * v[i - h + j];
            }
            out[i] = sum;
        }
        // edges (scipy mode='interp'): polynomial fitted to the first / last full window
        for (int k = 0; k < h; ++k)
        {
            const std::vector<double> wl = LeastSquaresWeights(u, order, u[k]);
            const std::vector<double> wr = LeastSquaresWeights(u, order, u[window - h + k]);
            double left = 0., right = 0.;
            for (int j = 0; j < window; ++j)
            {
                left += wl[j] * v[j];
                right += wr[j] * v[n - window + j];
            }
            out[k] = left;
            out[n - h + k] = right;
        }
        return out;
    }

    // ---------------------------------------------------------------- step 5
    bool FindT10(const std::vector<double>& t, const std::vector<double>& s, int peak, double& t10, int& rise)
    {
        if (peak < 1 || peak >= static_cast<int>(s.size()))
        {
            return false;
        }
        const double v10 = 0.1 * s[peak];
        int iz = peak - 1;
        while (s[iz] * s[iz + 1] > 0. && iz > 0)
        {
            --iz;
        }
        if (s[iz] * s[iz + 1] > 0.)
        {
            return false; // no sign change before the peak
        }
        for (int i = iz; i < peak; ++i)
        {
            if (s[i] <= v10 && v10 <= s[i + 1])
            {
                t10 = Interpolate(t, s, i, v10);
                rise = i + 1;
                return true;
            }
        }
        return false;
    }

    // ----- original end point (ZC2), no longer used: steps 6-8 of the first version -----
    // Kept for reference; the reasons for the change are in the header ("History of the end point").
    //
    // // ---------------------------------------------------------------- step 6
    // std::vector<int> FindProminentPeaks(const std::vector<double>& x, double minProminence)
    // {
    //     // local maxima as scipy.signal._peak_finding_utils._local_maxima_1d
    //     std::vector<int> peaks;
    //     const int n = static_cast<int>(x.size());
    //     int i = 1;
    //     const int iMax = n - 1;
    //     while (i < iMax)
    //     {
    //         if (x[i - 1] < x[i])
    //         {
    //             int ahead = i + 1;
    //             while (ahead < iMax && x[ahead] == x[i])
    //             {
    //                 ++ahead;
    //             }
    //             if (x[ahead] < x[i])
    //             {
    //                 peaks.push_back((i + ahead - 1) / 2); // middle of a plateau
    //                 i = ahead;
    //             }
    //         }
    //         ++i;
    //     }
    //     // prominences as scipy.signal.peak_prominences (wlen = None)
    //     std::vector<int> out;
    //     for (const int pk : peaks)
    //     {
    //         double leftMin = x[pk];
    //         for (int j = pk; j >= 0 && x[j] <= x[pk]; --j)
    //         {
    //             leftMin = std::min(leftMin, x[j]);
    //         }
    //         double rightMin = x[pk];
    //         for (int j = pk; j < n && x[j] <= x[pk]; ++j)
    //         {
    //             rightMin = std::min(rightMin, x[j]);
    //         }
    //         if (x[pk] - std::max(leftMin, rightMin) >= minProminence)
    //         {
    //             out.push_back(pk);
    //         }
    //     }
    //     return out;
    // }
    //
    // // ---------------------------------------------------------------- step 7
    // std::vector<std::pair<double, int>> ZeroCrossings(const std::vector<double>& t,
    //                                                   const std::vector<double>& s,
    //                                                   const std::vector<int>& extrema)
    // {
    //     std::vector<std::pair<double, int>> out;
    //     for (std::size_t k = 0; k + 1 < extrema.size(); ++k)
    //     {
    //         for (int i = extrema[k]; i < extrema[k + 1]; ++i)
    //         {
    //             if (s[i] * s[i + 1] < 0.)
    //             {
    //                 out.emplace_back(Interpolate(t, s, i, 0.), i);
    //                 break; // only the first crossing between two extrema
    //             }
    //         }
    //     }
    //     return out;
    // }
    //
    // // ---------------------------------------------------------------- step 8
    // bool FindEndPoint(const std::vector<double>& t,
    //                   const std::vector<double>& s,
    //                   int peak,
    //                   double t10,
    //                   const Params& p,
    //                   EndKind& kind,
    //                   double& tEnd,
    //                   int& iEnd,
    //                   int& nZeroCrossings)
    // {
    //     kind = EndKind::kNone;
    //     nZeroCrossings = 0;
    //     const double prom = p.promFrac * s[peak];
    //     std::vector<double> tail(s.begin() + peak, s.end());
    //     std::vector<double> negTail(tail.size());
    //     std::transform(tail.begin(), tail.end(), negTail.begin(), [](double x) { return -x; });
    //
    //     std::vector<int> maxima = FindProminentPeaks(tail, prom);
    //     std::vector<int> minima = FindProminentPeaks(negTail, prom);
    //     std::set<int> ext{ peak };
    //     for (int& i : maxima)
    //     {
    //         i += peak;
    //         ext.insert(i);
    //     }
    //     for (int& i : minima)
    //     {
    //         i += peak;
    //         ext.insert(i);
    //     }
    //     const std::vector<int> extrema(ext.begin(), ext.end());
    //     const auto zcs = ZeroCrossings(t, s, extrema);
    //     nZeroCrossings = static_cast<int>(zcs.size());
    //
    //     const double tp = t[peak];
    //     const bool zc1Ok = !zcs.empty() && tp <= zcs[0].first && zcs[0].first <= tp + p.zc1Factor * (tp - t10);
    //     if (zc1Ok && zcs.size() >= 2)
    //     {
    //         kind = EndKind::kZC2;
    //         tEnd = zcs[1].first;
    //         iEnd = zcs[1].second;
    //         return true;
    //     }
    //     std::vector<int> later;
    //     for (const int i : minima)
    //     {
    //         if (t[i] > tp)
    //         {
    //             later.push_back(i);
    //         }
    //     }
    //     if (later.size() >= 2)
    //     {
    //         kind = EndKind::kSecondMinimum;
    //         tEnd = t[later[1]];
    //         iEnd = later[1];
    //         return true;
    //     }
    //     return false;
    // }

    // ---------------------------------------------------------------- step 6
    std::pair<double, double> Integrate(const std::vector<double>& t,
                                        const std::vector<double>& s,
                                        int rise,
                                        EndKind kind,
                                        double tEnd,
                                        int iEnd,
                                        const Params& p)
    {
        std::vector<double> x(t.begin() + rise, t.begin() + iEnd + 1);
        std::vector<double> y(s.begin() + rise, s.begin() + iEnd + 1);
        // if (kind == EndKind::kZC2) // (ZC2)
        // {
        //     x.push_back(tEnd);
        //     y.push_back(0.);
        // }
        if (kind == EndKind::kFixedLength)
        {
            x.push_back(tEnd);
            y.push_back(s[iEnd] + (s[iEnd + 1] - s[iEnd]) * (tEnd - t[iEnd]) / (t[iEnd + 1] - t[iEnd]));
        }
        double qAbs = 0., qSigned = 0.;
        for (std::size_t k = 0; k + 1 < x.size(); ++k)
        {
            const double dx = x[k + 1] * p.timeToSeconds - x[k] * p.timeToSeconds;
            qAbs += dx * (std::abs(y[k]) + std::abs(y[k + 1])) / 2.;
            qSigned += dx * (y[k] + y[k + 1]) / 2.;
        }
        return { qAbs / p.R, qSigned / p.R };
    }

    // ---------------------------------------------------------------- whole chain
    Result Charge(const std::vector<double>& t,
                  const std::vector<double>& v,
                  const Params& p,
                  std::vector<double>* smoothed)
    {
        Result r;
        const int n = static_cast<int>(v.size());
        const bool sgOk = p.sgWindow <= 1 || (p.sgWindow % 2 == 1 && p.sgOrder >= 0 && p.sgOrder < p.sgWindow);
        if (static_cast<int>(t.size()) != n || n < 3 || p.nPre < 1 || p.nPre > n || !sgOk ||
            (p.sgWindow > 1 && n < p.sgWindow) || !(p.fixedLength > 0.) || std::abs(p.polarity) != 1.)
        {
            r.error = 1;
            return r;
        }

        std::vector<double> v0(v);
        for (double& x : v0)
        {
            x *= p.polarity;
        }
        r.coarseBaseline = MeanOfFirst(v0, p.nPre); // of the trace after the polarity
        for (double& x : v0)
        {
            x -= r.coarseBaseline;
        }
        r.coarseT10Index = CoarseT10Index(v0);
        if (!FitTwoWindowBaseline(t, v0, r.coarseT10Index, p, r.slope, r.intercept, r.nBaseline))
        {
            r.error = 2;
            return r;
        }
        for (int i = 0; i < n; ++i)
        {
            v0[i] -= r.slope * t[i] + r.intercept;
        }
        const std::vector<double> s = SavitzkyGolay(v0, p.sgWindow, p.sgOrder);
        if (smoothed)
        {
            *smoothed = s;
        }

        r.peak = ArgMax(s);
        r.vPeak = s[r.peak];
        if (!FindT10(t, s, r.peak, r.t10, r.rise))
        {
            r.error = 3;
            return r;
        }
        // end point: fixed length from t10
        r.tEnd = r.t10 + p.fixedLength;
        // last sample before tEnd; the piece up to tEnd is interpolated
        r.iEnd = static_cast<int>(std::lower_bound(t.begin(), t.end(), r.tEnd) - t.begin()) - 1;
        if (r.iEnd + 1 >= n || r.iEnd < r.rise)
        {
            r.error = 5;
            return r;
        }
        r.kind = EndKind::kFixedLength;
        // original end point: ZC2, or the 2nd prominent minimum (bench data, averaged traces)
        // if (!FindEndPoint(t, s, r.peak, r.t10, p, r.kind, r.tEnd, r.iEnd, r.nZeroCrossings))
        // {
        //     r.error = 4;
        //     return r;
        // }
        const auto q = Integrate(t, s, r.rise, r.kind, r.tEnd, r.iEnd, p);
        r.charge = q.first;
        r.chargeSigned = q.second;
        r.ok = true;
        return r;
    }
} // namespace R3BActafChargeZC2
