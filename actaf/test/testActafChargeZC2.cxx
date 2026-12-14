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

// Reference numbers come from scipy (savgol_filter, find_peaks) and from an
// independent Python implementation of the same charge definition, run on the
// synthetic pulses generated below.

#include "R3BActafChargeZC2.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <vector>

namespace
{
    using namespace R3BActafChargeZC2;

    // Bipolar test pulse: 2000 samples of 24 ns starting at -9.6 us, pulse at 12 us,
    // amplitude 0.15 V, offset -10 mV, small deterministic "noise".
    void MakePulse(const std::function<double(double)>& shape, std::vector<double>& t, std::vector<double>& v)
    {
        const int n = 2000;
        const double dt = 0.024, t0 = 12.0, tau = 2.0, amp = 0.15, off = -0.01;
        t.assign(n, 0.);
        v.assign(n, 0.);
        std::vector<double> f(n);
        double fmax = 0.;
        for (int i = 0; i < n; ++i)
        {
            t[i] = i * dt - 9.6;
            const double x = std::max((t[i] - t0) / tau, 0.);
            f[i] = shape(x);
            fmax = std::max(fmax, f[i]);
        }
        for (int i = 0; i < n; ++i)
        {
            v[i] = amp * (f[i] / fmax + 0.002 * std::sin(1.7 * i) * std::cos(0.37 * i)) + off;
        }
    }

    double ShapeZC2(double x) { return x * x * std::exp(-x) * (1. - x / 3.) * (1. - x / 6.); }
    // double ShapeFallback(double x) { return x * x * std::exp(-x) * (1. - x / 3.) * (1. + 0.6 * std::sin(1.5 * x)); }

    TEST(testActafChargeZC2, SavitzkyGolayMatchesScipy)
    {
        std::vector<double> x(60);
        for (int i = 0; i < 60; ++i)
        {
            x[i] = std::sin(0.3 * i) + 0.1 * std::cos(2.1 * i);
        }
        const auto y = SavitzkyGolay(x, 11, 3); // scipy.signal.savgol_filter(x, 11, 3)
        ASSERT_EQ(y.size(), 60u);
        EXPECT_NEAR(y[0], 0.04140516121170941, 1e-12);
        EXPECT_NEAR(y[3], 0.7691378426784432, 1e-12);
        EXPECT_NEAR(y[30], 0.4143700519902771, 1e-12);
        EXPECT_NEAR(y[57], -1.006064510497566, 1e-12);
        EXPECT_NEAR(y[59], -0.9233450698246934, 1e-12);
    }

    TEST(testActafChargeZC2, SavitzkyGolayKeepsCubic)
    {
        std::vector<double> x(200);
        for (int i = 0; i < 200; ++i)
        {
            const double u = 0.01 * i;
            x[i] = 1. - 2. * u + 0.5 * u * u - 0.3 * u * u * u;
        }
        const auto y = SavitzkyGolay(x, 51, 3);
        for (int i = 0; i < 200; ++i)
        {
            EXPECT_NEAR(y[i], x[i], 1e-10) << "sample " << i;
        }
        EXPECT_EQ(SavitzkyGolay(x, 0, 3), x); // window <= 1: no smoothing
        EXPECT_TRUE(SavitzkyGolay(x, 50, 3).empty()); // even window is rejected
    }

    // Tests of the original end point (ZC2), no longer used; see "History" in the header.
    //
    // TEST(testActafChargeZC2, FindProminentPeaksMatchesScipy)
    // {
    //     // includes a plateau (3,3,3) and a maximum at the last-but-one sample
    //     const std::vector<double> a{ 0, 2, 1, 3, 3, 3, 0, 1, 0.5, 4, 2, 2.2, 2, 5, 0 };
    //     EXPECT_EQ(FindProminentPeaks(a, 0.), (std::vector<int>{ 1, 4, 7, 9, 11, 13 }));
    //     EXPECT_EQ(FindProminentPeaks(a, 0.5), (std::vector<int>{ 1, 4, 7, 9, 13 }));
    //     EXPECT_EQ(FindProminentPeaks(a, 1.5), (std::vector<int>{ 4, 9, 13 }));
    //     EXPECT_EQ(FindProminentPeaks(a, 3.), (std::vector<int>{ 4, 13 }));
    // }
    //
    // TEST(testActafChargeZC2, ChargeEndsAtZC2)
    // {
    //     std::vector<double> t, v;
    //     MakePulse(ShapeZC2, t, v);
    //     const Result r = Charge(t, v);
    //     ASSERT_TRUE(r.ok) << "error " << r.error;
    //     EXPECT_EQ(r.kind, EndKind::kZC2);
    //     EXPECT_EQ(r.nZeroCrossings, 2);
    //     EXPECT_EQ(r.nBaseline, 600);
    //     EXPECT_EQ(r.peak, 995);
    //     EXPECT_EQ(r.rise, 914);
    //     EXPECT_EQ(r.iEnd, 1414);
    //     EXPECT_NEAR(r.t10, 12.326007395231477, 1e-9);
    //     EXPECT_NEAR(r.tEnd, 24.351013409789413, 1e-9);
    //     EXPECT_NEAR(r.charge / 1.1547110594514753e-08, 1., 1e-9);
    //     EXPECT_NEAR(r.chargeSigned / 7.814927304380377e-09, 1., 1e-9);
    // }
    //
    // TEST(testActafChargeZC2, ChargeFallsBackToSecondMinimum)
    // {
    //     std::vector<double> t, v;
    //     MakePulse(ShapeFallback, t, v);
    //     const Result r = Charge(t, v);
    //     ASSERT_TRUE(r.ok) << "error " << r.error;
    //     EXPECT_EQ(r.kind, EndKind::kSecondMinimum);
    //     EXPECT_EQ(r.nZeroCrossings, 1);
    //     EXPECT_EQ(r.peak, 1000);
    //     EXPECT_EQ(r.rise, 918);
    //     EXPECT_EQ(r.iEnd, 1627);
    //     EXPECT_NEAR(r.t10, 12.4209138914594, 1e-9);
    //     EXPECT_NEAR(r.tEnd, 29.448, 1e-9);
    //     EXPECT_NEAR(r.charge / 1.4731447978652578e-08, 1., 1e-9);
    //     EXPECT_NEAR(r.chargeSigned / 2.6727049669520546e-09, 1., 1e-9);
    // }

    // Default parameters, FADC sampling. Reference from the Python implementation.
    TEST(testActafChargeZC2, DefaultParamsFADC)
    {
        const Params p;
        EXPECT_EQ(p.nPre, 47);
        EXPECT_EQ(p.sgWindow, 25);
        EXPECT_EQ(p.sgOrder, 3);
        EXPECT_DOUBLE_EQ(p.windowLength, 7.2);
        EXPECT_DOUBLE_EQ(p.gap, 1.0);
        EXPECT_DOUBLE_EQ(p.fixedLength, 12.);
        EXPECT_DOUBLE_EQ(p.polarity, 1.);

        const int n = 2500;
        const double dt = 0.05144;
        std::vector<double> f(n), v(n);
        double fmax = 0.;
        for (int i = 0; i < n; ++i)
        {
            f[i] = ShapeZC2(std::max((i * dt - 25.) / 2., 0.));
            fmax = std::max(fmax, f[i]);
        }
        for (int i = 0; i < n; ++i)
        {
            v[i] = 300. * (f[i] / fmax + 0.002 * std::sin(1.7 * i) * std::cos(0.37 * i)) + 8230.;
        }
        const Result r = ChargeUniform(v, dt);
        ASSERT_TRUE(r.ok) << "error " << r.error;
        EXPECT_EQ(r.kind, EndKind::kFixedLength);
        EXPECT_EQ(r.rise, 493);
        EXPECT_EQ(r.iEnd, 725);
        EXPECT_NEAR(r.t10, 25.31634171838687, 1e-8);
        EXPECT_DOUBLE_EQ(r.tEnd, r.t10 + 12.);
        EXPECT_NEAR(r.charge / 2.2926945752662986e-05, 1., 1e-9);
    }

    TEST(testActafChargeZC2, Polarity)
    {
        std::vector<double> t, v;
        MakePulse(ShapeZC2, t, v);
        std::vector<double> neg(v);
        for (double& x : neg)
        {
            x = -x;
        }
        Params p = Params::Oscilloscope();
        const Result r = Charge(t, v, p);
        EXPECT_GT(std::abs(Charge(t, neg, p).charge / r.charge - 1.), 0.05); // not flipped: wrong charge
        p.polarity = -1.;
        const Result m = Charge(t, neg, p);
        ASSERT_TRUE(r.ok && m.ok);
        EXPECT_NEAR(m.charge / r.charge, 1., 1e-12);
        EXPECT_DOUBLE_EQ(m.t10, r.t10);
        EXPECT_DOUBLE_EQ(Params::FADC(-1.).polarity, -1.);
        p.polarity = 0.;
        EXPECT_EQ(Charge(t, v, p).error, 1);
    }

    TEST(testActafChargeZC2, OffsetAndScale)
    {
        std::vector<double> t, v;
        MakePulse(ShapeZC2, t, v);
        const Result r0 = Charge(t, v, Params::Oscilloscope());
        std::vector<double> shifted(v), scaled(v);
        for (std::size_t i = 0; i < v.size(); ++i)
        {
            shifted[i] += 0.3;
            scaled[i] *= 7.5;
        }
        const Result r1 = Charge(t, shifted, Params::Oscilloscope());
        const Result r2 = Charge(t, scaled, Params::Oscilloscope());
        ASSERT_TRUE(r0.ok && r1.ok && r2.ok);
        EXPECT_NEAR(r1.charge / r0.charge, 1., 1e-9);
        EXPECT_NEAR(r2.charge / r0.charge, 7.5, 7.5e-9);
        EXPECT_EQ(r1.iEnd, r0.iEnd);
        EXPECT_EQ(r2.iEnd, r0.iEnd);
    }

    TEST(testActafChargeZC2, UniformSampling)
    {
        std::vector<double> t, v;
        MakePulse(ShapeZC2, t, v);
        std::array<double, 2000> trace{};
        std::copy(v.begin(), v.end(), trace.begin());
        const Result r0 = Charge(t, v, Params::Oscilloscope());
        const Result r1 = ChargeUniform(trace, 0.024, Params::Oscilloscope());
        ASSERT_TRUE(r0.ok && r1.ok);
        EXPECT_NEAR(r1.charge / r0.charge, 1., 1e-9);
        EXPECT_NEAR(r1.t10 - r0.t10, 9.6, 1e-9); // time origin moved from -9.6 us to 0
        EXPECT_EQ(r1.rise, r0.rise);
        EXPECT_EQ(r1.iEnd, r0.iEnd);
    }

    TEST(testActafChargeZC2, NoSmoothing)
    {
        std::vector<double> t, v;
        MakePulse(ShapeZC2, t, v);
        Params p = Params::Oscilloscope();
        p.sgWindow = 0;
        EXPECT_TRUE(Charge(t, v, p).ok);
    }

    TEST(testActafChargeZC2, FixedLength)
    {
        std::vector<double> t, v;
        MakePulse(ShapeZC2, t, v);
        Params p = Params::Oscilloscope();
        const Result z = Charge(t, v, p);
        ASSERT_TRUE(z.ok) << "error " << z.error;
        EXPECT_EQ(z.peak, 995);
        EXPECT_EQ(z.nBaseline, 600);
        EXPECT_EQ(z.rise, 914);
        EXPECT_EQ(z.iEnd, 1413);
        EXPECT_NEAR(z.t10, 12.326007395231477, 1e-9);
        EXPECT_NEAR(z.charge / 1.1547081849522912e-08, 1., 1e-9);

        p.fixedLength = 10.;
        const Result r = Charge(t, v, p);
        ASSERT_TRUE(r.ok) << "error " << r.error;
        EXPECT_EQ(r.rise, z.rise); // only the end point changes
        EXPECT_DOUBLE_EQ(r.t10, z.t10);
        EXPECT_DOUBLE_EQ(r.tEnd, r.t10 + 10.);
        EXPECT_EQ(r.iEnd, 1330);
        EXPECT_NEAR(r.charge / 1.1311414671279048e-08, 1., 1e-9);
        EXPECT_NEAR(r.chargeSigned / 8.050623227616083e-09, 1., 1e-9);

        p.fixedLength = 100.; // longer than the record
        EXPECT_EQ(Charge(t, v, p).error, 5);
        p.fixedLength = -1.; // the original end point is no longer available
        EXPECT_EQ(Charge(t, v, p).error, 1);
    }

    TEST(testActafChargeZC2, BadInput)
    {
        std::vector<double> t, v;
        MakePulse(ShapeZC2, t, v);
        std::vector<double> shortT(t.begin(), t.begin() + 20), shortV(v.begin(), v.begin() + 20);
        EXPECT_EQ(Charge(shortT, shortV).error, 1); // shorter than the smoothing window
        std::vector<double> wrongSize(v.begin(), v.end() - 1);
        EXPECT_EQ(Charge(t, wrongSize).error, 1);
        const std::vector<double> flat(t.size(), 0.);
        EXPECT_FALSE(Charge(t, flat).ok);
    }
} // namespace
