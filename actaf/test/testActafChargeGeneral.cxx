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


// Reference numbers come from an independent Python implementation of the same
// algorithm, run on the synthetic pulse generated below (no measured data).

#include "R3BActafChargeGeneral.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <vector>

namespace
{
    using namespace R3BActafChargeGeneral;

    constexpr int kN = 2500;
    constexpr double kDt = 0.05144;
    using Trace = std::vector<double>;

    Trace Times()
    {
        Trace t(kN);
        for (int i = 0; i < kN; ++i)
        {
            t[i] = i * kDt;
        }
        return t;
    }

    // Gaussian main lobe followed by a damped oscillation, similar to an ACTAF pulse.
    Trace Pulse(double t0 = 24., double amp = 400.)
    {
        Trace v(kN);
        for (int i = 0; i < kN; ++i)
        {
            const double x = (i * kDt - t0) / 1.2;
            const double ring = x > 0. ? std::exp(-x / 4.) * std::sin(1.1 * x) : 0.;
            v[i] = amp * (std::exp(-0.5 * x * x) + 0.35 * ring);
        }
        return v;
    }

    Trace Add(const Trace& a, const Trace& b, double scale = 1.)
    {
        Trace c(a);
        for (std::size_t i = 0; i < c.size(); ++i)
        {
            c[i] += scale * b[i];
        }
        return c;
    }

    // Small deterministic "noise".
    Trace Wiggle()
    {
        Trace v(kN);
        for (int i = 0; i < kN; ++i)
        {
            v[i] = 2. * std::sin(1.7 * i) * std::cos(0.37 * i);
        }
        return v;
    }

    Trace Line(double offset, double perSample)
    {
        Trace v(kN);
        for (int i = 0; i < kN; ++i)
        {
            v[i] = offset + perSample * i;
        }
        return v;
    }

    const Trace kT = Times();

    TEST(testActafChargeGeneral, LearnMatchesReference)
    {
        const auto L = Learn(kT, Pulse());
        ASSERT_TRUE(L.ok);
        EXPECT_EQ(L.polarity, 1.);
        EXPECT_NEAR(L.width, 3.236456539994631, 1e-9);
        EXPECT_NEAR(L.lead, 1.1406092636456648, 1e-9);
        EXPECT_NEAR(L.duration, 10.227630736354335, 1e-9);
        EXPECT_NEAR(L.ratio, 3.6829297594723385, 1e-9);
    }

    TEST(testActafChargeGeneral, ChargeMatchesReferenceForAllBaselines)
    {
        const auto L = Learn(kT, Pulse());
        const auto v = Add(Add(Pulse(), Wiggle()), Line(8230., 0.));
        const auto both = Charge(kT, v, L);
        ASSERT_TRUE(both.ok);
        EXPECT_EQ(both.flags, 0u);
        EXPECT_NEAR(both.chargeSigned, 1345.777373748008, 1e-6);
        EXPECT_NEAR(both.chargeAbs, 1553.831212323443, 1e-6);
        EXPECT_NEAR(both.chargeAbsCorr, 1553.755901148842, 1e-6);
        EXPECT_NEAR(both.peak, 422.15605293935874, 1e-7);
        EXPECT_NEAR(both.t50, 22.642232895266655, 1e-9);

        const auto front = Charge(kT, v, L, Baseline::kFront);
        EXPECT_NEAR(front.chargeSigned, 1338.3864806989905, 1e-6);
        EXPECT_NEAR(front.chargeAbsCorr, 1551.0541143087416, 1e-6);

        const auto flat = Charge(kT, v, L, Baseline::kConst);
        EXPECT_EQ(flat.slope, 0.);
        EXPECT_NEAR(flat.chargeSigned, 1345.4779591458366, 1e-6);
        EXPECT_NEAR(flat.chargeAbsCorr, 1553.634624952252, 1e-6);
    }

    TEST(testActafChargeGeneral, OffsetAndSlopeDoNotChangeTheCharge)
    {
        const auto L = Learn(kT, Pulse());
        const auto v = Add(Pulse(), Wiggle());
        const auto ref = Charge(kT, v, L);
        const auto r = Charge(kT, Add(v, Line(8230., 0.02)), L); // 50 ADC over the record
        ASSERT_TRUE(r.ok);
        EXPECT_EQ(r.flags, 0u);
        EXPECT_NEAR(r.chargeAbsCorr / ref.chargeAbsCorr, 1., 1e-6);
        EXPECT_NEAR(r.chargeSigned / ref.chargeSigned, 1., 1e-6);
        EXPECT_NEAR(r.slope - ref.slope, 0.02 / kDt, 1e-6);
    }

    TEST(testActafChargeGeneral, ArrivalTimeDoesNotChangeTheCharge)
    {
        const auto L = Learn(kT, Pulse());
        const auto ref = Charge(kT, Add(Pulse(), Wiggle()), L);
        const auto late = Charge(kT, Add(Pulse(60.), Wiggle()), L);
        ASSERT_TRUE(late.ok);
        EXPECT_EQ(late.flags, 0u);
        EXPECT_NEAR(late.t50 - ref.t50, 36., 1e-3);
        EXPECT_NEAR(late.chargeAbsCorr, 1554.3350887626439, 1e-6);
        EXPECT_NEAR(late.chargeAbsCorr / ref.chargeAbsCorr, 1., 1e-3);
    }

    TEST(testActafChargeGeneral, PolarityIsLearned)
    {
        Trace v = Add(Pulse(), Wiggle());
        Trace a = Pulse();
        const auto ref = Charge(kT, v, Learn(kT, a));
        for (auto& x : v)
        {
            x = -x;
        }
        for (auto& x : a)
        {
            x = -x;
        }
        const auto L = Learn(kT, a);
        ASSERT_TRUE(L.ok);
        EXPECT_EQ(L.polarity, -1.);
        const auto r = Charge(kT, v, L);
        ASSERT_TRUE(r.ok);
        EXPECT_NEAR(r.chargeSigned, ref.chargeSigned, 1e-8);
        EXPECT_NEAR(r.chargeAbsCorr, ref.chargeAbsCorr, 1e-8);
    }

    TEST(testActafChargeGeneral, NoPulse)
    {
        const auto L = Learn(kT, Pulse());
        EXPECT_EQ(Charge(kT, Line(8230., 0.), L).flags, static_cast<unsigned>(kNoPulse));

        std::mt19937 gen(12345); // raw output is the same on every platform
        Trace v(kN);
        for (auto& x : v)
        {
            x = 8230. + 20. * (static_cast<double>(gen()) / 4294967296. - 0.5);
        }
        const auto r = Charge(kT, v, L);
        EXPECT_FALSE(r.ok);
        EXPECT_EQ(r.flags, static_cast<unsigned>(kNoPulse));
        EXPECT_TRUE(std::isnan(r.chargeAbs));
    }

    TEST(testActafChargeGeneral, QualityFlags)
    {
        const auto L = Learn(kT, Pulse());
        const auto w = Wiggle();
        EXPECT_EQ(Charge(kT, Add(Pulse(115.), w), L).flags, 0u); // still fits in the record
        EXPECT_TRUE(Charge(kT, Add(Pulse(122.), w), L).flags & kTruncated);
        EXPECT_EQ(Charge(kT, Add(Pulse(4.), w), L).flags, static_cast<unsigned>(kShortBaseline));
        EXPECT_EQ(Charge(kT, Add(Add(Pulse(), Pulse(70., 300.)), w), L).flags, static_cast<unsigned>(kExtraPulse));
        EXPECT_TRUE(Charge(kT, Add(Add(Pulse(), Pulse(30., 300.)), w), L).flags & (kOddShape | kExtraPulse));

        Trace s = Add(Pulse(), w);
        for (auto& x : s)
        {
            x = std::min(std::round(x), 300.);
        }
        EXPECT_EQ(Charge(kT, s, L).flags, static_cast<unsigned>(kSaturated));
    }

    TEST(testActafChargeGeneral, SingleSteps)
    {
        EXPECT_DOUBLE_EQ(NoiseOf({ 1., 2., 3., 4., 100. }), 1.4826); // not pulled by the outlier
        const Trace a = MovingAverage({ 0., 0., 3., 0., 0. }, 1., 3.);
        EXPECT_NEAR(a[0], 0., 1e-15);
        EXPECT_NEAR(a[1], 1., 1e-15);
        EXPECT_NEAR(a[3], 1., 1e-15);
        for (const double x : RoughBaseline(kT, Line(-5., 0.3)))
        {
            ASSERT_NEAR(x, 0., 1e-9);
        }
        // the small lobe at 2 belongs to the pulse if the quiet gap is shorter than nQuiet
        const Trace u{ 0., 0., 5., 0., 0., 0., 9., 0. };
        EXPECT_EQ(FindStart(u, 6, 1., 4), 2);
        EXPECT_EQ(FindStart(u, 6, 1., 3), 6);
        EXPECT_NEAR(NoiseInAbs(0., 2.), 2. * std::sqrt(2. / std::acos(-1.)), 1e-12); // pure noise
        EXPECT_NEAR(NoiseInAbs(100., 2.), 0., 1e-12);                                // clear signal
    }

    TEST(testActafChargeGeneral, BadInput)
    {
        const auto L = Learn(kT, Pulse());
        EXPECT_FALSE(Charge(Trace(10, 0.), Trace(10, 0.), L).ok);
        EXPECT_FALSE(Charge(Trace(kN, 0.), Pulse(), L).ok); // dt = 0
        EXPECT_FALSE(Charge(kT, Trace(100, 0.), L).ok);     // different lengths
        EXPECT_FALSE(Charge(kT, Pulse(), Channel()).ok);    // channel not learned
        EXPECT_FALSE(Learn(kT, Trace(kN, 0.)).ok);          // nothing to learn
    }

    TEST(testActafChargeGeneral, UniformInterface)
    {
        std::array<double, kN> trace{};
        const auto v = Add(Pulse(), Wiggle());
        std::copy(v.begin(), v.end(), trace.begin());
        const auto L = LearnUniform(Pulse(), kDt);
        EXPECT_EQ(ChargeUniform(trace, kDt, L).chargeAbsCorr, Charge(kT, v, L).chargeAbsCorr);
    }
} // namespace
