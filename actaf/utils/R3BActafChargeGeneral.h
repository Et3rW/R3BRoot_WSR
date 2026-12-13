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
//
// Two-pass general pulse charge algorithm for ACTAF waveforms:
//
//   Channel ch = Learn(t, avg);        // once per channel on an average trace
//   Result  r  = Charge(t, v, ch);     // once per event
//
// Time t and all time parameters are in microseconds.

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace R3BActafChargeGeneral
{
    struct Params
    {
        double sgWidth = 1.25;  // Savitzky-Golay smoothing width (us)
        int sgOrder = 3;        // Savitzky-Golay polynomial order
        double nSigma = 5.0;    // pulse detection threshold in noise sigma
        double quiet = 1.5;     // quiet duration needed to locate pulse start (us)
        double pre = 1.0;       // integration margin before pulse start (us)
        double gap = 1.0;       // gap between front baseline window and pulse start (us)
        double frontMax = 18.0; // maximum length of front baseline window (us)
        double backFrac = 0.15; // fraction of record length for back baseline window
        double frontMin = 3.0;  // minimum front baseline length before flagging short (us)
        double tailFrac = 0.05; // peak fraction defining integration tail during Learn
        double shapeTol = 0.35; // relative tolerance on (area / peak) for odd-shape flag
    };

    struct Channel
    {
        bool ok = false;
        double polarity = 0.; // +1 or -1
        double width = 0.;    // main peak FWHM (us)
        double lead = 0.;     // t50 - t_start on the average trace (us)
        double duration = 0.; // integration duration after t50 (us)
        double ratio = 0.;    // nominal A0 / peak; <= 0 disables odd-shape check
    };

    enum class Baseline
    {
        kBoth,
        kFront,
        kConst
    };

    enum Flag : unsigned
    {
        kNoPulse = 1u << 0,
        kShortBaseline = 1u << 1,
        kTruncated = 1u << 2,
        kExtraPulse = 1u << 3,
        kSaturated = 1u << 4,
        kOddShape = 1u << 5
    };

    struct Result
    {
        bool ok = false;
        unsigned flags = 0u;
        double chargeSigned = std::numeric_limits<double>::quiet_NaN();
        double chargeAbs = std::numeric_limits<double>::quiet_NaN();
        double chargeAbsCorr = std::numeric_limits<double>::quiet_NaN();
        double peak = std::numeric_limits<double>::quiet_NaN();
        double t50 = std::numeric_limits<double>::quiet_NaN();
        double tStart = std::numeric_limits<double>::quiet_NaN();
        double tStop = std::numeric_limits<double>::quiet_NaN();
        double slope = std::numeric_limits<double>::quiet_NaN();     // baseline = slope * (t - t50) + intercept
        double intercept = std::numeric_limits<double>::quiet_NaN(); // kConst sets slope = 0
    };

    // ----- single steps -----
    double NoiseOf(const std::vector<double>& x);
    std::vector<double> MovingAverage(const std::vector<double>& v, double dt, double width);
    std::vector<double> RoughBaseline(const std::vector<double>& t, const std::vector<double>& v, int nb = 40);
    std::pair<double, double> HalfHeight(const std::vector<double>& t, const std::vector<double>& u, int ip);
    int FindStart(const std::vector<double>& u, int ip, double level, int nQuiet);
    double NoiseInAbs(double u, double s0);
    std::vector<double> NoiseInAbs(const std::vector<double>& u, double s0);

    bool FindPulse(const std::vector<double>& t,
                   const std::vector<double>& v,
                   const Channel& ch,
                   const Params& p,
                   std::vector<double>& u,
                   std::vector<double>& b,
                   double& sigma,
                   int& ip);

    void FindWindow(const std::vector<double>& t,
                    const std::vector<double>& u,
                    int ip,
                    double sigma,
                    const Channel& ch,
                    const Params& p,
                    double& t50,
                    double& t0,
                    double& tStart,
                    double& tStop);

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
                                    std::vector<std::uint8_t>& front);

    void Check(const std::vector<double>& t,
               const std::vector<double>& v,
               const std::vector<double>& b,
               const Channel& ch,
               double t0,
               double tStop,
               const Params& p,
               unsigned& flags);

    // ----- whole chain -----
    Channel Learn(const std::vector<double>& t, const std::vector<double>& avg, const Params& p = Params());

    Result Charge(const std::vector<double>& t,
                  const std::vector<double>& v,
                  const Channel& ch,
                  Baseline baseline = Baseline::kBoth,
                  const Params& p = Params());

    // Uniformly sampled trace (t_i = i * dt).
    template <class Cont>
    Channel LearnUniform(const Cont& trace, double dt, const Params& p = Params())
    {
        std::vector<double> v(trace.begin(), trace.end());
        std::vector<double> t(v.size());
        for (std::size_t i = 0; i < t.size(); ++i)
        {
            t[i] = static_cast<double>(i) * dt;
        }
        return Learn(t, v, p);
    }

    template <class Cont>
    Result ChargeUniform(const Cont& trace,
                         double dt,
                         const Channel& ch,
                         Baseline baseline = Baseline::kBoth,
                         const Params& p = Params())
    {
        std::vector<double> v(trace.begin(), trace.end());
        std::vector<double> t(v.size());
        for (std::size_t i = 0; i < t.size(); ++i)
        {
            t[i] = static_cast<double>(i) * dt;
        }
        return Charge(t, v, ch, baseline, p);
    }
} // namespace R3BActafChargeGeneral
