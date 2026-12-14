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
// -----                     R3BActafChargeZC2                         -----
// -----          Created 10/12/26 by S. Wang                          -----
// -------------------------------------------------------------------------
//
// ACTAF pulse charge with a fixed integration length:
//
//   Q = (1/R) * integral of |V(t)| dt,  from t10 (10 % of the peak, on the
//   rising edge) to t10 + 12 us, the same length for all events and pads.
//
// The default values of Params are for ACTAF FADC traces (51.44 ns per sample,
// 2500 samples). The file keeps the name of its first version, which ended at ZC2.
// Steps (each one is a separate function, so that it can be tested alone):
//
//   0. polarity: the trace is multiplied by Params::polarity. Only positive pulses are
//      searched, so traces with negative pulses need polarity = -1. The caller has to
//      set it for each pad and kind of run.
//   1. coarse baseline: mean of the first nPre samples, subtracted
//   2. coarse t10: walk back from the 90 % point until below 10 % of the peak
//   3. linear baseline a*t + b, fitted on two windows:
//        window 1 = [t10 - gap - L, t10 - gap),  window 2 = [t_end - L, t_end]
//      (L = windowLength, or windowFrac * record length if windowLength <= 0)
//   4. Savitzky-Golay smoothing (same result as scipy savgol_filter, mode='interp')
//   5. refined t10: from the peak go back to the first sign change, then
//      interpolate the 10 % crossing; integration starts at the right sample
//   6. trapezoidal integral of |V| from the rise sample to t10 + fixedLength
//      (the last piece is interpolated)
//
// 12 us suits the ACTAF pulses near the nominal drift voltage (checked with
// alpha-source events); lower voltages give longer pulses and need more.
//
// ----- History of the end point (please read before changing it again) -----
//
// Original definition (no longer used; its code is kept below and in the .cxx, commented out):
//     Q = (1/R) * integral_{t10}^{ZC2} |V| dt,  ZC2 = second zero crossing after the peak,
//     2nd prominent minimum as fallback.
//     Made for bench data, where 100 traces are averaged first and the noise is negligible.
//     In single events the undershoot often only just reaches zero: the noise decides whether
//     the crossings exist, and ZC2 jumps by several microseconds.
// Current definition:
//     Q = (1/R) * integral_{t10}^{t10 + fixedLength} |V| dt
//
// Tried for single events and rejected:
//   - 3rd or 4th zero crossing: missing in many traces; what is found is mostly
//     noise, so the end point is even less stable than ZC2.
//   - end where the pulse falls below a fraction (5-50 %) of the peak: stable, but
//     only the main lobe is left and the linearity gets worse; with 30 % or more
//     the charge also depends on the pulse length.
//   - ZC2 of the average trace of each pad, then fixed for that pad: stable, but
//     pads integrate different lengths and the linearity does not improve.
//   - averaging groups of events before searching ZC2: removes the jumps caused by
//     noise, not those caused by the amplitude; impossible for physics events.
//   - ZC2 only if it lies in the first valley, otherwise the valley minimum: good for test
//     pulses, but alpha pulses have no such valley. Small dips made by the noise are taken
//     for it and the integral stops too early, mainly for long pulses (low drift voltage).
//   - 10 us or less: enough for the test pulses, but cuts the tail of the longer
//     alpha pulses and widens their charge distribution.
//   - long fixed length (about 20 us): also linear, but includes the next pulse
//     when it follows within that time.
// Known limits of the fixed length: pulses closer than fixedLength are not
// separated, long pulses at low drift voltage are cut, and |V| adds a positive
// bias from the noise for very small pulses.
//
// Units: t and the time parameters (gap, windowLength) in the same unit
// (default: microseconds); timeToSeconds converts that unit to seconds.
// With V in volts and R in ohms the charge is in coulombs. For gain
// matching only ratios matter, so ADC units and R = 1 are fine as well.
//
// Note: |V| makes single noisy pulses biased upwards (noise below zero is
// counted as positive). Charge() therefore also returns the signed integral.

#pragma once

#include <cstddef>
#include <utility>
#include <vector>

namespace R3BActafChargeZC2
{
    struct Params
    {
        int nPre = 47;              // samples used for the coarse baseline (2.4 us)
        double gap = 1.0;           // time between window 1 and the coarse t10
        double windowFrac = 0.15;   // baseline window length as a fraction of the record
        double windowLength = 7.2;  // baseline window length in time units; > 0 overrides windowFrac
        int sgWindow = 25;          // Savitzky-Golay window (odd, 1.29 us); <= 1 means no smoothing
        int sgOrder = 3;            // Savitzky-Golay polynomial order
        // double promFrac = 0.01;     // (ZC2) minimum prominence of the extrema, fraction of the peak
        // double zc1Factor = 7.0;     // (ZC2) ZC1 must be before t_peak + zc1Factor * (t_peak - t10)
        double R = 50.0;            // ohm
        double timeToSeconds = 1e-6; // time unit -> seconds
        double fixedLength = 12.;    // integrate from t10 to t10 + fixedLength
        double polarity = 1.;        // -1 for negative pulses

        // Default values (ACTAF FADC) with the polarity of the pad.
        static Params FADC(double padPolarity = 1.)
        {
            Params p;
            p.polarity = padPolarity;
            return p;
        }

        // Same method with the sampling of the oscilloscope bench data (24 ns, 2000 samples, 48 us).
        static Params Oscilloscope()
        {
            Params p;
            p.nPre = 100;
            p.windowLength = -1.;
            p.sgWindow = 51;
            return p;
        }
    };

    enum class EndKind
    {
        kNone,
        // kZC2,           // (ZC2)
        // kSecondMinimum, // (ZC2)
        kFixedLength
    };

    struct Result
    {
        bool ok = false;
        int error = 0; // 0 ok, 1 bad input, 2 baseline windows < 2 points, 3 no t10, 4 not used (was: no ZC2),
                       // 5 record ends before t10 + fixedLength
        double coarseBaseline = 0.;
        int coarseT10Index = -1;
        double slope = 0.;     // linear baseline a*t + b
        double intercept = 0.;
        int nBaseline = 0;     // samples in the two baseline windows
        int peak = -1;         // index of the maximum of the smoothed trace
        double vPeak = 0.;
        double t10 = 0.;
        int rise = -1;         // first sample of the integration
        EndKind kind = EndKind::kNone;
        double tEnd = 0.;
        int iEnd = -1;         // last sample of the integration
        // int nZeroCrossings = 0; // (ZC2)
        double charge = 0.;       // (1/R) * integral of |V|
        double chargeSigned = 0.; // (1/R) * integral of V, same limits
    };

    // ----- single steps -----
    double MeanOfFirst(const std::vector<double>& v, int n);
    int CoarseT10Index(const std::vector<double>& v0);
    bool FitTwoWindowBaseline(const std::vector<double>& t,
                              const std::vector<double>& v0,
                              int idx10,
                              const Params& p,
                              double& a,
                              double& b,
                              int& n);
    std::vector<double> SavitzkyGolay(const std::vector<double>& v, int window, int order);
    bool FindT10(const std::vector<double>& t, const std::vector<double>& s, int peak, double& t10, int& rise);
    // Used only by the original end point (ZC2), see "History":
    // std::vector<int> FindProminentPeaks(const std::vector<double>& x, double minProminence);
    // std::vector<std::pair<double, int>> ZeroCrossings(const std::vector<double>& t,
    //                                                   const std::vector<double>& s,
    //                                                   const std::vector<int>& extrema);
    // bool FindEndPoint(const std::vector<double>& t,
    //                   const std::vector<double>& s,
    //                   int peak,
    //                   double t10,
    //                   const Params& p,
    //                   EndKind& kind,
    //                   double& tEnd,
    //                   int& iEnd,
    //                   int& nZeroCrossings);
    std::pair<double, double> Integrate(const std::vector<double>& t,
                                        const std::vector<double>& s,
                                        int rise,
                                        EndKind kind,
                                        double tEnd,
                                        int iEnd,
                                        const Params& p);

    // ----- whole chain -----
    // smoothed (optional): receives the baseline-corrected, smoothed trace.
    Result Charge(const std::vector<double>& t,
                  const std::vector<double>& v,
                  const Params& p = Params(),
                  std::vector<double>* smoothed = nullptr);

    // Uniformly sampled trace (e.g. R3BActafMappedData::GetTrace()), t_i = i * dt.
    template <class Cont>
    Result ChargeUniform(const Cont& trace,
                         double dt,
                         const Params& p = Params(),
                         std::vector<double>* smoothed = nullptr)
    {
        std::vector<double> v(trace.begin(), trace.end());
        std::vector<double> t(v.size());
        for (std::size_t i = 0; i < t.size(); ++i)
        {
            t[i] = static_cast<double>(i) * dt;
        }
        return Charge(t, v, p, smoothed);
    }
} // namespace R3BActafChargeZC2
