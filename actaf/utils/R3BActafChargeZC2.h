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
// Pulse charge as used for the ACTAF preamplifier gain matching:
//
//   Q = (1/R) * integral of |V(t)| dt,  from t10 (10 % of the peak, on the
//   rising edge) to ZC2 (second zero crossing after the peak),
//
// after two baseline corrections and Savitzky-Golay smoothing.
// Steps (each one is a separate function, so that it can be tested alone):
//
//   1. coarse baseline: mean of the first nPre samples, subtracted
//   2. coarse t10: walk back from the 90 % point until below 10 % of the peak
//   3. linear baseline a*t + b, fitted on two windows:
//        window 1 = [t10 - gap - L, t10 - gap),  window 2 = [t_end - L, t_end]
//      (L = windowLength, or windowFrac * record length if windowLength <= 0)
//   4. Savitzky-Golay smoothing (same result as scipy savgol_filter, mode='interp')
//   5. refined t10: from the peak go back to the first sign change, then
//      interpolate the 10 % crossing; integration starts at the right sample
//   6. prominent extrema after the peak (same as scipy find_peaks with
//      prominence = promFrac * peak), for maxima and for minima
//   7. zero crossings: first sign change between consecutive extrema
//   8. end point: ZC2 if ZC1 lies in [t_peak, t_peak + zc1Factor*(t_peak - t10)]
//      and there are >= 2 crossings; otherwise the 2nd prominent minimum
//   9. trapezoidal integral of |V| from the rise sample to the end point;
//      (t_ZC2, 0) is appended only when the end point is a true ZC2
//
// Single noisy events: if the undershoot only just reaches zero, the noise
// decides whether the crossings exist and ZC2 jumps by several microseconds.
// With Params::fixedLength > 0 steps 6-8 are skipped and the integral ends at
// t10 + fixedLength, the same length for all events and pads. The length has to
// cover the pulses: 12 us suits the ACTAF pulses near the nominal drift voltage
// (checked with alpha-source events); lower voltages give longer pulses and need more.
//
// ----- History of the end point (please read before changing it again) -----
//
// Original definition, still the default (fixedLength <= 0):
//     Q = (1/R) * integral_{t10}^{ZC2} |V| dt,  2nd prominent minimum as fallback.
//     Made for bench data, where 100 traces are averaged first and the noise is
//     negligible. Keep it to reproduce the bench gain-matching factors.
// Current definition for single FADC events (fixedLength > 0):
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
        int nPre = 100;             // samples used for the coarse baseline
        double gap = 1.0;           // time between window 1 and the coarse t10
        double windowFrac = 0.15;   // baseline window length as a fraction of the record
        double windowLength = -1.;  // baseline window length in time units; > 0 overrides windowFrac
        int sgWindow = 51;          // Savitzky-Golay window (odd); <= 1 means no smoothing
        int sgOrder = 3;            // Savitzky-Golay polynomial order
        double promFrac = 0.01;     // minimum prominence of the extrema, fraction of the peak
        double zc1Factor = 7.0;     // ZC1 must be before t_peak + zc1Factor * (t_peak - t10)
        double R = 50.0;            // ohm
        double timeToSeconds = 1e-6; // time unit -> seconds
        double fixedLength = -1.;    // > 0: integrate from t10 to t10 + fixedLength instead of to ZC2

        // Values for the oscilloscope bench data (24 ns, 2000 samples, 48 us).
        static Params Oscilloscope() { return Params{}; }

        // Same time scales converted to the ACTAF FADC (51.44 ns per bin, 2500 bins):
        // 2.4 us coarse baseline, 1 us gap, 7.2 us windows, 25-bin (1.29 us) smoothing.
        static Params FADC()
        {
            Params p;
            p.nPre = 47;
            p.windowLength = 7.2;
            p.sgWindow = 25;
            return p;
        }

        // FADC values with a fixed integration length (us), for single events.
        static Params FADCFixedLength(double length = 12.)
        {
            Params p = FADC();
            p.fixedLength = length;
            return p;
        }
    };

    enum class EndKind
    {
        kNone,
        kZC2,
        kSecondMinimum,
        kFixedLength
    };

    struct Result
    {
        bool ok = false;
        int error = 0; // 0 ok, 1 bad input, 2 baseline windows < 2 points, 3 no t10, 4 no end point,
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
        int nZeroCrossings = 0;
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
    std::vector<int> FindProminentPeaks(const std::vector<double>& x, double minProminence);
    std::vector<std::pair<double, int>> ZeroCrossings(const std::vector<double>& t,
                                                      const std::vector<double>& s,
                                                      const std::vector<int>& extrema);
    bool FindEndPoint(const std::vector<double>& t,
                      const std::vector<double>& s,
                      int peak,
                      double t10,
                      const Params& p,
                      EndKind& kind,
                      double& tEnd,
                      int& iEnd,
                      int& nZeroCrossings);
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
