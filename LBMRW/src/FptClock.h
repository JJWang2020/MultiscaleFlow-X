/*
 * This file is part of LBMRW, a module of the MultiscaleFlow-X open source platform.
 * Copyright (c) 2026 Jiangjiang Wang and Sergio Torres
 * Authors: Jiangjiang Wang and Sergio Torres
 */

#ifndef JFM_FPT_CLOCK_H
#define JFM_FPT_CLOCK_H

#ifdef __CUDACC__
#define JFM_CLOCK_HD __host__ __device__
#else
#define JFM_CLOCK_HD
#endif

namespace PeriodicRW {
// Per-particle clocks, in lattice time. EntryTime=-1 means never entered.
struct ResidenceClock {
    double EntryTime = -1.0;
    double OccupationTime = 0.0;
    unsigned long long BufferReturns = 0;
};

// Integrate a straight numerical trajectory segment across [coreIn, coreOut).
// This is crossing interpolation of the discrete RW trajectory, not a
// Brownian-bridge reconstruction of crossings within a timestep.
JFM_CLOCK_HD inline void AdvanceResidenceClock(ResidenceClock &clock,
    double x0, double x1, double t0, double duration,
    double coreIn, double coreOut)
{
    if (x0 >= coreIn && x0 < coreOut && clock.EntryTime < 0.0)
        clock.EntryTime = t0;
    if (x1 < coreIn && x0 >= coreIn && clock.EntryTime >= 0.0)
        ++clock.BufferReturns;
    const double dx = x1 - x0;
    if (dx == 0.0) {
        if (x0 >= coreIn && x0 < coreOut)
            clock.OccupationTime += duration;
        return;
    }
    double a = (coreIn - x0) / dx;
    double b = (coreOut - x0) / dx;
    if (a > b) { const double tmp = a; a = b; b = tmp; }
    if (a < 0.0) a = 0.0;
    if (b > 1.0) b = 1.0;
    if (b <= a) return;
    if (clock.EntryTime < 0.0) clock.EntryTime = t0 + a * duration;
    clock.OccupationTime += (b - a) * duration;
}
} // namespace PeriodicRW
#undef JFM_CLOCK_HD
#endif
