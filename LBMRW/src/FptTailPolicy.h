/*
 * This file is part of LBMRW, a module of the MultiscaleFlow-X open source platform.
 * Copyright (c) 2026 Jiangjiang Wang and Sergio Torres
 * Authors: Jiangjiang Wang and Sergio Torres
 */

#ifndef JFM_FPT_TAIL_POLICY_H
#define JFM_FPT_TAIL_POLICY_H

#include <cstddef>
#include <stdexcept>

namespace PeriodicRW
{
// The stopping rule counts steps since the last downstream exit.
// Intervals are measured in frames or in steps, independently of batch size.
class FptTailPolicy
{
public:
    FptTailPolicy(std::size_t injected, std::size_t frameSteps,
                  std::size_t smallTailFrames=5, std::size_t largeTailFrames=10,
                  std::size_t minimumRightExits=0,
                  std::size_t quietIntervalSteps=0,
                  std::size_t quietIntervals=0)
        : N(injected), FrameSteps(frameSteps), SmallFrames(smallTailFrames),
          LargeFrames(largeTailFrames), MinimumRightExits(minimumRightExits),
          QuietIntervalSteps(quietIntervalSteps), QuietIntervals(quietIntervals)
    {
        if (!N || !FrameSteps || !SmallFrames || !LargeFrames)
            throw std::invalid_argument("invalid FPT tail policy");
        if (MinimumRightExits > N ||
            ((MinimumRightExits || QuietIntervalSteps || QuietIntervals) &&
             (!MinimumRightExits || !QuietIntervalSteps || !QuietIntervals)))
            throw std::invalid_argument("invalid custom FPT tail policy");
    }

    const char *Observe(std::size_t step, std::size_t right, std::size_t lost)
    {
        if (step < LastStep || right < LastRight || lost < LastLost ||
            right > N || lost > N-right)
            throw std::runtime_error("inconsistent FPT progress counters");
        const bool progress = right > LastRight;
        LastStep=step; LastRight=right; LastLost=lost;
        const std::size_t pending=N-right-lost;
        if (MinimumRightExits)
        {
            // Start the quiet interval only after the minimum number of downstream exits.
            if (right < MinimumRightExits) return nullptr;
            if (!CustomArmed || progress) { CustomArmed=true; CustomSince=step; }
            if (step >= CustomSince &&
                (step-CustomSince)/QuietIntervalSteps >= QuietIntervals)
                return "pe1_30000_exit_3x10m_quiet";
            return nullptr;
        }
        if (!pending) return "all_particles_terminal";
        // Integer division implements <= 0.1% and <= 0.5% without rounding
        // up a threshold for small test ensembles.
        Update(Small, pending <= N/1000, progress, step);
        Update(Large, pending <= N/200, progress, step);
        if (Elapsed(Small,step)/FrameSteps >= SmallFrames)
            return "tail_0p1pct_quiet_5_frames";
        if (Elapsed(Large,step)/FrameSteps >= LargeFrames)
            return "tail_0p5pct_quiet_10_frames";
        return nullptr;
    }

    std::size_t SmallQuietSteps(std::size_t step) const { return Elapsed(Small,step); }
    std::size_t LargeQuietSteps(std::size_t step) const { return Elapsed(Large,step); }
    std::size_t CustomQuietSteps(std::size_t step) const
    { return CustomArmed && step >= CustomSince ? step-CustomSince : 0; }

private:
    struct Window { bool Armed=false; std::size_t Since=0; };
    std::size_t N, FrameSteps, SmallFrames, LargeFrames;
    std::size_t MinimumRightExits, QuietIntervalSteps, QuietIntervals;
    std::size_t LastStep=0, LastRight=0, LastLost=0;
    Window Small, Large;
    bool CustomArmed=false;
    std::size_t CustomSince=0;

    static void Update(Window &w, bool inTail, bool progress, std::size_t step)
    {
        if (!inTail) { w.Armed=false; return; }
        if (!w.Armed || progress) { w.Armed=true; w.Since=step; }
    }
    static std::size_t Elapsed(const Window &w, std::size_t step)
    { return w.Armed && step >= w.Since ? step-w.Since : 0; }
};
} // namespace PeriodicRW
#endif
