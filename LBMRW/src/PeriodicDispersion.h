/*
 * This file is part of LBMRW, a module of the MultiscaleFlow-X open source platform.
 * Copyright (c) 2026 Jiangjiang Wang and Sergio Torres
 * Authors: Jiangjiang Wang and Sergio Torres
 */

// Random walk on a lattice with nodes at index*Dx.
// Coordinate wrapping does not contribute to particle displacement.
#ifndef JFM_PERIODIC_DISPERSION_H
#define JFM_PERIODIC_DISPERSION_H

#include "FptClock.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace PeriodicRW
{
typedef std::array<double, 3> Vector;

// StopOnFirstExit reinjects particles crossing x=0 and stops at the first
// outlet crossing. Transverse boundaries are periodic. In direct periodic
// mode, a particle that has crossed the inlet cannot count as a direct exit.
enum class BoundaryMode
{
    Periodic = 0,
    StopOnFirstExit = 1,
    StopOnDirectExitPeriodic = 2,
    // StopOnAllExit records right exits and losses at the left boundary
    // until all particles have left the domain.
    StopOnAllExit = 3
};

inline bool IsFirstExitMode(BoundaryMode mode)
{
    return mode == BoundaryMode::StopOnFirstExit ||
           mode == BoundaryMode::StopOnDirectExitPeriodic;
}

inline const char *BoundaryModeName(BoundaryMode mode)
{
    if (mode == BoundaryMode::Periodic) return "periodic";
    if (mode == BoundaryMode::StopOnFirstExit) return "stop_on_first_exit";
    if (mode == BoundaryMode::StopOnDirectExitPeriodic) return "stop_on_direct_exit_periodic";
    return "stop_on_all_exit";
}

inline void Require(bool ok, const std::string &message)
{
    if (!ok) throw std::runtime_error("PeriodicRW: " + message);
}

inline std::ofstream Output(const std::string &path)
{
    std::ofstream out(path.c_str());
    Require(bool(out), "cannot create " + path);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << std::setprecision(17);
    return out;
}

// Each particle has a separate random number stream independent of Nproc.
struct RandomState
{
    uint64_t State = 0;
    uint64_t Next()
    {
        uint64_t z = (State += UINT64_C(0x9e3779b97f4a7c15));
        z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
        return z ^ (z >> 31);
    }
    double Uniform()
    {
        return (double(Next() >> 12) + 0.5) / 4503599627370496.0;
    }
    Vector Normal(size_t dim)
    {
        const double pi = 3.14159265358979323846;
        double r = std::sqrt(-2.0 * std::log(Uniform()));
        double a = 2.0 * pi * Uniform();
        Vector v = {{r * std::cos(a), r * std::sin(a), 0.0}};
        if (dim == 3)
        {
            r = std::sqrt(-2.0 * std::log(Uniform()));
            a = 2.0 * pi * Uniform();
            v[2] = r * std::cos(a);
        }
        return v;
    }
};

struct Grid
{
    size_t Dim = 2;
    std::array<size_t, 3> N = {{0, 0, 1}};
    double Dx = 1.0;
    Vector Origin = {{0.0, 0.0, 0.0}};
    std::vector<unsigned char> Solid;
    std::vector<double> SolidVolume; // Domain::Vs; empty grids use the binary mask
    std::vector<Vector> Velocity;

    size_t Index(int64_t x, int64_t y, int64_t z) const
    {
        int64_t p[3] = {x, y, z};
        for (size_t d = 0; d < 3; ++d)
        {
            p[d] %= int64_t(N[d]);
            if (p[d] < 0) p[d] += int64_t(N[d]);
        }
        return size_t(p[0]) + N[0] * (size_t(p[1]) + N[1] * size_t(p[2]));
    }
    double Length(size_t d) const { return N[d] * Dx; }
    void Validate() const
    {
        Require(Dim == 2 || Dim == 3, "Dim must be 2 or 3");
        Require(std::isfinite(Dx) && Dx > 0.0, "invalid Dx");
        Require(N[0] > 0 && N[1] > 0 && N[2] > 0, "empty grid");
        Require(Dim == 3 || N[2] == 1, "2D requires Nz=1");
        Require(N[0] <= size_t(INT32_MAX) && N[1] <= size_t(INT32_MAX) &&
                N[2] <= size_t(INT32_MAX), "grid extent too large");
        Require(N[0] <= SIZE_MAX / N[1] && N[0]*N[1] <= SIZE_MAX / N[2], "grid overflow");
        Require(Solid.size() == N[0]*N[1]*N[2] && Velocity.size() == Solid.size(),
                "grid array sizes differ");
        Require(SolidVolume.empty() || SolidVolume.size() == Solid.size(), "Vs array size differs");
        size_t pores = 0;
        for (size_t i = 0; i < Solid.size(); ++i)
        {
            Require(Solid[i] <= 1, "mask must be binary");
            if (!SolidVolume.empty())
                Require(std::isfinite(SolidVolume[i]) && SolidVolume[i] >= 0.0 && SolidVolume[i] <= 1.0,
                        "invalid solid volume fraction");
            if (!Solid[i]) ++pores;
            for (size_t d = 0; d < Dim; ++d)
                Require(std::isfinite(Velocity[i][d]), "non-finite flow velocity");
        }
        Require(pores > 0, "no pore voxels");
    }
    std::array<int64_t, 3> Cell(const Vector &p) const
    {
        // Round to the nearest node and wrap indices at periodic boundaries.
        std::array<int64_t, 3> cell = {{0,0,0}};
        for (size_t d = 0; d < Dim; ++d)
        {
            double r = std::fmod(p[d], Length(d));
            if (r < 0.0) r += Length(d);
            cell[d] = int64_t(std::round(r/Dx)) % int64_t(N[d]);
        }
        return cell;
    }
    bool IsSolid(const Vector &p) const
    {
        const auto cell = Cell(p);
        return Solid[Index(cell[0],cell[1],cell[2])] != 0;
    }
    Vector Wrap(Vector p) const
    {
        for (size_t d = 0; d < Dim; ++d)
        {
            p[d] = std::fmod(p[d], Length(d));
            if (p[d] < 0.0) p[d] += Length(d);
            if (p[d] >= Length(d)) p[d] = 0.0;
        }
        if (Dim == 2) p[2] = 0.0;
        return p;
    }
    Vector WrapTransverse(Vector p) const
    {
        for (size_t d = 1; d < Dim; ++d)
        {
            p[d] = std::fmod(p[d], Length(d));
            if (p[d] < 0.0) p[d] += Length(d);
            if (p[d] >= Length(d)) p[d] = 0.0;
        }
        if (Dim == 2) p[2] = 0.0;
        return p;
    }
    bool SurfaceNormalAt(const std::array<int64_t,3> &cell, Vector &normal) const
    {
        // Same D2Q9/D3Q15 weighted gradient, central-difference fallback,
        // morphological fallback and final -gradient normalization as Domain.
        static const int c2[9][3] = {{0,0,0},{1,0,0},{0,1,0},{-1,0,0},{0,-1,0},
                                      {1,1,0},{-1,1,0},{-1,-1,0},{1,-1,0}};
        static const int c3[15][3] = {{0,0,0},{1,0,0},{-1,0,0},{0,1,0},{0,-1,0},
            {0,0,1},{0,0,-1},{1,1,1},{-1,-1,-1},{1,1,-1},{-1,-1,1},
            {1,-1,1},{-1,1,-1},{1,-1,-1},{-1,1,1}};
        const auto gamma = [&](int64_t x, int64_t y, int64_t z)
        {
            const size_t i = Index(x,y,z);
            return SolidVolume.empty() ? double(Solid[i]) : SolidVolume[i];
        };
        const auto norm = [](const Vector &v) { return std::sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]); };
        Vector gradient = {{0,0,0}};
        const size_t count = Dim == 2 ? 9 : 15;
        for (size_t k = 1; k < count; ++k)
        {
            const int *direction = Dim == 2 ? c2[k] : c3[k];
            const double weight = Dim == 2 ? (k < 5 ? 1.0/9 : 1.0/36) : (k < 7 ? 1.0/9 : 1.0/72);
            const double value = gamma(cell[0]+direction[0],cell[1]+direction[1],cell[2]+direction[2]);
            for (size_t d=0; d<Dim; ++d) gradient[d] += direction[d]*weight*value;
        }
        double magnitude = norm(gradient);
        if (magnitude < 1.e-12)
        {
            for (size_t d=0; d<Dim; ++d)
            {
                auto plus=cell, minus=cell; ++plus[d]; --minus[d];
                gradient[d]=.5*(gamma(plus[0],plus[1],plus[2])-gamma(minus[0],minus[1],minus[2]));
            }
            magnitude=norm(gradient);
        }
        if (magnitude < 1.e-12)
        {
            Vector m={{0,0,0}};
            const double center=gamma(cell[0],cell[1],cell[2]);
            for (size_t k=1; k<count; ++k)
            {
                const int *direction=Dim==2 ? c2[k] : c3[k];
                const double value=gamma(cell[0]+direction[0],cell[1]+direction[1],cell[2]+direction[2]);
                for(size_t d=0; d<Dim; ++d) m[d]+=(center-value)*direction[d];
            }
            const double mn=norm(m);
            if(mn>1.e-12) { gradient=m; magnitude=mn; }
        }
        if (!std::isfinite(magnitude) || magnitude == 0.0) return false;
        for(size_t d=0; d<3; ++d) normal[d]=-gradient[d]/magnitude;
        return true;
    }
    Vector Interpolate(const Vector &p) const
    {
        int64_t lo[3] = {0, 0, 0};
        double w[3] = {0.0, 0.0, 0.0};
        for (size_t d = 0; d < Dim; ++d)
        {
            const double r = p[d]/Dx;
            lo[d] = int64_t(std::floor(r));
            w[d] = r - double(lo[d]);
        }
        Vector v = {{0.0, 0.0, 0.0}};
        for (int z = 0; z < (Dim == 3 ? 2 : 1); ++z)
        for (int y = 0; y < 2; ++y)
        for (int x = 0; x < 2; ++x)
        {
            const size_t i = Index(lo[0]+x, lo[1]+y, lo[2]+z);
            const double a = (x ? w[0] : 1.0-w[0]) * (y ? w[1] : 1.0-w[1]) *
                             (Dim == 3 ? (z ? w[2] : 1.0-w[2]) : 1.0);
            for (size_t d = 0; d < Dim; ++d) v[d] += a * Velocity[i][d];
        }
        return v;
    }
    uint64_t Fingerprint() const
    {
        uint64_t h = UINT64_C(14695981039346656037);
        auto add = [&](const void *p, size_t n)
        {
            const unsigned char *q = static_cast<const unsigned char *>(p);
            for (size_t j = 0; j < n; ++j) { h ^= q[j]; h *= UINT64_C(1099511628211); }
        };
        add(&Dim, sizeof(Dim)); add(N.data(), sizeof(size_t)*3); add(&Dx, sizeof(Dx));
        add(Origin.data(), sizeof(double)*3);
        add(Solid.data(), Solid.size());
        const size_t vsSize = SolidVolume.size(); add(&vsSize, sizeof(vsSize));
        if (vsSize) add(SolidVolume.data(), vsSize*sizeof(double));
        for (size_t i = 0; i < Velocity.size(); ++i) add(Velocity[i].data(), sizeof(double)*3);
        return h;
    }
};

struct Config
{
    std::string GeometryTag = "unspecified";
    size_t NumParticles = 50000;
    size_t NumGroups = 16;
    uint64_t Seed = 20261009;
    double Dm = 0.01;
    double MaxDt = 1.0;
    double CellStep = 0.2;       // caps max advection and per-axis Brownian RMS
    double Uref = 0.01;         // tau_adv = Lperiod/Uref; never inferred from Pe
    double SampleTau = 0.25;
    // If nonzero, the stop-on-first-exit driver samples after this many
    // actual integration steps.  Zero keeps the historical tau-based clock.
    uint64_t SampleEverySteps = 0;
    double WindowTau = 10.0;
    double MinTimeTau = 10.0;
    double MaxTimeTau = 1000.0;
    uint64_t MaxSteps = UINT64_C(1000000000);
    double MaxWallSeconds = 0.0; // zero disables wall-clock limit
    size_t StableWindows = 4;
    size_t ConfirmWindows = 2;
    double MinR2 = 0.995;
    double SlopeTolerance = 0.05;
    double AlphaTolerance = 0.05; // auxiliary Fickian check: 0.95 <= alpha <= 1.05
    double MaxRelativeCI = 0.10;
    size_t MaxProbeSamples = 1000000; // diagnostic cap; not a collision limit
    bool FluxWeighted = true;
    bool UniformVolume = false;
    BoundaryMode Boundary = BoundaryMode::Periodic;
    // CUDA StopOnAllExit only: measure within the core but keep inlet buffer.
    // CoreOutletX=0 retains the full-grid outlet for existing callers.
    double CoreInletX = 0.0;
    double CoreOutletX = 0.0;
    std::vector<double> FPTPeriods = {1, 2, 4, 8, 16, 32, 64};
    std::string ResumeFile;

    // Limits may change on restart; dynamics/statistics settings must not change.
    std::string Signature() const
    {
        std::ostringstream s;
        s << "legacy_pure_reflect_v3 " << GeometryTag << ' ' << std::setprecision(17) << NumParticles << ' ' << NumGroups << ' ' << Seed << ' '
          << Dm << ' ' << MaxDt << ' ' << CellStep << ' ' << Uref << ' ' << SampleTau << ' '
          << SampleEverySteps << ' '
          << WindowTau << ' ' << MinTimeTau << ' ' << StableWindows << ' ' << ConfirmWindows << ' '
          << MinR2 << ' ' << SlopeTolerance << ' ' << AlphaTolerance << ' ' << MaxRelativeCI << ' ' << MaxProbeSamples << ' '
          << FluxWeighted << ' ' << UniformVolume;
        if (Boundary != BoundaryMode::Periodic)
            s << " boundary=" << BoundaryModeName(Boundary);
        for (double x : FPTPeriods) s << ' ' << x;
        return s.str();
    }
    void Validate() const
    {
        Require(NumGroups >= 4 && NumParticles / NumGroups >= 20, "need >=4 groups and >=20 particles/group");
        Require(NumParticles <= size_t(INT64_MAX), "too many particles");
        Require(std::isfinite(Dm) && Dm >= 0.0, "invalid Dm");
        const double positive[] = {MaxDt, CellStep, Uref, SampleTau, WindowTau, MaxTimeTau,
                                   SlopeTolerance, AlphaTolerance, MaxRelativeCI};
        for (double v : positive) Require(std::isfinite(v) && v > 0.0, "invalid positive setting");
        Require(std::isfinite(MinTimeTau) && MinTimeTau >= 0.0 &&
                std::isfinite(MaxWallSeconds) && MaxWallSeconds >= 0.0, "invalid time limit");
        Require(MinR2 > 0.0 && MinR2 <= 1.0 && CellStep <= 0.5, "invalid R2 or CellStep");
        Require(Boundary == BoundaryMode::Periodic || Boundary == BoundaryMode::StopOnFirstExit ||
                Boundary == BoundaryMode::StopOnDirectExitPeriodic ||
                Boundary == BoundaryMode::StopOnAllExit, "invalid boundary mode");
        Require(SampleEverySteps == 0 || IsFirstExitMode(Boundary),
                "step-based sampling is only supported for first-exit modes");
        Require(StableWindows >= 4 && ConfirmWindows >= 2 && MaxSteps > 0 && MaxProbeSamples > 0,
                "need >=4 candidate windows, >=2 confirmation windows, and positive limits");
        const double n = WindowTau / SampleTau;
        Require(n >= 12 && std::abs(n - std::round(n)) < 1.e-8, "WindowTau must be >=12 integer sample intervals");
        double prev = 0.0;
        for (double x : FPTPeriods)
        {
            Require(std::isfinite(x) && x > prev, "FPT periods must be positive and strictly increasing");
            prev = x;
        }
    }
};

struct Particle
{
    Vector Pos = {{0.0, 0.0, 0.0}};
    double InitialX = 0.0;
    long double Displacement = 0.0L; // signed physical increments, excluding coordinate wraps
    int64_t Winding = 0;
    uint64_t Forward = 0, Backward = 0;
    RandomState RNG;
    bool HitSolid = false;
    Vector HitPoint = {{0,0,0}};
    std::array<int64_t,3> HitCell = {{0,0,0}};
    double L3 = 0.0;
    uint64_t Collisions = 0;
    size_t NextFPT = 0;
    std::vector<double> FPT;
    bool Exited = false;
    // In StopOnAllExit mode, positive ExitTime means right/core exit and
    // negative ExitTime means loss at the full-domain left boundary.
    double ExitTime = std::numeric_limits<double>::quiet_NaN();
    // In StopOnDirectExitPeriodic mode this records whether the particle has
    // ever crossed the inlet seam x=0 before reaching the outlet seam.
    bool HadInletWrap = false;
    ResidenceClock Residence;
};

// Scan the Euler-Maruyama step up to the first solid voxel. HitSolid
// marks a pending reflection, which Advance() resolves before the next
// free step. Displacement and passage times use the signed increment
// before periodic wrapping.
inline bool Move(const Grid &g, Particle &p, Vector rem, double time, double dt,
                 const Config &cfg)
{
    Require(cfg.Boundary != BoundaryMode::StopOnAllExit,
            "StopOnAllExit with core clocks is supported by the CUDA engine only");
    if (p.Exited) return true;
    const bool openX = cfg.Boundary == BoundaryMode::StopOnFirstExit;
    const bool directPeriodic = cfg.Boundary == BoundaryMode::StopOnDirectExitPeriodic;
    const double Lx = g.Length(0);
    const auto applyBoundary = [&](Vector q)
    {
        return openX ? g.WrapTransverse(q) : g.Wrap(q);
    };
    const auto norm = [](const Vector &v)
    {
        return std::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
    };
    const auto fallbackNormal = [&](const std::array<int64_t,3> &cell,
                                    const Vector &point)
    {
        Vector n = {{0.0, 0.0, 0.0}};
        for (size_t d=0; d<g.Dim; ++d)
        {
            double q = point[d] - double(cell[d])*g.Dx;
            const double L = g.Length(d);
            if (q > 0.5*L) q -= L;
            if (q < -0.5*L) q += L;
            n[d] = q;
        }
        double nrm = norm(n);
        if (nrm < 1.e-12) { n = {{0.0,0.0,0.0}}; n[0] = 1.0; nrm = 1.0; }
        for (size_t d=0; d<g.Dim; ++d) n[d] /= nrm;
        return n;
    };
    const auto addIncrement = [&](double dx, double t0, double duration,
                                  bool countPeriodicWrap = true)
    {
        const double unwrappedX = p.Pos[0] + dx;
        if (countPeriodicWrap && !openX)
        {
            const int64_t wraps = int64_t(std::floor(unwrappedX/g.Length(0)));
            if (wraps > 0)
            {
                p.Winding += wraps;
                p.Forward += uint64_t(wraps);
            }
            else if (wraps < 0)
            {
                p.Winding += wraps;
                p.Backward += uint64_t(-wraps);
            }
        }
        const long double before = p.Displacement;
        p.Displacement += dx;
        while (p.NextFPT < cfg.FPTPeriods.size() && dx > 0.0 &&
               p.Displacement >= cfg.FPTPeriods[p.NextFPT] * g.Length(0))
        {
            const long double target = cfg.FPTPeriods[p.NextFPT] * g.Length(0);
            const double fraction = std::max(0.0, std::min(1.0,
                double((target-before)/dx)));
            p.FPT[p.NextFPT++] = t0 + fraction * duration;
        }
    };
    const auto directExitAt = [&](const Vector &raw) -> bool
    {
        if (!directPeriodic || p.HadInletWrap || raw[0] < Lx) return false;
        const Vector wrapped = applyBoundary(raw);
        addIncrement(Lx-p.Pos[0], time, 0.0, false);
        p.Pos[0] = Lx; p.Pos[1] = wrapped[1]; p.Pos[2] = wrapped[2];
        p.Exited = true; p.ExitTime = time; p.HitSolid = false;
        return true;
    };

    // Resolve pending reflections before drawing the next increment.
    if (p.HitSolid)
    {
        const double l3 = std::max(p.L3, 1.e-12*g.Dx);
        Vector correction = {{0.0, 0.0, 0.0}};
        for (size_t d=0; d<g.Dim; ++d) correction[d] = p.Pos[d]-p.HitPoint[d];
        const double dn = norm(correction);
        if (dn > 1.e-12)
        {
            for (size_t d=0; d<g.Dim; ++d) correction[d] *= -l3/dn;
        }
        else
        {
            Vector normal = {{0.0, 0.0, 0.0}};
            if (!g.SurfaceNormalAt(p.HitCell, normal))
                normal = fallbackNormal(p.HitCell, p.HitPoint);
            for (size_t d=0; d<g.Dim; ++d) correction[d] = l3*normal[d];
        }
        Vector trial = p.HitPoint;
        for (size_t d=0; d<g.Dim; ++d) trial[d] += correction[d];
        double rawTrialX = trial[0];
        const Vector rawTrial = trial;
        if (directPeriodic && rawTrial[0] < 0.0) p.HadInletWrap = true;
        if (directExitAt(rawTrial)) return true;
        trial = applyBoundary(rawTrial);
        if (openX && trial[0] >= Lx)
        {
            addIncrement(Lx-p.Pos[0], time, 0.0);
            p.Pos[0] = Lx;
            p.Pos[1] = trial[1]; p.Pos[2] = trial[2];
            p.Exited = true; p.ExitTime = time;
            p.HitSolid = false;
            return true;
        }
        // Crossing the inlet is reinjection, not an exit event.
        if (openX && trial[0] < 0.0) trial[0] = 0.0;
        if (g.IsSolid(trial))
        {
            Vector normal = {{0.0, 0.0, 0.0}};
            if (!g.SurfaceNormalAt(p.HitCell, normal))
                normal = fallbackNormal(p.HitCell, p.HitPoint);
            double eps = std::max(1.e-4*g.Dx,
                                  1.e-2*std::sqrt(2.0*cfg.Dm*std::max(dt,1.e-30)));
            eps = std::min(eps, 0.1*g.Dx);
            for (int k=0; k<5; ++k)
            {
                trial = p.HitPoint;
                for (size_t d=0; d<g.Dim; ++d)
                {
                    correction[d] = (k+1)*eps*normal[d];
                    trial[d] += correction[d];
                }
                const Vector rawTrial = trial;
                rawTrialX = rawTrial[0];
                if (directPeriodic && rawTrial[0] < 0.0) p.HadInletWrap = true;
                if (directExitAt(rawTrial)) return true;
                trial = applyBoundary(rawTrial);
                if (openX && trial[0] >= Lx)
                {
                    addIncrement(Lx-p.Pos[0], time, 0.0);
                    p.Pos[0] = Lx;
                    p.Pos[1] = trial[1]; p.Pos[2] = trial[2];
                    p.Exited = true; p.ExitTime = time;
                    p.HitSolid = false;
                    return true;
                }
                // Crossing the inlet is reinjection, not an exit event.
                if (openX && trial[0] < 0.0) trial[0] = 0.0;
                if (!g.IsSolid(trial) || g.Cell(trial) != p.HitCell) break;
            }
        }
        // The correction takes no simulation time. A particle may remain in a
        // solid voxel after the last allowed push.
        addIncrement((openX ? trial[0] : rawTrialX)-p.Pos[0], time, 0.0);
        p.Pos = trial;
        p.HitSolid = false;
        ++p.Collisions;
        return true;
    }

    const double length = norm(rem);
    if (length == 0.0)
    {
        p.Pos = applyBoundary(p.Pos);
        return true;
    }
    if (!std::isfinite(length)) return false;
    const Vector direction = {{rem[0]/length, rem[1]/length, rem[2]/length}};
    const double dl = std::min(0.1*g.Dx, length/100.0);
    double pathLength = length;
    bool willExit = false;
    bool willReinject = false;
    if (openX)
    {
        if (direction[0] > 0.0 && p.Pos[0] + rem[0] >= Lx)
        {
            pathLength = std::max(0.0, (Lx-p.Pos[0])/direction[0]);
            willExit = true;
        }
        else if (direction[0] < 0.0 && p.Pos[0] + rem[0] <= 0.0)
        {
            pathLength = std::max(0.0, -p.Pos[0]/direction[0]);
            willReinject = true;
        }
    }
    else if (directPeriodic && !p.HadInletWrap)
    {
        if (direction[0] > 0.0 && p.Pos[0] + rem[0] >= Lx)
        {
            pathLength = std::max(0.0, (Lx-p.Pos[0])/direction[0]);
            willExit = true;
        }
        else if (direction[0] < 0.0 && p.Pos[0] + rem[0] <= 0.0)
        {
            pathLength = std::max(0.0, -p.Pos[0]/direction[0]);
            willReinject = true;
        }
    }
    double probe = dl;
    bool hit = false;
    std::array<int64_t,3> hitCell = {{0,0,0}};
    Vector hitPoint = p.Pos;
    size_t probes = 0;
    while (probe < pathLength)
    {
        if (++probes > cfg.MaxProbeSamples) return false;
        Vector q = p.Pos;
        for (size_t d=0; d<g.Dim; ++d) q[d] += direction[d]*probe;
        q = applyBoundary(q);
        hitCell = g.Cell(q);
        if (g.Solid[g.Index(hitCell[0],hitCell[1],hitCell[2])] != 0)
        {
            hit = true;
            hitPoint = q;
            break;
        }
        const double next = probe + dl;
        if (next <= probe) return false;
        probe = next;
    }

    if (hit)
    {
        const double travelled = std::min(probe, pathLength);
        if (directPeriodic && !p.HadInletWrap && direction[0] < 0.0 &&
            p.Pos[0] + direction[0]*travelled <= 0.0)
            p.HadInletWrap = true;
        hitPoint = p.Pos;
        for (size_t d=0; d<g.Dim; ++d) hitPoint[d] += direction[d]*travelled;
        hitPoint = applyBoundary(hitPoint);
        addIncrement(direction[0]*travelled, time,
                     dt*(travelled/length));
        p.Pos = hitPoint;
        p.HitPoint = hitPoint;
        p.HitCell = hitCell;
        const Vector vs = [&]()
        {
            Vector v = g.Interpolate(hitPoint);
            for (size_t d=0; d<g.Dim; ++d) v[d] *= 0.1;
            return v;
        }();
        Vector leave = vs;
        const Vector noise = p.RNG.Normal(g.Dim);
        const double amplitude = std::sqrt(2.0*cfg.Dm*dt);
        for (size_t d=0; d<g.Dim; ++d) leave[d] = leave[d]*dt + amplitude*noise[d];
        p.L3 = norm(leave);
        p.HitSolid = true;
        return true;
    }

    if (openX && willReinject)
    {
        const double fraction = pathLength/length;
        Vector end = p.Pos;
        for (size_t d=0; d<g.Dim; ++d) end[d] += direction[d]*pathLength;
        end[0] = 0.0;
        end = g.WrapTransverse(end);
        addIncrement(direction[0]*pathLength, time, dt*fraction, false);
        p.Pos = end;
        return true;
    }

    if (directPeriodic && willReinject)
    {
        Vector end = p.Pos;
        for (size_t d=0; d<g.Dim; ++d) end[d] += rem[d];
        end = g.Wrap(end);
        addIncrement(rem[0], time, dt, true);
        p.Pos = end;
        p.HadInletWrap = true;
        return true;
    }

    if ((openX || directPeriodic) && willExit)
    {
        const double fraction = pathLength/length;
        Vector end = p.Pos;
        for (size_t d=0; d<g.Dim; ++d) end[d] += direction[d]*pathLength;
        end[0] = Lx;
        end = g.WrapTransverse(end);
        addIncrement(direction[0]*pathLength, time, dt*fraction,
                     false);
        p.Pos = end;
        if (willExit)
        {
            p.Exited = true;
            p.ExitTime = time + dt*fraction;
        }
        return true;
    }

    Vector end = p.Pos;
    for (size_t d=0; d<g.Dim; ++d) end[d] += rem[d];
    end = applyBoundary(end);
    addIncrement(rem[0], time, dt);
    p.Pos = end;
    // The next step checks the endpoint of the current segment.
    return true;
}

inline bool Advance(const Grid &g, Particle &p, double time, double dt, const Config &cfg)
{
    if (p.Exited) return true;
    if (p.HitSolid && !Move(g, p, {{0.0,0.0,0.0}}, time, dt, cfg)) return false;
    Vector delta = g.Interpolate(p.Pos);
    const Vector noise = p.RNG.Normal(g.Dim);
    for (size_t d=0; d<g.Dim; ++d)
        delta[d] = delta[d]*dt + std::sqrt(2.0*cfg.Dm*dt)*noise[d];
    return Move(g, p, delta, time, dt, cfg);
}

struct Moment
{
    size_t N = 0;
    long double Mean = 0.0L, M2 = 0.0L;
    void Add(long double x)
    {
        ++N;
        const long double d = x - Mean;
        Mean += d / N;
        M2 += d * (x - Mean);
    }
    double Variance() const { return N > 1 ? double(M2/(N-1)) : 0.0; }
};

struct Sample
{
    double Time = 0.0, Mean = 0.0, Variance = 0.0;
    uint64_t Forward = 0, Backward = 0;
    std::vector<double> GroupVariance;
};

struct Fit
{
    double Slope = 0.0, Intercept = 0.0, R2 = 0.0;
};

inline Fit LinearFit(const std::vector<Sample> &s, size_t first, size_t last, int group = -1,
                     bool logarithmic = false)
{
    Fit f;
    Moment mx, my;
    long double cross = 0.0;
    for (size_t i = first; i <= last; ++i)
    {
        double x = s[i].Time;
        double y = group < 0 ? s[i].Variance : s[i].GroupVariance[size_t(group)];
        if (logarithmic)
        {
            if (x <= 0.0 || y <= 0.0) return f;
            x = std::log(x); y = std::log(y);
        }
        const long double delta = x - mx.Mean;
        mx.Add(x); my.Add(y);
        cross += delta * (y - my.Mean);
    }
    if (mx.M2 > 0.0L)
    {
        f.Slope = double(cross/mx.M2);
        f.Intercept = double(my.Mean - f.Slope*mx.Mean);
        if (my.M2 > 0.0L) f.R2 = std::max(0.0, std::min(1.0, double(cross*cross/(mx.M2*my.M2))));
    }
    return f;
}

struct Window
{
    size_t First = 0, Last = 0;
    double D = 0.0, R2 = 0.0, HalfDifference = 0.0, CIHalf = 0.0, Alpha = 0.0;
    bool Pass = false;
};

inline Window EvaluateWindow(const std::vector<Sample> &s, size_t first, size_t last,
                             const Config &cfg)
{
    Window w;
    w.First = first; w.Last = last;
    const Fit f = LinearFit(s, first, last);
    w.D = 0.5 * f.Slope; w.R2 = f.R2;
    const size_t mid = first + (last-first)/2;
    const Fit left = LinearFit(s, first, mid), right = LinearFit(s, mid, last);
    w.HalfDifference = f.Slope > 0.0 ? std::abs(left.Slope-right.Slope)/f.Slope : 1.e300;
    w.Alpha = LinearFit(s, first, last, -1, true).Slope;
    Moment groups;
    for (size_t j = 0; j < cfg.NumGroups; ++j)
        groups.Add(0.5 * LinearFit(s, first, last, int(j)).Slope);
    // Estimate uncertainty across independent particle groups.
    // The critical value t(0.975, 3) = 3.18245 is conservative for four or more groups.
    w.CIHalf = 3.182446305 * std::sqrt(groups.Variance()/cfg.NumGroups);
    w.Pass = std::isfinite(w.D) && w.D > 0.0 && w.R2 >= cfg.MinR2 &&
             std::isfinite(w.Alpha) && std::abs(w.Alpha-1.0) <= cfg.AlphaTolerance &&
             w.HalfDifference <= cfg.SlopeTolerance && w.CIHalf/w.D <= cfg.MaxRelativeCI;
    return w;
}

struct Monitor
{
    std::vector<Window> Windows;
    bool Candidate = false, Converged = false;
    size_t CandidateFirst = 0, Confirmed = 0;
    double AnchorD = 0.0;
    Window Final;

    bool Plateau(size_t first, size_t last, const Config &cfg) const
    {
        double lo = std::numeric_limits<double>::max(), hi = 0.0, sum = 0.0;
        for (size_t j = first; j <= last; ++j)
        {
            const Window &w = Windows[j];
            if (!w.Pass) return false;
            lo = std::min(lo, w.D); hi = std::max(hi, w.D); sum += w.D;
        }
        return (hi-lo)/(sum/(last-first+1)) <= cfg.SlopeTolerance;
    }
    void Add(const std::vector<Sample> &s, size_t first, size_t last, const Config &cfg)
    {
        Windows.push_back(EvaluateWindow(s, first, last, cfg));
        const size_t end = Windows.size()-1;
        if (Candidate)
        {
            const Window &w = Windows.back();
            if (!Plateau(CandidateFirst, end, cfg) || std::abs(w.D/AnchorD-1.0) > cfg.SlopeTolerance)
            { Candidate = false; Confirmed = 0; }
            else
            {
                ++Confirmed;
                if (Confirmed >= cfg.ConfirmWindows)
                {
                    Final = EvaluateWindow(s, Windows[CandidateFirst].First, last, cfg);
                    Converged = Final.Pass;
                    if (!Converged) { Candidate = false; Confirmed = 0; }
                }
            }
        }
        if (!Candidate && Windows.size() >= cfg.StableWindows)
        {
            const size_t start = Windows.size()-cfg.StableWindows;
            if (Plateau(start, end, cfg))
            {
                Candidate = true; CandidateFirst = start; Confirmed = 0; AnchorD = 0.0;
                for (size_t j = start; j <= end; ++j) AnchorD += Windows[j].D/cfg.StableWindows;
            }
        }
    }
};

struct Result
{
    bool Converged = false;
    std::string StopReason;
    double Time = 0.0, D = std::numeric_limits<double>::quiet_NaN();
    double CIHalf = std::numeric_limits<double>::quiet_NaN();
    uint64_t Steps = 0;
    size_t FirstExitParticle = std::numeric_limits<size_t>::max();
    double FirstExitTime = std::numeric_limits<double>::quiet_NaN();
};

class Solver
{
public:
    Solver(const Grid &grid, const Config &config, size_t threads = 1)
        : G(grid), C(config), Nproc(threads)
    {
        G.Validate(); C.Validate();
        Require(threads > 0 && threads <= size_t(INT32_MAX), "invalid thread count");
        Tau = G.Length(0)/C.Uref;
        double vmax = 0.0;
        for (size_t i = 0; i < G.Velocity.size(); ++i)
            if (!G.Solid[i]) for (size_t d = 0; d < G.Dim; ++d)
                vmax = std::max(vmax, std::abs(G.Velocity[i][d]));
        Dt = C.MaxDt;
        if (vmax > 0.0) Dt = std::min(Dt, C.CellStep*G.Dx/vmax);
        if (C.Dm > 0.0) Dt = std::min(Dt, std::pow(C.CellStep*G.Dx, 2)/(2.0*C.Dm));
        Require(std::isfinite(Tau) && std::isfinite(C.MaxTimeTau*Tau) &&
                std::isfinite(Dt) && Dt > 0.0, "time scale overflow");
        SampleDt = C.SampleEverySteps > 0
            ? double(C.SampleEverySteps)*Dt
            : C.SampleTau*Tau;
        Require(std::isfinite(SampleDt) && SampleDt > 0.0,
                "invalid MSD sampling interval");
        WindowSamples = size_t(std::llround(C.WindowTau/C.SampleTau));
        FirstSample = size_t(std::ceil(C.MinTimeTau/C.SampleTau));
        if (C.ResumeFile.empty()) Initialize();
        else LoadCheckpoint(C.ResumeFile);
    }

    const std::vector<Particle> &Particles() const { return P; }
    const std::vector<Sample> &Samples() const { return History; }
    const Monitor &Convergence() const { return Check; }
    double TimeStep() const { return Dt; }

    Result Run(const std::string &prefix)
    {
        WriteMetadata(prefix);
        WriteSeamDiagnostics(prefix);
        auto moments = Output(prefix + "_moments.csv");
        moments << "time,time_over_tau,N,mean_displacement,variance,forward_crossings,backward_crossings";
        for (size_t j = 0; j < C.NumGroups; ++j) moments << ",group_variance_" << j;
        moments << '\n';
        for (const Sample &s : History) WriteSample(moments, s);
        auto windows = Output(prefix + "_convergence.csv");
        windows << "start,end,D,R2,half_slope_relative_difference,CI_half,log_slope,pass\n";
        for (const Window &w : Check.Windows) WriteWindow(windows, w);
        const auto wallStart = std::chrono::steady_clock::now();
        const bool convergenceEnabled = C.Boundary == BoundaryMode::Periodic;
        std::string reason = convergenceEnabled && Check.Converged ? "converged" : "max_time";
        if (IsFirstExitMode(C.Boundary) && FindFirstExit()) reason = "first_particle_exit";
        while ((!convergenceEnabled || !Check.Converged) &&
               FirstExitParticle == std::numeric_limits<size_t>::max() &&
               Time < C.MaxTimeTau*Tau)
        {
            if (Steps >= C.MaxSteps) { reason = "max_steps"; break; }
            if (C.MaxWallSeconds > 0.0 &&
                std::chrono::duration<double>(std::chrono::steady_clock::now()-wallStart).count() >= C.MaxWallSeconds)
            { reason = "wall_time"; break; }
            const double nextSample = History.size()*SampleDt;
            const double end = std::min(nextSample, C.MaxTimeTau*Tau);
            if (end <= Time)
            {
                reason = "max_time";
                break;
            }
            const double h = std::min(Dt, end-Time);
            Require(h > 0.0 && Time+h > Time, "time no longer advances");
            int errors = 0;
            #ifdef _OPENMP
            #pragma omp parallel for schedule(static) num_threads(Nproc) reduction(+:errors)
            #endif
            for (int64_t i = 0; i < int64_t(P.size()); ++i)
            {
                if (!Advance(G, P[size_t(i)], Time, h, C)) ++errors;
            }
            Require(errors == 0, "particle move failed: undefined legacy normal, invalid increment, or probe limit; last checkpoint remains valid");
            Time += h; ++Steps;
            if (Time >= end) Time = end;
            if (IsFirstExitMode(C.Boundary) && FindFirstExit())
            {
                reason = "first_particle_exit";
                if (Time == nextSample)
                {
                    TakeSample();
                    WriteSample(moments, History.back());
                }
                break;
            }
            if (Time == nextSample)
            {
                TakeSample(); WriteSample(moments, History.back());
                const size_t n = History.size()-1;
                if (n >= FirstSample+WindowSamples && (n-FirstSample)%WindowSamples == 0)
                {
                    Check.Add(History, n-WindowSamples, n, C);
                    WriteWindow(windows, Check.Windows.back());
                    moments.flush(); windows.flush();
                    SaveCheckpoint(prefix + "_checkpoint.txt");
                    std::cout << "[PeriodicRW] t/tau=" << Time/Tau << " D=" << Check.Windows.back().D
                              << " pass=" << Check.Windows.back().Pass << " candidate=" << Check.Candidate
                              << " confirmation=" << Check.Confirmed << '/' << C.ConfirmWindows << std::endl;
                }
            }
        }
        if (convergenceEnabled && Check.Converged) reason = "converged";
        SaveCheckpoint(prefix + "_checkpoint.txt");
        WriteParticles(prefix); WriteFPT(prefix);
        Result result;
        result.Converged = convergenceEnabled && Check.Converged; result.StopReason = reason;
        result.Time = Time; result.Steps = Steps;
        if (result.Converged) { result.D = Check.Final.D; result.CIHalf = Check.Final.CIHalf; }
        result.FirstExitParticle = FirstExitParticle;
        result.FirstExitTime = FirstExitTime;
        auto summary = Output(prefix + "_summary.csv");
        summary << "status,time,steps,D_asymptotic,CI_half,fit_start,fit_end,first_exit_particle,first_exit_time\n";
        summary << reason << ',' << Time << ',' << Steps << ',';
        if (result.Converged)
            summary << result.D << ',' << result.CIHalf << ',' << History[Check.Final.First].Time
                    << ',' << History[Check.Final.Last].Time;
        else summary << ",,,"; // an unfinished run must not emit a claimed asymptotic D
        if (FirstExitParticle == std::numeric_limits<size_t>::max()) summary << ",,";
        else summary << ',' << FirstExitParticle << ',' << FirstExitTime;
        summary << '\n';
        return result;
    }

private:
    const Grid &G;
    Config C;
    size_t Nproc, WindowSamples, FirstSample;
    double Tau = 0.0, SampleDt = 0.0, Dt = 0.0, Time = 0.0;
    uint64_t Steps = 0;
    size_t FirstExitParticle = std::numeric_limits<size_t>::max();
    double FirstExitTime = std::numeric_limits<double>::quiet_NaN();
    std::vector<Particle> P;
    std::vector<Sample> History;
    Monitor Check;

    void Initialize()
    {
        std::vector<size_t> cells;
        std::vector<double> cdf;
        double total = 0.0;
        for (size_t z = 0; z < G.N[2]; ++z)
        for (size_t y = 0; y < G.N[1]; ++y)
        for (size_t x = 0; x < (C.UniformVolume ? G.N[0] : 1); ++x)
        {
            const size_t i = G.Index(x,y,z);
            if (G.Solid[i]) continue;
            const double w = (!C.UniformVolume && C.FluxWeighted) ? std::max(0.0, G.Velocity[i][0]) : 1.0;
            if (w <= 0.0) continue;
            total += w; cells.push_back(i); cdf.push_back(total);
        }
        Require(total > 0.0 && std::isfinite(total), "no valid injection cells/positive inlet flux");
        P.resize(C.NumParticles);
        for (size_t i = 0; i < P.size(); ++i)
        {
            Particle &p = P[i];
            RandomState seed; seed.State = C.Seed + UINT64_C(0x9e3779b97f4a7c15)*i;
            p.RNG.State = seed.Next();
            const size_t j = size_t(std::lower_bound(cdf.begin(), cdf.end(), total*p.RNG.Uniform())-cdf.begin());
            const size_t cell = cells[std::min(j, cells.size()-1)];
            const size_t index[3] = {cell%G.N[0], (cell/G.N[0])%G.N[1], cell/(G.N[0]*G.N[1])};
            for (size_t d = 0; d < G.Dim; ++d)
                p.Pos[d] = (index[d]+(C.UniformVolume ? p.RNG.Uniform() : 0.5))*G.Dx;
            p.InitialX = p.Pos[0];
            p.FPT.assign(C.FPTPeriods.size(), -1.0);
        }
        TakeSample();
    }
    void TakeSample()
    {
        Sample s; s.Time = Time;
        Moment all;
        std::vector<Moment> groups(C.NumGroups);
        for (size_t i = 0; i < P.size(); ++i)
        {
            all.Add(P[i].Displacement); groups[i%C.NumGroups].Add(P[i].Displacement);
            s.Forward += P[i].Forward; s.Backward += P[i].Backward;
        }
        s.Mean = double(all.Mean); s.Variance = all.Variance();
        for (const Moment &m : groups) s.GroupVariance.push_back(m.Variance());
        History.push_back(s);
    }
    bool FindFirstExit()
    {
        size_t particle = std::numeric_limits<size_t>::max();
        double eventTime = std::numeric_limits<double>::infinity();
        for (size_t i=0; i<P.size(); ++i)
        {
            if (!P[i].Exited || !std::isfinite(P[i].ExitTime)) continue;
            if (P[i].ExitTime < eventTime ||
                (P[i].ExitTime == eventTime && i < particle))
            {
                particle = i;
                eventTime = P[i].ExitTime;
            }
        }
        if (particle == std::numeric_limits<size_t>::max()) return false;
        FirstExitParticle = particle;
        FirstExitTime = eventTime;
        return true;
    }
    void WriteSample(std::ostream &out, const Sample &s) const
    {
        out << s.Time << ',' << s.Time/Tau << ',' << P.size() << ',' << s.Mean << ',' << s.Variance
            << ',' << s.Forward << ',' << s.Backward;
        for (double v : s.GroupVariance) out << ',' << v;
        out << '\n';
    }
    void WriteWindow(std::ostream &out, const Window &w) const
    {
        out << History[w.First].Time << ',' << History[w.Last].Time << ',' << w.D << ',' << w.R2
            << ',' << w.HalfDifference << ',' << w.CIHalf << ',' << w.Alpha << ',' << w.Pass << '\n';
    }
    void WriteParticles(const std::string &prefix) const
    {
        auto out = Output(prefix + "_particles.csv");
        out << "id,x,y,z,initial_x,displacement_x,unwrapped_x,winding,forward,backward,hit_solid,collisions,exited,exit_time,had_inlet_wrap\n";
        out << std::setprecision(std::numeric_limits<long double>::max_digits10);
        for (size_t i = 0; i < P.size(); ++i)
        {
            const Particle &p = P[i];
            out << i;
            for (size_t d = 0; d < 3; ++d) out << ',' << p.Pos[d]+G.Origin[d];
            out << ',' << p.InitialX+G.Origin[0] << ',' << p.Displacement << ','
                << p.InitialX+G.Origin[0]+p.Displacement << ',' << p.Winding << ','
                << p.Forward << ',' << p.Backward << ',' << p.HitSolid << ',' << p.Collisions
                << ',' << p.Exited << ',' << p.ExitTime << ',' << p.HadInletWrap << '\n';
        }
    }
    void WriteFPT(const std::string &prefix) const
    {
        auto out = Output(prefix + "_fpt.csv");
        auto summary = Output(prefix + "_fpt_summary.csv");
        out << "id,distance,time,event_observed\n";
        summary << "distance,N,reached,censored,mean_time,variance_time,D_FPT_complete_only\n";
        for (size_t j = 0; j < C.FPTPeriods.size(); ++j)
        {
            Moment m;
            const double distance = C.FPTPeriods[j]*G.Length(0);
            for (size_t i = 0; i < P.size(); ++i)
            {
                const double t = P[i].FPT[j];
                out << i << ',' << distance << ',' << (t >= 0.0 ? t : Time) << ',' << (t >= 0.0) << '\n';
                if (t >= 0.0) m.Add(t);
            }
            summary << distance << ',' << P.size() << ',' << m.N << ',' << P.size()-m.N;
            if (m.N == P.size() && m.Mean > 0.0L)
                summary << ',' << double(m.Mean) << ',' << m.Variance() << ','
                        << double(distance*distance*m.Variance()/(2.0L*m.Mean*m.Mean*m.Mean));
            else summary << ",,,";
            summary << '\n';
        }
    }
    void WriteMetadata(const std::string &prefix) const
    {
        auto out = Output(prefix + "_metadata.txt");
        out << "format=JFM_PERIODIC_RW_V1\nmodel=periodic_transport_in_supplied_frozen_flow\n"
            << "geometry_tag=" << C.GeometryTag << "\n"
            << "grid_hash=" << G.Fingerprint() << "\nNx=" << G.N[0] << "\nNy=" << G.N[1]
            << "\nNz=" << G.N[2] << "\ndx=" << G.Dx << "\nLperiod=" << G.Length(0)
            << "\norigin_x=" << G.Origin[0] << "\ntau_adv=" << Tau << "\nUref=" << C.Uref
            << "\nDm=" << C.Dm << "\ndt_actual_max=" << Dt << "\nNproc=" << Nproc
            << "\nconfig_signature=" << C.Signature() << "\nresume=" << C.ResumeFile
            << "\nmax_time_tau=" << C.MaxTimeTau << "\nmax_steps=" << C.MaxSteps
            << "\nmax_wall_seconds=" << C.MaxWallSeconds
            << "\nboundary_mode=" << BoundaryModeName(C.Boundary)
            << "\nmsd_sample_interval_tau=" << SampleDt/Tau
            << "\nmsd_sample_interval_physical=" << SampleDt
            << "\nmsd_sample_interval_steps=" << C.SampleEverySteps
            << "\nvariance=sample_variance_of_signed_displacements\n"
            << "direct_first_exit=right seam crossing before this particle's first left seam crossing\n"
            << "fickian_window_check=R2,slope_plateau,alpha=1+/-" << C.AlphaTolerance
            << ",group_CI\n"
            << "CI=conservative_particle_group_t_interval_not_OLS_timepoint_error\n"
            << "FPT=first_crossing_of_each_particle_initial_X_plus_target_distance\n"
             << "FPT_timing=free_segment_interpolation_and_reflection_at_next_step_start\n"
             << "solid_collision=legacy_PureReflect_then_ParticleTransport_in_same_step\n"
             << "solid_normal=Vs_weighted_lattice_gradient_then_central_difference_then_morphology\n";
    }
    void WriteSeamDiagnostics(const std::string &prefix) const
    {
        auto out = Output(prefix + "_seam.csv");
        out << "y,z,left_fluid,right_fluid,left_ux,right_ux,velocity_jump_norm\n";
        for (size_t z = 0; z < G.N[2]; ++z)
        for (size_t y = 0; y < G.N[1]; ++y)
        {
            const size_t l = G.Index(0,y,z), r = G.Index(G.N[0]-1,y,z);
            double jump2 = 0.0;
            for (size_t d = 0; d < G.Dim; ++d)
                jump2 += std::pow(G.Velocity[l][d]-G.Velocity[r][d],2);
            out << y << ',' << z << ',' << !G.Solid[l] << ',' << !G.Solid[r] << ','
                << G.Velocity[l][0] << ',' << G.Velocity[r][0] << ',' << std::sqrt(jump2) << '\n';
        }
    }
    void SaveCheckpoint(const std::string &path) const
    {
        const std::string temp = path + ".tmp";
        auto out = Output(temp);
        out << std::setprecision(std::numeric_limits<long double>::max_digits10);
        out << "JFM_PERIODIC_RW_CHECKPOINT_4\n" << G.Fingerprint() << '\n' << C.Signature() << '\n'
            << Time << ' ' << Steps << ' ' << P.size() << ' ' << History.size() << '\n';
        for (const Particle &p : P)
        {
            out << p.Pos[0] << ' ' << p.Pos[1] << ' ' << p.Pos[2] << ' ' << p.InitialX << ' '
                << p.Displacement << ' ' << p.Winding << ' ' << p.Forward << ' ' << p.Backward
                << ' ' << p.RNG.State << ' ' << p.HitSolid
                << ' ' << p.HitPoint[0] << ' ' << p.HitPoint[1] << ' ' << p.HitPoint[2]
                << ' ' << p.HitCell[0] << ' ' << p.HitCell[1] << ' ' << p.HitCell[2]
                << ' ' << p.L3 << ' ' << p.Collisions << ' ' << p.NextFPT;
            for (double f : p.FPT) out << ' ' << f;
            out << ' ' << p.Exited << ' ' << (p.Exited ? p.ExitTime : -1.0)
                << ' ' << p.HadInletWrap;
            out << '\n';
        }
        for (const Sample &s : History)
        {
            out << s.Time << ' ' << s.Mean << ' ' << s.Variance << ' ' << s.Forward << ' ' << s.Backward;
            for (double v : s.GroupVariance) out << ' ' << v;
            out << '\n';
        }
        out << "END\n";
        out.close();
        // POSIX rename is atomic. Windows keeps a .previous fallback on replacement.
        #ifdef _WIN32
        const std::string previous = path + ".previous";
        std::remove(previous.c_str());
        std::rename(path.c_str(), previous.c_str());
        #endif
        Require(std::rename(temp.c_str(), path.c_str()) == 0, "cannot publish checkpoint " + path);
    }
    void LoadCheckpoint(const std::string &path)
    {
        std::ifstream in(path.c_str());
        Require(bool(in), "cannot read checkpoint " + path);
        std::string line;
        std::getline(in, line);
        const bool checkpointV2 = line == "JFM_PERIODIC_RW_CHECKPOINT_2";
        const bool checkpointV3 = line == "JFM_PERIODIC_RW_CHECKPOINT_3";
        const bool checkpointV4 = line == "JFM_PERIODIC_RW_CHECKPOINT_4";
        Require(checkpointV2 || checkpointV3 || checkpointV4, "checkpoint version mismatch");
        uint64_t hash = 0; in >> hash; in.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
        Require(hash == G.Fingerprint(), "checkpoint geometry/velocity mismatch");
        std::getline(in, line); Require(line == C.Signature(), "checkpoint tracking settings mismatch");
        size_t np = 0, ns = 0;
        in >> Time >> Steps >> np >> ns;
        Require(np == C.NumParticles && ns > 0 && ns <= Steps+1, "invalid checkpoint sizes");
        P.resize(np); History.resize(ns);
        for (Particle &p : P)
        {
            in >> p.Pos[0] >> p.Pos[1] >> p.Pos[2] >> p.InitialX >> p.Displacement >> p.Winding
               >> p.Forward >> p.Backward >> p.RNG.State >> p.HitSolid
               >> p.HitPoint[0] >> p.HitPoint[1] >> p.HitPoint[2]
               >> p.HitCell[0] >> p.HitCell[1] >> p.HitCell[2]
               >> p.L3 >> p.Collisions >> p.NextFPT;
            p.FPT.resize(C.FPTPeriods.size());
            for (double &f : p.FPT) in >> f;
            p.Exited = false;
            p.ExitTime = std::numeric_limits<double>::quiet_NaN();
            p.HadInletWrap = false;
            if (checkpointV3 || checkpointV4) in >> p.Exited >> p.ExitTime;
            if (checkpointV4) in >> p.HadInletWrap;
            if (!p.Exited && std::isfinite(p.ExitTime) && p.ExitTime < 0.0)
                p.ExitTime = std::numeric_limits<double>::quiet_NaN();
            Require(p.NextFPT <= p.FPT.size() && std::isfinite(p.Displacement) &&
                    std::isfinite(p.L3) && p.L3 >= 0.0 &&
                    std::isfinite(p.HitPoint[0]) && std::isfinite(p.HitPoint[1]) &&
                    std::isfinite(p.HitPoint[2]) &&
                    (!p.Exited || std::isfinite(p.ExitTime)), "invalid checkpoint particle");
            for (size_t d = 0; d < G.Dim; ++d)
                Require((d == 0 && p.Exited) ? (p.Pos[d] >= 0.0 && p.Pos[d] <= G.Length(d)) :
                        (p.Pos[d] >= 0.0 && p.Pos[d] < G.Length(d)), "checkpoint position outside grid");
            // Legacy probe hit points (and occasionally unflagged endpoints)
            // lie in solid voxels. Their saved collision state must survive restart.
            if (p.HitSolid)
            {
                for (size_t d=0; d<G.Dim; ++d)
                    Require(p.HitCell[d] >= 0 && p.HitCell[d] < int64_t(G.N[d]) &&
                            p.HitPoint[d] >= 0.0 && p.HitPoint[d] < G.Length(d),
                            "invalid checkpoint hit geometry");
                Require(p.Pos == p.HitPoint && G.Cell(p.HitPoint) == p.HitCell &&
                        G.IsSolid(p.HitPoint), "inconsistent checkpoint collision state");
            }
        }
        for (size_t j = 0; j < ns; ++j)
        {
            Sample &s = History[j];
            in >> s.Time >> s.Mean >> s.Variance >> s.Forward >> s.Backward;
            s.GroupVariance.resize(C.NumGroups);
            for (double &v : s.GroupVariance) in >> v;
            Require(std::isfinite(s.Time) && std::abs(s.Time-j*SampleDt) <= 1.e-9*std::max(1.0,s.Time),
                    "checkpoint sampling clock mismatch");
            if (j >= FirstSample+WindowSamples && (j-FirstSample)%WindowSamples == 0)
                Check.Add(History, j-WindowSamples, j, C);
        }
        in >> line;
        Require(bool(in) && line == "END" && std::isfinite(Time) && Time >= History.back().Time &&
                Time <= ns*SampleDt, "truncated or inconsistent checkpoint");
    }
};
}
#endif
