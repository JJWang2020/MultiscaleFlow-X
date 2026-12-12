/*
 * This file is part of LBMRW, a module of the MultiscaleFlow-X open source platform.
 * Copyright (c) 2026 Jiangjiang Wang and Sergio Torres
 * Authors: Jiangjiang Wang and Sergio Torres
 */

#include "PeriodicDispersionCuda.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace PeriodicRW
{
namespace
{

void CudaCheck(cudaError_t error, const char *where)
{
    if (error == cudaSuccess) return;
    std::ostringstream s;
    s << "PeriodicRW CUDA: " << where << ": " << cudaGetErrorString(error);
    throw std::runtime_error(s.str());
}

#define CUDA_CHECK(expr) CudaCheck((expr), #expr)

struct DeviceGrid
{
    int Dim = 2;
    int Nx = 0, Ny = 0, Nz = 1;
    double Dx = 1.0, Lx = 1.0;
    unsigned char *Solid = nullptr;
    double *Ux = nullptr, *Uy = nullptr, *Uz = nullptr;
    double *NormalX = nullptr, *NormalY = nullptr, *NormalZ = nullptr;
    unsigned char *NormalValid = nullptr;
};

struct DeviceParticles
{
    double *X = nullptr, *Y = nullptr, *Z = nullptr;
    double *Displacement = nullptr;
    long long *Winding = nullptr;
    unsigned long long *Forward = nullptr, *Backward = nullptr;
    unsigned char *HitSolid = nullptr;
    double *HitX = nullptr, *HitY = nullptr, *HitZ = nullptr, *L3 = nullptr;
    long long *HitCellX = nullptr, *HitCellY = nullptr, *HitCellZ = nullptr;
    unsigned long long *Collisions = nullptr;
    unsigned long long *NextFPT = nullptr;
    unsigned long long *RngState = nullptr;
    double *FPT = nullptr;
    unsigned char *Exited = nullptr;
    unsigned char *HadInletWrap = nullptr;
    double *ExitTime = nullptr;
    ResidenceClock *Clock = nullptr;
};

struct DeviceParameters
{
    double Dm = 0.0, Dt = 0.0;
    unsigned long long NFPT = 0, MaxProbeSamples = 0;
    int Boundary = 0;
    double CoreInletX = 0.0, CoreOutletX = 0.0;
    double *FPTPeriods = nullptr;
};

struct DeviceError
{
    int *Flag = nullptr;
    int *Code = nullptr;
    long long *Particle = nullptr;
    long long *Step = nullptr;
    double *EventTime = nullptr;
};

__device__ inline unsigned long long RngNext(unsigned long long &state)
{
    unsigned long long z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

__device__ inline double Uniform(unsigned long long &state)
{
    return (double(RngNext(state) >> 12) + 0.5) / 4503599627370496.0;
}

__device__ inline void Normal(unsigned long long &state, int dim,
                              double &x, double &y, double &z)
{
    const double pi = 3.14159265358979323846;
    double r = sqrt(-2.0 * log(Uniform(state)));
    double a = 2.0 * pi * Uniform(state);
    x = r * cos(a);
    y = r * sin(a);
    z = 0.0;
    if (dim == 3)
    {
        r = sqrt(-2.0 * log(Uniform(state)));
        a = 2.0 * pi * Uniform(state);
        z = r * cos(a);
    }
}

__device__ inline int WrapIndex(long long i, int n)
{
    int q = int(i % n);
    return q < 0 ? q + n : q;
}

__device__ inline int GridIndex(const DeviceGrid &g, long long x,
                                long long y, long long z)
{
    return WrapIndex(x, g.Nx) + g.Nx * (WrapIndex(y, g.Ny) + g.Ny * WrapIndex(z, g.Nz));
}

__device__ inline double WrapCoordinate(double x, double L)
{
    x = fmod(x, L);
    if (x < 0.0) x += L;
    if (x >= L) x = 0.0;
    return x;
}

__device__ inline void Wrap(const DeviceGrid &g, double &x, double &y, double &z)
{
    x = WrapCoordinate(x, g.Nx * g.Dx);
    y = WrapCoordinate(y, g.Ny * g.Dx);
    z = g.Dim == 3 ? WrapCoordinate(z, g.Nz * g.Dx) : 0.0;
}

__device__ inline void ApplyBoundary(const DeviceGrid &g, const DeviceParameters &par,
                                     double &x, double &y, double &z)
{
    if (par.Boundary == static_cast<int>(BoundaryMode::StopOnFirstExit) ||
        par.Boundary == static_cast<int>(BoundaryMode::StopOnAllExit))
    {
        y = WrapCoordinate(y, g.Ny * g.Dx);
        z = g.Dim == 3 ? WrapCoordinate(z, g.Nz * g.Dx) : 0.0;
    }
    else
    {
        Wrap(g,x,y,z);
    }
}

__device__ inline int CellCoordinate(double x, int n, double dx)
{
    const double L = n * dx;
    x = fmod(x, L);
    if (x < 0.0) x += L;
    return WrapIndex((long long)llround(x / dx), n);
}

__device__ inline int CellIndex(const DeviceGrid &g, double x, double y, double z)
{
    return GridIndex(g, CellCoordinate(x, g.Nx, g.Dx),
                        CellCoordinate(y, g.Ny, g.Dx),
                        CellCoordinate(z, g.Nz, g.Dx));
}

__device__ inline bool IsSolid(const DeviceGrid &g, double x, double y, double z)
{
    return g.Solid[CellIndex(g, x, y, z)] != 0;
}

__device__ inline void Interpolate(const DeviceGrid &g, double x, double y, double z,
                                   double &ux, double &uy, double &uz)
{
    const double p[3] = {x / g.Dx, y / g.Dx, z / g.Dx};
    long long lo[3] = {(long long)floor(p[0]), (long long)floor(p[1]), (long long)floor(p[2])};
    double w[3] = {p[0] - lo[0], p[1] - lo[1], p[2] - lo[2]};
    ux = uy = uz = 0.0;
    for (int zz = 0; zz < (g.Dim == 3 ? 2 : 1); ++zz)
    for (int yy = 0; yy < 2; ++yy)
    for (int xx = 0; xx < 2; ++xx)
    {
        const double a = (xx ? w[0] : 1.0-w[0]) * (yy ? w[1] : 1.0-w[1]) *
                         (g.Dim == 3 ? (zz ? w[2] : 1.0-w[2]) : 1.0);
        const int i = GridIndex(g, lo[0]+xx, lo[1]+yy, lo[2]+zz);
        ux += a * g.Ux[i]; uy += a * g.Uy[i]; uz += a * g.Uz[i];
    }
}

__device__ inline void FallbackNormal(const DeviceGrid &g, long long cx,
                                      long long cy, long long cz,
                                      double hx, double hy, double hz,
                                      double &nx, double &ny, double &nz)
{
    double q[3] = {hx - cx*g.Dx, hy - cy*g.Dx, hz - cz*g.Dx};
    const double L[3] = {g.Nx*g.Dx, g.Ny*g.Dx, g.Nz*g.Dx};
    for (int d = 0; d < g.Dim; ++d)
    {
        if (q[d] > 0.5*L[d]) q[d] -= L[d];
        if (q[d] < -0.5*L[d]) q[d] += L[d];
    }
    double n = sqrt(q[0]*q[0] + q[1]*q[1] + q[2]*q[2]);
    if (n < 1.e-12) { q[0] = 1.0; q[1] = q[2] = 0.0; n = 1.0; }
    nx = q[0]/n; ny = q[1]/n; nz = q[2]/n;
}

__device__ inline void LoadNormal(const DeviceGrid &g, int cell,
                                  long long cx, long long cy, long long cz,
                                  double hx, double hy, double hz,
                                  double &nx, double &ny, double &nz)
{
    if (g.NormalValid[cell])
    {
        nx = g.NormalX[cell]; ny = g.NormalY[cell]; nz = g.NormalZ[cell];
    }
    else FallbackNormal(g, cx, cy, cz, hx, hy, hz, nx, ny, nz);
}

__device__ inline void SetError(const DeviceError &e, int code, long long particle,
                                long long step)
{
    if (atomicCAS(e.Flag, 0, 1) == 0)
    {
        *e.Code = code; *e.Particle = particle; *e.Step = step; *e.EventTime = -1.0;
    }
}

__device__ inline void SetExit(const DeviceError &e, long long particle,
                               long long step, double eventTime)
{
    if (atomicCAS(e.Flag, 0, 1) == 0)
    {
        *e.Code = 6; *e.Particle = particle; *e.Step = step;
        *e.EventTime = eventTime;
    }
}

__device__ inline bool AddIncrement(const DeviceGrid &g, const DeviceParameters &par,
                                    DeviceParticles &p, int id, double dx,
                                    double t0, double duration,
                                    bool countPeriodicWrap = true)
{
    if (par.Boundary == static_cast<int>(BoundaryMode::StopOnAllExit))
        AdvanceResidenceClock(p.Clock[id], p.X[id], p.X[id]+dx,
                              t0, duration, par.CoreInletX, par.CoreOutletX);
    const double old = p.Displacement[id];
    const double unwrapped = p.X[id] + dx;
    if (countPeriodicWrap &&
        par.Boundary != static_cast<int>(BoundaryMode::StopOnFirstExit) &&
        par.Boundary != static_cast<int>(BoundaryMode::StopOnAllExit))
    {
        const long long wraps = (long long)floor(unwrapped / g.Lx);
        if (wraps > 0) { p.Winding[id] += wraps; p.Forward[id] += (unsigned long long)wraps; }
        else if (wraps < 0) { p.Winding[id] += wraps; p.Backward[id] += (unsigned long long)(-wraps); }
    }
    p.Displacement[id] = old + dx;
    while (p.NextFPT[id] < par.NFPT && dx > 0.0 &&
           p.Displacement[id] >= par.FPTPeriods[p.NextFPT[id]] * g.Lx)
    {
        const double target = par.FPTPeriods[p.NextFPT[id]] * g.Lx;
        double fraction = (target-old) / dx;
        fraction = fmin(1.0, fmax(0.0, fraction));
        p.FPT[id*par.NFPT + p.NextFPT[id]] = t0 + fraction*duration;
        ++p.NextFPT[id];
    }
    return isfinite(p.Displacement[id]);
}

__device__ inline bool Reflect(const DeviceGrid &g, const DeviceParameters &par,
                               DeviceParticles &p, int id, double time,
                               const DeviceError &err, long long step)
{
    const double outletX = par.Boundary == static_cast<int>(BoundaryMode::StopOnAllExit)
        ? par.CoreOutletX : g.Lx;

    const double l3 = fmax(p.L3[id], 1.e-12*g.Dx);
    const long long cx = p.HitCellX[id], cy = p.HitCellY[id], cz = p.HitCellZ[id];
    const int hitCell = GridIndex(g, cx, cy, cz);
    double nx, ny, nz;
    LoadNormal(g, hitCell, cx, cy, cz, p.HitX[id], p.HitY[id], p.HitZ[id], nx, ny, nz);
    double cxr = l3*nx, cyr = l3*ny, czr = l3*nz;
    double tx = p.HitX[id] + cxr, ty = p.HitY[id] + cyr, tz = p.HitZ[id] + czr;
    double rawTx = tx;
    const bool direct = par.Boundary == static_cast<int>(BoundaryMode::StopOnDirectExitPeriodic);
    if (direct && tx >= outletX && !p.HadInletWrap[id])
    {
        if (!AddIncrement(g,par,p,id,outletX-p.X[id],time,0.0,false)) return false;
        p.X[id]=outletX; p.Y[id]=ty; p.Z[id]=tz; ApplyBoundary(g,par,p.X[id],p.Y[id],p.Z[id]);
        if (direct) p.X[id]=outletX;
        p.HitSolid[id]=0; p.Exited[id]=1; p.ExitTime[id]=time;
        if (par.Boundary != static_cast<int>(BoundaryMode::StopOnAllExit)) SetExit(err,id,step,time);
        return true;
    }
    if (direct && tx < 0.0) p.HadInletWrap[id]=1;
    ApplyBoundary(g, par, tx, ty, tz);
    if (par.Boundary == static_cast<int>(BoundaryMode::StopOnAllExit) && tx < 0.0)
    {
        p.X[id]=0.0; p.Y[id]=ty; p.Z[id]=tz;
        p.HitSolid[id]=0; p.Exited[id]=1; p.HadInletWrap[id]=1; p.ExitTime[id]=-time;
        return true;
    }
    if ((par.Boundary == static_cast<int>(BoundaryMode::StopOnFirstExit) ||
        par.Boundary == static_cast<int>(BoundaryMode::StopOnAllExit)) && tx >= outletX)
    {
        if (!AddIncrement(g,par,p,id,outletX-p.X[id],time,0.0,false)) return false;
        p.X[id]=outletX; p.Y[id]=ty; p.Z[id]=tz; p.HitSolid[id]=0;
        p.Exited[id]=1; p.ExitTime[id]=time;
        if (par.Boundary != static_cast<int>(BoundaryMode::StopOnAllExit)) SetExit(err,id,step,time);
        return true;
    }
    // A left crossing in the legacy open-x mode is reinjection at x=0.
    if ((par.Boundary == static_cast<int>(BoundaryMode::StopOnFirstExit) ||
        par.Boundary == static_cast<int>(BoundaryMode::StopOnAllExit)) && tx < 0.0)
        tx = 0.0;
    if (IsSolid(g, tx, ty, tz))
    {
        double eps = fmax(1.e-4*g.Dx, 1.e-2*sqrt(2.0*par.Dm*fmax(par.Dt,1.e-30)));
        eps = fmin(eps, 0.1*g.Dx);
        for (int k = 0; k < 5; ++k)
        {
            cxr = (k+1)*eps*nx; cyr = (k+1)*eps*ny; czr = (k+1)*eps*nz;
            tx = p.HitX[id] + cxr; ty = p.HitY[id] + cyr; tz = p.HitZ[id] + czr;
            rawTx = tx;
            if (direct && tx >= outletX && !p.HadInletWrap[id])
            {
                if (!AddIncrement(g,par,p,id,outletX-p.X[id],time,0.0,false)) return false;
                p.X[id]=outletX; p.Y[id]=ty; p.Z[id]=tz; ApplyBoundary(g,par,p.X[id],p.Y[id],p.Z[id]);
                if (direct) p.X[id]=outletX;
                p.HitSolid[id]=0; p.Exited[id]=1; p.ExitTime[id]=time;
        if (par.Boundary != static_cast<int>(BoundaryMode::StopOnAllExit)) SetExit(err,id,step,time);
                return true;
            }
            if (direct && tx < 0.0) p.HadInletWrap[id]=1;
            ApplyBoundary(g, par, tx, ty, tz);
            if ((par.Boundary == static_cast<int>(BoundaryMode::StopOnFirstExit) ||
        par.Boundary == static_cast<int>(BoundaryMode::StopOnAllExit)) && tx >= outletX)
            {
                if (!AddIncrement(g,par,p,id,outletX-p.X[id],time,0.0,false)) return false;
                p.X[id]=outletX; p.Y[id]=ty; p.Z[id]=tz; p.HitSolid[id]=0;
                p.Exited[id]=1; p.ExitTime[id]=time;
        if (par.Boundary != static_cast<int>(BoundaryMode::StopOnAllExit)) SetExit(err,id,step,time);
                return true;
            }
            if (par.Boundary == static_cast<int>(BoundaryMode::StopOnAllExit) && tx < 0.0)
            {
                p.X[id]=0.0; p.Y[id]=ty; p.Z[id]=tz;
                p.HitSolid[id]=0; p.Exited[id]=1; p.HadInletWrap[id]=1; p.ExitTime[id]=-time;
                return true;
            }
            if (par.Boundary == static_cast<int>(BoundaryMode::StopOnFirstExit) && tx < 0.0)
                tx = 0.0;
            if (!IsSolid(g, tx, ty, tz) || CellIndex(g,tx,ty,tz) != hitCell) break;
        }
    }
    const double correctionDx = (par.Boundary == static_cast<int>(BoundaryMode::StopOnFirstExit) ||
        par.Boundary == static_cast<int>(BoundaryMode::StopOnAllExit))
        ? tx - p.X[id] : rawTx - p.X[id];
    if (!AddIncrement(g, par, p, id, correctionDx, time, 0.0)) return false;
    p.X[id] = tx; p.Y[id] = ty; p.Z[id] = tz; p.HitSolid[id] = 0; ++p.Collisions[id];
    return true;
}

__device__ inline bool Transport(const DeviceGrid &g, const DeviceParameters &par,
                                 DeviceParticles &p, int id, double time, double dt,
                                 double rx, double ry, double rz,
                                 const DeviceError &err, long long step)
{
    const double outletX = par.Boundary == static_cast<int>(BoundaryMode::StopOnAllExit)
        ? par.CoreOutletX : g.Lx;

    const double length = sqrt(rx*rx + ry*ry + rz*rz);
    if (!isfinite(length)) { SetError(err, 1, id, step); return false; }
    if (length == 0.0) {
        if (par.Boundary == static_cast<int>(BoundaryMode::StopOnAllExit))
            AdvanceResidenceClock(p.Clock[id],p.X[id],p.X[id],time,dt,
                                  par.CoreInletX,par.CoreOutletX);
        ApplyBoundary(g,par,p.X[id],p.Y[id],p.Z[id]); return true;
    }
    const double dx = rx/length, dy = ry/length, dz = rz/length;
    const double dl = fmin(0.1*g.Dx, length/100.0);
    double pathLength = length;
    bool willExit = false;
    bool willReinject = false;
    const bool direct = par.Boundary == static_cast<int>(BoundaryMode::StopOnDirectExitPeriodic);
    if (par.Boundary == static_cast<int>(BoundaryMode::StopOnFirstExit) ||
        par.Boundary == static_cast<int>(BoundaryMode::StopOnAllExit))
    {
        if (dx > 0.0 && p.X[id] + rx >= outletX)
        {
            pathLength = fmax(0.0, (outletX-p.X[id])/dx);
            willExit = true;
        }
        else if (dx < 0.0 && p.X[id] + rx <= 0.0)
        {
            pathLength = fmax(0.0, -p.X[id]/dx);
            willReinject = true;
        }
    }
    else if (direct && !p.HadInletWrap[id])
    {
        if (dx > 0.0 && p.X[id] + rx >= outletX)
        {
            pathLength = fmax(0.0, (outletX-p.X[id])/dx);
            willExit = true;
        }
        else if (dx < 0.0 && p.X[id] + rx <= 0.0)
        {
            willReinject = true;
        }
    }
    double probe = dl; unsigned long long probes = 0; bool hit = false;
    long long hcX=0, hcY=0, hcZ=0;
    while (probe < pathLength)
    {
        if (++probes > par.MaxProbeSamples) { SetError(err, 2, id, step); return false; }
        double qx=p.X[id]+dx*probe, qy=p.Y[id]+dy*probe, qz=p.Z[id]+dz*probe;
        ApplyBoundary(g,par,qx,qy,qz);
        const int c = CellIndex(g,qx,qy,qz);
        if (g.Solid[c]) { hit=true; hcX=CellCoordinate(qx,g.Nx,g.Dx); hcY=CellCoordinate(qy,g.Ny,g.Dx); hcZ=CellCoordinate(qz,g.Nz,g.Dx); break; }
        const double next = probe + dl;
        if (!(next > probe)) { SetError(err, 3, id, step); return false; }
        probe = next;
    }
    if (hit)
    {
        const double travelled = fmin(probe,length);
        if (direct && !p.HadInletWrap[id] && dx < 0.0 &&
            p.X[id] + dx*travelled <= 0.0)
            p.HadInletWrap[id] = 1;
        double hx=p.X[id]+dx*travelled, hy=p.Y[id]+dy*travelled, hz=p.Z[id]+dz*travelled;
        ApplyBoundary(g,par,hx,hy,hz);
        if (!AddIncrement(g,par,p,id,dx*travelled,time,dt*travelled/length)) { SetError(err,5,id,step); return false; }
        p.X[id]=hx; p.Y[id]=hy; p.Z[id]=hz;
        p.HitX[id]=hx; p.HitY[id]=hy; p.HitZ[id]=hz;
        p.HitCellX[id]=hcX; p.HitCellY[id]=hcY; p.HitCellZ[id]=hcZ;
        double ux,uy,uz; Interpolate(g,hx,hy,hz,ux,uy,uz);
        ux*=0.1; uy*=0.1; uz*=0.1;
        double nx, ny, nz;
        Normal(p.RngState[id], g.Dim, nx, ny, nz);
        const double a = sqrt(2.0*par.Dm*dt);
        p.L3[id]=sqrt((ux*dt+a*nx)*(ux*dt+a*nx) +
                      (uy*dt+a*ny)*(uy*dt+a*ny) +
                      (uz*dt+a*nz)*(uz*dt+a*nz));
        p.HitSolid[id]=1;
        if (par.Boundary == static_cast<int>(BoundaryMode::StopOnAllExit))
            AdvanceResidenceClock(p.Clock[id], hx, hx, time+dt*travelled/length,
                dt*(1.0-travelled/length), par.CoreInletX, par.CoreOutletX);
        return true;
    }
    if ((par.Boundary == static_cast<int>(BoundaryMode::StopOnFirstExit) ||
         par.Boundary == static_cast<int>(BoundaryMode::StopOnAllExit)) && willReinject)
    {
        const double fraction = pathLength/length;
        const double ey=p.Y[id]+dy*pathLength, ez=p.Z[id]+dz*pathLength;
        const double eventTime = time + dt*fraction;
        if (!AddIncrement(g,par,p,id,dx*pathLength,time,dt*fraction,false))
        { SetError(err,5,id,step); return false; }
        if (par.Boundary == static_cast<int>(BoundaryMode::StopOnAllExit))
        {
            p.X[id]=0.0; p.Y[id]=ey; p.Z[id]=ez;
            ApplyBoundary(g,par,p.X[id],p.Y[id],p.Z[id]);
            p.Exited[id]=1; p.HadInletWrap[id]=1; p.ExitTime[id]=-eventTime;
        }
        else
        {
            p.X[id]=0.0; p.Y[id]=ey; p.Z[id]=ez;
            ApplyBoundary(g,par,p.X[id],p.Y[id],p.Z[id]);
        }
        return true;
    }

    if (direct && willReinject)
    {
        const double ex=p.X[id]+rx, ey=p.Y[id]+ry, ez=p.Z[id]+rz;
        if (!AddIncrement(g,par,p,id,rx,time,dt,true))
        { SetError(err,5,id,step); return false; }
        p.X[id]=ex; p.Y[id]=ey; p.Z[id]=ez;
        ApplyBoundary(g,par,p.X[id],p.Y[id],p.Z[id]);
        p.HadInletWrap[id]=1;
        return true;
    }

    if ((par.Boundary == static_cast<int>(BoundaryMode::StopOnFirstExit) ||
         par.Boundary == static_cast<int>(BoundaryMode::StopOnAllExit) || direct) &&
        willExit)
    {
        const double fraction = pathLength/length;
        double ex=p.X[id]+dx*pathLength, ey=p.Y[id]+dy*pathLength, ez=p.Z[id]+dz*pathLength;
        ex = outletX;
        if (!AddIncrement(g,par,p,id,dx*pathLength,time,dt*fraction,false))
        { SetError(err,5,id,step); return false; }
        p.X[id]=ex; p.Y[id]=ey; p.Z[id]=ez;
        ApplyBoundary(g,par,p.X[id],p.Y[id],p.Z[id]);
        if (direct && willExit) p.X[id]=outletX;
        if (willExit)
        {
            p.Exited[id]=1;
            p.ExitTime[id]=time+dt*fraction;
            if (par.Boundary != static_cast<int>(BoundaryMode::StopOnAllExit))
                SetExit(err,id,step,p.ExitTime[id]);
        }
        return true;
    }
    const double ex=p.X[id]+rx, ey=p.Y[id]+ry, ez=p.Z[id]+rz;
    if (!AddIncrement(g,par,p,id,rx,time,dt)) { SetError(err,5,id,step); return false; }
    p.X[id]=ex; p.Y[id]=ey; p.Z[id]=ez; ApplyBoundary(g,par,p.X[id],p.Y[id],p.Z[id]);
    return true;
}

__device__ inline bool AdvanceOne(const DeviceGrid &g, const DeviceParameters &par,
                                  DeviceParticles &p, int id, double time, double dt,
                                  const DeviceError &err, long long step)
{
    if (p.Exited[id]) return true;
    if (p.HitSolid[id] && !Reflect(g,par,p,id,time,err,step)) { SetError(err,4,id,step); return false; }
    // StopOnAllExit skips transport after an exit.
    if (par.Boundary == static_cast<int>(BoundaryMode::StopOnAllExit) && p.Exited[id]) return true;
    double ux,uy,uz; Interpolate(g,p.X[id],p.Y[id],p.Z[id],ux,uy,uz);
    double nx,ny,nz; Normal(p.RngState[id],g.Dim,nx,ny,nz);
    const double a=sqrt(2.0*par.Dm*dt);
    return Transport(g,par,p,id,time,dt,ux*dt+a*nx,uy*dt+a*ny,uz*dt+a*nz,err,step);
}

__global__ void AdvanceKernel(DeviceGrid g, DeviceParameters par, DeviceParticles p,
                              DeviceError err, unsigned long long count,
                              double time, double dt, unsigned long long steps)
{
    const unsigned long long id=blockIdx.x*(unsigned long long)blockDim.x+threadIdx.x;
    if (id>=count) return;
    for (unsigned long long k=0;k<steps;++k)
    {
        if (*err.Flag) return;
        if (!AdvanceOne(g,par,p,(int)id,time+k*dt,dt,err,(long long)k)) return;
    }
}

template<class T> void Allocate(T **p, size_t n) { CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(p), n*sizeof(T))); }
template<class T> void Free(T *p) { if (p) cudaFree(p); }

} // namespace

struct CudaParticleEngine::Impl
{
    Grid G; Config C; CudaDeviceInfo Info;
    size_t N=0, NFPT=0, Threads=256; bool Uploaded=false;
    bool ExitDetected=false; size_t ExitParticle=std::numeric_limits<size_t>::max();
    double ExitEventTime=std::numeric_limits<double>::quiet_NaN();
    cudaStream_t Stream=nullptr;
    DeviceGrid DG; DeviceParticles DP; DeviceParameters Params; DeviceError Error;
    std::vector<double> InitialX;

    void Release()
    {
        if (Info.Device >= 0) cudaSetDevice(Info.Device);
        Free(DG.Solid); Free(DG.Ux); Free(DG.Uy); Free(DG.Uz);
        Free(DG.NormalX); Free(DG.NormalY); Free(DG.NormalZ); Free(DG.NormalValid);
        Free(DP.X); Free(DP.Y); Free(DP.Z); Free(DP.Displacement);
        Free(DP.Winding); Free(DP.Forward); Free(DP.Backward); Free(DP.HitSolid);
        Free(DP.HitX); Free(DP.HitY); Free(DP.HitZ); Free(DP.L3);
        Free(DP.HitCellX); Free(DP.HitCellY); Free(DP.HitCellZ);
        Free(DP.Collisions); Free(DP.NextFPT); Free(DP.RngState); Free(DP.FPT);
        Free(DP.Clock);
        Free(DP.Exited); Free(DP.HadInletWrap); Free(DP.ExitTime);
        Free(Params.FPTPeriods); Free(Error.Flag); Free(Error.Code);
        Free(Error.Particle); Free(Error.Step); Free(Error.EventTime);
        if (Stream) { cudaStreamDestroy(Stream); Stream = nullptr; }
        DG = DeviceGrid{}; DP = DeviceParticles{}; Params = DeviceParameters{}; Error = DeviceError{};
    }

    Impl(const Grid &grid, const Config &config, int device, size_t threads)
        : G(grid), C(config), N(config.NumParticles), NFPT(config.FPTPeriods.size()), Threads(threads)
    {
        try
        {
        G.Validate(); C.Validate();
        if (C.Boundary == BoundaryMode::StopOnAllExit) {
            const double outlet = C.CoreOutletX > 0.0 ? C.CoreOutletX : G.Length(0);
            Require(std::isfinite(C.CoreInletX) && std::isfinite(outlet) &&
                    C.CoreInletX >= 0.0 && C.CoreInletX < outlet && outlet <= G.Length(0),
                    "invalid core measurement planes");
        }
        Require(N <= size_t(INT_MAX), "CUDA backend supports at most INT_MAX particles");
        Info=QueryCudaDevice(device);
        Require(Threads>=32 && Threads<=size_t(Info.MaxThreadsPerBlock) && Threads%32==0,
                "CUDA threads_per_block must be a multiple of 32 within device limits");
        CUDA_CHECK(cudaStreamCreateWithFlags(&Stream,cudaStreamNonBlocking));
        DG.Dim=int(G.Dim); DG.Nx=int(G.N[0]); DG.Ny=int(G.N[1]); DG.Nz=int(G.N[2]); DG.Dx=G.Dx; DG.Lx=G.Length(0);
        const size_t cells=G.Solid.size(); std::vector<double> ux(cells),uy(cells),uz(cells),nx(cells),ny(cells),nz(cells); std::vector<unsigned char> valid(cells);
        for(size_t i=0;i<cells;++i){ux[i]=G.Velocity[i][0];uy[i]=G.Velocity[i][1];uz[i]=G.Velocity[i][2];std::array<int64_t,3> c={{int64_t(i%G.N[0]),int64_t((i/G.N[0])%G.N[1]),int64_t(i/(G.N[0]*G.N[1]))}};Vector n={{0,0,0}};if(G.SurfaceNormalAt(c,n)){valid[i]=1;nx[i]=n[0];ny[i]=n[1];nz[i]=n[2];}}
        Allocate(&DG.Solid,cells);Allocate(&DG.Ux,cells);Allocate(&DG.Uy,cells);Allocate(&DG.Uz,cells);Allocate(&DG.NormalX,cells);Allocate(&DG.NormalY,cells);Allocate(&DG.NormalZ,cells);Allocate(&DG.NormalValid,cells);
        CUDA_CHECK(cudaMemcpyAsync(DG.Solid,G.Solid.data(),cells*sizeof(unsigned char),cudaMemcpyHostToDevice,Stream));
        CUDA_CHECK(cudaMemcpyAsync(DG.Ux,ux.data(),cells*sizeof(double),cudaMemcpyHostToDevice,Stream));CUDA_CHECK(cudaMemcpyAsync(DG.Uy,uy.data(),cells*sizeof(double),cudaMemcpyHostToDevice,Stream));CUDA_CHECK(cudaMemcpyAsync(DG.Uz,uz.data(),cells*sizeof(double),cudaMemcpyHostToDevice,Stream));CUDA_CHECK(cudaMemcpyAsync(DG.NormalX,nx.data(),cells*sizeof(double),cudaMemcpyHostToDevice,Stream));CUDA_CHECK(cudaMemcpyAsync(DG.NormalY,ny.data(),cells*sizeof(double),cudaMemcpyHostToDevice,Stream));CUDA_CHECK(cudaMemcpyAsync(DG.NormalZ,nz.data(),cells*sizeof(double),cudaMemcpyHostToDevice,Stream));CUDA_CHECK(cudaMemcpyAsync(DG.NormalValid,valid.data(),cells*sizeof(unsigned char),cudaMemcpyHostToDevice,Stream));
        Allocate(&DP.X,N);Allocate(&DP.Y,N);Allocate(&DP.Z,N);Allocate(&DP.Displacement,N);Allocate(&DP.Winding,N);Allocate(&DP.Forward,N);Allocate(&DP.Backward,N);Allocate(&DP.HitSolid,N);Allocate(&DP.HitX,N);Allocate(&DP.HitY,N);Allocate(&DP.HitZ,N);Allocate(&DP.L3,N);Allocate(&DP.HitCellX,N);Allocate(&DP.HitCellY,N);Allocate(&DP.HitCellZ,N);Allocate(&DP.Collisions,N);Allocate(&DP.NextFPT,N);Allocate(&DP.RngState,N);Allocate(&DP.FPT,N*std::max<size_t>(NFPT,1));Allocate(&DP.Exited,N);Allocate(&DP.HadInletWrap,N);Allocate(&DP.ExitTime,N);
        if (C.Boundary == BoundaryMode::StopOnAllExit) Allocate(&DP.Clock,N);
        Params.CoreInletX=C.CoreInletX;
        Params.CoreOutletX=C.CoreOutletX > 0.0 ? C.CoreOutletX : G.Length(0);
        Allocate(&Params.FPTPeriods,std::max<size_t>(NFPT,1)); Params.NFPT=NFPT; Params.MaxProbeSamples=C.MaxProbeSamples; Params.Boundary=static_cast<int>(C.Boundary);
        Allocate(&Error.Flag,1);Allocate(&Error.Code,1);Allocate(&Error.Particle,1);Allocate(&Error.Step,1);Allocate(&Error.EventTime,1);
        CUDA_CHECK(cudaMemcpyAsync(Params.FPTPeriods,C.FPTPeriods.data(),NFPT*sizeof(double),cudaMemcpyHostToDevice,Stream));
        CUDA_CHECK(cudaStreamSynchronize(Stream)); InitialX.resize(N);
        }
        catch (...)
        {
            Release();
            throw;
        }
    }
    ~Impl(){Release();}
};

CudaDeviceInfo QueryCudaDevice(int device)
{
    int count=0; CUDA_CHECK(cudaGetDeviceCount(&count)); Require(device>=0 && device<count,"invalid CUDA device"); CUDA_CHECK(cudaSetDevice(device)); cudaDeviceProp p{}; CUDA_CHECK(cudaGetDeviceProperties(&p,device)); CudaDeviceInfo i; i.Device=device;i.Major=p.major;i.Minor=p.minor;i.Multiprocessors=p.multiProcessorCount;i.MaxThreadsPerBlock=p.maxThreadsPerBlock;i.MaxThreadsPerSM=p.maxThreadsPerMultiProcessor;i.GlobalMemory=p.totalGlobalMem;i.Name=p.name;return i;
}

CudaParticleEngine::CudaParticleEngine(const Grid &g,const Config &c,int d,size_t t):P(new Impl(g,c,d,t)){}
CudaParticleEngine::~CudaParticleEngine()=default;
size_t CudaParticleEngine::ParticleCount()const{return P->N;}
size_t CudaParticleEngine::ThreadsPerBlock()const{return P->Threads;}
const CudaDeviceInfo &CudaParticleEngine::Device()const{return P->Info;}

void CudaParticleEngine::UploadParticles(const std::vector<Particle> &in)
{
    CUDA_CHECK(cudaSetDevice(P->Info.Device));
    Require(in.size()==P->N,"CUDA particle vector size differs from NumParticles");
    std::vector<double>x(P->N),y(P->N),z(P->N),d(P->N),hx(P->N),hy(P->N),hz(P->N),l3(P->N),exitTime(P->N);
    std::vector<long long>w(P->N),cx(P->N),cy(P->N),cz(P->N);
    std::vector<unsigned long long>fw(P->N),bw(P->N),col(P->N),nf(P->N),rng(P->N);
    std::vector<unsigned char>hit(P->N),exited(P->N),hadInlet(P->N);
    std::vector<double>fpt(P->N*std::max<size_t>(P->NFPT,1),-1.0);
    P->InitialX.resize(P->N);
    for(size_t i=0;i<P->N;++i)
    {
        const Particle&p=in[i];
        const bool boundaryPosition = IsFirstExitMode(P->C.Boundary) && p.Exited;
        Require(std::isfinite(p.Pos[0])&&std::isfinite(p.Pos[1])&&std::isfinite(p.Pos[2])&&
                p.Pos[0]>=0.0&&((boundaryPosition && p.Pos[0]<=P->G.Length(0)) ||
                (!boundaryPosition && p.Pos[0]<P->G.Length(0)))&&
                p.Pos[1]>=0.0&&p.Pos[1]<P->G.Length(1)&&p.Pos[2]>=0.0&&p.Pos[2]<P->G.Length(2),
                "invalid particle position for CUDA upload");
        Require(p.NextFPT<=P->NFPT&&std::isfinite(double(p.Displacement))&&std::isfinite(p.L3)&&p.L3>=0.0,
                "invalid particle state for CUDA upload");
        if(p.Exited) Require(std::isfinite(p.ExitTime),"exited particle has invalid exit time");
        if(p.HitSolid)
        {
            for(size_t q=0;q<P->G.Dim;++q) Require(p.HitCell[q]>=0&&p.HitCell[q]<int64_t(P->G.N[q]),"invalid hit cell for CUDA upload");
            Require(std::isfinite(p.HitPoint[0])&&std::isfinite(p.HitPoint[1])&&std::isfinite(p.HitPoint[2])&&P->G.Cell(p.HitPoint)==p.HitCell,"invalid hit point for CUDA upload");
        }
        x[i]=p.Pos[0];y[i]=p.Pos[1];z[i]=p.Pos[2];d[i]=double(p.Displacement);w[i]=p.Winding;
        fw[i]=p.Forward;bw[i]=p.Backward;hit[i]=p.HitSolid;exited[i]=p.Exited;hadInlet[i]=p.HadInletWrap;
        hx[i]=p.HitPoint[0];hy[i]=p.HitPoint[1];hz[i]=p.HitPoint[2];l3[i]=p.L3;
        cx[i]=p.HitCell[0];cy[i]=p.HitCell[1];cz[i]=p.HitCell[2];col[i]=p.Collisions;
        nf[i]=p.NextFPT;rng[i]=p.RNG.State;exitTime[i]=p.ExitTime;P->InitialX[i]=p.InitialX;
        for(size_t j=0;j<P->NFPT;++j)fpt[i*P->NFPT+j]=p.FPT.size()>j?p.FPT[j]:-1.0;
    }
    auto cp=[&](auto ptr,const auto&v){CUDA_CHECK(cudaMemcpyAsync(ptr,v.data(),v.size()*sizeof(v[0]),cudaMemcpyHostToDevice,P->Stream));};
    cp(P->DP.X,x);cp(P->DP.Y,y);cp(P->DP.Z,z);cp(P->DP.Displacement,d);cp(P->DP.Winding,w);
    cp(P->DP.Forward,fw);cp(P->DP.Backward,bw);cp(P->DP.HitSolid,hit);cp(P->DP.Exited,exited);cp(P->DP.HadInletWrap,hadInlet);
    cp(P->DP.HitX,hx);cp(P->DP.HitY,hy);cp(P->DP.HitZ,hz);cp(P->DP.L3,l3);cp(P->DP.ExitTime,exitTime);
    cp(P->DP.HitCellX,cx);cp(P->DP.HitCellY,cy);cp(P->DP.HitCellZ,cz);cp(P->DP.Collisions,col);
    cp(P->DP.NextFPT,nf);cp(P->DP.RngState,rng);cp(P->DP.FPT,fpt);
    if (P->DP.Clock) {
        std::vector<ResidenceClock> clocks(P->N);
        for (size_t i=0;i<P->N;++i) clocks[i]=in[i].Residence;
        CUDA_CHECK(cudaMemcpyAsync(P->DP.Clock,clocks.data(),P->N*sizeof(ResidenceClock),
                                  cudaMemcpyHostToDevice,P->Stream));
        CUDA_CHECK(cudaStreamSynchronize(P->Stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(P->Stream));
    P->ExitDetected=false;P->ExitParticle=std::numeric_limits<size_t>::max();P->ExitEventTime=std::numeric_limits<double>::quiet_NaN();
    P->Uploaded=true;
}

void CudaParticleEngine::AdvanceSteps(double time,double dt,uint64_t steps)
{
    CUDA_CHECK(cudaSetDevice(P->Info.Device));
    Require(P->Uploaded,"UploadParticles must be called before AdvanceSteps");
    Require(std::isfinite(time)&&std::isfinite(dt)&&dt>0.0,"invalid CUDA time step");
    if(!steps || P->ExitDetected) return;
    P->Params.Dm=P->C.Dm;P->Params.Dt=dt;
    CUDA_CHECK(cudaMemsetAsync(P->Error.Flag,0,sizeof(int),P->Stream));
    const unsigned long long blocks=(P->N+P->Threads-1)/P->Threads;
    AdvanceKernel<<<dim3((unsigned)blocks),dim3((unsigned)P->Threads),0,P->Stream>>>(P->DG,P->Params,P->DP,P->Error,(unsigned long long)P->N,time,dt,steps);
    CUDA_CHECK(cudaGetLastError());CUDA_CHECK(cudaStreamSynchronize(P->Stream));
    int flag=0,code=0;long long particle=-1,step=-1;double eventTime=-1.0;
    CUDA_CHECK(cudaMemcpy(&flag,P->Error.Flag,sizeof(flag),cudaMemcpyDeviceToHost));
    if(flag)
    {
        CUDA_CHECK(cudaMemcpy(&code,P->Error.Code,sizeof(code),cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&particle,P->Error.Particle,sizeof(particle),cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&step,P->Error.Step,sizeof(step),cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&eventTime,P->Error.EventTime,sizeof(eventTime),cudaMemcpyDeviceToHost));
        if(code==6)
        {
            std::vector<unsigned char> exited(P->N);
            std::vector<double> exitTimes(P->N);
            CUDA_CHECK(cudaMemcpy(exited.data(),P->DP.Exited,P->N*sizeof(unsigned char),cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(exitTimes.data(),P->DP.ExitTime,P->N*sizeof(double),cudaMemcpyDeviceToHost));
            size_t first = std::numeric_limits<size_t>::max();
            double firstTime = std::numeric_limits<double>::infinity();
            for (size_t i=0; i<P->N; ++i)
                if (exited[i] && std::isfinite(exitTimes[i]) &&
                    (exitTimes[i] < firstTime || (exitTimes[i] == firstTime && i < first)))
                { first=i; firstTime=exitTimes[i]; }
            P->ExitDetected=true;
            P->ExitParticle=first==std::numeric_limits<size_t>::max()?size_t(particle):first;
            P->ExitEventTime=std::isfinite(firstTime)?firstTime:eventTime;
            return;
        }
        std::ostringstream s;s<<"device particle failure code="<<code<<", particle="<<particle<<", step="<<step;
        throw std::runtime_error("PeriodicRW CUDA: "+s.str());
    }
}

void CudaParticleEngine::DownloadSampleState(std::vector<double>&d,std::vector<uint64_t>&f,std::vector<uint64_t>&b)const{CUDA_CHECK(cudaSetDevice(P->Info.Device));Require(P->Uploaded,"UploadParticles must be called before download");d.resize(P->N);f.resize(P->N);b.resize(P->N);CUDA_CHECK(cudaMemcpy(d.data(),P->DP.Displacement,P->N*sizeof(double),cudaMemcpyDeviceToHost));CUDA_CHECK(cudaMemcpy(f.data(),P->DP.Forward,P->N*sizeof(uint64_t),cudaMemcpyDeviceToHost));CUDA_CHECK(cudaMemcpy(b.data(),P->DP.Backward,P->N*sizeof(uint64_t),cudaMemcpyDeviceToHost));}

void CudaParticleEngine::DownloadParticles(std::vector<Particle>&out)const
{
    CUDA_CHECK(cudaSetDevice(P->Info.Device));
    Require(P->Uploaded,"CUDA particle vector size differs from NumParticles");out.resize(P->N);
    std::vector<double>x(P->N),y(P->N),z(P->N),d(P->N),hx(P->N),hy(P->N),hz(P->N),l3(P->N),exitTime(P->N),fpt(P->N*std::max<size_t>(P->NFPT,1));
    std::vector<long long>w(P->N),cx(P->N),cy(P->N),cz(P->N);
    std::vector<unsigned long long>fw(P->N),bw(P->N),col(P->N),nf(P->N),rng(P->N);
    std::vector<unsigned char>hit(P->N),exited(P->N),hadInlet(P->N);
    auto cp=[&](auto ptr,auto&v){CUDA_CHECK(cudaMemcpy(v.data(),ptr,v.size()*sizeof(v[0]),cudaMemcpyDeviceToHost));};
    cp(P->DP.X,x);cp(P->DP.Y,y);cp(P->DP.Z,z);cp(P->DP.Displacement,d);cp(P->DP.Winding,w);
    cp(P->DP.Forward,fw);cp(P->DP.Backward,bw);cp(P->DP.HitSolid,hit);cp(P->DP.Exited,exited);cp(P->DP.HadInletWrap,hadInlet);
    cp(P->DP.HitX,hx);cp(P->DP.HitY,hy);cp(P->DP.HitZ,hz);cp(P->DP.L3,l3);cp(P->DP.ExitTime,exitTime);
    cp(P->DP.HitCellX,cx);cp(P->DP.HitCellY,cy);cp(P->DP.HitCellZ,cz);cp(P->DP.Collisions,col);
    cp(P->DP.NextFPT,nf);cp(P->DP.RngState,rng);cp(P->DP.FPT,fpt);
    std::vector<ResidenceClock> clocks;
    if (P->DP.Clock) {
        clocks.resize(P->N);
        CUDA_CHECK(cudaMemcpy(clocks.data(),P->DP.Clock,P->N*sizeof(ResidenceClock),cudaMemcpyDeviceToHost));
    }
    for(size_t i=0;i<P->N;++i)
    {
        Particle&p=out[i];
        if (!clocks.empty()) p.Residence=clocks[i];
        p.Pos={{x[i],y[i],z[i]}};p.InitialX=P->InitialX[i];p.Displacement=(long double)d[i];
        p.Winding=w[i];p.Forward=fw[i];p.Backward=bw[i];p.HitSolid=hit[i]!=0;p.Exited=exited[i]!=0;p.HadInletWrap=hadInlet[i]!=0;p.ExitTime=exitTime[i];
        p.HitPoint={{hx[i],hy[i],hz[i]}};p.HitCell={{cx[i],cy[i],cz[i]}};p.L3=l3[i];p.Collisions=col[i];
        p.NextFPT=size_t(nf[i]);p.RNG.State=rng[i];p.FPT.resize(P->NFPT);
        for(size_t j=0;j<P->NFPT;++j)p.FPT[j]=fpt[i*P->NFPT+j];
    }
}

bool CudaParticleEngine::FirstExitDetected() const { return P->ExitDetected; }
size_t CudaParticleEngine::FirstExitParticle() const { return P->ExitParticle; }
double CudaParticleEngine::FirstExitTime() const { return P->ExitEventTime; }

} // namespace PeriodicRW
