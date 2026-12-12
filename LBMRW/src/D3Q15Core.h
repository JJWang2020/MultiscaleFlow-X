/*
 * This file is part of LBMRW, a module of the MultiscaleFlow-X open source platform.
 * Copyright (c) 2026 Jiangjiang Wang and Sergio Torres
 * Authors: Jiangjiang Wang and Sergio Torres
 */

// D3Q15 MRT collision and boundary conditions for host and device code.
//
// Conventions follow the MechSys CPU path in Domain_react_withRW_r1.h:
//   * velocity ordering   = Domain::LVELOCD3Q15
//   * transformation M    = Domain::MD3Q15 (rows are mutually orthogonal)
//   * relaxation vector   = (0,1/tau,1/tau,0,s,0,s,0,s,1/tau,1/tau,1/tau,1/tau,1/tau,s)
//                           with s = 8(2-1/tau)/(8-1/tau)  (CollideMRT_D3Q15)
//   * equilibrium moments = CollideMRT_D3Q15 with Cs = 1.  Note: epsilon_eq = rho
//     as in the CPU code; the exact projection of the 2nd-order f_eq is
//     rho - 5 rho |u|^2.  This non-hydrodynamic moment does not affect the
//     Navier-Stokes limit and the difference is O(Ma^2).
//   * positivity limiter  = identical to the CPU loop: if any post-collision
//     population would become < -1e-12 the relaxation is scaled by alpha < 1.
//   * x inlet  : Zou-He velocity boundary
//   * x outlet : prescribed density with local reconstruction or pressure NEE
#ifndef JFM_D3Q15_CORE_H
#define JFM_D3Q15_CORE_H

#if defined(__CUDACC__) || defined(__CUDA__)
#include <cuda_runtime.h>
#define D3Q15_HD __host__ __device__ __forceinline__
#else
#define D3Q15_HD inline
#endif

namespace PeriodicRW
{
namespace D3Q15
{
constexpr int Q = 15;

D3Q15_HD int Cx(int k) { const int c[Q] = {0, 1,-1, 0, 0, 0, 0, 1,-1, 1,-1, 1,-1, 1,-1}; return c[k]; }
D3Q15_HD int Cy(int k) { const int c[Q] = {0, 0, 0, 1,-1, 0, 0, 1,-1, 1,-1,-1, 1,-1, 1}; return c[k]; }
D3Q15_HD int Cz(int k) { const int c[Q] = {0, 0, 0, 0, 0, 1,-1, 1,-1,-1, 1, 1,-1,-1, 1}; return c[k]; }
D3Q15_HD int Opp(int k) { const int o[Q] = {0, 2, 1, 4, 3, 6, 5, 8, 7,10, 9,12,11,14,13}; return o[k]; }
D3Q15_HD double W(int k) { return k == 0 ? 2.0/9.0 : (k < 7 ? 1.0/9.0 : 1.0/72.0); }

// Domain::MD3Q15, row-major.
D3Q15_HD double M(int r, int k)
{
    const signed char m[Q][Q] = {
        { 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
        {-2,-1,-1,-1,-1,-1,-1, 1, 1, 1, 1, 1, 1, 1, 1},
        {16,-4,-4,-4,-4,-4,-4, 1, 1, 1, 1, 1, 1, 1, 1},
        { 0, 1,-1, 0, 0, 0, 0, 1,-1, 1,-1, 1,-1, 1,-1},
        { 0,-4, 4, 0, 0, 0, 0, 1,-1, 1,-1, 1,-1, 1,-1},
        { 0, 0, 0, 1,-1, 0, 0, 1,-1, 1,-1,-1, 1,-1, 1},
        { 0, 0, 0,-4, 4, 0, 0, 1,-1, 1,-1,-1, 1,-1, 1},
        { 0, 0, 0, 0, 0, 1,-1, 1,-1,-1, 1, 1,-1,-1, 1},
        { 0, 0, 0, 0, 0,-4, 4, 1,-1,-1, 1, 1,-1,-1, 1},
        { 0, 2, 2,-1,-1,-1,-1, 0, 0, 0, 0, 0, 0, 0, 0},
        { 0, 0, 0, 1, 1,-1,-1, 0, 0, 0, 0, 0, 0, 0, 0},
        { 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1,-1,-1,-1,-1},
        { 0, 0, 0, 0, 0, 0, 0, 1, 1,-1,-1,-1,-1, 1, 1},
        { 0, 0, 0, 0, 0, 0, 0, 1, 1,-1,-1, 1, 1,-1,-1},
        { 0, 0, 0, 0, 0, 0, 0, 1,-1,-1, 1,-1, 1, 1,-1}};
    return double(m[r][k]);
}
// Squared row norms of M; since the rows are orthogonal, Minv = M^T diag(1/norm2).
D3Q15_HD double Norm2(int r)
{
    const double n[Q] = {15.0, 18.0, 360.0, 10.0, 40.0, 10.0, 40.0, 10.0, 40.0,
                         12.0, 4.0, 8.0, 8.0, 8.0, 8.0};
    return n[r];
}

struct Relaxation
{
    double S[Q];
};

inline Relaxation MakeRelaxation(double nu)
{
    const double tau = 3.0*nu + 0.5;
    const double s = 8.0*(2.0-1.0/tau)/(8.0-1.0/tau);
    Relaxation r;
    const double v[Q] = {0.0, 1.0/tau, 1.0/tau, 0.0, s, 0.0, s, 0.0, s,
                         1.0/tau, 1.0/tau, 1.0/tau, 1.0/tau, 1.0/tau, s};
    for (int k = 0; k < Q; ++k) r.S[k] = v[k];
    return r;
}

D3Q15_HD void Macroscopic(const double f[Q], double &rho, double &ux, double &uy, double &uz)
{
    rho = 0.0; ux = uy = uz = 0.0;
    for (int k = 0; k < Q; ++k)
    {
        rho += f[k]; ux += f[k]*Cx(k); uy += f[k]*Cy(k); uz += f[k]*Cz(k);
    }
    ux /= rho; uy /= rho; uz /= rho;
}

// MRT collision of a fluid node.  Returns true when the positivity limiter
// reduced the relaxation (alpha < 1).
D3Q15_HD bool Collide(const double f[Q], double post[Q], const double S[Q])
{
    double rho, ux, uy, uz;
    Macroscopic(f, rho, ux, uy, uz);
    const double uu = ux*ux + uy*uy + uz*uz;
    double meq[Q];
    meq[0] = rho;
    meq[1] = -rho + rho*uu;
    meq[2] = rho;                              // CPU convention (see header)
    meq[3] = rho*ux;  meq[4] = -7.0/3.0*rho*ux;
    meq[5] = rho*uy;  meq[6] = -7.0/3.0*rho*uy;
    meq[7] = rho*uz;  meq[8] = -7.0/3.0*rho*uz;
    meq[9]  = rho*(2.0*ux*ux - uy*uy - uz*uz);
    meq[10] = rho*(uy*uy - uz*uz);
    meq[11] = rho*ux*uy;
    meq[12] = rho*uy*uz;
    meq[13] = rho*ux*uz;
    meq[14] = 0.0;
    double dm[Q];
    for (int r = 0; r < Q; ++r)
    {
        double m = 0.0;
        for (int k = 0; k < Q; ++k) m += M(r,k)*f[k];
        dm[r] = S[r]*(m - meq[r]) / Norm2(r);
    }
    double neq[Q];
    for (int k = 0; k < Q; ++k)
    {
        double v = 0.0;
        for (int r = 0; r < Q; ++r) v += M(r,k)*dm[r];
        neq[k] = v;
    }
    // CPU limiter: alpha = min over offending k of f_k/neq_k.  One pass is
    // sufficient because with that alpha every population is >= 0.
    double alpha = 1.0;
    for (int k = 0; k < Q; ++k)
        if (f[k] - neq[k] < -1.0e-12 && neq[k] != 0.0)
        {
            const double a = f[k]/neq[k];
            if (a < alpha) alpha = a;
        }
    for (int k = 0; k < Q; ++k) post[k] = f[k] - alpha*neq[k];
    return alpha < 1.0;
}

// Full-way bounce-back on a solid node.
D3Q15_HD void BounceBack(const double f[Q], double post[Q])
{
    for (int k = 0; k < Q; ++k) post[k] = f[Opp(k)];
}

// Zou-He velocity inlet on an x-min plane (unknowns 1,7,9,11,13).
D3Q15_HD void InletVelocityX(double f[Q], double U)
{
    const double rho = (f[0] + f[3] + f[4] + f[5] + f[6]
                       + 2.0*(f[2] + f[8] + f[10] + f[12] + f[14])) / (1.0 - U);
    f[1]  = f[2]  + 2.0/3.0*rho*U;
    f[7]  = f[8]  + rho*U/12.0 - 0.25*(( f[3]-f[4]) + (f[5]-f[6]));
    f[9]  = f[10] + rho*U/12.0 - 0.25*(( f[3]-f[4]) - (f[5]-f[6]));
    f[11] = f[12] + rho*U/12.0 - 0.25*((-f[3]+f[4]) + (f[5]-f[6]));
    f[13] = f[14] + rho*U/12.0 - 0.25*((-f[3]+f[4]) - (f[5]-f[6]));
}

// Standard second-order equilibrium for pressure non-equilibrium extrapolation.
D3Q15_HD double Equilibrium(int k, double rho, double ux, double uy, double uz)
{
    const double cu=Cx(k)*ux+Cy(k)*uy+Cz(k)*uz;
    return W(k)*rho*(1.0+3.0*cu+4.5*cu*cu-1.5*(ux*ux+uy*uy+uz*uz));
}

// Guo-Zheng-Shi pressure NEE: prescribed rho, all velocity components copied
// from the adjacent interior fluid node. Reconstruct ALL Q populations:
// f_b = feq(rhoOut,u_inner) + f_inner - feq(rho_inner,u_inner).
// The interior populations must be gathered before writing the boundary.
// No clipping of velocity, density, or populations is performed.
D3Q15_HD void OutletNonEquilibriumPressureX(const double inner[Q], double boundary[Q],
                                           double rhoOut)
{
    double r,u,v,w;
    Macroscopic(inner,r,u,v,w);
    for (int k=0;k<Q;++k)
        boundary[k]=Equilibrium(k,rhoOut,u,v,w)+inner[k]-Equilibrium(k,r,u,v,w);
}

// Prescribed density on an x-max plane (unknowns 2,8,10,12,14).
D3Q15_HD void OutletDensityX(double f[Q], double rhoOut)
{
    const double f2  = 1.0/3.0*(-2.0*f[0]-f[1]-2.0*(2.0*f[11]+2.0*f[13]+f[3]+f[4]+f[5]+f[6]+2.0*f[7]+2.0*f[9]-rhoOut));
    const double f8  = 1.0/24.0*(-2.0*f[0]-4.0*f[1]-4.0*f[11]-4.0*f[13]-5.0*f[3]+f[4]-5.0*f[5]+f[6]+20.0*f[7]-4.0*f[9]+2.0*rhoOut);
    const double f10 = 1.0/24.0*(-2.0*f[0]-4.0*f[1]-4.0*f[11]-4.0*f[13]-5.0*f[3]+f[4]+f[5]-5.0*f[6]-4.0*f[7]+20.0*f[9]+2.0*rhoOut);
    const double f12 = 1.0/24.0*(-2.0*f[0]-4.0*f[1]+20.0*f[11]-4.0*f[13]+f[3]-5.0*f[4]-5.0*f[5]+f[6]-4.0*f[7]-4.0*f[9]+2.0*rhoOut);
    const double f14 = 1.0/24.0*(-2.0*f[0]-4.0*f[1]-4.0*f[11]+20.0*f[13]+f[3]-5.0*f[4]+f[5]-5.0*f[6]-4.0*f[7]-4.0*f[9]+2.0*rhoOut);
    f[2] = f2; f[8] = f8; f[10] = f10; f[12] = f12; f[14] = f14;
}

} // namespace D3Q15
} // namespace PeriodicRW

#endif
