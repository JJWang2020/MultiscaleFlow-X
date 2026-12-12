/*
 * This file is part of LBMRW, a module of the MultiscaleFlow-X open source platform.
 * Copyright (c) 2026 Jiangjiang Wang and Sergio Torres
 * Authors: Jiangjiang Wang and Sergio Torres
 */

#include "CudaFlowD3Q15.cuh"
#include "D3Q15Core.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cfloat>
#include <climits>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace PeriodicRW
{
namespace
{
namespace L = D3Q15;
constexpr int Q = L::Q;

inline void Check(cudaError_t e, const char *where)
{
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("CudaD3Q15Flow: ") + where + ": " + cudaGetErrorString(e));
}

inline void Require(bool ok, const std::string &message)
{
    if (!ok) throw std::runtime_error(message);
}

__constant__ double d_S[Q];

struct DeviceConfig
{
    int Nx, Ny, Nz;
    int xBegin, xEnd;          // core range used for the residual
    double uIn, rhoOut;
    bool openX;
    bool neePressure;
};

__device__ __forceinline__ size_t Id(int x, int y, int z, const DeviceConfig &c)
{
    return static_cast<size_t>(x) + static_cast<size_t>(c.Nx)*
           (static_cast<size_t>(y) + static_cast<size_t>(c.Ny)*static_cast<size_t>(z));
}

__global__ void InitializeKernel(double *f0, double *f1, double *rho,
                                 double *ux, double *uy, double *uz,
                                 double *prevUx, double *prevUy, double *prevUz,
                                 const unsigned char *solid, size_t n)
{
    const size_t cell = static_cast<size_t>(blockIdx.x)*blockDim.x + threadIdx.x;
    if (cell >= n) return;
    rho[cell] = solid[cell] == 0 ? 1.0 : 0.0;
    ux[cell] = uy[cell] = uz[cell] = 0.0;
    prevUx[cell] = prevUy[cell] = prevUz[cell] = 0.0;
    // Initialize solid nodes before the first bounce back.
    for (int k = 0; k < Q; ++k)
    {
        const double w = L::W(k);
        f0[static_cast<size_t>(k)*n + cell] = w;
        f1[static_cast<size_t>(k)*n + cell] = w;
    }
}

// One thread per (y,z) pair: Zou-He velocity inlet at x=0 and prescribed
// density at x=Nx-1.
__global__ void BoundaryKernel(double *f, const unsigned char *solid, DeviceConfig c)
{
    const size_t t = static_cast<size_t>(blockIdx.x)*blockDim.x + threadIdx.x;
    const size_t plane = static_cast<size_t>(c.Ny)*static_cast<size_t>(c.Nz);
    if (t >= plane) return;
    const int y = static_cast<int>(t % static_cast<size_t>(c.Ny));
    const int z = static_cast<int>(t / static_cast<size_t>(c.Ny));
    const size_t n = static_cast<size_t>(c.Nx)*plane;
    double a[Q];
    const size_t in = Id(0, y, z, c);
    if (solid[in] == 0)
    {
        for (int k = 0; k < Q; ++k) a[k] = f[static_cast<size_t>(k)*n + in];
        L::InletVelocityX(a, c.uIn);
        for (int k = 0; k < Q; ++k) f[static_cast<size_t>(k)*n + in] = a[k];
    }
    const size_t out = Id(c.Nx-1, y, z, c);
    if (solid[out] == 0)
    {
        for (int k = 0; k < Q; ++k) a[k] = f[static_cast<size_t>(k)*n + out];
        if (c.neePressure) {
            const size_t inside=Id(c.Nx-2,y,z,c);
            double interior[Q];
            for (int k=0;k<Q;++k) interior[k]=f[static_cast<size_t>(k)*n+inside];
            L::OutletNonEquilibriumPressureX(interior,a,c.rhoOut);
        } else L::OutletDensityX(a, c.rhoOut);
        for (int k = 0; k < Q; ++k) f[static_cast<size_t>(k)*n + out] = a[k];
    }
}

__global__ void CollisionKernel(const double *f, double *post, const unsigned char *solid,
                                size_t n, unsigned long long *limitedCount)
{
    const size_t cell = static_cast<size_t>(blockIdx.x)*blockDim.x + threadIdx.x;
    if (cell >= n) return;
    double a[Q], b[Q];
    for (int k = 0; k < Q; ++k) a[k] = f[static_cast<size_t>(k)*n + cell];
    if (solid[cell] != 0) L::BounceBack(a, b);
    else if (L::Collide(a, b, d_S)) atomicAdd(limitedCount, 1ULL);
    for (int k = 0; k < Q; ++k) post[static_cast<size_t>(k)*n + cell] = b[k];
}

__global__ void StreamKernel(const double *post, double *f, DeviceConfig c)
{
    const size_t n = static_cast<size_t>(c.Nx)*static_cast<size_t>(c.Ny)*static_cast<size_t>(c.Nz);
    const size_t cell = static_cast<size_t>(blockIdx.x)*blockDim.x + threadIdx.x;
    if (cell >= n) return;
    const int x = static_cast<int>(cell % static_cast<size_t>(c.Nx));
    const size_t yz = cell / static_cast<size_t>(c.Nx);
    const int y = static_cast<int>(yz % static_cast<size_t>(c.Ny));
    const int z = static_cast<int>(yz / static_cast<size_t>(c.Ny));
    for (int k = 0; k < Q; ++k)
    {
        int nx = x + L::Cx(k), ny = y + L::Cy(k), nz = z + L::Cz(k);
        if (ny < 0) ny += c.Ny; else if (ny >= c.Ny) ny -= c.Ny;
        if (nz < 0) nz += c.Nz; else if (nz >= c.Nz) nz -= c.Nz;
        if (c.openX) { if (nx < 0 || nx >= c.Nx) continue; }
        else { if (nx < 0) nx += c.Nx; else if (nx >= c.Nx) nx -= c.Nx; }
        f[static_cast<size_t>(k)*n + Id(nx, ny, nz, c)] = post[static_cast<size_t>(k)*n + cell];
    }
}

__global__ void MacroKernel(const double *f, double *rho, double *ux, double *uy, double *uz,
                            double *prevUx, double *prevUy, double *prevUz,
                            const unsigned char *solid, double *blockSumDu,
                            double *blockSumU, DeviceConfig c)
{
    extern __shared__ double shared[];
    double *sd = shared, *su = shared + blockDim.x;
    const size_t n = static_cast<size_t>(c.Nx)*static_cast<size_t>(c.Ny)*static_cast<size_t>(c.Nz);
    const size_t cell = static_cast<size_t>(blockIdx.x)*blockDim.x + threadIdx.x;
    double du2 = 0.0, u2 = 0.0;
    if (cell < n && solid[cell] == 0)
    {
        double a[Q];
        for (int k = 0; k < Q; ++k) a[k] = f[static_cast<size_t>(k)*n + cell];
        double r, vx, vy, vz;
        L::Macroscopic(a, r, vx, vy, vz);
        rho[cell] = r; ux[cell] = vx; uy[cell] = vy; uz[cell] = vz;
        const int x = static_cast<int>(cell % static_cast<size_t>(c.Nx));
        if (x >= c.xBegin && x < c.xEnd)
        {
            const double dx = vx - prevUx[cell], dy = vy - prevUy[cell], dz = vz - prevUz[cell];
            du2 = dx*dx + dy*dy + dz*dz;
            u2 = vx*vx + vy*vy + vz*vz;
        }
        prevUx[cell] = vx; prevUy[cell] = vy; prevUz[cell] = vz;
    }
    else if (cell < n)
    {
        rho[cell] = ux[cell] = uy[cell] = uz[cell] = 0.0;
        prevUx[cell] = prevUy[cell] = prevUz[cell] = 0.0;
    }
    sd[threadIdx.x] = du2; su[threadIdx.x] = u2; __syncthreads();
    for (unsigned s = blockDim.x/2; s > 0; s >>= 1)
    {
        if (threadIdx.x < s) { sd[threadIdx.x] += sd[threadIdx.x+s]; su[threadIdx.x] += su[threadIdx.x+s]; }
        __syncthreads();
    }
    if (threadIdx.x == 0) { blockSumDu[blockIdx.x] = sd[0]; blockSumU[blockIdx.x] = su[0]; }
}

// out[5*block + {0..4}] = {sum rho_in, sum rho_out, n_in, n_out, sum ux_out(>0)}
__global__ void PlaneReductionKernel(const double *rho, const double *ux,
                                     const unsigned char *solid, double *out,
                                     DeviceConfig c, int xin, int xout)
{
    const size_t t = static_cast<size_t>(blockIdx.x)*blockDim.x + threadIdx.x;
    const size_t plane = static_cast<size_t>(c.Ny)*static_cast<size_t>(c.Nz);
    if (t >= plane) return;
    const int y = static_cast<int>(t % static_cast<size_t>(c.Ny));
    const int z = static_cast<int>(t / static_cast<size_t>(c.Ny));
    const size_t i = Id(xin, y, z, c), o = Id(xout, y, z, c);
    double *base = out + 5*static_cast<size_t>(blockIdx.x);
    if (solid[i] == 0) { atomicAdd(base+0, rho[i]); atomicAdd(base+2, 1.0); }
    if (solid[o] == 0) { atomicAdd(base+1, rho[o]); atomicAdd(base+3, 1.0); if (ux[o] > 0.0) atomicAdd(base+4, ux[o]); }
}

__global__ void ReduceBlocksKernel(const double *du, const double *u, size_t n, double *out)
{
    extern __shared__ double shared[];
    double *sd = shared, *su = shared + blockDim.x;
    double a = 0.0, b = 0.0;
    for (size_t i = threadIdx.x; i < n; i += blockDim.x) { a += du[i]; b += u[i]; }
    sd[threadIdx.x] = a; su[threadIdx.x] = b; __syncthreads();
    for (unsigned s = blockDim.x/2; s > 0; s >>= 1)
    {
        if (threadIdx.x < s) { sd[threadIdx.x] += sd[threadIdx.x+s]; su[threadIdx.x] += su[threadIdx.x+s]; }
        __syncthreads();
    }
    if (threadIdx.x == 0) { out[0] = sd[0]; out[1] = su[0]; }
}

// Report the lowest invalid cell index at the time of each scan.
struct FlowDiagnostic
{
    double minRho, maxRho, maxSpeed, minF, maxF;
    unsigned long long minRhoCell, maxRhoCell, maxSpeedCell, minFIndex;
    unsigned long long fluid, negativeF, nonfiniteF, nonpositiveRho;
    unsigned long long nonfiniteRho, nonfiniteVelocity, firstBadCell;
};
constexpr unsigned DiagnosticThreads = 128;

__device__ FlowDiagnostic EmptyDiagnostic()
{
    FlowDiagnostic d;
    d.minRho=DBL_MAX; d.maxRho=-DBL_MAX; d.maxSpeed=0.0;
    d.minF=DBL_MAX; d.maxF=-DBL_MAX;
    d.minRhoCell=d.maxRhoCell=d.maxSpeedCell=d.minFIndex=ULLONG_MAX;
    d.fluid=d.negativeF=d.nonfiniteF=d.nonpositiveRho=0;
    d.nonfiniteRho=d.nonfiniteVelocity=0; d.firstBadCell=ULLONG_MAX;
    return d;
}

__device__ void MergeDiagnostic(FlowDiagnostic &a, const FlowDiagnostic &b)
{
    if (b.minRho<a.minRho || (b.minRho==a.minRho && b.minRhoCell<a.minRhoCell))
        { a.minRho=b.minRho; a.minRhoCell=b.minRhoCell; }
    if (b.maxRho>a.maxRho || (b.maxRho==a.maxRho && b.maxRhoCell<a.maxRhoCell))
        { a.maxRho=b.maxRho; a.maxRhoCell=b.maxRhoCell; }
    if (b.maxSpeed>a.maxSpeed || (b.maxSpeed==a.maxSpeed && b.maxSpeedCell<a.maxSpeedCell))
        { a.maxSpeed=b.maxSpeed; a.maxSpeedCell=b.maxSpeedCell; }
    if (b.minF<a.minF || (b.minF==a.minF && b.minFIndex<a.minFIndex))
        { a.minF=b.minF; a.minFIndex=b.minFIndex; }
    if (b.maxF>a.maxF) a.maxF=b.maxF;
    a.fluid+=b.fluid; a.negativeF+=b.negativeF; a.nonfiniteF+=b.nonfiniteF;
    a.nonpositiveRho+=b.nonpositiveRho; a.nonfiniteRho+=b.nonfiniteRho;
    a.nonfiniteVelocity+=b.nonfiniteVelocity;
    if (b.firstBadCell<a.firstBadCell) a.firstBadCell=b.firstBadCell;
}

__global__ void DiagnosticBlocksKernel(const double *f, const unsigned char *solid,
                                       size_t n, FlowDiagnostic *blocks)
{
    __shared__ FlowDiagnostic shared[DiagnosticThreads];
    const size_t cell=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    FlowDiagnostic d=EmptyDiagnostic();
    if (cell<n)
    {
        double r=0.0, jx=0.0, jy=0.0, jz=0.0;
        bool invalid=false;
        for (int k=0;k<Q;++k)
        {
            const double value=f[static_cast<size_t>(k)*n+cell];
            if (!isfinite(value)) { ++d.nonfiniteF; invalid=true; }
            else {
                const unsigned long long index=static_cast<unsigned long long>(cell)*Q+k;
                if (value<d.minF || (value==d.minF && index<d.minFIndex))
                    { d.minF=value; d.minFIndex=index; }
                if (value>d.maxF) d.maxF=value;
                if (value < -1.e-12) ++d.negativeF;
            }
            r+=value; jx+=value*L::Cx(k); jy+=value*L::Cy(k); jz+=value*L::Cz(k);
        }
        if (!solid[cell]) {
            d.fluid=1;
            if (!isfinite(r)) { d.nonfiniteRho=1; invalid=true; }
            else {
                d.minRho=d.maxRho=r; d.minRhoCell=d.maxRhoCell=cell;
                if (r<=0.0) { d.nonpositiveRho=1; invalid=true; }
                else {
                    const double speed=hypot(hypot(jx/r,jy/r),jz/r);
                    if (!isfinite(speed)) { d.nonfiniteVelocity=1; invalid=true; }
                    else { d.maxSpeed=speed; d.maxSpeedCell=cell; }
                }
            }
        }
        if (invalid) d.firstBadCell=cell;
    }
    shared[threadIdx.x]=d; __syncthreads();
    for (unsigned stride=blockDim.x/2;stride;stride>>=1) {
        if (threadIdx.x<stride) MergeDiagnostic(shared[threadIdx.x],shared[threadIdx.x+stride]);
        __syncthreads();
    }
    if (threadIdx.x==0) blocks[blockIdx.x]=shared[0];
}

__global__ void DiagnosticReduceKernel(const FlowDiagnostic *blocks, size_t count,
                                       FlowDiagnostic *result)
{
    __shared__ FlowDiagnostic shared[DiagnosticThreads];
    FlowDiagnostic d=EmptyDiagnostic();
    for (size_t k=threadIdx.x;k<count;k+=blockDim.x) MergeDiagnostic(d,blocks[k]);
    shared[threadIdx.x]=d; __syncthreads();
    for (unsigned stride=blockDim.x/2;stride;stride>>=1) {
        if (threadIdx.x<stride) MergeDiagnostic(shared[threadIdx.x],shared[threadIdx.x+stride]);
        __syncthreads();
    }
    if (threadIdx.x==0) result[0]=shared[0];
}


} // namespace

size_t CudaD3Q15RequiredBytes(size_t nx, size_t ny, size_t nz)
{
    const size_t n = nx*ny*nz;
    // f0, f1 (Q doubles each) + rho, ux, uy, uz, prevUx, prevUy, prevUz + solid
    const size_t db=(n+DiagnosticThreads-1)/DiagnosticThreads;
    return n*(2*Q*sizeof(double) + 7*sizeof(double) + sizeof(unsigned char))
           +(db+1)*sizeof(FlowDiagnostic);
}

struct CudaD3Q15FlowSolver::Impl
{
    CudaFlow3DConfig C;
    size_t N = 0, blocks = 0, planeBlocks = 0;
    unsigned char *solid = nullptr;
    double *f0 = nullptr, *f1 = nullptr, *rho = nullptr, *ux = nullptr, *uy = nullptr, *uz = nullptr;
    double *prevUx = nullptr, *prevUy = nullptr, *prevUz = nullptr;
    double *blockDu = nullptr, *blockU = nullptr, *flowReduction = nullptr, *plane = nullptr;
    unsigned long long *limited = nullptr;
    FlowDiagnostic *diagnosticBlock = nullptr, *diagnosticResult = nullptr;
    size_t diagnosticBlocks = 0;
    bool reportedNegative = false;

    DeviceConfig Device() const
    {
        return DeviceConfig{static_cast<int>(C.Nx), static_cast<int>(C.Ny), static_cast<int>(C.Nz),
                            static_cast<int>(C.InletExtension),
                            static_cast<int>(C.Nx - C.OutletExtension),
                            C.InletVelocity, C.OutletDensity, C.OpenX,
                            C.OutletScheme==CudaFlow3DOutlet::NonEquilibriumPressure};
    }

    void Release()
    {
        cudaFree(solid); cudaFree(f0); cudaFree(f1); cudaFree(rho);
        cudaFree(ux); cudaFree(uy); cudaFree(uz);
        cudaFree(prevUx); cudaFree(prevUy); cudaFree(prevUz);
        cudaFree(blockDu); cudaFree(blockU); cudaFree(flowReduction); cudaFree(plane); cudaFree(limited);
        cudaFree(diagnosticBlock); cudaFree(diagnosticResult);
        diagnosticBlock=diagnosticResult=nullptr;
        solid = nullptr; f0 = f1 = rho = ux = uy = uz = prevUx = prevUy = prevUz = nullptr;
        blockDu = blockU = flowReduction = plane = nullptr; limited = nullptr;
    }

    Impl(const CudaFlow3DConfig &c, const std::vector<unsigned char> &s) : C(c)
    {
        Require(C.Nx > 1 && C.Ny > 0 && C.Nz > 0, "invalid CUDA 3D flow geometry");
        N = C.Nx*C.Ny*C.Nz;
        Require(s.size() == N, "CUDA 3D flow: solid mask size differs from Nx*Ny*Nz");
        Require(C.Nx <= size_t(std::numeric_limits<int>::max()) && C.Ny <= size_t(std::numeric_limits<int>::max()) &&
                C.Nz <= size_t(std::numeric_limits<int>::max()), "CUDA 3D flow: extent too large");
        Require(C.InletExtension + C.OutletExtension < C.Nx, "inlet/outlet extensions leave no core domain");
        Require(C.PermeabilityEvery > 0 && C.StablePermeabilitySamples > 0, "invalid CUDA flow diagnostic interval");
        Require(C.InletVelocity > 0.0 && C.InletVelocity < 1.0 && C.Nu > 0.0 &&
                C.SteadyTolerance > 0.0 && C.PermeabilityRelativeTolerance > 0.0,
                "invalid CUDA 3D flow parameters");
        Require(C.OutletScheme==CudaFlow3DOutlet::LocalDensity ||
                C.OutletScheme==CudaFlow3DOutlet::NonEquilibriumPressure,
                "unknown 3D flow outlet scheme");
        if (C.OutletScheme==CudaFlow3DOutlet::NonEquilibriumPressure) {
            Require(C.OpenX && C.Nx>=3, "pressure NEE requires open x and Nx>=3");
            Require(std::isfinite(C.OutletDensity) && C.OutletDensity>0.0,
                    "pressure NEE requires positive finite outlet density");
            for (size_t yz=0;yz<C.Ny*C.Nz;++yz) {
                const size_t boundary=C.Nx-1+C.Nx*yz;
                Require(s[boundary]!=0 || s[boundary-1]==0,
                        "pressure NEE needs an adjacent fluid node at every fluid outlet cell");
            }
        }
        Check(cudaSetDevice(C.Device), "cudaSetDevice");
        cudaDeviceProp prop{}; Check(cudaGetDeviceProperties(&prop, C.Device), "cudaGetDeviceProperties");
        Require(C.ThreadsPerBlock >= 32 && C.ThreadsPerBlock <= static_cast<size_t>(prop.maxThreadsPerBlock) &&
                C.ThreadsPerBlock % 32 == 0, "invalid flow threads");
        size_t freeBytes = 0, totalBytes = 0; Check(cudaMemGetInfo(&freeBytes, &totalBytes), "cudaMemGetInfo");
        const size_t need = CudaD3Q15RequiredBytes(C.Nx, C.Ny, C.Nz);
        std::cerr << "[CUDA D3Q15] grid=" << C.Nx << "x" << C.Ny << "x" << C.Nz
                  << " nodes=" << N << " device_bytes_needed=" << need
                  << " free=" << freeBytes << " device=" << prop.name << std::endl;
        Require(need < freeBytes, "CUDA 3D flow: insufficient device memory");
        blocks = (N + C.ThreadsPerBlock - 1)/C.ThreadsPerBlock;
        planeBlocks = (C.Ny*C.Nz + C.ThreadsPerBlock - 1)/C.ThreadsPerBlock;
        Require(blocks <= size_t(std::numeric_limits<int>::max()), "CUDA 3D flow: too many blocks");
        try
        {
            Check(cudaMalloc(&solid, N*sizeof(unsigned char)), "cudaMalloc solid");
            Check(cudaMalloc(&f0, Q*N*sizeof(double)), "cudaMalloc f0");
            Check(cudaMalloc(&f1, Q*N*sizeof(double)), "cudaMalloc f1");
            Check(cudaMalloc(&rho, N*sizeof(double)), "cudaMalloc rho");
            Check(cudaMalloc(&ux, N*sizeof(double)), "cudaMalloc ux");
            Check(cudaMalloc(&uy, N*sizeof(double)), "cudaMalloc uy");
            Check(cudaMalloc(&uz, N*sizeof(double)), "cudaMalloc uz");
            Check(cudaMalloc(&prevUx, N*sizeof(double)), "cudaMalloc prevUx");
            Check(cudaMalloc(&prevUy, N*sizeof(double)), "cudaMalloc prevUy");
            Check(cudaMalloc(&prevUz, N*sizeof(double)), "cudaMalloc prevUz");
            Check(cudaMalloc(&blockDu, blocks*sizeof(double)), "cudaMalloc blockDu");
            Check(cudaMalloc(&blockU, blocks*sizeof(double)), "cudaMalloc blockU");
            Check(cudaMalloc(&flowReduction, 2*sizeof(double)), "cudaMalloc flow reduction");
            Check(cudaMalloc(&plane, planeBlocks*5*sizeof(double)), "cudaMalloc plane");
            diagnosticBlocks=(N+DiagnosticThreads-1)/DiagnosticThreads;
            Check(cudaMalloc(&diagnosticBlock,diagnosticBlocks*sizeof(FlowDiagnostic)),"cudaMalloc diagnostic blocks");
            Check(cudaMalloc(&diagnosticResult,sizeof(FlowDiagnostic)),"cudaMalloc diagnostic result");
            Check(cudaMalloc(&limited, sizeof(unsigned long long)), "cudaMalloc limited");
            Check(cudaMemset(limited, 0, sizeof(unsigned long long)), "clear limited");
            Check(cudaMemcpy(solid, s.data(), N*sizeof(unsigned char), cudaMemcpyHostToDevice), "copy solid");
            const L::Relaxation R = L::MakeRelaxation(C.Nu);
            Check(cudaMemcpyToSymbol(d_S, R.S, sizeof(R.S)), "copy S");
            InitializeKernel<<<static_cast<unsigned>(blocks), static_cast<unsigned>(C.ThreadsPerBlock)>>>(
                f0, f1, rho, ux, uy, uz, prevUx, prevUy, prevUz, solid, N);
            Check(cudaGetLastError(), "InitializeKernel");
            Check(cudaDeviceSynchronize(), "initialize synchronize");
        }
        catch (...) { Release(); throw; }
    }
    ~Impl() { Release(); }

    void CopyFields(std::vector<double> &hx, std::vector<double> &hy, std::vector<double> &hz,
                    std::vector<double> &hr) const
    {
        hx.resize(N); hy.resize(N); hz.resize(N); hr.resize(N);
        Check(cudaMemcpy(hx.data(), ux, N*sizeof(double), cudaMemcpyDeviceToHost), "copy Ux");
        Check(cudaMemcpy(hy.data(), uy, N*sizeof(double), cudaMemcpyDeviceToHost), "copy Uy");
        Check(cudaMemcpy(hz.data(), uz, N*sizeof(double), cudaMemcpyDeviceToHost), "copy Uz");
        Check(cudaMemcpy(hr.data(), rho, N*sizeof(double), cudaMemcpyDeviceToHost), "copy rho");
    }

    std::string Location(unsigned long long cell) const
    {
        if (cell==ULLONG_MAX || cell>=N) return "none";
        const size_t x=cell%C.Nx, y=(cell/C.Nx)%C.Ny, z=cell/(C.Nx*C.Ny);
        const char *region=x==0?"inlet_boundary":(x==C.Nx-1?"outlet_boundary":
            (x<C.InletExtension?"inlet_buffer":(x>=C.Nx-C.OutletExtension?"outlet_buffer":"porous_core")));
        return "("+std::to_string(x)+","+std::to_string(y)+","+std::to_string(z)+","+region+")";
    }

    void Scan(size_t step, const char *stage, const double *populations)
    {
        DiagnosticBlocksKernel<<<static_cast<unsigned>(diagnosticBlocks),DiagnosticThreads>>>(
            populations,solid,N,diagnosticBlock);
        Check(cudaGetLastError(),"DiagnosticBlocksKernel");
        DiagnosticReduceKernel<<<1,DiagnosticThreads>>>(diagnosticBlock,diagnosticBlocks,diagnosticResult);
        Check(cudaGetLastError(),"DiagnosticReduceKernel");
        FlowDiagnostic d;
        Check(cudaMemcpy(&d,diagnosticResult,sizeof(d),cudaMemcpyDeviceToHost),"copy flow diagnostics");
        unsigned long long count=0;
        Check(cudaMemcpy(&count,limited,sizeof(count),cudaMemcpyDeviceToHost),"copy diagnostic limiter count");
        const auto previousPrecision=std::cerr.precision();
        std::cerr << std::setprecision(12)
                  << "[D3Q15 DIAG] step=" << step << " stage=" << stage
                  << " rho_min=" << d.minRho << " rho_min_at=" << Location(d.minRhoCell)
                  << " rho_max=" << d.maxRho << " rho_max_at=" << Location(d.maxRhoCell)
                  << " umax=" << d.maxSpeed << " Ma_max=" << std::sqrt(3.0)*d.maxSpeed
                  << " umax_at=" << Location(d.maxSpeedCell)
                  << " f_min=" << d.minF << " f_max=" << d.maxF
                  << " negative_f=" << d.negativeF << " nonfinite_f=" << d.nonfiniteF
                  << " nonpositive_rho=" << d.nonpositiveRho
                  << " nonfinite_rho=" << d.nonfiniteRho
                  << " nonfinite_u=" << d.nonfiniteVelocity
                  << " limited_updates=" << count << std::endl;
        if (d.maxSpeedCell!=ULLONG_MAX) {
            double a[Q],r,u,v,w;
            for (int k=0;k<Q;++k)
                Check(cudaMemcpy(&a[k],populations+static_cast<size_t>(k)*N+d.maxSpeedCell,
                                 sizeof(double),cudaMemcpyDeviceToHost),"copy max-speed populations");
            L::Macroscopic(a,r,u,v,w);
            std::cerr << "[D3Q15 MAX_U] step=" << step << " stage=" << stage
                      << " at=" << Location(d.maxSpeedCell)
                      << " ux=" << u << " uy=" << v << " uz=" << w << std::endl;
        }
        std::cerr.precision(previousPrecision);
        if (d.negativeF && !reportedNegative) {
            reportedNegative=true;
            const unsigned long long cell=d.minFIndex/Q;
            unsigned char isSolid=0;
            Check(cudaMemcpy(&isSolid,solid+cell,1,cudaMemcpyDeviceToHost),"copy negative-f cell label");
            std::cerr << "[D3Q15 DIAG] first_observed_negative_population step=" << step
                      << " stage=" << stage << " at=" << Location(cell)
                      << " k=" << d.minFIndex%Q << " solid=" << int(isSolid)
                      << "; scans do not imply this was the first negative timestep" << std::endl;
        }
        if (d.firstBadCell!=ULLONG_MAX) {
            const unsigned long long cell=d.firstBadCell;
            unsigned char isSolid=0;
            Check(cudaMemcpy(&isSolid,solid+cell,1,cudaMemcpyDeviceToHost),"copy invalid cell label");
            std::cerr << "[D3Q15 DIAG] first_observed_invalid_cell step=" << step
                      << " stage=" << stage << " at=" << Location(cell)
                      << " solid=" << int(isSolid) << " f=[";
            for (int k=0;k<Q;++k) {
                double value=0.0;
                Check(cudaMemcpy(&value,populations+static_cast<size_t>(k)*N+cell,
                                 sizeof(value),cudaMemcpyDeviceToHost),"copy invalid population");
                std::cerr << (k?",":"") << std::setprecision(17) << value;
            }
            std::cerr << "]" << std::endl;
            std::cerr.precision(previousPrecision);
            throw std::runtime_error("CUDA D3Q15 diagnostic failure step="+std::to_string(step)+
                                     " stage="+stage+" at="+Location(cell));
        }
    }

    CudaFlow3DResult Run()
    {
        const double tau=0.5+3.0*C.Nu;
        const auto relaxation=L::MakeRelaxation(C.Nu);
        std::cerr << "[D3Q15 PARAMETERS] nu_lu=" << C.Nu << " tau=" << tau
                  << " shear_rate=" << 1.0/tau << " ghost_rate=" << relaxation.S[4]
                  << " u_in_lu=" << C.InletVelocity << " Ma_in=" << std::sqrt(3.0)*C.InletVelocity
                  << " diag_every=" << C.DiagnosticEvery << " diag_from_step=0"
                  << " diag_stages=" << C.DiagnosticStages
                  << " outlet_scheme=" << CudaFlow3DOutletName(C.OutletScheme)
                  << " rho_out=" << C.OutletDensity << std::endl;
        if (C.DiagnosticEvery) Scan(0,"initial",f0);
        const DeviceConfig dc = Device();
        const unsigned B = static_cast<unsigned>(blocks), T = static_cast<unsigned>(C.ThreadsPerBlock);
        const unsigned PB = static_cast<unsigned>(planeBlocks);
        const size_t shared = 2*C.ThreadsPerBlock*sizeof(double);
        CudaFlow3DResult out; bool haveK = false, haveRelK = false; size_t stable = 0; double prevK = 0.0;
        double residual = std::numeric_limits<double>::infinity(), K = 0.0;
        double relK = std::numeric_limits<double>::infinity();
        auto checkKernel = [&](const char *where)
        {
            Check(cudaGetLastError(), where);
            if (C.DebugSynchronizeKernels) Check(cudaDeviceSynchronize(), where);
        };
        auto capture = [&](size_t snapshotStep)
        {
            CudaFlow3DSnapshot snapshot;
            snapshot.Steps = snapshotStep;
            snapshot.RelativeVelocityResidual = residual;
            snapshot.Permeability = K;
            snapshot.PermeabilityRelativeChange = relK;
            CopyFields(snapshot.Ux, snapshot.Uy, snapshot.Uz, snapshot.Rho);
            if (C.OutputCallback) C.OutputCallback(snapshot);
            else out.Snapshots.push_back(std::move(snapshot));
        };
        if (C.OutputCallback) capture(0);
        for (size_t step = 1; C.StopOnConvergenceOnly || step <= C.MaxSteps; ++step)
        {
            const bool diagnostic=C.DiagnosticEvery && step%C.DiagnosticEvery==0;
            if (diagnostic && C.DiagnosticStages) Scan(step,"pre_boundary",f0);
            BoundaryKernel<<<PB, T>>>(f0, solid, dc);                          checkKernel("BoundaryKernel");
            if (diagnostic && C.DiagnosticStages) Scan(step,"post_boundary",f0);
            CollisionKernel<<<B, T>>>(f0, f1, solid, N, limited);              checkKernel("CollisionKernel");
            if (diagnostic && C.DiagnosticStages) Scan(step,"post_collision",f1);
            StreamKernel<<<B, T>>>(f1, f0, dc);                                checkKernel("StreamKernel");
            if (diagnostic) Scan(step,"post_stream",f0);
            MacroKernel<<<B, T, shared>>>(f0, rho, ux, uy, uz, prevUx, prevUy, prevUz,
                                          solid, blockDu, blockU, dc);         checkKernel("MacroKernel");
            ReduceBlocksKernel<<<1, T, shared>>>(blockDu, blockU, blocks, flowReduction);
            checkKernel("ReduceBlocksKernel");
            double hred[2] = {0.0, 0.0};
            Check(cudaMemcpy(hred, flowReduction, 2*sizeof(double), cudaMemcpyDeviceToHost), "copy residual");
            residual = hred[1] > 0.0 ? std::sqrt(hred[0]/hred[1]) : std::sqrt(hred[0]);
            if (step % C.PermeabilityEvery == 0)
            {
                Check(cudaMemset(plane, 0, planeBlocks*5*sizeof(double)), "clear plane");
                const int xin = std::min<int>(static_cast<int>(C.Nx-1), static_cast<int>(C.InletExtension/2));
                const int xout = std::max<int>(xin+1, static_cast<int>(C.Nx-1-C.OutletExtension/2));
                PlaneReductionKernel<<<PB, T>>>(rho, ux, solid, plane, dc, xin, xout);
                checkKernel("PlaneReductionKernel");
                std::vector<double> hp(planeBlocks*5);
                Check(cudaMemcpy(hp.data(), plane, planeBlocks*5*sizeof(double), cudaMemcpyDeviceToHost), "copy plane");
                double ri = 0, ro = 0, ni = 0, no = 0, q = 0;
                for (size_t b = 0; b < planeBlocks; ++b) { ri += hp[5*b]; ro += hp[5*b+1]; ni += hp[5*b+2]; no += hp[5*b+3]; q += hp[5*b+4]; }
                ri = ni ? ri/ni : 0; ro = no ? ro/no : 0;
                const double dp = (ri - ro)/3.0;
                const double Lc = double(C.Nx - C.InletExtension - C.OutletExtension);
                const double mu = 0.5*(ri + ro)*C.Nu;
                K = std::abs(dp) > 1e-30 ? mu*(q/(double(C.Ny)*double(C.Nz)))*Lc/dp : 0.0;
                if (haveK)
                {
                    relK = std::abs(K - prevK)/std::max(std::max(std::abs(K), std::abs(prevK)), 1e-30);
                    haveRelK = true;
                    if (relK < C.PermeabilityRelativeTolerance) ++stable; else stable = 0;
                }
                haveK = true; prevK = K;
            }
            out.Steps = step;
            const bool badReduction = !std::isfinite(hred[0]) || !std::isfinite(hred[1]) || !std::isfinite(residual);
            const bool badPermeability = !std::isfinite(K) || (haveRelK && !std::isfinite(relK));
            if (badReduction || badPermeability)
            {
                out.NumericalFailure = true; out.FailureStep = step;
                std::cerr << "[CUDA D3Q15] numerical failure: non_finite_flow step=" << step
                          << " residual=" << residual << " K=" << K << " relK=" << relK << std::endl;
                // The failure report records the populations after streaming.
                Scan(step,"failure_post_stream",f0);
                throw std::runtime_error("CUDA D3Q15 flow numerical failure at step " + std::to_string(step));
            }
            if (C.ProgressEvery > 0 && step % C.ProgressEvery == 0)
            {
                unsigned long long lim = 0;
                Check(cudaMemcpy(&lim, limited, sizeof(lim), cudaMemcpyDeviceToHost), "copy limited");
                std::cout << "[CUDA D3Q15] step=" << step << " residual=" << residual
                          << " K=" << K << " relK=" << relK << " limited_updates=" << lim << std::endl;
                if (C.ProgressCallback) C.ProgressCallback(step, residual, K, relK);
            }
            if (C.OutputEvery > 0 && step % C.OutputEvery == 0) capture(step);
            if (residual < C.SteadyTolerance && stable >= C.StablePermeabilitySamples) { out.Converged = true; break; }
        }
        out.RelativeVelocityResidual = residual; out.Permeability = K; out.PermeabilityRelativeChange = relK;
        Check(cudaMemcpy(&out.LimitedNodeUpdates, limited, sizeof(unsigned long long), cudaMemcpyDeviceToHost), "copy limited");
        CopyFields(out.Ux, out.Uy, out.Uz, out.Rho);
        for (size_t i = 0; i < N; ++i)
            if (!std::isfinite(out.Ux[i]) || !std::isfinite(out.Uy[i]) || !std::isfinite(out.Uz[i])) ++out.NonFiniteVelocityCount;
        if (out.NonFiniteVelocityCount > 0)
        {
            out.NumericalFailure = true; out.FailureStep = out.Steps;
            throw std::runtime_error("CUDA D3Q15 flow numerical failure: non_finite_velocity_nodes=" +
                                     std::to_string(out.NonFiniteVelocityCount));
        }
        return out;
    }
};

CudaD3Q15FlowSolver::CudaD3Q15FlowSolver(const CudaFlow3DConfig &c, const std::vector<unsigned char> &s)
    : P(new Impl(c, s)) {}
CudaD3Q15FlowSolver::~CudaD3Q15FlowSolver() { delete P; }
const CudaFlow3DConfig &CudaD3Q15FlowSolver::Config() const { return P->C; }
CudaFlow3DResult CudaD3Q15FlowSolver::Run() { return P->Run(); }

} // namespace PeriodicRW
