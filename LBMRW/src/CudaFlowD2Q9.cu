/*
 * This file is part of LBMRW, a module of the MultiscaleFlow-X open source platform.
 * Copyright (c) 2026 Jiangjiang Wang and Sergio Torres
 * Authors: Jiangjiang Wang and Sergio Torres
 */

#include "CudaFlowD2Q9.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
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

constexpr int Q = 9;
constexpr double W[Q] = {4.0/9.0, 1.0/9.0, 1.0/9.0, 1.0/9.0, 1.0/9.0,
                          1.0/36.0, 1.0/36.0, 1.0/36.0, 1.0/36.0};
constexpr int CX[Q] = {0, 1, 0, -1, 0, 1, -1, -1, 1};
constexpr int CY[Q] = {0, 0, 1, 0, -1, 1, 1, -1, -1};
constexpr int OPP[Q] = {0, 3, 4, 1, 2, 7, 8, 5, 6};
constexpr double M[Q][Q] = {
    {1,1,1,1,1,1,1,1,1},
    {-4,-1,-1,-1,-1,2,2,2,2},
    {4,-2,-2,-2,-2,1,1,1,1},
    {0,1,0,-1,0,1,-1,-1,1},
    {0,-2,0,2,0,1,-1,-1,1},
    {0,0,1,0,-1,1,1,-1,-1},
    {0,0,-2,0,2,1,1,-1,-1},
    {0,1,-1,1,-1,0,0,0,0},
    {0,0,0,0,0,1,-1,1,-1}
};

inline void Check(cudaError_t e, const char *where)
{
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("CudaD2Q9Flow: ") + where + ": " + cudaGetErrorString(e));
}

inline void Require(bool ok, const std::string &message)
{
    if (!ok) throw std::runtime_error(message);
}

__constant__ double d_M[Q*Q];
__constant__ double d_Minv[Q*Q];
__constant__ double d_S[Q];
__constant__ int d_cx[Q];
__constant__ int d_cy[Q];
__constant__ int d_opp[Q];
__constant__ double d_w[Q];

struct DeviceConfig
{
    int Nx, Ny;
    int xBegin, xEnd;
    double uIn, rhoOut;
    bool openX;
};

__device__ __forceinline__ size_t Id(int x, int y, int nx) {
    return static_cast<size_t>(x) + static_cast<size_t>(nx)*static_cast<size_t>(y);
}

__global__ void InitializeKernel(double *f0, double *f1,
                                 double *rho, double *ux, double *uy,
                                 double *prevUx, double *prevUy,
                                 const unsigned char *solid, DeviceConfig c)
{
    const size_t cell = static_cast<size_t>(blockIdx.x)*blockDim.x + threadIdx.x;
    const size_t n = static_cast<size_t>(c.Nx)*static_cast<size_t>(c.Ny);
    if (cell >= n) return;
    const bool fluid = solid[cell] == 0;
    rho[cell] = fluid ? 1.0 : 0.0;
    ux[cell] = uy[cell] = 0.0;
    prevUx[cell] = prevUy[cell] = 0.0;
    for (int k=0; k<Q; ++k) {
        // Initialize solid nodes before the first bounce back.
        const double v = d_w[k];
        f0[static_cast<size_t>(k)*n + cell] = v;
        f1[static_cast<size_t>(k)*n + cell] = v;
    }
}

__global__ void BoundaryKernel(double *f, const unsigned char *solid, DeviceConfig c)
{
    const int y = static_cast<int>(blockIdx.x)*blockDim.x + threadIdx.x;
    if (y >= c.Ny) return;
    const size_t left = Id(0,y,c.Nx);
    if (solid[left] == 0) {
        const size_t n = static_cast<size_t>(c.Nx)*static_cast<size_t>(c.Ny);
        const double rho = (f[0*n + left] + f[2*n + left] + f[4*n + left] +
                            2.0*(f[3*n + left] + f[6*n + left] + f[7*n + left]))/(1.0-c.uIn);
        f[1*n + left] = f[3*n + left] + (2.0/3.0)*rho*c.uIn;
        f[5*n + left] = f[7*n + left] + (1.0/6.0)*rho*c.uIn -
                        0.5*(f[2*n + left] - f[4*n + left]);
        f[8*n + left] = f[6*n + left] + (1.0/6.0)*rho*c.uIn +
                        0.5*(f[2*n + left] - f[4*n + left]);
    }
    const size_t right = Id(c.Nx-1,y,c.Nx);
    if (solid[right] == 0) {
        const size_t n = static_cast<size_t>(c.Nx)*static_cast<size_t>(c.Ny);
        const double rho = c.rhoOut;
        const double vx = -1.0 + (f[0*n+right] + f[2*n+right] + f[4*n+right] +
                                  2.0*(f[1*n+right] + f[5*n+right] + f[8*n+right]))/rho;
        f[3*n+right] = f[1*n+right] - (2.0/3.0)*rho*vx;
        f[7*n+right] = f[5*n+right] - (1.0/6.0)*rho*vx +
                        0.5*(f[2*n+right] - f[4*n+right]);
        f[6*n+right] = f[8*n+right] - (1.0/6.0)*rho*vx -
                        0.5*(f[2*n+right] - f[4*n+right]);
    }
}

__global__ void CollisionKernel(const double *f, double *post,
                                const unsigned char *solid, DeviceConfig c)
{
    const size_t cell = static_cast<size_t>(blockIdx.x)*blockDim.x + threadIdx.x;
    const size_t n = static_cast<size_t>(c.Nx)*static_cast<size_t>(c.Ny);
    if (cell >= n) return;
    if (solid[cell] != 0) {
        for (int k=0; k<Q; ++k)
            post[static_cast<size_t>(k)*n + cell] = f[static_cast<size_t>(d_opp[k])*n + cell];
        return;
    }
    double a[Q], m[Q], mp[Q], neq[Q];
    double rho=0.0, vx=0.0, vy=0.0;
    for (int k=0; k<Q; ++k) {
        a[k] = f[static_cast<size_t>(k)*n + cell];
        rho += a[k]; vx += a[k]*d_cx[k]; vy += a[k]*d_cy[k];
    }
    vx /= rho; vy /= rho;
    for (int r=0; r<Q; ++r) {
        double v=0.0;
        for (int k=0; k<Q; ++k) v += d_M[r*Q+k]*a[k];
        m[r]=v;
    }
    const double vv=vx*vx+vy*vy;
    const double target[Q] = {
        rho,
        -2.0*rho + 3.0*rho*vv,
        9.0*rho*vx*vx*vy*vy + rho - 3.0*rho*vv,
        rho*vx,
        -rho*vx + 3.0*rho*vx*vy*vy,
        rho*vy,
        -rho*vy + 3.0*rho*vy*vx*vx,
        rho*(vx*vx-vy*vy),
        rho*vx*vy
    };
    for (int r=0; r<Q; ++r) mp[r] = d_S[r]*(m[r]-target[r]);
    for (int k=0; k<Q; ++k) {
        double v=0.0;
        for (int r=0; r<Q; ++r) v += d_Minv[k*Q+r]*mp[r];
        neq[k]=v;
    }
    double alpha=1.0, alphaMin=1.0;
    for (int iter=0; iter<1000; ++iter) {
        bool invalid=false;
        for (int k=0; k<Q; ++k) {
            const double candidate=a[k]-alpha*neq[k];
            if (candidate < -1.0e-12) {
                invalid=true;
                const double den=neq[k];
                if (den != 0.0) alphaMin=fmin(alphaMin,a[k]/den);
            }
        }
        if (!invalid) break;
        alpha=alphaMin;
    }
    for (int k=0; k<Q; ++k)
        post[static_cast<size_t>(k)*n + cell] = a[k]-alpha*neq[k];
}

__global__ void StreamKernel(const double *post, double *f,
                             const unsigned char *solid, DeviceConfig c)
{
    const size_t cell = static_cast<size_t>(blockIdx.x)*blockDim.x + threadIdx.x;
    const size_t n = static_cast<size_t>(c.Nx)*static_cast<size_t>(c.Ny);
    if (cell >= n) return;
    const int x=static_cast<int>(cell % static_cast<size_t>(c.Nx));
    const int y=static_cast<int>(cell / static_cast<size_t>(c.Nx));
    for (int k=0; k<Q; ++k) {
        int nx=x+d_cx[k], ny=y+d_cy[k];
        if (ny < 0) ny += c.Ny;
        if (ny >= c.Ny) ny -= c.Ny;
        if (c.openX) {
            if (nx < 0 || nx >= c.Nx) continue;
        } else {
            if (nx < 0) nx += c.Nx;
            if (nx >= c.Nx) nx -= c.Nx;
        }
        f[static_cast<size_t>(k)*n + Id(nx,ny,c.Nx)] =
            post[static_cast<size_t>(k)*n + cell];
    }
}

__global__ void MacroKernel(const double *f, double *rho, double *ux, double *uy,
                            double *prevUx, double *prevUy,
                            const unsigned char *solid, double *blockSumDu,
                            double *blockSumU, DeviceConfig c)
{
    extern __shared__ double shared[];
    double *sd=shared, *su=shared+blockDim.x;
    const size_t cell=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    const size_t n=static_cast<size_t>(c.Nx)*static_cast<size_t>(c.Ny);
    double du2=0.0, u2=0.0;
    if (cell<n && solid[cell]==0) {
        double r=0.0,x=0.0,y=0.0;
        for(int k=0;k<Q;++k){const double v=f[static_cast<size_t>(k)*n+cell];r+=v;x+=v*d_cx[k];y+=v*d_cy[k];}
        x/=r; y/=r; rho[cell]=r; ux[cell]=x; uy[cell]=y;
        const int cellX = static_cast<int>(cell % static_cast<size_t>(c.Nx));
        const bool inCore = cellX >= c.xBegin && cellX < c.xEnd;
        const double dx=x-prevUx[cell], dy=y-prevUy[cell];
        if (inCore) { du2=dx*dx+dy*dy; u2=x*x+y*y; }
        prevUx[cell]=x; prevUy[cell]=y;
    } else if (cell<n) { rho[cell]=ux[cell]=uy[cell]=0.0; prevUx[cell]=prevUy[cell]=0.0; }
    sd[threadIdx.x]=du2; su[threadIdx.x]=u2; __syncthreads();
    for(unsigned s=blockDim.x/2;s>0;s>>=1){if(threadIdx.x<s){sd[threadIdx.x]+=sd[threadIdx.x+s];su[threadIdx.x]+=su[threadIdx.x+s];}__syncthreads();}
    if(threadIdx.x==0){blockSumDu[blockIdx.x]=sd[0];blockSumU[blockIdx.x]=su[0];}
}

__global__ void PlaneReductionKernel(const double *rho, const double *ux,
                                      const unsigned char *solid,
                                      double *out, DeviceConfig c,
                                      int xin, int xout)
{
    const int y=static_cast<int>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(y>=c.Ny)return;
    const size_t ni=static_cast<size_t>(c.Nx)*static_cast<size_t>(c.Ny);
    const size_t i=Id(xin,y,c.Nx), o=Id(xout,y,c.Nx);
    double *base=out+5*static_cast<size_t>(blockIdx.x);
    if(solid[i]==0){atomicAdd(base+0,rho[i]);atomicAdd(base+2,1.0);}
    if(solid[o]==0){atomicAdd(base+1,rho[o]);atomicAdd(base+3,1.0);if(ux[o]>0.0)atomicAdd(base+4,ux[o]);}
    (void)ni;
}

__global__ void ReduceBlocksKernel(const double *du, const double *u,
                                   size_t n, double *out)
{
    extern __shared__ double shared[];
    double *sd=shared, *su=shared+blockDim.x;
    double a=0.0,b=0.0;
    for(size_t i=threadIdx.x;i<n;i+=blockDim.x){a+=du[i];b+=u[i];}
    sd[threadIdx.x]=a;su[threadIdx.x]=b;__syncthreads();
    for(unsigned s=blockDim.x/2;s>0;s>>=1){if(threadIdx.x<s){sd[threadIdx.x]+=sd[threadIdx.x+s];su[threadIdx.x]+=su[threadIdx.x+s];}__syncthreads();}
    if(threadIdx.x==0){out[0]=sd[0];out[1]=su[0];}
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
        double r=0.0, jx=0.0, jy=0.0;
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
            r+=value; jx+=value*d_cx[k]; jy+=value*d_cy[k];
        }
        if (!solid[cell]) {
            d.fluid=1;
            if (!isfinite(r)) { d.nonfiniteRho=1; invalid=true; }
            else {
                d.minRho=d.maxRho=r; d.minRhoCell=d.maxRhoCell=cell;
                if (r<=0.0) { d.nonpositiveRho=1; invalid=true; }
                else {
                    const double speed=hypot(jx/r,jy/r);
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


void Invert9(const double aIn[Q][Q], double out[Q][Q])
{
    double a[Q][2*Q]{};
    for(int i=0;i<Q;++i)for(int j=0;j<Q;++j){a[i][j]=aIn[i][j];a[i][j+Q]=(i==j?1.0:0.0);}
    for(int col=0;col<Q;++col){int pivot=col;for(int i=col+1;i<Q;++i)if(std::abs(a[i][col])>std::abs(a[pivot][col]))pivot=i;Require(std::abs(a[pivot][col])>1e-14,"MRT matrix is singular");for(int j=0;j<2*Q;++j)std::swap(a[col][j],a[pivot][j]);const double d=a[col][col];for(int j=0;j<2*Q;++j)a[col][j]/=d;for(int i=0;i<Q;++i)if(i!=col){const double f=a[i][col];for(int j=0;j<2*Q;++j)a[i][j]-=f*a[col][j];}}
    for(int i=0;i<Q;++i)for(int j=0;j<Q;++j)out[i][j]=a[i][j+Q];
}

} // namespace

struct CudaD2Q9FlowSolver::Impl
{
    CudaFlowConfig C;
    size_t N=0, blocks=0;
    unsigned char *solid=nullptr;
    double *f0=nullptr,*f1=nullptr,*rho=nullptr,*ux=nullptr,*uy=nullptr,*prevUx=nullptr,*prevUy=nullptr;
    double *blockDu=nullptr,*blockU=nullptr,*flowReduction=nullptr,*plane=nullptr;
    FlowDiagnostic *diagnosticBlock=nullptr,*diagnosticResult=nullptr;
    size_t diagnosticBlocks=0;
    bool reportedNegative=false;

    explicit Impl(const CudaFlowConfig &c,const std::vector<unsigned char>&s):C(c),N(c.Nx*c.Ny)
    {
        Require(C.Nx>1&&C.Ny>0&&s.size()==N,"invalid CUDA flow geometry");
        Require(C.InletExtension + C.OutletExtension < C.Nx,
                "inlet/outlet extensions leave no core domain");
        Require(C.PermeabilityEvery > 0 && C.StablePermeabilitySamples > 0,
                "invalid CUDA flow diagnostic interval");
        Require(C.InletVelocity>0.0&&C.InletVelocity<1.0&&C.Nu>0.0&&
                C.SteadyTolerance>0.0&&C.PermeabilityRelativeTolerance>0.0,
                "invalid CUDA flow parameters");
        Check(cudaSetDevice(C.Device),"cudaSetDevice");
        cudaDeviceProp prop{}; Check(cudaGetDeviceProperties(&prop,C.Device),"cudaGetDeviceProperties");
        Require(C.ThreadsPerBlock>=32&&C.ThreadsPerBlock<=static_cast<size_t>(prop.maxThreadsPerBlock)&&C.ThreadsPerBlock%32==0,"invalid flow threads");
        blocks=(N+C.ThreadsPerBlock-1)/C.ThreadsPerBlock;
        Check(cudaMalloc(&solid,N*sizeof(unsigned char)),"cudaMalloc solid");
        Check(cudaMalloc(&f0,Q*N*sizeof(double)),"cudaMalloc f0"); Check(cudaMalloc(&f1,Q*N*sizeof(double)),"cudaMalloc f1");
        Check(cudaMalloc(&rho,N*sizeof(double)),"cudaMalloc rho"); Check(cudaMalloc(&ux,N*sizeof(double)),"cudaMalloc ux"); Check(cudaMalloc(&uy,N*sizeof(double)),"cudaMalloc uy");
        Check(cudaMalloc(&prevUx,N*sizeof(double)),"cudaMalloc prevUx"); Check(cudaMalloc(&prevUy,N*sizeof(double)),"cudaMalloc prevUy");
        Check(cudaMalloc(&blockDu,blocks*sizeof(double)),"cudaMalloc blockDu"); Check(cudaMalloc(&blockU,blocks*sizeof(double)),"cudaMalloc blockU");
        Check(cudaMalloc(&flowReduction,2*sizeof(double)),"cudaMalloc flow reduction");
        const size_t planeBlocks=(C.Ny+C.ThreadsPerBlock-1)/C.ThreadsPerBlock; Check(cudaMalloc(&plane,planeBlocks*5*sizeof(double)),"cudaMalloc plane");
        diagnosticBlocks=(N+DiagnosticThreads-1)/DiagnosticThreads;
        Check(cudaMalloc(&diagnosticBlock,diagnosticBlocks*sizeof(FlowDiagnostic)),"cudaMalloc diagnostic blocks");
        Check(cudaMalloc(&diagnosticResult,sizeof(FlowDiagnostic)),"cudaMalloc diagnostic result");
        Check(cudaMemcpy(solid,s.data(),N*sizeof(unsigned char),cudaMemcpyHostToDevice),"copy solid");
        double inv[Q][Q]; Invert9(M,inv); double ss[Q]={0,0,0,0,0,0,0,0,0};
        const double tau=3.0*C.Nu+0.5; const double sShear=8.0*(2.0-1.0/tau)/(8.0-1.0/tau);
        ss[1]=ss[2]=ss[7]=ss[8]=1.0/tau; ss[4]=ss[6]=sShear;
        Check(cudaMemcpyToSymbol(d_M,M,sizeof(M)),"copy M"); Check(cudaMemcpyToSymbol(d_Minv,inv,sizeof(inv)),"copy Minv");
        Check(cudaMemcpyToSymbol(d_S,ss,sizeof(ss)),"copy S"); Check(cudaMemcpyToSymbol(d_cx,CX,sizeof(CX)),"copy cx"); Check(cudaMemcpyToSymbol(d_cy,CY,sizeof(CY)),"copy cy"); Check(cudaMemcpyToSymbol(d_opp,OPP,sizeof(OPP)),"copy opp"); Check(cudaMemcpyToSymbol(d_w,W,sizeof(W)),"copy weights");
        DeviceConfig dc{static_cast<int>(C.Nx),static_cast<int>(C.Ny),
                        static_cast<int>(C.InletExtension),
                        static_cast<int>(C.Nx-C.OutletExtension),
                        C.InletVelocity,C.OutletDensity,C.OpenX};
        InitializeKernel<<<static_cast<unsigned>(blocks),static_cast<unsigned>(C.ThreadsPerBlock)>>>(f0,f1,rho,ux,uy,prevUx,prevUy,solid,dc); Check(cudaGetLastError(),"InitializeKernel"); Check(cudaDeviceSynchronize(),"initialize synchronize");
    }
    ~Impl(){cudaFree(solid);cudaFree(f0);cudaFree(f1);cudaFree(rho);cudaFree(ux);cudaFree(uy);cudaFree(prevUx);cudaFree(prevUy);cudaFree(blockDu);cudaFree(blockU);cudaFree(flowReduction);cudaFree(plane);cudaFree(diagnosticBlock);cudaFree(diagnosticResult);}

    std::string Location(unsigned long long cell) const
    {
        if (cell==ULLONG_MAX || cell>=N) return "none";
        const size_t x=cell%C.Nx, y=(cell/C.Nx)%C.Ny;
        const char *region=x==0?"inlet_boundary":(x==C.Nx-1?"outlet_boundary":
            (x<C.InletExtension?"inlet_buffer":(x>=C.Nx-C.OutletExtension?"outlet_buffer":"porous_core")));
        return "("+std::to_string(x)+","+std::to_string(y)+","+region+")";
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
        const auto previousPrecision=std::cerr.precision();
        std::cerr << std::setprecision(12)
                  << "[D2Q9 DIAG] step=" << step << " stage=" << stage
                  << " rho_min=" << d.minRho << " rho_min_at=" << Location(d.minRhoCell)
                  << " rho_max=" << d.maxRho << " rho_max_at=" << Location(d.maxRhoCell)
                  << " umax=" << d.maxSpeed << " Ma_max=" << std::sqrt(3.0)*d.maxSpeed
                  << " umax_at=" << Location(d.maxSpeedCell)
                  << " f_min=" << d.minF << " f_max=" << d.maxF
                  << " negative_f=" << d.negativeF << " nonfinite_f=" << d.nonfiniteF
                  << " nonpositive_rho=" << d.nonpositiveRho
                  << " nonfinite_rho=" << d.nonfiniteRho
                  << " nonfinite_u=" << d.nonfiniteVelocity << std::endl;
        std::cerr.precision(previousPrecision);
        if (d.negativeF && !reportedNegative) {
            reportedNegative=true;
            const unsigned long long cell=d.minFIndex/Q;
            unsigned char isSolid=0;
            Check(cudaMemcpy(&isSolid,solid+cell,1,cudaMemcpyDeviceToHost),"copy negative-f cell label");
            std::cerr << "[D2Q9 DIAG] first_observed_negative_population step=" << step
                      << " stage=" << stage << " at=" << Location(cell)
                      << " k=" << d.minFIndex%Q << " solid=" << int(isSolid)
                      << "; scans do not imply this was the first negative timestep" << std::endl;
        }
        if (d.firstBadCell!=ULLONG_MAX) {
            const unsigned long long cell=d.firstBadCell;
            unsigned char isSolid=0;
            Check(cudaMemcpy(&isSolid,solid+cell,1,cudaMemcpyDeviceToHost),"copy invalid cell label");
            std::cerr << "[D2Q9 DIAG] first_observed_invalid_cell step=" << step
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
            throw std::runtime_error("CUDA D2Q9 diagnostic failure step="+std::to_string(step)+
                                     " stage="+stage+" at="+Location(cell));
        }
    }

    CudaFlowResult Run()
    {
        const double tau=0.5+3.0*C.Nu;
        std::cerr << "[D2Q9 PARAMETERS] nu_lu=" << C.Nu << " tau=" << tau
                  << " viscous_rate=" << 1.0/tau
                  << " kinetic_rate=" << 8.0*(2.0-1.0/tau)/(8.0-1.0/tau)
                  << " u_in_lu=" << C.InletVelocity << " Ma_in=" << std::sqrt(3.0)*C.InletVelocity
                  << " diag_every=" << C.DiagnosticEvery << " diag_from_step=0"
                  << " diag_stages=" << C.DiagnosticStages << std::endl;
        if (C.DiagnosticEvery) Scan(0,"initial",f0);
        DeviceConfig dc{static_cast<int>(C.Nx),static_cast<int>(C.Ny),
                        static_cast<int>(C.InletExtension),
                        static_cast<int>(C.Nx-C.OutletExtension),
                        C.InletVelocity,C.OutletDensity,C.OpenX};
        const size_t planeBlocks=(C.Ny+C.ThreadsPerBlock-1)/C.ThreadsPerBlock;
        CudaFlowResult out; bool haveK=false; bool haveRelK=false; size_t stable=0; double prevK=0.0;
        double residual=std::numeric_limits<double>::infinity(), K=0.0, relK=std::numeric_limits<double>::infinity();
        auto capture = [&](size_t snapshotStep)
        {
            CudaFlowSnapshot snapshot;
            snapshot.Steps=snapshotStep;
            snapshot.RelativeVelocityResidual=residual;
            snapshot.Permeability=K;
            snapshot.PermeabilityRelativeChange=relK;
            snapshot.Ux.resize(N); snapshot.Uy.resize(N); snapshot.Rho.resize(N);
            Check(cudaMemcpy(snapshot.Ux.data(),ux,N*sizeof(double),cudaMemcpyDeviceToHost),"copy snapshot Ux");
            Check(cudaMemcpy(snapshot.Uy.data(),uy,N*sizeof(double),cudaMemcpyDeviceToHost),"copy snapshot Uy");
            Check(cudaMemcpy(snapshot.Rho.data(),rho,N*sizeof(double),cudaMemcpyDeviceToHost),"copy snapshot rho");
            if(C.OutputCallback) C.OutputCallback(snapshot);
            else out.Snapshots.push_back(std::move(snapshot));
        };
        auto checkKernel = [&](const char *where)
        {
            Check(cudaGetLastError(), where);
            if (C.DebugSynchronizeKernels)
                Check(cudaDeviceSynchronize(), where);
        };
        // Output the initial field before the first LBM update.
        if(C.OutputCallback) capture(0);
        for(size_t step=1; C.StopOnConvergenceOnly || step<=C.MaxSteps; ++step){
            const bool diagnostic=C.DiagnosticEvery && step%C.DiagnosticEvery==0;
            BoundaryKernel<<<static_cast<unsigned>((C.Ny+C.ThreadsPerBlock-1)/C.ThreadsPerBlock),static_cast<unsigned>(C.ThreadsPerBlock)>>>(f0,solid,dc);
            checkKernel("BoundaryKernel");
            if (diagnostic && C.DiagnosticStages) Scan(step,"post_boundary",f0);
            CollisionKernel<<<static_cast<unsigned>(blocks),static_cast<unsigned>(C.ThreadsPerBlock)>>>(f0,f1,solid,dc);
            checkKernel("CollisionKernel");
            if (diagnostic && C.DiagnosticStages) Scan(step,"post_collision",f1);
            StreamKernel<<<static_cast<unsigned>(blocks),static_cast<unsigned>(C.ThreadsPerBlock)>>>(f1,f0,solid,dc);
            checkKernel("StreamKernel");
            if (diagnostic) Scan(step,"post_stream",f0);
            MacroKernel<<<static_cast<unsigned>(blocks),static_cast<unsigned>(C.ThreadsPerBlock),2*C.ThreadsPerBlock*sizeof(double)>>>(f0,rho,ux,uy,prevUx,prevUy,solid,blockDu,blockU,dc);
            checkKernel("MacroKernel");
            ReduceBlocksKernel<<<1,static_cast<unsigned>(C.ThreadsPerBlock),2*C.ThreadsPerBlock*sizeof(double)>>>(blockDu,blockU,blocks,flowReduction);
            checkKernel("ReduceBlocksKernel");
            double hred[2]={0.0,0.0}; Check(cudaMemcpy(hred,flowReduction,2*sizeof(double),cudaMemcpyDeviceToHost),"copy residual");
            residual=hred[1]>0.0?std::sqrt(hred[0]/hred[1]):std::sqrt(hred[0]);
            if(step%C.PermeabilityEvery==0){Check(cudaMemset(plane,0,planeBlocks*5*sizeof(double)),"clear plane");int xin=std::min<int>(static_cast<int>(C.Nx-1),static_cast<int>(C.InletExtension/2));int xout=std::max<int>(xin+1,static_cast<int>(C.Nx-1-C.OutletExtension/2));PlaneReductionKernel<<<static_cast<unsigned>(planeBlocks),static_cast<unsigned>(C.ThreadsPerBlock)>>>(rho,ux,solid,plane,dc,xin,xout);checkKernel("PlaneReductionKernel");std::vector<double> hp(planeBlocks*5);Check(cudaMemcpy(hp.data(),plane,planeBlocks*5*sizeof(double),cudaMemcpyDeviceToHost),"copy plane");double ri=0,ro=0,ni=0,no=0,q=0;for(size_t b=0;b<planeBlocks;++b){ri+=hp[5*b];ro+=hp[5*b+1];ni+=hp[5*b+2];no+=hp[5*b+3];q+=hp[5*b+4];}ri=ni?ri/ni:0;ro=no?ro/no:0;const double dp=(ri-ro)/3.0;const double L=double(C.Nx-C.InletExtension-C.OutletExtension);const double mu=0.5*(ri+ro)*C.Nu;K=std::abs(dp)>1e-30?mu*(q/(double(C.Ny)))*L/dp:0;if(haveK){relK=std::abs(K-prevK)/std::max(std::max(std::abs(K),std::abs(prevK)),1e-30);haveRelK=true;if(relK<C.PermeabilityRelativeTolerance)++stable;else stable=0;}haveK=true;prevK=K;}
            out.Steps=step;
            const bool badReduction=!std::isfinite(hred[0])||!std::isfinite(hred[1])||!std::isfinite(residual);
            const bool badPermeability=!std::isfinite(K)||(haveRelK&&!std::isfinite(relK));
            if(badReduction||badPermeability){
                out.NumericalFailure=true;
                out.FailureStep=step;
                std::cerr<<"[CUDA flow] numerical failure: non_finite_flow step="<<step
                         <<" residual="<<residual<<" K="<<K
                         <<" permeability_relative_change="<<relK
                         <<" reduction0="<<hred[0]<<" reduction1="<<hred[1]<<std::endl;
                Scan(step,"failure_post_stream",f0);
                throw std::runtime_error("CUDA flow numerical failure: non_finite_flow at step " + std::to_string(step));
            }
            if(C.ProgressEvery>0 && step%C.ProgressEvery==0)
                std::cout << "[CUDA flow] step=" << step
                          << " residual=" << residual
                          << " K=" << K << std::endl;
            if(C.OutputEvery>0&&step%C.OutputEvery==0) capture(step);
            if(residual<C.SteadyTolerance&&stable>=C.StablePermeabilitySamples){out.Converged=true;break;}
        }
        out.RelativeVelocityResidual=residual;out.Permeability=K;out.PermeabilityRelativeChange=relK;out.Ux.resize(N);out.Uy.resize(N);out.Rho.resize(N);Check(cudaMemcpy(out.Ux.data(),ux,N*sizeof(double),cudaMemcpyDeviceToHost),"copy Ux");Check(cudaMemcpy(out.Uy.data(),uy,N*sizeof(double),cudaMemcpyDeviceToHost),"copy Uy");Check(cudaMemcpy(out.Rho.data(),rho,N*sizeof(double),cudaMemcpyDeviceToHost),"copy rho");for(size_t i=0;i<N;++i)if(!std::isfinite(out.Ux[i])||!std::isfinite(out.Uy[i]))++out.NonFiniteVelocityCount;if(out.NonFiniteVelocityCount>0){out.NumericalFailure=true;out.FailureStep=out.Steps;std::cerr<<"[CUDA flow] numerical failure: non_finite_flow step="<<out.FailureStep<<" nonfinite_velocity_nodes="<<out.NonFiniteVelocityCount<<std::endl;throw std::runtime_error("CUDA flow numerical failure: non_finite_velocity_nodes=" + std::to_string(out.NonFiniteVelocityCount));}return out;
    }
};

CudaD2Q9FlowSolver::CudaD2Q9FlowSolver(const CudaFlowConfig&c,const std::vector<unsigned char>&s):P(new Impl(c,s)){}
CudaD2Q9FlowSolver::~CudaD2Q9FlowSolver(){delete P;}
const CudaFlowConfig&CudaD2Q9FlowSolver::Config()const{return P->C;}
CudaFlowResult CudaD2Q9FlowSolver::Run(){return P->Run();}

} // namespace PeriodicRW
