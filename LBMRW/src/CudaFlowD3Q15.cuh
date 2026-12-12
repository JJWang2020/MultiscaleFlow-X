/*
 * This file is part of LBMRW, a module of the MultiscaleFlow-X open source platform.
 * Copyright (c) 2026 Jiangjiang Wang and Sergio Torres
 * Authors: Jiangjiang Wang and Sergio Torres
 */

#ifndef JFM_CUDA_FLOW_D3Q15_CUH
#define JFM_CUDA_FLOW_D3Q15_CUH

// MRT flow solver on a D3Q15 lattice. D3Q15Core.h defines the node updates.
// Flow is along x, with a Zou-He velocity inlet at x=0 and prescribed
// outlet density at x=Nx-1. Both transverse directions are periodic.
// Linear index: i = x + Nx*(y + Ny*z).

#include <cstddef>
#include <functional>
#include <vector>

namespace PeriodicRW
{

enum class CudaFlow3DOutlet { LocalDensity, NonEquilibriumPressure };

inline const char *CudaFlow3DOutletName(CudaFlow3DOutlet scheme)
{
    return scheme==CudaFlow3DOutlet::NonEquilibriumPressure ? "nee_pressure" : "local_density";
}

struct CudaFlow3DSnapshot
{
    size_t Steps = 0;
    bool Converged = false;
    double RelativeVelocityResidual = 0.0;
    double Permeability = 0.0;
    double PermeabilityRelativeChange = 0.0;
    std::vector<double> Ux;
    std::vector<double> Uy;
    std::vector<double> Uz;
    std::vector<double> Rho;
};

struct CudaFlow3DConfig
{
    size_t Nx = 0;
    size_t Ny = 0;
    size_t Nz = 0;
    double Nu = 0.1;
    double InletVelocity = 0.01;
    double OutletDensity = 1.0;
    // In auto mode the driver selects pressure NEE for Pe >= 3000
    // and local density reconstruction below that threshold.
    CudaFlow3DOutlet OutletScheme = CudaFlow3DOutlet::LocalDensity;
    size_t InletExtension = 50;
    size_t OutletExtension = 50;
    size_t MaxSteps = 10000;
    // Ignore MaxSteps until both velocity and permeability converge.
    bool StopOnConvergenceOnly = false;
    // Copy a host-side flow frame every OutputEvery LBM steps (0 disables).
    size_t OutputEvery = 0;
    std::function<void(const CudaFlow3DSnapshot &)> OutputCallback;
    // Report convergence diagnostics without copying the full velocity field.
    std::function<void(size_t,double,double,double)> ProgressCallback;
    // Synchronize after each kernel to locate device errors.
    bool DebugSynchronizeKernels = false;
    // Zero disables periodic scans. A nonfinite residual triggers a scan
    // regardless of the interval. DiagnosticStages checks each update stage.
    size_t DiagnosticEvery = 0;
    bool DiagnosticStages = false;
    size_t ProgressEvery = 0;
    size_t PermeabilityEvery = 100;
    size_t ThreadsPerBlock = 256;
    double SteadyTolerance = 1.0e-7;
    double PermeabilityRelativeTolerance = 1.0e-3;
    size_t StablePermeabilitySamples = 5;
    bool OpenX = true;
    int Device = 0;
};

struct CudaFlow3DResult
{
    bool Converged = false;
    bool NumericalFailure = false;
    size_t FailureStep = 0;
    size_t NonFiniteVelocityCount = 0;
    size_t Steps = 0;
    double RelativeVelocityResidual = 0.0;
    double Permeability = 0.0;
    double PermeabilityRelativeChange = 0.0;
    // Number of node updates with reduced relaxation (alpha < 1).
    unsigned long long LimitedNodeUpdates = 0;
    std::vector<double> Ux;
    std::vector<double> Uy;
    std::vector<double> Uz;
    std::vector<double> Rho;
    std::vector<CudaFlow3DSnapshot> Snapshots;
};

// Device memory needed by populations, fields and compact diagnostic reductions.
size_t CudaD3Q15RequiredBytes(size_t nx, size_t ny, size_t nz);

class CudaD3Q15FlowSolver
{
public:
    CudaD3Q15FlowSolver(const CudaFlow3DConfig &config,
                        const std::vector<unsigned char> &solid);
    ~CudaD3Q15FlowSolver();

    CudaD3Q15FlowSolver(const CudaD3Q15FlowSolver &) = delete;
    CudaD3Q15FlowSolver &operator=(const CudaD3Q15FlowSolver &) = delete;

    CudaFlow3DResult Run();
    const CudaFlow3DConfig &Config() const;

private:
    struct Impl;
    Impl *P = nullptr;
};

} // namespace PeriodicRW

#endif
