/*
 * This file is part of LBMRW, a module of the MultiscaleFlow-X open source platform.
 * Copyright (c) 2026 Jiangjiang Wang and Sergio Torres
 * Authors: Jiangjiang Wang and Sergio Torres
 */

#ifndef JFM_CUDA_FLOW_D2Q9_CUH
#define JFM_CUDA_FLOW_D2Q9_CUH

#include <cstddef>
#include <functional>
#include <vector>

namespace PeriodicRW
{

struct CudaFlowSnapshot
{
    size_t Steps = 0;
    bool Converged = false;
    double RelativeVelocityResidual = 0.0;
    double Permeability = 0.0;
    double PermeabilityRelativeChange = 0.0;
    std::vector<double> Ux;
    std::vector<double> Uy;
    std::vector<double> Rho;
};

// MRT flow solver on a D2Q9 lattice.
struct CudaFlowConfig
{
    size_t Nx = 0;
    size_t Ny = 0;
    double Nu = 0.1;
    double InletVelocity = 0.01;
    double OutletDensity = 1.0;
    size_t InletExtension = 50;
    size_t OutletExtension = 50;
    size_t MaxSteps = 10000;
    // Ignore MaxSteps and stop when both velocity and permeability converge.
    bool StopOnConvergenceOnly = false;
    // Frame interval in LBM steps. Zero disables intermediate frames.
    size_t OutputEvery = 0;
    // Host callback for each saved frame.
    std::function<void(const CudaFlowSnapshot &)> OutputCallback;
    // Synchronize after each kernel to locate device errors.
    bool DebugSynchronizeKernels = false;
    // Progress interval in LBM steps. Zero disables reporting.
    // Scan the initial populations and repeat every N steps.
    // A failure triggers a scan even if periodic checks are off.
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

struct CudaFlowResult
{
    bool Converged = false;
    bool NumericalFailure = false;
    size_t FailureStep = 0;
    size_t NonFiniteVelocityCount = 0;
    size_t Steps = 0;
    double RelativeVelocityResidual = 0.0;
    double Permeability = 0.0;
    double PermeabilityRelativeChange = 0.0;
    std::vector<double> Ux;
    std::vector<double> Uy;
    std::vector<double> Rho;
    std::vector<CudaFlowSnapshot> Snapshots;
};

class CudaD2Q9FlowSolver
{
public:
    CudaD2Q9FlowSolver(const CudaFlowConfig &config,
                       const std::vector<unsigned char> &solid);
    ~CudaD2Q9FlowSolver();

    CudaD2Q9FlowSolver(const CudaD2Q9FlowSolver &) = delete;
    CudaD2Q9FlowSolver &operator=(const CudaD2Q9FlowSolver &) = delete;

    CudaFlowResult Run();
    const CudaFlowConfig &Config() const;

private:
    struct Impl;
    Impl *P = nullptr;
};

} // namespace PeriodicRW

#endif
