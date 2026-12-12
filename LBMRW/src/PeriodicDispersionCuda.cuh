/*
 * This file is part of LBMRW, a module of the MultiscaleFlow-X open source platform.
 * Copyright (c) 2026 Jiangjiang Wang and Sergio Torres
 * Authors: Jiangjiang Wang and Sergio Torres
 */

// CUDA particle engine for the periodic random-walk solver.
// The CPU implementation in PeriodicDispersion.h remains the reference path.
#ifndef JFM_PERIODIC_DISPERSION_CUDA_CUH
#define JFM_PERIODIC_DISPERSION_CUDA_CUH

#include "PeriodicDispersion.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace PeriodicRW
{

struct CudaDeviceInfo
{
    int Device = -1;
    int Major = 0;
    int Minor = 0;
    int Multiprocessors = 0;
    int MaxThreadsPerBlock = 0;
    int MaxThreadsPerSM = 0;
    size_t GlobalMemory = 0;
    std::string Name;
};

// Reports the device selected by CUDA. This call does not allocate particle
// or grid storage and is safe to use before constructing the engine.
CudaDeviceInfo QueryCudaDevice(int device = 0);

class CudaParticleEngine
{
public:
    CudaParticleEngine(const Grid &grid, const Config &config,
                       int device = 0, size_t threads_per_block = 256);
    ~CudaParticleEngine();

    CudaParticleEngine(const CudaParticleEngine &) = delete;
    CudaParticleEngine &operator=(const CudaParticleEngine &) = delete;

    size_t ParticleCount() const;
    size_t ThreadsPerBlock() const;
    const CudaDeviceInfo &Device() const;

    // Uploads the CPU-initialized particle state. The vector size must equal
    // Config::NumParticles. FPT vectors are flattened on the device.
    void UploadParticles(const std::vector<Particle> &particles);

    // Advances all particles for nsteps of the same dt. The physical order is
    // the historical PureReflect correction followed by ParticleTransport.
    // A C++ exception is thrown if CUDA or a device-side particle check fails.
    void AdvanceSteps(double time, double dt, uint64_t nsteps);

    // Downloads the complete mutable particle state for CPU sampling,
    // checkpointing, or final CSV output.
    void DownloadParticles(std::vector<Particle> &particles) const;

    // Downloads only displacement and crossing counters for a lightweight
    // sample. The vectors are resized to ParticleCount().
    void DownloadSampleState(std::vector<double> &displacement,
                             std::vector<uint64_t> &forward,
                             std::vector<uint64_t> &backward) const;

    // In either first-exit mode, these report the first qualifying direct/right
    // crossing seen by the device. They remain false/NaN/max-size for ordinary
    // periodic runs.
    bool FirstExitDetected() const;
    size_t FirstExitParticle() const;
    double FirstExitTime() const;

private:
    struct Impl;
    std::unique_ptr<Impl> P;
};

} // namespace PeriodicRW

#endif
