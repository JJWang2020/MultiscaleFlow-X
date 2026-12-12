/*
 * This file is part of LBMRW, a module of the MultiscaleFlow-X open source platform.
 * Copyright (c) 2026 Jiangjiang Wang and Sergio Torres
 * Authors: Jiangjiang Wang and Sergio Torres
 */

#include "CudaFlowD3Q15.cuh"
#include "Geometry3D.h"
#include "PeriodicDispersionCuda.cuh"
#include "FptTailPolicy.h"

#include <hdf5.h>
#include <hdf5_hl.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using PeriodicRW::BoundaryMode;
using PeriodicRW::Config;
using PeriodicRW::CudaParticleEngine;
using PeriodicRW::Grid;
using PeriodicRW::Particle;
using PeriodicRW::RandomState;
using PeriodicRW::Vector;
using PeriodicRW::CudaD3Q15FlowSolver;
using PeriodicRW::CudaFlow3DConfig;
using PeriodicRW::CudaFlow3DResult;
using PeriodicRW::CudaFlow3DSnapshot;
using PeriodicRW::Geo3D::Geometry3D;

namespace
{
void require(bool ok, const std::string &message)
{
    if (!ok) throw std::runtime_error(message);
}

Geometry3D trimGeometry(const Geometry3D &source, std::size_t left,
                        std::size_t right)
{
    require(left + right < source.Nx, "geometry trim removes the full x extent");
    Geometry3D g;
    g.Nx = source.Nx - left - right;
    g.Ny = source.Ny;
    g.Nz = source.Nz;
    g.Solid.assign(g.Size(), 0);
    for (std::size_t z=0; z<g.Nz; ++z)
    for (std::size_t y=0; y<g.Ny; ++y)
    for (std::size_t x=0; x<g.Nx; ++x)
        g.Solid[g.Index(x,y,z)] = source.Solid[source.Index(x+left,y,z)];
    g.Source = source.Source + ":trim";
    return g;
}

Grid trackingGrid(const Geometry3D &g, const std::vector<unsigned char> &solid,
                  const CudaFlow3DResult &flow, std::size_t fullNx)
{
    const std::size_t n = fullNx*g.Ny*g.Nz;
    require(solid.size()==n && flow.Ux.size()==n && flow.Uy.size()==n &&
            flow.Uz.size()==n, "3D tracking grid size mismatch");
    Grid grid;
    grid.Dim=3; grid.N={{fullNx,g.Ny,g.Nz}}; grid.Dx=1.0;
    grid.Solid=solid; grid.Velocity.resize(n);
    for (std::size_t i=0;i<n;++i)
        grid.Velocity[i]={{flow.Ux[i],flow.Uy[i],flow.Uz[i]}};
    grid.Validate();
    return grid;
}

std::vector<Particle> makeParticles(const Grid &grid, std::size_t count,
                                    std::uint64_t seed, std::size_t inlet,
                                    double injectionBackoffLu)
{
    require(inlet >= 1, "at least one inlet buffer cell is needed");
    const double injectionX=static_cast<double>(inlet)-1.0-injectionBackoffLu;
    require(std::isfinite(injectionBackoffLu) && injectionBackoffLu >= 0.0 &&
            injectionX >= 0.0 && injectionX < static_cast<double>(inlet),
            "injection plane must remain inside the inlet buffer");
    std::vector<Particle> particles(count);
    for (std::size_t i=0;i<count;++i) {
        RandomState state; state.State=seed+UINT64_C(0x9e3779b97f4a7c15)*i;
        const std::size_t y=std::min(grid.N[1]-1,
            static_cast<std::size_t>(state.Uniform()*grid.N[1]));
        const std::size_t z=std::min(grid.N[2]-1,
            static_cast<std::size_t>(state.Uniform()*grid.N[2]));
        Particle &p=particles[i];
        p.RNG.State=state.State;
        p.Pos={{injectionX,static_cast<double>(y),static_cast<double>(z)}};
        p.InitialX=p.Pos[0]; p.FPT.clear();
        require(!grid.IsSolid(p.Pos), "injection plane intersects a solid");
    }
    return particles;
}

double chooseDt(const Grid &grid, double dm)
{
    double vmax=0.0;
    for (std::size_t i=0;i<grid.Velocity.size();++i)
    if (!grid.Solid[i])
        for (std::size_t d=0;d<3;++d)
            vmax=std::max(vmax,std::abs(grid.Velocity[i][d]));
    double dt=1.0;
    if (vmax>0.0) dt=std::min(dt,0.2/vmax);
    if (dm>0.0) dt=std::min(dt,0.04/(2.0*dm));
    require(std::isfinite(dt) && dt>0.0, "invalid particle dt");
    return dt;
}

std::size_t envSteps(const char *name, std::size_t fallback, bool allowZero=false)
{
    const char *raw=std::getenv(name);
    if (!raw) return fallback;
    const std::string value(raw);
    require(!value.empty() && value.find_first_not_of("0123456789")==std::string::npos,
            std::string("invalid step count in ")+name);
    const std::size_t n=std::stoull(value);
    require(allowZero || n>0, std::string("invalid step count in ")+name);
    return n;
}

bool envFlag(const char *name, bool fallback)
{
    const char *value=std::getenv(name);
    if (!value) return fallback;
    require(std::string(value)=="0" || std::string(value)=="1",std::string("expected 0 or 1 in ")+name);
    return std::string(value)=="1";
}

std::size_t particleFrameSteps(double pe)
{
    if (pe<=1.0) return 30000000;
    if (pe<=10.0) return 200000;
    if (pe<=100.0) return 50000;
    return 10000;
}

std::size_t flowFrameSteps(double pe)
{
    return pe>=1000.0 ? 200000 : 50000;
}

std::size_t particleCount(double pe)
{
    if (pe<=1.0) return 60000;
    if (pe<=10.0) return 55000;
    return 50500;
}

struct Progress { std::size_t Right=0, Lost=0, Pending=0; };

Progress countParticles(const std::vector<Particle> &particles)
{
    Progress p;
    for (const Particle &q:particles) {
        for (double v:q.Pos) require(std::isfinite(v),"non-finite particle coordinate");
        if (!q.Exited) ++p.Pending;
        else if (q.HadInletWrap) ++p.Lost;
        else ++p.Right;
    }
    return p;
}

std::string frameName(const std::string &prefix, const char *kind,
                      std::size_t steps, bool finalFrame)
{
    std::ostringstream out;
    out<<prefix<<'_'<<kind<<(finalFrame?"_final_step_":"_step_")
       <<std::setw(12)<<std::setfill('0')<<steps<<".h5";
    return out.str();
}

class H5Frame
{
public:
    explicit H5Frame(const std::string &name)
        : File(H5Fcreate(name.c_str(),H5F_ACC_TRUNC,H5P_DEFAULT,H5P_DEFAULT))
    { require(File>=0,"cannot create HDF5 frame: "+name); }
    ~H5Frame() { if (File>=0) H5Fclose(File); }
    H5Frame(const H5Frame&)=delete;
    H5Frame &operator=(const H5Frame&)=delete;

    template<class T>
    void Data(const char *name, hid_t type, const std::vector<T> &v)
    {
        const hsize_t dims[1]={static_cast<hsize_t>(v.size())};
        Check(H5LTmake_dataset(File,name,1,dims,type,v.data()),name);
    }
    void Scalar(const char *name,double value)
    { Data(name,H5T_NATIVE_DOUBLE,std::vector<double>{value}); }
    void Count(const char *name,std::size_t value)
    { Data(name,H5T_NATIVE_ULLONG,std::vector<unsigned long long>{value}); }
    void Text(const char *name,const std::string &value)
    { Check(H5LTset_attribute_string(File,"/",name,value.c_str()),name); }
    void Coordinates(const std::vector<double> &v)
    {
        const hsize_t dims[2]={static_cast<hsize_t>(v.size()/3),3};
        Check(H5LTmake_dataset_double(File,"Coordinates",2,dims,v.data()),"Coordinates");
    }
    void Close()
    {
        Check(H5Fflush(File,H5F_SCOPE_GLOBAL),"flush frame");
        const hid_t f=File; File=-1; Check(H5Fclose(f),"close frame");
    }
private:
    hid_t File;
    static void Check(herr_t status,const std::string &what)
    { require(status>=0,"HDF5 write failed: "+what); }
};

void writeFlowFrame(const std::string &name, const CudaFlow3DSnapshot &flow,
                   const std::vector<unsigned char> &solid, std::size_t nx,
                   std::size_t ny, std::size_t nz, std::size_t inlet,
                   std::size_t outlet, double lt, double clength, bool finalFrame,
                   const std::string &outletScheme)
{
    const std::size_t n=nx*ny*nz;
    require(flow.Ux.size()==n && flow.Uy.size()==n && flow.Uz.size()==n &&
            flow.Rho.size()==n && solid.size()==n,"3D flow frame size mismatch");
    std::vector<double> velocity(3*n),gamma(n);
    for (std::size_t i=0;i<n;++i) {
        velocity[3*i]=flow.Ux[i]; velocity[3*i+1]=flow.Uy[i]; velocity[3*i+2]=flow.Uz[i];
        gamma[i]=solid[i]?1.0:0.0;
    }
    H5Frame file(name);
    file.Text("flow_outlet_scheme",outletScheme);
    file.Scalar("flow_outlet_density",1.0);
    file.Data("Velocity_0",H5T_NATIVE_DOUBLE,velocity);
    file.Data("Density_0",H5T_NATIVE_DOUBLE,flow.Rho);
    file.Data("Gamma",H5T_NATIVE_DOUBLE,gamma);
    file.Data("Solid",H5T_NATIVE_UCHAR,solid);
    file.Count("Nx",nx); file.Count("Ny",ny); file.Count("Nz",nz);
    file.Count("flow_steps",flow.Steps); file.Count("step",flow.Steps);
    file.Count("flow_converged",flow.Converged?1:0); file.Count("is_final",finalFrame?1:0);
    file.Count("inlet_extension",inlet); file.Count("outlet_extension",outlet);
    file.Scalar("time_lattice",static_cast<double>(flow.Steps));
    file.Scalar("time_s",static_cast<double>(flow.Steps)*lt);
    file.Scalar("lt_s",lt); file.Scalar("Clength_m_per_lu",clength);
    file.Scalar("velocity_residual",flow.RelativeVelocityResidual);
    file.Scalar("PermeabilityK_last",flow.Permeability);
    file.Scalar("permeability_relative_change",flow.PermeabilityRelativeChange);
    file.Text("layout","Velocity_0 is [Ux,Uy,Uz] interleaved with x-fastest linear index");
    file.Close();
}

void writeParticleFrame(const std::string &name, const std::vector<Particle> &particles,
                        const Grid &grid, std::size_t step, double time, double dt,
                        double lt, double clength, std::size_t inlet, double injectionX,
                        const Geometry3D &core, std::size_t cadence,
                        const Progress &progress, const std::string &reason,
                        bool finalFrame, const std::string &outletScheme)
{
    const double nan=std::numeric_limits<double>::quiet_NaN();
    const std::size_t n=particles.size();
    std::vector<double> coords(3*n),initial(n),exitTime(n),entry(n),terminal(n),
        elapsed(n),elapsedS(n),occupation(n),occupationS(n),age(n),ageS(n),hit(3*n),l3(n);
    std::vector<unsigned char> exited(n),lost(n),hitSolid(n),exitType(n),entered(n);
    std::vector<unsigned long long> ids(n),rng(n),returns(n),collisions(n);
    std::vector<long long> hitCell(3*n);
    for (std::size_t i=0;i<n;++i) {
        const Particle &q=particles[i];
        ids[i]=i; initial[i]=q.InitialX; exited[i]=q.Exited?1:0;
        lost[i]=q.HadInletWrap?1:0; hitSolid[i]=q.HitSolid?1:0;
        exitType[i]=!q.Exited?0:(q.HadInletWrap?2:1);
        entered[i]=q.Residence.EntryTime>=0.0?1:0;
        entry[i]=entered[i]?q.Residence.EntryTime:nan;
        exitTime[i]=q.ExitTime; terminal[i]=q.Exited?std::abs(q.ExitTime):nan;
        elapsed[i]=exitType[i]==1?terminal[i]-entry[i]:nan;
        elapsedS[i]=elapsed[i]*lt;
        occupation[i]=q.Residence.OccupationTime; occupationS[i]=occupation[i]*lt;
        age[i]=!q.Exited && entered[i]?time-entry[i]:nan; ageS[i]=age[i]*lt;
        rng[i]=q.RNG.State; returns[i]=q.Residence.BufferReturns;
        collisions[i]=q.Collisions; l3[i]=q.L3;
        for (std::size_t d=0;d<3;++d) {
            coords[3*i+d]=q.Pos[d]; hit[3*i+d]=q.HitPoint[d];
            hitCell[3*i+d]=q.HitCell[d];
        }
    }
    H5Frame file(name);
    file.Text("flow_outlet_scheme",outletScheme);
    file.Scalar("flow_outlet_density",1.0);
    file.Coordinates(coords); file.Data("ParticleID",H5T_NATIVE_ULLONG,ids);
    file.Data("InitialX",H5T_NATIVE_DOUBLE,initial);
    file.Data("Exited",H5T_NATIVE_UCHAR,exited);
    file.Data("HadInletWrap",H5T_NATIVE_UCHAR,lost);
    file.Data("exit_type",H5T_NATIVE_UCHAR,exitType);
    file.Data("entered_core",H5T_NATIVE_UCHAR,entered);
    file.Data("ExitTime",H5T_NATIVE_DOUBLE,exitTime);
    file.Data("first_entry_time_lattice",H5T_NATIVE_DOUBLE,entry);
    file.Data("terminal_time_lattice",H5T_NATIVE_DOUBLE,terminal);
    file.Data("FPT_elapsed_lattice",H5T_NATIVE_DOUBLE,elapsed);
    file.Data("FPT_elapsed_s",H5T_NATIVE_DOUBLE,elapsedS);
    file.Data("core_occupation_lattice",H5T_NATIVE_DOUBLE,occupation);
    file.Data("core_occupation_s",H5T_NATIVE_DOUBLE,occupationS);
    file.Data("censor_age_lattice",H5T_NATIVE_DOUBLE,age);
    file.Data("censor_age_s",H5T_NATIVE_DOUBLE,ageS);
    file.Data("buffer_returns",H5T_NATIVE_ULLONG,returns);
    file.Data("rng_state",H5T_NATIVE_ULLONG,rng);
    file.Data("HitSolid",H5T_NATIVE_UCHAR,hitSolid);
    file.Data("HitPoint",H5T_NATIVE_DOUBLE,hit);
    file.Data("HitCell",H5T_NATIVE_LLONG,hitCell);
    file.Data("reflection_L3",H5T_NATIVE_DOUBLE,l3);
    file.Data("collisions",H5T_NATIVE_ULLONG,collisions);
    file.Count("N",n); file.Count("step",step); file.Count("tracking_steps",step);
    file.Count("Nx",grid.N[0]); file.Count("Ny",grid.N[1]); file.Count("Nz",grid.N[2]);
    file.Count("core_Nx",core.Nx); file.Count("core_Ny",core.Ny); file.Count("core_Nz",core.Nz);
    file.Count("inlet_extension",inlet); file.Count("right_exit",progress.Right);
    file.Count("left_loss",progress.Lost); file.Count("pending",progress.Pending);
    file.Scalar("injection_x",injectionX);
    file.Scalar("injection_offset_from_core_inlet_lu",static_cast<double>(inlet)-injectionX);
    file.Count("particle_output_steps",cadence); file.Count("is_final",finalFrame?1:0);
    file.Scalar("time",time); file.Scalar("time_lattice",time); file.Scalar("time_s",time*lt);
    file.Scalar("dt_lattice",dt); file.Scalar("lt_s",lt); file.Scalar("Clength_m_per_lu",clength);
    file.Scalar("core_length_m",core.Nx*clength);
    file.Text("stop_reason",reason);
    file.Text("exit_type_codes","0=pending_right_censored;1=right_exit;2=left_loss");
    file.Text("FPT_definition","first_right_core_exit_minus_first_core_entry_including_buffer_revisits");
    file.Text("pending_policy","unknown_exit_time;do_not_impute_observation_end");
    file.Close();
}

void writeOutputs(const std::string &prefix, const std::vector<Particle> &p,
                  double dt, double lt, double clength, const Geometry3D &core,
                  std::size_t maxSteps, std::size_t steps, double finalTime,
                  std::size_t inletBuffer, std::size_t outletBuffer,
                  std::size_t trimLeft, std::size_t trimRight, double nu, double dm,
                  double pe, double charLengthLu, bool flowConverged,
                  const std::string &stopReason, double injectionX,
                  std::size_t flowCadence, std::size_t particleCadence,
                  const std::string &finalFrame, const std::string &outletScheme)
{
    const double nan=std::numeric_limits<double>::quiet_NaN();
    std::ofstream particles(prefix+"_residence_times.csv");
    require(bool(particles),"cannot create residence CSV");
    particles<<std::setprecision(17)
        <<"particle_id,exit_type,entered_core,first_entry_time_lattice,terminal_time_lattice,"
          "FPT_elapsed_lattice,FPT_elapsed_s,core_occupation_lattice,core_occupation_s,"
          "buffer_returns,censor_age_lattice,censor_age_s,x,y,z,rng_state,hit_solid,"
          "hit_x,hit_y,hit_z,hit_cell_x,hit_cell_y,hit_cell_z,reflection_L3\n";
    std::size_t right=0,lost=0,pending=0,entered=0,pendingEntered=0;
    std::vector<double> times;
    for (std::size_t i=0;i<p.size();++i) {
        const Particle &q=p[i];
        const bool entry=q.Residence.EntryTime>=0.0;
        const bool success=q.Exited && !q.HadInletWrap;
        if (entry) ++entered;
        if (!q.Exited) { ++pending; if (entry) ++pendingEntered; }
        else if (success) ++right; else ++lost;
        const double fpt=success && entry?q.ExitTime-q.Residence.EntryTime:nan;
        if (success) {
            require(entry && std::isfinite(fpt) && fpt>=0.0,"successful exit has invalid entry clock");
            times.push_back(fpt);
        }
        const double age=!q.Exited && entry?finalTime-q.Residence.EntryTime:nan;
        particles<<i<<','<<(!q.Exited?"right_censored":(success?"right_exit":"left_loss"))
            <<','<<entry<<','<<(entry?q.Residence.EntryTime:nan)
            <<','<<(q.Exited?std::abs(q.ExitTime):nan)<<','<<fpt<<','<<fpt*lt
            <<','<<q.Residence.OccupationTime<<','<<q.Residence.OccupationTime*lt
            <<','<<q.Residence.BufferReturns<<','<<age<<','<<age*lt
            <<','<<q.Pos[0]<<','<<q.Pos[1]<<','<<q.Pos[2]<<','<<q.RNG.State
            <<','<<q.HitSolid<<','<<q.HitPoint[0]<<','<<q.HitPoint[1]<<','<<q.HitPoint[2]
            <<','<<q.HitCell[0]<<','<<q.HitCell[1]<<','<<q.HitCell[2]<<','<<q.L3<<'\n';
    }
    double mean=nan,var=nan,dl=nan;
    if (!times.empty()) {
        mean=0.0; for (double t:times) mean+=t; mean/=times.size();
        if (times.size()>1) {
            var=0.0; for (double t:times) { const double d=t-mean; var+=d*d; }
            var/=times.size()-1;
            if (mean>0.0) dl=std::pow(core.Nx*clength,2)*var/(2.0*mean*mean*mean*lt);
        }
    }
    std::ofstream summary(prefix+"_residence_summary.csv");
    require(bool(summary),"cannot create residence summary");
    summary<<std::setprecision(17)
        <<"status,steps,final_time_lattice,dt_lattice,injected,entered_core,right_exit,"
          "left_loss,pending,pending_entered_core,right_exit_fraction,mean_T_lattice,"
          "var_T_lattice,D_L_provisional_m2_s,D_L_complete_m2_s,max_steps,nu_lattice,"
          "Dm_lattice,Pe,lt_s,Clength_m_per_lu,core_Nx,core_Ny,core_Nz,flow_output_steps,"
          "particle_output_steps,final_particle_frame,flow_outlet_scheme\n";
    summary<<stopReason<<','<<steps<<','<<finalTime<<','<<dt<<','<<p.size()<<','<<entered
        <<','<<right<<','<<lost<<','<<pending<<','<<pendingEntered<<','<<double(right)/p.size()
        <<','<<mean<<','<<var<<','<<dl<<','<<(pending==0?dl:nan)<<','<<maxSteps<<','<<nu
        <<','<<dm<<','<<pe<<','<<lt<<','<<clength<<','<<core.Nx<<','<<core.Ny<<','<<core.Nz
        <<','<<flowCadence<<','<<particleCadence<<','<<finalFrame<<','<<outletScheme<<'\n';
    std::ofstream meta(prefix+"_metadata.txt");
    require(bool(meta),"cannot create metadata");
    meta<<std::setprecision(17)
        <<"format=JFM_FPT_CUDA_3D_BUFFER_V1\n"
        <<"flow_outlet_scheme="<<outletScheme<<"\nflow_outlet_density=1\n"
        <<"stop_condition=all_terminal_or_tail_stagnation_optional_emergency_cap\n"
        <<"stop_reason="<<stopReason<<'\n'
        <<"max_steps_zero_means=no_default_hard_cap\n"
        <<"pe1_stop_policy=right_exit_at_least_30000_then_3_quiet_intervals_of_10000000_steps\n"
        <<"pe1_monitor_steps=10000000\n"
        <<"tail_small_fraction=0.001\ntail_small_quiet_frames=5\n"
        <<"tail_large_fraction=0.005\ntail_large_quiet_frames=10\n"
        <<"tail_quiet_clock=starts_at_threshold_entry_resets_on_new_right_exit\n"
        <<"flow_diagnostic_steps="<<flowCadence<<"\nflow_hdf5_frames=initial_and_final\n"
        <<"particle_output_steps="<<particleCadence<<'\n'
        <<"final_particle_frame="<<finalFrame<<'\n'
        <<"FPT_elapsed=first_right_core_exit_minus_first_core_entry_including_buffer_revisits\n"
        <<"core_occupation=sum_of_time_inside_core_excluding_buffer_time\n"
        <<"D_L_definition=conditional_on_successful_right_core_exits_using_elapsed_FPT\n"
        <<"pending_policy=right_censored_no_imputed_exit_no_complete_DL\n"
        <<"left_crossing=loss_only_at_full_domain_x0\n"
        <<"core_inlet_return=continue_tracking_no_clock_reset\n"
        <<"injection=uniform_yz_plane_in_inlet_buffer\n"
        <<"injection_x="<<injectionX<<"\ninjection_offset_from_core_inlet_lu="
        <<(inletBuffer-injectionX)<<"\ninjection_backoff_from_previous_lu=10\n"
        <<"solid_collision=existing_CUDA_legacy_PureReflect\n"
        <<"core_Nx="<<core.Nx<<"\ncore_Ny="<<core.Ny<<"\ncore_Nz="<<core.Nz
        <<"\ncore_inlet_x="<<inletBuffer<<"\ncore_outlet_x="<<inletBuffer+core.Nx
        <<"\ndt_lattice="<<dt<<"\nlt_seconds_per_lattice_time="<<lt
        <<"\nClength_m_per_lu="<<clength<<"\nchar_length_lu="<<charLengthLu
        <<"\ninlet_buffer="<<inletBuffer<<"\noutlet_buffer="<<outletBuffer
        <<"\ngeometry_trim_left="<<trimLeft<<"\ngeometry_trim_right="<<trimRight
        <<"\nflow_converged="<<flowConverged<<'\n';
}
} // namespace

int main(int argc,char **argv)
try
{
    if (argc==2 && std::string(argv[1])=="--features") {
        std::cout << "FPT3D_FLOW_DIAGNOSTICS_V1 FPT3D_DIAGNOSTICS_FROM_STEP0 FPT3D_FLOW_ONLY FPT3D_PRESSURE_NEE_V1" << std::endl;
        return 0;
    }
    if (argc<9) {
        std::cerr<<"Usage: "<<argv[0]
            <<" geometry.h5 nu_lattice Dm_lattice Pe lt_s_per_step Clength_m_per_lu"
              " max_tracking_steps output_prefix [inlet outlet device threads batch"
              " trim_left trim_right flow_max_steps char_length_lu]\n";
        return 2;
    }
    const std::string geometryFile=argv[1];
    const double nu=std::stod(argv[2]), dm=std::stod(argv[3]), pe=std::stod(argv[4]);
    const double lt=std::stod(argv[5]), clength=std::stod(argv[6]);
    const std::size_t requestedMaxSteps=std::stoull(argv[7]);
    const std::string prefix=argv[8];
    const std::size_t inlet=argc>9?std::stoull(argv[9]):50;
    const std::size_t outlet=argc>10?std::stoull(argv[10]):10;
    const int device=argc>11?std::stoi(argv[11]):0;
    const std::size_t threads=argc>12?std::stoull(argv[12]):256;
    const std::size_t batch=argc>13?std::stoull(argv[13]):10000;
    const std::size_t trimLeft=argc>14?std::stoull(argv[14]):0;
    const std::size_t trimRight=argc>15?std::stoull(argv[15]):0;
    const std::size_t flowMaxSteps=argc>16?std::stoull(argv[16]):5000000;
    const double charLengthLu=argc>17?std::stod(argv[17]):20.0;
    require(std::isfinite(nu)&&std::isfinite(dm)&&std::isfinite(pe)&&std::isfinite(lt)&&
            std::isfinite(clength)&&std::isfinite(charLengthLu)&&nu>0.0&&dm>0.0&&pe>0.0&&
            lt>0.0&&clength>0.0&&batch>0&&flowMaxSteps>0&&charLengthLu>0.0,
            "invalid positive input");
    // Zero disables the step limit. The tail stopping rule still applies.
    const std::size_t maxSteps = requestedMaxSteps;
    const std::size_t flowCadence=envSteps("FPT_FLOW_OUTPUT_STEPS",flowFrameSteps(pe));
    const std::size_t particleCadence=envSteps("FPT_PARTICLE_OUTPUT_STEPS",particleFrameSteps(pe));
    const Geometry3D source=PeriodicRW::Geo3D::ReadGeometry3D(geometryFile);
    const Geometry3D core=(trimLeft||trimRight)?trimGeometry(source,trimLeft,trimRight):source;
    const auto stats=PeriodicRW::Geo3D::Analyse(core);
    require(stats.Percolates,"3D pore space does not connect inlet and outlet");
    require(core.Nx>0&&core.Ny>0&&core.Nz>0,"empty 3D core geometry");
    const std::size_t fullNx=core.Nx+inlet+outlet;
    const std::vector<unsigned char> fullSolid=PeriodicRW::Geo3D::AddBuffers(core,inlet,outlet);
    const double uIn=pe*dm/charLengthLu;
    require(uIn>0.0&&uIn<0.1,"inlet velocity must be in (0,0.1)");
    std::cout<<std::setprecision(17)
        <<"[geometry] file="<<geometryFile<<" source="<<source.Source
        <<" core="<<core.Nx<<"x"<<core.Ny<<"x"<<core.Nz
        <<" porosity="<<stats.Porosity<<" percolates="<<stats.Percolates<<'\n'
        <<"[geometry] solid-free seam layers y-/y+/z-/z+="<<stats.PoreLayersYmin<<'/'
        <<stats.PoreLayersYmax<<'/'<<stats.PoreLayersZmin<<'/'<<stats.PoreLayersZmax<<'\n';

    CudaFlow3DConfig fc;
    fc.Nx=fullNx; fc.Ny=core.Ny; fc.Nz=core.Nz; fc.Nu=nu; fc.InletVelocity=uIn;
    fc.OutletDensity=1.0; fc.InletExtension=inlet; fc.OutletExtension=outlet;
    const char *requestedOutlet=std::getenv("FPT3D_OUTLET_SCHEME");
    std::string outletScheme=requestedOutlet?requestedOutlet:"auto";
    if (outletScheme=="auto") outletScheme=pe>=3000.0?"nee_pressure":"local_density";
    require(outletScheme=="local_density" || outletScheme=="nee_pressure",
            "FPT3D_OUTLET_SCHEME must be auto, local_density or nee_pressure");
    fc.OutletScheme=outletScheme=="nee_pressure"?
        PeriodicRW::CudaFlow3DOutlet::NonEquilibriumPressure:PeriodicRW::CudaFlow3DOutlet::LocalDensity;
    fc.MaxSteps=flowMaxSteps; fc.StopOnConvergenceOnly=false;
    // Save the initial and final fields. Intermediate reports use scalar diagnostics.
    fc.OutputEvery=0;
    fc.DiagnosticEvery=envSteps("FPT3D_FLOW_DIAG_STEPS",1000);
    fc.DiagnosticStages=envFlag("FPT3D_FLOW_DIAG_STAGES",true);
    fc.DebugSynchronizeKernels=envFlag("FPT3D_CUDA_SYNC",false);
    const bool flowOnly=envFlag("FPT3D_FLOW_ONLY",false);
    std::cout << std::setprecision(17) << "[3D SCALING] nu_lu=" << nu << " Dm_lu=" << dm
              << " lt_s=" << lt << " Clength=" << clength << " u_in_lu=" << uIn
              << " nu_phys=" << nu*clength*clength/lt << " Dm_phys=" << dm*clength*clength/lt
              << " u_in_phys=" << uIn*clength/lt << " Pe=" << uIn*charLengthLu/dm
              << " Re_ref=" << uIn*charLengthLu/nu << " Sc=" << nu/dm
              << " outlet_scheme=" << outletScheme << " rho_out=" << fc.OutletDensity
              << " flow_only=" << flowOnly << std::endl;
    fc.ProgressEvery=flowCadence; fc.ThreadsPerBlock=threads; fc.Device=device;
    std::ofstream flowProgress(prefix+"_flow_progress.csv");
    require(bool(flowProgress),"cannot create flow progress CSV");
    flowProgress<<std::setprecision(17)
        <<"step,time_s,velocity_residual,permeability,permeability_relative_change,converged,is_final\n";
    fc.ProgressCallback=[&](std::size_t step,double residual,double K,double relK) {
        flowProgress<<step<<','<<step*lt<<','<<residual<<','<<K<<','<<relK<<",0,0\n";
        flowProgress.flush(); require(bool(flowProgress),"cannot write flow progress CSV");
    };
    auto logFlow=[&](std::size_t step,double residual,double K,double relK,bool converged,bool finalFrame) {
        flowProgress<<step<<','<<step*lt<<','<<residual<<','<<K<<','<<relK<<','<<converged<<','<<finalFrame<<'\n';
        flowProgress.flush(); require(bool(flowProgress),"cannot write flow progress CSV");
    };
    fc.OutputCallback=[&](const CudaFlow3DSnapshot &s) {
        writeFlowFrame(frameName(prefix,"flow",s.Steps,false),s,fullSolid,fullNx,core.Ny,core.Nz,inlet,outlet,lt,clength,false,outletScheme);
        logFlow(s.Steps,s.RelativeVelocityResidual,s.Permeability,s.PermeabilityRelativeChange,s.Converged,false);
    };
    CudaD3Q15FlowSolver solver(fc,fullSolid);
    const CudaFlow3DResult flow=solver.Run();
    CudaFlow3DSnapshot finalSnapshot;
    finalSnapshot.Steps=flow.Steps; finalSnapshot.Converged=flow.Converged;
    finalSnapshot.RelativeVelocityResidual=flow.RelativeVelocityResidual;
    finalSnapshot.Permeability=flow.Permeability;
    finalSnapshot.PermeabilityRelativeChange=flow.PermeabilityRelativeChange;
    finalSnapshot.Ux=flow.Ux; finalSnapshot.Uy=flow.Uy; finalSnapshot.Uz=flow.Uz; finalSnapshot.Rho=flow.Rho;
    const std::string finalFlow=frameName(prefix,"flow",flow.Steps,true);
    writeFlowFrame(finalFlow,finalSnapshot,fullSolid,fullNx,core.Ny,core.Nz,inlet,outlet,lt,clength,true,outletScheme);
    logFlow(flow.Steps,flow.RelativeVelocityResidual,flow.Permeability,flow.PermeabilityRelativeChange,flow.Converged,true);
    require(flow.Converged&&!flow.NumericalFailure&&flow.NonFiniteVelocityCount==0,
            "CUDA D3Q15 flow did not converge cleanly");

    if (flowOnly) {
        std::cout << "[CUDA FPT 3D] flow-only diagnostic completed; converged=" << flow.Converged
                  << " final_flow=" << finalFlow << "; no particles injected" << std::endl;
        return 0;
    }

    constexpr double InjectionBackoffLu=10.0;
    const double injectionX=static_cast<double>(inlet)-1.0-InjectionBackoffLu;
    const Grid grid=trackingGrid(core,fullSolid,flow,fullNx);
    Config config;
    config.GeometryTag=geometryFile; config.NumParticles=particleCount(pe);
    config.NumGroups=16; config.Seed=20261101; config.Dm=dm; config.MaxDt=1.0;
    config.CellStep=0.2; config.Uref=uIn; config.MaxSteps=maxSteps?maxSteps:std::numeric_limits<std::uint64_t>::max();
    config.MaxTimeTau=1.e12; config.Boundary=BoundaryMode::StopOnAllExit;
    config.CoreInletX=static_cast<double>(inlet); config.CoreOutletX=static_cast<double>(inlet+core.Nx);
    config.FluxWeighted=false; config.UniformVolume=true; config.FPTPeriods.clear();
    const double dt=chooseDt(grid,dm);
    CudaParticleEngine engine(grid,config,device,threads);
    std::vector<Particle> particles=makeParticles(grid,config.NumParticles,config.Seed,inlet,InjectionBackoffLu);
    engine.UploadParticles(particles);
    std::size_t steps=0; double time=0.0; Progress progress=countParticles(particles);
    const bool pe1=pe<=1.0;
    const std::size_t monitorCadence=pe1?10000000:particleCadence;
    PeriodicRW::FptTailPolicy tail(config.NumParticles,particleCadence,5,10,
                                   pe1?30000:0,pe1?10000000:0,pe1?3:0);
    std::string stopReason; tail.Observe(0,0,0);
    std::ofstream trackingProgress(prefix+"_tracking_progress.csv");
    require(bool(trackingProgress),"cannot create tracking progress CSV");
    trackingProgress<<std::setprecision(17)
        <<"step,time_lattice,time_s,right_exit,left_loss,pending,pending_fraction,"
          "small_tail_quiet_steps,large_tail_quiet_steps,pe1_quiet_steps,is_final,stop_reason\n";
    auto logParticles=[&](bool finalFrame) {
        trackingProgress<<steps<<','<<time<<','<<time*lt<<','<<progress.Right<<','<<progress.Lost<<','
            <<progress.Pending<<','<<double(progress.Pending)/particles.size()<<','
            <<tail.SmallQuietSteps(steps)<<','<<tail.LargeQuietSteps(steps)<<','
            <<tail.CustomQuietSteps(steps)<<','<<finalFrame<<','
            <<(finalFrame?stopReason:"running")<<'\n';
        trackingProgress.flush(); require(bool(trackingProgress),"cannot write tracking progress CSV");
    };
    auto saveParticles=[&](bool finalFrame) {
        const std::string name=frameName(prefix,"particles",steps,finalFrame);
        writeParticleFrame(name,particles,grid,steps,time,dt,lt,clength,inlet,injectionX,core,
                           particleCadence,progress,finalFrame?stopReason:"running",finalFrame,outletScheme);
        logParticles(finalFrame); return name;
    };
    saveParticles(false);
    std::cout<<"[CUDA FPT 3D] dt_lattice="<<dt<<" dt_s="<<dt*lt
        <<" flow_output_steps="<<flowCadence<<" particle_output_steps="<<particleCadence
        <<" monitor_steps="<<monitorCadence
        <<" injected_particles="<<config.NumParticles<<" max_tracking_steps="<<maxSteps
        <<(maxSteps?" (finite observation window)":" (disabled)")<<"\n";
    while (stopReason.empty()) {
        const std::size_t toFrame=particleCadence-steps%particleCadence;
        std::size_t n=std::min(batch,toFrame);
        if (maxSteps) n=std::min(n,maxSteps-steps);
        require(n>0&&n<=std::numeric_limits<std::size_t>::max()-steps,"particle step counter overflow");
        const double nextTime=static_cast<double>(steps+n)*dt;
        require(std::isfinite(nextTime)&&nextTime>time,"particle time no longer advances");
        engine.AdvanceSteps(time,dt,n); steps+=n; time=nextTime;
        engine.DownloadParticles(particles); progress=countParticles(particles);
        if (const char *reason=tail.Observe(steps,progress.Right,progress.Lost)) stopReason=reason;
        if (stopReason.empty()&&maxSteps&&steps>=maxSteps) stopReason="emergency_cap_censored";
        if (stopReason.empty()&&steps%particleCadence==0) saveParticles(false);
        else if (stopReason.empty()&&steps%monitorCadence==0) logParticles(false);
        if (steps%monitorCadence==0||steps%particleCadence==0||!stopReason.empty())
            std::cout<<"[CUDA FPT 3D] steps="<<steps<<" right="<<progress.Right
                <<" lost="<<progress.Lost<<" pending="<<progress.Pending<<" time="<<time
                <<" reason="<<(stopReason.empty()?"running":stopReason)<<'\n';
    }
    const std::string finalParticle=saveParticles(true);
    writeOutputs(prefix,particles,dt,lt,clength,core,maxSteps,steps,time,inlet,outlet,trimLeft,trimRight,
                 nu,dm,pe,charLengthLu,flow.Converged,stopReason,injectionX,flowCadence,particleCadence,finalParticle,outletScheme);
    std::cout<<"[CUDA FPT 3D] finished reason="<<stopReason<<" final_flow="<<finalFlow
        <<" final_particle="<<finalParticle<<'\n';
    return stopReason=="emergency_cap_censored"?3:0;
}
catch (const std::exception &e)
{
    std::cerr<<"cuda_fpt_residence_3d: "<<e.what()<<'\n';
    return 1;
}
