/*
 * This file is part of LBMRW, a module of the MultiscaleFlow-X open source platform.
 * Copyright (c) 2026 Jiangjiang Wang and Sergio Torres
 * Authors: Jiangjiang Wang and Sergio Torres
 */

#ifndef JFM_FPT_RESTART_2D_H
#define JFM_FPT_RESTART_2D_H

#include "PeriodicDispersion.h"
#include "CudaFlowD2Q9.cuh"
#include <hdf5.h>
#include <hdf5_hl.h>
#include <filesystem>
#include <regex>

// Restore 2D StopOnAllExit frames, including the random number state
// and pending reflections. Frames omit LBM populations, so restarting
// requires a converged velocity field.
namespace PeriodicRW { namespace FptRestart2D {
namespace fs = std::filesystem;
inline void Check(bool ok, const std::string &message)
{ if (!ok) throw std::runtime_error("FPT restart: " + message); }
inline bool Near(double a, double b)
{ return std::isfinite(a) && std::isfinite(b) && std::abs(a-b)<=1.e-11*std::max({1.e-12,std::abs(a),std::abs(b)}); }

class File {
    hid_t Id=-1;
public:
    explicit File(const fs::path &path) {
        H5E_BEGIN_TRY { Id=H5Fopen(path.string().c_str(),H5F_ACC_RDONLY,H5P_DEFAULT); } H5E_END_TRY;
        Check(Id>=0,"cannot open " + path.string());
    }
    ~File() { if (Id>=0) H5Fclose(Id); }
    File(const File &)=delete;
    File &operator=(const File &)=delete;
    bool Has(const char *name) const { return H5Lexists(Id,name,H5P_DEFAULT)>0; }
    template<class T> std::vector<T> Read(const char *name, hid_t type, std::size_t n) const {
        hid_t d=-1;
        H5E_BEGIN_TRY { d=H5Dopen2(Id,name,H5P_DEFAULT); } H5E_END_TRY;
        Check(d>=0,std::string("missing dataset ")+name);
        const hid_t space=H5Dget_space(d);
        const hssize_t size=space>=0?H5Sget_simple_extent_npoints(space):-1;
        if (space>=0) H5Sclose(space);
        if (size<0 || static_cast<unsigned long long>(size)!=n) {
            H5Dclose(d); Check(false,std::string("wrong dataset length: ")+name);
        }
        // Read 64-bit counters and random number states as integers to preserve all bits.
        const hid_t stored=H5Dget_type(d);
        const bool integer=H5Tget_class(type)==H5T_INTEGER;
        bool validType=stored>=0 && (!integer || H5Tget_class(stored)==H5T_INTEGER);
        if (stored>=0 && std::string(name)=="rng_state")
            validType=validType && H5Tget_size(stored)==8 && H5Tget_sign(stored)==H5T_SGN_NONE;
        if (stored>=0) H5Tclose(stored);
        if (!validType) { H5Dclose(d); Check(false,std::string("invalid dataset type: ")+name); }
        std::vector<T> v(n);
        herr_t rc=-1;
        H5E_BEGIN_TRY { rc=H5Dread(d,type,H5S_ALL,H5S_ALL,H5P_DEFAULT,v.data()); } H5E_END_TRY;
        H5Dclose(d); Check(rc>=0,std::string("cannot read dataset: ")+name);
        return v;
    }
    double Real(const char *name) const { return Read<double>(name,H5T_NATIVE_DOUBLE,1)[0]; }
    std::size_t Count(const char *name) const {
        const auto value=Read<unsigned long long>(name,H5T_NATIVE_ULLONG,1)[0];
        Check(value<=std::numeric_limits<std::size_t>::max(),"counter overflow");
        return static_cast<std::size_t>(value);
    }
};

struct Context {
    std::size_t CoreNx=0, Ny=0, Inlet=0, Outlet=0, N=0;
    double Lt=0.0, Clength=0.0, Nu=0.0, Dm=0.0, Pe=0.0, CharLength=0.0, InjectionX=0.0;
    std::size_t Nx() const { return CoreNx+Inlet+Outlet; }
};
struct Candidate { fs::path Path; std::size_t Step=0; bool Final=false; };
inline std::vector<Candidate> Candidates(const fs::path &dir,const std::string &prefix,const char *kind) {
    Check(fs::is_directory(dir),"source case directory does not exist: "+dir.string());
    Check(prefix.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")==std::string::npos,
          "restart prefix must contain only letters, digits and underscore");
    const std::regex pattern("^"+prefix+"_"+kind+"_(final_)?step_([0-9]+)\\.h5$");
    std::vector<Candidate> result;
    for (const auto &item:fs::recursive_directory_iterator(dir)) {
        if (!item.is_regular_file()) continue;
        std::smatch match; const auto name=item.path().filename().string();
        if (!std::regex_match(name,match,pattern)) continue;
        const auto step=std::stoull(match[2].str());
        Check(step<=std::numeric_limits<std::size_t>::max(),"frame step overflows size_t");
        result.push_back({item.path(),static_cast<std::size_t>(step),match[1].matched});
    }
    std::sort(result.begin(),result.end(),[](const auto &a,const auto &b) {
        if (a.Step!=b.Step) return a.Step>b.Step;
        if (a.Final!=b.Final) return a.Final>b.Final;
        return a.Path.string()<b.Path.string();
    });
    return result;
}
inline void Common(const File &f,const Context &c) {
    Check(f.Count("Nx")==c.Nx() && f.Count("Ny")==c.Ny && f.Count("Nz")==1,"grid dimensions differ");
    Check(f.Count("inlet_extension")==c.Inlet,"inlet buffer differs");
    Check(Near(f.Real("lt_s"),c.Lt) && Near(f.Real("Clength_m_per_lu"),c.Clength),"unit conversion differs");
    for (const auto &v:std::vector<std::pair<const char *,double>>{
            {"nu_lattice",c.Nu},{"Dm_lattice",c.Dm},{"Pe",c.Pe},{"char_length_lu",c.CharLength}})
        if (f.Has(v.first)) Check(Near(f.Real(v.first),v.second),std::string("parameter differs: ")+v.first);
}
struct Flow { CudaFlowResult State; std::string Path; };
inline Flow ReadFlow(const fs::path &dir,const std::string &prefix,const Context &c,
                     const std::vector<unsigned char> &solid) {
    std::string last;
    for (const auto &candidate:Candidates(dir,prefix,"flow")) try {
        File f(candidate.Path); Common(f,c);
        Check(f.Count("flow_converged")==1,"flow frame is not converged");
        Check(f.Count("outlet_extension")==c.Outlet,"outlet buffer differs");
        Check(f.Count("flow_steps")==candidate.Step,"flow filename/step mismatch");
        const auto n=c.Nx()*c.Ny;
        Check(f.Read<unsigned char>("Solid",H5T_NATIVE_UCHAR,n)==solid,"solid geometry differs");
        const auto velocity=f.Read<double>("Velocity_0",H5T_NATIVE_DOUBLE,3*n);
        Flow out; out.Path=candidate.Path.string(); out.State.Steps=candidate.Step;
        out.State.Ux.resize(n); out.State.Uy.resize(n);
        for (std::size_t i=0;i<n;++i) {
            Check(std::isfinite(velocity[3*i]) && std::isfinite(velocity[3*i+1]) &&
                  velocity[3*i+2]==0.0,"non-finite or non-2D velocity");
            out.State.Ux[i]=velocity[3*i]; out.State.Uy[i]=velocity[3*i+1];
        }
        const double u=c.Pe*c.Dm/c.CharLength;
        for (std::size_t y=0;y<c.Ny;++y)
            Check(std::abs(out.State.Ux[c.Nx()*y]-u)<=std::max(1.e-12,u*1.e-6),
                  "saved inlet velocity does not match Pe/Dm/char_length");
        out.State.Rho=f.Read<double>("Density_0",H5T_NATIVE_DOUBLE,n);
        Check(std::all_of(out.State.Rho.begin(),out.State.Rho.end(),[](double r){return std::isfinite(r);}),"non-finite density");
        out.State.RelativeVelocityResidual=f.Real("velocity_residual");
        out.State.Permeability=f.Real("PermeabilityK_last");
        Check(std::isfinite(out.State.RelativeVelocityResidual) && out.State.RelativeVelocityResidual<1.e-7,
              "saved flow residual is not converged");
        out.State.Converged=true;
        return out;
    } catch (const std::exception &e) {
        last=e.what();
        std::cerr<<"[FPT resume] skip flow "<<candidate.Path<<": "<<last<<std::endl;
    }
    throw std::runtime_error("FPT restart: no compatible converged flow in "+dir.string()+"; "+last);
}

struct Particles {
    std::vector<Particle> State;
    std::size_t Step=0;
    double Time=0.0, Dt=0.0;
    std::string Path;
};
inline Particles ReadParticles(const fs::path &dir,const std::string &prefix,
                               const Context &c,const Grid &grid,double expectedDt) {
    std::string last;
    for (const auto &candidate:Candidates(dir,prefix,"particles")) try {
        File f(candidate.Path); Common(f,c);
        Check(f.Count("N")==c.N && f.Count("core_Nx")==c.CoreNx && f.Count("core_Ny")==c.Ny,
              "injected count or core dimensions differ");
        Check(f.Count("tracking_steps")==candidate.Step && f.Count("step")==candidate.Step,
              "particle filename/step mismatch");
        Check(Near(f.Real("injection_x"),c.InjectionX),"injection line differs");
        Check(Near(f.Real("core_length_m"),c.CoreNx*c.Clength),"physical core length differs");
        Particles out; out.Path=candidate.Path.string(); out.Step=candidate.Step;
        out.Time=f.Real("time_lattice"); out.Dt=f.Real("dt_lattice");
        Check(Near(out.Dt,expectedDt) && out.Dt>0.0,"particle dt differs");
        Check(out.Time>=0.0 && (out.Step==0 ? out.Time==0.0 : Near(out.Time,out.Step*out.Dt)),"step/time mismatch");
        const auto n=c.N;
        const auto pos=f.Read<double>("Coordinates",H5T_NATIVE_DOUBLE,3*n);
        const auto initial=f.Read<double>("InitialX",H5T_NATIVE_DOUBLE,n);
        const auto ids=f.Read<unsigned long long>("ParticleID",H5T_NATIVE_ULLONG,n);
        const auto rng=f.Read<unsigned long long>("rng_state",H5T_NATIVE_ULLONG,n);
        const auto exited=f.Read<unsigned char>("Exited",H5T_NATIVE_UCHAR,n);
        const auto lost=f.Read<unsigned char>("HadInletWrap",H5T_NATIVE_UCHAR,n);
        const auto types=f.Read<unsigned char>("exit_type",H5T_NATIVE_UCHAR,n);
        const auto entered=f.Read<unsigned char>("entered_core",H5T_NATIVE_UCHAR,n);
        const auto exitTime=f.Read<double>("ExitTime",H5T_NATIVE_DOUBLE,n);
        const auto entry=f.Read<double>("first_entry_time_lattice",H5T_NATIVE_DOUBLE,n);
        const auto occupation=f.Read<double>("core_occupation_lattice",H5T_NATIVE_DOUBLE,n);
        const auto returns=f.Read<unsigned long long>("buffer_returns",H5T_NATIVE_ULLONG,n);
        const auto hit=f.Read<unsigned char>("HitSolid",H5T_NATIVE_UCHAR,n);
        const auto point=f.Read<double>("HitPoint",H5T_NATIVE_DOUBLE,3*n);
        const auto cell=f.Read<long long>("HitCell",H5T_NATIVE_LLONG,3*n);
        const auto l3=f.Read<double>("reflection_L3",H5T_NATIVE_DOUBLE,n);
        const auto collisions=f.Read<unsigned long long>("collisions",H5T_NATIVE_ULLONG,n);
        std::vector<double> displacement;
        if (f.Has("Displacement")) displacement=f.Read<double>("Displacement",H5T_NATIVE_DOUBLE,n);
        std::size_t rightCount=0,lostCount=0;
        out.State.resize(n);
        for (std::size_t i=0;i<n;++i) {
            Check(ids[i]==i,"particle IDs must be the original complete sequential ensemble");
            Check(exited[i]<=1 && lost[i]<=1 && entered[i]<=1 && hit[i]<=1,"invalid particle flags");
            Check(types[i]==(exited[i]?(lost[i]?2:1):0) && (exited[i] || !lost[i]),"inconsistent exit flags");
            Particle &p=out.State[i];
            for (std::size_t d=0;d<3;++d) {
                p.Pos[d]=pos[3*i+d]; p.HitPoint[d]=point[3*i+d]; p.HitCell[d]=cell[3*i+d];
                Check(std::isfinite(p.Pos[d]) && std::isfinite(p.HitPoint[d]),"non-finite position or hit point");
            }
            Check(p.Pos[0]>=0.0 && p.Pos[0]<=c.Inlet+c.CoreNx && p.Pos[1]>=0.0 && p.Pos[1]<c.Ny && p.Pos[2]==0.0,
                  "particle outside tracking domain");
            Check(Near(initial[i],c.InjectionX),"initial injection position differs");
            p.InitialX=initial[i]; p.RNG.State=rng[i]; p.Exited=exited[i]; p.HadInletWrap=lost[i];
            p.ExitTime=exitTime[i]; p.HitSolid=hit[i]; p.L3=l3[i]; p.Collisions=collisions[i];
            Check(std::isfinite(p.L3) && p.L3>=0.0,"invalid reflection length");
            if (p.HitSolid) {
                Check(grid.Cell(p.HitPoint)==p.HitCell,"hit cell/point mismatch");
                for (std::size_t d=0;d<3;++d)
                    Check(p.HitCell[d]>=0 && p.HitCell[d]<static_cast<std::int64_t>(grid.N[d]),"hit cell outside grid");
            }
            const double terminal=p.Exited?std::abs(p.ExitTime):out.Time;
            Check(std::isfinite(terminal) && terminal>=0.0 && terminal<=out.Time+1.e-10*std::max(1.0,out.Time),"invalid terminal time");
            if (p.Exited) Check(lost[i] ? p.ExitTime<=0.0 : p.ExitTime>=0.0,"exit time sign differs from exit type");
            else Check(std::isnan(p.ExitTime),"pending particle has a terminal time");
            p.Residence.EntryTime=entered[i]?entry[i]:-1.0;
            p.Residence.OccupationTime=occupation[i]; p.Residence.BufferReturns=returns[i];
            Check(std::isfinite(occupation[i]) && occupation[i]>=0.0,"invalid core occupation");
            if (entered[i]) {
                Check(std::isfinite(entry[i]) && entry[i]>=0.0 && entry[i]<=terminal &&
                      occupation[i]<=terminal-entry[i]+1.e-9*std::max(1.0,terminal),"invalid residence clocks");
            } else Check(std::isnan(entry[i]) && occupation[i]==0.0 && !returns[i],"unentered particle has core residence");
            if (types[i]==1) { Check(entered[i],"right exit has no first-entry clock"); ++rightCount; }
            if (types[i]==2) ++lostCount;
            // StopOnAllExit never wraps x and has no FPT-period targets. Legacy
            // frames omit displacement, but it does not drive this mode's
            // position, RNG, reflections, clocks or exit detection.
            p.Displacement=displacement.empty()?p.Pos[0]-p.InitialX:displacement[i];
            Check(std::isfinite(static_cast<double>(p.Displacement)),"invalid displacement");
        }
        Check(f.Count("right_exit")==rightCount && f.Count("left_loss")==lostCount &&
              f.Count("pending")==n-rightCount-lostCount,"stored particle counts differ from states");
        return out;
    } catch (const std::exception &e) {
        last=e.what();
        std::cerr<<"[FPT resume] skip particles "<<candidate.Path<<": "<<last<<std::endl;
    }
    throw std::runtime_error("FPT restart: no complete compatible particle frame in "+dir.string()+"; "+last);
}
}} // namespace PeriodicRW::FptRestart2D
#endif
