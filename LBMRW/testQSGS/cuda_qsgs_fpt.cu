/*
 * This file is part of LBMRW, a module of the MultiscaleFlow-X open source platform.
 * Copyright (c) 2026 Jiangjiang Wang and Sergio Torres
 * Authors: Jiangjiang Wang and Sergio Torres
 */

#include "../src/CudaFlowD2Q9.cuh"
#include "../src/PeriodicDispersionCuda.cuh"
#include "../src/FptTailPolicy.h"

#include <hdf5.h>
#include <hdf5_hl.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <filesystem>
#include <regex>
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
using PeriodicRW::CudaD2Q9FlowSolver;
using PeriodicRW::CudaFlowConfig;

namespace
{
struct Geometry
{
    std::size_t Nx = 0, Ny = 0;
    std::vector<unsigned char> Solid;
};

void require(bool ok, const std::string &message)
{
    if (!ok) throw std::runtime_error(message);
}

// Validate the geometry before initializing the flow field.
bool nearlyEqual(double a,double b)
{
    return std::isfinite(a) && std::isfinite(b) &&
           std::abs(a-b)<=1.e-11*std::max({1.e-12,std::abs(a),std::abs(b)});
}

class GeometryMetadata
{
    hid_t File=-1;
    template<class T> T Scalar(const char *name,hid_t type) const
    {
        hid_t dataset=-1;
        H5E_BEGIN_TRY { dataset=H5Dopen2(File,name,H5P_DEFAULT); } H5E_END_TRY;
        require(dataset>=0,std::string("missing geometry metadata: ")+name);
        const hid_t space=H5Dget_space(dataset);
        const hssize_t count=space>=0?H5Sget_simple_extent_npoints(space):-1;
        if (space>=0) H5Sclose(space);
        if (count!=1) {
            H5Dclose(dataset);
            require(false,std::string("geometry metadata must have one value: ")+name);
        }
        const hid_t stored=H5Dget_type(dataset);
        const bool validType=stored>=0 &&
            (H5Tget_class(type)!=H5T_INTEGER || H5Tget_class(stored)==H5T_INTEGER);
        if (stored>=0) H5Tclose(stored);
        if (!validType) {
            H5Dclose(dataset);
            require(false,std::string("invalid geometry metadata type: ")+name);
        }
        T value{};
        const herr_t status=H5Dread(dataset,type,H5S_ALL,H5S_ALL,H5P_DEFAULT,&value);
        H5Dclose(dataset);
        require(status>=0,std::string("cannot read geometry metadata: ")+name);
        return value;
    }
public:
    explicit GeometryMetadata(const std::string &name)
        : File(H5Fopen(name.c_str(),H5F_ACC_RDONLY,H5P_DEFAULT))
    { require(File>=0,"cannot open geometry metadata: "+name); }
    ~GeometryMetadata() { if (File>=0) H5Fclose(File); }
    GeometryMetadata(const GeometryMetadata &)=delete;
    GeometryMetadata &operator=(const GeometryMetadata &)=delete;
    double Real(const char *name) const { return Scalar<double>(name,H5T_NATIVE_DOUBLE); }
    std::size_t Count(const char *name) const {
        const auto value=Scalar<unsigned long long>(name,H5T_NATIVE_ULLONG);
        require(value<=std::numeric_limits<std::size_t>::max(),"geometry metadata counter overflow");
        return static_cast<std::size_t>(value);
    }
};

Geometry readGeometry(const std::string &filename)
{
    hid_t file = H5Fopen(filename.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    require(file >= 0, "cannot open geometry: " + filename);
    hid_t dataset = H5Dopen2(file, "SolidPoreData", H5P_DEFAULT);
    require(dataset >= 0, "cannot open SolidPoreData: " + filename);
    hid_t space = H5Dget_space(dataset);
    require(space >= 0, "cannot get geometry dataspace");
    require(H5Sget_simple_extent_ndims(space) == 2, "geometry must be rank 2");
    hsize_t dims[2] = {0, 0};
    H5Sget_simple_extent_dims(space, dims, nullptr);
    const bool rows = dims[1] == 3;
    const bool cols = dims[0] == 3;
    require(rows || cols, "geometry must be N-by-3 or 3-by-N");
    const std::size_t count = static_cast<std::size_t>(rows ? dims[0] : dims[1]);
    std::vector<double> raw(static_cast<std::size_t>(dims[0]) * dims[1]);
    require(H5Dread(dataset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL,
                    H5P_DEFAULT, raw.data()) >= 0, "cannot read geometry");
    H5Sclose(space); H5Dclose(dataset); H5Fclose(file);

    std::vector<int> xs(count), ys(count), labels(count);
    auto value = [&](std::size_t i, std::size_t c)
    { return rows ? raw[3*i+c] : raw[c*count+i]; };
    for (std::size_t i = 0; i < count; ++i)
    {
        const double x=value(i,0), y=value(i,1), m=value(i,2);
        require(std::isfinite(x) && std::isfinite(y) && std::isfinite(m),
                "geometry contains non-finite values");
        xs[i]=static_cast<int>(std::llround(x));
        ys[i]=static_cast<int>(std::llround(y));
        labels[i]=static_cast<int>(std::llround(m));
        require(std::abs(x-xs[i]) < 1.e-9 && std::abs(y-ys[i]) < 1.e-9 &&
                std::abs(m-labels[i]) < 1.e-9, "geometry contains non-integers");
        require(xs[i] >= 0 && ys[i] >= 0 && (labels[i] == 0 || labels[i] == 1),
                "invalid geometry coordinate or label");
    }
    require(count > 0, "empty geometry");
    Geometry g;
    g.Nx = static_cast<std::size_t>(*std::max_element(xs.begin(), xs.end()) + 1);
    g.Ny = static_cast<std::size_t>(*std::max_element(ys.begin(), ys.end()) + 1);
    require(count == g.Nx*g.Ny, "geometry is not a complete rectangle");
    g.Solid.assign(count, 0);
    std::vector<unsigned char> seen(count, 0);
    for (std::size_t i = 0; i < count; ++i)
    {
        const std::size_t cell=static_cast<std::size_t>(xs[i]) + g.Nx*static_cast<std::size_t>(ys[i]);
        require(!seen[cell], "duplicate geometry coordinate");
        seen[cell]=1;
        g.Solid[cell]=labels[i] == 0 ? 0 : 1;
    }
    require(std::all_of(seen.begin(), seen.end(), [](unsigned char v){return v != 0;}),
            "geometry has missing coordinates");
    return g;
}

// Read the core dimensions from the input data and reject size mismatches.
void validateQsgs(const std::string &fileName,const Geometry &g,
                  std::size_t trimLeft,std::size_t trimRight,
                  double nu,double dm,double lt,double clength,double charLength)
{
    require(trimLeft==0 && trimRight==0,"QSGS core must not be cropped");
    require(g.Nx==g.Ny && (g.Nx==800 || g.Nx==1600),
            "QSGS needs a prepared 800x800 baseline or 1600x1600 larger core");
    GeometryMetadata f(fileName);
    require(f.Count("refinement_factor")==2 && f.Count("source_Nx")==g.Nx/2 &&
            f.Count("source_Ny")==g.Ny/2 && f.Count("contains_buffers")==0 &&
            f.Count("Nx")==g.Nx && f.Count("Ny")==g.Ny,
            "QSGS dimensions/refinement metadata differ from the buffer-free mask");
    require(nearlyEqual(f.Real("core_length_m"),g.Nx*clength) &&
            nearlyEqual(f.Real("core_height_m"),g.Ny*clength),
            "QSGS physical core dimensions differ from mask/grid spacing");
    if (g.Nx==1600) {
        require(f.Count("domain_scale_factor")==2 &&
                f.Count("baseline_core_Nx")==800 && f.Count("baseline_core_Ny")==800,
                "larger QSGS must identify a doubled physical domain relative to the 800x800 baseline");
    }
    require(nearlyEqual(clength,5.e-5) &&
            nearlyEqual(charLength,40.0) &&
            nearlyEqual(f.Real("Clength_m_per_lu"),clength) &&
            nearlyEqual(f.Real("Pe_reference_length_lu"),charLength),
            "QSGS length conversion / Pe reference length differs");
    require(nearlyEqual(nu*clength*clength/lt,1.e-6) &&
            nearlyEqual(dm*clength*clength/lt,1.e-9),
            "QSGS physical viscosity/diffusivity conversion differs");
    std::size_t solids=0;
    for (unsigned char s:g.Solid) solids+=s!=0;
    const double phi=1.0-static_cast<double>(solids)/g.Solid.size();
    require(nearlyEqual(f.Real("Porosity"),phi),"QSGS porosity metadata differs from mask");
    const auto basename=std::filesystem::path(fileName).filename().string();
    std::smatch labels;
    const std::regex naming(R"(^2d_porousMedia_QSGS_periodic_smooth_p([0-9]+[.][0-9]+)_vs([0-9]+[.][0-9]+)[.]h5$)");
    require(std::regex_match(basename,labels,naming),"unexpected QSGS geometry filename");
    const double phiLabel=std::stod(labels[1].str()),solidLabel=std::stod(labels[2].str());
    require(std::abs(phi-phiLabel)<1.e-8 && std::abs(phiLabel+solidLabel-1.0)<1.e-10,
            "QSGS filename porosity/solid fraction differs from geometry");
    for (std::size_t y=0;y<g.Ny;y+=2)
    for (std::size_t x=0;x<g.Nx;x+=2) {
        const auto a=g.Solid[x+g.Nx*y];
        require(g.Solid[x+1+g.Nx*y]==a && g.Solid[x+g.Nx*(y+1)]==a &&
                g.Solid[x+1+g.Nx*(y+1)]==a,"QSGS mask is not a 2x2 cell replication");
    }
    // Check face-connected pore passage with periodic y; do not remove pores.
    std::vector<unsigned char> seen(g.Solid.size(),0);
    std::vector<std::size_t> queue; queue.reserve(g.Solid.size());
    for (std::size_t y=0;y<g.Ny;++y) if (!g.Solid[g.Nx*y]) {
        seen[g.Nx*y]=1; queue.push_back(g.Nx*y);
    }
    bool through=false;
    for (std::size_t head=0;head<queue.size();++head) {
        const auto cell=queue[head],x=cell%g.Nx,y=cell/g.Nx;
        if (x==g.Nx-1) { through=true; break; }
        auto visit=[&](std::size_t i) { if (!g.Solid[i] && !seen[i]) { seen[i]=1; queue.push_back(i); } };
        visit(x+g.Nx*((y+g.Ny-1)%g.Ny)); visit(x+g.Nx*((y+1)%g.Ny));
        if (x) visit(cell-1);
        if (x+1<g.Nx) visit(cell+1);
    }
    require(through,"QSGS has no left-right face-connected pore path with periodic y");
    std::cout << "[QSGS geometry] core=" << g.Nx << 'x' << g.Ny
              << " actual_phi=" << phi << " physical_Lx=" << g.Nx*clength
              << " physical_Ly=" << g.Ny*clength << " Pe_reference_lu=" << charLength
              << " percolates_periodic_y=1" << std::endl;
}

Geometry trimGeometry(const Geometry &source, std::size_t left, std::size_t right)
{
    require(left + right < source.Nx, "geometry trim removes the full x extent");
    Geometry g;
    g.Nx = source.Nx - left - right;
    g.Ny = source.Ny;
    g.Solid.assign(g.Nx*g.Ny, 0);
    for (std::size_t x=0;x<g.Nx;++x)
    for (std::size_t y=0;y<g.Ny;++y)
        g.Solid[x+g.Nx*y]=source.Solid[(x+left)+source.Nx*y];
    return g;
}

std::vector<unsigned char> addBuffers(const Geometry &g, std::size_t inlet,
                                      std::size_t outlet)
{
    const std::size_t nx=g.Nx+inlet+outlet;
    std::vector<unsigned char> solid(nx*g.Ny,0);
    for (std::size_t x=0;x<g.Nx;++x)
    for (std::size_t y=0;y<g.Ny;++y)
        solid[x+inlet+nx*y]=g.Solid[x+g.Nx*y];
    return solid;
}

Grid trackingGrid(const Geometry &g, const std::vector<unsigned char> &solid,
                  const std::vector<double> &ux, const std::vector<double> &uy,
                  std::size_t fullNx)
{
    Grid grid;
    grid.Dim=2; grid.N={{fullNx,g.Ny,1}}; grid.Dx=1.0;
    grid.Solid=solid; grid.Velocity.resize(solid.size());
    for (std::size_t i=0;i<solid.size();++i)
        grid.Velocity[i]={{ux[i],uy[i],0.0}};
    grid.Validate();
    return grid;
}

std::vector<Particle> makeParticles(const Grid &grid, std::size_t count,
                                    std::uint64_t seed, std::size_t inlet,
                                    double injectionBackoffLu)
{
    require(inlet >= 1, "at least one inlet buffer cell is needed");
    const double injectionX = static_cast<double>(inlet) - 1.0 - injectionBackoffLu;
    require(std::isfinite(injectionBackoffLu) && injectionBackoffLu >= 0.0 &&
            injectionX >= 0.0 && injectionX < static_cast<double>(inlet),
            "injection line must remain inside the inlet buffer");
    std::vector<Particle> particles(count);
    // Release particles at integer y coordinates in the inlet buffer.
    // With a backoff of 10 lattice units the release line is at x=inlet-11.
    for (std::size_t i=0;i<count;++i) {
        RandomState state; state.State=seed + UINT64_C(0x9e3779b97f4a7c15)*i;
        const std::size_t y=std::min(grid.N[1]-1,
            static_cast<std::size_t>(state.Uniform()*grid.N[1]));
        Particle &p=particles[i];
        p.RNG.State=state.State; p.Pos={{injectionX,static_cast<double>(y),0.0}};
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
        vmax=std::max(vmax,std::max(std::abs(grid.Velocity[i][0]),
                                    std::abs(grid.Velocity[i][1])));
    double dt=1.0;
    if (vmax > 0.0) dt=std::min(dt,0.2/vmax);
    if (dm > 0.0) dt=std::min(dt,0.04/(2.0*dm));
    require(std::isfinite(dt) && dt > 0.0, "invalid particle dt");
    return dt;
}

std::size_t envSteps(const char *name, std::size_t fallback)
{
    const char *raw=std::getenv(name);
    if (!raw) return fallback;
    const std::string value(raw);
    require(!value.empty() && value.find_first_not_of("0123456789")==std::string::npos,
            std::string("invalid step count in ")+name);
    const auto n=std::stoull(value);
    require(n>0 && n<=std::numeric_limits<std::size_t>::max(),
            std::string("invalid positive step count in ")+name);
    return static_cast<std::size_t>(n);
}

bool envFlag(const char *name,bool fallback)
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
    return pe >= 1000.0 ? 200000 : 50000;
}

std::size_t particleCount(double pe)
{
    if (pe<=1.0) return 60000;
    if (pe<=10.0) return 55000;
    return 50500;
}

struct Progress
{
    std::size_t Right=0, Lost=0, Pending=0;
};

Progress countParticles(const std::vector<Particle> &particles)
{
    Progress p;
    for (const Particle &q:particles) {
        require(std::isfinite(q.Pos[0]) && std::isfinite(q.Pos[1]),
                "non-finite particle coordinate");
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
    out << prefix << '_' << kind << (finalFrame?"_final_step_":"_step_")
        << std::setw(12) << std::setfill('0') << steps << ".h5";
    return out.str();
}

// Files are opened only for frame output, never at individual particle steps.
// RAII closes a partially written HDF5 file if a dataset write fails.
class H5Frame
{
public:
    explicit H5Frame(const std::string &name)
        : File(H5Fcreate(name.c_str(),H5F_ACC_TRUNC,H5P_DEFAULT,H5P_DEFAULT))
    { require(File>=0,"cannot create HDF5 frame: "+name); }
    ~H5Frame() { if (File>=0) H5Fclose(File); }
    H5Frame(const H5Frame &)=delete;
    H5Frame &operator=(const H5Frame &)=delete;

    template<class T>
    void Data(const char *name, hid_t type, const std::vector<T> &v)
    {
        const hsize_t dims[1]={static_cast<hsize_t>(v.size())};
        Check(H5LTmake_dataset(File,name,1,dims,type,v.data()),name);
    }
    void Scalar(const char *name, double value)
    { Data(name,H5T_NATIVE_DOUBLE,std::vector<double>{value}); }
    void Count(const char *name, std::size_t value)
    { Data(name,H5T_NATIVE_ULLONG,std::vector<unsigned long long>{value}); }
    void Text(const char *name, const std::string &value)
    { Check(H5LTset_attribute_string(File,"/",name,value.c_str()),name); }
    void Coordinates(const std::vector<double> &v)
    {
        const hsize_t dims[2]={static_cast<hsize_t>(v.size()/3),3};
        Check(H5LTmake_dataset_double(File,"Coordinates",2,dims,v.data()),"Coordinates");
    }
    void Close()
    {
        Check(H5Fflush(File,H5F_SCOPE_GLOBAL),"flush frame");
        const hid_t file=File; File=-1;
        Check(H5Fclose(file),"close frame");
    }
private:
    hid_t File;
    static void Check(herr_t status,const std::string &what)
    { require(status>=0,"HDF5 write failed: "+what); }
};

template<class FlowState>
void writeFlowFrame(const std::string &name, const FlowState &flow,
                    const std::vector<unsigned char> &solid,
                    std::size_t nx, std::size_t ny, std::size_t step,
                    std::size_t inlet, std::size_t outlet,
                    double lt, double clength, bool finalFrame)
{
    const std::size_t n=nx*ny;
    require(flow.Ux.size()==n && flow.Uy.size()==n && flow.Rho.size()==n && solid.size()==n,
            "flow frame size mismatch");
    std::vector<double> velocity(3*n),gamma(n);
    for (std::size_t i=0;i<n;++i) {
        velocity[3*i]=flow.Ux[i]; velocity[3*i+1]=flow.Uy[i];
        gamma[i]=solid[i]?1.0:0.0;
    }
    H5Frame file(name);
    file.Data("Velocity_0",H5T_NATIVE_DOUBLE,velocity);
    file.Data("Density_0",H5T_NATIVE_DOUBLE,flow.Rho);
    file.Data("Gamma",H5T_NATIVE_DOUBLE,gamma);
    file.Data("Solid",H5T_NATIVE_UCHAR,solid);
    file.Count("Nx",nx); file.Count("Ny",ny); file.Count("Nz",1);
    file.Count("flow_steps",step); file.Count("step",step);
    file.Count("flow_converged",flow.Converged?1:0);
    file.Count("is_final",finalFrame?1:0);
    file.Count("inlet_extension",inlet); file.Count("outlet_extension",outlet);
    file.Scalar("time_lattice",static_cast<double>(step));
    file.Scalar("time_s",static_cast<double>(step)*lt);
    file.Scalar("lt_s",lt); file.Scalar("Clength_m_per_lu",clength);
    file.Scalar("velocity_residual",flow.RelativeVelocityResidual);
    file.Scalar("PermeabilityK_last",flow.Permeability);
    file.Close();
}

void writeParticleFrame(const std::string &name, const std::vector<Particle> &particles,
                        const Grid &grid, std::size_t step, double time, double dt,
                        double lt, double clength, std::size_t inlet, double injectionX,
                        std::size_t coreNx, std::size_t cadence, const Progress &progress,
                        const std::string &reason, bool finalFrame,
                        double nu, double dm, double pe, double charLengthLu){
    const double nan=std::numeric_limits<double>::quiet_NaN();
    const std::size_t n=particles.size();
    std::vector<double> coords(3*n),initial(n),exitTime(n),entry(n),terminal(n),
        elapsed(n),elapsedS(n),occupation(n),occupationS(n),age(n),ageS(n),hit(3*n),l3(n),displacement(n);
    std::vector<unsigned char> exited(n),lost(n),hitSolid(n),exitType(n),entered(n);
    std::vector<unsigned long long> ids(n),rng(n),returns(n),collisions(n);
    std::vector<long long> hitCell(3*n);
    for (std::size_t i=0;i<n;++i) {
        const Particle &q=particles[i];
        ids[i]=i; initial[i]=q.InitialX; exited[i]=q.Exited?1:0;
        lost[i]=q.HadInletWrap?1:0; hitSolid[i]=q.HitSolid?1:0;
        // exit_type: 0=pending, 1=right exit, 2=full-domain left loss.
        exitType[i]=!q.Exited?0:(q.HadInletWrap?2:1);
        entered[i]=q.Residence.EntryTime>=0.0?1:0;
        entry[i]=entered[i]?q.Residence.EntryTime:nan;
        exitTime[i]=q.ExitTime; terminal[i]=q.Exited?std::abs(q.ExitTime):nan;
        elapsed[i]=exitType[i]==1?terminal[i]-entry[i]:nan;
        elapsedS[i]=elapsed[i]*lt;
        occupation[i]=q.Residence.OccupationTime; occupationS[i]=occupation[i]*lt;
        age[i]=!q.Exited && entered[i]?time-entry[i]:nan; ageS[i]=age[i]*lt;
        rng[i]=q.RNG.State; returns[i]=q.Residence.BufferReturns;
        collisions[i]=q.Collisions; l3[i]=q.L3; displacement[i]=static_cast<double>(q.Displacement);
        for (std::size_t d=0;d<3;++d) {
            coords[3*i+d]=q.Pos[d]; hit[3*i+d]=q.HitPoint[d]; hitCell[3*i+d]=q.HitCell[d];
        }
    }
    H5Frame file(name);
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
    file.Data("Displacement",H5T_NATIVE_DOUBLE,displacement);
    file.Scalar("nu_lattice",nu); file.Scalar("Dm_lattice",dm);
    file.Scalar("Pe",pe); file.Scalar("char_length_lu",charLengthLu);
    file.Count("N",n); file.Count("step",step); file.Count("tracking_steps",step);
    file.Count("Nx",grid.N[0]); file.Count("Ny",grid.N[1]); file.Count("Nz",1);
    file.Count("core_Nx",coreNx); file.Count("core_Ny",grid.N[1]);
    file.Count("inlet_extension",inlet); file.Count("right_exit",progress.Right);
    file.Scalar("injection_x",injectionX);
    file.Scalar("injection_offset_from_core_inlet_lu",static_cast<double>(inlet)-injectionX);
    file.Count("left_loss",progress.Lost); file.Count("pending",progress.Pending);
    file.Count("particle_output_steps",cadence); file.Count("is_final",finalFrame?1:0);
    file.Scalar("time",time); file.Scalar("time_lattice",time);
    file.Scalar("time_s",time*lt); file.Scalar("dt_lattice",dt);
    file.Scalar("lt_s",lt); file.Scalar("Clength_m_per_lu",clength);
    file.Scalar("core_length_m",coreNx*clength);
    file.Text("stop_reason",reason);
    file.Text("exit_type_codes","0=pending_right_censored;1=right_exit;2=left_loss");
    file.Text("FPT_definition","first_right_core_exit_minus_first_core_entry_including_buffer_revisits");
    file.Text("pending_policy","unknown_exit_time;do_not_impute_observation_end");
    file.Close();
}

void writeOutputs(const std::string &prefix, const std::vector<Particle> &p,
                  double dt, double lt, double clength, std::size_t coreNx, std::size_t coreNy,
                  std::size_t maxSteps, std::size_t steps, double finalTime,
                  std::size_t inletBuffer, std::size_t outletBuffer,
                  std::size_t trimLeft, std::size_t trimRight,
                  double nu, double dm, double pe, double charLengthLu,
                  bool flowConverged, const std::string &stopReason,
                  double injectionX,
                  std::size_t flowCadence, std::size_t particleCadence,
                  const std::string &finalFrame)
{
    const double nan=std::numeric_limits<double>::quiet_NaN();
    std::ofstream particles(prefix+"_residence_times.csv");
    require(bool(particles), "cannot create residence CSV");
    particles << std::setprecision(17)
        << "particle_id,exit_type,entered_core,first_entry_time_lattice,terminal_time_lattice,"
           "FPT_elapsed_lattice,FPT_elapsed_s,core_occupation_lattice,core_occupation_s,"
           "buffer_returns,censor_age_lattice,censor_age_s,x,y,rng_state,hit_solid,"
           "hit_x,hit_y,hit_cell_x,hit_cell_y,reflection_L3\n";
    std::size_t right=0,lost=0,pending=0,entered=0,pendingEntered=0;
    std::vector<double> times;
    for (std::size_t i=0;i<p.size();++i) {
        const Particle &q=p[i];
        const bool entry=q.Residence.EntryTime >= 0.0;
        const bool success=q.Exited && !q.HadInletWrap;
        if (entry) ++entered;
        if (!q.Exited) { ++pending; if (entry) ++pendingEntered; }
        else if (success) ++right;
        else ++lost;
        const double fpt=success && entry ? q.ExitTime-q.Residence.EntryTime : nan;
        if (success) {
            require(entry && std::isfinite(fpt) && fpt >= 0.0,
                    "successful exit has invalid entry clock");
            times.push_back(fpt);
        }
        const double age=!q.Exited && entry ? finalTime-q.Residence.EntryTime : nan;
        particles << i << ',' << (!q.Exited?"right_censored":(success?"right_exit":"left_loss"))
            << ',' << entry << ',' << (entry?q.Residence.EntryTime:nan)
            << ',' << (q.Exited?std::abs(q.ExitTime):nan)
            << ',' << fpt << ',' << fpt*lt
            << ',' << q.Residence.OccupationTime << ',' << q.Residence.OccupationTime*lt
            << ',' << q.Residence.BufferReturns << ',' << age << ',' << age*lt
            << ',' << q.Pos[0] << ',' << q.Pos[1] << ',' << q.RNG.State
            << ',' << q.HitSolid << ',' << q.HitPoint[0] << ',' << q.HitPoint[1]
            << ',' << q.HitCell[0] << ',' << q.HitCell[1] << ',' << q.L3 << '\n';
    }
    double mean=nan, var=nan, dl=nan;
    if (!times.empty()) {
        mean=0.0; for (double t:times) mean+=t; mean/=times.size();
        if (times.size()>1) {
            var=0.0; for (double t:times) { const double d=t-mean; var+=d*d; }
            var/=times.size()-1;
            if (mean>0.0) dl=std::pow(coreNx*clength,2)*var/(2.0*mean*mean*mean*lt);
        }
    }
    std::ofstream summary(prefix+"_residence_summary.csv");
    require(bool(summary), "cannot create residence summary");
    summary << std::setprecision(17)
        << "status,steps,final_time_lattice,dt_lattice,injected,entered_core,right_exit,"
           "left_loss,pending,pending_entered_core,right_exit_fraction,mean_T_lattice,"
           "var_T_lattice,D_L_provisional_m2_s,D_L_complete_m2_s,max_steps,"
           "nu_lattice,Dm_lattice,Pe,lt_s,Clength_m_per_lu,core_Nx,core_Ny,"
           "flow_output_steps,particle_output_steps,final_particle_frame\n";
    summary << stopReason
        << ',' << steps << ',' << finalTime << ',' << dt << ',' << p.size()
        << ',' << entered << ',' << right << ',' << lost << ',' << pending
        << ',' << pendingEntered << ',' << static_cast<double>(right)/p.size()
        << ',' << mean << ',' << var << ',' << dl << ',' << (pending==0?dl:nan)
        << ',' << maxSteps << ',' << nu << ',' << dm << ',' << pe << ',' << lt
        << ',' << clength << ',' << coreNx << ',' << coreNy
        << ',' << flowCadence << ',' << particleCadence << ',' << finalFrame << '\n';
    std::ofstream meta(prefix+"_metadata.txt");
    require(bool(meta), "cannot create metadata");
    meta << std::setprecision(17)
         << "format=JFM_FPT_CUDA_BUFFER_V3\n"
         << "stop_condition=all_terminal_or_tail_stagnation_optional_emergency_cap\n"
         << "stop_reason=" << stopReason << '\n'
         << "max_steps_zero_means=no_default_hard_cap\n"
         << "pe1_stop_policy=right_exit_at_least_30000_then_3_quiet_intervals_of_10000000_steps\n"
         << "pe1_monitor_steps=10000000\n"
         << "tail_small_fraction=0.001\ntail_small_quiet_frames=5\n"
         << "tail_large_fraction=0.005\ntail_large_quiet_frames=10\n"
         << "tail_quiet_clock=starts_at_threshold_entry_resets_on_new_right_exit\n"
         << "flow_output_steps=" << flowCadence << '\n'
         << "particle_output_steps=" << particleCadence << '\n'
         << "final_particle_frame=" << finalFrame << '\n'
         << "FPT_elapsed=first_right_core_exit_minus_first_core_entry_including_buffer_revisits\n"
         << "core_occupation=sum_of_time_inside_core_excluding_buffer_time\n"
         << "D_L_definition=conditional_on_successful_right_core_exits_using_elapsed_FPT\n"
         << "pending_policy=right_censored_no_imputed_exit_no_complete_DL\n"
         << "left_crossing=loss_only_at_full_domain_x0\n"
         << "core_inlet_return=continue_tracking_no_clock_reset\n"
         << "injection=uniform_transverse_line_in_inlet_buffer\n"
         << "injection_x=" << injectionX << "\ninjection_offset_from_core_inlet_lu="
         << (inletBuffer-injectionX) << "\ninjection_backoff_from_previous_lu=10\n"
         << "solid_collision=existing_CUDA_legacy_PureReflect_not_ADE_bounceback\n"
         << "core_Nx=" << coreNx << "\ncore_Ny=" << coreNy
         << "\ncore_inlet_x=" << inletBuffer << "\ncore_outlet_x=" << inletBuffer+coreNx
         << "\ndt_lattice=" << dt << "\nlt_seconds_per_lattice_time=" << lt
         << "\nClength_m_per_lu=" << clength << "\nchar_length_lu=" << charLengthLu
         << "\ninlet_buffer=" << inletBuffer << "\noutlet_buffer=" << outletBuffer
         << "\ngeometry_trim_left=" << trimLeft << "\ngeometry_trim_right=" << trimRight
         << "\nflow_converged=" << flowConverged << '\n';

}
}

int main(int argc, char **argv)
try
{
    if (argc==2 && std::string(argv[1])=="--features") {
        std::cout << "QSGS_CORE_2X_800 QSGS_DOMAIN2X_1600 QSGS_EXPECTED_CORE_NX QSGS_CHECK_ONLY QSGS_FRESH_RUN_ONLY QSGS_FLOW_DIAGNOSTICS_FROM_STEP0" << std::endl;
        return 0;
    }
    if (argc < 9)
    {
        std::cerr << "Usage: " << argv[0]
                  << " geometry.h5 nu_lattice Dm_lattice Pe lt_s_per_step"
                  << " Clength_m_per_lu max_tracking_steps output_prefix"
                  << " [inlet_buffer outlet_buffer device threads batch_steps trim_left trim_right flow_max_steps char_length_lu]\n";
        return 2;
    }
    const std::string geometryFile=argv[1];
    const double nu=std::stod(argv[2]);
    const double dm=std::stod(argv[3]);
    const double pe=std::stod(argv[4]);
    const double lt=std::stod(argv[5]);
    const double clength=std::stod(argv[6]);
    const std::size_t requestedMaxSteps=std::stoull(argv[7]);
    const std::string prefix=argv[8];
    const std::size_t inlet=argc>9?std::stoull(argv[9]):50;
    const std::size_t outlet=argc>10?std::stoull(argv[10]):10;
    const int device=argc>11?std::stoi(argv[11]):0;
    const std::size_t threads=argc>12?std::stoull(argv[12]):256;
    const std::size_t batch=argc>13?std::stoull(argv[13]):10000;
    const std::size_t trimLeft=argc>14?std::stoull(argv[14]):5;
    const std::size_t trimRight=argc>15?std::stoull(argv[15]):5;
    const std::size_t flowMaxSteps=argc>16?std::stoull(argv[16]):5000000;
    const double charLengthLu=argc>17?std::stod(argv[17]):20.0;
    require(std::isfinite(nu) && std::isfinite(dm) && std::isfinite(pe) &&
            std::isfinite(lt) && std::isfinite(clength) && std::isfinite(charLengthLu) &&
            nu>0.0 && dm>0.0 && pe>0.0 && lt>0.0 && clength>0.0 && batch>0 && flowMaxSteps>0 && charLengthLu>0.0,
            "invalid positive input");
    // Zero disables the step limit. The tail stopping rule still applies.
    const std::size_t maxSteps = requestedMaxSteps;
    const std::size_t flowCadence=envSteps("FPT_FLOW_OUTPUT_STEPS",flowFrameSteps(pe));
    const std::size_t particleCadence=envSteps("FPT_PARTICLE_OUTPUT_STEPS",particleFrameSteps(pe));

    // Reject restart requests because this driver always starts a new pulse.
    const char *resumeEnv=std::getenv("FPT_RESUME_DIR");
    const char *resumeCheckEnv=std::getenv("FPT_RESUME_CHECK_ONLY");
    require(!resumeEnv || !*resumeEnv,
            "QSGS is a fresh-run target; unset FPT_RESUME_DIR (Pe=1 restarts belong to testMicroplastics)");
    require(!resumeCheckEnv || std::string(resumeCheckEnv)!="1",
            "QSGS uses QSGS_CHECK_ONLY for geometry checks; unset FPT_RESUME_CHECK_ONLY");

    const Geometry sourceGeometry=readGeometry(geometryFile);
    const std::size_t expectedCore=envSteps("QSGS_EXPECTED_CORE_NX",sourceGeometry.Nx);
    require((expectedCore==800 || expectedCore==1600) &&
            sourceGeometry.Nx==expectedCore && sourceGeometry.Ny==expectedCore,
            "QSGS input size differs from QSGS_EXPECTED_CORE_NX for this campaign");
    validateQsgs(geometryFile,sourceGeometry,trimLeft,trimRight,nu,dm,lt,clength,charLengthLu);
    const char *geometryCheck=std::getenv("QSGS_CHECK_ONLY");
    if (geometryCheck && std::string(geometryCheck)=="1") {
        std::cout << "[QSGS] GEOMETRY CHECK PASSED; no GPU simulation started" << std::endl;
        return 0;
    }
    const Geometry geometry=trimGeometry(sourceGeometry,trimLeft,trimRight);
    const std::size_t fullNx=geometry.Nx+inlet+outlet;
    const std::vector<unsigned char> fullSolid=addBuffers(geometry,inlet,outlet);

    constexpr double InjectionBackoffLu=10.0;
    const double injectionX=static_cast<double>(inlet)-1.0-InjectionBackoffLu;
    PeriodicRW::CudaFlowResult flow;
    { // Release the flow solver's device allocations before particle tracking.
        CudaFlowConfig flowConfig;
        flowConfig.Nx=fullNx; flowConfig.Ny=geometry.Ny; flowConfig.Nu=nu;
        flowConfig.InletVelocity=pe*dm/charLengthLu;
        flowConfig.OutletDensity=1.0;
        flowConfig.InletExtension=inlet; flowConfig.OutletExtension=outlet;
        flowConfig.MaxSteps=flowMaxSteps; flowConfig.StopOnConvergenceOnly=false;
        flowConfig.OutputEvery=flowCadence; flowConfig.ProgressEvery=flowCadence;
        flowConfig.DiagnosticEvery=envSteps("QSGS_FLOW_DIAG_STEPS",1000);
        flowConfig.DiagnosticStages=envFlag("QSGS_FLOW_DIAG_STAGES",true);
        flowConfig.DebugSynchronizeKernels=envFlag("QSGS_CUDA_SYNC",false);
        std::cout << std::setprecision(17) << "[QSGS SCALING] nu_lu=" << nu << " Dm_lu=" << dm
                  << " lt_s=" << lt << " Clength=" << clength
                  << " nu_phys=" << nu*clength*clength/lt << " Dm_phys=" << dm*clength*clength/lt
                  << " u_in_lu=" << flowConfig.InletVelocity
                  << " u_in_phys=" << flowConfig.InletVelocity*clength/lt
                  << " Pe=" << pe << " Re_ref=" << pe*dm/nu
                  << " diagnostic_steps=" << flowConfig.DiagnosticEvery << std::endl;
        std::ofstream flowProgress(prefix+"_flow_progress.csv");
        require(bool(flowProgress),"cannot create flow progress CSV");
        flowProgress << std::setprecision(17)
                     << "step,time_s,velocity_residual,permeability,permeability_relative_change,converged,is_final\n";
        auto logFlow=[&](const auto &state, bool finalFrame) {
            flowProgress << state.Steps << ',' << state.Steps*lt << ','
                         << state.RelativeVelocityResidual << ',' << state.Permeability << ','
                         << state.PermeabilityRelativeChange << ',' << state.Converged << ','
                         << finalFrame << '\n';
            flowProgress.flush();
            require(bool(flowProgress),"cannot write flow progress CSV");
        };
        flowConfig.OutputCallback=[&](const PeriodicRW::CudaFlowSnapshot &snapshot) {
            writeFlowFrame(frameName(prefix,"flow",snapshot.Steps,false),snapshot,fullSolid,
                           fullNx,geometry.Ny,snapshot.Steps,inlet,outlet,lt,clength,false);
            logFlow(snapshot,false);
        };
        flowConfig.ThreadsPerBlock=threads; flowConfig.Device=device;
        CudaD2Q9FlowSolver flowSolver(flowConfig,fullSolid);
        flow=flowSolver.Run();
        writeFlowFrame(frameName(prefix,"flow",flow.Steps,true),flow,fullSolid,
                       fullNx,geometry.Ny,flow.Steps,inlet,outlet,lt,clength,true);
        logFlow(flow,true);
        require(flow.Converged && !flow.NumericalFailure && flow.NonFiniteVelocityCount==0,
                "CUDA flow did not converge cleanly");
    }

    const Grid grid=trackingGrid(geometry,fullSolid,flow.Ux,flow.Uy,fullNx);
    Config config;
    config.GeometryTag=geometryFile;
    config.NumParticles=particleCount(pe); config.NumGroups=16; config.Seed=20261101;
    config.Dm=dm; config.MaxDt=1.0; config.CellStep=0.2;
    config.Uref=pe*dm/charLengthLu;
    config.MaxSteps=maxSteps?maxSteps:std::numeric_limits<std::uint64_t>::max();
    config.MaxTimeTau=1.e12; config.Boundary=BoundaryMode::StopOnAllExit;
    config.CoreInletX=static_cast<double>(inlet);
    config.CoreOutletX=static_cast<double>(inlet+geometry.Nx);
    config.FluxWeighted=false; config.UniformVolume=true;
    config.FPTPeriods.clear();
    const double dt=chooseDt(grid,dm);
    std::size_t steps=0; double time=0.0;
    std::vector<Particle> particles=makeParticles(grid,config.NumParticles,config.Seed,inlet,InjectionBackoffLu);
    CudaParticleEngine engine(grid,config,device,threads);
    engine.UploadParticles(particles);

    Progress progress=countParticles(particles);
    const bool pe1=pe<=1.0;
    const std::size_t monitorCadence=pe1?10000000:particleCadence;
    PeriodicRW::FptTailPolicy tail(config.NumParticles,particleCadence,5,10,
                                   pe1?30000:0,pe1?10000000:0,pe1?3:0);
    std::string stopReason;
    // Apply the tail stopping rule to the injected pulse.
    tail.Observe(steps,progress.Right,progress.Lost);
    std::ofstream trackingProgress(prefix+"_tracking_progress.csv");
    require(bool(trackingProgress),"cannot create tracking progress CSV");
    trackingProgress << std::setprecision(17)
        << "step,time_lattice,time_s,right_exit,left_loss,pending,pending_fraction,"
           "small_tail_quiet_steps,large_tail_quiet_steps,pe1_quiet_steps,is_final,stop_reason\n";
    auto logParticles=[&](bool finalFrame) {
        trackingProgress << steps << ',' << time << ',' << time*lt << ',' << progress.Right
            << ',' << progress.Lost << ',' << progress.Pending << ','
            << static_cast<double>(progress.Pending)/particles.size() << ','
            << tail.SmallQuietSteps(steps) << ',' << tail.LargeQuietSteps(steps)
            << ',' << tail.CustomQuietSteps(steps)
            << ',' << finalFrame << ',' << (finalFrame?stopReason:"running") << '\n';
        trackingProgress.flush();
        require(bool(trackingProgress),"cannot write tracking progress CSV");
    };
    auto saveParticles=[&](bool finalFrame) {
        const std::string name=frameName(prefix,"particles",steps,finalFrame);
        writeParticleFrame(name,particles,grid,steps,time,dt,lt,clength,inlet,injectionX,
                           geometry.Nx,particleCadence,progress,
                           finalFrame?stopReason:"running",finalFrame,nu,dm,pe,charLengthLu);
        logParticles(finalFrame);
        return name;
    };
    saveParticles(false);
    std::cout << "[CUDA FPT] dt_lattice=" << dt << " dt_s=" << dt*lt
              << " flow_output_steps=" << flowCadence
              << " particle_output_steps=" << particleCadence
              << " monitor_steps=" << monitorCadence
              << " injected_particles=" << config.NumParticles
              << " max_tracking_steps=" << maxSteps
              << (maxSteps ? " (finite observation window)" : " (disabled)") << std::endl;
    while (stopReason.empty())
    {
        // Split batches at frame boundaries to keep output times independent of BatchSteps.
        const std::size_t toFrame=particleCadence-steps%particleCadence;
        std::size_t n=std::min(batch,toFrame);
        if (maxSteps) n=std::min(n,maxSteps-steps);
        require(n>0 && n<=std::numeric_limits<std::size_t>::max()-steps,
                "particle step counter overflow");
        const double nextTime=static_cast<double>(steps+n)*dt;
        require(std::isfinite(nextTime) && nextTime>time,"particle time no longer advances");
        engine.AdvanceSteps(time,dt,n);
        steps += n; time=nextTime;
        engine.DownloadParticles(particles);
        progress=countParticles(particles);
        if (const char *reason=tail.Observe(steps,progress.Right,progress.Lost)) stopReason=reason;
        if (stopReason.empty() && maxSteps && steps>=maxSteps) stopReason="emergency_cap_censored";
        if (stopReason.empty() && steps%particleCadence==0) saveParticles(false);
        else if (stopReason.empty() && steps%monitorCadence==0) logParticles(false);
        if (steps%monitorCadence==0 || steps%particleCadence==0 || !stopReason.empty())
            std::cout << "[CUDA FPT] steps=" << steps << " right=" << progress.Right
                      << " lost=" << progress.Lost << " pending=" << progress.Pending
                      << " time=" << time << " reason="
                      << (stopReason.empty()?"running":stopReason) << std::endl;
    }
    // Save all particle IDs in the final frame, including lost and censored particles.
    const std::string finalFrame=saveParticles(true);
    writeOutputs(prefix,particles,dt,lt,clength,geometry.Nx,geometry.Ny,maxSteps,steps,time,inlet,outlet,
                 trimLeft,trimRight,nu,dm,pe,charLengthLu,flow.Converged,stopReason,
                 injectionX,flowCadence,particleCadence,finalFrame);
    std::cout << "[CUDA FPT] finished reason=" << stopReason << " final_frame=" << finalFrame << std::endl;
    // Tail truncation leaves the run incomplete. Only the step limit returns code 3.
    return stopReason=="emergency_cap_censored" ? 3 : 0;
}
catch (const std::exception &e)
{
    std::cerr << "cuda_qsgs_fpt: " << e.what() << '\n';
    return 1;
}
