/*
 * This file is part of LBMRW, a module of the MultiscaleFlow-X open source platform.
 * Copyright (c) 2026 Jiangjiang Wang and Sergio Torres
 * Authors: Jiangjiang Wang and Sergio Torres
 */

// HDF5 geometry input for the D3Q15 solver.
//
// Reads the HDF5 files written by porous_media.m (writePorousH5):
//   /SolidPore3D  int32, MATLAB size [Nsolid+1, 4] -> HDF5 (C order) [4, Nsolid+1]
//                 rows (x, y, z, mark), zero-based; mark 1 = solid; the final
//                 row (Nx-1, Ny-1, Nz-1, 0) records the extent.
//   /t0/channel0  uint8, MATLAB [Nx,Ny,Nz] -> HDF5 [Nz,Ny,Nx]; 1 = solid, 2 = pore
//   /grid_data    uint8, MATLAB [Nx,Ny,Nz] -> HDF5 [Nz,Ny,Nx]; 1 = solid, 0 = pore
// Check any dense dataset against the sparse solid mask, voxel by voxel.
//
// Linear index everywhere: i = x + Nx*(y + Ny*z), x = flow direction.
// This reader uses the HDF5 C API.
#ifndef JFM_GEOMETRY3D_H
#define JFM_GEOMETRY3D_H

#include <hdf5.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <stdexcept>
#include <string>
#include <vector>

namespace PeriodicRW
{
namespace Geo3D
{

inline void Require(bool ok, const std::string &message)
{
    if (!ok) throw std::runtime_error("Geometry3D: " + message);
}

struct Geometry3D
{
    std::size_t Nx = 0, Ny = 0, Nz = 0;
    std::vector<unsigned char> Solid;   // 1 = solid, 0 = pore
    std::string Source;                 // dataset actually used
    std::string CrossCheck;             // dense dataset compared against, if any
    std::size_t Index(std::size_t x, std::size_t y, std::size_t z) const { return x + Nx*(y + Ny*z); }
    std::size_t Size() const { return Nx*Ny*Nz; }
};

namespace detail
{
struct H5File
{
    hid_t Id = -1;
    explicit H5File(const std::string &name) { Id = H5Fopen(name.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT); }
    ~H5File() { if (Id >= 0) H5Fclose(Id); }
};

inline bool Exists(hid_t file, const std::string &path)
{
    // H5Lexists must be applied component by component.
    std::size_t pos = 1;
    while (true)
    {
        const std::size_t next = path.find('/', pos);
        const std::string part = path.substr(0, next);
        if (H5Lexists(file, part.c_str(), H5P_DEFAULT) <= 0) return false;
        if (next == std::string::npos) return true;
        pos = next + 1;
    }
}

// Reads a rank-3 uint8 dataset stored as [Nz,Ny,Nx] (C order) into x-fastest order.
inline std::vector<unsigned char> ReadDense(hid_t file, const std::string &path,
                                            std::size_t &nx, std::size_t &ny, std::size_t &nz)
{
    const hid_t d = H5Dopen2(file, path.c_str(), H5P_DEFAULT);
    Require(d >= 0, "cannot open " + path);
    const hid_t s = H5Dget_space(d);
    const int rank = H5Sget_simple_extent_ndims(s);
    hsize_t dims[3] = {0, 0, 0};
    if (rank == 3) H5Sget_simple_extent_dims(s, dims, nullptr);
    std::vector<unsigned char> buf;
    if (rank == 3)
    {
        nz = dims[0]; ny = dims[1]; nx = dims[2];
        buf.resize(nx*ny*nz);
        const herr_t st = H5Dread(d, H5T_NATIVE_UCHAR, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf.data());
        H5Sclose(s); H5Dclose(d);
        Require(st >= 0, "failed reading " + path);
    }
    else { H5Sclose(s); H5Dclose(d); Require(false, path + " must be rank 3"); }
    return buf;   // C order [z][y][x] == x + nx*(y + ny*z)
}
} // namespace detail

inline Geometry3D ReadSparse(hid_t file)
{
    const hid_t d = H5Dopen2(file, "/SolidPore3D", H5P_DEFAULT);
    Require(d >= 0, "cannot open /SolidPore3D");
    const hid_t s = H5Dget_space(d);
    const int rank = H5Sget_simple_extent_ndims(s);
    hsize_t dims[2] = {0, 0};
    if (rank == 2) H5Sget_simple_extent_dims(s, dims, nullptr);
    if (rank != 2 || (dims[0] != 4 && dims[1] != 4)) { H5Sclose(s); H5Dclose(d); Require(false, "/SolidPore3D must be 4xN or Nx4"); }
    const bool fourByN = dims[0] == 4;          // MATLAB [N,4] arrives as [4,N]
    const std::size_t n = static_cast<std::size_t>(fourByN ? dims[1] : dims[0]);
    std::vector<int32_t> raw(4*n);
    const herr_t st = H5Dread(d, H5T_NATIVE_INT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, raw.data());
    H5Sclose(s); H5Dclose(d);
    Require(st >= 0, "failed reading /SolidPore3D");
    auto at = [&](std::size_t row, int col) -> int64_t { return fourByN ? raw[std::size_t(col)*n + row] : raw[4*row + std::size_t(col)]; };

    int64_t mx = -1, my = -1, mz = -1;
    std::size_t extentRows = 0;
    int64_t extentX = -1, extentY = -1, extentZ = -1;
    for (std::size_t r = 0; r < n; ++r)
    {
        const int64_t x = at(r,0), y = at(r,1), z = at(r,2), m = at(r,3);
        Require(x >= 0 && y >= 0 && z >= 0, "negative coordinate in /SolidPore3D row " + std::to_string(r));
        Require(m == 0 || m == 1, "mark must be 0 or 1 in /SolidPore3D row " + std::to_string(r));
        if (m == 0)
        {
            ++extentRows; extentX = x; extentY = y; extentZ = z;
        }
        else
        {
            mx = std::max(mx, x); my = std::max(my, y); mz = std::max(mz, z);
        }
    }
    Require(extentRows == 1, "/SolidPore3D must contain exactly one extent row with mark 0");
    Require(at(n - 1, 3) == 0, "/SolidPore3D extent row must be the final row");
    Require(extentX >= 0 && extentY >= 0 && extentZ >= 0,
            "invalid extent row in /SolidPore3D");
    Require(mx <= extentX && my <= extentY && mz <= extentZ,
            "solid voxel lies outside the extent row in /SolidPore3D");
    Geometry3D g;
    g.Nx = std::size_t(extentX + 1); g.Ny = std::size_t(extentY + 1); g.Nz = std::size_t(extentZ + 1);
    Require(g.Nx > 0 && g.Ny > 0 && g.Nz > 0, "empty /SolidPore3D");
    g.Solid.assign(g.Size(), 0);
    for (std::size_t r = 0; r < n; ++r)
    {
        if (at(r,3) != 1) continue;               // extent row (mark 0) carries no solid
        const std::size_t i = g.Index(std::size_t(at(r,0)), std::size_t(at(r,1)), std::size_t(at(r,2)));
        Require(g.Solid[i] == 0, "duplicate solid voxel in /SolidPore3D row " + std::to_string(r));
        g.Solid[i] = 1;
    }
    g.Source = "/SolidPore3D";
    return g;
}

// Reads the geometry; cross-checks against /t0/channel0 or /grid_data if present.
inline Geometry3D ReadGeometry3D(const std::string &filename)
{
    detail::H5File f(filename);
    Require(f.Id >= 0, "cannot open " + filename);
    const bool sparse = detail::Exists(f.Id, "/SolidPore3D");
    const bool channel = detail::Exists(f.Id, "/t0/channel0");
    const bool grid = detail::Exists(f.Id, "/grid_data");
    Require(sparse || channel || grid, "no /SolidPore3D, /t0/channel0 or /grid_data in " + filename);

    Geometry3D g;
    if (sparse) g = ReadSparse(f.Id);
    if (channel || grid)
    {
        const std::string path = channel ? "/t0/channel0" : "/grid_data";
        const unsigned char solidValue = 1;   // both files use 1 = solid (pore is 2 or 0)
        std::size_t nx = 0, ny = 0, nz = 0;
        std::vector<unsigned char> dense = detail::ReadDense(f.Id, path, nx, ny, nz);
        for (unsigned char v : dense)
            Require(v == 1 || v == (channel ? 2 : 0), "unexpected label in " + path);
        if (!sparse)
        {
            g.Nx = nx; g.Ny = ny; g.Nz = nz; g.Solid.resize(dense.size());
            for (std::size_t i = 0; i < dense.size(); ++i) g.Solid[i] = dense[i] == solidValue ? 1 : 0;
            g.Source = path;
        }
        else
        {
            Require(nx == g.Nx && ny == g.Ny && nz == g.Nz,
                    "extent of /SolidPore3D (" + std::to_string(g.Nx) + "x" + std::to_string(g.Ny) + "x" + std::to_string(g.Nz) +
                    ") differs from " + path + " (" + std::to_string(nx) + "x" + std::to_string(ny) + "x" + std::to_string(nz) + ")");
            std::size_t mismatch = 0;
            for (std::size_t i = 0; i < dense.size(); ++i) mismatch += (dense[i] == solidValue) != (g.Solid[i] != 0);
            Require(mismatch == 0, std::to_string(mismatch) + " voxels differ between /SolidPore3D and " + path);
            g.CrossCheck = path;
        }
    }
    return g;
}

// Adds fluid buffers of `inlet` and `outlet` planes in x.
inline std::vector<unsigned char> AddBuffers(const Geometry3D &g, std::size_t inlet, std::size_t outlet)
{
    const std::size_t nx = g.Nx + inlet + outlet;
    std::vector<unsigned char> full(nx*g.Ny*g.Nz, 0);
    for (std::size_t z = 0; z < g.Nz; ++z)
        for (std::size_t y = 0; y < g.Ny; ++y)
            for (std::size_t x = 0; x < g.Nx; ++x)
                full[(x + inlet) + nx*(y + g.Ny*z)] = g.Solid[g.Index(x, y, z)];
    return full;
}

struct GeometryStats
{
    double Porosity = 0.0;
    std::size_t SolidOnInletPlane = 0, SolidOnOutletPlane = 0;
    // Pore-only layers adjacent to the periodic y/z seams (number of
    // consecutive planes at each face containing no solid).
    std::size_t PoreLayersYmin = 0, PoreLayersYmax = 0, PoreLayersZmin = 0, PoreLayersZmax = 0;
    bool Percolates = false;              // 6-connected pore path x=0 -> x=Nx-1 (y,z periodic)
    double ConnectedPoreFraction = 0.0;   // pore voxels connected to the inlet plane
};

inline GeometryStats Analyse(const Geometry3D &g)
{
    GeometryStats s;
    std::size_t solid = 0;
    for (unsigned char v : g.Solid) solid += v != 0;
    s.Porosity = 1.0 - double(solid)/double(g.Size());
    for (std::size_t z = 0; z < g.Nz; ++z) for (std::size_t y = 0; y < g.Ny; ++y)
    {
        s.SolidOnInletPlane += g.Solid[g.Index(0, y, z)] != 0;
        s.SolidOnOutletPlane += g.Solid[g.Index(g.Nx-1, y, z)] != 0;
    }
    auto yLayerEmpty = [&](std::size_t y) { for (std::size_t z = 0; z < g.Nz; ++z) for (std::size_t x = 0; x < g.Nx; ++x) if (g.Solid[g.Index(x,y,z)]) return false; return true; };
    auto zLayerEmpty = [&](std::size_t z) { for (std::size_t y = 0; y < g.Ny; ++y) for (std::size_t x = 0; x < g.Nx; ++x) if (g.Solid[g.Index(x,y,z)]) return false; return true; };
    while (s.PoreLayersYmin < g.Ny && yLayerEmpty(s.PoreLayersYmin)) ++s.PoreLayersYmin;
    while (s.PoreLayersYmax < g.Ny && yLayerEmpty(g.Ny-1-s.PoreLayersYmax)) ++s.PoreLayersYmax;
    while (s.PoreLayersZmin < g.Nz && zLayerEmpty(s.PoreLayersZmin)) ++s.PoreLayersZmin;
    while (s.PoreLayersZmax < g.Nz && zLayerEmpty(g.Nz-1-s.PoreLayersZmax)) ++s.PoreLayersZmax;

    // Flood fill from the inlet plane through pore voxels (6-connectivity,
    // periodic in y and z as in the flow solver).
    std::vector<unsigned char> seen(g.Size(), 0);
    std::deque<std::size_t> q;
    for (std::size_t z = 0; z < g.Nz; ++z) for (std::size_t y = 0; y < g.Ny; ++y)
    {
        const std::size_t i = g.Index(0, y, z);
        if (!g.Solid[i]) { seen[i] = 1; q.push_back(i); }
    }
    std::size_t reached = 0;
    while (!q.empty())
    {
        const std::size_t i = q.front(); q.pop_front(); ++reached;
        const std::size_t x = i % g.Nx, y = (i / g.Nx) % g.Ny, z = i / (g.Nx*g.Ny);
        if (x == g.Nx-1) s.Percolates = true;
        const std::size_t nb[6] = {
            x > 0 ? g.Index(x-1,y,z) : SIZE_MAX, x+1 < g.Nx ? g.Index(x+1,y,z) : SIZE_MAX,
            g.Index(x,(y+g.Ny-1)%g.Ny,z), g.Index(x,(y+1)%g.Ny,z),
            g.Index(x,y,(z+g.Nz-1)%g.Nz), g.Index(x,y,(z+1)%g.Nz)};
        for (std::size_t j : nb)
            if (j != SIZE_MAX && !seen[j] && !g.Solid[j]) { seen[j] = 1; q.push_back(j); }
    }
    s.ConnectedPoreFraction = double(reached)/double(g.Size() - solid);
    return s;
}

} // namespace Geo3D
} // namespace PeriodicRW

#endif
