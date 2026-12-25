/*
 * This file is part of pydyn (GPL-3.0-or-later, see LICENSE).
 *
 * What the programs of contrib/ms-sbvar need from their host, for a build without MATLAB or Octave:
 *  - memory functions that stop the program when there is no memory, as those of the MEX API do;
 *  - msExit, behind every dw_exit(): Dynare's MEX gateway turns each call into an error whatever its status is (the sources also call
 *    dw_exit(0) on errors), so here every call ends the process with the status PYDYN_MS_FAILURE;
 *  - Write_VAR_Parameters_Mat, after Dynare 7.2's contrib/ms-sbvar/switch_dw/state_space/sbvar/write-mat.cc (Copyright (C) 1996-2011
 *    Daniel Waggoner and Tao Zha, GPL-3.0-or-later): the same four arrays in a MATLAB v5 .mat file written here byte by byte.
 */
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

constexpr int PYDYN_MS_FAILURE = 70;

extern "C"
{
#include "VARio.h"

[[noreturn]] void
msExit([[maybe_unused]] int status)
{
  std::fflush(nullptr);
  std::exit(PYDYN_MS_FAILURE);
}

static void*
checked(void* p, size_t n)
{
  if (!p && n)
    {
      std::fprintf(stderr, "out of memory (%zu bytes)\n", n);
      msExit(1);
    }
  return p;
}

void*
pydyn_malloc(size_t n)
{
  // zeroed: simulation_info_<tag>.out counts degenerate draws with a cutoff that Dynare's sources never set (no draw depends on it)
  return checked(std::calloc(n ? n : 1, 1), n);
}

void*
pydyn_calloc(size_t n, size_t size)
{
  return checked(std::calloc(n, size), n * size);
}

void*
pydyn_realloc(void* p, size_t n)
{
  return checked(std::realloc(p, n), n);
}

static void
element(std::vector<char>& out, int32_t type, const void* data, size_t bytes)
{
  int32_t tag[2] = {type, static_cast<int32_t>(bytes)};
  const char *t = reinterpret_cast<const char*>(tag), *d = static_cast<const char*>(data);
  out.insert(out.end(), t, t + 8);
  out.insert(out.end(), d, d + bytes);
  out.resize((out.size() + 7) / 8 * 8, 0);
}

/* one array of doubles (column-major), as a miMATRIX element of a version 5 .mat file */
static bool
write_array(FILE* f, const std::string& name, const std::vector<int32_t>& dims, const std::vector<double>& data)
{
  std::vector<char> body;
  const uint32_t flags[2] = {6 /* mxDOUBLE_CLASS */, 0};
  element(body, 6 /* miUINT32 */, flags, 8);
  element(body, 5 /* miINT32 */, dims.data(), 4 * dims.size());
  element(body, 1 /* miINT8 */, name.data(), name.size());
  element(body, 9 /* miDOUBLE */, data.data(), 8 * data.size());
  const int32_t tag[2] = {14 /* miMATRIX */, static_cast<int32_t>(body.size())};
  return std::fwrite(tag, 1, 8, f) == 8 && std::fwrite(body.data(), 1, body.size(), f) == body.size();
}

static std::vector<double>
stack(TMatrix* X, int n)
{
  const int nrows = RowM(X[0]), ncols = ColM(X[0]);
  std::vector<double> data(static_cast<size_t>(n) * nrows * ncols);
  for (int s = 0; s < n; s++)
    for (int i = 0; i < nrows; i++)
      for (int j = 0; j < ncols; j++)
        data[static_cast<size_t>(s) * nrows * ncols + i + static_cast<size_t>(j) * nrows] = ElementM(X[s], i, j);
  return data;
}

int
Write_VAR_Parameters_Mat(TStateModel* model, char* out_tag)
{
  auto* p = static_cast<T_VAR_Parameters*>(model->theta);
  TMatrix* A0 = MakeA0_All(nullptr, p);
  TMatrix* Aplus = MakeAplus_All(nullptr, p);
  TMatrix* Zeta = MakeZeta_All(nullptr, p);
  TMatrix Q = model->sv->baseQ;
  const int n = p->nstates;

  const std::string name = std::string {out_tag} + ".mat";
  FILE* f = std::fopen(name.c_str(), "wb");
  if (!f)
    {
      std::fprintf(stderr, "Error opening mat file %s in Write_VAR_Parameters_Mat.\n", name.c_str());
      msExit(1);
    }
  char header[128];
  std::memset(header, ' ', 116);
  std::memset(header + 116, 0, 8);
  const char text[] = "MATLAB 5.0 MAT-file, written by the MS-SBVAR programs of pydyn";
  std::memcpy(header, text, sizeof(text) - 1);
  const uint16_t version[2] = {0x0100, ('M' << 8) | 'I'};
  std::memcpy(header + 124, version, 4);
  auto dims = [n](TMatrix* X) {
    std::vector<int32_t> d {RowM(X[0]), ColM(X[0])};
    if (n > 1) // a trailing dimension of 1 is not kept by MATLAB and Octave either
      d.push_back(n);
    return d;
  };
  bool ok = std::fwrite(header, 1, 128, f) == 128 && write_array(f, "A0", dims(A0), stack(A0, n))
            && write_array(f, "Aplus", dims(Aplus), stack(Aplus, n)) && write_array(f, "Zeta", dims(Zeta), stack(Zeta, n))
            && write_array(f, "Q", {RowM(Q), ColM(Q)}, stack(&Q, 1));
  ok = std::fclose(f) == 0 && ok;
  if (!ok)
    {
      std::fprintf(stderr, "Error writing %s in Write_VAR_Parameters_Mat.\n", name.c_str());
      msExit(1);
    }
  dw_FreeArray(A0);
  dw_FreeArray(Aplus);
  dw_FreeArray(Zeta);
  return 1;
}
}
