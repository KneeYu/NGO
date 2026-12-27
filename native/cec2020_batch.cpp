// Batch wrapper for the official CEC2020 real-world constrained suite in C++
// (V. Stanovov, CEC-2020-RWC-C; requires Eigen).
// NOTE: the build procedure in README.md compiles a patched copy in which the GCC-only extension
//       fabs(complex<double>) inside fminbnd_m (used by RC11 only) is replaced by abs().
#include "cec2020rwc_patched.cpp"

extern "C" __declspec(dllexport) void
rwc_counts (int func, int *D, int *ng, int *nh)
{
  *D = (int)global_D[func - 1];
  *ng = (int)global_gn[func - 1];
  *nh = (int)global_hn[func - 1];
}

extern "C" __declspec(dllexport) void
rwc_bounds (int func, double *lo, double *up)
{
  get_bounds (func, lo, up);
}

extern "C" __declspec(dllexport) void
rwc_batch (int func, int n, const double *X, double *F, double *G, double *H)
{
  int i, D = (int)global_D[func - 1], ng = (int)global_gn[func - 1], nh = (int)global_hn[func - 1];
  for (i = 0; i < n; i++)
    {
      cec20_func ((double *)(X + (size_t)i * D), func, &F[i], G + (size_t)i * ng, H + (size_t)i * nh);
    }
}
