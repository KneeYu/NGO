// Batch wrapper for the official CEC2017 bound-constrained suite (cec17_test_func.cpp).
// NOTES
//  1) cec17_test_func reads "input_data/*.txt" relative to the current working directory,
//     so the process must chdir() to the folder that contains "input_data" before the first call.
//  2) The official file only *declares* its globals (they are defined in main.cpp), so the
//     definitions are given here, exactly as in the official main.cpp.
//  3) the build procedure in README.md compiles a patched copy (cec17_test_func_patched.cpp) in which the
//     scanf format "%Lf" is replaced by "%lf": the data arrays are double*, and "%Lf" is only
//     harmless on the legacy MSVC runtime; on C99-conforming runtimes it writes long doubles.
#include <cstddef>
double *OShift = NULL, *M = NULL, *y = NULL, *z = NULL, *x_bound = NULL;
int ini_flag = 0, n_flag = 0, func_flag = 0, *SS = NULL;

#include "cec17_test_func_patched.cpp"

extern "C" __declspec(dllexport) void
cec17_batch(int func, int nx, int n, const double *X, double *F)
{
  cec17_test_func ((double *)X, F, nx, n, func);
}
