/* Batch wrapper for the official CEC2010 constrained test suite (fcnsuite.c).
 * Evaluates n decision vectors for one function in a single call.
 * Compile: see the build procedure in README.md  (-DWINDOWS exports symbols through DLLIMPORT)
 */
#include "fcnsuite.c"

typedef void (*cec10_fn)(double *, double *, double *, double *, int, int, int, int);

/* number of inequality / equality constraints, taken from fcnsuite_func.m */
static const int CEC10_NG[18] = {2, 2, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 3, 3, 3, 2, 2, 1};
static const int CEC10_NH[18] = {0, 1, 1, 4, 2, 2, 0, 0, 1, 1, 1, 1, 0, 0, 0, 2, 1, 1};
static const cec10_fn CEC10_FN[18] = {C01, C02, C03, C04, C05, C06, C07, C08, C09, C10,
                                      C11, C12, C13, C14, C15, C16, C17, C18};

DLLIMPORT void
cec10_counts(int func, int *ng, int *nh)
{
  *ng = CEC10_NG[func - 1];
  *nh = CEC10_NH[func - 1];
}

DLLIMPORT void
cec10_eval(int func, int n, int nx, const double *X, double *F, double *G, double *H)
{
  int i, ng = CEC10_NG[func - 1], nh = CEC10_NH[func - 1];
  cec10_fn fn = CEC10_FN[func - 1];
  for (i = 0; i < n; i++)
    {
      fn ((double *)(X + (size_t)i * nx), &F[i], G + (size_t)i * ng, H + (size_t)i * nh, nx, 1, ng, nh);
    }
}
