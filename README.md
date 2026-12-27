# JINGO and FGES-JINGO

Implementation for Northern Goshawk Optimization with Dynamic Search Feedback for Engineering Applications.

## Running one instance

Use 64-bit CPython 3.10 on Windows. From the extracted folder run

    python -m pip install -r requirements.txt
    python main.py cec2006 1
    python main.py cec2010_10 9
    python main.py cec2010_30 10
    python main.py cec2017 5
    python main.py cec2020 17

Use --run 0 through --run 24 for the 25 seed indices. The default is 0.
The optional --budget argument changes the evaluation limit for a quick test.
Omit it to use the published budgets. Each execution prints one JSON record
containing the seed, number of evaluations, objective, violation, feasibility
and decision vector. Use separate processes for concurrent CEC2017 runs.

## Files and instances

- main.py implements JINGO for CEC2017 and FGES-JINGO for the constrained suites.
  This file includes the local optimization routines and the parameter values.
- benchmarks.py provides the evaluation interface, variable bounds and CEC2006
  definitions. Strict feasibility uses an equality tolerance of 1e-4.
- cec2017/input_data contains the 30-dimensional rotation, translation and
  permutation data read by the 29 selected functions.
- native contains the C and C++ benchmark definitions and batch interfaces.
  CEC2010 and CEC2020 store their numerical constants in the evaluator sources.

| Suite | Function numbers | Dimensions | Population | Evaluations |
|---|---|---|---|---|
| cec2006 | 1 to 24 | Per problem | 100 | 500000 |
| cec2010_10 | 1 to 18 | 10 | 60 | 200000 |
| cec2010_30 | 1 to 18 | 30 | 100 | 600000 |
| cec2017 | 1 and 3 to 30 | 30 | 100 | 300000 |
| cec2020 | 4, 8, 9, 10, 12, 13, 15, 16, 17, 18, 21, 22, 23, 24, 27, 28, 29, 32, 33 | Per problem | 60 | 200000 |

## Native evaluators

This source distribution requires a build before running CEC2010, CEC2017 or CEC2020.
CEC2006 runs in NumPy. To compile the remaining evaluators, use Windows x64,
ziglang 0.17.1 and Eigen 3.4.0. Set EIGEN_ROOT to the directory containing
the Eigen folder. From the package root in PowerShell run

    python -m pip install ziglang==0.17.1
    New-Item -ItemType Directory -Force build
    python -m ziglang cc -O2 -shared -DWINDOWS -o build/cec2010.dll native/cec2010_batch.c
    python -m ziglang c++ -O2 -std=c++14 -w -shared -o build/cec2017.dll native/cec2017_batch.cpp
    python -m ziglang c++ -O2 -std=c++14 -w -shared -o build/cec2020.dll "-I$env:EIGEN_ROOT" native/cec2020_batch.cpp

## Benchmark provenance

The CEC2006 definitions use the P. N. Suganthan collection and Liang et al.
CEC2010 uses R. Mallipeddi's fcnsuite.c. CEC2017 uses N. H. Awad et al.'s
CEC17 code with the matching 30D files from dmolina/cec2017real. CEC2020
uses V. Stanovov's CEC-2020-RWC-C implementation. Original attribution is
preserved in the source files. The wrappers document the CEC2017 input
format correction and the CEC2020 complex absolute-value portability change.
Third-party benchmark materials remain subject to their original terms.
