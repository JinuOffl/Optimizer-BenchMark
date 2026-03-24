# Optimizer Comparison Report

## Overview

Compares L-BFGS and Newton-CG (second-order) against SGD, SGD+Momentum, RMSProp, Adam (first-order) across five tasks.

## Per-Task Results

### Linear Regression (MSE)

Optimizer                Final Loss   Iterations     Time(ms)  Converged
------------------------------------------------------------------------
SGD                        0.002239          300          7.7      False
SGD+Momentum               0.002239          257         11.4       True
RMSProp                    0.002599          300         10.2      False
Adam                       0.002239          271          9.0       True
L-BFGS                     0.002239           11          0.9       True
Newton-CG                  0.002239           16          1.3       True

### Ridge Regression (MSE + L2)

Optimizer                Final Loss   Iterations     Time(ms)  Converged
------------------------------------------------------------------------
SGD                        0.005972          300         92.4      False
SGD+Momentum               0.005972          261         68.0       True
RMSProp                    0.007264          300         82.0      False
Adam                       0.005972          278         78.5       True
L-BFGS                     0.005972           16          8.9       True
Newton-CG                  0.005972           12         14.0       True

### Logistic Regression (BCE)

Optimizer                Final Loss   Iterations     Time(ms)  Converged
------------------------------------------------------------------------
SGD                        0.414436          300         22.5      False
SGD+Momentum               0.405808          300         25.6      False
RMSProp                    0.405888          300         24.9      False
Adam                       0.405811          300         24.8      False
L-BFGS                     0.405808           18          4.6       True
Newton-CG                  0.405808           15          5.0       True

### MLP Regression (2-layer, non-convex)

Optimizer                Final Loss   Iterations     Time(ms)  Converged
------------------------------------------------------------------------
SGD                        0.004181          300         38.6      False
SGD+Momentum               0.001843          300         38.7      False
RMSProp                    0.004119          300         39.6      False
Adam                       0.001663          300         45.5      False
L-BFGS                     0.000652          300        101.1      False
Newton-CG                  0.000246          300        927.6      False

### Rosenbrock (non-convex stress-test)

Optimizer                Final Loss   Iterations     Time(ms)  Converged
------------------------------------------------------------------------
SGD                             NaN          300         14.1      False
SGD+Momentum                    NaN          300          8.7      False
RMSProp                    6.021117          300          7.8      False
Adam                      13.393801          300         10.5      False
L-BFGS                     0.000000           47          5.3       True
Newton-CG                  0.000000           75         12.2       True

## Key Findings

- Best final loss: Newton-CG
- Fewest iterations: L-BFGS
- Fastest wall-clock: L-BFGS
