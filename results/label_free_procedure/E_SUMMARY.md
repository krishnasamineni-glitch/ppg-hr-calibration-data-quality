# Study E: label-shift-aware personalization, pre-registered results

## resnet / dalia, seeds 1,42,123

Mean MAE (bpm) on the scoring region: BASE 5.96; early 6.89; late 4.24; oracle_matched 4.20; pred_matched 4.20; early_rw 5.58; early_gapgate 5.96; P_pm_gapgate 4.32; early_valgate 7.10; pm_valgate 4.41

E-H1 gap estimate: r = 0.727 [0.566, 0.937], mean absolute estimation error 9.31 bpm

```
test            arm reference    mae  ref_mae  reduction_pct  better  n      p  p_adj  supported
E-H2   P_pm_gapgate     early 4.3187   6.8877        37.2985      14 15 0.0012 0.0019       True
  S1   pred_matched     early 4.1951   6.8877        39.0927      15 15 0.0001 0.0002       True
  S2       early_rw     early 5.5818   6.8877        18.9604      11 15 0.0302 0.0377       True
  S3   P_pm_gapgate      late 4.3187   4.2443        -1.7537      10 15 0.9780 0.9780      False
  S4 oracle_matched     early 4.2044   6.8877        38.9571      15 15 0.0001 0.0002       True
```

```
test           arm   mae  base_mae   diff  ci_lo  ci_hi  worse_than_base  p_vs_base  noninferior  superior
E-H3  P_pm_gapgate 4.319     5.964 -1.645 -3.242 -0.408                3      0.026         True      True
E-H4 early_gapgate 5.964     5.964  0.000  0.000  0.000                0      1.000         True     False
  S5    pm_valgate 4.408     5.964 -1.556 -2.973 -0.422                2      0.009         True      True
  S6 early_valgate 7.096     5.964  1.132 -0.215  2.378               11      0.095        False     False
  S7  pred_matched 4.195     5.964 -1.769 -3.312 -0.580                3      0.012         True      True
  S8         early 6.888     5.964  0.924 -0.804  2.322               11      0.208        False     False
```

Recovery of the early-to-oracle gain by P: 95.7 %; gate rates: P_pm_gapgate 0.07, early_gapgate 1.00, early_rw 0.80, early_valgate 0.11, pm_valgate 0.40

Per-seed means:
```
arm    BASE  early   late  oracle_matched  pred_matched  early_rw  early_gapgate  P_pm_gapgate  early_valgate  pm_valgate
seed                                                                                                                     
1     5.971  7.100  4.482           4.275         4.170     5.495          5.971         4.308          7.549       4.824
42    6.162  6.998  4.087           4.317         4.318     5.702          6.162         4.465          7.163       4.301
123   5.759  6.565  4.164           4.021         4.098     5.548          5.759         4.183          6.575       4.098
```

## resnet / wesad, seeds 1,42,123

Mean MAE (bpm) on the scoring region: BASE 5.62; early 4.57; late 5.73; oracle_matched 4.29; pred_matched 4.64; early_rw 4.69; early_gapgate 4.89; P_pm_gapgate 4.76; early_valgate 4.79; pm_valgate 5.06

E-H1 gap estimate: r = 0.550 [0.236, 0.821], mean absolute estimation error 7.78 bpm

```
test            arm reference    mae  ref_mae  reduction_pct  better  n      p  p_adj  supported
E-H2   P_pm_gapgate     early 4.7648   4.5736        -4.1800       3 15 0.0637 0.1593      False
  S1   pred_matched     early 4.6413   4.5736        -1.4804       6 15 0.4543 0.4543      False
  S2       early_rw     early 4.6868   4.5736        -2.4739       6 15 0.1354 0.2256      False
  S3   P_pm_gapgate      late 4.7648   5.7257        16.7825       8 15 0.4212 0.4543      False
  S4 oracle_matched     early 4.2886   4.5736         6.2321      11 15 0.0353 0.1593      False
```

```
test           arm   mae  base_mae   diff  ci_lo  ci_hi  worse_than_base  p_vs_base  noninferior  superior
E-H3  P_pm_gapgate 4.765     5.618 -0.853 -1.823 -0.094                5      0.074         True      True
E-H4 early_gapgate 4.886     5.618 -0.732 -1.778 -0.066                2      0.050         True      True
  S5    pm_valgate 5.059     5.618 -0.559 -1.023 -0.105                4      0.041         True      True
  S6 early_valgate 4.795     5.618 -0.823 -1.559 -0.252                4      0.015         True      True
  S7  pred_matched 4.641     5.618 -0.976 -2.009 -0.175                5      0.048         True      True
  S8         early 4.574     5.618 -1.044 -2.058 -0.281                4      0.012         True      True
```

Recovery of the early-to-oracle gain by P: -67.1 %; gate rates: P_pm_gapgate 0.11, early_gapgate 0.51, early_rw 0.07, early_valgate 0.16, pm_valgate 0.22

Per-seed means:
```
arm    BASE  early   late  oracle_matched  pred_matched  early_rw  early_gapgate  P_pm_gapgate  early_valgate  pm_valgate
seed                                                                                                                     
1     5.407  4.466  5.808           4.047         4.518     4.613          4.787         4.773          4.589       4.521
42    5.623  4.553  5.686           4.221         4.522     4.650          4.848         4.578          4.557       5.105
123   5.823  4.702  5.683           4.598         4.884     4.797          5.022         4.943          5.238       5.551
```

## belief / dalia, seeds 42

Mean MAE (bpm) on the scoring region: BASE 3.25; early 5.08; late 3.53; oracle_matched 3.14; pred_matched 3.28; early_rw 3.39; early_gapgate 3.25; P_pm_gapgate 3.28; early_valgate 4.32; pm_valgate 3.27

E-H1 gap estimate: r = 0.772 [0.627, 0.961], mean absolute estimation error 8.69 bpm

```
test            arm reference    mae  ref_mae  reduction_pct  better  n      p  p_adj  supported
E-H2   P_pm_gapgate     early 3.2750   5.0751        35.4683      15 15 0.0001 0.0001       True
  S1   pred_matched     early 3.2750   5.0751        35.4683      15 15 0.0001 0.0001       True
  S2       early_rw     early 3.3943   5.0751        33.1182      14 15 0.0004 0.0005       True
  S3   P_pm_gapgate      late 3.2750   3.5318         7.2694      11 15 0.1688 0.1688      False
  S4 oracle_matched     early 3.1436   5.0751        38.0589      15 15 0.0001 0.0001       True
```

```
test           arm   mae  base_mae  diff  ci_lo  ci_hi  worse_than_base  p_vs_base  noninferior  superior
E-H3  P_pm_gapgate 3.275     3.253 0.022 -0.222  0.287                5      0.762         True     False
E-H4 early_gapgate 3.253     3.253 0.000  0.000  0.000                0      1.000         True     False
  S5    pm_valgate 3.271     3.253 0.019 -0.204  0.290                2      0.575         True     False
  S6 early_valgate 4.315     3.253 1.063  0.509  1.722               11      0.003        False     False
  S7  pred_matched 3.275     3.253 0.022 -0.224  0.308                5      0.762         True     False
  S8         early 5.075     3.253 1.823  1.032  2.873               15      0.000        False     False
```

Recovery of the early-to-oracle gain by P: 93.2 %; gate rates: P_pm_gapgate 0.00, early_gapgate 1.00, early_rw 0.93, early_valgate 0.27, pm_valgate 0.47

Per-seed means:
```
arm    BASE  early   late  oracle_matched  pred_matched  early_rw  early_gapgate  P_pm_gapgate  early_valgate  pm_valgate
seed                                                                                                                     
42    3.253  5.075  3.532           3.144         3.275     3.394          3.253         3.275          4.315       3.271
```

## belief / wesad, seeds 42

Mean MAE (bpm) on the scoring region: BASE 3.94; early 4.86; late 5.73; oracle_matched 3.89; pred_matched 4.49; early_rw 4.63; early_gapgate 3.90; P_pm_gapgate 4.53; early_valgate 4.45; pm_valgate 3.91

E-H1 gap estimate: r = 0.499 [0.101, 0.915], mean absolute estimation error 8.47 bpm

```
test            arm reference    mae  ref_mae  reduction_pct  better  n      p  p_adj  supported
E-H2   P_pm_gapgate     early 4.5300   4.8607         6.8030      10 15 0.1688 0.2814      False
  S1   pred_matched     early 4.4948   4.8607         7.5286      10 15 0.1070 0.2675      False
  S2       early_rw     early 4.6309   4.8607         4.7280       8 15 0.5245 0.5245      False
  S3   P_pm_gapgate      late 4.5300   5.7283        20.9190       9 15 0.4543 0.5245      False
  S4 oracle_matched     early 3.8923   4.8607        19.9228      11 15 0.0413 0.2063      False
```

```
test           arm   mae  base_mae   diff  ci_lo  ci_hi  worse_than_base  p_vs_base  noninferior  superior
E-H3  P_pm_gapgate 4.530     3.937  0.593 -0.111  1.739                8      0.173        False     False
E-H4 early_gapgate 3.900     3.937 -0.037 -0.139  0.061                3      0.753         True     False
  S5    pm_valgate 3.913     3.937 -0.024 -0.124  0.086                2      0.612         True     False
  S6 early_valgate 4.447     3.937  0.510  0.087  1.042                6      0.043        False     False
  S7  pred_matched 4.495     3.937  0.558 -0.170  1.678                8      0.359        False     False
  S8         early 4.861     3.937  0.924  0.175  1.974               11      0.048        False     False
```

Recovery of the early-to-oracle gain by P: 34.1 %; gate rates: P_pm_gapgate 0.13, early_gapgate 0.60, early_rw 0.07, early_valgate 0.53, pm_valgate 0.53

Per-seed means:
```
arm    BASE  early   late  oracle_matched  pred_matched  early_rw  early_gapgate  P_pm_gapgate  early_valgate  pm_valgate
seed                                                                                                                     
42    3.937  4.861  5.728           3.892         4.495     4.631            3.9          4.53          4.447       3.913
```

## Pre-registered decisions

- resnet / dalia: E-H1 SUPPORTED; E-H2 SUPPORTED; E-H3 SUPPORTED; E-H4 SUPPORTED
- resnet / wesad: E-H1 NOT supported; E-H2 NOT supported; E-H3 SUPPORTED; E-H4 SUPPORTED
- belief / dalia: E-H1 SUPPORTED; E-H2 SUPPORTED; E-H3 SUPPORTED; E-H4 SUPPORTED
- belief / wesad: E-H1 NOT supported; E-H2 NOT supported; E-H3 NOT supported; E-H4 SUPPORTED
