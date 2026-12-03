# Confirmation study C: pre-registered results

## dalia, belief, seed 42, primary operator BIAS

BASE 3.26 bpm; contiguous_early 5.10; contiguous_late 3.45; distributed 3.12; early_active 3.34; early_hrmatched 3.40; hr_coverage 3.10

```
  family hyp              arm        reference    mae  ref_mae  reduction_pct  better  n      p  p_adj
contrast  H2  early_hrmatched contiguous_early 3.4023   5.0996        33.2840      13 15 0.0026 0.0031
contrast  H3      hr_coverage contiguous_early 3.0977   5.0996        39.2559      14 15 0.0002 0.0005
contrast  H5  contiguous_late contiguous_early 3.4527   5.0996        32.2951      13 15 0.0003 0.0005
contrast  S1      distributed contiguous_early 3.1185   5.0996        38.8492      14 15 0.0001 0.0005
contrast  S2     early_active contiguous_early 3.3385   5.0996        34.5344      14 15 0.0003 0.0005
contrast  S3  early_hrmatched  contiguous_late 3.4023   3.4527         1.4607       6 15 0.7197 0.7197
 vs_BASE     contiguous_early             BASE 5.0996   3.2612       -56.3725       0 15 0.0001 0.0004
 vs_BASE          distributed             BASE 3.1185   3.2612         4.3770       9 15 0.4212 0.5865
 vs_BASE      contiguous_late             BASE 3.4527   3.2612        -5.8719       8 15 0.8904 0.8904
 vs_BASE      early_hrmatched             BASE 3.4023   3.2612        -4.3254       3 15 0.1514 0.4543
 vs_BASE         early_active             BASE 3.3385   3.2612        -2.3702       5 15 0.3303 0.5865
 vs_BASE  H4      hr_coverage             BASE 3.0977   3.2612         5.0130       8 15 0.4887 0.5865
```

H1 joint model: 0.042 bpm per bpm of |HR gap| [-0.011, 0.095], 0.013 bpm per min of time gap [0.004, 0.025]

## wesad, belief, seed 42, primary operator BIAS

BASE 4.29 bpm; contiguous_early 5.13; contiguous_late 6.26; distributed 5.12; early_active 4.64; early_hrmatched 5.19; hr_coverage 4.56

```
  family hyp              arm        reference    mae  ref_mae  reduction_pct  better  n      p  p_adj
contrast  H2  early_hrmatched contiguous_early 5.1851   5.1348        -0.9799       6 15 0.6949 0.8469
contrast  H3      hr_coverage contiguous_early 4.5634   5.1348        11.1270       9 15 0.4212 0.8469
contrast  H5  contiguous_late contiguous_early 6.2636   5.1348       -21.9840       5 15 0.3894 0.8469
contrast  S1      distributed contiguous_early 5.1210   5.1348         0.2688       7 15 0.8469 0.8469
contrast  S2     early_active contiguous_early 4.6363   5.1348         9.7080       2 15 0.6858 0.8469
contrast  S3  early_hrmatched  contiguous_late 5.1851   6.2636        17.2188       8 15 0.7615 0.8469
 vs_BASE     contiguous_early             BASE 5.1348   4.2937       -19.5898       4 15 0.0833 0.1808
 vs_BASE          distributed             BASE 5.1210   4.2937       -19.2683       5 15 0.2078 0.2493
 vs_BASE      contiguous_late             BASE 6.2636   4.2937       -45.8804       5 15 0.1205 0.1808
 vs_BASE      early_hrmatched             BASE 5.1851   4.2937       -20.7616       4 15 0.0256 0.1534
 vs_BASE         early_active             BASE 4.6363   4.2937        -7.9800       4 15 0.1205 0.1808
 vs_BASE  H4      hr_coverage             BASE 4.5634   4.2937        -6.2830       6 15 0.4212 0.4212
```

H1 joint model: 0.239 bpm per bpm of |HR gap| [0.015, 0.445], 0.022 bpm per min of time gap [-0.006, 0.056]

## wesad, resnet, seed 123, primary operator AFP

BASE 6.46 bpm; contiguous_early 5.30; contiguous_late 6.20; distributed 5.04; early_active 5.14; early_hrmatched 5.09; hr_coverage 5.35

```
  family hyp              arm        reference    mae  ref_mae  reduction_pct  better  n      p  p_adj
contrast  H2  early_hrmatched contiguous_early 5.0878   5.2960         3.9324       8 15 0.2787 0.4954
contrast  H3      hr_coverage contiguous_early 5.3457   5.2960        -0.9372       6 15 0.6788 0.6858
contrast  H5  contiguous_late contiguous_early 6.2012   5.2960       -17.0920       4 15 0.0479 0.2875
contrast  S1      distributed contiguous_early 5.0372   5.2960         4.8872       9 15 0.3303 0.4954
contrast  S2     early_active contiguous_early 5.1355   5.2960         3.0302       2 15 0.6858 0.6858
contrast  S3  early_hrmatched  contiguous_late 5.0878   6.2012        17.9555       9 15 0.1205 0.3616
 vs_BASE     contiguous_early             BASE 5.2960   6.4637        18.0655      11 15 0.0256 0.0452
 vs_BASE          distributed             BASE 5.0372   6.4637        22.0698      12 15 0.0054 0.0322
 vs_BASE      contiguous_late             BASE 6.2012   6.4637         4.0612      10 15 0.3028 0.3028
 vs_BASE      early_hrmatched             BASE 5.0878   6.4637        21.2875      11 15 0.0554 0.0664
 vs_BASE         early_active             BASE 5.1355   6.4637        20.5482      12 15 0.0151 0.0452
 vs_BASE  H4      hr_coverage             BASE 5.3457   6.4637        17.2976      11 15 0.0302 0.0452
```

H1 joint model: 0.208 bpm per bpm of |HR gap| [0.064, 0.439], 0.025 bpm per min of time gap [-0.000, 0.057]

## wesad, resnet, seed 1, primary operator AFP

BASE 6.10 bpm; contiguous_early 5.05; contiguous_late 6.27; distributed 5.09; early_active 4.90; early_hrmatched 4.92; hr_coverage 4.90

```
  family hyp              arm        reference    mae  ref_mae  reduction_pct  better  n      p  p_adj
contrast  H2  early_hrmatched contiguous_early 4.9150   5.0488         2.6505       8 15 0.5525 0.8287
contrast  H3      hr_coverage contiguous_early 4.8972   5.0488         3.0035       6 15 0.9341 0.9341
contrast  H5  contiguous_late contiguous_early 6.2745   5.0488       -24.2760       4 15 0.1070 0.2140
contrast  S1      distributed contiguous_early 5.0870   5.0488        -0.7559       6 15 0.9341 0.9341
contrast  S2     early_active contiguous_early 4.8970   5.0488         3.0074       4 15 0.0796 0.2140
contrast  S3  early_hrmatched  contiguous_late 4.9150   6.2745        21.6667      10 15 0.0946 0.2140
 vs_BASE     contiguous_early             BASE 5.0488   6.0972        17.1942      10 15 0.0637 0.0956
 vs_BASE          distributed             BASE 5.0870   6.0972        16.5682      11 15 0.0833 0.0999
 vs_BASE      contiguous_late             BASE 6.2745   6.0972        -2.9078       9 15 0.9780 0.9780
 vs_BASE      early_hrmatched             BASE 4.9150   6.0972        19.3890      11 15 0.0181 0.0431
 vs_BASE         early_active             BASE 4.8970   6.0972        19.6845      11 15 0.0215 0.0431
 vs_BASE  H4      hr_coverage             BASE 4.8972   6.0972        19.6812      11 15 0.0125 0.0431
```

H1 joint model: 0.244 bpm per bpm of |HR gap| [0.089, 0.408], 0.025 bpm per min of time gap [-0.001, 0.059]

## wesad, resnet, seed 42, primary operator AFP

BASE 6.27 bpm; contiguous_early 5.18; contiguous_late 6.21; distributed 5.09; early_active 5.13; early_hrmatched 5.14; hr_coverage 5.10

```
  family hyp              arm        reference    mae  ref_mae  reduction_pct  better  n      p  p_adj
contrast  H2  early_hrmatched contiguous_early 5.1439   5.1804         0.7046       9 15 0.4216 0.5995
contrast  H3      hr_coverage contiguous_early 5.1001   5.1804         1.5510       7 15 0.5995 0.5995
contrast  H5  contiguous_late contiguous_early 6.2140   5.1804       -19.9521       5 15 0.1876 0.5995
contrast  S1      distributed contiguous_early 5.0937   5.1804         1.6731       7 15 0.4543 0.5995
contrast  S2     early_active contiguous_early 5.1305   5.1804         0.9631       3 15 0.5002 0.5995
contrast  S3  early_hrmatched  contiguous_late 5.1439   6.2140        17.2208       9 15 0.3028 0.5995
 vs_BASE     contiguous_early             BASE 5.1804   6.2671        17.3402      12 15 0.0125 0.0452
 vs_BASE          distributed             BASE 5.0937   6.2671        18.7231      10 15 0.0637 0.0956
 vs_BASE      contiguous_late             BASE 6.2140   6.2671         0.8478       9 15 0.4543 0.4543
 vs_BASE      early_hrmatched             BASE 5.1439   6.2671        17.9226      10 15 0.0946 0.1135
 vs_BASE         early_active             BASE 5.1305   6.2671        18.1362      11 15 0.0151 0.0452
 vs_BASE  H4      hr_coverage             BASE 5.1001   6.2671        18.6222      11 15 0.0353 0.0707
```

H1 joint model: 0.244 bpm per bpm of |HR gap| [0.076, 0.434], 0.029 bpm per min of time gap [0.002, 0.064]

## wesad, resnet, seed-mean joint model

H1: 0.232 [0.080, 0.425] per bpm; time 0.026 [0.001, 0.060] per min

## Pre-registered decisions

- dalia / belief: H1 NOT confirmed; H2 1 of 1 seeds; H3 1 of 1 seeds; H4 0 of 1 seeds; H5 1 of 1 seeds
- wesad / belief: H1 CONFIRMED; H2 0 of 1 seeds; H3 0 of 1 seeds; H4 0 of 1 seeds; H5 0 of 1 seeds
- wesad / resnet: H1 CONFIRMED; H2 0 of 3 seeds; H3 0 of 3 seeds; H4 2 of 3 seeds; H5 0 of 3 seeds
