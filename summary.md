# Statistical Comparison of Bug Classifiers Across Datasets

This document summarizes the performance of the Baseline **Gaussian Naive Bayes (NB)** versus the Improved **Random Forest (RF)** classifier across 5 open-source software datasets.

## Methodology
- **Runs**: 30 independent runs per dataset with 70/30 train-test splits.
- **Normality Test**: Shapiro-Wilk (alpha = 0.05).
- **Significance Testing**: Paired T-Test (if both normal) or Wilcoxon Signed-Rank Test (if non-normal).
- **Effect Size**: Cliff's Delta (ranges from -1 to 1; positive values indicate Random Forest superiority).

## Dataset: `pytorch`

| Metric | NB Mean | RF Mean | Shapiro p (NB) | Shapiro p (RF) | p-value (Test) | Cliff's Delta | Conclusion |
|---|---|---|---|---|---|---|---|
| **F1** | 0.5619 | 0.5496 | 2.4855e-01 | 3.2581e-02 | 3.1840e-01 (Wilcoxon) | -0.2089 | ⚪ No Significant Difference |
| **Precision** | 0.6113 | 0.7740 | 2.4905e-01 | 2.8556e-02 | 3.2391e-06 (Wilcoxon) | 0.7489 | 🟢 Significant Improvement |
| **Recall** | 0.7559 | 0.5460 | 1.7855e-01 | 9.8985e-03 | 1.8626e-09 (Wilcoxon) | -1.0000 | 🔴 Significant Decline |
| **AUC** | 0.7559 | 0.8369 | 1.7855e-01 | 7.3381e-01 | 3.1699e-14 (T-Test) | 0.9089 | 🟢 Significant Improvement |

## Dataset: `tensorflow`

| Metric | NB Mean | RF Mean | Shapiro p (NB) | Shapiro p (RF) | p-value (Test) | Cliff's Delta | Conclusion |
|---|---|---|---|---|---|---|---|
| **F1** | 0.5386 | 0.6964 | 4.7196e-01 | 9.2505e-03 | 1.8626e-09 (Wilcoxon) | 1.0000 | 🟢 Significant Improvement |
| **Precision** | 0.6371 | 0.8249 | 8.5485e-01 | 3.5083e-01 | 1.4745e-23 (T-Test) | 1.0000 | 🟢 Significant Improvement |
| **Recall** | 0.7109 | 0.6608 | 1.2899e-01 | 2.6609e-02 | 3.7253e-09 (Wilcoxon) | -0.9644 | 🔴 Significant Decline |
| **AUC** | 0.7109 | 0.8984 | 1.2899e-01 | 4.8239e-01 | 9.1641e-30 (T-Test) | 1.0000 | 🟢 Significant Improvement |

## Dataset: `keras`

| Metric | NB Mean | RF Mean | Shapiro p (NB) | Shapiro p (RF) | p-value (Test) | Cliff's Delta | Conclusion |
|---|---|---|---|---|---|---|---|
| **F1** | 0.5419 | 0.6583 | 9.7768e-01 | 6.6044e-01 | 1.2279e-09 (T-Test) | 0.9511 | 🟢 Significant Improvement |
| **Precision** | 0.6300 | 0.8100 | 2.2123e-02 | 4.5998e-01 | 1.8626e-09 (Wilcoxon) | 1.0000 | 🟢 Significant Improvement |
| **Recall** | 0.6938 | 0.6321 | 9.8184e-01 | 2.3224e-01 | 2.0382e-07 (T-Test) | -0.7822 | 🔴 Significant Decline |
| **AUC** | 0.6938 | 0.8918 | 9.8184e-01 | 7.2890e-01 | 2.8368e-27 (T-Test) | 1.0000 | 🟢 Significant Improvement |

## Dataset: `incubator-mxnet`

| Metric | NB Mean | RF Mean | Shapiro p (NB) | Shapiro p (RF) | p-value (Test) | Cliff's Delta | Conclusion |
|---|---|---|---|---|---|---|---|
| **F1** | 0.5176 | 0.5615 | 7.1866e-01 | 2.7822e-01 | 7.5487e-03 (T-Test) | 0.4344 | 🟢 Significant Improvement |
| **Precision** | 0.6010 | 0.7646 | 4.7127e-01 | 3.2835e-02 | 3.0495e-05 (Wilcoxon) | 0.5978 | 🟢 Significant Improvement |
| **Recall** | 0.7377 | 0.5520 | 7.7986e-01 | 1.8079e-01 | 1.0853e-17 (T-Test) | -1.0000 | 🔴 Significant Decline |
| **AUC** | 0.7377 | 0.9019 | 7.7986e-01 | 3.0981e-01 | 1.1508e-20 (T-Test) | 1.0000 | 🟢 Significant Improvement |

## Dataset: `caffe`

| Metric | NB Mean | RF Mean | Shapiro p (NB) | Shapiro p (RF) | p-value (Test) | Cliff's Delta | Conclusion |
|---|---|---|---|---|---|---|---|
| **F1** | 0.4669 | 0.4727 | 2.0928e-01 | 1.9133e-08 | 4.7711e-01 (Wilcoxon) | 0.2956 | ⚪ No Significant Difference |
| **Precision** | 0.5690 | 0.4601 | 4.8758e-01 | 5.1415e-11 | 3.7905e-06 (Wilcoxon) | -0.9333 | 🔴 Significant Decline |
| **Recall** | 0.6656 | 0.5015 | 3.1288e-01 | 7.7664e-12 | 1.8626e-09 (Wilcoxon) | -1.0000 | 🔴 Significant Decline |
| **AUC** | 0.6656 | 0.8242 | 3.1288e-01 | 6.8180e-01 | 2.7143e-13 (T-Test) | 0.9622 | 🟢 Significant Improvement |

