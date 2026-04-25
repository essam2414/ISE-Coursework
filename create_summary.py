import pandas as pd
import numpy as np
from scipy import stats

def cliffs_delta(lst1, lst2):
    m, n = len(lst1), len(lst2)
    d_mat = np.zeros((m, n))
    for i in range(m):
        for j in range(n):
            if lst1[i] > lst2[j]: d_mat[i,j] = 1
            elif lst1[i] < lst2[j]: d_mat[i,j] = -1
    return np.mean(d_mat)

projects = ['pytorch', 'tensorflow', 'keras', 'incubator-mxnet', 'caffe']
metrics = ['F1', 'Precision', 'Recall', 'AUC']

md_lines = []
md_lines.append('# Statistical Comparison of Bug Classifiers Across Datasets\n\n')
md_lines.append('This document summarizes the performance of the Baseline **Gaussian Naive Bayes (NB)** versus the Improved **Random Forest (RF)** classifier across 5 open-source software datasets.\n\n')

md_lines.append('## Methodology\n')
md_lines.append('- **Runs**: 30 independent runs per dataset with 70/30 train-test splits.\n')
md_lines.append('- **Normality Test**: Shapiro-Wilk (alpha = 0.05).\n')
md_lines.append('- **Significance Testing**: Paired T-Test (if both normal) or Wilcoxon Signed-Rank Test (if non-normal).\n')
md_lines.append("- **Effect Size**: Cliff's Delta (ranges from -1 to 1; positive values indicate Random Forest superiority).\n\n")

for proj in projects:
    nb_file = f'results/{proj}_NB.csv'
    rf_file = f'results/{proj}_RF.csv'
    
    try:
        df_nb = pd.read_csv(nb_file)
        df_rf = pd.read_csv(rf_file)
    except Exception as e:
        print(f'Error reading {proj}: {e}')
        continue
    
    md_lines.append(f'## Dataset: `{proj}`\n\n')
    md_lines.append(f"| Metric | NB Mean | RF Mean | Shapiro p (NB) | Shapiro p (RF) | p-value (Test) | Cliff's Delta | Conclusion |\n")
    md_lines.append('|---|---|---|---|---|---|---|---|\n')
    
    for metric in metrics:
        nb_vals = df_nb[metric].values
        rf_vals = df_rf[metric].values
        
        nb_mean = np.mean(nb_vals)
        rf_mean = np.mean(rf_vals)
        
        # Normality
        _, p_shapiro_nb = stats.shapiro(nb_vals)
        _, p_shapiro_rf = stats.shapiro(rf_vals)
        
        # Test
        if p_shapiro_nb > 0.05 and p_shapiro_rf > 0.05:
            _, p_val = stats.ttest_rel(rf_vals, nb_vals)
            test_name = 'T-Test'
        else:
            diffs = rf_vals - nb_vals
            if np.all(diffs == 0):
                p_val = 1.0
                test_name = 'Wilcoxon (Zero diff)'
            else:
                _, p_val = stats.wilcoxon(rf_vals, nb_vals)
                test_name = 'Wilcoxon'
            
        d_val = cliffs_delta(rf_vals, nb_vals)
        
        if p_val < 0.05:
            if d_val > 0:
                sig = '🟢 Significant Improvement'
            elif d_val < 0:
                sig = '🔴 Significant Decline'
            else:
                sig = 'Significant Change'
        else:
            sig = '⚪ No Significant Difference'
            
        md_lines.append(f'| **{metric}** | {nb_mean:.4f} | {rf_mean:.4f} | {p_shapiro_nb:.4e} | {p_shapiro_rf:.4e} | {p_val:.4e} ({test_name}) | {d_val:.4f} | {sig} |\n')
    md_lines.append('\n')

with open('summary.md', 'w', encoding='utf-8') as f:
    f.writelines(md_lines)
