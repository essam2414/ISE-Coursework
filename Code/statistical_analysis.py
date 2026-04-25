import pandas as pd
import numpy as np
from scipy import stats

def cliffs_delta(lst1, lst2):
    """
    Calculates Cliff's Delta.
    lst1: Treatment (Improved Tool / Random Forest)
    lst2: Control (Baseline / Naive Bayes)
    Returns a value between -1 and 1.
    """
    m, n = 0, 0
    for x in lst1:
        for y in lst2:
            if x > y:
                m += 1
            elif x < y:
                n += 1
    return (m - n) / (len(lst1) * len(lst2))

def get_conclusion(p_value, delta, alpha=0.05):
    if p_value > alpha:
        return "No Significant Difference"
    else:
        if delta > 0:
            return "Statistically Significant Improvement"
        else:
            return "Statistically Significant Decline"

def main():
    # File paths based on the setup
    baseline_path = '../results/pytorch_NB.csv'
    solution_path = '../results/pytorch_RF.csv'
    
    try:
        df_base = pd.read_csv(baseline_path)
        df_sol = pd.read_csv(solution_path)
    except FileNotFoundError as e:
        print(f"Error loading files: {e}")
        return

    metrics = ['F1', 'Precision', 'Recall', 'AUC']
    
    # Verify that raw scores are actually present
    if not all(m in df_base.columns for m in metrics):
        print(f"Error: {baseline_path} does not contain all required metric columns.")
        print("Please ensure the baseline script saves the individual runs, not just averages.")
        return
        
    if len(df_base) < 30 or len(df_sol) < 30:
        print(f"Warning: Expected 30 runs, but found {len(df_base)} (base) and {len(df_sol)} (sol).")
        print("The script will still attempt to run, but results may be invalid.")

    # Print Report Header
    print("\n" + "=" * 125)
    print(f"{'Metric':<10} | {'Shapiro p (Base)':<18} | {'Shapiro p (Sol)':<17} | {'Test Used':<14} | {'Compare p-val':<13} | {'Cliff d':<10} | {'Conclusion'}")
    print("-" * 125)
    
    for metric in metrics:
        base_scores = df_base[metric].values
        sol_scores = df_sol[metric].values
        
        # 1. Normality Testing (Shapiro-Wilk)
        # H0: Data is normally distributed (p > 0.05)
        _, p_norm_base = stats.shapiro(base_scores)
        _, p_norm_sol = stats.shapiro(sol_scores)
        
        is_normal_base = p_norm_base > 0.05
        is_normal_sol = p_norm_sol > 0.05
        
        # 2. Statistical Comparison
        if is_normal_base and is_normal_sol:
            test_used = "Paired T-Test"
            _, p_compare = stats.ttest_rel(sol_scores, base_scores)
        else:
            test_used = "Wilcoxon"
            # Wilcoxon Signed-Rank Test handles paired non-parametric samples
            _, p_compare = stats.wilcoxon(sol_scores, base_scores)
            
        # 3. Effect Size (Cliff's Delta)
        # Using sol_scores as group 1, base_scores as group 2
        # Positive delta means Solution > Baseline
        delta = cliffs_delta(sol_scores, base_scores)
        
        # 4. Conclusion
        conclusion = get_conclusion(p_compare, delta)
        
        print(f"{metric:<10} | {p_norm_base:<18.4e} | {p_norm_sol:<17.4e} | {test_used:<14} | {p_compare:<13.4e} | {delta:<10.4f} | {conclusion}")
    
    print("=" * 125)
    print("\nKey Notes:")
    print(" - Normality (Shapiro-Wilk): p > 0.05 indicates normal distribution.")
    print(" - Comparison Test: Paired T-Test used if BOTH distributions are normal; otherwise Wilcoxon Signed-Rank Test is used.")
    print(" - Significance (Alpha): 0.05 for determining statistical significance.")
    print(" - Cliff's Delta: Measures magnitude of difference (-1 to 1). Positive means Improved Tool is better.\n")

if __name__ == "__main__":
    main()
