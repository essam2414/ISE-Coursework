import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def main():
    # Set aesthetics for publication quality
    sns.set_theme(style="whitegrid")
    
    # Try to use Arial, fallback to sans-serif
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
    
    # Define color scheme
    palette = {"Baseline (NB)": "#87CEFA", "Solution (RF)": "#2ECC71"} # Light Blue, Emerald Green
    
    projects = ['pytorch', 'tensorflow', 'keras', 'incubator-mxnet', 'caffe']
    metrics = ['AUC', 'Precision', 'F1']
    
    # Gather and format the data
    data_rows = []
    for proj in projects:
        nb_path = f'../results/{proj}_NB.csv'
        rf_path = f'../results/{proj}_RF.csv'
        
        if not os.path.exists(nb_path) or not os.path.exists(rf_path):
            print(f"Warning: Missing data files for {proj}. Skipping.")
            continue
            
        df_nb = pd.read_csv(nb_path)
        df_rf = pd.read_csv(rf_path)
        
        for metric in metrics:
            if metric in df_nb.columns and metric in df_rf.columns:
                for val in df_nb[metric]:
                    data_rows.append({"Project": proj, "Metric": metric, "Model": "Baseline (NB)", "Score": val})
                for val in df_rf[metric]:
                    data_rows.append({"Project": proj, "Metric": metric, "Model": "Solution (RF)", "Score": val})
    
    df_all = pd.DataFrame(data_rows)
    
    if df_all.empty:
        print("Error: No data available to plot.")
        return
        
    print("Generating Figure 1: AUC Comparison...")
    
    # --- Figure 1: AUC Comparison (1 row, 5 cols) ---
    df_auc = df_all[df_all["Metric"] == "AUC"]
    fig1, axes1 = plt.subplots(1, 5, figsize=(20, 5), sharey=True)
    fig1.suptitle("AUC Score Comparison Across Projects", fontsize=18, fontweight='bold', y=1.05)
    
    for i, proj in enumerate(projects):
        ax = axes1[i]
        df_proj = df_auc[df_auc["Project"] == proj]
        if df_proj.empty: 
            ax.set_visible(False)
            continue
            
        sns.boxplot(data=df_proj, x="Model", y="Score", palette=palette, ax=ax, width=0.5)
        ax.set_title(proj.capitalize(), fontsize=14, fontweight='bold')
        ax.set_xlabel("")
        ax.tick_params(axis='x', labelsize=11)
        
        if i == 0:
            ax.set_ylabel("AUC Score", fontsize=14, fontweight='bold')
        else:
            ax.set_ylabel("")
            
    plt.tight_layout()
    fig1_path = "../results/figure1_auc_comparison.png"
    plt.savefig(fig1_path, dpi=300, bbox_inches="tight")
    print(f"Saved: {fig1_path}")
    plt.close(fig1)
    
    # --- Figure 2: Precision and F1-Score (1 row, 5 cols) ---
    print("Generating Figure 2: Precision and F1-Score Comparison...")
    df_f1_prec = df_all[df_all["Metric"].isin(["Precision", "F1"])]
    fig2, axes2 = plt.subplots(1, 5, figsize=(24, 6), sharey=True)
    fig2.suptitle("Precision and F1-Score Comparison Across Projects", fontsize=18, fontweight='bold', y=1.05)
    
    for i, proj in enumerate(projects):
        ax = axes2[i]
        df_proj = df_f1_prec[df_f1_prec["Project"] == proj]
        if df_proj.empty: 
            ax.set_visible(False)
            continue
            
        sns.boxplot(data=df_proj, x="Metric", y="Score", hue="Model", palette=palette, ax=ax)
        ax.set_title(proj.capitalize(), fontsize=14, fontweight='bold')
        ax.set_xlabel("")
        ax.tick_params(axis='x', labelsize=12)
        
        if i == 0:
            ax.set_ylabel("Score", fontsize=14, fontweight='bold')
        else:
            ax.set_ylabel("")
            
        # Only show legend on the last plot to avoid clutter
        if i == 4:
            ax.legend(title="Model", title_fontsize='13', fontsize='12', bbox_to_anchor=(1.05, 1), loc='upper left')
        else:
            legend = ax.get_legend()
            if legend:
                legend.remove()
                
    plt.tight_layout()
    fig2_path = "../results/figure2_precision_f1_comparison.png"
    plt.savefig(fig2_path, dpi=300, bbox_inches="tight")
    print(f"Saved: {fig2_path}")
    plt.close(fig2)

if __name__ == "__main__":
    main()
