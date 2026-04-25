from fpdf import FPDF

class PDF(FPDF):
    def header(self):
        pass
    def footer(self):
        self.set_y(-15)
        self.set_font("helvetica", "I", 8)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")

def create_pdf(filename, title, sections):
    pdf = PDF()
    pdf.add_page()
    pdf.set_font("helvetica", "B", 16)
    pdf.cell(0, 10, title, align='C')
    pdf.ln(15)
    
    for section_title, content in sections.items():
        pdf.set_font("helvetica", "B", 12)
        pdf.cell(0, 10, section_title)
        pdf.ln(10)
        pdf.set_font("helvetica", "", 11)
        pdf.multi_cell(0, 6, content)
        pdf.ln(5)
        
    pdf.output(filename)

# 1. requirements.pdf
req_title = "Dependencies and Versions"
req_sections = {
    "System Requirements": "Python 3.8 or higher is required to run this project.",
    "Python Libraries": 
        "The following libraries must be installed:\n"
        "- pandas (Data manipulation)\n"
        "- numpy (Numerical operations)\n"
        "- scikit-learn (Machine Learning models - Naive Bayes and Random Forest)\n"
        "- nltk (Natural Language Toolkit for preprocessing and lemmatization)\n"
        "- scipy (Statistical tests - Shapiro-Wilk, Wilcoxon, T-Test)\n"
        "- matplotlib (Plot generation)\n"
        "- seaborn (High-quality data visualization)\n\n"
        "You can install all dependencies via pip:\n"
        "pip install pandas numpy scikit-learn nltk scipy matplotlib seaborn",
    "NLTK Corpora": 
        "The scripts automatically download the required NLTK datasets on the first run:\n"
        "- stopwords\n"
        "- wordnet\n"
        "- omw-1.4"
}
create_pdf("requirements.pdf", req_title, req_sections)

# 2. manual.pdf
man_title = "User Manual: Intelligent Tool Operation"
man_sections = {
    "1. Project Structure": 
        "The project is structured as follows:\n"
        "- Code/: Contains all Python scripts.\n"
        "- Code/datasets/: Must contain the input datasets (e.g., pytorch.csv, keras.csv).\n"
        "- results/: Output directory where CSV results and generated plots will be saved.",
    "2. Generating Model Predictions":
        "To generate predictions and output scores:\n"
        "1. Open a terminal and navigate to the 'Code' directory.\n"
        "2. To run the baseline model (Gaussian Naive Bayes), execute:\n"
        "   python baseline.py\n"
        "3. To run the improved solution (Random Forest with Lemmatization), execute:\n"
        "   python solution.py\n"
        "The scripts will output 30 independent runs to the 'results' folder as '{project}_NB.csv' and '{project}_RF.csv'.",
    "3. Generating Visualizations":
        "To visualize the performance differences:\n"
        "Run the plot generator from the 'Code' directory:\n"
        "   python generate_plots.py\n"
        "This will generate high-quality box plots in the 'results' folder.",
    "4. Changing the Target Dataset":
        "By default, the scripts are configured to run on 'pytorch'. To run on a different dataset (e.g., 'tensorflow'), open baseline.py and solution.py and change the 'project' variable at the top of the 'main()' function."
}
create_pdf("manual.pdf", man_title, man_sections)

# 3. replication.pdf
rep_title = "Replication Instructions"
rep_sections = {
    "Overview":
        "This document provides the exact steps required to replicate the reported results and statistical conclusions found in the final report.",
    "Step 1: Environment Setup":
        "Ensure Python is installed along with the libraries specified in requirements.pdf. "
        "Place the 5 target datasets (caffe.csv, incubator-mxnet.csv, keras.csv, pytorch.csv, tensorflow.csv) into the 'Code/datasets/' folder.",
    "Step 2: Generate Raw Run Data":
        "For each of the 5 datasets, modify the 'project' variable in both 'baseline.py' and 'solution.py' to match the dataset name. "
        "Run both scripts. This will execute the 30-run cross-validation pipeline and store the metric outputs (F1, AUC, Precision, Recall) in the 'results' directory.",
    "Step 3: Verify Statistical Significance":
        "To replicate the p-values and Cliff's Delta effect sizes, navigate to the 'Code' folder and run:\n"
        "   python statistical_analysis.py\n"
        "This will output a terminal table showing the Shapiro-Wilk normality results, the chosen significance test (Paired T-Test or Wilcoxon), and the final effect size.",
    "Step 4: Generate the Markdown Summary":
        "To compile all 5 datasets into a single statistical report, navigate to the root directory and run:\n"
        "   python create_summary.py\n"
        "This creates 'summary.md' in the root directory.",
    "Step 5: Recreate Box Plots":
        "Run the plot script from the 'Code' folder to visually confirm the median boundaries and outliers:\n"
        "   python generate_plots.py\n"
        "This will reproduce 'figure1_auc_comparison.png' and 'figure2_precision_f1_comparison.png' in the results folder."
}
create_pdf("replication.pdf", rep_title, rep_sections)
