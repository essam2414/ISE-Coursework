# Intelligent Tool for Bug Report Classification

This repository contains the codebase and experimental results for a University Coursework project in Automated Software Engineering. 

## Project Overview

The primary aim of this project is to build and evaluate an "Intelligent Tool" capable of automatically classifying software bug reports. Specifically, the tool attempts to predict whether a GitHub bug report is "performance-related" (a critical, but minority class of bugs) or not, based solely on the natural language text within the bug's Title and Body.

To demonstrate the effectiveness of the proposed tool, the project compares two different Machine Learning pipelines across 5 distinct open-source datasets (`pytorch`, `tensorflow`, `keras`, `incubator-mxnet`, and `caffe`):

1. **The Baseline Model**: A standard **Gaussian Naive Bayes** classifier using basic TF-IDF vectorization and simple string cleaning.
2. **The Improved Solution**: A **Random Forest** classifier utilizing advanced Natural Language Processing (NLTK WordNet Lemmatization), expanded TF-IDF features, and specialized class-weighting (`balanced_subsample`) to handle the extreme class imbalance inherent in real-world bug tracking data.

## Project Aims
- **Robust Feature Extraction**: Prove that advanced NLP techniques (Lemmatization) yield better semantic understanding than basic string stripping.
- **Handling Imbalanced Data**: Demonstrate that Random Forest with balanced sub-sampling can significantly improve the identification of the minority "performance bug" class compared to standard Naive Bayes.
- **Statistical Rigor**: Validate the improvements using rigorous statistical methods (Shapiro-Wilk for normality, Paired T-Tests, Wilcoxon Signed-Rank Tests, and Cliff's Delta for effect size) over 30 independent cross-validation runs to ensure the results are scientifically sound and not due to random chance.

## Repository Structure

- `Code/`: Contains all the Python scripts (`baseline.py`, `solution.py`, `statistical_analysis.py`, `generate_plots.py`) required to run the pipeline.
- `Code/datasets/`: The location where the raw CSV datasets must be placed before running the scripts.
- `results/`: The output directory where the raw 30-run CSV logs and generated high-resolution Box Plots are saved.
- `requirements.pdf`: A list of system requirements and Python libraries needed to execute the code.
- `manual.pdf`: A user manual detailing how to operate the scripts and generate predictions.
- `replication.pdf`: A step-by-step guide for academic peers to completely replicate the experimental findings, statistical tables, and graphs reported in the coursework.
- `summary.md`: A fully generated statistical report summarizing the performance of the Baseline vs. Solution across all datasets.

## Getting Started

Please refer to **`manual.pdf`** for instructions on how to set up the environment and run the classification tools, and **`replication.pdf`** if you wish to verify the experimental conclusions.
