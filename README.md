# CCP: Multi-Model Ensemble for Noisy Data Classification

Complex Computing Problem (5 marks).

## Course mapping

- CLO 2: Develop a reasonable size project using a suitable machine learning technique.
- GA-5, knowledge level C5.
- Complex problem solving: range of conflicting requirements, depth of analysis required, depth of knowledge required.

## Learning objective

To handle real-world noisy data by designing, training, and comparing multiple machine learning models, and applying ensemble learning techniques to improve accuracy.

## The task

A noisy real-world dataset is provided. It contains missing values, outliers, and irrelevant features. The work is to design a machine learning pipeline that does the following:

1. **Data preprocessing**
   - Handle missing and noisy data, through imputation, smoothing, or removal.
   - Normalise or standardise features.
   - Perform feature selection if needed.

2. **Model development**
   - Train three supervised learning models: Decision Tree, Naive Bayes, and Support Vector Machine.
   - Evaluate their performance using cross-validation.

3. **Model optimisation and ensemble**
   - Apply Bagging or Boosting to improve classification performance.
   - Justify why ensemble learning performs better or worse on noisy data.

4. **Performance analysis**
   - Report accuracy, precision, recall, and F1-score for each model and the ensemble.
   - Plot the confusion matrix.
   - Briefly explain the impact of overfitting and how pruning or regularisation mitigated it.

## Dataset

Bank Marketing dataset, downloaded in `main.ipynb` with kagglehub from `adityamhaske/bank-marketing-dataset`.

The dataset files are also in this repo under `bank-marketing-dataset/versions/3/`:

- `bank.csv`
- `bank-full.csv`

## Files

- `main.ipynb`: the working notebook. Download and data cleaning are started here.
- `bank-marketing-dataset/`: the downloaded dataset files.
- `README.md`: this file.

## Deliverables

- A Jupyter Notebook (`.ipynb`) with code, visualisations, and comments explaining each step.
- A short report (1-2 pages) summarising data preprocessing decisions, model comparison and justification, observations, and conclusion.

## Status

In progress. No results are recorded here yet.
