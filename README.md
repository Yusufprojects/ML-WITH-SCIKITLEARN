# Data Science & Machine Learning Portfolio

This project focuses on building and evaluating machine learning classification models using the Iris dataset with Python and Scikit-learn.

The main objective is to classify iris flowers into three different species based on their physical measurements.

## Dataset

The Iris dataset contains 150 samples and 4 features:

- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

Target classes:
- Setosa
- Versicolor
- Virginica

## Technologies & Libraries

- Python
- NumPy
- Matplotlib
- Scikit-learn

## Machine Learning Techniques

- Train-Test Split
- Logistic Regression
- StandardScaler
- K-Nearest Neighbors (KNN)
- Gaussian Naive Bayes
- Decision Trees
- Random Forest
- AdaBoost
- Pipeline
- Cross Validation
- GridSearchCV

## Model Evaluation

The project includes the following evaluation techniques:

- Accuracy
- Confusion Matrix
- Precision
- Recall
- F1-Score
- ROC Curve
- ROC-AUC Score
- Binary Classification Evaluation
- Multiclass Classification Evaluation
- One-vs-Rest (OvR)

## Multiclass ROC-AUC

A multiclass ROC-AUC analysis was performed using the One-vs-Rest (OvR) approach.

The project includes:
- Probability predictions using `predict_proba()`
- Target transformation using `label_binarize()`
- ROC curve calculation for each class
- Multiclass ROC curve visualization using Matplotlib

## Results

Logistic Regression evaluation on a stratified 80/20 train-test split:

| Metric | Result |
|---|---:|
| Accuracy | 96.67% |
| Macro ROC-AUC (OvR) | 1.00 |

These results represent one train-test split and do not guarantee the same performance on unseen datasets.

## Learning Objectives

- Understand machine learning classification workflows.
- Learn how to train and evaluate classification models.
- Understand model performance metrics.
- Apply ROC-AUC analysis to multiclass problems.
- Improve practical Python and Scikit-learn skills.

## Project Status

**In Progress**

This project is part of my ongoing Data Science and Machine Learning learning journey.


