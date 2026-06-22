# Edutech Solution Data Science Internship - Task 9

## Task

Task 9 ka topic hai **Support Vector Machine (SVM)**. PDF ke according Iris Dataset par ye steps complete karne the:

- Linear aur RBF kernels implement/compare karna
- Hyperplane aur margins ka concept samajhna
- Confusion matrix se evaluation karna
- SVM model submit karna
- Kernel comparison report submit karna

## Dataset

Dataset file:

```text
data/iris.csv
```

Target column:

```text
species
```

Classes:

- setosa
- versicolor
- virginica

## Files

```text
README.md
svm_iris.py
requirements.txt
data/iris.csv
outputs/svm_model_summary.json
outputs/kernel_comparison_report.csv
outputs/kernel_comparison_report.txt
outputs/svm_predictions_report.csv
outputs/confusion_matrix_linear.csv
outputs/confusion_matrix_rbf.csv
outputs/task9_svm_report.txt
```

## How I Completed The Task

### 1. Loaded Dataset

```python
df = pd.read_csv("data/iris.csv")
```

### 2. Encoded Target Classes

SVM needs numeric target values internally, so species were encoded:

```text
setosa = 0
versicolor = 1
virginica = 2
```

### 3. Selected Features And Target

Features:

```text
sepal_length
sepal_width
petal_length
petal_width
```

Target:

```text
species
```

### 4. Checked Missing Values

```python
df.isnull().sum()
```

The dataset has no missing values.

### 5. Split Data Into Train And Test Sets

The dataset was split into:

- 80% training data
- 20% testing data

### 6. Scaled Features

SVM is distance/margin based, so feature scaling is important.

The script standardizes features using training mean and standard deviation.

### 7. Built Linear Kernel SVM

Linear SVM tries to separate classes using straight hyperplanes.

For multi-class Iris classification, one-vs-rest classification is used.

### 8. Built RBF Kernel SVM

RBF kernel helps create non-linear decision boundaries.

It compares samples using radial basis similarity:

```text
K(x, y) = exp(-gamma * ||x - y||^2)
```

### 9. Compared Kernels

Kernel comparison output:

```text
outputs/kernel_comparison_report.csv
outputs/kernel_comparison_report.txt
```

Metrics include:

- accuracy
- macro precision
- macro recall
- macro F1-score

### 10. Evaluated With Confusion Matrix

Confusion matrix outputs:

```text
outputs/confusion_matrix_linear.csv
outputs/confusion_matrix_rbf.csv
```

These show class-wise correct and incorrect predictions.

## Key Analysis Summary

- This is a multi-class classification task.
- Linear SVM uses straight hyperplanes.
- RBF kernel can handle non-linear class boundaries.
- Confusion matrix helps inspect class-wise performance.
- Iris species are mostly separable using petal and sepal measurements.

## How To Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the model:

```bash
python svm_iris.py
```

Generated outputs:

```text
outputs/svm_model_summary.json
outputs/kernel_comparison_report.csv
outputs/kernel_comparison_report.txt
outputs/svm_predictions_report.csv
outputs/confusion_matrix_linear.csv
outputs/confusion_matrix_rbf.csv
outputs/task9_svm_report.txt
```

## Interview Questions And Answers

### 1. What is a Hyperplane?

A hyperplane is a decision boundary used by SVM to separate classes.

In 2D, the hyperplane is a line.  
In 3D, it is a plane.  
In higher dimensions, it is called a hyperplane.

SVM tries to find the hyperplane that separates classes with the maximum margin.

Margin means the distance between the hyperplane and the nearest data points from each class.

### 2. Explain the Kernel Trick.

The kernel trick allows SVM to work in a higher-dimensional feature space without explicitly transforming the data.

Sometimes data cannot be separated by a straight line in the original feature space. A kernel function measures similarity as if the data were mapped to a higher-dimensional space.

Common kernels:

- Linear kernel
- Polynomial kernel
- RBF kernel

RBF kernel is useful for non-linear boundaries.

### 3. What is SVM?

SVM stands for Support Vector Machine. It is a supervised machine learning algorithm used for classification and regression.

For classification, SVM finds a boundary that separates classes with the maximum margin.

The data points closest to the boundary are called support vectors.

### 4. What are support vectors?

Support vectors are the data points closest to the hyperplane.

They are important because they directly influence the position of the decision boundary.

If support vectors change, the hyperplane can also change.

### 5. Difference between Linear and RBF kernel?

Linear kernel creates a straight decision boundary.

RBF kernel creates a non-linear boundary by measuring similarity between points.

Use linear kernel when data is approximately linearly separable. Use RBF kernel when classes need curved or more flexible boundaries.

## Submission Notes

Create a new GitHub repository for Task 9 and upload:

- `README.md`
- `svm_iris.py`
- `requirements.txt`
- `data/iris.csv`
- `outputs/svm_model_summary.json`
- `outputs/kernel_comparison_report.csv`
- `outputs/kernel_comparison_report.txt`
- `outputs/svm_predictions_report.csv`
- `outputs/confusion_matrix_linear.csv`
- `outputs/confusion_matrix_rbf.csv`
- `outputs/task9_svm_report.txt`

Then paste the GitHub repository link in the given Google Form.
