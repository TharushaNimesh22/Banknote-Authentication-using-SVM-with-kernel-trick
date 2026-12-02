# Banknote Authentication Using Support Vector Machines (SVM)

## Project Overview

This project explores the application of **Support Vector Machines (SVMs)** for banknote authentication, focusing on distinguishing genuine banknotes from forged ones using statistical features extracted from banknote images.

The main objective is to investigate how feature selection and kernel functions influence the classification performance of SVM models. Four different SVM configurations are implemented and evaluated to understand the effectiveness of linear and nonlinear decision boundaries.

## Dataset Description

The project uses the Banknote Authentication dataset, which consists of four numerical features extracted from images of genuine and forged banknotes using a wavelet transformation.

The dataset contains the following features:

| Feature | Description |
|:---|:---|
| Variance | Variance of the wavelet-transformed image |
| Skewness | Skewness of the wavelet-transformed image |
| Curtosis | Curtosis of the wavelet-transformed image |
| Entropy | Entropy of the image |

The target variable represents the authenticity of a banknote:

- `0` – Genuine banknote
- `1` – Forged banknote

## Methodology

The project follows these main steps:

1. **Data Loading and Exploration:** Load the dataset and perform exploratory data analysis (EDA) to investigate feature distributions and relationships between genuine and forged banknotes.
2. **Data Preprocessing:** Separate the input features and target labels, split the dataset into training and testing sets, and standardize the features.
3. **Model Development:** Implement four SVM configurations using different feature combinations and kernel functions.
4. **Model Evaluation:** Evaluate each model using accuracy, precision, recall, F1-score, and confusion matrices.
5. **Model Analysis:** Examine support vectors and learned parameters to understand the behavior of the different SVM configurations.

## Implemented SVM Models

Four different SVM configurations are investigated:

### 1. Linear SVM Using All Four Features

A linear SVM is trained using all four available features: variance, skewness, curtosis, and entropy. This model establishes a baseline for evaluating the classification performance of a linear decision boundary using the complete feature set.

### 2. Linear SVM Using Variance Only

In this configuration, only the variance feature is used for classification. This experiment investigates how effectively a single feature can distinguish genuine banknotes from forged ones.

### 3. Linear SVM Using Variance and Skewness

This model uses variance and skewness as input features. It investigates whether combining two features provides better classification performance compared to using variance alone.

### 4. SVM Using the Gaussian (RBF) Kernel

A nonlinear SVM is implemented using all four features with the Gaussian Radial Basis Function (RBF) kernel.

The Gaussian kernel is defined as:

$$
K(\mathbf{x},\mathbf{x}') =
\exp\left(-\gamma\|\mathbf{x}-\mathbf{x}'\|^2\right)
$$

Unlike the linear kernel, the Gaussian kernel allows the SVM to construct nonlinear decision boundaries, providing greater flexibility in separating the two classes.

## Model Performance Comparison

The performance of the four models on the test dataset is summarized below.

| SVM Model | Features | Accuracy | Precision | Recall | F1-Score |
|:---|:---|---:|---:|---:|---:|
| Linear SVM | All four features | 98.89% | 97.60% | 100.00% | 98.79% |
| Linear SVM | Variance | 85.93% | 80.43% | 90.98% | 85.38% |
| Linear SVM | Variance and Skewness | 89.63% | 86.72% | 90.98% | 88.80% |
| Gaussian (RBF) SVM | All four features | **99.63%** | **99.19%** | **100.00%** | **99.59%** |

### Comparison and Observations

- **Effect of Feature Selection:** The linear SVM using only variance achieved an accuracy of 85.93%. Adding skewness improved the accuracy to 89.63%. However, using all four features resulted in significantly better performance, demonstrating the importance of the additional features for banknote authentication.

- **Linear vs. Nonlinear Classification:** The linear SVM using all four features achieved an accuracy of 98.89%, indicating that a linear decision boundary can effectively separate most genuine and forged banknotes. However, the Gaussian (RBF) SVM achieved a slightly higher accuracy of 99.63%, suggesting that a nonlinear decision boundary can capture additional patterns in the dataset.

- **Overall Performance:** The Gaussian (RBF) SVM achieved the highest accuracy, precision, and F1-score among the four configurations. Both the Gaussian and full-feature linear SVM achieved a recall of 100% on the test dataset.

## Conclusion

The experiments demonstrate the influence of feature selection and kernel functions on SVM classification performance.

Although the linear SVM using all four features achieved excellent results, the Gaussian (RBF) kernel provided the best overall classification performance. Furthermore, the experiments using reduced feature sets highlighted the importance of selecting informative features for accurate classification.

Based on the evaluated configurations, the **Gaussian (RBF) SVM using all four features** was the most effective model for the banknote authentication task, achieving an accuracy of 99.63% on the test dataset.

## Technologies and Libraries

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook
