# Machine Learning from Scratch

Classical machine learning algorithms implemented from scratch in Python using only NumPy and pandas. The goal is to understand the mathematics and mechanics behind each method.

## Algorithms

| # | Algorithm | Variants | Dataset |
|---|-----------|----------|---------|
| 01 | [Linear Regression](01_linear_regression) | Closed form, SVD, GD, SGD, mini-batch GD, Ridge, Lasso, polynomial | World Happiness Report |
| 02 | [Logistic Regression](02_logistic_regression) | GD, SGD, mini-batch GD | Iris |
| 03 | [K-Nearest Neighbors](03_knearest_neighbors) | KNN classifier | World Happiness Report |
| 04 | [Decision Tree](04_decision_tree) | CART (Gini impurity) | Iris |
| 05 | [Naive Bayes](05_naive_bayes) | Multinomial, Gaussian | SMS Spam Collection, Iris |
| 06 | [Perceptron](06_perceptron) | Rosenblatt | Iris |
| 07 | [Support Vector Machine](07_support_vector_machine_svm) | Hard margin SGD, soft margin GD / SGD / mini-batch, RBF kernel | Iris |
| 08 | [Principal Component Analysis](08_principal_component_analysis) | Eigendecomposition, SVD | Iris |
| 09 | [K-Means](09_kmeans) | Lloyd's algorithm, K-Means++ | Iris |

## Selected Findings

- **Linear regression:** gradient descent is sensitive to the learning rate, while SVD gives a stable, exact solution. Ridge and Lasso reduce overfitting on noisy data.
- **Decision tree:** without depth control the tree overfits quickly. Numerical and categorical splits need separate handling.
- **Naive Bayes:** the multinomial variant suits text classification, the Gaussian variant suits continuous features but depends on the variance assumption.
- **SVM:** hard margin requires perfectly separable data. Soft margin adds regularization via C, and the RBF kernel enables non-linear boundaries at a higher computational cost.
- **PCA:** eigendecomposition and SVD yield the same projection, with SVD being numerically more stable.
- **K-Means:** Lloyd's algorithm depends on initialization and can reach local minima. K-Means++ improves stability.

## Repository Structure

```
machine_learning_from_scratch/
├── 01_linear_regression/
├── 02_logistic_regression/
├── ...
├── 09_kmeans/
├── data/          datasets
├── metrics/       evaluation metrics
└── requirements.txt
```

## Setup

```bash
git clone https://github.com/JasinskiKacper/machine_learning_from_scratch.git
cd machine_learning_from_scratch
pip install -r requirements.txt
```

Requirements: Python 3, NumPy, pandas. Matplotlib and Seaborn are used for visualization only.

## License

MIT