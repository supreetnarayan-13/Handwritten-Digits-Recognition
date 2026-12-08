# Data Science Project: Handwritten Digits Recognition (MNIST)

**Project code:** PRCP-1002 | **Tools:** Python, scikit-learn, Keras/TensorFlow, Jupyter

## Problem
Classify an image of a handwritten digit into one of 10 classes (0–9), and compare models to find the best classifier.

## Dataset
MNIST, loaded with `mnist.load_data()` from Keras: 60,000 training and 10,000 test images of 28×28 pixels (784 features). No missing values and no duplicate training images. The classes are roughly balanced (5,421 images for digit 5 up to 6,742 for digit 1).

## Approach
1. **Data analysis (training images only):** class distribution, sample and average images, pixel and ink statistics, PCA
2. **Preprocessing:** pixels scaled to 0–1
3. **Stage 1:** many models compared on a validation set with a smaller training subset
4. **Stage 2:** best candidates and a lightly tuned SVM retrained on all 60,000 training images, then tested once on the 10,000 test images with 95% bootstrap confidence intervals
5. **Error analysis:** confusion matrix, per-digit recall, misclassified images

## Models compared
Dummy baseline, Logistic Regression, Linear SVM, KNN, Random Forest, Gradient Boosting, SVM (RBF), PCA + SVM, PCA + KNN, MLP neural network, CNN (Keras).

## Results (10,000 test images)
| Model | Test accuracy | 95% CI | Macro-F1 | Training time |
|---|---|---|---|---|
| **CNN (Keras)** | **98.87%** | 98.65–99.07% | 0.9886 | 39 s |
| PCA(50) + SVM (RBF) | 98.55% | 98.30–98.78% | 0.9854 | 8 s |
| SVM (RBF) | 98.49% | 98.26–98.73% | 0.9848 | 197 s |
| Gradient Boosting | 98.02% | 97.75–98.29% | 0.9801 | 169 s |

- PCA showed the data is highly redundant: 43 components keep 80% of the variance, 86 keep 90% and 151 keep 95%.
- Digit 9 has the lowest recall (97.62%). The most frequent mistakes are 9→8, 6→0 and 2→7.

## Conclusion
The CNN is recommended for production (highest accuracy, 0.077 ms per image). PCA(50) + SVM is a lighter alternative that trains in about 8 seconds with a small loss in accuracy. The CNN's lead is small and its confidence interval partly overlaps with the SVM models. MNIST digits are clean and centred, so real scanned digits may be harder. Data augmentation would be a good next step.

## Files
- `PRCP-1002-HandwrittenDigits.ipynb`: full analysis, models, comparison report, challenges report and conclusion

## How to run
```bash
pip install tensorflow scikit-learn pandas numpy seaborn matplotlib jupyter
jupyter notebook
```
Open the notebook and run all cells. The data downloads automatically.

## Author
Supreet Narayan V
