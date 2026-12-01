# TCR-ML-PROJECT

Three supervised learning projects covering imbalanced classification, regression and multi-model comparison, built during a machine learning internship at TCR Innovation.

Every number below is the result the notebook actually produced, reported next to the baseline it has to beat. Where a result is weaker than it looks, this README says so.

---

## 1. Credit Card Fraud Detection

**Data.** 284,807 transactions, 31 features. 1,081 duplicate rows removed, leaving 283,726.

**The hard part.** 99.83% of transactions are legitimate and 0.17% are fraud, 473 cases in total. Accuracy is useless here: predicting "legitimate" every time scores 99.83%.

**Approach.** Undersampled the majority class into a balanced subsample of 965 transactions, split 772 train and 193 test, then trained a logistic regression classifier.

**Results on the balanced test set**

| Class | Precision | Recall | F1 |
| --- | --- | --- | --- |
| Legitimate | 0.93 | 0.97 | 0.95 |
| Fraud | 0.97 | 0.93 | 0.95 |

Accuracy 94.8% on test, 95.5% on train, so no meaningful overfitting.

**Read this honestly.** That 94.8% is measured on a balanced sample, not on real traffic. At the true 0.17% fraud rate the same model would flag a large number of legitimate transactions for every real fraud it caught, and precision would fall sharply. Undersampling is a reasonable way to train on this problem. It is not a fair way to report. The right next step is evaluating on the original distribution using precision-recall AUC rather than accuracy.

The source dataset is not committed here because of its size.

---

## 2. Gold Price Prediction

**Data.** 2,290 daily records, January 2008 to May 2018, no duplicates. Features: SPX, USO, SLV and EUR/USD. Target: GLD. Split 1,832 train and 458 test.

**What the correlations show**

| Feature | Correlation with GLD |
| --- | --- |
| SLV (silver) | +0.867 |
| USO (oil) | -0.186 |
| SPX (S&P 500) | +0.049 |
| EUR/USD | -0.024 |

Gold tracks silver closely and is effectively uncorrelated with the S&P 500. That second point is the entire basis for holding gold as a portfolio hedge, and it falls straight out of the data.

**Results**

| Model | R-squared | MAE |
| --- | --- | --- |
| Linear Regression | 0.877 (training set) | 6.12 |
| Random Forest (100 trees) | 0.989 (test set) | 1.25 |
| XGBoost | 0.989 (test set) | 1.47 |

The linear regression figure is measured on the training set and is therefore not directly comparable to the other two.

**Read this honestly.** This is same-day estimation, not forecasting. The model predicts todays gold price from todays silver price, and those two move together with a correlation of 0.867, so an R-squared near 0.99 is close to guaranteed. A genuine forecasting version would predict the next day from data available today, and would score far lower. The useful output here is the correlation structure, not the R-squared.

---

## 3. Wine Quality Prediction

**Data.** 1,599 samples, 12 columns. 240 duplicate rows removed, leaving 1,359.

Original quality distribution: 5 (577), 6 (535), 7 (167), 4 (53), 8 (17), 3 (10). Converted to a binary target: 1,175 poor and 184 good, so good wine is 13.5% of the data. Split 1,087 train and 272 test. **Majority-class baseline on the test set: 87.5%.**

**Results**

| Model | Accuracy | Precision (good wine) | Recall (good wine) |
| --- | --- | --- | --- |
| Logistic Regression | 89.3% | 0.62 | 0.38 |
| KNN (k=7) | 90.1% | 0.63 | 0.50 |
| Decision Tree (depth 2) | 90.8% | 0.65 | 0.59 |
| Random Forest (200 trees) | 91.5% | 0.82 | 0.41 |
| SVC | 91.9% | 0.83 | 0.44 |

**The finding that matters.** The best accuracy, 91.9%, is only 4.4 points above predicting "poor" for every bottle. More importantly, the models miss most of the good wine: SVC identifies 44% of it and Random Forest 41%.

The depth-2 decision tree scores lowest of the leading models on accuracy but highest on recall for good wine at 59%. If the business question is "find me the good bottles" rather than "score well on a report", the simplest model is the most useful one. That tradeoff is the real result of this project.

**Strongest predictors of quality**

| Feature | Correlation |
| --- | --- |
| Alcohol | +0.476 |
| Volatile acidity | -0.391 |
| Sulphates | +0.251 |
| Citric acid | +0.226 |

---

## What I would change

1. Evaluate the fraud model on the original class distribution with precision-recall AUC, not on a balanced subsample.
2. Rebuild the gold model as a true next-day forecast using lagged features.
3. Optimise the wine models for recall on the minority class, and report average precision instead of accuracy.
4. Add cross-validation across all three rather than a single train-test split.

## Files

| File | Contents |
| --- | --- |
| `Credit Card Fraud Detection.ipynb` | Imbalanced classification |
| `Gold Price Prediction.ipynb` | Regression on financial indicators |
| `Wine Quality Prediction.ipynb` | Binary classification, five models compared |
| `gld_price_data.csv` | Gold dataset, 2,290 rows |
| `wine_quality_data.csv` | Wine dataset, 1,599 rows |

## Tech

Python, pandas, NumPy, scikit-learn, XGBoost, Matplotlib, Seaborn, Jupyter.
