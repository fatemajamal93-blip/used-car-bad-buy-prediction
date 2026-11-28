# Used-Car Auction "Bad Buy" Prediction

Predicting which used cars bought at auction will turn out to be **bad buys** (*"Montagsautos"*), so a used-car dealer can avoid costly purchases.
This was my capstone project for the **StackFuel Data Science** training (Module 3, Chapter 4).

## Problem
A US used-car dealer buys vehicles cheaply at online auctions and resells them on its own platform. Some purchases turn out to have serious defects and cannot be resold profitably.
**Goal:** build a binary classifier that flags risky vehicles (`IsBadBuy = 1`) before purchase.

## Data
| File | Description |
|---|---|
| `data/data_train.csv` | 65,620 labelled auction purchases, 32 features + target `IsBadBuy` |
| `data/features_test.csv` | 10% hold-out test split created in the notebook (6,562 rows) |
| `data/features_aim.csv` | 7,292 unlabelled vehicles for the final prediction |
| `data/predictions_aim.csv` | My model's predictions for `features_aim.csv` |
| `data_dictionary.ipynb` | Description of every column (German) |

Features include auction provider, vehicle age, make/model/trim, odometer reading, wheel type, nationality, size class, and several MMR price benchmarks (auction and retail averages).
The classes are heavily imbalanced: only about 12% of cars are bad buys.

## Approach
1. **EDA**: distributions, missing values, bad-buy rates by transmission, wheel type, nationality and more
2. **Data preparation**: cleaning function, data-type conversion (object → category), imputation, outlier handling
3. **Baseline**: logistic regression pipeline (one-hot encoding + scaling), evaluated with 5-fold cross-validation
4. **Experiments**: over/under-sampling, feature engineering (`MileagePerYear`, `AvgPrice`, `PriceDifference`), dropping the high-cardinality `Trim`, PCA on 8 highly correlated MMR price features (2 components, 95.75% of the variance kept)
5. **Models**: decision tree and random forest, tuned with `GridSearchCV`
6. **Interpretation**: feature importance and partial dependence plots (PDP) for mileage and vehicle age

![Baseline pipeline](images/baseline_pipeline.png)

## Results
I chose the **F1 score** for the bad-buy class as the main metric, because it balances catching bad cars (recall) against rejecting good ones (precision).

| Model (5-fold CV) | Precision | Recall | F1 |
|---|---|---|---|
| Logistic regression (baseline) | 0.20 | 0.63 | 0.30 |
| Decision tree (`max_depth=5`) | 0.19 | 0.64 | 0.29 |
| Random forest (default) | 0.66 | 0.02 | 0.03 |
| **Random forest (tuned, `max_depth=15`)** | **0.28** | **0.38** | **0.32** |

**Final model on the hold-out test set (6,562 cars):** F1 = 0.34, precision = 0.28, recall = 0.42, accuracy = 0.79.
The model caught 354 of 846 bad buys. On the target dataset it flagged **1,358 of 7,292** vehicles as likely bad buys.

**Key insights**
- MMR price benchmarks, purchase cost (`VehBCost`), vehicle age and mileage are the most important features.
- The predicted bad-buy probability rises with mileage and vehicle age, which matches intuition.
- The model is useful for **screening and prioritising** vehicles for inspection, but it should not make purchase decisions on its own.

## Tech stack
Python 3.8 · pandas · NumPy · Matplotlib · seaborn · scikit-learn · imbalanced-learn · PDPbox · Jupyter

## How to run
```bash
pip install -r requirements.txt
jupyter notebook used_car_bad_buy_prediction.ipynb
```
The notebook's explanations are in German; the code and comments are self-explanatory.

## Data source
The dataset was provided by StackFuel as part of the course and is based on Kaggle's *"Don't Get Kicked!"* competition data (Carvana).
