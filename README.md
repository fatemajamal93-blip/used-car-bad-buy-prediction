# Used-Car Auction "Bad Buy" Prediction

Predicting which used cars bought at auction will turn out to be **bad buys** (*"Montagsautos"*), so a used-car dealer can avoid costly purchases.
Capstone project of my **Data Science** training at StackFuel.

**Highlights:** imbalanced binary classification · scikit-learn pipelines · resampling vs. class weights · feature engineering · PCA · hyperparameter tuning with `GridSearchCV` · model interpretation (feature importance, partial dependence)

## Problem
A US used-car dealer buys vehicles cheaply at online auctions and resells them on its own platform. Some purchases turn out to have serious defects and cannot be resold profitably.
**Goal:** build a binary classifier that flags risky vehicles (`IsBadBuy = 1`) before purchase, catching as many bad buys as possible without rejecting too many good offers.

## Data
65,620 labelled auction purchases with 32 features, plus 7,292 unlabelled vehicles for the final prediction.
Features include auction provider, vehicle age, make/model/trim, odometer reading, wheel type, nationality, size class, purchase cost and eight MMR price benchmarks (auction and retail averages).
The classes are heavily imbalanced: only about **12%** of cars are bad buys.

The raw data is not included in this repository; see [data/README.md](data/README.md).

## Approach
1. **EDA**: distributions, missing values, outliers, correlations, bad-buy rates per category
2. **Data preparation**: cleaning function (type conversion, unifying categories), imputation using training-set statistics only, outlier review
3. **Baseline**: logistic regression pipeline (imputation, one-hot encoding, scaling), evaluated with 5-fold cross-validation
4. **Experiments**: over-/under-sampling vs. `class_weight='balanced'`, feature engineering (`MileagePerYear`, `AvgPrice`, `PriceDifference`), dropping the high-cardinality `Trim`, PCA on the 8 highly correlated MMR price features (2 components keep 95.75% of the variance)
5. **Models**: decision tree and random forest, tuned with `GridSearchCV`
6. **Evaluation**: a single run on a 10% hold-out test set
7. **Interpretation**: feature importance and partial dependence plots for mileage and vehicle age

![Baseline pipeline](images/baseline_pipeline.png)

The MMR price features are almost perfectly correlated with each other (r ≈ 0.85–0.99), which motivated the PCA experiment:

![Correlation heatmap](images/correlation_heatmap.png)

## Results
Main metric: **F1 score for the bad-buy class**, because it balances catching bad cars (recall) against rejecting good ones (precision). Accuracy is misleading here, since predicting "good" for every car would already score 88%.

| Model (5-fold CV) | Precision | Recall | F1 |
|---|---|---|---|
| Logistic regression (baseline, balanced) | 0.20 | 0.63 | 0.30 |
| Decision tree (`max_depth=5`) | 0.19 | 0.64 | 0.29 |
| Random forest (default) | 0.66 | 0.02 | 0.03 |
| **Random forest (tuned, `max_depth=15`)** | **0.28** | **0.38** | **0.32** |

**Final model on the hold-out test set (6,562 cars):** F1 = 0.34, precision = 0.28, recall = 0.42, accuracy = 0.79

| | Predicted good | Predicted bad buy |
|---|---|---|
| **Actually good** | 4,816 | 900 |
| **Actually bad buy** | 492 | **354** |

The model catches 354 of 846 bad buys (42%). Of the cars it flags, 28% are actual bad buys, more than twice the base rate of 13%.
On the target dataset it flags **1,358 of 7,292** vehicles as likely bad buys.

### What drives the prediction?
MMR price benchmarks, purchase cost (`VehBCost`), vehicle age and mileage are the most important numerical features:

![Feature importance](images/feature_importance.png)

The predicted bad-buy probability rises with mileage and vehicle age, which matches intuition:

| Mileage (`VehOdo`) | Vehicle age |
|---|---|
| ![PDP mileage](images/pdp_vehodo.png) | ![PDP vehicle age](images/pdp_vehicleage.png) |

### Conclusion
The model is useful for **screening and prioritising** vehicles for closer inspection, but it should not make purchase decisions on its own. With real cost figures (loss per bad buy vs. profit per good car), the decision threshold could be tuned to maximise expected profit instead of F1.

## Project structure
```
├── used_car_bad_buy_prediction.ipynb   # full analysis (explanations in German)
├── data/
│   ├── README.md                       # how to obtain the data
│   └── predictions_aim.csv             # final predictions
├── images/                             # figures used in this README
├── requirements.txt
└── LICENSE
```

## Tech stack
Python · pandas · NumPy · Matplotlib · seaborn · scikit-learn · imbalanced-learn · PDPbox · Jupyter

## How to run
```bash
pip install -r requirements.txt
jupyter notebook used_car_bad_buy_prediction.ipynb
```
Place the data files in `data/` first (see [data/README.md](data/README.md)).

---

### Kurzfassung (Deutsch)
Abschlussprojekt meiner Data-Science-Weiterbildung: Vorhersage von Fehlkäufen ("Montagsautos") bei Gebrauchtwagenauktionen.
Nach EDA, Datenbereinigung und mehreren Experimenten (Resampling, Feature Engineering, PCA) erzielte ein mit `GridSearchCV` optimierter Random Forest auf dem Testset einen F1-Score von 0,34 für die Fehlkauf-Klasse und erkannte 42 % der Fehlkäufe.
Die wichtigsten Einflussfaktoren sind MMR-Preise, Kaufpreis, Fahrzeugalter und Kilometerstand.
Das Notebook ist auf Deutsch kommentiert.
