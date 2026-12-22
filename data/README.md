# Data

The raw data files are **not included** in this repository, because the dataset was provided by StackFuel as course material. It is based on Kaggle's [*"Don't Get Kicked!"*](https://www.kaggle.com/c/DontGetKicked) competition data (Carvana).

To re-run the notebook, place these files in this folder:

| File | Description |
|---|---|
| `data_train.csv` | 65,620 labelled auction purchases, 32 features + target `IsBadBuy` (`PurchDate` as a Unix timestamp) |
| `features_aim.csv` | 7,292 unlabelled vehicles for the final prediction |

`features_test.csv` is created by the notebook (10% hold-out split).

**Included:** `predictions_aim.csv`, my model's predictions for `features_aim.csv`.

The Kaggle version of the data uses a different date format and split, so small adjustments to the loading code are needed if you use it instead.
