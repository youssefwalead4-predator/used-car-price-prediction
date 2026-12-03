# Used Car Price Prediction

A complete data science project on a messy used-car dataset: data cleaning, analysis and visualization, feature engineering, and machine learning models that predict a car's price in US dollars.

## Highlights

- 10,000 records, 12 columns. Target: `price_usd` (a regression problem).
- Best model: **Linear Regression** with **R² = 0.865** and an average error of about **$819** on unseen cars.
- Cross-validation R² (0.860) matches the test R² (0.865), so there is no sign of overfitting.
- Engine size is by far the strongest driver of price, followed by car age, fuel type and number of owners.

## Workflow

1. **Data cleaning**: 2,038 missing `service_history` values filled with "Unknown", no duplicates, outliers kept because the features explain them, and 918 inconsistent Tesla records relabeled as Electric.
2. **Analysis and visualization**: distributions, box plots, correlation heatmap, and price trends by year and engine size.
3. **Feature engineering**: 34 features including `car_age`, `owners_per_year`, `has_accident`, `service_known`, `engine_group` and `age_group`, with no target leakage.
4. **Modeling**: Baseline, Linear Regression, Ridge, Random Forest and Gradient Boosting (plus a tuned version), evaluated with 5-fold cross-validation and a held-out test set.

## Results

| Model | CV R² | Test MAE | Test RMSE | Test R² |
|---|---|---|---|---|
| Linear Regression | 0.860 | 819 | 1,035 | 0.865 |
| Ridge Regression | 0.860 | 819 | 1,035 | 0.865 |
| Gradient Boosting (Tuned) | 0.855 | 832 | 1,053 | 0.861 |
| Gradient Boosting | 0.854 | 839 | 1,060 | 0.859 |
| Random Forest | 0.830 | 911 | 1,150 | 0.834 |
| Baseline (Mean) | -0.001 | 2,266 | 2,822 | -0.001 |

Top features (permutation importance, drop in R²): `engine_size_cc` 0.948, `car_age` 0.365, `fuel_type_Electric` 0.344, `brand_Tesla` 0.217, `num_owners` 0.121.

## Limitations

- The dataset appears to be synthetic: accident count, brand and color have almost no effect on price.
- Electric cars have engine size values, which do not exist in reality. We kept them because they carry a strong signal.
- A random split was used because there is no sale date, so the models were not tested on future data.

## Files

- `used_car_prices_predictproject.ipynb`: the full notebook.
- `used_car_price_dataset_extended.csv`: the raw dataset.
- `clean_data.csv`: the dataset after cleaning.
- `features_data.csv`: the dataset after feature engineering.
- `Used Car Price Prediction Project Report.pdf`: the full written report.

## How to run

```
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
jupyter notebook used_car_prices_predictproject.ipynb
```

## Authors

- Omar Ibrahim
- Youssef Walid

Course: Data Processing & Analysis
