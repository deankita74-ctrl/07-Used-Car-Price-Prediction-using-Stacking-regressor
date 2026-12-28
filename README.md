# Used Car Price Prediction using Stacking Regressor

A supervised continuous regression project that estimates used car resale prices (`selling_price`) using a two-level **Stacking Regressor** ensemble combining **Random Forest**, **Gradient Boosting**, and **XGBoost** base learners with a **RidgeCV** meta-regressor.

## Objectives

- Perform Exploratory Data Analysis (EDA) on used car listings to understand price distributions, depreciation curves, brand equity, and mechanical drivers.
- Build a strictly leakage-free preprocessing pipeline (train-test split prior to target encoding and feature scaling).
- Benchmark 8 regression algorithms and tune the top 3 tree-based models (`RandomForestRegressor`, `GradientBoostingRegressor`, `XGBRegressor`).
- Combine the tuned Level-0 base learners in a Level-1 `StackingRegressor` using `RidgeCV` as the meta-estimator.
- Extract Random Forest feature importances and build a reusable inference function for new vehicle valuations.

## Repository Structure

```text
07-Used-Car-Price-Prediction-Using-Stacking-Regressor/
├── dataset/
│   └── cardekho_imputated.csv
├── used_car_price_prediction.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

## Dataset Description

`dataset/cardekho_imputated.csv` contains **15,411** used car records across **14** columns (zero missing values, zero duplicate rows):

- **Categorical Features:** `car_name`, `brand`, `model`, `seller_type`, `fuel_type`, `transmission_type`
- **Numerical Features:** `vehicle_age`, `km_driven`, `mileage`, `engine`, `max_power`, `seats`
- **Target Variable:** `selling_price` (resale price in INR, ₹)

## Methodology

1. **EDA:** Inspected raw/log-transformed `selling_price`, categorical counts, numerical distributions, age-based depreciation, `max_power` correlation, and brand equity.
2. **Leakage-Free Preprocessing:**
   - Dropped `Unnamed: 0` and `car_name` (redundant with `brand` and `model`).
   - Split data 80/20 (`12,328` train / `3,083` test, `random_state=42`).
   - Applied **Target Encoding** to `brand` and `model` using training-set averages only (with global training mean fallback for unseen categories).
   - Applied **One-Hot Encoding** (`drop_first=True`) to `seller_type`, `fuel_type`, and `transmission_type` with column alignment.
   - Standardized numerical features with `StandardScaler` fit on training data only.
3. **Modeling & Tuning:**
   - Benchmarked 8 baseline models and selected Random Forest, Gradient Boosting, and XGBoost.
   - Tuned all three via `RandomizedSearchCV` (`n_iter=10`, `cv=3`, `scoring='r2'`).
   - Trained `StackingRegressor` with `cv=5` out-of-fold predictions and `RidgeCV` as `final_estimator`.

## Actual Results

### Tuned Models & Stacking Ensemble (Test Set)

| Model | Train R² | Test R² | Test RMSE (₹) | Test MAE (₹) |
| :--- | :---: | :---: | :---: | :---: |
| Tuned Gradient Boosting | 0.9940 | 0.9497 | 194,677.80 | 89,639.05 |
| **Stacking Regressor (RF + GB + XGB → RidgeCV)** | **0.9942** | **0.9479** | **197,964.48** | **90,546.71** |
| Tuned Random Forest | 0.9695 | 0.9478 | 198,252.70 | 93,291.41 |
| Tuned XGBoost | 0.9750 | 0.9398 | 212,852.25 | 100,685.74 |

### Top Pricing Drivers (Random Forest Feature Importance)

1. `model_encoded` (`0.3441`)
2. `max_power` (`0.3311`)
3. `brand_encoded` (`0.1125`)
4. `vehicle_age` (`0.1085`)
5. `km_driven` (`0.0497`)

### Sample Inference Predictions

- **Maruti Swift** (5 yrs, Petrol, Manual) → `₹467,807.80`
- **Hyundai Creta** (3 yrs, Diesel, Automatic) → `₹1,218,126.52`
- **BMW 3** (4 yrs, Diesel, Automatic) → `₹3,177,475.50`

## Installation & Usage

```bash
pip install -r requirements.txt
```

Open `used_car_price_prediction.ipynb` in Jupyter Notebook, JupyterLab, or VS Code and run all cells sequentially.

## Conclusion

Tree-based ensemble methods strongly outperform linear and distance-based baselines (`LinearRegression` Test $R^2 = 0.7078$ vs. `StackingRegressor` Test $R^2 = 0.9479$). Combining bagging (Random Forest) and boosting (Gradient Boosting and XGBoost) with leakage-free target encoding and feature scaling yields accurate, interpretable used car price estimates.
