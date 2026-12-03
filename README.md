# California Housing Price Prediction

End-to-end machine learning project predicting median house values across California districts using the California Housing dataset (`datasets/housing.csv`).

## Project Workflow

1. **Data Exploration & Stratified Split**: Inspect feature distributions, handle skewed income categories with `StratifiedShuffleSplit` / stratified `train_test_split`, and analyze geographic and feature correlations.
2. **Preprocessing Pipeline**: Impute missing `total_bedrooms` values, one-hot encode `ocean_proximity`, compute engineered ratios (`bedrooms_ratio`, `rooms_per_house`, `people_per_house`), apply log transforms, and compute geographic `ClusterSimilarity` features via `ColumnTransformer`.
3. **Model Training & Evaluation**: Train and compare `LinearRegression`, `DecisionTreeRegressor`, `Ridge`, and `RandomForestRegressor` using RMSE and cross-validation, followed by final test-set evaluation.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Open and run `Housing.ipynb` in Jupyter or VS Code.

## Team Members

| No. | Name                  | University ID |
| --- | --------------------- | ------------- |
| 1   | Anania Girma          | UGR/1373/16   |
| 2   | Natnael Habteselassie | UGR/5666/16   |
| 3   | Mihret Tena           | UGR/4204/16   |
| 4   | Mulu Girmay           | UGR/3636/16   |
| 5   | Temuey Werashe        | UGR/8281/16   |
| 6   | Yeabsra Seyoum        | UGR/2175/16   |
