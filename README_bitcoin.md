# Bitcoin Price Prediction with AI Market Insights

## Objective

Predict Bitcoin's future closing price using historical cryptocurrency price data, compare multiple regression models, and provide a simple AI assistant that answers questions about Bitcoin's predicted trend and offers basic (non-financial-advice) market insight based on the model's output.

## Dataset

Download a cryptocurrency historical price dataset from Kaggle (search "cryptocurrency historical prices" — datasets that include multiple coins in one file, with columns like `Name/Symbol, Date, Open, High, Low, Close, Volume, Marketcap`, work directly with this script). Save it as `crypto_prices.csv` in this project folder (or update the `path=` default in `load_data()`).

## Setup Instructions

1. Install Python 3 and (optionally) Anaconda.
2. Install the required libraries:
   ```
   pip install pandas numpy matplotlib scikit-learn
   ```
3. Download the dataset from Kaggle and save it as `crypto_prices.csv`.
4. Run the project:
   ```
   python3 bitcoin_prediction_project.py
   ```

## What the Script Does

1. **Data Collection** — loads the multi-coin CSV and filters it down to Bitcoin-only records using the `Name` (or `Symbol`) column.
2. **Exploratory Data Analysis** — checks missing values/duplicates, prints descriptive statistics, saves a historical price trend chart (`bitcoin_price_trend.png`) and a correlation heatmap (`bitcoin_correlation_matrix.png`), and discusses patterns like volatility clustering.
3. **Preprocessing and Feature Engineering** — cleans the data, then builds time-series features: 3 days of lagged closing prices, a 7-day rolling mean/std, daily percentage return, and rolling average volume. The target is the next day's closing price. The train/test split is **chronological**, not randomly shuffled, to avoid leaking future information into training.
4. **Model Training and Comparison** — trains Linear Regression, Random Forest, and SVR to predict next-day Bitcoin price, evaluates each with MAE, MSE, RMSE, and R², and automatically selects the best model by lowest RMSE.
5. **AI Assistant** — the `BitcoinInsightAssistant` class takes the trained model's latest prediction plus recent price momentum, and answers natural-language questions (e.g. "Should I buy Bitcoin right now?") with a plain-English summary of the predicted trend, direction, and a basic buy/sell framing — always paired with a "not financial advice" disclaimer, since this is a simple rule-based signal, not real investment guidance.

## Results Summary

*(Fill in with your own numbers after running on the real dataset. When tested against synthetic multi-coin data during development, Linear Regression was the best-performing model with R² ≈ 0.95, while SVR performed poorly (negative R²) without feature-scale tuning — a useful finding to include in your model comparison discussion.)*

- Best model: ___
- MAE: ___, RMSE: ___, R²: ___
- Sample assistant response: "___"

## Notes on Realistic Expectations

Cryptocurrency prices are notoriously volatile and influenced by factors (regulation news, macroeconomic shifts, social sentiment) that historical price data alone can't capture. Model performance on real Bitcoin data will likely be considerably noisier than on the smooth synthetic data used during development — don't be surprised by lower R² values or a different best-performing model when you run this on the actual Kaggle dataset. The AI assistant here is template-based, not a true LLM; it summarizes numeric model output through pre-written phrasing logic rather than open-ended language generation. **Nothing produced by this project should be treated as real financial or investment advice.**

## Possible Improvements

- Adding technical indicators (RSI, MACD, Bollinger Bands) as engineered features.
- Comparing against additional models like XGBoost or an LSTM-based time-series model.
- Hyperparameter tuning with a time-series-aware cross-validation strategy.
- Expanding the AI assistant to handle a wider range of natural-language questions.
