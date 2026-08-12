"""
Bitcoin Price Prediction + AI Market Insights Assistant
===========================================================
Loads a multi-cryptocurrency dataset, filters to Bitcoin, performs EDA,
engineers time-series features, trains and compares multiple regression
models to predict future Bitcoin price, and provides a simple
question-answering assistant for market insights based on the model.

Expected input CSV columns (standard Kaggle "cryptocurrency historical
prices" format, one row per coin per day):
SNo, Name, Symbol, Date, High, Low, Open, Close, Volume, Marketcap
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ---------------------------------------------------------------------------
# 2. Data Collection
# ---------------------------------------------------------------------------

def load_data(path="crypto_prices.csv"):
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def filter_to_bitcoin(df, name_col="Name", symbol_col="Symbol"):
    if name_col in df.columns:
        bitcoin_df = df[df[name_col].str.lower() == "bitcoin"].copy()
    elif symbol_col in df.columns:
        bitcoin_df = df[df[symbol_col].str.upper() == "BTC"].copy()
    else:
        raise ValueError("Could not find a 'Name' or 'Symbol' column to filter Bitcoin records.")

    bitcoin_df = bitcoin_df.sort_values("Date").reset_index(drop=True)
    print(f"Filtered to {len(bitcoin_df)} Bitcoin records.")
    return bitcoin_df


def inspect_data(df):
    print("=" * 60)
    print("DATASET STRUCTURE (Bitcoin subset)")
    print("=" * 60)
    print(f"Shape: {df.shape}")
    print("\nColumn dtypes:")
    print(df.dtypes)
    print("\nFirst 5 rows:")
    print(df.head())
    return df.dtypes


# ---------------------------------------------------------------------------
# 3. Exploratory Data Analysis
# ---------------------------------------------------------------------------

def check_missing_and_duplicates(df):
    print("\n" + "=" * 60)
    print("MISSING VALUES AND DUPLICATES")
    print("=" * 60)
    missing = df.isnull().sum()
    print("Missing values per column:")
    print(missing[missing > 0] if missing.sum() > 0 else "No missing values found.")

    duplicate_count = df.duplicated().sum()
    print(f"\nNumber of duplicate rows: {duplicate_count}")

    return missing, duplicate_count


def descriptive_statistics(df):
    print("\n" + "=" * 60)
    print("DESCRIPTIVE STATISTICS")
    print("=" * 60)
    stats = df.describe()
    print(stats)
    return stats


def visualize_price_trend(df):
    plt.figure(figsize=(12, 6))
    plt.plot(df["Date"], df["Close"])
    plt.xlabel("Date")
    plt.ylabel("Close Price (USD)")
    plt.title("Historical Bitcoin Closing Price Trend")
    plt.tight_layout()
    plt.savefig("bitcoin_price_trend.png")
    plt.close()
    print("Saved bitcoin_price_trend.png")


def analyze_patterns(df):
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr()

    plt.figure(figsize=(8, 6))
    plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right")
    plt.yticks(range(len(corr.columns)), corr.columns)
    plt.colorbar()
    plt.title("Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig("bitcoin_correlation_matrix.png")
    plt.close()
    print("Saved bitcoin_correlation_matrix.png")

    df = df.copy()
    df["30d_volatility"] = df["Close"].pct_change().rolling(30).std()

    print(
        "\nObservation: Bitcoin's Open, High, Low, and Close prices move "
        "almost perfectly together on any given day. Volume and market cap "
        "tend to spike during periods of high volatility, and rolling "
        "volatility itself clusters -- calm periods and turbulent periods "
        "each tend to persist for a while, a pattern often referred to as "
        "'volatility clustering' in financial time series."
    )

    return corr


# ---------------------------------------------------------------------------
# 4. Data Preprocessing and Feature Engineering
# ---------------------------------------------------------------------------

def clean_data(df):
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df = df.drop_duplicates()
    return df


def engineer_features(df, n_lags=3, rolling_window=7):
    df = df.copy()

    for lag in range(1, n_lags + 1):
        df[f"Close_lag{lag}"] = df["Close"].shift(lag)

    df["Close_rolling_mean"] = df["Close"].rolling(window=rolling_window).mean()
    df["Close_rolling_std"] = df["Close"].rolling(window=rolling_window).std()
    df["Daily_return"] = df["Close"].pct_change()

    if "Volume" in df.columns:
        df["Volume_rolling_mean"] = df["Volume"].rolling(window=rolling_window).mean()

    # Target: next day's closing price
    df["Target_next_close"] = df["Close"].shift(-1)

    df = df.dropna().reset_index(drop=True)
    return df


def prepare_train_test(df, test_size=0.2):
    feature_cols = [
        "Open", "High", "Low", "Close", "Volume",
        "Close_lag1", "Close_lag2", "Close_lag3",
        "Close_rolling_mean", "Close_rolling_std", "Daily_return",
        "Volume_rolling_mean",
    ]
    feature_cols = [c for c in feature_cols if c in df.columns]

    X = df[feature_cols]
    y = df["Target_next_close"]

    # Chronological split -- never shuffle time-series data, or the model
    # would effectively be trained using information from the future.
    split_idx = int(len(df) * (1 - test_size))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, feature_cols, scaler


# ---------------------------------------------------------------------------
# 5. Build and Evaluate Multiple Regression Models
# ---------------------------------------------------------------------------

def train_and_evaluate_models(X_train, y_train, X_test, y_test):
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=0),
        "SVR": SVR(kernel="rbf"),
    }

    results = {}
    trained_models = {}

    print("\n" + "=" * 60)
    print("MODEL COMPARISON — NEXT-DAY BITCOIN PRICE PREDICTION")
    print("=" * 60)

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)

        results[name] = {"mae": mae, "mse": mse, "rmse": rmse, "r2": r2}
        trained_models[name] = model

        print(f"\n{name}:")
        print(f"  MAE:  {mae:.4f}")
        print(f"  MSE:  {mse:.4f}")
        print(f"  RMSE: {rmse:.4f}")
        print(f"  R^2:  {r2:.4f}")

    best_model_name = min(results, key=lambda name: results[name]["rmse"])
    print(f"\nBest-performing model (lowest RMSE): {best_model_name}")

    return trained_models, results, best_model_name


# ---------------------------------------------------------------------------
# 6. AI Assistant for Bitcoin Market Insights
# ---------------------------------------------------------------------------

class BitcoinInsightAssistant:
    """
    A simple rule-based assistant that answers questions about Bitcoin
    price trends/predictions using the trained model's next-day forecast
    and recent price momentum, generating a natural-language response
    with a basic investment-insight framing.
    """

    def __init__(self, model, df, X_test_scaled, scaler, feature_cols):
        self.model = model
        self.df = df
        self.X_test_scaled = X_test_scaled
        self.scaler = scaler
        self.feature_cols = feature_cols

    def _latest_prediction(self):
        latest_features = self.X_test_scaled[-1:]
        predicted_price = self.model.predict(latest_features)[0]
        last_actual_price = self.df["Close"].iloc[-1]
        return predicted_price, last_actual_price

    def _recent_momentum(self, window=7):
        recent = self.df["Close"].iloc[-(window + 1):-1]
        if len(recent) < 2:
            return 0.0
        return ((recent.iloc[-1] - recent.iloc[0]) / recent.iloc[0]) * 100

    def answer(self, question):
        q = question.lower()
        predicted_price, last_actual_price = self._latest_prediction()
        momentum_pct = self._recent_momentum()

        change = predicted_price - last_actual_price
        pct_change = (change / last_actual_price) * 100
        direction = "rise" if change > 0 else "fall" if change < 0 else "stay roughly flat"

        if momentum_pct > 2:
            momentum_desc = "strong recent upward momentum"
        elif momentum_pct > 0:
            momentum_desc = "mild recent upward momentum"
        elif momentum_pct < -2:
            momentum_desc = "strong recent downward momentum"
        elif momentum_pct < 0:
            momentum_desc = "mild recent downward momentum"
        else:
            momentum_desc = "relatively flat recent price action"

        base_response = (
            f"Based on the model, Bitcoin's price is predicted to {direction} "
            f"in the near term, from around ${last_actual_price:,.2f} to "
            f"approximately ${predicted_price:,.2f} ({pct_change:+.2f}%), "
            f"reflecting {momentum_desc} over the past week."
        )

        insight = ""
        if "buy" in q or "invest" in q or "should i" in q:
            if change > 0 and momentum_pct > 0:
                insight = (
                    " This could suggest a potential buying opportunity if "
                    "the upward trend continues, though this is a simple "
                    "model-based signal, not financial advice -- crypto "
                    "markets are highly volatile and unpredictable."
                )
            elif change < 0 and momentum_pct < 0:
                insight = (
                    " Given the predicted decline and downward momentum, "
                    "this may not be an ideal entry point based on this "
                    "model alone -- again, not financial advice."
                )
            else:
                insight = (
                    " The signals are mixed here, so this model alone "
                    "doesn't point clearly toward a buy or sell opportunity."
                )
        elif "sell" in q:
            if change < 0:
                insight = (
                    " The predicted decline could support a case for taking "
                    "profits or reducing exposure, though this is a simple "
                    "model-based signal, not financial advice."
                )
            else:
                insight = (
                    " The model doesn't currently predict a decline, so "
                    "there's no strong model-based signal to sell right now."
                )

        return base_response + insight


def demo_ai_assistant(assistant):
    sample_questions = [
        "What is the Bitcoin price prediction for tomorrow?",
        "Should I buy Bitcoin right now?",
        "Is now a good time to sell my Bitcoin?",
    ]

    print("\n" + "=" * 60)
    print("AI ASSISTANT — BITCOIN MARKET INSIGHTS DEMO")
    print("=" * 60)
    for question in sample_questions:
        print(f"\nQ: {question}")
        print(f"A: {assistant.answer(question)}")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main():
    df = load_data()
    df = filter_to_bitcoin(df)
    inspect_data(df)

    check_missing_and_duplicates(df)
    descriptive_statistics(df)
    visualize_price_trend(df)
    analyze_patterns(df)

    df = clean_data(df)
    df = engineer_features(df)

    X_train, X_test, y_train, y_test, feature_cols, scaler = prepare_train_test(df)

    trained_models, results, best_model_name = train_and_evaluate_models(
        X_train, y_train, X_test, y_test
    )
    best_model = trained_models[best_model_name]

    assistant = BitcoinInsightAssistant(best_model, df, X_test, scaler, feature_cols)
    demo_ai_assistant(assistant)

    return {
        "trained_models": trained_models,
        "results": results,
        "best_model_name": best_model_name,
        "assistant": assistant,
    }


if __name__ == "__main__":
    main()
