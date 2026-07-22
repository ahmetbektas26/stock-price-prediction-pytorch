"""Build the explanatory Jupyter notebook used by the project."""

from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "notebooks" / "stock_price_prediction.ipynb"


def markdown(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


cells = [
    markdown(
        """
# Stock Price Prediction with PyTorch

**Author:** Ahmet Bektaş  
**Models:** Long Short-Term Memory (LSTM) and Gated Recurrent Unit (GRU)  
**Task:** One-step-ahead time-series regression

This notebook predicts the next Apple (`AAPL`) closing price from the previous
20 trading days. It implements the complete machine-learning workflow: data
inspection, chronological splitting, leakage-safe scaling, sliding-window
creation, PyTorch model training, evaluation, visualization, and critical
interpretation.

> **Educational use only.** This project is not financial advice and is not a
> deployable trading strategy.
"""
    ),
    markdown(
        """
## 1. Experiment design

- **Input:** 20 consecutive closing prices.
- **Target:** The closing price on the following trading day.
- **Training/test split:** First 80% / final 20%, preserving time order.
- **Models:** Single-layer LSTM and single-layer GRU with the same hidden size.
- **Loss:** Mean Squared Error (MSE) on scaled prices.
- **Final metrics:** MSE, RMSE, MAE, directional accuracy, and training time.
- **Sanity-check baseline:** Predict that tomorrow's price equals today's price.

The scaler is fitted only on the training period. Test prices never influence
preprocessing or training.
"""
    ),
    code(
        """
from pathlib import Path
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# One thread makes this small experiment faster and more reproducible on CPUs.
torch.set_num_threads(1)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

plt.style.use("seaborn-v0_8-whitegrid")
pd.set_option("display.max_columns", 20)

print(f"PyTorch version: {torch.__version__}")
print(f"Device: {DEVICE}")
"""
    ),
    markdown(
        """
## 2. Locate the repository and load the dataset

The source CSV is bundled with the repository, so the experiment does not
depend on a finance API or a live internet connection. It contains historical
Apple market data from Plotly's public datasets repository.
"""
    ),
    code(
        """
def find_project_root() -> Path:
    candidates = [Path.cwd(), Path.cwd().parent]
    for candidate in candidates:
        data_file = candidate / "data" / "finance-charts-apple.csv"
        if data_file.exists():
            return candidate.resolve()
    raise FileNotFoundError(
        "Run the notebook from the repository root or the notebooks directory."
    )


PROJECT_ROOT = find_project_root()
DATA_PATH = PROJECT_ROOT / "data" / "finance-charts-apple.csv"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

raw_df = pd.read_csv(DATA_PATH)
df = (
    raw_df.loc[:, ["Date", "AAPL.Close"]]
    .rename(columns={"AAPL.Close": "Close"})
    .assign(Date=lambda frame: pd.to_datetime(frame["Date"]))
    .dropna()
    .sort_values("Date")
    .drop_duplicates(subset="Date")
    .reset_index(drop=True)
)

assert df["Date"].is_monotonic_increasing
assert len(df) > 2 * 20

print(f"Project root: {PROJECT_ROOT}")
print(f"Rows: {len(df)}")
print(f"Date range: {df['Date'].min().date()} to {df['Date'].max().date()}")
df.head()
"""
    ),
    markdown(
        """
## 3. Exploratory data analysis

We first inspect data types, missing values, descriptive statistics, and the
price history. The target is the daily unadjusted closing price in US dollars.
"""
    ),
    code(
        """
summary = pd.DataFrame(
    {
        "dtype": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "unique": df.nunique(),
    }
)
print(summary)
df["Close"].describe().to_frame().T
"""
    ),
    code(
        """
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(df["Date"], df["Close"], color="#2563EB", linewidth=1.8)
ax.set_title("Apple Historical Closing Price")
ax.set_xlabel("Date")
ax.set_ylabel("Closing price (USD)")
fig.tight_layout()
fig.savefig(RESULTS_DIR / "price_history.png", dpi=160, bbox_inches="tight")
plt.show()
plt.close(fig)
"""
    ),
    markdown(
        """
## 4. Chronological split and leakage-safe scaling

Random splitting is inappropriate here because it could place future examples
in the training set. The first 80% of dates form the training period and the
last 20% form the test period.

`MinMaxScaler` is fitted only on training prices. We keep the last 20 training
observations as context for the first test target; this does not leak a future
target into model training.
"""
    ),
    code(
        """
TRAIN_RATIO = 0.80
LOOKBACK = 20

prices = df[["Close"]].to_numpy(dtype=np.float32)
split_index = int(len(prices) * TRAIN_RATIO)

train_raw = prices[:split_index]
test_raw = prices[split_index:]
train_dates = df.loc[: split_index - 1, "Date"].reset_index(drop=True)
test_dates = df.loc[split_index:, "Date"].reset_index(drop=True)

scaler = MinMaxScaler(feature_range=(-1, 1))
train_scaled = scaler.fit_transform(train_raw)

# Past training observations provide context for the first test-day forecast.
test_context_raw = np.vstack([train_raw[-LOOKBACK:], test_raw])
test_context_scaled = scaler.transform(test_context_raw)

print(f"Training observations: {len(train_raw)}")
print(f"Test observations: {len(test_raw)}")
print(f"Split date: {test_dates.iloc[0].date()}")
"""
    ),
    markdown(
        """
## 5. Create 20-day sliding windows

For a sequence `[day 1, ..., day 20, day 21]`, the first 20 values are the
model input and day 21 is the target. Moving the window one day at a time
creates the supervised-learning dataset.
"""
    ),
    code(
        """
def create_sequences(series: np.ndarray, lookback: int):
    inputs, targets = [], []
    for end_index in range(lookback, len(series)):
        start_index = end_index - lookback
        inputs.append(series[start_index:end_index])
        targets.append(series[end_index])
    return (
        np.asarray(inputs, dtype=np.float32),
        np.asarray(targets, dtype=np.float32),
    )


X_train_np, y_train_np = create_sequences(train_scaled, LOOKBACK)
X_test_np, y_test_np = create_sequences(test_context_scaled, LOOKBACK)

X_train = torch.from_numpy(X_train_np)
y_train = torch.from_numpy(y_train_np)
X_test = torch.from_numpy(X_test_np)
y_test = torch.from_numpy(y_test_np)

assert X_train.shape[1:] == (LOOKBACK, 1)
assert len(X_test) == len(test_raw)

print(f"X_train shape: {tuple(X_train.shape)}")
print(f"y_train shape: {tuple(y_train.shape)}")
print(f"X_test shape:  {tuple(X_test.shape)}")
print(f"y_test shape:  {tuple(y_test.shape)}")
"""
    ),
    code(
        """
BATCH_SIZE = 32
train_dataset = TensorDataset(X_train, y_train)


def make_train_loader():
    # Window order can be shuffled during optimization because the chronological
    # train/test split is already fixed and hidden state resets for each window.
    return DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )


train_loader = make_train_loader()

first_X, first_y = next(iter(train_loader))
print(f"First batch inputs: {tuple(first_X.shape)}")
print(f"First batch targets: {tuple(first_y.shape)}")
"""
    ),
    markdown(
        """
## 6. Define the LSTM and GRU models

Both models use the same input size, hidden size, number of recurrent layers,
dropout, and final linear output layer. The only architectural difference is
the recurrent unit itself, allowing a fair comparison.
"""
    ),
    code(
        """
class LSTMModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=16, num_layers=1, dropout=0.0):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, x):
        sequence_output, _ = self.lstm(x)
        final_hidden = sequence_output[:, -1, :]
        return self.output(final_hidden)


class GRUModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=16, num_layers=1, dropout=0.0):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, x):
        sequence_output, _ = self.gru(x)
        final_hidden = sequence_output[:, -1, :]
        return self.output(final_hidden)


MODEL_CONFIG = {
    "input_size": 1,
    "hidden_size": 16,
    "num_layers": 1,
    "dropout": 0.0,
}

torch.manual_seed(SEED)
lstm_model = LSTMModel(**MODEL_CONFIG).to(DEVICE)
torch.manual_seed(SEED)
gru_model = GRUModel(**MODEL_CONFIG).to(DEVICE)

print(lstm_model)
print(gru_model)
"""
    ),
    markdown(
        """
## 7. Train both models

At each epoch PyTorch performs a forward pass, calculates MSE loss, computes
gradients with backpropagation, and updates model weights with Adam. Training
time and average epoch loss are recorded for comparison.
"""
    ),
    code(
        """
def train_model(model, loader, epochs=100, learning_rate=1e-3):
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history = []
    started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0

        for batch_X, batch_y in loader:
            batch_X = batch_X.to(DEVICE)
            batch_y = batch_y.to(DEVICE)

            optimizer.zero_grad()
            predictions = model(batch_X)
            loss = criterion(predictions, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += loss.item() * len(batch_X)

        average_loss = epoch_loss / len(loader.dataset)
        history.append(average_loss)

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"Epoch {epoch:>3}/{epochs} | loss={average_loss:.6f}")

    elapsed = time.perf_counter() - started
    return history, elapsed


EPOCHS = 100
LEARNING_RATE = 1e-3

print("Training LSTM")
torch.manual_seed(SEED)
lstm_history, lstm_time = train_model(
    lstm_model, make_train_loader(), epochs=EPOCHS, learning_rate=LEARNING_RATE
)

print("\\nTraining GRU")
torch.manual_seed(SEED)
gru_history, gru_time = train_model(
    gru_model, make_train_loader(), epochs=EPOCHS, learning_rate=LEARNING_RATE
)

torch.save(lstm_model.state_dict(), MODELS_DIR / "lstm_state_dict.pt")
torch.save(gru_model.state_dict(), MODELS_DIR / "gru_state_dict.pt")

print(f"\\nLSTM training time: {lstm_time:.2f} seconds")
print(f"GRU training time:  {gru_time:.2f} seconds")
"""
    ),
    code(
        """
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(lstm_history, label="LSTM", color="#2563EB")
ax.plot(gru_history, label="GRU", color="#EA580C")
ax.set_title("Training Loss by Epoch")
ax.set_xlabel("Epoch")
ax.set_ylabel("MSE loss on scaled training data")
ax.set_yscale("log")
ax.legend()
fig.tight_layout()
fig.savefig(RESULTS_DIR / "training_loss.png", dpi=160, bbox_inches="tight")
plt.show()
plt.close(fig)
"""
    ),
    markdown(
        """
## 8. Generate test predictions and calculate metrics

Predictions are converted from the scaled space back to US dollars. Besides
LSTM and GRU, we calculate a persistence baseline that uses the most recent
known closing price as the next-day prediction.
"""
    ),
    code(
        """
def predict_in_dollars(model, inputs, fitted_scaler):
    model.eval()
    with torch.no_grad():
        scaled_predictions = model(inputs.to(DEVICE)).cpu().numpy()
    return fitted_scaler.inverse_transform(scaled_predictions).ravel()


def metric_row(actual, predicted, previous_actual, training_seconds):
    actual_direction = np.sign(actual - previous_actual)
    predicted_direction = np.sign(predicted - previous_actual)
    return {
        "MSE": mean_squared_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "MAE": mean_absolute_error(actual, predicted),
        "Directional Accuracy (%)": 100
        * np.mean(actual_direction == predicted_direction),
        "Training Time (s)": training_seconds,
    }


actual_prices = test_raw.ravel()
lstm_predictions = predict_in_dollars(lstm_model, X_test, scaler)
gru_predictions = predict_in_dollars(gru_model, X_test, scaler)

# For every test target, this is the immediately preceding real closing price.
previous_actual = np.concatenate(([train_raw[-1, 0]], test_raw[:-1, 0]))
naive_predictions = previous_actual.copy()

metrics = pd.DataFrame.from_dict(
    {
        "Naive baseline": metric_row(
            actual_prices, naive_predictions, previous_actual, 0.0
        ),
        "LSTM": metric_row(
            actual_prices, lstm_predictions, previous_actual, lstm_time
        ),
        "GRU": metric_row(
            actual_prices, gru_predictions, previous_actual, gru_time
        ),
    },
    orient="index",
)

metrics.to_csv(RESULTS_DIR / "metrics.csv", index_label="Model")
metrics.round(4)
"""
    ),
    markdown(
        """
## 9. Visual comparison

The first chart overlays real test prices and all three forecasts. The second
chart compares RMSE directly; lower bars indicate smaller average errors.
"""
    ),
    code(
        """
fig, ax = plt.subplots(figsize=(13, 6))
ax.plot(test_dates, actual_prices, label="Actual", color="#111827", linewidth=2.3)
ax.plot(
    test_dates,
    naive_predictions,
    label="Naive baseline",
    color="#6B7280",
    linewidth=1.2,
    alpha=0.80,
)
ax.plot(test_dates, lstm_predictions, label="LSTM", color="#2563EB", linewidth=1.6)
ax.plot(test_dates, gru_predictions, label="GRU", color="#EA580C", linewidth=1.6)
ax.set_title("Actual vs Predicted AAPL Closing Prices — Test Period")
ax.set_xlabel("Date")
ax.set_ylabel("Closing price (USD)")
ax.legend(ncol=2)
fig.tight_layout()
fig.savefig(RESULTS_DIR / "actual_vs_predicted.png", dpi=160, bbox_inches="tight")
plt.show()
plt.close(fig)
"""
    ),
    code(
        """
fig, ax = plt.subplots(figsize=(8, 5))
colors = ["#6B7280", "#2563EB", "#EA580C"]
bars = ax.bar(metrics.index, metrics["RMSE"], color=colors)
ax.bar_label(bars, fmt="%.3f", padding=3)
ax.set_title("Test RMSE Comparison")
ax.set_ylabel("RMSE (USD, lower is better)")
fig.tight_layout()
fig.savefig(RESULTS_DIR / "rmse_comparison.png", dpi=160, bbox_inches="tight")
plt.show()
plt.close(fig)
"""
    ),
    markdown(
        """
## 10. Interpretation and limitations

The best neural network is the model with the lower test RMSE. It should also
be compared with the naive baseline: stock prices are highly persistent, so a
complex model is not automatically useful merely because its prediction line
looks smooth.

Important limitations:

1. The dataset covers one stock and a limited historical period.
2. Only closing price is used; volume, news, macroeconomic variables, and other
   potential predictors are excluded.
3. Hyperparameter tuning is intentionally modest to keep the comparison fair.
4. The experiment ignores trading costs, slippage, uncertainty, and market
   regime changes.
5. Historical prediction error does not establish future profitability.
"""
    ),
    code(
        """
best_network = metrics.loc[["LSTM", "GRU"], "RMSE"].idxmin()
best_network_rmse = metrics.loc[best_network, "RMSE"]
baseline_rmse = metrics.loc["Naive baseline", "RMSE"]

print(f"Best recurrent model: {best_network} (RMSE={best_network_rmse:.4f})")
print(f"Naive baseline RMSE: {baseline_rmse:.4f}")

if best_network_rmse < baseline_rmse:
    improvement = 100 * (baseline_rmse - best_network_rmse) / baseline_rmse
    print(f"The best recurrent model improves RMSE by {improvement:.2f}%.")
else:
    difference = 100 * (best_network_rmse - baseline_rmse) / baseline_rmse
    print(
        "The naive baseline remains stronger; the best recurrent model has "
        f"{difference:.2f}% higher RMSE. This is an important negative result."
    )

required_artifacts = [
    RESULTS_DIR / "metrics.csv",
    RESULTS_DIR / "price_history.png",
    RESULTS_DIR / "training_loss.png",
    RESULTS_DIR / "actual_vs_predicted.png",
    RESULTS_DIR / "rmse_comparison.png",
    MODELS_DIR / "lstm_state_dict.pt",
    MODELS_DIR / "gru_state_dict.pt",
]

assert all(path.exists() and path.stat().st_size > 0 for path in required_artifacts)
print("\\nAll models, metrics, and figures were created successfully.")
"""
    ),
    markdown(
        """
## 11. Conclusion

This notebook completed an end-to-end PyTorch time-series workflow and made a
controlled LSTM-versus-GRU comparison. The results should be interpreted as a
learning experiment rather than evidence that historical closing prices alone
can reliably forecast or trade financial markets.
"""
    ),
]


notebook = nbf.v4.new_notebook(
    cells=cells,
    metadata={
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.10+"},
    },
)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(notebook, OUTPUT)
print(f"Built notebook: {OUTPUT}")
