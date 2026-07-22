# Stock Price Prediction with PyTorch

An end-to-end time-series regression project that predicts Apple (`AAPL`)
closing prices with two recurrent neural-network architectures: **LSTM** and
**GRU**. The project was prepared by **Ahmet Bektaş** for the 2026 Summer School
Stock Price Prediction project.

## Project objective

The model receives the previous 20 trading days of closing prices and predicts
the next trading day's closing price. LSTM and GRU are trained with the same
data and hyperparameters, then compared with MSE, RMSE, MAE, directional
accuracy, and training time. A naive persistence forecast (tomorrow's price is
today's price) is included as a sanity-check baseline.

> This repository is an educational machine-learning project, not financial
> advice or a trading system.

## Methodology

1. Load and clean historical AAPL data.
2. Preserve chronological order and use the first 80% for training and the
   final 20% for testing.
3. Fit `MinMaxScaler` only on training data to avoid future-data leakage.
4. Convert prices to 20-day sliding windows.
5. Train single-layer LSTM and GRU models with PyTorch.
6. Convert predictions back to dollar values.
7. Compare both neural networks against the naive baseline.

## Repository structure

```text
stock-price-prediction-pytorch/
├── data/
│   ├── finance-charts-apple.csv
│   └── README.md
├── models/
│   ├── lstm_state_dict.pt
│   └── gru_state_dict.pt
├── notebooks/
│   └── stock_price_prediction.ipynb
├── results/
│   ├── actual_vs_predicted.png
│   ├── metrics.csv
│   ├── price_history.png
│   ├── rmse_comparison.png
│   └── training_loss.png
├── scripts/
│   ├── build_notebook.py
│   ├── execute_in_process.py
│   └── run_notebook.py
├── tests/
│   └── test_project.py
├── LICENSE
├── README.md
└── requirements.txt
```

## Run locally

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter lab
```

macOS/Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Open `notebooks/stock_price_prediction.ipynb` and select **Run All**. The
notebook locates the repository root automatically and recreates every metric,
plot, and saved model.

The notebook can also be executed from the command line:

```bash
python scripts/run_notebook.py
```

## Results

The executed notebook writes the final model comparison to
`results/metrics.csv`. Lower MSE, RMSE, and MAE values are better. Directional
accuracy measures whether the model predicted the correct daily up/down
direction.

<!-- RESULTS_TABLE_START -->
| Model | MSE | RMSE (USD) | MAE (USD) | Directional accuracy | Training time |
|---|---:|---:|---:|---:|---:|
| Naive baseline | 1.5490 | **1.2446** | **0.8041** | 0.98% | 0.00 s |
| LSTM | 2.4720 | 1.5723 | 1.1898 | 43.14% | **1.63 s** |
| GRU | **1.8212** | **1.3495** | **0.9468** | **46.08%** | 3.60 s |

Among the recurrent networks, **GRU produced the best test result**: its RMSE
was 14.17% lower than LSTM's. The naive persistence baseline still achieved the
lowest overall RMSE, beating GRU by 8.43%. This is a useful negative result: on
a persistent single-feature stock series, extra model complexity does not
automatically outperform the previous-day price.

Training time is hardware-dependent; the values above are from the verified
CPU execution used to generate the committed notebook and figures.
<!-- RESULTS_TABLE_END -->

## Limitations

- The dataset covers one stock and a limited time period.
- Only the closing price is used; volume, macroeconomic indicators, news, and
  other explanatory variables are excluded.
- Good historical error metrics do not imply profitable future trading.
- Transaction costs, slippage, market regimes, and uncertainty intervals are
  outside the scope of this beginner project.

## Data attribution

The bundled `finance-charts-apple.csv` file comes from the
[Plotly datasets repository](https://github.com/plotly/datasets) and is covered
by that repository's MIT license.

## License

Project code is released under the MIT License.
