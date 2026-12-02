# Random-Forrest-s-p500
Random forest model to predict stock returns 

This model imports the tickers from a public domain kaggle dataset
'S&P 500 Stocks: 25 Years of Data (Updated Daily)'

further financial data is donwloaded from Yahoo Finance (yfinance)

Inspiration and guidence for this model was from Jeremy Howard in Fast.ai

This random forest contains 100 trees, each is very complex and has a great chance to be overfit 
The last cell in this notebook is AI generated and plots every single tree in one image, I recomend not running that cell.
The last cell took me 2 hours to run.
My result from the random forest is in random forest.png

This model uses closing price, 1 day lag, two day lag, 3 day lag, 5 day lag, 5 day volatility, 10 day volatility, 20 day volatility, 10 day simple moving average, 20 day simple moving average, and simple moving average ratio to predict the next day's stock motion, either up (1) or down (0)

Furthur developments must be made to optimize this model. as it had only a 0.2% advantage. 

## Validation and model comparison

`Validation.py` has three ways to test a model on the `build_dataset()` frame, all taking `train_pct` (default 0.8):

- `random_split`: shuffled rows. Kept only as a baseline, since training then contains days after the test days.
- `chronological_split`: one cutoff date for every ticker; train before it, test from it onward. `build_dataset(train_pct=...)` now uses this.
- `walk_forward`: one-day-ahead validation. Before each test day the model is refit on every earlier day, predicts that day, and the day is added to training. `refit_every=N` refits every N days for slow models.

`Model_Comparison.py` runs every model under all three methods and writes `results/summary.csv` and `results/daily.csv`. `Results_Workbook.py` turns those into `results/Model_Comparison.xlsx`, and also writes `results/paper_table.csv` (the workbook's Paper table sheet): one row per model and split, with the model family, split, refit schedule, normalization, ticker handling, hyperparameters, accuracy and its edge over a naive guess, out-of-sample R², rank IC, long-short Sharpe and t-stats.

```
python Model_Comparison.py
python Results_Workbook.py
```

Without Kaggle credentials, pass `tickers=wikipedia_tickers()` to `build_dataset`; `Model_Comparison.py` does this.

Every result also has a cross-sectional accuracy: each day, the share of stocks the model puts on the correct side of that day's median. A coin flip scores 50% whatever the market does, so it compares models fairly even when they predict different targets. `python Model_Comparison.py --rescore` recomputes all metrics from the saved predictions without retraining.

### Improved experiment

`--experiment improved` runs a second set of models built to raise that accuracy, and writes to `results/improved/`:

- `Data_Frame_v2.py` uses all 10 downloaded years instead of 3, the same tickers, and adds overnight gap, intraday return, high-low range, relative volume, sector-relative returns, market return, dispersion, VIX, days since earnings, the last EPS surprise and an earnings-tomorrow flag. Stock-level features are ranked across tickers each day and scaled to [-1, 1]; sector replaces the ticker code.
- The target is the next-day return minus that day's median (clipped to the day's 1st-99th percentiles for training), so models predict which stocks beat the others instead of where the market goes.
- `Improved_Models.py` has ridge and logistic regression, a pruned tree, a regularized random forest, early-stopped XGBoost, an XGBoost ranker, a small seed-averaged neural network, an LSTM over 60 days of daily features, two reversal rules as baselines, and an ensemble. Tuning and early stopping only use the last 60 days of each training window.

```
python Model_Comparison.py --experiment improved --methods Chronological Walk-forward
python Results_Workbook.py --experiment improved
```

The improved workbook adds an Original vs improved sheet (also `results/improved/original_vs_improved.csv`) that scores both experiments on the same walk-forward test days.

### Without earnings days

Most of the largest next-day moves are reactions to earnings reports. `add_earnings_flag` in `Data_Frame_10y.py` marks the rows where the ticker reports between the close of day t and the next close (the same `earnings next session` flag `Data_Frame_v2.py` builds). To rescore the saved predictions without those test rows:

```
python Model_Comparison.py --rescore --without-earnings
python Results_Workbook.py --without-earnings
```

This writes `results/without_earnings/` and `data/predictions_without_earnings/` and leaves the original results alone. The models are not retrained.

### Quantum vs classical comparison

`Quantum_Comparison.py` trains the QCNN (`Quantum_Models.py`, the circuit from `Quantum_CNN_local.ipynb`) and classical models on exactly the same training rows, features and chronological 80/20 split, and writes `results/quantum_v2/` (the first run, before the changes listed under "Second run", is in `results/quantum/`):

- Data rules for every model: earnings-reaction rows are removed from training, and so are jumps, training rows whose next-day return is more than 5× the stock's 20-day volatility (`drop_jumps` in `Validation.py`, `--jump-k` to change it). Test rows are never removed by size; each model is scored twice, without earnings days (`*_without_earnings.csv`) and on all days (`*_all_days.csv`).
- Models: zero forecast, historical mean, linear regression, decision tree, a 129-weight classical CNN shaped like the QCNN, and the 135-weight QCNN, both CNNs trained once with COBYLA (400 loss evaluations) and once with Adam.
- `paper_table_*.csv` has the same columns as the other paper tables plus the data period, training rows, removed rows, a capped R² (test returns capped at the training rows' 0.5th-99.5th percentiles), the spread of the predictions, and the epochs run and kept; `comparison_*.csv` is a short version.
- `curves/` has the training loss of every epoch, and the test loss and accuracy at 16 evenly spaced epochs; `plots/` has the plots below. Run times exclude the laptop sleeping, and the script keeps Windows awake while it runs.
- Finished runs are skipped, so the script can be restarted. `--tables` only rebuilds the tables and `--replot` redraws every plot from the saved results.
- The curves are measured on 20 test days without earnings days, drawn with the seed, so their last point differs from the tables, which use every test row.

```
python Quantum_Comparison.py                      # last 36 and 3 months x 1,000 and 300 training rows
python Quantum_Comparison.py --seeds 72 --months 36 --rows 1000
python Quantum_Models.py                          # checks the PyTorch simulation against Aer
```

#### Second run

- **Input encoding.** The Z feature map turns a feature x into a phase of 2x, so with features min-max scaled to [0, π] the smallest and largest value of a feature gave the same quantum state. Min-max scaling also put 90% of the 1,000 training rows into 11–40% of the angle range for most features. Each feature is now replaced by its percentile among the training rows, scaled to [0, π/2]. Both CNNs get the same inputs; `--encoding minmax` brings back the old scaling.
- **QCNN (Adam).** A second QCNN trained with Adam (learning rate 0.01, batch 64, up to 100 epochs, early stopping on the same random 10% of training rows as the classical CNN, patience 10) from the same starting weights as the COBYLA QCNN, which is now called `QCNN (COBYLA)`.
- **Simulator.** `Quantum_Models.py` simulates the circuit exactly in PyTorch, with the same weights in the same order as the Qiskit EstimatorQNN. It is about twice as fast as Aer and gives exact gradients for Adam. `python Quantum_Models.py` checks that its ⟨Z⟩ matches Aer (within 3e-7) and that its gradients match finite differences on Aer. `--simulator aer` trains the COBYLA QCNN on Aer instead.
- **Epochs.** An epoch is one pass over the training rows: one COBYLA loss evaluation, or one pass of Adam's minibatches.
- The first angle of every pooling block, an Rz on the qubit that the block then drops, has no effect on the output, so 15 of the QCNN's 135 weights do nothing (their gradient is exactly 0).

Plots in `results/quantum_v2/plots/`:

- `*_accuracy.png`: directional and cross-sectional accuracy by epoch on the training rows and the 20 test days, with the whole test set's value for the weights kept.
- `*_accuracy_by_epoch.png`: the QCNN against the classical CNN, test accuracy by epoch, for each optimizer.
- `*_cumulative_gain.png`: the running total over test days of the zero forecast's MSE minus each model's; a rising line beats predicting 0%.
- `*_predictions.png`: predicted vs actual, both distributions, and the mean actual return in each prediction decile, with 95% intervals clustered by day.
- `*_loss.png`: training and test loss by epoch.
- `summary.png`: R² against the zero forecast and cross-sectional accuracy with 95% intervals over test days, for every model and setup.

`Return_Plots.py` checks whether the training and test returns look alike: it plots the next-day return of every training row (blue) and test row (orange) over time, with both distributions, in `results/quantum/plots/returns_*.png`. By default it uses the rows the models learn from and the test rows without earnings days; `--rows 1000` shows only the 1,000 training rows the models actually used, and `--all-rows` keeps every row.

```
python Return_Plots.py
python Return_Plots.py --rows 1000
python Return_Plots.py --all-rows
```

This model was developed by Suman 

The latest version is here:
https://colab.research.google.com/drive/1D9mQE4snDr0UY7Iy5Ns3TpUgP4WwWHQF#scrollTo=iNilF3mVK4BI
