import argparse
import ctypes
import os
import sys
import time

import matplotlib

matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import torch
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

from Data_Frame_10y import add_earnings_flag
from Model_Comparison import Spec, append_csv, daily_rows, prediction_path, summary_row
from Quantum_Models import FEATURES, QCNN, ClassicalCNN
from Results_Workbook import PAPER_FORMATS, paper_table, save_csv
from Validation import chronological_split, drop_jumps

DATA = 'data/dataset_3y.parquet'
EXPERIMENT = dict(score_target='future return', target='Next-day return')
SCOPES = {'without_earnings': 'Without earnings days', 'all_days': 'All days'}
# 'QCNN' is the COBYLA QCNN in results/quantum, from before the Adam one
ORDER = ['Zero forecast', 'Historical mean', 'Linear Regression', 'Decision Tree', 'Classical CNN (Adam)',
         'Classical CNN (COBYLA)', 'QCNN (Adam)', 'QCNN (COBYLA)', 'QCNN']
TRAINED = {'Adam': ['Classical CNN (Adam)', 'QCNN (Adam)'], 'COBYLA': ['Classical CNN (COBYLA)', 'QCNN (COBYLA)', 'QCNN']}

INK, MUTED, GRID, SURFACE = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
BLUE, BLUE_LIGHT, ORANGE, AQUA, GRAY = '#2a78d6', '#9ec5f4', '#eb6834', '#1baf7a', '#8f8e89'


def color(model):
    if model.startswith('QCNN'):
        return ORANGE
    if model.startswith('Classical CNN'):
        return BLUE
    return AQUA if model == 'Linear Regression' else GRAY


def specs(maxiter, seed, encoding, simulator):
    angles = {'rank': 'Percentile among training rows, scaled to [0, π/2], padded to 16',
              'minmax': 'Min-max scaled to [0, π] on training rows, padded to 16'}[encoding]
    target = 'target divided by its largest training |value|'
    cnn = '4 Conv1d layers (4 channels, tanh, average pooling 16→8→4→2→1), 129 weights'
    qcnn = '16 qubits, Z feature map, 4 convolution + 4 pooling layers, 135 weights'
    simulated = {'torch': 'exact statevector in PyTorch (complex64, checked against Aer)',
                 'aer': 'exact Aer statevector (float32)'}[simulator]
    stopping = 'early stopping on a random 10% of training rows'
    return {
        'QCNN (COBYLA)': Spec(lambda: QCNN('cobyla', maxiter, seed, encoding=encoding, simulator=simulator), None,
                              f'{qcnn}, COBYLA {maxiter} evaluations, {simulated}, {target}',
                              'Quantum convolutional network', angles, 'Numeric code', 'Day t'),
        'QCNN (Adam)': Spec(lambda: QCNN('adam', seed=seed, encoding=encoding), None,
                            f'{qcnn}, Adam 0.01, batch 64, up to 100 epochs, {stopping} (patience 10), exact '
                            f'gradients of the PyTorch statevector, {target}',
                            'Quantum convolutional network', angles, 'Numeric code', 'Day t'),
        'Zero forecast': Spec(lambda: DummyRegressor(strategy='constant', constant=0.0), None,
                              'Always predicts a 0% return', 'Constant baseline', 'n/a (no features)', 'Not used',
                              'No features'),
        'Historical mean': Spec(lambda: DummyRegressor(strategy='mean'), None,
                                'Predicts the mean training-set return', 'Constant baseline', 'n/a (no features)',
                                'Not used', 'No features'),
        'Linear Regression': Spec(LinearRegression, None, 'sklearn defaults', 'Linear', 'Raw features',
                                  'Numeric code', 'Day t'),
        'Decision Tree': Spec(lambda: DecisionTreeRegressor(max_depth=5, random_state=72), None, 'max_depth=5',
                              'Single tree', 'Raw features', 'Numeric code', 'Day t'),
        'Classical CNN (Adam)': Spec(lambda: ClassicalCNN('adam', seed=seed, encoding=encoding), None,
                                     f'{cnn}, Adam 1e-3, batch 64, up to 500 epochs, {stopping} (patience 25), '
                                     f'{target}',
                                     'Classical convolutional network', angles, 'Numeric code', 'Day t'),
        'Classical CNN (COBYLA)': Spec(lambda: ClassicalCNN('cobyla', maxiter, seed, encoding=encoding), None,
                                       f'{cnn}, COBYLA {maxiter} evaluations, {target}',
                                       'Classical convolutional network', angles, 'Numeric code', 'Day t'),
    }


def keep_awake():
    if sys.platform == 'win32':
        # ES_CONTINUOUS | ES_SYSTEM_REQUIRED, released when the process exits
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)


def last_months(df, months):
    return df[df['date'] > df['date'].max() - pd.DateOffset(months=months)]


def config_name(months, rows, seed):
    return f'{months}m_{rows}rows_seed{seed}'


def config_title(name):
    months, rows, seed = name.split('_')
    return f"last {months[:-1]} months, {int(rows[:-4]):,} training rows, seed {seed[len('seed'):]}"


def slug(name, model):
    return f"{name}_{model.replace(' ', '_').replace('(', '').replace(')', '')}"


def cobyla(model):
    return 'COBYLA' in model or model == 'QCNN'


def epoch_label(model):
    if cobyla(model):
        return 'Epoch (one COBYLA loss evaluation on every training row)'
    return 'Epoch (one Adam pass over the training rows)'


def style(ax, title, xlabel, ylabel):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=INK, fontsize=11, loc='left')
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED)
    if xlabel.startswith('Epoch'):
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    for side in ['top', 'right']:
        ax.spines[side].set_visible(False)
    for side in ['left', 'bottom']:
        ax.spines[side].set_color(GRID)


def legend(ax, **kwargs):
    ax.legend(frameon=False, labelcolor=INK, fontsize=9, **kwargs)


def save(fig, path, bottom=0):
    fig.tight_layout(rect=(0, bottom, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_loss(history, curve, train_zero_loss, model, kept, title, path):
    epochs = history.get('epoch', history['evaluation'])
    raw, best = history['loss'] / train_zero_loss, history['best loss'] / train_zero_loss
    test = curve['test MSE / zero']
    fig, ax = plt.subplots(figsize=(8, 4.5), facecolor=SURFACE)
    if cobyla(model):
        ax.plot(epochs, raw, color=BLUE_LIGHT, linewidth=0.8, label='Training loss, every evaluation')
        ax.plot(epochs, best, color=BLUE, linewidth=2, label='Training loss, best so far')
        test_label = 'Test loss of the best weights so far'
    else:
        ax.plot(epochs, raw, color=BLUE, linewidth=2, label='Training loss after each epoch')
        ax.axvline(kept, color=MUTED, linewidth=1, linestyle=':', label='Weights kept (lowest validation loss)')
        test_label = 'Test loss after each epoch'
    ax.plot(curve.get('epoch', curve['evaluation']), test, color=ORANGE, linewidth=2, marker='o', markersize=5,
            label=test_label)
    ax.axhline(1, color=MUTED, linewidth=1, linestyle='--', label='Predicting 0% (no skill)')
    # zoomed on the region around 1; the first few evaluations start above it
    low = min(best.min(), test.min())
    high = max(1.05, test.max() + 0.02)
    ax.set_ylim(low - 0.1 * (high - low), high)
    style(ax, title, epoch_label(model), 'Loss ÷ loss of predicting 0%')
    legend(ax)
    save(fig, path)


def plot_accuracy(curve, full, model, kept, title, path):
    epochs = curve['epoch']
    sampled = f"test rows, {int(curve['test days'].iloc[0])} sampled days"
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.2), facecolor=SURFACE)
    left.plot(epochs, 100 * curve['train directional accuracy'], color=BLUE, linewidth=2, marker='o', markersize=4,
              label='Training rows')
    left.plot(epochs, 100 * curve['test directional accuracy'], color=ORANGE, linewidth=2, marker='o',
              markersize=4, label=sampled.capitalize())
    left.axhline(100 * curve['test naive accuracy'].iloc[0], color=MUTED, linewidth=1, linestyle='--',
                 label='Always guessing the more common direction (left)')
    right.plot(epochs, 100 * curve['test cross-sectional accuracy'], color=ORANGE, linewidth=2, marker='o',
               markersize=4, label=sampled.capitalize())
    right.axhline(50, color=MUTED, linewidth=1, linestyle='--', label='Coin flip (right)')
    for ax, column in [(left, 'directional accuracy'), (right, 'cross-sectional accuracy')]:
        if not cobyla(model):
            ax.axvline(kept, color=MUTED, linewidth=1, linestyle=':', label='Weights kept (lowest validation loss)')
        if full is not None:
            ax.scatter([kept], [100 * full[column]], marker='D', s=45, color=SURFACE, edgecolors=ORANGE,
                       linewidths=2, zorder=3, label='Whole test set, weights kept')
    style(left, 'Directional accuracy: sign of the return', epoch_label(model), 'Accuracy (%)')
    style(right, 'Cross-sectional accuracy: above or below the day’s median', epoch_label(model), 'Accuracy (%)')
    # one legend below both panels: the lines fill most of each panel's height
    handles = {}
    for ax in [left, right]:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(label, handle)
    fig.legend(handles.values(), handles.keys(), loc='lower center', ncol=3, frameon=False, labelcolor=INK,
               fontsize=9)
    fig.suptitle(title, color=INK, fontsize=11, x=0.01, ha='left')
    save(fig, path, bottom=0.12)


def plot_epochs(curves, title, path):
    # QCNN against the classical CNN, test accuracy by epoch for each optimizer
    metrics = [('test directional accuracy', 'Directional accuracy (%)'),
               ('test cross-sectional accuracy', 'Cross-sectional accuracy (%)')]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), facecolor=SURFACE, sharey='row')
    for col, (optimizer, models) in enumerate(TRAINED.items()):
        for row, (column, ylabel) in enumerate(metrics):
            ax = axes[row, col]
            for model in [m for m in models if m in curves]:
                ax.plot(curves[model]['epoch'], 100 * curves[model][column], color=color(model), linewidth=2,
                        marker='o', markersize=4, label=model)
            any_curve = next(iter(curves.values()))
            if row == 0:
                ax.axhline(100 * any_curve['test naive accuracy'].iloc[0], color=MUTED, linewidth=1,
                           linestyle='--', label='Always guessing the more common direction')
            else:
                ax.axhline(50, color=MUTED, linewidth=1, linestyle='--', label='Coin flip')
            style(ax, f'Trained with {optimizer}' if row == 0 else '', epoch_label(models[0]),
                  ylabel if col == 0 else '')
            legend(ax)
    days = int(next(iter(curves.values()))['test days'].iloc[0])
    fig.suptitle(f'{title}: test accuracy by epoch ({days} sampled test days without earnings)', color=INK,
                 fontsize=11, x=0.01, ha='left')
    save(fig, path)


def plot_cumulative(daily, title, path):
    # running total of the daily squared-error reduction against predicting 0%; a rising line is beating it
    daily = daily.assign(date=pd.to_datetime(daily['date']))
    zero = daily[daily['model'] == 'Zero forecast'].set_index('date')['MSE']
    panels = [(f'Trained with {optimizer}', models) for optimizer, models in TRAINED.items()]
    panels.append(('Simple baselines', ['Linear Regression', 'Historical mean']))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), facecolor=SURFACE, sharey=True)
    for ax, (panel, models) in zip(axes, panels):
        for model in [m for m in models if (daily['model'] == m).any()]:
            gain = (zero - daily[daily['model'] == model].set_index('date')['MSE']).cumsum()
            ax.plot(gain.index, gain, color=color(model), linewidth=2, label=model)
        ax.axhline(0, color=MUTED, linewidth=1, linestyle='--', label='Predicting 0%')
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
        style(ax, panel, 'Test day', 'Cumulative MSE reduction vs predicting 0% (%²)' if ax is axes[0] else '')
        legend(ax)
    fig.suptitle(f'{title}: running total over test days without earnings of (MSE of predicting 0%) − '
                 f'(model MSE); the decision tree is far below and left out', color=INK, fontsize=11, x=0.01,
                 ha='left')
    save(fig, path)


def clustered_se(returns, dates):
    # standard error of a mean when rows on the same day move together
    return np.sqrt(((returns - returns.mean()).groupby(dates).sum() ** 2).sum()) / len(returns)


def plot_predictions(scored, title, path):
    y, p = scored['future return'], scored['prediction']
    lo, hi = y.quantile([0.005, 0.995])
    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(16, 4.5), facecolor=SURFACE)
    left.scatter(y, p, s=6, alpha=0.3, color=BLUE, linewidths=0)
    left.set_xlim(lo, hi)
    style(left, 'Predicted vs actual', 'Actual next-day return (%)', 'Predicted next-day return (%)')
    bins = np.linspace(lo, hi, 81)
    middle.hist(y.clip(lo, hi), bins=bins, density=True, histtype='step', linewidth=2, color=ORANGE,
                label=f'Actual (std {y.std():.2f}%)')
    middle.hist(p.clip(lo, hi), bins=bins, density=True, histtype='step', linewidth=2, color=BLUE,
                label=f'Predicted (std {p.std():.2f}%)')
    style(middle, 'Distribution of returns', 'Next-day return (%), middle 99%', 'Density')
    legend(middle)
    decile = pd.qcut(p.rank(method='first'), 10, labels=False) + 1
    groups = scored.groupby(decile)
    actual = groups['future return'].mean()
    se = groups.apply(lambda g: clustered_se(g['future return'], g['date']))
    right.axhline(0, color=MUTED, linewidth=1, linestyle='--')
    right.errorbar(actual.index, actual, yerr=1.96 * se, color=ORANGE, linewidth=2, marker='o', markersize=5,
                   capsize=3, label='Actual, with 95% interval (by day)')
    right.plot(actual.index, groups['prediction'].mean(), color=BLUE, linewidth=2, marker='o', markersize=5,
               label='Predicted')
    right.set_xticks(range(1, 11))
    style(right, 'Mean return by prediction decile', 'Prediction decile (1 = lowest)', 'Mean next-day return (%)')
    legend(right)
    fig.suptitle(title, color=INK, fontsize=11, x=0.01, ha='left')
    save(fig, path)


def summary_frame(daily, configs):
    # R² against predicting 0% and cross-sectional accuracy, with 95% intervals over test days
    daily = daily[daily['scope'] == SCOPES['without_earnings']]
    rows = []
    for name in configs:
        months, n, seed = name.split('_')
        here = daily[(daily['months'] == int(months[:-1])) & (daily['training rows'] == int(n[:-4]))
                     & (daily['seed'] == int(seed[len('seed'):]))]
        zero = here[here['model'] == 'Zero forecast'].set_index('date')
        for model in [m for m in ORDER if m not in ['Zero forecast', 'Decision Tree'] and (here['model'] == m).any()]:
            d = here[here['model'] == model].set_index('date')
            gain, total = zero['rows'] * (zero['MSE'] - d['MSE']), (zero['rows'] * zero['MSE']).sum()
            cs = d['cs accuracy'].dropna()
            rows.append({'config': name, 'model': model, 'R2': 100 * gain.sum() / total,
                         'R2 half': 196 * gain.std() * np.sqrt(len(gain)) / total,
                         'cs': 100 * cs.mean() if len(cs) else np.nan,
                         'cs half': 196 * cs.std() / np.sqrt(len(cs)) if len(cs) > 1 else np.nan})
    return pd.DataFrame(rows)


def plot_summary(frame, path):
    configs = list(dict.fromkeys(frame['config']))
    fig, axes = plt.subplots(len(configs), 2, figsize=(13, 2.3 * len(configs) + 0.8), facecolor=SURFACE,
                             sharex='col', squeeze=False)
    for (left, right), name in zip(axes, configs):
        here = frame[frame['config'] == name].reset_index(drop=True)
        positions = np.arange(len(here))[::-1]
        for ax, value, half, reference in [(left, 'R2', 'R2 half', 0), (right, 'cs', 'cs half', 50)]:
            ax.axvline(reference, color=MUTED, linewidth=1, linestyle='--')
            for pos, rec in zip(positions, here.to_dict('records')):
                if np.isfinite(rec[value]):
                    ax.errorbar(rec[value], pos, xerr=rec[half], color=color(rec['model']), marker='o',
                                markersize=6, linewidth=2, capsize=3)
            ax.set_yticks(positions, here['model'] if ax is left else [''] * len(here))
            ax.set_ylim(-0.7, len(here) - 0.3)
        style(left, config_title(name).capitalize(), '', '')
        style(right, '', '', '')
    axes[-1, 0].set_xlabel('R² against predicting 0% (%), 95% interval', color=MUTED)
    axes[-1, 1].set_xlabel('Cross-sectional accuracy (%), 95% interval', color=MUTED)
    fig.suptitle('Test rows without earnings days; the dashed lines are no skill. The decision tree '
                 '(R² −6% to −77%) is left out.', color=INK, fontsize=11, x=0.01, ha='left')
    save(fig, path)


def plot_model(args, name, model):
    s = slug(name, model)
    history = pd.read_csv(os.path.join(args.out, 'curves', f'{s}_training.csv'))
    curve = pd.read_csv(os.path.join(args.out, 'curves', f'{s}_test_curve.csv'))
    title = f'{model}: {config_title(name)}'
    # the saved ratio gives back the zero-forecast training loss
    last = curve.iloc[-1]
    train_zero = history['loss'].iloc[int(last['evaluation']) - 1] / last['train loss / zero']
    summary = pd.read_csv(os.path.join(args.out, 'summary.csv'))
    months, rows, seed = name.split('_')
    full = summary[(summary['model'] == model) & (summary['months'] == int(months[:-1]))
                   & (summary['training rows'] == int(rows[:-4])) & (summary['seed'] == int(seed[len('seed'):]))
                   & (summary['test rows used'] == SCOPES['without_earnings'])]
    full = full.iloc[0] if len(full) else None
    kept = full['kept epoch'] if full is not None and 'kept epoch' in full else last.get('epoch', last['evaluation'])
    plot_loss(history, curve, train_zero, model, kept, title, os.path.join(args.out, 'plots', f'{s}_loss.png'))
    if 'test directional accuracy' in curve:
        plot_accuracy(curve, full, model, kept, title, os.path.join(args.out, 'plots', f'{s}_accuracy.png'))
    folder = os.path.join(args.predictions, name, 'without_earnings')
    if os.path.exists(prediction_path(folder, model, 'Chronological')):
        scored = pd.read_parquet(prediction_path(folder, model, 'Chronological'))
        plot_predictions(scored, title + ', test rows without earnings',
                         os.path.join(args.out, 'plots', f'{s}_predictions.png'))


def plot_config(args, name):
    curves = {}
    for model in sum(TRAINED.values(), []):
        path = os.path.join(args.out, 'curves', f'{slug(name, model)}_test_curve.csv')
        if os.path.exists(path):
            curves[model] = pd.read_csv(path)
    title = config_title(name).capitalize()
    if curves and all('test directional accuracy' in c for c in curves.values()):
        plot_epochs(curves, title, os.path.join(args.out, 'plots', f'{name}_accuracy_by_epoch.png'))
    daily = pd.read_csv(os.path.join(args.out, 'daily.csv'))
    months, rows, seed = name.split('_')
    daily = daily[(daily['months'] == int(months[:-1])) & (daily['training rows'] == int(rows[:-4]))
                  & (daily['seed'] == int(seed[len('seed'):])) & (daily['scope'] == SCOPES['without_earnings'])]
    plot_cumulative(daily, title, os.path.join(args.out, 'plots', f'{name}_cumulative_gain.png'))


def run_config(df_all, months, n_train, seed, model_specs, args):
    df = last_months(df_all, months)
    train, test = chronological_split(df)
    earnings = train['earnings next session'] == 1
    pool = drop_jumps(train[~earnings], args.jump_k)
    rng = np.random.default_rng(seed)
    sample = pool.iloc[rng.choice(len(pool), size=min(n_train, len(pool)), replace=False)]
    usable = test[test['earnings next session'] == 0]
    # whole days, so the curves have a cross-sectional accuracy
    days = np.sort(usable['date'].unique())
    curve_rows = usable[usable['date'].isin(rng.choice(days, size=min(args.curve_days, len(days)), replace=False))]
    lo, hi = pool['future return'].quantile([0.005, 0.995])
    info = {'months': months, 'training rows': len(sample), 'seed': seed, 'training pool': len(pool),
            'earnings rows removed': int(earnings.sum()), 'jump rows removed': int((~earnings).sum() - len(pool)),
            'cap low': lo, 'cap high': hi}
    name = config_name(months, len(sample), seed)
    print(f"{name}: training pool {len(pool):,} rows ({info['earnings rows removed']} earnings and "
          f"{info['jump rows removed']} jump rows removed), test {len(test):,} rows", flush=True)

    summary_path = os.path.join(args.out, 'summary.csv')
    done = set()
    if os.path.exists(summary_path):
        done = set(pd.read_csv(summary_path)[['model', 'months', 'training rows', 'seed']]
                   .itertuples(index=False, name=None))
    for model, spec in model_specs.items():
        if (args.models and model not in args.models) or (model, months, len(sample), seed) in done:
            continue
        print(f'{name}  {model}', flush=True)
        start = time.time()
        fitted = spec.make().fit(sample[FEATURES], sample['future return'])
        seconds = getattr(fitted, 'seconds', time.time() - start)
        results = test[['date', 'ticker', 'future return', 'earnings next session']].assign(
            prediction=fitted.predict(test[FEATURES]))

        epochs = kept = np.nan
        if hasattr(fitted, 'history'):
            epochs, kept = fitted.history.epochs[-1], fitted.kept_epoch
            s = slug(name, model)
            curve = fitted.test_curve(curve_rows[FEATURES], curve_rows['future return'], curve_rows['date'],
                                      args.curve_points)
            curve.assign(**{'test days': curve_rows['date'].nunique(), 'test rows': len(curve_rows)}).to_csv(
                os.path.join(args.out, 'curves', f'{s}_test_curve.csv'), index=False)
            fitted.history.frame().to_csv(os.path.join(args.out, 'curves', f'{s}_training.csv'), index=False)
            np.save(os.path.join(args.predictions, f'{s}_weights.npy'), np.array(fitted.history.weights))

        rows, daily = [], []
        for scope, label in SCOPES.items():
            scored = results if scope == 'all_days' else results[results['earnings next session'] == 0]
            scored = scored[['date', 'ticker', 'future return', 'prediction']]
            folder = os.path.join(args.predictions, name, scope)
            os.makedirs(folder, exist_ok=True)
            scored.to_parquet(prediction_path(folder, model, 'Chronological'))
            capped = scored['future return'].clip(lo, hi)
            rows.append({**summary_row(model, 'Chronological', spec, scored, EXPERIMENT, 0.8, None, 1, seconds),
                         **info, 'test rows used': label, 'evaluations': epochs, 'kept epoch': kept,
                         'prediction std': scored['prediction'].std(),
                         'capped MSE': ((scored['prediction'] - capped) ** 2).mean(),
                         'capped zero-forecast MSE': (capped ** 2).mean()})
            daily.append(daily_rows(model, 'Chronological', spec, scored, EXPERIMENT)
                         .assign(months=months, **{'training rows': len(sample)}, seed=seed, scope=label))
        append_csv(pd.DataFrame(rows), summary_path)
        append_csv(pd.concat(daily), os.path.join(args.out, 'daily.csv'))
        if hasattr(fitted, 'history'):
            plot_model(args, name, model)
        main_row = rows[0]
        print(f"  R² vs zero {1 - main_row['MSE'] / main_row['mean squared return']:+.4f}  "
              f"IC {main_row['IC mean']:+.4f}  cross-sectional acc {main_row['cross-sectional accuracy']:.4f}  "
              f"prediction std {main_row['prediction std']:.3f}  {seconds / 60:.1f} min", flush=True)
    if os.path.exists(os.path.join(args.out, 'daily.csv')):
        plot_config(args, name)


def run_names(args):
    summary = pd.read_csv(os.path.join(args.out, 'summary.csv'))
    return list(dict.fromkeys(config_name(m, r, s) for m, r, s in
                              summary[['months', 'training rows', 'seed']].itertuples(index=False, name=None)))


def replot(args):
    names = {slug('', model)[1:]: model for model in ORDER}
    for file in sorted(os.listdir(os.path.join(args.out, 'curves'))):
        if file.endswith('_training.csv'):
            parts = file[:-len('_training.csv')].split('_', 3)
            plot_model(args, '_'.join(parts[:3]), names[parts[3]])
    for name in run_names(args):
        plot_config(args, name)
    plot_summary(summary_frame(pd.read_csv(os.path.join(args.out, 'daily.csv')), run_names(args)),
                 os.path.join(args.out, 'plots', 'summary.png'))
    print('redrew the plots in', os.path.join(args.out, 'plots'))


def build_tables(df_all, args):
    summary = pd.read_csv(os.path.join(args.out, 'summary.csv'))
    # seeds stay in the order they were run
    summary = summary.assign(order=summary['model'].map(ORDER.index)).sort_values(
        ['training rows', 'months', 'order'], ascending=[False, False, True], kind='stable')
    formats = {**PAPER_FORMATS, 'Capped R² vs zero (%)': ('+0.000;-0.000;0.000', 3),
               'Prediction std (%)': ('0.000', 3)}
    for scope, label in SCOPES.items():
        tables = []
        for (rows, months, seed), group in summary[summary['test rows used'] == label].groupby(
                ['training rows', 'months', 'seed'], sort=False):
            folder = os.path.join(args.predictions, config_name(months, rows, seed), scope)
            table = paper_table(group, last_months(df_all, months), folder, 'future return')
            first = group.iloc[0]
            table.insert(1, 'Data period', f'Last {months} months')
            table.insert(2, 'Training rows used', rows)
            table.insert(3, 'Training rows removed', f"{first['earnings rows removed']} earnings, "
                                                     f"{first['jump rows removed']} jumps (> {args.jump_k:g}× 20-day vol)")
            table.insert(4, 'Seed', seed)
            table.insert(5, 'Test rows scored', label)
            table['Capped R² vs zero (%)'] = 100 * (1 - group['capped MSE'] / group['capped zero-forecast MSE']).to_numpy()
            table['Prediction std (%)'] = group['prediction std'].to_numpy()
            # an epoch is one COBYLA loss evaluation or one Adam pass over the training rows
            table['Epochs run'] = group['evaluations'].to_numpy()
            table['Epoch kept'] = group['kept epoch'].to_numpy() if 'kept epoch' in group else np.nan
            tables.append(table)
        table = pd.concat(tables, ignore_index=True)
        save_csv(table, formats, os.path.join(args.out, f'paper_table_{scope}.csv'))
        compact = table[['Data period', 'Training rows used', 'Seed', 'Model', 'R² OS vs zero (%)',
                         'Capped R² vs zero (%)', 'DM t-stat vs zero', 'Mean daily rank IC', 'IC t-stat',
                         'Cross-sectional accuracy (%)', 'Directional accuracy (%)', 'Naive accuracy (%)',
                         'Prediction std (%)', 'Epochs run', 'Epoch kept', 'Run time (s)']]
        save_csv(compact, formats, os.path.join(args.out, f'comparison_{scope}.csv'))
    print('wrote the tables in', args.out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--months', type=int, nargs='*', default=[36, 3])
    parser.add_argument('--rows', type=int, nargs='*', default=[1000, 300])
    parser.add_argument('--seeds', type=int, nargs='*', default=[12345])
    parser.add_argument('--maxiter', type=int, default=400)
    parser.add_argument('--encoding', choices=['rank', 'minmax'], default='rank',
                        help='rank: percentiles scaled to [0, pi/2]; minmax: min-max to [0, pi] as in results/quantum')
    parser.add_argument('--simulator', choices=['torch', 'aer'], default='torch',
                        help='for the COBYLA QCNN; the Adam QCNN always uses torch')
    parser.add_argument('--jump-k', type=float, default=5)
    parser.add_argument('--curve-days', type=int, default=20)
    parser.add_argument('--curve-points', type=int, default=15)
    parser.add_argument('--models', nargs='*')
    parser.add_argument('--out', default='results/quantum_v2')
    parser.add_argument('--predictions', default='data/predictions_quantum_v2')
    parser.add_argument('--tables', action='store_true', help='only rebuild the tables from summary.csv')
    parser.add_argument('--replot', action='store_true', help='only redraw the plots from the saved results')
    args = parser.parse_args()

    for folder in [args.out, os.path.join(args.out, 'curves'), os.path.join(args.out, 'plots'), args.predictions]:
        os.makedirs(folder, exist_ok=True)
    if args.replot:
        replot(args)
        return
    df_all = add_earnings_flag(pd.read_parquet(DATA))
    if not args.tables:
        keep_awake()
        # the classical CNN is tiny; the QCNN switches torch back to every core
        torch.set_num_threads(1)
        for n_train in args.rows:
            for months in args.months:
                for seed in args.seeds:
                    run_config(df_all, months, n_train, seed, specs(args.maxiter, seed, args.encoding,
                                                                   args.simulator), args)
    build_tables(df_all, args)
    plot_summary(summary_frame(pd.read_csv(os.path.join(args.out, 'daily.csv')), run_names(args)),
                 os.path.join(args.out, 'plots', 'summary.png'))


if __name__ == '__main__':
    main()
