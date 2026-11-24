import argparse
import ctypes
import os
import sys
import time

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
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
ORDER = ['Zero forecast', 'Historical mean', 'Linear Regression', 'Decision Tree', 'Classical CNN (Adam)',
         'Classical CNN (COBYLA)', 'QCNN']

INK, MUTED, GRID, SURFACE = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
BLUE, BLUE_LIGHT, ORANGE = '#2a78d6', '#9ec5f4', '#eb6834'


def specs(maxiter, seed):
    angles = 'Min-max scaled to [0, π] on training rows, padded to 16'
    target = 'target divided by its largest training |value|'
    cnn = '4 Conv1d layers (4 channels, tanh, average pooling 16→8→4→2→1), 129 weights'
    return {
        'QCNN': Spec(lambda: QCNN(maxiter, seed), None,
                     f'16 qubits, Z feature map, 4 convolution + 4 pooling layers, 135 weights, COBYLA {maxiter} '
                     f'evaluations, exact Aer statevector (float32), {target}',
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
        'Classical CNN (Adam)': Spec(lambda: ClassicalCNN('adam', seed=seed), None,
                                     f'{cnn}, Adam 1e-3, batch 64, up to 500 epochs, early stopping on a random 10% '
                                     f'of training rows (patience 25), {target}',
                                     'Classical convolutional network', angles, 'Numeric code', 'Day t'),
        'Classical CNN (COBYLA)': Spec(lambda: ClassicalCNN('cobyla', maxiter, seed), None,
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


def style(ax, title, xlabel, ylabel):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=INK, fontsize=11, loc='left')
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED)
    for side in ['top', 'right']:
        ax.spines[side].set_visible(False)
    for side in ['left', 'bottom']:
        ax.spines[side].set_color(GRID)


def plot_loss(history, curve, train_zero_loss, title, path):
    raw, best = history['loss'] / train_zero_loss, history['best loss'] / train_zero_loss
    fig, ax = plt.subplots(figsize=(8, 4.5), facecolor=SURFACE)
    ax.plot(history['evaluation'], raw, color=BLUE_LIGHT, linewidth=0.8, label='Training loss, every evaluation')
    ax.plot(history['evaluation'], best, color=BLUE, linewidth=2, label='Training loss, best so far')
    ax.plot(curve['evaluation'], curve['test MSE / zero'], color=ORANGE, linewidth=2, marker='o', markersize=5,
            label='Test loss of the best weights so far')
    ax.axhline(1, color=MUTED, linewidth=1, linestyle='--', label='Predicting 0% (no skill)')
    # zoomed on the region around 1; the first few evaluations start above it
    low = min(best.min(), curve['test MSE / zero'].min())
    high = max(1.05, curve['test MSE / zero'].max() + 0.02)
    ax.set_ylim(low - 0.1 * (high - low), high)
    style(ax, title, 'Loss evaluation', 'Loss ÷ loss of predicting 0%')
    ax.legend(frameon=False, labelcolor=INK, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_predictions(scored, title, path):
    y, p = scored['future return'], scored['prediction']
    lo, hi = y.quantile([0.005, 0.995])
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5), facecolor=SURFACE)
    left.scatter(y, p, s=6, alpha=0.3, color=BLUE, linewidths=0)
    left.set_xlim(lo, hi)
    style(left, 'Predicted vs actual', 'Actual next-day return (%)', 'Predicted next-day return (%)')
    bins = np.linspace(lo, hi, 81)
    right.hist(y.clip(lo, hi), bins=bins, density=True, histtype='step', linewidth=2, color=ORANGE,
               label=f'Actual (std {y.std():.2f}%)')
    right.hist(p.clip(lo, hi), bins=bins, density=True, histtype='step', linewidth=2, color=BLUE,
               label=f'Predicted (std {p.std():.2f}%)')
    style(right, 'Distribution of returns', 'Next-day return (%), middle 99%', 'Density')
    right.legend(frameon=False, labelcolor=INK, fontsize=9)
    fig.suptitle(title, color=INK, fontsize=11, x=0.01, ha='left')
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def run_config(df_all, months, n_train, seed, model_specs, args):
    df = last_months(df_all, months)
    train, test = chronological_split(df)
    earnings = train['earnings next session'] == 1
    pool = drop_jumps(train[~earnings], args.jump_k)
    rng = np.random.default_rng(seed)
    sample = pool.iloc[rng.choice(len(pool), size=min(n_train, len(pool)), replace=False)]
    usable = test[test['earnings next session'] == 0]
    curve_rows = usable.iloc[rng.choice(len(usable), size=min(args.curve_rows, len(usable)), replace=False)]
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

        evaluations = np.nan
        if hasattr(fitted, 'history'):
            evaluations = len(fitted.history.losses)
            slug = f"{name}_{model.replace(' ', '_').replace('(', '').replace(')', '')}"
            curve = fitted.loss_curve(curve_rows[FEATURES], curve_rows['future return'], args.curve_points)
            curve.to_csv(os.path.join(args.out, 'curves', f'{slug}_test_curve.csv'), index=False)
            fitted.history.frame().to_csv(os.path.join(args.out, 'curves', f'{slug}_training.csv'), index=False)
            np.save(os.path.join(args.predictions, f'{slug}_weights.npy'), np.array(fitted.history.weights))
            title = f'{model}: last {months} months, {len(sample):,} training rows, seed {seed}'
            plot_loss(fitted.history.frame(), curve, fitted.train_zero_loss, title,
                      os.path.join(args.out, 'plots', f'{slug}_loss.png'))
            plot_predictions(results[results['earnings next session'] == 0], title + ', test rows without earnings',
                             os.path.join(args.out, 'plots', f'{slug}_predictions.png'))

        rows, daily = [], []
        for scope, label in SCOPES.items():
            scored = results if scope == 'all_days' else results[results['earnings next session'] == 0]
            scored = scored[['date', 'ticker', 'future return', 'prediction']]
            folder = os.path.join(args.predictions, name, scope)
            os.makedirs(folder, exist_ok=True)
            scored.to_parquet(prediction_path(folder, model, 'Chronological'))
            capped = scored['future return'].clip(lo, hi)
            rows.append({**summary_row(model, 'Chronological', spec, scored, EXPERIMENT, 0.8, None, 1, seconds),
                         **info, 'test rows used': label, 'evaluations': evaluations,
                         'prediction std': scored['prediction'].std(),
                         'capped MSE': ((scored['prediction'] - capped) ** 2).mean(),
                         'capped zero-forecast MSE': (capped ** 2).mean()})
            daily.append(daily_rows(model, 'Chronological', spec, scored, EXPERIMENT)
                         .assign(months=months, **{'training rows': len(sample)}, seed=seed, scope=label))
        append_csv(pd.DataFrame(rows), summary_path)
        append_csv(pd.concat(daily), os.path.join(args.out, 'daily.csv'))
        main_row = rows[0]
        print(f"  R² vs zero {1 - main_row['MSE'] / main_row['mean squared return']:+.4f}  "
              f"IC {main_row['IC mean']:+.4f}  cross-sectional acc {main_row['cross-sectional accuracy']:.4f}  "
              f"prediction std {main_row['prediction std']:.3f}  {seconds / 60:.1f} min", flush=True)


def replot(args):
    folder = os.path.join(args.out, 'curves')
    names = {model.replace(' ', '_').replace('(', '').replace(')', ''): model for model in ORDER}
    for file in sorted(os.listdir(folder)):
        if not file.endswith('_training.csv'):
            continue
        slug = file[:-len('_training.csv')]
        history = pd.read_csv(os.path.join(folder, file))
        curve = pd.read_csv(os.path.join(folder, f'{slug}_test_curve.csv'))
        # the saved ratio gives back the zero-forecast training loss
        last = curve.iloc[-1]
        train_zero = history['loss'].iloc[int(last['evaluation']) - 1] / last['train loss / zero']
        months, rows, seed = slug.split('_')[:3]
        model = names[slug.split('_', 3)[3]]
        title = (f"{model}: last {months[:-1]} months, {int(rows[:-4]):,} training rows, "
                 f"seed {seed[len('seed'):]}")
        plot_loss(history, curve, train_zero, title, os.path.join(args.out, 'plots', f'{slug}_loss.png'))
    print('redrew the loss plots in', os.path.join(args.out, 'plots'))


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
            table['Loss evaluations'] = group['evaluations'].to_numpy()
            tables.append(table)
        table = pd.concat(tables, ignore_index=True)
        save_csv(table, formats, os.path.join(args.out, f'paper_table_{scope}.csv'))
        compact = table[['Data period', 'Training rows used', 'Seed', 'Model', 'R² OS vs zero (%)',
                         'Capped R² vs zero (%)', 'DM t-stat vs zero', 'Mean daily rank IC', 'IC t-stat',
                         'Cross-sectional accuracy (%)', 'Directional accuracy (%)', 'Naive accuracy (%)',
                         'Prediction std (%)', 'Run time (s)']]
        save_csv(compact, formats, os.path.join(args.out, f'comparison_{scope}.csv'))
    print('wrote the tables in', args.out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--months', type=int, nargs='*', default=[36, 3])
    parser.add_argument('--rows', type=int, nargs='*', default=[1000, 300])
    parser.add_argument('--seeds', type=int, nargs='*', default=[12345])
    parser.add_argument('--maxiter', type=int, default=400)
    parser.add_argument('--jump-k', type=float, default=5)
    parser.add_argument('--curve-rows', type=int, default=5000)
    parser.add_argument('--curve-points', type=int, default=20)
    parser.add_argument('--models', nargs='*')
    parser.add_argument('--out', default='results/quantum')
    parser.add_argument('--predictions', default='data/predictions_quantum')
    parser.add_argument('--tables', action='store_true', help='only rebuild the tables from summary.csv')
    parser.add_argument('--replot', action='store_true', help='only redraw the loss plots from the saved curves')
    args = parser.parse_args()

    for folder in [args.out, os.path.join(args.out, 'curves'), os.path.join(args.out, 'plots'), args.predictions]:
        os.makedirs(folder, exist_ok=True)
    if args.replot:
        replot(args)
        return
    df_all = add_earnings_flag(pd.read_parquet(DATA))
    if not args.tables:
        keep_awake()
        # the CNN is tiny; one thread keeps torch off the cores Aer uses
        torch.set_num_threads(1)
        for n_train in args.rows:
            for months in args.months:
                for seed in args.seeds:
                    run_config(df_all, months, n_train, seed, specs(args.maxiter, seed), args)
    build_tables(df_all, args)


if __name__ == '__main__':
    main()
