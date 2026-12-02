import argparse
import os

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from Data_Frame_10y import add_earnings_flag
from Quantum_Comparison import BLUE, DATA, MUTED, ORANGE, SURFACE, INK, last_months, style
from Validation import chronological_split, drop_jumps


def split(df_all, months, jump_k, all_rows):
    train, test = chronological_split(last_months(df_all, months))
    if not all_rows:
        # the rows the models learn from, and the test rows of the main results
        train = drop_jumps(train[train['earnings next session'] == 0], jump_k)
        test = test[test['earnings next session'] == 0]
    return train, test


def describe(returns):
    return {'rows': len(returns), 'mean (%)': returns.mean(), 'std (%)': returns.std(),
            '1st percentile (%)': returns.quantile(0.01), '99th percentile (%)': returns.quantile(0.99),
            'share up': (returns > 0).mean()}


def plot(train, test, title, path):
    sets = [(train, BLUE, 'Training'), (test, ORANGE, 'Test')]
    returns = pd.concat([train['future return'], test['future return']])
    # symmetric axis covering 99.9% of rows; the rest are drawn at its edge
    limit = float(np.ceil(returns.abs().quantile(0.999)))
    outside = int((returns.abs() > limit).sum())

    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.5), facecolor=SURFACE,
                                      gridspec_kw={'width_ratios': [2, 1]})
    for frame, color, label in sets:
        left.scatter(frame['date'], frame['future return'].clip(-limit, limit), s=3, linewidths=0, color=color,
                     alpha=0.6 if len(frame) <= 5000 else 0.15, rasterized=True,
                     label=f'{label} ({len(frame):,} rows)')
    left.axvline(test['date'].min(), color=MUTED, linewidth=1, linestyle='--', label='Test period starts')
    left.set_ylim(-1.05 * limit, 1.05 * limit)
    left.xaxis.set_major_formatter(mdates.ConciseDateFormatter(left.xaxis.get_major_locator()))
    style(left, 'Next-day return of every row', 'Date of day t', 'Next-day return (%)')
    if outside:
        left.text(0.01, 0.02, f'{outside:,} rows beyond ±{limit:.0f}% are drawn at the edge',
                  transform=left.transAxes, color=MUTED, fontsize=8)
    legend = left.legend(frameon=False, labelcolor=INK, fontsize=9, markerscale=3, loc='upper left')
    for handle in legend.legend_handles:
        handle.set_alpha(1)

    bins = np.linspace(-limit, limit, 121)
    for frame, color, label in sets:
        r = frame['future return']
        right.hist(r, bins=bins, density=True, histtype='step', linewidth=2, color=color,
                   label=f'{label}: mean {r.mean():+.2f}%, std {r.std():.2f}%')
    # room above the peak for the legend
    right.set_ylim(0, 1.3 * right.get_ylim()[1])
    style(right, 'Distribution', f'Next-day return (%), within ±{limit:.0f}%', 'Density')
    right.legend(frameon=False, labelcolor=INK, fontsize=9, loc='upper left')

    fig.suptitle(title, color=INK, fontsize=11, x=0.01, ha='left')
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Plot the next-day returns of the training and test rows')
    parser.add_argument('--months', type=int, nargs='*', default=[36, 3])
    parser.add_argument('--rows', type=int,
                        help='only the training rows the models were trained on, e.g. 1000 (not with --all-rows)')
    parser.add_argument('--seed', type=int, default=12345)
    parser.add_argument('--jump-k', type=float, default=5)
    parser.add_argument('--all-rows', action='store_true', help='keep earnings days and jumps in both sets')
    parser.add_argument('--out', default='results/quantum/plots')
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    df_all = add_earnings_flag(pd.read_parquet(DATA, columns=['date', 'ticker', 'future return', 'volatility 20']))
    for months in args.months:
        train, test = split(df_all, months, args.jump_k, args.all_rows)
        which, suffix = 'training rows without earnings days or jumps, test rows without earnings days', ''
        if args.all_rows:
            which, suffix = 'every training and test row', '_all_rows'
        if args.rows:
            # the same draw as run_config in Quantum_Comparison.py
            rng = np.random.default_rng(args.seed)
            train = train.iloc[rng.choice(len(train), size=min(args.rows, len(train)), replace=False)]
            which = f'the {len(train):,} training rows the models used (seed {args.seed}), ' + which.split(', ')[1]
            suffix += f'_{len(train)}rows_seed{args.seed}'

        stats = pd.DataFrame({'Training': describe(train['future return']), 'Test': describe(test['future return'])})
        print(f'Last {months} months, {which}')
        print(stats.T.to_string(float_format=lambda v: f'{v:.3f}'), '\n')
        path = os.path.join(args.out, f'returns_{months}m{suffix}.png')
        plot(train, test, f'Last {months} months: {which}', path)
        print('wrote', path)


if __name__ == '__main__':
    main()
