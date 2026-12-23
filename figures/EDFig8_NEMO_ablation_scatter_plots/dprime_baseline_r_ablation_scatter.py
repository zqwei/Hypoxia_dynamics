"""NEMO ablation: pre/post d-prime, baseline r and dF/F-difference scatters.

Cells are pooled separately for neuronal and glial fish. Benjamini-Hochberg
correction is calculated post hoc from each fish's saved p-values. The d-prime
and dFF-difference scatters require difference q < 0.05; the r-value scatter
requires r-value q < 0.05.

Script version of dprime_baseline_r_ablation_scatter.ipynb.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.stats.multitest import multipletests

DEFAULT_DATA_ROOT = Path('/nrs/ahrens/Ziqiang/Motor_clamp/NEMO_ablation')
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent
COHORT_DIRS = {'Neuron': 'neuron_fish', 'Glia': 'glia_fish'}
Q_THRESHOLD = 0.05
D_PRIME_LIMIT = (-1, 1)
R_LIMIT = (-1, 1)
DIFF_LIMIT = (-0.1, 0.1)
POINT_COLOR = {'Neuron': '#1f77b4', 'Glia': '#ff7f0e'}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA_ROOT,
                        help=f'Ablation dataset root (default: {DEFAULT_DATA_ROOT}).')
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR,
                        help=f'Where the PDFs are written (default: {DEFAULT_OUTPUT_DIR}).')
    return parser.parse_args()


def fdr_significant(p_values, valid_mask):
    tested = valid_mask & np.isfinite(p_values)
    significant = np.zeros(valid_mask.shape, dtype=bool)
    significant[tested] = multipletests(
        p_values[tested], alpha=Q_THRESHOLD, method='fdr_bh'
    )[0]
    return significant


def load_cohort(cohort_dir):
    pooled = {key: [] for key in ('d_prime1', 'd_prime2', 'r1', 'r2', 'diff_1', 'diff_2')}
    n_valid = 0
    n_r_significant = 0
    n_diff_significant = 0

    for fish_dir in sorted(path for path in cohort_dir.iterdir() if path.is_dir()):
        with np.load(fish_dir / 'd_prime_ablation_comparison.npz') as dprime_data, \
             np.load(fish_dir / 'r_ablation_comparison.npz') as r_data, \
             np.load(fish_dir / 'dff_diff_ablation_comparison.npz') as diff_data:
            dprime_mask = np.asarray(dprime_data['valid_mask'], dtype=bool)
            r_mask = np.asarray(r_data['valid_mask'], dtype=bool)
            diff_mask = np.asarray(diff_data['valid_mask'], dtype=bool)
            if not (np.array_equal(dprime_mask, r_mask) and np.array_equal(r_mask, diff_mask)):
                raise ValueError(f'valid_mask mismatch: {fish_dir}')

            dprime_mask &= np.isfinite(dprime_data['d_prime1']) & np.isfinite(dprime_data['d_prime2'])
            r_fdr_mask = fdr_significant(r_data['p1'], r_mask)
            significant_mask = (
                r_mask
                & np.isfinite(r_data['r1'])
                & np.isfinite(r_data['r2'])
                & r_fdr_mask
            )
            diff_fdr_mask = fdr_significant(diff_data['p_1'], diff_mask)
            diff_significant_mask = (
                diff_mask
                & np.isfinite(diff_data['diff_1'])
                & np.isfinite(diff_data['diff_2'])
                & diff_fdr_mask
            )
            dprime_significant_mask = dprime_mask & diff_significant_mask

            pooled['d_prime1'].append(dprime_data['d_prime1'][dprime_significant_mask])
            pooled['d_prime2'].append(dprime_data['d_prime2'][dprime_significant_mask])
            pooled['r1'].append(r_data['r1'][significant_mask])
            pooled['r2'].append(r_data['r2'][significant_mask])
            pooled['diff_1'].append(diff_data['diff_1'][diff_significant_mask])
            pooled['diff_2'].append(diff_data['diff_2'][diff_significant_mask])
            n_valid += int(r_mask.sum())
            n_r_significant += int(significant_mask.sum())
            n_diff_significant += int(diff_significant_mask.sum())

    pooled = {key: np.concatenate(value) for key, value in pooled.items()}
    pooled['n_valid'] = n_valid
    pooled['n_r_significant'] = n_r_significant
    pooled['n_diff_significant'] = n_diff_significant
    return pooled


def scatter_panels(cohort_data, x_key, y_key, limits, xlabel, ylabel, output_path, multiplier=1):
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3), sharex=True, sharey=True)
    for ax, (cohort, data) in zip(axes, cohort_data.items()):
        ax.scatter(
            multiplier * data[x_key], multiplier * data[y_key],
            s=0.4, alpha=0.08, color=POINT_COLOR[cohort],
            edgecolors='none', rasterized=True,
        )
        ax.plot(limits, limits, '--k', lw=0.8)
        ax.axhline(0, color='0.7', lw=0.6)
        ax.axvline(0, color='0.7', lw=0.6)
        ax.set(xlim=limits, ylim=limits, title=f'{cohort} (n={data[x_key].size:,})')
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlabel(xlabel)
    axes[0].set_ylabel(ylabel)
    sns.despine()
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches='tight', transparent=True, dpi=300)
    plt.close(fig)
    print(f'saved {output_path}')


def main():
    args = parse_args()
    sns.set(style='ticks', font_scale=1.0)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    cohort_data = {
        cohort: load_cohort(args.data_root / dirname)
        for cohort, dirname in COHORT_DIRS.items()
    }
    print(pd.DataFrame([
        {
            'cohort': cohort,
            'valid cells': data['n_valid'],
            'd-prime cells plotted (difference q_1 < 0.05)': data['d_prime1'].size,
            'r cells plotted (q1 < 0.05)': data['n_r_significant'],
            'dFF-difference cells plotted (q_1 < 0.05)': data['n_diff_significant'],
        }
        for cohort, data in cohort_data.items()
    ]).to_string(index=False))

    scatter_panels(
        cohort_data, 'd_prime1', 'd_prime2', D_PRIME_LIMIT,
        '-d-prime before ablation', '-d-prime after ablation',
        args.output_dir / 'd_prime_ablation_scatter.pdf', multiplier=-1,
    )
    scatter_panels(
        cohort_data, 'r1', 'r2', R_LIMIT,
        'baseline r before ablation', 'baseline r after ablation',
        args.output_dir / 'baseline_r_ablation_scatter_q1_005.pdf',
    )
    scatter_panels(
        cohort_data, 'diff_1', 'diff_2', DIFF_LIMIT,
        'mean dFF difference before ablation', 'mean dFF difference after ablation',
        args.output_dir / 'dff_diff_ablation_scatter_q1_005.pdf',
    )


if __name__ == '__main__':
    main()
