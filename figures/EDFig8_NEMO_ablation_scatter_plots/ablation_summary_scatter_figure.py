"""NEMO ablation summary scatter / hexbin figures.

Columns separate neuronal and glial recordings. Every panel shows all finite
cells passing the shared valid-cell mask (non-significant) with cells passing
the relevant per-fish Benjamini-Hochberg correction at q < 0.05 overlaid.
Panel p-values are two-sided Wilcoxon signed-rank tests across fish, using each
fish's mean post-minus-pre cell change, except the neuronal normoxia dF/F
panel, which uses a two-sided sign test. The normoxia dF/F row uses all valid
cells for fish-level testing because its pre/post contrast must not define its
own selection.

Script version of ablation_summary_scatter_figure.ipynb.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize, PowerNorm
from scipy.stats import binomtest, wilcoxon
from statsmodels.stats.multitest import multipletests

DEFAULT_DATA_ROOT = Path('/nrs/ahrens/Ziqiang/Motor_clamp/NEMO_ablation')
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent
COHORT_DIRS = {'Neuron': 'neuron_fish', 'Glia': 'glia_fish'}
Q_THRESHOLD = 0.05
PINK_HEX_CMAP = LinearSegmentedColormap.from_list(
    'pink_density',
    [(0.0, (0.91, 0.55, 0.65, 0.12)), (1.0, (0.91, 0.55, 0.65, 0.95))],
)
BLACK_HEX_CMAP = LinearSegmentedColormap.from_list(
    'black_density',
    [(0.0, (0.0, 0.0, 0.0, 0.08)), (1.0, (0.0, 0.0, 0.0, 0.9))],
)
MAGENTA_HEX_CMAP = LinearSegmentedColormap.from_list(
    'magenta_presence',
    [(0.0, (1.0, 0.0, 1.0, 1.0)), (1.0, (1.0, 0.0, 1.0, 1.0))],
)

ROW_CONFIG = {
    'baseline_difference': {'label': 'Baseline difference', 'limits': (-20, 20)},
    'baseline_r': {'label': 'Baseline r', 'limits': (-1, 1)},
    'dff_difference': {'label': 'dF/F difference', 'limits': (-0.05, 0.05)},
    'abs_dff_difference': {'label': '|dF/F difference|', 'limits': (0, 0.05)},
    'd_prime': {'label': 'd-prime', 'limits': (-1, 1)},
    'abs_d_prime': {'label': '|d-prime|', 'limits': (0, 1)},
    'normoxia_dff': {'label': 'Normoxia dF/F', 'limits': (0, 0.05)},
}
PANEL_KEYS = (
    'x_all', 'y_all', 'x_significant', 'y_significant',
    'x_nonsignificant', 'y_nonsignificant',
)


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


def append_panel(panel, x, y, valid_mask, significant_mask, test_mask=None):
    finite = valid_mask & np.isfinite(x) & np.isfinite(y)
    significant_mask = significant_mask & finite
    nonsignificant_mask = finite & ~significant_mask
    test_mask = significant_mask if test_mask is None else test_mask & finite
    panel['x_all'].append(np.asarray(x[finite]))
    panel['y_all'].append(np.asarray(y[finite]))
    panel['x_significant'].append(np.asarray(x[significant_mask]))
    panel['y_significant'].append(np.asarray(y[significant_mask]))
    panel['x_nonsignificant'].append(np.asarray(x[nonsignificant_mask]))
    panel['y_nonsignificant'].append(np.asarray(y[nonsignificant_mask]))
    panel['fish_delta'].append(float(np.mean(y[test_mask] - x[test_mask])))


def load_cohort(cohort_dir):
    panels = {
        key: {**{name: [] for name in PANEL_KEYS}, 'fish_delta': []}
        for key in ROW_CONFIG
    }

    for fish_dir in sorted(path for path in cohort_dir.iterdir() if path.is_dir()):
        with np.load(fish_dir / 'baseline_diff_ablation_comparison.npz') as baseline_diff, \
             np.load(fish_dir / 'r_ablation_comparison.npz') as r_data, \
             np.load(fish_dir / 'dff_diff_ablation_comparison.npz') as dff_diff, \
             np.load(fish_dir / 'd_prime_ablation_comparison.npz') as dprime_data, \
             np.load(fish_dir / 'dff_normoxia_ablation_comparison.npz') as normoxia_data:
            masks = [
                np.asarray(data['valid_mask'], dtype=bool)
                for data in (baseline_diff, r_data, dff_diff, dprime_data, normoxia_data)
            ]
            if not all(np.array_equal(masks[0], mask) for mask in masks[1:]):
                raise ValueError(f'valid_mask mismatch: {fish_dir}')
            valid_mask = masks[0]

            baseline_mask = fdr_significant(baseline_diff['p_1'], valid_mask)
            dff_mask = fdr_significant(dff_diff['p_1'], valid_mask)
            normoxia_mask = fdr_significant(normoxia_data['p'], valid_mask)

            append_panel(
                panels['baseline_difference'],
                baseline_diff['diff_1'], baseline_diff['diff_2'],
                valid_mask, baseline_mask,
            )
            append_panel(
                panels['baseline_r'],
                r_data['r1'], r_data['r2'], valid_mask, baseline_mask,
            )
            append_panel(
                panels['dff_difference'],
                dff_diff['diff_1'], dff_diff['diff_2'], valid_mask, dff_mask,
            )
            append_panel(
                panels['abs_dff_difference'],
                np.abs(dff_diff['diff_1']), np.abs(dff_diff['diff_2']),
                valid_mask, dff_mask,
            )
            # Stored d-prime is normoxia minus hypoxia; negate it for hypo minus norm.
            append_panel(
                panels['d_prime'],
                -dprime_data['d_prime1'], -dprime_data['d_prime2'],
                valid_mask, dff_mask,
            )
            append_panel(
                panels['abs_d_prime'],
                np.abs(dprime_data['d_prime1']), np.abs(dprime_data['d_prime2']),
                valid_mask, dff_mask,
            )
            append_panel(
                panels['normoxia_dff'],
                normoxia_data['normoxia_mean_1'], normoxia_data['normoxia_mean_2'],
                valid_mask, normoxia_mask, valid_mask,
            )

    for panel in panels.values():
        for key in PANEL_KEYS:
            panel[key] = np.concatenate(panel[key])
        panel['fish_delta'] = np.asarray(panel['fish_delta'])
        panel['p_value'] = wilcoxon(
            panel['fish_delta'], alternative='two-sided'
        ).pvalue
    return panels


def load_all(data_root):
    cohort_data = {
        cohort: load_cohort(data_root / dirname)
        for cohort, dirname in COHORT_DIRS.items()
    }
    # Neuronal normoxia dF/F: sign test across fish instead of Wilcoxon.
    neuron_normoxia = cohort_data['Neuron']['normoxia_dff']
    nonzero = neuron_normoxia['fish_delta'] != 0
    neuron_normoxia['p_value'] = binomtest(
        np.count_nonzero(neuron_normoxia['fish_delta'][nonzero] > 0),
        np.count_nonzero(nonzero),
        p=0.5,
        alternative='two-sided',
    ).pvalue
    return cohort_data


def style_axis(ax, panel, row_key, config, row_index, column_index, n_rows, cohort, zorder=None):
    """Shared axes decoration: identity line, limits, p-value, d-prime fit, labels."""
    limits = config['limits']
    line_z = {} if zorder is None else {'zorder': 3}
    ax.plot(limits, limits, '--k', lw=0.8, **line_z)
    ax.axhline(0, color='0.75', lw=0.5, **line_z)
    ax.axvline(0, color='0.75', lw=0.5, **line_z)
    ax.set(xlim=limits, ylim=limits)
    ticks = ax.get_xticks()
    ticks = ticks[(ticks >= limits[0]) & (ticks <= limits[1])]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_aspect('equal', adjustable='box')
    ax.text(
        0.04, 0.94, f"p = {panel['p_value']:.3g}",
        transform=ax.transAxes, ha='left', va='top',
        **({} if zorder is None else {'zorder': 5}),
    )
    if row_key == 'd_prime':
        beta = np.dot(panel['x_all'], panel['y_all']) / np.dot(panel['x_all'], panel['x_all'])
        fit_x = np.asarray(limits)
        ax.plot(fit_x, beta * fit_x, color='#0072B2', lw=1.2,
                **({} if zorder is None else {'zorder': 4}))
        ax.text(
            0.04, 0.86, f'beta = {beta:.3f}',
            transform=ax.transAxes, ha='left', va='top', color='#0072B2',
            **({} if zorder is None else {'zorder': 5}),
        )
    if row_index == 0:
        ax.set_title(cohort)
    if column_index == 0:
        ax.set_ylabel(f"{config['label']}\nAfter ablation")
    if row_index == n_rows - 1:
        ax.set_xlabel('Before ablation')
    sns.despine(ax=ax)


def save_figure(fig, output_path):
    fig.tight_layout(h_pad=1.1, w_pad=1.0)
    fig.savefig(output_path, bbox_inches='tight', transparent=True, dpi=300)
    plt.close(fig)
    print(f'saved {output_path}')
    return output_path


def plot_summary(cohort_data, output_dir, row_keys, output_name, figsize):
    fig, axes = plt.subplots(len(row_keys), 2, figsize=figsize)
    for row_index, row_key in enumerate(row_keys):
        config = ROW_CONFIG[row_key]
        for column_index, cohort in enumerate(COHORT_DIRS):
            ax = axes[row_index, column_index]
            panel = cohort_data[cohort][row_key]
            ax.plot(
                panel['x_all'], panel['y_all'],
                linestyle='none', marker='.', markersize=0.35,
                alpha=0.1, color='#E88DA5', rasterized=True,
            )
            ax.plot(
                panel['x_significant'], panel['y_significant'],
                linestyle='none', marker='.', markersize=0.45,
                alpha=0.1, color='black', rasterized=True,
            )
            style_axis(ax, panel, row_key, config, row_index, column_index,
                       len(row_keys), cohort)
    return save_figure(fig, output_dir / output_name)


def plot_hexbin_summary(
    cohort_data, output_dir, row_keys, output_name, figsize, gridsize=90, bins='log',
    power_gamma=None, nonsignificant_cmap=PINK_HEX_CMAP, significant_cmap=BLACK_HEX_CMAP,
    mincnt=1, nonsignificant_mincnt=None, significant_mincnt=None,
    add_colorbars=False, color_vmin=None, color_vmax=None,
    colorbar_label='Cells / hex',
    nonsignificant_alpha=None, significant_alpha=None,
    nonsignificant_scatter=False, nonsignificant_markersize=0.45,
    nonsignificant_on_top=False, show_nonsignificant=True,
    all_cell_rows=None,
):
    all_cell_rows = set() if all_cell_rows is None else set(all_cell_rows)
    fig, axes = plt.subplots(len(row_keys), 2, figsize=figsize)

    for row_index, row_key in enumerate(row_keys):
        config = ROW_CONFIG[row_key]
        limits = config['limits']
        extent = (*limits, *limits)
        for column_index, cohort in enumerate(COHORT_DIRS):
            ax = axes[row_index, column_index]
            panel = cohort_data[cohort][row_key]
            nonsignificant_zorder = 2 if nonsignificant_on_top else 1
            significant_zorder = 1 if nonsignificant_on_top else 2
            if not show_nonsignificant:
                nonsignificant_hex = None
            elif nonsignificant_scatter:
                ax.plot(
                    panel['x_nonsignificant'], panel['y_nonsignificant'],
                    linestyle='none', marker='.',
                    markersize=nonsignificant_markersize,
                    color='#FF00FF', alpha=nonsignificant_alpha,
                    rasterized=True, zorder=nonsignificant_zorder,
                )
                nonsignificant_hex = None
            else:
                nonsignificant_hex = ax.hexbin(
                    panel['x_nonsignificant'], panel['y_nonsignificant'],
                    gridsize=gridsize, extent=extent, bins=bins,
                    norm=None if power_gamma is None else PowerNorm(gamma=power_gamma),
                    mincnt=1,
                    cmap=nonsignificant_cmap, alpha=nonsignificant_alpha,
                    linewidths=0, rasterized=True, zorder=nonsignificant_zorder,
                )
            density_x = panel['x_all'] if row_key in all_cell_rows else panel['x_significant']
            density_y = panel['y_all'] if row_key in all_cell_rows else panel['y_significant']
            significant_hex = ax.hexbin(
                density_x, density_y,
                gridsize=gridsize, extent=extent, bins=bins,
                norm=None if power_gamma is None else PowerNorm(gamma=power_gamma),
                mincnt=1,
                cmap=significant_cmap, alpha=significant_alpha,
                linewidths=0, rasterized=True, zorder=significant_zorder,
            )
            nonsignificant_threshold = (
                mincnt if nonsignificant_mincnt is None else nonsignificant_mincnt
            )
            significant_threshold = (
                mincnt if significant_mincnt is None else significant_mincnt
            )
            density_layers = [(significant_hex, significant_threshold)]
            if nonsignificant_hex is not None:
                density_layers.insert(0, (nonsignificant_hex, nonsignificant_threshold))
            for collection, threshold in density_layers:
                if threshold > 1:
                    counts = collection.get_array()
                    keep = counts >= threshold
                    collection.set_array(counts[keep])
                    collection.set_offsets(collection.get_offsets()[keep])

            if add_colorbars:
                count_arrays = [
                    collection.get_array()
                    for collection, _ in density_layers
                    if collection.get_array().size
                ]
                max_count = max(np.max(counts) for counts in count_arrays)
                norm_vmin = significant_threshold if color_vmin is None else color_vmin
                norm_vmax = max_count if color_vmax is None else color_vmax
                if power_gamma is not None:
                    shared_norm = PowerNorm(gamma=power_gamma, vmin=norm_vmin, vmax=norm_vmax)
                elif bins == 'log':
                    shared_norm = LogNorm(vmin=norm_vmin, vmax=norm_vmax)
                else:
                    shared_norm = Normalize(vmin=norm_vmin, vmax=norm_vmax)
                if nonsignificant_hex is not None:
                    nonsignificant_hex.set_norm(shared_norm)
                significant_hex.set_norm(shared_norm)
                colorbar_source = (
                    significant_hex if significant_hex.get_array().size else nonsignificant_hex
                )
                colorbar = fig.colorbar(colorbar_source, ax=ax, fraction=0.04, pad=0.025)
                colorbar.set_label(colorbar_label, fontsize=7)
                colorbar.ax.tick_params(labelsize=7, length=2)

            style_axis(ax, panel, row_key, config, row_index, column_index,
                       len(row_keys), cohort, zorder=True)
    return save_figure(fig, output_dir / output_name)


def main():
    args = parse_args()
    sns.set(style='ticks', font_scale=1.0)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    cohort_data = load_all(args.data_root)

    no_abs_rows = ['baseline_r', 'd_prime', 'normoxia_dff']
    plot_summary(cohort_data, out, list(ROW_CONFIG), 'NEMO_ablation_summary_scatter.pdf', (6.5, 19))
    plot_summary(cohort_data, out, no_abs_rows, 'NEMO_ablation_summary_scatter_no_abs.pdf', (6.5, 8.5))

    # (output name, figsize, plot_hexbin_summary keyword arguments)
    hexbin_variants = [
        ('hexbin_no_abs', (6.5, 8.5), {}),
        ('hexbin_linear_no_abs', (6.5, 8.5), dict(
            bins=None, nonsignificant_cmap='Reds', significant_cmap='Greys')),
        ('hexbin_sqrt_no_abs', (6.5, 8.5), dict(
            bins=None, power_gamma=0.5,
            nonsignificant_cmap='Reds', significant_cmap='Greys')),
        ('hexbin_sqrt_colorbars_no_abs', (7.5, 8.5), dict(
            bins=None, power_gamma=0.5,
            nonsignificant_cmap='Reds', significant_cmap='Greys', add_colorbars=True)),
        ('hexbin_sqrt_colorbars_min100_no_abs', (7.5, 8.5), dict(
            bins=None, power_gamma=0.5,
            nonsignificant_cmap='Reds', significant_cmap='Greys',
            mincnt=100, add_colorbars=True)),
        ('hexbin_log_colorbars_10_1000_no_abs', (7.5, 8.5), dict(
            bins='log', nonsignificant_cmap='Reds', significant_cmap='Greys',
            mincnt=10, add_colorbars=True, color_vmin=10, color_vmax=1000)),
        ('hexbin_log_magenta_nonsig100_no_abs', (7.5, 8.5), dict(
            bins='log', nonsignificant_cmap=MAGENTA_HEX_CMAP, significant_cmap='Greys',
            nonsignificant_mincnt=100, significant_mincnt=10,
            add_colorbars=True, color_vmin=10, color_vmax=1000,
            colorbar_label='Significant cells / hex')),
        ('hexbin_log_magenta_nonsig10_no_abs', (7.5, 8.5), dict(
            bins='log', nonsignificant_cmap=MAGENTA_HEX_CMAP, significant_cmap='Greys',
            nonsignificant_mincnt=10, significant_mincnt=10,
            add_colorbars=True, color_vmin=10, color_vmax=1000,
            colorbar_label='Significant cells / hex',
            nonsignificant_alpha=0.3, significant_alpha=1.0)),
        ('hexbin_log_nonsig_scatter_no_abs', (7.5, 8.5), dict(
            bins='log', significant_cmap='Greys', significant_mincnt=10,
            add_colorbars=True, color_vmin=10, color_vmax=1000,
            colorbar_label='Significant cells / hex',
            nonsignificant_alpha=0.3, significant_alpha=1.0,
            nonsignificant_scatter=True, nonsignificant_markersize=0.45)),
        ('hexbin_log_magenta_nonsig_on_top_no_abs', (7.5, 8.5), dict(
            bins='log', nonsignificant_cmap=MAGENTA_HEX_CMAP, significant_cmap='Greys',
            nonsignificant_mincnt=10, significant_mincnt=10,
            add_colorbars=True, color_vmin=10, color_vmax=1000,
            colorbar_label='Significant cells / hex',
            nonsignificant_alpha=0.3, significant_alpha=1.0,
            nonsignificant_on_top=True)),
        ('hexbin_log_magenta_nonsig100_on_top_no_abs', (7.5, 8.5), dict(
            bins='log', nonsignificant_cmap=MAGENTA_HEX_CMAP, significant_cmap='Greys',
            nonsignificant_mincnt=100, significant_mincnt=10,
            add_colorbars=True, color_vmin=10, color_vmax=1000,
            colorbar_label='Significant cells / hex',
            nonsignificant_alpha=0.3, significant_alpha=1.0,
            nonsignificant_on_top=True)),
        ('hexbin_log_significant_only_no_abs', (7.5, 8.5), dict(
            bins='log', significant_cmap='Greys', significant_mincnt=10,
            add_colorbars=True, color_vmin=10, color_vmax=1000,
            colorbar_label='Significant cells / hex',
            significant_alpha=1.0, show_nonsignificant=False)),
        ('hexbin_log_significant_with_all_normoxia_no_abs', (7.5, 8.5), dict(
            bins='log', significant_cmap='Greys', significant_mincnt=10,
            add_colorbars=True, color_vmin=10, color_vmax=1000,
            colorbar_label='Cells / hex',
            significant_alpha=1.0, show_nonsignificant=False,
            all_cell_rows={'normoxia_dff'})),
    ]
    for name, figsize, kwargs in hexbin_variants:
        plot_hexbin_summary(
            cohort_data, out, no_abs_rows,
            f'NEMO_ablation_summary_{name}.pdf', figsize, **kwargs,
        )


if __name__ == '__main__':
    main()
