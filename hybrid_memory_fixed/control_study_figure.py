"""Figures for coupling and control studies."""
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np

from control_study import PROTOCOLS
from hybrid_settings import hilbert_basis_label


def plot(report, rows):
    study = report['study']
    if study == 'regime':
        fig = regime_plot(report)
        fig.suptitle(hilbert_basis_label(report.get('base_settings', {})))
        return fig
    cols = 2 if study in ('ratio', 'optimize') else 1
    fig, axes = plt.subplots(1, cols, figsize=(11, 5.2), layout='constrained', squeeze=False)
    if study == 'ratio':
        ratio_plot(axes[0], rows)
    elif study == 'speed':
        speed_plot(axes[0, 0], rows, report['pareto_indices'])
    else:
        optimization_plot(axes[0], report['results'])
    fig.suptitle(hilbert_basis_label(report.get('base_settings', {})))
    return fig


def fidelity_limits(scores):
    lower, upper = 100 * min(scores), 100 * max(scores)
    margin = max(1., .08 * (upper - lower))
    return max(0., lower - margin), min(101., upper + margin)


def ratio_plot(axes, rows):
    groups = {}
    for row in rows:
        key = (row['protocol'], row['g_ac_MHz'], row['duration_scale'], row['variant'])
        groups.setdefault(key, []).append(row)
    for (protocol, ga, scale, variant), group in groups.items():
        label = f'{PROTOCOLS[protocol][0]}, {ga:.4g} MHz'
        if scale != 1:
            label += f', scale {scale:g}'
        if variant != 'evaluated':
            label += f', {variant}'
        group.sort(key=lambda row: row['coupling_ratio'])
        for ax, direction in zip(axes, ('write', 'read')):
            ax.plot([r['coupling_ratio'] for r in group],
                    [100*r[f'{direction}_six_state_mean'] for r in group],
                    marker='o', label=label)
    limits = fidelity_limits([row[f'{direction}_six_state_mean']
                              for row in rows for direction in ('write', 'read')])
    for ax, title in zip(axes, ('Write then store', 'Store then retrieve')):
        ax.set(xlabel=r'Coupling ratio $g_{TC}/g_{AC}$', ylabel='Six-state fidelity (%)',
               title=title, ylim=limits)
        ax.grid(alpha=.25)
    axes[-1].legend(fontsize='small')


def speed_plot(ax, rows, frontier):
    for protocol in dict.fromkeys(row['protocol'] for row in rows):
        group = [row for row in rows if row['protocol'] == protocol]
        color = None
        for variant in dict.fromkeys(row['variant'] for row in group):
            samples = [row for row in group if row['variant'] == variant]
            label = PROTOCOLS[protocol][0]
            if variant != 'evaluated':
                label += f' ({variant})'
            marker = {'baseline': 'x', 'optimized': 'D', 'trial': '.', 'evaluated': 'o'}[variant]
            points = ax.scatter([1000*r['transfer_us'] for r in samples], [100*r['score'] for r in samples],
                                marker=marker, color=color, label=label)
            color = points.get_facecolors()[0]
    front = [rows[i] for i in frontier]
    ax.plot([1000*r['transfer_us'] for r in front], [100*r['score'] for r in front],
            color='black', linestyle='--', marker='+', label='Sampled Pareto frontier')
    ax.set(xlabel='Write + retrieval time (ns)', ylabel='Lower write/read six-state fidelity (%)',
           title='Speed–fidelity comparison', ylim=fidelity_limits([row['score'] for row in rows]))
    ax.grid(alpha=.25)
    ax.legend(loc='upper left', bbox_to_anchor=(1., 1.), fontsize='small')


def optimization_plot(axes, results):
    trace, endpoints = axes
    labels = []
    for i, result in enumerate(results):
        label = PROTOCOLS[result['protocol']][0]
        labels.append(label)
        trials = [(j, t['score']) for j, t in enumerate(result['optimization']['trials'], 1) if 'score' in t]
        trace.plot([j for j, _ in trials], 100*np.maximum.accumulate([s for _, s in trials]),
                   drawstyle='steps-post', marker='.', label=label)
        for direction, offset, color in (('write', -.11, 'C0'), ('read', .11, 'C1')):
            scores = [100*r['directions'][direction]['six_state_mean'] for r in (result['baseline'], result)]
            endpoints.plot([i+offset]*2, scores, color=color, alpha=.55)
            endpoints.scatter(i+offset, scores[0], marker='x', color=color,
                              label=f'{direction.capitalize()} baseline' if i == 0 else None)
            endpoints.scatter(i+offset, scores[1], marker='o', color=color,
                              label=f'{direction.capitalize()} best' if i == 0 else None)
    trace.set(xlabel='Pulse trial', ylabel='Best lower write/read fidelity (%)', title='Joint pulse search')
    trace.grid(alpha=.25)
    if len(labels) > 1:
        trace.legend(fontsize='small')
    scores = [candidate['directions'][direction]['six_state_mean']
              for result in results for candidate in (result['baseline'], result)
              for direction in ('write', 'read')]
    endpoints.set(xticks=range(len(labels)), xticklabels=labels, ylim=fidelity_limits(scores),
                  ylabel='Six-state fidelity (%)', title='Baseline and best settings')
    endpoints.tick_params(axis='x', labelrotation=20)
    endpoints.legend(fontsize='small')


def regime_plot(report):
    cells = report['regimes']
    ratios = sorted({row['coupling_ratio'] for row in cells})
    strengths = sorted({row['g_ac_MHz'] for row in cells})
    protocols = list(cells[0]['protocol_scores'])
    colors = [plt.get_cmap('tab10')(i) for i in range(len(protocols))] + ['#e0e0e0']
    grid = np.empty((len(strengths), len(ratios)), dtype=int)
    fig, ax = plt.subplots(figsize=(10.5, 6), layout='constrained')
    for row in cells:
        x, y = ratios.index(row['coupling_ratio']), strengths.index(row['g_ac_MHz'])
        winners = row['winners']
        grid[y, x] = protocols.index(winners[0]) if len(winners) == 1 else len(protocols)
        if len(cells) <= 100:
            ax.text(x, y, f"{100*row['score']:.1f}%", ha='center', va='center',
                    color='black', bbox=dict(facecolor='white', alpha=.85, edgecolor='none', pad=1.5))
    ax.imshow(grid, origin='lower', aspect='auto', interpolation='nearest',
              cmap=ListedColormap(colors), vmin=-.5, vmax=len(protocols)+.5)
    ax.vlines(np.arange(len(ratios)-1)+.5, -.5, len(strengths)-.5, color='white', linewidth=.6)
    ax.hlines(np.arange(len(strengths)-1)+.5, -.5, len(ratios)-.5, color='white', linewidth=.6)
    # Cells represent sampled settings, with evenly spaced categorical axes.
    for dimension, ticks in ((ax.set_xticks, ratios), (ax.set_yticks, strengths)):
        step = max(1, len(ticks)//12)
        positions = sorted(set(range(0, len(ticks), step)) | {len(ticks)-1})
        dimension(positions, [f'{ticks[i]:.5g}' for i in positions])
    ax.set(xlabel=r'Sampled coupling ratio $g_{TC}/g_{AC}$',
           ylabel=r'Sampled $g_{AC}/(2\pi)$ (MHz)',
           title='Best control protocol by coupling ratio and strength')
    legend = [Patch(facecolor=color, label=PROTOCOLS[key][0]) for color, key in zip(colors, protocols)]
    if np.any(grid == len(protocols)):
        legend.append(Patch(facecolor=colors[-1], label='Tie'))
    ax.legend(handles=legend, loc='upper center', bbox_to_anchor=(.5, -.12), ncols=3, fontsize='small')
    return fig
