import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('curve', type=Path)
    parser.add_argument('diagnostics', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    curve = json.loads(args.curve.read_text())
    diagnostics = json.loads(args.diagnostics.read_text())
    steps = (10, 25, 50)
    records = [curve[f'7168_step{step}'] for step in steps]
    base = 100 * curve['base']['correct'] / curve['base']['total']
    fig, panels = plt.subplots(1, 3, figsize=(12, 3.8), layout='constrained')
    arm_styles = (('adam', 'AdamW', '#276085', 'o'), ('graft', 'Grafting', '#ae4b2d', 's'))
    for arm, label, color, marker in arm_styles:
        accuracy = [100 * row[arm]['correct'] / row[arm]['total'] for row in records]
        gpu_hours = [diagnostics['checkpoints'][str(step)][arm]['resources']['allocated_gpu_hours_to_save']
                     for step in steps]
        panels[0].plot(steps, accuracy, marker=marker, color=color, label=label)
        panels[1].plot(gpu_hours, accuracy, marker=marker, color=color)
    for ax in panels[:2]:
        ax.axhline(base, color='0.45', linestyle='--', linewidth=1, label='Base')
        ax.set_ylabel('AIME accuracy (%)')
    panels[0].legend(loc='best', fontsize=8)
    panels[0].set_xlabel('Training updates')
    panels[0].set_title('Accuracy by checkpoint', loc='left')
    panels[1].set_xlabel('Cumulative GPU-hours')
    panels[1].set_title('Accuracy by training cost', loc='left')

    comparisons = [record['graft_minus_adam'] for record in records]
    effects = [100 * pair['delta'] for pair in comparisons]
    intervals = [[100 * (pair['delta'] - pair['ci95'][0]) for pair in comparisons],
                 [100 * (pair['ci95'][1] - pair['delta']) for pair in comparisons]]
    panels[2].axhline(0, color='0.45', linestyle='--', linewidth=1)
    panels[2].errorbar(steps, effects, yerr=intervals, marker='s', capsize=4, color=arm_styles[1][2])
    panels[2].set_xlabel('Training updates')
    panels[2].set_ylabel('Grafting − AdamW (pp)')
    panels[2].set_title('Paired accuracy difference', loc='left')
    for ax in (panels[0], panels[2]):
        ax.set_xticks(steps)
    for ax in panels:
        ax.grid(alpha=.22)
    fig.savefig(args.output, dpi=170)


if __name__ == '__main__':
    main()
