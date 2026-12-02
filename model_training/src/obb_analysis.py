"""Regenerate training curves and best-epoch summaries without images or inference."""
import csv
import json
from pathlib import Path

from matplotlib.figure import Figure


def training_rows(run):
    path = Path(run) / 'training/results.csv'
    with path.open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        reader.fieldnames = [name.strip() for name in (reader.fieldnames or [])]
        rows = [{key: float(value) for key, value in row.items()} for row in reader]
    required = {'epoch', 'metrics/mAP50(B)', 'metrics/mAP50-95(B)',
                'train/box_loss', 'val/box_loss', 'train/cls_loss', 'val/cls_loss'}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f'Missing training metrics in {path}')
    return sorted(rows, key=lambda row: row['epoch'])


def analyze_runs(runs, output):
    runs = [Path(run) for run in runs]
    tables = [training_rows(run) for run in runs]
    summary = []
    for run, rows in zip(runs, tables):
        best = max(rows, key=lambda row: row['metrics/mAP50-95(B)'])
        summary.append({'run': run.name, 'epochs': int(rows[-1]['epoch']),
                        'best_epoch': int(best['epoch']),
                        'best_val_map50_95': best['metrics/mAP50-95(B)'],
                        'val_map50_at_best_epoch': best['metrics/mAP50(B)'],
                        'total_seconds': rows[-1].get('time')})
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    colors = ['#004db3', '#d94000']
    for filename, components, ylabel in [
        ('map', [('metrics/mAP50(B)', 'mAP50'), ('metrics/mAP50-95(B)', 'mAP50–95')], 'Validation mAP'),
        ('box_classification_loss', [('box_loss', 'Box loss'), ('cls_loss', 'Classification loss')], 'Loss')]:
        figure = Figure(figsize=(12, 4.5), layout='constrained')
        axes = figure.subplots(1, 2)
        for ax, (key, title) in zip(axes, components):
            for i, (run, rows) in enumerate(zip(runs, tables)):
                x = [r['epoch'] for r in rows]
                color = colors[i % len(colors)]
                if filename == 'map':
                    ax.plot(x, [r[key] for r in rows], color=color, label=run.name)
                else:
                    for prefix, style in [('train', '-'), ('val', '--')]:
                        ax.plot(x, [r[f'{prefix}/{key}'] for r in rows], style, color=color,
                                label=f'{run.name} — {prefix}')
                ax.set(title=title, xlabel='Epoch', ylabel=ylabel)
                ax.grid(alpha=.25)
            ax.legend(fontsize=6)
        for suffix in ('png', 'pdf'):
            figure.savefig(output / f'{filename}.{suffix}', dpi=180)
    with (output / 'training_summary.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    best = max(summary, key=lambda row: row['best_val_map50_95'])
    (output / 'training_summary.json').write_text(
        json.dumps({'runs': summary, 'selected_by_validation': best['run']}, indent=2), encoding='utf-8')
    print(f"Best validation mAP50-95: {best['best_val_map50_95']:.5f}, epoch {best['best_epoch']}, {best['run']}")
    print(f'Analysis saved in {output}')
    return summary
