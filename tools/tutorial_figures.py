"""Result plots appended to the six synthetic, stepwise tutorials."""

FIGURES = {
    "01_extract": (
        """import matplotlib.pyplot as plt
from ov_radiomics.plot_style import COLORS, style_axes
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), constrained_layout=True)
frame = result.features
for ax, column, title, unit, color in [
    (axes[0], 'original_firstorder_Mean', 'Mean intensity', 'Synthetic intensity units', COLORS['primary']),
    (axes[1], 'original_shape_basic_Volume_mm3', 'ROI volume', 'Volume (mm³)', COLORS['secondary']),
]:
    values = frame[column]
    bars = ax.bar(frame['ID'], values, width=0.58, color=color, zorder=2)
    ax.bar_label(bars, fmt='%g', padding=3, color=COLORS['ink'])
    ax.margins(y=0.18)
    ax.set(xlabel='Synthetic sample', ylabel=unit, title=title)
    style_axes(ax)
fig.savefig(output/'extraction-results.png', dpi=180, facecolor='white')
plt.close(fig)"""
    ),
    "03_multiclass_regression": (
        """import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ov_radiomics.plot_style import COLORS, SEQUENTIAL, style_axes
fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), constrained_layout=True)
for task in ('multiclass', 'regression'):
    saved = json.loads((output/task/'training.json').read_text(encoding='utf-8'))
    predictions = rad.PredictionTable(saved['models'][0]['predictions']).aggregate_patients().dataframe
    truth = task_data(task)[0][['patient_id', 'target']].drop_duplicates('patient_id')
    heldout = predictions.loc[predictions['group']=='test'].merge(truth, on='patient_id', validate='one_to_one')
    assert len(heldout)>0 and heldout['target'].notna().all()
    if task == 'multiclass':
        classes = task_data(task)[2]
        predicted = np.asarray(classes)[heldout[['probability::'+str(c) for c in classes]].to_numpy().argmax(axis=1)]
        confusion = pd.crosstab(heldout['target'], predicted).reindex(index=classes, columns=classes, fill_value=0)
        image = axes[0].imshow(confusion.to_numpy(), cmap=SEQUENTIAL, vmin=0, interpolation='nearest')
        for y in range(len(classes)):
            for x in range(len(classes)):
                count = int(confusion.iloc[y, x])
                text_color = 'white' if image.norm(count) > 0.60 else COLORS['ink']
                axes[0].text(x, y, str(count), color=text_color, ha='center', va='center')
        axes[0].set(xticks=range(len(classes)), xticklabels=classes, yticks=range(len(classes)), yticklabels=classes,
                    xlabel='Predicted class', ylabel='Observed class', title='Classification · patient counts')
        style_axes(axes[0])
        axes[0].grid(False)
    else:
        axes[1].scatter(heldout['target'], heldout['prediction'], s=40, color=COLORS['primary'],
                        edgecolor='white', linewidth=0.6, zorder=3)
        bounds = [min(heldout['target'].min(), heldout['prediction'].min()), max(heldout['target'].max(), heldout['prediction'].max())]
        axes[1].plot(bounds, bounds, linestyle='--', color=COLORS['neutral'], label='Identity')
        axes[1].set(xlabel='Observed (synthetic units)', ylabel='Predicted (synthetic units)',
                    title='Regression · held-out patients', aspect='equal')
        style_axes(axes[1])
        axes[1].legend(frameon=False)
fig.savefig(output/'task-results.png', dpi=180, facecolor='white')
plt.close(fig)"""
    ),
    "04_regions_delta_habitat": (
        """import matplotlib.pyplot as plt
from ov_radiomics.plot_style import CATEGORICAL, COLORS, style_axes
labels = habitat.predict(training)['cluster'].to_numpy()
fig, ax = plt.subplots(figsize=(5.8, 4.3), constrained_layout=True)
markers = ['o', 's', '^', 'D']
for index, cluster in enumerate(sorted(set(labels))):
    points = training.loc[labels==cluster]
    ax.scatter(points['intensity_a'], points['intensity_b'], label='Cluster '+str(cluster),
               color=CATEGORICAL[index % len(CATEGORICAL)], marker=markers[index % len(markers)],
               s=32, alpha=0.85, linewidth=0.4, edgecolor='white', zorder=2)
centers = habitat.centers_
ax.scatter(centers['intensity_a'], centers['intensity_b'], marker='X', s=100, color=COLORS['ink'],
           edgecolor='white', linewidth=0.8, label='Fitted centers', zorder=3)
ax.set(xlabel='Synthetic intensity a', ylabel='Synthetic intensity b', title='Local habitat clusters')
style_axes(ax)
ax.legend(frameon=False, loc='best')
fig.savefig(output/'local-habitat.png', dpi=180, facecolor='white')
plt.close(fig)"""
    ),
}
