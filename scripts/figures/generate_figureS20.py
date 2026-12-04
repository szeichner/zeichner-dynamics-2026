"""Plot the five-metabolite, within-sample TCA aggregate from Table S10."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

archive = Path(__file__).resolve().parents[2]
source = pd.read_csv(archive / 'tables/TableS10_isotopologue_fractions.tsv', sep='\t')
metabolites = ['Cit', 'aKG', 'Suc', 'Fum', 'Mal']
# Fractional labeling is already calculated per sample and repeated on each isotopologue row.
rows = source[(source.isotopologue == 'M+0') & (source.timepoint_hours > 0)
              & source.metabolite.isin(metabolites)]
wide = rows.pivot(index=['substrate', 'timepoint_hours', 'sample_id'],
                  columns='metabolite', values='fractional_13C_labeling')[metabolites]
if wide.isna().any().any():
    raise ValueError('Incomplete post-amendment TCA measurements')
summary = wide.mean(axis=1).groupby(level=['substrate', 'timepoint_hours']).agg(['mean', 'std'])
plt.rcParams['font.family'] = 'Arial'
fig, ax = plt.subplots(figsize=(4.6, 3.7), layout='constrained')
for treatment, label, color, marker in [('GLUCOSE', 'Glucose', '#6B7C2E', 'o'),
                                         ('XYLOSE', 'Xylose', '#C8960C', '^'),
                                         ('CELLULOSE', 'Hemicellulose', '#7B3F6E', 's')]:
    data = summary.loc[treatment]
    ax.plot(data.index, data['mean'], color=color, marker=marker, markeredgecolor='black',
            markeredgewidth=.5, label=label)
    ax.fill_between(data.index, data['mean'] - data['std'], data['mean'] + data['std'],
                    color=color, alpha=.18, linewidth=0)
ax.set_xscale('log')
ax.set_xticks([2, 8, 24, 72, 168, 336, 672], ['2h', '8h', '1d', '3d', '7d', '14d', '28d'])
ax.set_xlabel('Time (log scale)')
ax.set_ylabel('Mean fractional ¹³C labeling')
ax.spines[['top', 'right']].set_visible(False)
ax.legend(frameon=False)
fig.savefig(archive / 'figures/supplementary/FigureS20.png', dpi=400)
