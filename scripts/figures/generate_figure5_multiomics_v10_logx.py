#!/usr/bin/env python3
"""
Figure 5 v10 — Multiomics coupling + conceptual model — LOG X-AXIS variant.

Panels A–C use true log-scale x-axis (hours).
Panels D–E (conceptual model) remain as-is (schematic, not data-driven axes).

Output: figures/main/Figure5.png
"""

import os, warnings
from io import BytesIO
from PIL import Image
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
from matplotlib.gridspec import GridSpec
from scipy.stats import spearmanr

warnings.filterwarnings('ignore')

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
PROGRAM_FILE = os.path.join(BASE, 'data/derived/kmeans_program_assignments.tsv')
CO2_FILE = os.path.join(BASE, 'data/co2/sugar_experiment_CO2_mgC_withJarInfo.csv')
QSIP_FILE = os.path.join(BASE, 'data/qSIP/output/qsip_community_incorporation_efficiency.tsv')
LABELING_FILE = os.path.join(BASE, 'data/derived/metabolite_fractional_labeling.tsv')
OUT_DIR = os.path.join(BASE, 'figures/main')
os.makedirs(OUT_DIR, exist_ok=True)

FF = 'Arial'
MM = 1 / 25.4

OLIVE = '#6B7C2E'; LIGHT_GREEN = '#A2C060'; PLUM = '#7B3F6E'
TEAL = '#2A9D8F'; CORAL = '#E76F51'; GOLD = '#C8960C'

C_GROWTH = '#000000'
C_TRANSCRIPT = '#888888'
C_METAB = '#457B9D'
C_CO2 = '#C0392B'

METAB_TO_METAT = {0.08: 2, 0.33: 8, 1: 24, 2: 72, 7: 168, 14: 336, 28: 672}
MONO_HOURS = [2, 8, 24, 72, 168, 336]
MONO_LABELS = ['2h', '8h', '1d', '3d', '7d', '14d']
HEMI_HOURS = [2, 8, 24, 72, 168, 336, 672]
HEMI_LABELS = ['2h', '8h', '1d', '3d', '7d', '14d', '28d']

TREAT_SG = {'GLUCOSE': 'MONOMER', 'XYLOSE': 'MONOMER', 'CELLULOSE': 'HEMICELLULOSE'}
PROG_ORDER = ['P_EARLY_MONO', 'P_LATE_MONO', 'P_HEMI']

def minmax(vals):
    arr = np.array(vals, dtype=float)
    mn, mx = np.nanmin(arr), np.nanmax(arr)
    if mx == mn:
        return np.full_like(arr, 0.5)
    return (arr - mn) / (mx - mn)

# ============================================================================
# Load data
# ============================================================================
print("Loading programs...")
assign = pd.read_csv(PROGRAM_FILE, sep='\t')
lfc_cols = [c for c in assign.columns if c.startswith('MONOMER_') or c.startswith('HEMICELLULOSE_')]
progs = {}
for prog in PROG_ORDER:
    progs[prog] = assign[assign.mnemonic == prog][lfc_cols].mean(axis=0)

print("Loading CO2 and computing normalized excess 13C rates...")
R_VPDB = 0.0112372
C13_ADDED_MG = {'glucose': 5.155555556, 'xylose': 1.785119563, 'cellulose': 8.888888889}
RATE_CFG = {
    1: (1, 1), 2: (2, 2), 4: (4, 3), 8: (8, 4), 24: (24, 24),
    72: (72, 1), 168: (168, 1), 336: (336, 1), 672: (672, 1),
}

co2_raw = pd.read_csv(CO2_FILE)
co2_raw.columns = co2_raw.columns.str.strip()
co2_raw = co2_raw.rename(columns={
    'δ13CVPDB (‰)': 'delta13C', 'time point': 'time_h',
    'Converted CO2 (mg)': 'co2_mg', 'grams in jar': 'soil_g',
})
co2_raw['R_ratio'] = R_VPDB * (1 + co2_raw['delta13C'] / 1000)
co2_raw['F'] = co2_raw['R_ratio'] / (1 + co2_raw['R_ratio'])
F_baseline = co2_raw[co2_raw['treatment'].isin(['basal', 'control'])]['F'].mean()

co2_by_treat = {}
for treat in ['glucose', 'xylose', 'cellulose']:
    tdf = co2_raw[co2_raw['treatment'] == treat]
    c13_added = C13_ADDED_MG[treat]
    tp_rates = {}
    for nom_tp, (use_t, dt_h) in RATE_CFG.items():
        sub = tdf[tdf['time_h'] == use_t]
        if len(sub) == 0:
            continue
        rates = []
        for _, row in sub.iterrows():
            excess_F = row['F'] - F_baseline
            flux_per_g = (excess_F * row['co2_mg'] * 1000) / dt_h / row['soil_g']
            added_per_g = c13_added * 1000 / row['soil_g']
            rates.append(flux_per_g / added_per_g)
        tp_rates[nom_tp] = np.mean(rates)
    co2_by_treat[treat] = tp_rates

print("Loading qSIP...")
qsip = pd.read_csv(QSIP_FILE, sep='\t')
qsip_lookup = {}
for _, row in qsip.iterrows():
    key = (row['marker'], row['treatment'])
    qsip_lookup.setdefault(key, {})[int(row['timepoint'])] = float(row['weighted_mean_EAF'])

print("Loading metabolomics...")
labeling = pd.read_csv(LABELING_FILE, sep='\t')
def load_metab(treat, met):
    rows = labeling[(labeling.treatment == treat) & (labeling.metabolite == met)]
    return rows.set_index('timepoint_hours').mean_fractional_labeling.to_dict()

def load_tca_agg(treat):
    agg = {}
    for met in ['Cit', 'aKG', 'Suc', 'Fum', 'Mal']:
        md = load_metab(treat, met)
        for t, v in md.items():
            agg.setdefault(t, []).append(v)
    return {t: np.mean(v) for t, v in agg.items()}

naa_g = load_metab('GLUCOSE', 'NAA')
suc_g = load_metab('GLUCOSE', 'Suc')
asp_g = load_metab('GLUCOSE', 'Asp')
tca_h = load_tca_agg('CELLULOSE')

# Colors for panel A metabolites
C_NAA = OLIVE     # NAA in program color (olive green)
C_SUC = C_METAB   # Succinate in standard metabolite blue

# ============================================================================
# Helpers — modified for log x-axis
# ============================================================================
def gather_and_normalize_logx(signals, hours_list):
    """Like gather_and_normalize but returns actual hour values as positions."""
    results = []
    for name, raw, color, ls, marker in signals:
        if isinstance(raw, dict):
            vals, positions = [], []
            for h in hours_list:
                if h in raw and not np.isnan(raw[h]):
                    vals.append(raw[h]); positions.append(float(h))
            if not vals:
                results.append((name, [], [], color, ls, marker)); continue
            results.append((name, positions, minmax(vals).tolist(), color, ls, marker))
        else:
            vals, positions = [], []
            for i, v in enumerate(raw):
                if not np.isnan(v): vals.append(v); positions.append(float(hours_list[i]))
            if not vals:
                results.append((name, [], [], color, ls, marker)); continue
            results.append((name, positions, minmax(vals).tolist(), color, ls, marker))
    return results

def style_panel_logx(ax, hours_list, labels, title, letter):
    ax.set_xscale('log')
    ax.set_xticks(hours_list)
    ax.set_xticklabels(labels, fontsize=9, fontfamily=FF)
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xlim(1.5, hours_list[-1] * 1.3)
    ax.set_ylabel('Normalized signal (0\u20131)', fontsize=9, fontfamily=FF)
    ax.set_ylim(-0.05, 1.15)
    ax.set_xlabel('Time (log$_{10}$ scale)', fontsize=9, fontfamily=FF)
    ax.set_title(title, fontsize=11, fontweight='bold', fontfamily=FF, pad=6)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.tick_params(direction='out', length=3, width=0.8, labelsize=8)
    ax.text(-0.17, 0.99, letter, transform=ax.transAxes, fontsize=12,
            fontweight='bold', va='top', fontfamily=FF)

# ============================================================================
# Build signals for panels A-C
# ============================================================================
p1_lfc = {h: progs['P_EARLY_MONO'][f'MONOMER_t{h}'] for h in MONO_HOURS}
p2_lfc = {h: progs['P_LATE_MONO'][f'MONOMER_t{h}'] for h in MONO_HOURS}
p3_lfc = {h: progs['P_HEMI'][f'HEMICELLULOSE_t{h}'] for h in HEMI_HOURS}
bact_g = qsip_lookup.get(('16S', 'Glucose'), {})
bact_h = qsip_lookup.get(('16S', 'Hemicellulose'), {})
its_g = qsip_lookup.get(('ITS', 'Glucose'), {})
co2_g = co2_by_treat.get('glucose', {})
co2_c = co2_by_treat.get('cellulose', {})

sigA = [('16S ¹³C assimilation', bact_g, C_GROWTH, '-', '^'),
        ('Transcription (LFC)', p1_lfc, C_TRANSCRIPT, '-', 'o'),
        ('NAA labeling', naa_g, C_NAA, ':', 'P'),
        ('Succinate labeling', suc_g, C_SUC, ':', 's'),
        ('$^{13}$C-CO$_2$ rate', co2_g, C_CO2, '--', 'D')]

sigB = [('ITS ¹³C assimilation', its_g, C_GROWTH, '-', '^'),
        ('Transcription (LFC)', p2_lfc, C_TRANSCRIPT, '-', 'o'),
        ('Metabolite labeling', asp_g, C_METAB, ':', 's')]

sigC = [('16S ¹³C assimilation', bact_h, C_GROWTH, '-', '^'),
        ('Transcription (LFC)', p3_lfc, C_TRANSCRIPT, '-', 'o'),
        ('Metabolite labeling', tca_h, C_METAB, ':', 's'),
        ('$^{13}$C-CO$_2$ rate', co2_c, C_CO2, '--', 'D')]

# ============================================================================
# Panels A–C are generated from the archive data. D–E use the manuscript artwork.
fig = plt.figure(figsize=(8.4, 3.35))
gs_top = GridSpec(1, 3, figure=fig, wspace=0.52,
                  left=0.09, right=0.98, top=0.87, bottom=0.28)

# ---- Panel A — LOG X-AXIS ----
ax_a = fig.add_subplot(gs_top[0, 0])
for name, pos, nv, color, ls, marker in gather_and_normalize_logx(sigA, MONO_HOURS):
    if pos: ax_a.plot(pos, nv, color=color, linestyle=ls, marker=marker,
                      linewidth=2.0, markersize=6, markeredgecolor='black',
                      markeredgewidth=0.4, zorder=3, label=name, clip_on=False)
style_panel_logx(ax_a, MONO_HOURS, MONO_LABELS, 'P1: monomer assimilation (glucose)', 'A')
ax_a.set_title('P1: monomer assimilation (glucose)', fontsize=11, fontweight='bold',
               fontfamily=FF, pad=6, color=OLIVE)
# Metabolite annotations for panel A
ax_a.text(0.98, 0.52, 'NAA', fontsize=8, fontfamily=FF, color=C_NAA, fontweight='bold',
          ha='right', va='bottom', transform=ax_a.transAxes,
          bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=1), zorder=10)
ax_a.text(0.98, 0.38, 'Succinate', fontsize=8, fontfamily=FF, color=C_SUC, fontweight='bold',
          ha='right', va='bottom', transform=ax_a.transAxes,
          bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=1), zorder=10)

# ---- Panel B — LOG X-AXIS ----
ax_b = fig.add_subplot(gs_top[0, 1])
for name, pos, nv, color, ls, marker in gather_and_normalize_logx(sigB, MONO_HOURS):
    if pos: ax_b.plot(pos, nv, color=color, linestyle=ls, marker=marker,
                      linewidth=2.0, markersize=6, markeredgecolor='black',
                      markeredgewidth=0.4, zorder=3, label=name, clip_on=False)
style_panel_logx(ax_b, MONO_HOURS, MONO_LABELS, 'P2: late succession (glucose)', 'B')
ax_b.set_title('P2: late succession (glucose)', fontsize=11, fontweight='bold',
               fontfamily=FF, pad=6, color=LIGHT_GREEN)
# Metabolite annotation for panel B
ax_b.text(0.98, 0.38, 'Aspartate', fontsize=8, fontfamily=FF, color=C_SUC, fontweight='bold',
          ha='right', va='bottom', transform=ax_b.transAxes,
          bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=1), zorder=10)

# ---- Panel C — LOG X-AXIS ----
ax_c = fig.add_subplot(gs_top[0, 2])
for name, pos, nv, color, ls, marker in gather_and_normalize_logx(sigC, HEMI_HOURS):
    if pos: ax_c.plot(pos, nv, color=color, linestyle=ls, marker=marker,
                      linewidth=2.0, markersize=6, markeredgecolor='black',
                      markeredgewidth=0.4, zorder=3, label=name, clip_on=False)
# No gray band — removed per request
style_panel_logx(ax_c, HEMI_HOURS, HEMI_LABELS, 'P3: hemicellulose community', 'C')
ax_c.set_title('P3: hemicellulose community', fontsize=11, fontweight='bold',
               fontfamily=FF, pad=6, color=PLUM)
# Metabolite annotation for panel C
ax_c.text(0.98, 0.38, 'TCA aggregate', fontsize=8, fontfamily=FF, color=C_SUC, fontweight='bold',
          ha='right', va='bottom', transform=ax_c.transAxes,
          bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=1), zorder=10)

# ---- Shared legend ----
legend_handles = [
    Line2D([0], [0], color=C_GROWTH, linestyle='-', marker='^', markersize=5,
           markeredgecolor='black', markeredgewidth=0.3, linewidth=1.5, label='¹³C assimilation (qSIP EAF)'),
    Line2D([0], [0], color=C_TRANSCRIPT, linestyle='-', marker='o', markersize=5,
           markeredgecolor='black', markeredgewidth=0.3, linewidth=1.5, label='Transcription (LFC)'),
    Line2D([0], [0], color=C_NAA, linestyle=':', marker='P', markersize=5,
           markeredgecolor='black', markeredgewidth=0.3, linewidth=1.5, label='NAA labeling'),
    Line2D([0], [0], color=C_SUC, linestyle=':', marker='s', markersize=5,
           markeredgecolor='black', markeredgewidth=0.3, linewidth=1.5,
           label='Succinate/Asp/TCA labeling'),
    Line2D([0], [0], color=C_CO2, linestyle='--', marker='D', markersize=5,
           markeredgecolor='black', markeredgewidth=0.3, linewidth=1.5,
           label='$^{13}$C-CO$_2$ rate'),
]
fig.legend(handles=legend_handles, fontsize=9, loc='center',
           ncol=5, frameon=True, framealpha=0.95, edgecolor='#CCCCCC', fancybox=False,
           bbox_to_anchor=(0.51, 0.045), handletextpad=0.3, columnspacing=0.8)

# ============================================================================
with BytesIO() as buffer:
    fig.savefig(buffer, format='png', dpi=400, bbox_inches='tight', pad_inches=0.08)
    buffer.seek(0)
    plots = Image.open(buffer).convert('RGB')
plt.close(fig)
artwork = Image.open(os.path.join(os.path.dirname(__file__), 'artwork', 'Figure5_conceptual_panels.png'))
height = round(plots.height * artwork.width / plots.width)
plots = plots.resize((artwork.width, height), Image.Resampling.LANCZOS)
figure = Image.new('RGB', (artwork.width, height + artwork.height), 'white')
figure.paste(plots, (0, 0))
figure.paste(artwork, (0, height))
figure.save(os.path.join(OUT_DIR, 'Figure5.png'))
