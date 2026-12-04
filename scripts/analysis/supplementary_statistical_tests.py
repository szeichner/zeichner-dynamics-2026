"""Rebuild the supplementary statistical report from the submission archive."""
import os
from itertools import permutations
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, mannwhitneyu, kruskal, chi2_contingency, rankdata

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
QSIP_DIR = os.path.join(BASE, 'data', 'qSIP')
DERIVED_DIR = os.path.join(BASE, 'data', 'derived')
TABLES_DIR = os.path.join(BASE, 'tables')

MONO_HOURS = [2, 8, 24, 72, 168, 336]
HEMI_HOURS = [2, 8, 24, 72, 168, 336, 672]
N_BOOT = 2000

results = []

def add(test_id, claim, test_name, statistic, p_value, p_adj, n, significant, notes=''):
    if str(p_value) == '0.00e+00':
        p_value = '<1e-300'
    if p_value != '' and not str(p_value).startswith('<'):
        decision = float(p_adj if p_adj != '' else p_value)
        significant = 'YES' if decision < 0.05 else 'NO'
    results.append({
        'test_id': test_id, 'claim': claim, 'test_name': test_name,
        'statistic': statistic, 'p_value': p_value, 'p_adjusted': p_adj,
        'n': n, 'significant': significant, 'notes': notes
    })

print("Loading data...")
# ============================================================================
qsip = pd.read_csv(os.path.join(QSIP_DIR, 'output/qsip_community_incorporation_efficiency.tsv'), sep='\t')
asv_eaf = pd.read_csv(os.path.join(QSIP_DIR, 'output/qsip_per_treatment_timepoint_EAF.tsv'), sep='\t')
coords = pd.read_csv(os.path.join(DERIVED_DIR, 'bc_pcoa_coords.tsv'), sep='\t')
assign = pd.read_csv(os.path.join(DERIVED_DIR, 'kmeans_program_assignments.tsv'), sep='\t')
subcat = pd.read_csv(os.path.join(TABLES_DIR, 'TableS9_program_subcategory_assignments.tsv'), sep='\t')
corr_df = pd.read_csv(os.path.join(TABLES_DIR, 'program_metabolite_exact_spearman_full.csv'))

# ============================================================================
print("A. qSIP tests...")
# ============================================================================

# A1. Weighted vs unweighted EAF at 72h glucose (bootstrap)
sub_a1 = asv_eaf[(asv_eaf.marker == '16S') & (asv_eaf.treatment_label == 'Glucose') & (asv_eaf.timepoint == 72)]
# Align signed estimates to read counts pooled over all fractions in these harvests.
inputs = os.path.join(QSIP_DIR, 'input', '16S')
samples = pd.read_csv(os.path.join(inputs, 'z16S_sample_metadata.txt'), sep='\t')
fractions = samples.query("isotopolog == 'GLUCOSE_xylose' and time == '72hrs'").sample_id
counts = pd.read_csv(os.path.join(inputs, 'z16S_table_5x5.txt'), sep='\t', index_col=0)
reads = counts[fractions].sum(axis=1).loc[sub_a1.feature_id].to_numpy()
eaf = sub_a1.EAF.to_numpy()
if sub_a1.feature_id.duplicated().any() or not np.isfinite(eaf).all() or reads.sum() <= 0:
    raise ValueError('Invalid ASV estimates or abundance weights')
weighted = np.average(eaf, weights=reads)
unweighted = eaf.mean()
reference = qsip.query("marker == '16S' and treatment == 'Glucose' and timepoint == 72").iloc[0]
np.testing.assert_allclose([weighted, unweighted],
                           [reference.weighted_mean_EAF, reference.unweighted_mean_EAF], atol=1e-6)
rng = np.random.RandomState(42)
ratios = []
tail_count = 0
for _ in range(N_BOOT):
    index = rng.randint(len(eaf), size=len(eaf))
    w = np.average(eaf[index], weights=reads[index])
    u = eaf[index].mean()
    ratios.append(w / u)
    tail_count += int(w <= u)
lo, hi = np.percentile(ratios, [2.5, 97.5])
add('A1', 'Weighted versus unweighted 16S EAF at day 3 under glucose',
    'Paired ASV percentile bootstrap', f'W/U ratio={weighted/unweighted:.5f}', '', '',
    len(eaf), '', f'W={weighted:.7f}, U={unweighted:.7f}. ASV-composition uncertainty.')
results[-1].update(ci_low=lo, ci_high=hi, bootstrap_tail_fraction=tail_count/N_BOOT,
                   bootstrap_tail_count=tail_count, bootstrap_resamples=N_BOOT, seed=42)

# A2. Fungal onset timing (Mann-Whitney, onset vs preceding timepoint)
onset_tests = [('Glucose', 72, 24, 'Glucose ITS EAF across ASVs, 72 vs 24 h'),
               ('Xylose', 168, 72, 'Xylose ITS EAF across ASVs, 168 vs 72 h'),
               ('Hemicellulose', 336, 168, 'Hemicellulose ITS EAF across ASVs, 336 vs 168 h')]
for i, (treat, tp_onset, tp_prev, claim) in enumerate(onset_tests):
    a_onset = asv_eaf[(asv_eaf.marker=='ITS') & (asv_eaf.treatment_label==treat) & (asv_eaf.timepoint==tp_onset)]['EAF'].values
    a_prev = asv_eaf[(asv_eaf.marker=='ITS') & (asv_eaf.treatment_label==treat) & (asv_eaf.timepoint==tp_prev)]['EAF'].values
    U, p = mannwhitneyu(a_onset, a_prev, alternative='greater')
    add(f'A2{chr(97+i)}', claim, 'Mann-Whitney U (one-sided)', f'U={U:.0f}',
        f'{p:.2e}', '', f'{len(a_onset)} vs {len(a_prev)}',
        'YES' if p < 0.05 else 'NO')

# A3. Fungal 95% CI excluding zero
print("  Computing fungal 95% CI analysis...")
for treat in ['Glucose', 'Xylose', 'Hemicellulose']:
    sub_q = qsip[(qsip.marker=='ITS') & (qsip.treatment==treat)].sort_values('timepoint')
    for _, row in sub_q.iterrows():
        tp = int(row['timepoint'])
        sub_a = asv_eaf[(asv_eaf.marker=='ITS') & (asv_eaf.treatment_label==treat) & (asv_eaf.timepoint==tp)]
        vals = sub_a['EAF'].values
        if len(vals) < 3: continue
        boot = np.array([vals[rng.randint(0, len(vals), size=len(vals))].mean() for _ in range(N_BOOT)])
        sem = np.std(boot, ddof=1)
        ci_lo = row['unweighted_mean_EAF'] - 1.96 * sem
        ci_hi = row['unweighted_mean_EAF'] + 1.96 * sem
        sig = ci_lo > 0
        tp_label = {2:'2h',8:'8h',24:'1d',72:'3d',168:'7d',336:'14d',672:'28d'}[tp]
        add(f'A3_{treat[:3]}_{tp}', f'ITS {treat} {tp_label}: EAF > 0',
            'ASV bootstrap normal-approximation 95% CI', f'EAF={row["unweighted_mean_EAF"]:.4f}',
            '', '', len(vals), 'YES' if sig else 'NO',
            f'95% CI [{ci_lo:.4f}, {ci_hi:.4f}]')

# ============================================================================
print("B. PCoA tests...")
# ============================================================================
mono_peak = coords[(coords.treatment.isin(['GLUCOSE','XYLOSE'])) &
                    (coords.time_hours.isin([72, 168]))].PCo1.values
ctrl_pco1 = coords[coords.treatment == 'control'].PCo1.values
mono_2h = coords[(coords.treatment.isin(['GLUCOSE','XYLOSE'])) &
                  (coords.time_hours == 2)].PCo1.values

U_bc, p_bc = mannwhitneyu(mono_peak, ctrl_pco1, alternative='greater')
add('B1', 'Monomer PCo1 peak (3-7d) vs control',
    'Mann-Whitney U (one-sided)', f'U={U_bc:.0f}, mean_peak={np.mean(mono_peak):.3f}',
    f'{p_bc:.2e}', '', f'{len(mono_peak)} vs {len(ctrl_pco1)}', 'YES')

U_b2, p_b2 = mannwhitneyu(mono_peak, mono_2h, alternative='greater')
add('B2', 'Monomer PCo1 peak vs own 2h baseline',
    'Mann-Whitney U (one-sided)', f'U={U_b2:.0f}',
    f'{p_b2:.2e}', '', f'{len(mono_peak)} vs {len(mono_2h)}', 'YES')

# ============================================================================
print("C. Program characterization...")
# ============================================================================
mono_cols = [f'MONOMER_t{h}' for h in MONO_HOURS]
hemi_cols = [f'HEMICELLULOSE_t{h}' for h in HEMI_HOURS]
all_lfc_cols = mono_cols + hemi_cols

# C1. Variance explained
all_data = assign[all_lfc_cols].values
grand_mean = all_data.mean(axis=0)
ss_total = np.sum((all_data - grand_mean)**2)
ss_within = 0
for prog in ['P_EARLY_MONO', 'P_LATE_MONO', 'P_HEMI']:
    sub = assign[assign.mnemonic == prog][all_lfc_cols].values
    ss_within += np.sum((sub - sub.mean(axis=0))**2)
r2 = (ss_total - ss_within) / ss_total
pseudo_f = ((ss_total - ss_within) / 2) / (ss_within / (len(assign) - 3))
add('C1', 'Variance in log2 fold changes across k=3 programs',
    'Pseudo-F (k-means)', f'R2={r2:.3f}, F={pseudo_f:.1f}',
    '', '', len(assign), '', 'Within-/between-group sums of squares on archived uncentered log2 fold changes, using final k=3 assignments.')

# C2. Kruskal-Wallis at each monomer timepoint
centered = assign[all_lfc_cols].sub(assign[all_lfc_cols].mean(axis=1), axis=0)
tp_labels = ['2h','8h','1d','3d','7d','14d']
for i, h in enumerate(MONO_HOURS):
    p1v = centered[assign.mnemonic=='P_EARLY_MONO'][f'MONOMER_t{h}'].values
    p2v = centered[assign.mnemonic=='P_LATE_MONO'][f'MONOMER_t{h}'].values
    p3v = centered[assign.mnemonic=='P_HEMI'][f'MONOMER_t{h}'].values
    H, p_kw = kruskal(p1v, p2v, p3v)
    add(f'C2_{tp_labels[i]}', f'Programs differ at {tp_labels[i]} (monomer)',
        'Kruskal-Wallis', f'H={H:.1f}', f'{p_kw:.2e}', '',
        f'{len(p1v)}+{len(p2v)}+{len(p3v)}', 'YES')

# C3. Pairwise at 3d
p1_3d = assign[assign.mnemonic=='P_EARLY_MONO']['MONOMER_t72'].values
p2_3d = assign[assign.mnemonic=='P_LATE_MONO']['MONOMER_t72'].values
p3_3d = assign[assign.mnemonic=='P_HEMI']['MONOMER_t72'].values
for name, a, b in [('P1>P2', p1_3d, p2_3d), ('P1>P3', p1_3d, p3_3d), ('P2>P3', p2_3d, p3_3d)]:
    U, p = mannwhitneyu(a, b, alternative='greater')
    add(f'C3_{name}', f'{name} at 3d monomer', 'Mann-Whitney U (one-sided)',
        f'U={U:.0f}', f'{p:.2e}', '', f'{len(a)} vs {len(b)}', 'YES')

# C4. Peak timing distribution
peak_groups = []
for prog in ['P_EARLY_MONO', 'P_LATE_MONO', 'P_HEMI']:
    sub = assign[assign.mnemonic == prog]
    peak_idx = sub[mono_cols].values.argmax(axis=1)
    peak_groups.append([MONO_HOURS[i] for i in peak_idx])
H_peak, p_peak = kruskal(*peak_groups)
add('C4', 'Programs differ in peak timing (monomer)',
    'Kruskal-Wallis', f'H={H_peak:.1f}', f'{p_peak:.2e}', '', len(assign),
    'YES', ', '.join(f'P{i} median={np.median(group):g}h' for i, group in enumerate(peak_groups, 1)))

# C5. Functional subcategory composition
all_cats = sorted(set(subcat['subcategory'].unique()))
ct = pd.DataFrame(0, index=['P_EARLY_MONO','P_LATE_MONO','P_HEMI'], columns=all_cats)
for prog in ct.index:
    vc = subcat[subcat.mnemonic == prog]['subcategory'].value_counts()
    for cat, count in vc.items():
        ct.loc[prog, cat] = count
chi2, p_chi, dof, _ = chi2_contingency(ct.values)
add('C5', 'Programs have distinct functional composition',
    'Chi-square', f'chi2={chi2:.1f}, dof={dof}', f'{p_chi:.2e}', '',
    len(subcat), 'YES')

# C6. Domain composition
domains = pd.read_csv(os.path.join(DERIVED_DIR, 'ko_domain_classification.tsv'), sep='\t')
domain_groups = assign[['ko_id', 'mnemonic']].merge(domains[['ko_id', 'domain']],
                                                      on='ko_id', validate='one_to_one', how='left')
if domain_groups.domain.isna().any():
    raise ValueError('Missing SD6 domain assignments')
ct_d = pd.crosstab(domain_groups.mnemonic, domain_groups.domain)
chi2_d, p_d, dof_d, _ = chi2_contingency(ct_d.values)
add('C6', 'Programs have distinct domain composition',
    'Chi-square', f'chi2={chi2_d:.1f}, dof={dof_d}', f'{p_d:.2e}', '',
    len(domains), 'YES')

# ============================================================================
print("D. Program-metabolite correlations...")
# ============================================================================
for test_id, program, metabolite in [('D1', 'P1', 'NAA'), ('D2', 'P1', 'Suc'), ('D3', 'P2', 'Asp')]:
    row, = corr_df[(corr_df.program == program) & (corr_df.metabolite == metabolite)
                   & (corr_df.treatment == 'GLUCOSE')].itertuples(index=False)
    add(test_id, f'{program} x {row.metabolite_name} (glucose)', 'Spearman, two-sided exact permutation',
        f'rho={row.rho}', row.exact_P, row.BH_P_all_tests, row.n,
        'YES' if row.BH_P_all_tests < 0.05 else 'NO',
        f'SD7, {row.n_perms} permutations. Significance uses BH across all 85 tests.')

its = qsip.query("marker == 'ITS' and treatment == 'Glucose'").set_index('timepoint')
y = rankdata(its.loc[MONO_HOURS, 'weighted_mean_EAF'])
for tid, label, mnemonic in [('D4', 'P2', 'P_LATE_MONO'), ('D5', 'P1', 'P_EARLY_MONO')]:
    x = rankdata(assign.loc[assign.mnemonic == mnemonic, mono_cols].mean())
    rho = np.corrcoef(x, y)[0, 1]
    null = [np.corrcoef(x, order)[0, 1] for order in permutations(y)]
    p = np.mean(np.abs(null) >= abs(rho) - 1e-12)
    add(tid, f'{label} x fungal weighted EAF (glucose)', 'Spearman, two-sided exact permutation',
        f'rho={rho:.4f}', p, '', len(y), 'YES' if p < 0.05 else 'NO')

# D6. P3 vs time under hemicellulose
p3_lfc_h = [assign[assign.mnemonic=='P_HEMI'][f'HEMICELLULOSE_t{h}'].mean() for h in HEMI_HOURS]
rho_p3t, p_p3t = spearmanr(HEMI_HOURS, p3_lfc_h)
add('D6', 'P3 LFC vs time under hemicellulose',
    'Spearman', f'rho={rho_p3t:.3f}', f'{p_p3t:.4f}', '', 7,
    'NO', 'Temporal trend across harvest means')

# D7. CO2 rate vs time under hemicellulose
rates = pd.read_csv(os.path.join(DERIVED_DIR, 'co2_normalized_13C_flux_rates.tsv'), sep='\t')
co2_means = rates.query("treatment == 'Hemicellulose'").groupby('nominal_tp_h').norm_rate_per_h.mean()
valid_co2 = list(co2_means.loc[HEMI_HOURS].items())
rho_co2, p_co2 = spearmanr([v[0] for v in valid_co2], [v[1] for v in valid_co2])
add('D7', 'CO2 rate increases over time (hemicellulose)',
    'Spearman', f'rho={rho_co2:.3f}', f'{p_co2:.4f}', '', len(valid_co2), 'YES')

# ============================================================================
print("E. Metabolite tests...")
# ============================================================================

# E1. Fumarate/malate dip (3d > 7d) and recovery (14d vs 7d)
s10 = pd.read_csv(os.path.join(TABLES_DIR, 'TableS10_isotopologue_fractions.tsv'), sep='\t')
glucose = s10.query("substrate == 'GLUCOSE' and isotopologue == 'M+0'")
for met, name in [('Fum', 'Fumarate'), ('Mal', 'Malate')]:
    vals = glucose[glucose.metabolite == met].groupby('timepoint_hours').fractional_13C_labeling.apply(list)
    v_3d, v_7d, v_14d = vals.get(72, []), vals.get(168, []), vals.get(336, [])
    if v_3d and v_7d:
        U_dip, p_dip = mannwhitneyu(v_3d, v_7d, alternative='greater')
        add(f'E1_{met}_dip', f'{name} 3d > 7d (glucose)', 'Mann-Whitney U',
            f'U={U_dip:.0f}', f'{p_dip:.4f}', '', f'{len(v_3d)} vs {len(v_7d)}',
            'YES' if p_dip < 0.05 else 'NO')
    if v_7d and v_14d:
        U_rec, p_rec = mannwhitneyu(v_14d, v_7d, alternative='greater')
        add(f'E1_{met}_rec', f'{name} 14d > 7d recovery (glucose)', 'Mann-Whitney U',
            f'U={U_rec:.0f}', f'{p_rec:.4f}', '', f'{len(v_14d)} vs {len(v_7d)}',
            'YES' if p_rec < 0.05 else 'NO',
            'Recovery not significant' if p_rec >= 0.05 else '')

# ============================================================================
print("F. PERMANOVA (from pre-computed results)...")
# ============================================================================
perm_tp = pd.read_csv(os.path.join(DERIVED_DIR, 'permanova_per_timepoint.tsv'), sep='\t')
for _, r in perm_tp.iterrows():
    tp = int(r['timepoint_hours'])
    tp_label = {2:'2h',8:'8h',24:'1d',72:'3d',168:'7d',336:'14d'}[tp]
    add(f'F1_{tp}', f'Monomer vs hemicellulose at {tp_label}',
        'PERMANOVA (9999 perm)', f'F={r["F"]:.2f}, R2={r["R2"]:.3f}',
        r['p_value'], r['padj'],
        int(r['n_total']), 'YES' if r['padj'] < 0.05 else 'NO')

perm_int = pd.read_csv(os.path.join(DERIVED_DIR, 'permanova_treatment_time_interaction.tsv'), sep='\t')
for _, r in perm_int.iterrows():
    add(f'F2_{r["model"]}', 'One-factor PERMANOVA: ' + {'treatment_x_time':'combined treatment and time groups', 'interaction_residual':'interaction estimate by subtraction'}.get(r['model'], r['model']),
        'PERMANOVA', f'F={r["F"]:.2f}, R2={r["R2"]:.3f}' if pd.notna(r['F']) else f'R2={r["R2"]:.3f}',
        f'{r["p"]:.4f}' if pd.notna(r['p']) else '', '', '', 'YES' if pd.notna(r['p']) and r['p'] < 0.05 else '')

# ============================================================================
# Save
# ============================================================================
df = pd.DataFrame(results)
out_path = os.path.join(TABLES_DIR, 'supplementary_statistical_tests_report.tsv')
df.to_csv(out_path + '.tmp', sep='\t', index=False)
os.replace(out_path + '.tmp', out_path)
print(f"\nSaved {len(df)} tests to {out_path}")
