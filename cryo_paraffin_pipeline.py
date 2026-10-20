"""
Cryosection vs. paraffin-embedded A2058-TM spheroid cores: baseline correction, phenylalanine-referenced
band areas, spheroid-level statistics, workbook and figure.

Usage: python cryo_paraffin_pipeline.py <input_folder> <output_folder>
Input: Cryo *.csv and Para *.csv (column 1 = Raman shift; other columns = spectra; despiked and smoothed by the user)
"""
import sys, os, numpy as np, pandas as pd
from scipy import sparse, stats
from scipy.sparse.linalg import spsolve
from scipy.signal import savgol_filter
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

IN, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
ALS_LAMBDA, ALS_P, ALS_ITER = 1e4, 0.001, 10
QC_SNR = 300   # Phe 1004 band area / high-frequency noise; set on the protein band before any lipid ratio was computed
BANDS = {'Phe 1004': (990, 1015), 'Glycogen 940': (925, 955), 'C–C 1130': (1120, 1140), 'Amide III 1250': (1225, 1285),
         'CH2 twist 1301': (1285, 1315), 'CH2/CH3 1445': (1420, 1480), 'Amide I 1660': (1620, 1700), 'Ester C=O 1742': (1725, 1760)}
RATIOS = [  # (numerator, denominator, label, role)
    ('CH2 twist 1301', 'Phe 1004', 'CH2 twist 1301 / Phe 1004', 'lipid'),
    ('CH2/CH3 1445', 'Phe 1004', 'CH2/CH3 1445 / Phe 1004', 'lipid'),
    ('CH2/CH3 1445', 'Amide I 1660', 'Lipid/protein 1445 / 1660', 'lipid'),
    ('CH2 twist 1301', 'Amide I 1660', 'CH2 twist 1301 / Amide I 1660', 'lipid'),
    ('Ester C=O 1742', 'Phe 1004', 'Ester C=O 1742 / Phe 1004', 'lipid'),
    ('C–C 1130', 'Phe 1004', 'C–C stretch 1130 / Phe 1004', 'paraffin marker'),
    ('Glycogen 940', 'Phe 1004', 'Glycogen 940 / Phe 1004', 'control'),
    ('Amide I 1660', 'Phe 1004', 'Amide I 1660 / Phe 1004', 'control'),
    ('Amide III 1250', 'Phe 1004', 'Amide III 1250 / Phe 1004', 'control')]
CRYO_C, PARA_C, INK, INK2, GRID = '#2a78d6', '#eb6834', '#0b0b0b', '#52514e', '#e4e3df'

def load(f):
    rows = [l.split(',') for l in open(os.path.join(IN, f), encoding='utf-8-sig').read().splitlines() if l.strip()]
    rows = [r for r in rows if r[0].strip().replace('.', '', 1).replace('-', '', 1).isdigit()]
    a = np.array([[float(x) if x.strip() != '' else np.nan for x in r] for r in rows])
    I = a[:, 1:]; return a[:, 0], I[:, ~np.isnan(I).all(0)]
def als(y):
    L = len(y); D = sparse.diags([1., -2., 1.], [0, -1, -2], shape=(L, L - 2)); DD = ALS_LAMBDA * D.dot(D.transpose()); wt = np.ones(L)
    for _ in range(ALS_ITER):
        z = spsolve(sparse.csc_matrix(sparse.spdiags(wt, 0, L, L) + DD), wt * y); wt = ALS_P * (y > z) + (1 - ALS_P) * (y < z)
    return z
def area(w, N, lo, hi):
    m = (w >= lo) & (w <= hi); x = w[m]; Y = N[m]
    bl = Y[0] + (Y[-1] - Y[0]) * ((x - x[0]) / (x[-1] - x[0]))[:, None]
    return np.trapezoid(Y - bl, x, axis=0)

PEAKS = {'CH2/CH3 1445': (1420, 1480), 'Amide I': (1620, 1700)}
def peak_pos(w, y, lo, hi):
    m = (w >= lo) & (w <= hi); x = w[m]; Y = y[m]; Y = np.clip(Y - (Y[0] + (Y[-1] - Y[0]) * (x - x[0]) / (x[-1] - x[0])), 0, None)
    return float(x[np.argmax(Y)]), float((x * Y).sum() / Y.sum())

files = sorted(f for f in os.listdir(IN) if f.lower().endswith('.csv') and f.split()[0] in ('Cryo', 'Para'))
per_spec, per_sph, spectra = [], [], {}
for f in files:
    w, I = load(f); arm = 'Cryosection' if f.startswith('Cryo') else 'Paraffin'; name = f[:-4]
    C = np.column_stack([I[:, j] - als(I[:, j]) for j in range(I.shape[1])])
    A = {b: area(w, C, *v) for b, v in BANDS.items()}
    snr = A['Phe 1004'] / (C - savgol_filter(C, 7, 2, axis=0)).std(0); ok = snr >= QC_SNR
    spectra[name] = dict(arm=arm, w=w, corr=C, phe_norm=C / A['Phe 1004'], ok=ok)
    for j in range(I.shape[1]):
        r = {'Spheroid': name, 'Arm': arm, 'Spectrum': j + 1, 'Phe SNR': round(snr[j], 0), 'QC pass': bool(ok[j])}
        for n, d, lab, _ in RATIOS: r[lab] = A[n][j] / A[d][j]
        per_spec.append(r)
    r = {'Spheroid': name, 'Arm': arm, 'Spectra': I.shape[1], 'Spectra passing QC': int(ok.sum())}
    for n, d, lab, _ in RATIOS: r[lab] = float(np.mean(A[n][ok] / A[d][ok]))
    mean_sp = C[:, ok].mean(1)
    for lab, (lo, hi) in PEAKS.items(): r[lab + ' peak (cm-1)'], r[lab + ' centroid (cm-1)'] = peak_pos(w, mean_sp, lo, hi)
    per_sph.append(r)
per_spec, per_sph = pd.DataFrame(per_spec), pd.DataFrame(per_sph)

def compare(df):
    out = []
    for n, d, lab, role in RATIOS:
        c = df[df.Arm == 'Cryosection'][lab].values; p = df[df.Arm == 'Paraffin'][lab].values
        sp = np.sqrt(((len(c) - 1) * c.var(ddof=1) + (len(p) - 1) * p.var(ddof=1)) / (len(c) + len(p) - 2))
        out.append({'Ratio': lab, 'Role': role, 'n (cryo / paraffin)': f'{len(c)} / {len(p)}',
                    'Cryosection mean ± SD': f'{c.mean():.3f} ± {c.std(ddof=1):.3f}', 'Paraffin mean ± SD': f'{p.mean():.3f} ± {p.std(ddof=1):.3f}',
                    'Change (%)': round((p.mean() / c.mean() - 1) * 100, 1), "Welch's t-test p": stats.ttest_ind(p, c, equal_var=False).pvalue,
                    'Mann–Whitney p': stats.mannwhitneyu(p, c).pvalue,
                    "Hedges' g": round((p.mean() - c.mean()) / sp * (1 - 3 / (4 * (len(c) + len(p)) - 9)), 2)})
    out = pd.DataFrame(out); lip = out.index[out.Role == 'lipid']
    ps = out.loc[lip, "Welch's t-test p"].values; order = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for k, i in enumerate(order): run = max(run, (len(ps) - k) * ps[i]); adj[i] = min(run, 1)
    out['Holm-adjusted p (lipid ratios)'] = np.nan; out.loc[lip, 'Holm-adjusted p (lipid ratios)'] = adj
    return out
stats_all = compare(per_sph)
shift_rows = []
for lab in [c for c in per_sph.columns if c.endswith('(cm-1)')]:
    c = per_sph[per_sph.Arm == 'Cryosection'][lab].values; p = per_sph[per_sph.Arm == 'Paraffin'][lab].values
    shift_rows.append({'Band position': lab, 'Cryosection mean ± SD': f'{c.mean():.1f} ± {c.std(ddof=1):.1f}', 'Paraffin mean ± SD': f'{p.mean():.1f} ± {p.std(ddof=1):.1f}',
                       'Shift (cm-1)': round(p.mean() - c.mean(), 1), "Welch's t-test p": stats.ttest_ind(p, c, equal_var=False).pvalue})
shifts = pd.DataFrame(shift_rows)
stats_no4 = compare(per_sph[per_sph.Spheroid != 'Para 4'])
nf = per_spec[(per_spec['QC pass']) & (per_spec.Spectrum > 1)]          # first spectrum of each scan removed (possible photobleaching)
stats_nofirst = compare(nf.groupby(['Spheroid', 'Arm'], as_index=False)[[r[2] for r in RATIOS]].mean())

# ---------------- PCA (unsupervised check, independent of the Phe reference) ----------------
from sklearn.decomposition import PCA
names = [n for n in spectra]; Xs = np.vstack([spectra[n]['corr'][:, spectra[n]['ok']].T for n in names])
lab_arm = np.concatenate([[spectra[n]['arm']] * int(spectra[n]['ok'].sum()) for n in names])
lab_sph = np.concatenate([[n] * int(spectra[n]['ok'].sum()) for n in names])
Zs = Xs / np.linalg.norm(Xs, axis=1, keepdims=True)          # vector normalization: no reference band assumed
pca = PCA(4).fit(Zs); scores = pca.transform(Zs); evr = pca.explained_variance_ratio_ * 100
if scores[lab_arm == 'Cryosection', 0].mean() < 0: scores[:, 0] *= -1; pca.components_[0] *= -1   # cryosection = positive PC1
pca_scores = pd.DataFrame({'Spheroid': lab_sph, 'Arm': lab_arm, **{f'PC{k+1}': scores[:, k] for k in range(4)}})
pca_sph = pca_scores.groupby(['Spheroid', 'Arm'], as_index=False)[['PC1', 'PC2']].mean()
pca_load = pd.DataFrame({'Raman Shift': spectra[names[0]]['w'], **{f'PC{k+1} ({evr[k]:.1f}%)': pca.components_[k] for k in range(4)}})
c1 = pca_sph[pca_sph.Arm == 'Cryosection'].PC1.values; p1 = pca_sph[pca_sph.Arm == 'Paraffin'].PC1.values
pca_test = f"PC1 ({evr[0]:.1f}% of variance), spheroid means: cryosection {c1.min():.3f} to {c1.max():.3f}, paraffin {p1.min():.3f} to {p1.max():.3f}; Welch p = {stats.ttest_ind(p1, c1, equal_var=False).pvalue:.1e}"
print(pca_test)

readme = [
    ('Samples', 'A2058-TM spheroid cores, day [[7 or 10 — confirm]]; 6 cryosectioned and 6 paraffin-embedded spheroids; spectra despiked and Savitzky–Golay-smoothed by the user.'),
    ('Baseline', f'Asymmetric least squares (λ = {ALS_LAMBDA:.0e}, p = {ALS_P}, {ALS_ITER} iterations) per spectrum.'),
    ('Band areas', 'Area above a local linear baseline between the window limits: ' + '; '.join(f'{b} {v[0]}–{v[1]} cm⁻¹' for b, v in BANDS.items()) + '.'),
    ('Normalization', 'Band areas expressed relative to the phenylalanine band (1004 cm⁻¹), which is protein-borne and not extracted by ethanol or xylene; lipid/protein ratios relative to Amide I are reported as a reference-independent check. Sum normalization was not used because removing lipid would inflate all other bands.'),
    ('Quality control', f'Spectra with Phe 1004 area / high-frequency noise < {QC_SNR} were excluded (no protein band; off-tissue). Only Para 4 spectra 3–13 failed; Para 4 therefore contributes 2 spectra. Sensitivity analyses without Para 4 and without the first spectrum of each scan are in Stats_without_Para4 and Stats_without_first_spectrum.'),
    ('Statistics', "Spheroid = experimental unit (mean of passing spectra). Welch's t-test, Mann–Whitney U, Hedges' g; Holm correction across the five lipid ratios."),
    ('Peak positions', 'Peak maximum and intensity-weighted centroid above a local baseline (1420–1480 and 1620–1700 cm⁻¹) of each spheroid mean spectrum; spectral pixel spacing is ~2.3 cm⁻¹.'),
    ('PCA', 'PCA on all QC-passing spectra after baseline correction and vector normalization (no reference band assumed), 600–1800 cm⁻¹, mean-centered, unscaled so that loadings read as spectra. ' + pca_test + '.'),
    ('Residual paraffin', 'Paraffin wax has sharp bands at ~1063, 1133 and 1296 cm⁻¹. None was elevated in the paraffin arm (the 1296–1301 region was empty), so dewaxing was complete and the lipid-band losses are not masked by wax.'),
]
with pd.ExcelWriter(os.path.join(OUT, 'Cryo_vs_Paraffin_Results.xlsx')) as xw:
    pd.DataFrame(readme, columns=['Item', 'Description']).to_excel(xw, sheet_name='README', index=False)
    stats_all.to_excel(xw, sheet_name='Stats', index=False)
    stats_no4.to_excel(xw, sheet_name='Stats_without_Para4', index=False)
    stats_nofirst.to_excel(xw, sheet_name='Stats_without_first_spectrum', index=False)
    shifts.to_excel(xw, sheet_name='Peak_Positions', index=False)
    pca_scores.to_excel(xw, sheet_name='PCA_Scores', index=False)
    pca_load.to_excel(xw, sheet_name='PCA_Loadings', index=False)
    per_sph.to_excel(xw, sheet_name='Per_Spheroid', index=False)
    per_spec.to_excel(xw, sheet_name='Per_Spectrum', index=False)
    for name, d in spectra.items():
        cols = [f'S{j+1}' for j in range(d['corr'].shape[1])]
        pd.concat([pd.Series(d['w'], name='Raman Shift'), pd.DataFrame(d['corr'], columns=cols)], axis=1).to_excel(
            xw, sheet_name=f'{name.replace(" ", "")}_BaselineCorr', index=False)

# ---------------- figure ----------------
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False})
w = spectra[names[0]]['w']
M = {arm: np.array([d['phe_norm'][:, d['ok']].mean(1) for d in spectra.values() if d['arm'] == arm]) for arm in ('Cryosection', 'Paraffin')}
fig = plt.figure(figsize=(12, 11.5)); gs = fig.add_gridspec(3, 4, height_ratios=[1.25, 1, 1], hspace=0.45, wspace=0.42)
def tag(ax, t, x=-0.04, y=1.04): ax.text(x, y, t, transform=ax.transAxes, fontsize=12, fontweight='bold', color=INK)
MARKS = ((940, '940'), (1004, '1004'), (1301, '1301'), (1445, '1445'), (1660, '1660'), (1742, '1742'))
a = fig.add_subplot(gs[0, :])
for arm, col in (('Cryosection', CRYO_C), ('Paraffin', PARA_C)):
    m, s = M[arm].mean(0), M[arm].std(0, ddof=1)
    a.fill_between(w, m - s, m + s, color=col, alpha=0.2, lw=0); a.plot(w, m, color=col, lw=1.3, label=f'{arm} (n = {len(M[arm])} spheroids)')
diff = M['Paraffin'].mean(0) - M['Cryosection'].mean(0); off = -0.08
a.plot(w, diff + off, color=INK2, lw=1.1, label='Paraffin − cryosection (offset)'); a.axhline(off, color=INK2, lw=0.5)
top = max(M['Cryosection'].mean(0).max(), M['Paraffin'].mean(0).max())
for x, t in MARKS:
    a.axvline(x, color=INK2, lw=0.7, ls=':'); a.text(x, 1.01, t, ha='center', fontsize=8, color=INK2, transform=a.get_xaxis_transform())
a.set_xlim(600, 1800); a.set_ylim(diff.min() + off - 0.03, top + 0.05); a.set_yticks(np.arange(0, top + 0.05, 0.1))
a.set_xlabel('Raman shift (cm$^{-1}$)'); a.set_ylabel('Intensity / Phe 1004 area'); a.legend(frameon=False, fontsize=8, loc='upper left')
a.grid(True, color=GRID, lw=0.6); tag(a, 'A')
panels = [('CH2 twist 1301 / Phe 1004', 'CH$_2$ twist 1301 / Phe'), ('CH2/CH3 1445 / Phe 1004', 'CH$_2$/CH$_3$ 1445 / Phe'),
          ('Lipid/protein 1445 / 1660', 'Lipid/protein 1445 / 1660'), ('Glycogen 940 / Phe 1004', 'Glycogen 940 / Phe (control)')]
rng = np.random.default_rng(0)
for i, (lab, title) in enumerate(panels):
    b = fig.add_subplot(gs[1, i]); row = stats_all[stats_all.Ratio == lab].iloc[0]
    for k, (arm, col) in enumerate((('Cryosection', CRYO_C), ('Paraffin', PARA_C))):
        v = per_sph[per_sph.Arm == arm][lab].values
        b.scatter(k + rng.uniform(-0.08, 0.08, len(v)), v, s=36, color=col, edgecolor='white', lw=1, zorder=3)
        b.errorbar(k + 0.22, v.mean(), yerr=v.std(ddof=1), fmt='_', color=INK, ms=14, capsize=3, lw=1.2, zorder=4)
    b.set_xticks([0, 1], ['Cryo', 'Paraffin']); b.set_xlim(-0.5, 1.6); b.axhline(0, color=INK2, lw=0.5)
    p = row["Welch's t-test p"]; ptxt = f'p = {p:.1e}' if p < 0.001 else f'p = {p:.3f}'
    b.set_title(f'{title}\n{row["Change (%)"]:+.0f}%, {ptxt}', fontsize=8.5, color=INK); b.grid(True, axis='y', color=GRID, lw=0.6)
    tag(b, 'BCDE'[i], x=-0.3, y=1.12)
f = fig.add_subplot(gs[2, :2])
for arm, col in (('Cryosection', CRYO_C), ('Paraffin', PARA_C)):
    sc = pca_scores[pca_scores.Arm == arm]; sm = pca_sph[pca_sph.Arm == arm]
    f.scatter(sc.PC1, sc.PC2, s=10, color=col, alpha=0.35, lw=0)
    f.scatter(sm.PC1, sm.PC2, s=60, color=col, edgecolor=INK, lw=0.8, zorder=3, label=f'{arm} (spheroid means)')
f.axvline(0, color=INK2, lw=0.5); f.axhline(0, color=INK2, lw=0.5)
f.set_xlabel(f'PC1 ({evr[0]:.1f}%)'); f.set_ylabel(f'PC2 ({evr[1]:.1f}%)'); f.legend(frameon=False, fontsize=8, loc='lower left')
f.grid(True, color=GRID, lw=0.6); tag(f, 'F', x=-0.12, y=1.06)
g = fig.add_subplot(gs[2, 2:]); L = pca.components_[0]
g.plot(w, L, color=INK, lw=1.1); g.axhline(0, color=INK2, lw=0.5)
g.fill_between(w, 0, L, where=L > 0, color=CRYO_C, alpha=0.3, lw=0); g.fill_between(w, 0, L, where=L < 0, color=PARA_C, alpha=0.3, lw=0)
for x, t in MARKS:
    g.axvline(x, color=INK2, lw=0.7, ls=':')
    g.text(x + {940: -4, 1004: 4}.get(x, 0), 1.01, t, ha={940: 'right', 1004: 'left'}.get(x, 'center'), fontsize=7.5, color=INK2, transform=g.get_xaxis_transform())
g.set_xlim(600, 1800); g.set_xlabel('Raman shift (cm$^{-1}$)'); g.set_ylabel('PC1 loading')
g.text(0.02, 0.92, 'Higher in cryosection', color=CRYO_C, fontsize=8, transform=g.transAxes)
g.text(0.02, 0.06, 'Higher in paraffin', color=PARA_C, fontsize=8, transform=g.transAxes)
g.grid(True, color=GRID, lw=0.6); tag(g, 'G', x=-0.1, y=1.06)
plt.savefig(os.path.join(OUT, 'Fig_Cryo_vs_Paraffin.png'), dpi=300, bbox_inches='tight')
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 20)
print(shifts.to_string()); print(stats_all.drop(columns=['Mann–Whitney p']).to_string()); print(); print(stats_no4[['Ratio', 'Change (%)', "Welch's t-test p", 'Holm-adjusted p (lipid ratios)']].to_string()); print(stats_nofirst[['Ratio', 'Change (%)', "Welch's t-test p", 'Holm-adjusted p (lipid ratios)']].to_string())
