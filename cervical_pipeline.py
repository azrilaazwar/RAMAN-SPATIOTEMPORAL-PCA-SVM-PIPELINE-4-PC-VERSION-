"""
Cervical cancer organoid line scans: preprocessing, ALS baseline correction, sum normalization,
and core/shell classification with the 4-PC PCA + linear SVM pipeline
(same model settings as the melanoma GitHub notebook).

Usage:  python cervical_pipeline.py <input_folder> <output_folder>
Input:  Sheet1.csv ... Sheet6.csv  (column 1 = Raman shift, columns 2.. = spectra in scan order).
        Sheets 1-5: cosmic-ray removal and smoothing already applied by the user.
        Sheet6: checked for spikes and smoothed here (Savitzky-Golay), see PRE_SMOOTH.
"""
import sys, os, numpy as np, pandas as pd
from scipy import sparse, stats
from scipy.sparse.linalg import spsolve
from scipy.signal import savgol_filter
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

IN, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)

# ---------------- parameters (all stated in the README sheet) ----------------
SHEETS = {k: f'Sheet{k}.csv' for k in range(1, 7)}
PRE_SMOOTH = {6: (7, 3)}                 # Sheet6 only: Savitzky-Golay window 7 points (~14 cm-1), order 3
PRIMARY = (1, 2, 3, 4, 5)                # Sheet6 excluded from the primary analysis (fixed-pattern artifact)
ALS_LAMBDA, ALS_P, ALS_ITER = 1e4, 0.001, 10
CORE_RHO, SHELL_RHO = 0.4, 0.7           # normalized-radius territories, as in Figure 3
QC_R = 0.90                              # min Pearson r with the median spectrum of the primary organoids
N_PC = 4
STEP_UM = 7.0                            # line-scan step (stated by Azril, 17 Oct 2026)
MANUAL_SCAN = {6: 'manual line scan; part of the organoid showed laser burning'}
TRAIN, TESTS = (1, 2, 3), (4, 5)
CORE_C, SHELL_C = '#2a78d6', '#eb6834'
ORG_C = {1: '#2a78d6', 2: '#eb6834', 3: '#1baf7a', 4: '#eda100', 5: '#e87ba4', 6: '#6250d6'}
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'lines.linewidth': 1.2})

def load(f):
    rows = [l.split(',') for l in open(os.path.join(IN, f)).read().splitlines() if l.strip()]
    rows = [r for r in rows if r[0].replace('.', '', 1).replace('-', '', 1).isdigit()]
    a = np.array([[float(x) if x != '' else np.nan for x in r] for r in rows])
    I = a[:, 1:]; return a[:, 0], I[:, ~np.isnan(I).all(0)]

def als(y, lam=ALS_LAMBDA, p=ALS_P, niter=ALS_ITER):
    """Asymmetric least squares baseline (Eilers & Boelens, 2005)."""
    L = len(y); D = sparse.diags([1., -2., 1.], [0, -1, -2], shape=(L, L - 2))
    DD = lam * D.dot(D.transpose()); wts = np.ones(L)
    for _ in range(niter):
        z = spsolve(sparse.csc_matrix(sparse.spdiags(wts, 0, L, L) + DD), wts * y)
        wts = p * (y > z) + (1 - p) * (y < z)
    return z

def spike_check(I, z_thr=8.0):
    """Flag features present in one spectrum but not in its two scan neighbors (robust z-score)."""
    n = I.shape[1]; R = np.zeros_like(I)
    for j in range(n):
        nb = [k for k in (j - 1, j + 1, j - 2, j + 2) if 0 <= k < n][:2]
        R[:, j] = I[:, j] - np.median(I[:, nb], 1)
    z = R / (np.median(np.abs(R - np.median(R))) * 1.4826)
    return {j + 1: int((z[:, j] > z_thr).sum()) for j in range(n) if (z[:, j] > z_thr).any()}

# ---------------- 1. preprocessing, baseline correction and normalization ----------------
w = load(SHEETS[1])[0]; NW = len(w)
data, spikes = {}, {}
for k, f in SHEETS.items():
    wk, I = load(f)
    assert np.allclose(wk[:NW], w), f'{f}: wavenumber axis differs'
    I = I[:NW]                                # common axis (Sheet6 has 4 extra points beyond 1800.8 cm-1)
    spikes[k] = spike_check(I)
    I_in = I.copy()
    if k in PRE_SMOOTH: I = savgol_filter(I, *PRE_SMOOTH[k], axis=0)
    B = np.column_stack([als(I[:, j]) for j in range(I.shape[1])])
    C = I - B; N = C / C.sum(0, keepdims=True)
    n = I.shape[1]; rho = np.abs(np.arange(n) - (n - 1) / 2) / ((n - 1) / 2)
    data[k] = dict(input=I_in, pre=I, base=B, corr=C, norm=N, rho=rho)
med = np.median(np.hstack([data[k]['norm'] for k in PRIMARY]), 1)
info = []
for k in data:
    d = data[k]; d['r'] = np.array([np.corrcoef(d['norm'][:, j], med)[0, 1] for j in range(d['norm'].shape[1])])
    for j, (rh, r) in enumerate(zip(d['rho'], d['r'])):
        terr = 'Core' if rh <= CORE_RHO + 1e-9 else ('Shell' if rh >= SHELL_RHO - 1e-9 else 'Transition')
        info.append(dict(Organoid=k, Point=j + 1, Position_um=round(j * STEP_UM, 1), rho=round(rh, 3), Territory=terr,
                         QC_r=round(r, 3), QC_pass=bool(r >= QC_R), In_primary=k in PRIMARY))
info = pd.DataFrame(info)

# fine-structure check (features narrower than ~60 cm-1): consistency within and between organoids
def fine(I): return I - savgol_filter(I, 31, 2, axis=0)
fs_mean = {k: fine(data[k]['input'])[:, data[k]['r'] >= 0].mean(1) for k in data}
ref_fs = np.mean([fs_mean[k] for k in PRIMARY], 0)
fs_check = pd.DataFrame([{'Organoid': k,
    'Within-organoid r (median, each spectrum vs organoid mean)': round(np.median([np.corrcoef(fine(data[k]['input'])[:, j], fs_mean[k])[0, 1] for j in range(data[k]['input'].shape[1])]), 2),
    'r with mean of organoids 1–5': round(np.corrcoef(fs_mean[k], ref_fs)[0, 1], 2),
    'Spike check (spectra: flagged pixels)': str(spikes[k]) if spikes[k] else 'none'} for k in data])

org_summary = pd.DataFrame([{'Organoid': k, 'Sheet': SHEETS[k], 'Acquisition': MANUAL_SCAN.get(k, 'automatic line scan'),
    'Spectra': len(g), 'Chord length (µm, points × 7 µm)': round(len(g) * STEP_UM, 0),
    'Spectra failing QC': int((~g.QC_pass).sum()), 'Core / shell / transition': f'{(g.Territory=="Core").sum()} / {(g.Territory=="Shell").sum()} / {(g.Territory=="Transition").sum()}',
    'In primary analysis': 'yes' if k in PRIMARY else 'no'} for k, g in info.groupby('Organoid')])

# ---------------- 2. PCA-SVM ----------------
def dataset(orgs, qc):
    sel = info[(info.Organoid.isin(orgs)) & (info.Territory != 'Transition') & ((info.QC_pass) | (not qc))]
    sel = sel.sort_values(['Territory', 'Organoid', 'Point'])  # same row order as the GitHub notebook
    X = np.array([data[o]['norm'][:, p - 1] for o, p in zip(sel.Organoid, sel.Point)])
    return X, sel.Territory.values, sel

def fit(train, test, qc, npc=N_PC):
    Xtr, ytr, _ = dataset(train, qc); Xte, yte, ste = dataset(test, qc)
    sc = StandardScaler().fit(Xtr); pca = PCA().fit(sc.transform(Xtr))
    Ptr = pca.transform(sc.transform(Xtr))[:, :npc]; Pte = pca.transform(sc.transform(Xte))[:, :npc]
    svm = SVC(kernel='linear', C=1.0, random_state=42)
    cv = cross_val_score(svm, Ptr, ytr, cv=StratifiedKFold(10, shuffle=True, random_state=42))
    svm.fit(Ptr, ytr)
    return dict(sc=sc, pca=pca, svm=svm, Ptr=Ptr, Pte=Pte, ytr=ytr, yte=yte, org_te=ste.Organoid.values,
                cv=cv.mean(), cvsd=cv.std(), train=accuracy_score(ytr, svm.predict(Ptr)),
                test=accuracy_score(yte, svm.predict(Pte)), pred_te=svm.predict(Pte),
                cm_tr=confusion_matrix(ytr, svm.predict(Ptr), labels=['Core', 'Shell']),
                cm_te=confusion_matrix(yte, svm.predict(Pte), labels=['Core', 'Shell']))

def cnt(y): return f'{len(y)} ({(y=="Core").sum()}/{(y=="Shell").sum()})'
summary = []
def add(tag, analysis, r, npc=N_PC, cumvar=''):
    summary.append({'Dataset': tag, 'Analysis': analysis, 'PCs': npc, 'Train spectra (core/shell)': cnt(r['ytr']),
                    'Test spectra (core/shell)': cnt(r['yte']), '10-fold CV accuracy (%)': f'{r["cv"]*100:.1f} ± {r["cvsd"]*100:.1f}',
                    'Training-set accuracy (%)': round(r['train'] * 100, 1), 'Held-out test accuracy (%)': round(r['test'] * 100, 1),
                    'Cumulative variance (%)': cumvar})
for qc, tag in ((True, 'Organoids 1–5, QC-filtered (primary)'), (False, 'Organoids 1–5, all spectra (sensitivity)')):
    for npc in (2, 3, 4, 5):
        r = fit(TRAIN, TESTS, qc, npc)
        add(tag, 'Train 1–3, test 4 + 5 (pooled)', r, npc, round(r['pca'].explained_variance_ratio_[:npc].sum() * 100, 1))
    for t in TESTS: add(tag, f'Train 1–3, test organoid {t}', fit(TRAIN, (t,), qc))
    for t in PRIMARY: add(tag, f'Leave-one-organoid-out: test {t}', fit(tuple(o for o in PRIMARY if o != t), (t,), qc))
tag = 'Including organoid 6, QC-filtered (sensitivity)'
add(tag, 'Train 1–3, test organoid 6', fit(TRAIN, (6,), True))
for t in (1, 2, 3, 4, 5, 6): add(tag, f'Leave-one-organoid-out: test {t}', fit(tuple(o for o in range(1, 7) if o != t), (t,), True))
summary = pd.DataFrame(summary)
M = fit(TRAIN, TESTS, True)  # primary model
def looo_mean(tagname):
    s = summary[(summary.Dataset == tagname) & summary.Analysis.str.startswith('Leave')]
    return s['Held-out test accuracy (%)'].values

# ---------------- 3. local-baseline band-area ratios ----------------
def area(N, lo, hi):
    m = (w >= lo) & (w <= hi); x = w[m]; Y = N[m]
    bl = Y[0] + (Y[-1] - Y[0]) * ((x - x[0]) / (x[-1] - x[0]))[:, None]
    return np.trapezoid(Y - bl, x, axis=0)
BANDS = {'1004': (990, 1015), '940': (925, 955), '1445': (1420, 1480), '1660': (1620, 1700), '1742': (1730, 1755)}
RATIOS = [('1445', '1660', 'Lipid/protein (CH2 1445 / Amide I 1660)'), ('1445', '1004', 'Lipid/Phe (1445 / 1004)'),
          ('1660', '1004', 'Amide I / Phe (1660 / 1004)'), ('940', '1004', 'Glycogen / Phe (940 / 1004)'),
          ('1742', '1004', 'Ester C=O / Phe (1742 / 1004)')]
band_rows = []
for num, den, name in RATIOS:
    c, s = {}, {}
    for k in data:
        A = {b: area(data[k]['norm'], *v) for b, v in BANDS.items()}; R = A[num] / A[den]; ok = data[k]['r'] >= QC_R
        c[k] = R[(data[k]['rho'] <= CORE_RHO) & ok].mean(); s[k] = R[(data[k]['rho'] >= SHELL_RHO) & ok].mean()
    row = {'Ratio (local-baseline band areas)': name}
    for k in data: row[f'O{k} core'] = round(c[k], 3); row[f'O{k} shell'] = round(s[k], 3)
    cc = np.array([c[k] for k in PRIMARY]); ss = np.array([s[k] for k in PRIMARY])
    row['Shell > core (organoids 1–5)'] = f'{int((ss > cc).sum())}/5'
    row['Paired t-test p (organoids 1–5)'] = round(stats.ttest_rel(ss, cc).pvalue, 3)
    band_rows.append(row)
bands = pd.DataFrame(band_rows)

# ---------------- 4. workbook ----------------
fails = info[~info.QC_pass]
fail_txt = '; '.join(f'organoid {o}: points {", ".join(map(str, g.Point))}' for o, g in fails.groupby('Organoid'))
readme = [
    ('Input', 'Sheet1–Sheet6.csv: one line scan per organoid. Sheets 1–5: cosmic-ray removal and smoothing done by the user. Sheet3.txt is identical to Sheet3.csv and was not used. All sheets were cropped to the common axis of Sheet1 (Sheet6 had 4 extra points beyond 1800.8 cm⁻¹).'),
    ('Spectral range', f'{w.min():.1f}–{w.max():.1f} cm⁻¹ (fingerprint region), ~2.05 cm⁻¹ spacing'),
    ('Sheet6 preprocessing', f'Spike check: each spectrum compared with its two scan neighbors (robust z > 8); only spectrum 1 was flagged, over broad regions (~1340, ~1390, 1512–1548 cm⁻¹) that are not cosmic-ray spikes, so it was not interpolated and is removed by QC instead. Smoothing: Savitzky–Golay, window {PRE_SMOOTH[6][0]} points (~14 cm⁻¹), order {PRE_SMOOTH[6][1]} (reduces high-frequency noise to below the Sheet1 level with ~3% loss of the 1004 cm⁻¹ peak height). Heavier smoothing was not used because it removes band intensity without removing the fixed-pattern structure described in Fine_Structure_Check.'),
    ('Line-scan step', f'{STEP_UM:.0f} µm. Chord length = number of points × step (as in the melanoma Methods). Organoid chords are 126–168 µm (see Organoid_Summary).'),
    ('Sheet6 exclusion', 'Sheet6 was acquired as a manual line scan because part of the organoid showed laser burning (the other five were automatic scans). It is excluded from the primary analysis: all 20 spectra share the same fine structure (r = 0.98), which does not match the other five organoids (see Fine_Structure_Check). This pattern is the same width as Raman bands, so smoothing cannot remove it; consistent with the different acquisition and the laser damage. Results including Sheet6 are reported as sensitivity analyses.'),
    ('Baseline', f'Asymmetric least squares (Eilers & Boelens 2005), λ = {ALS_LAMBDA:.0e}, p = {ALS_P}, {ALS_ITER} iterations, applied per spectrum'),
    ('Normalization', 'Each baseline-corrected spectrum divided by the sum of its intensities (as in the melanoma Methods)'),
    ('Territories', f'Normalized radius ρ = |i − i_c| / ((n − 1)/2) from point order along each scan; core ρ ≤ {CORE_RHO}, shell ρ ≥ {SHELL_RHO}, transition excluded from classification. Assumes each scan runs edge to edge through the organoid center.'),
    ('Quality control', f'Spectra with Pearson r < {QC_R} against the median spectrum of organoids 1–5 are excluded ({len(fails)} spectra: {fail_txt}). The threshold was set after inspecting organoids 1–4 but before running the classifier.'),
    ('Classifier', f'StandardScaler → PCA fitted on the training organoids only → first {N_PC} PCs → linear SVM (C = 1). Identical settings to the melanoma GitHub notebook.'),
    ('Validation', 'Primary: model trained on organoids 1–3 and tested on organoids 4 and 5 (each, and pooled). Leave-one-organoid-out across organoids 1–5. Stratified 10-fold CV (shuffle, random_state = 42) and training-set accuracy reported for every model.'),
    ('Notebook files', 'Cervical_Core.xlsx and Cervical_Shell.xlsx (organoids 1–5, QC-filtered) are in the Core.xlsx/Shell.xlsx format of the GitHub notebook (columns S1_1 … = organoid_point). The notebook tests on S4 only; to test on S5, change the test filter to S5 (or isin S4, S5).'),
]
with pd.ExcelWriter(os.path.join(OUT, 'Cervical_Organoid_Processed.xlsx')) as xw:
    pd.DataFrame(readme, columns=['Item', 'Description']).to_excel(xw, sheet_name='README', index=False)
    org_summary.to_excel(xw, sheet_name='Organoid_Summary', index=False)
    summary.to_excel(xw, sheet_name='Classification', index=False)
    bands.to_excel(xw, sheet_name='Band_Ratios', index=False)
    fs_check.to_excel(xw, sheet_name='Fine_Structure_Check', index=False)
    info.to_excel(xw, sheet_name='Point_Info', index=False)
    for k in data:
        cols = [f'P{j+1}' for j in range(data[k]['norm'].shape[1])]
        sheets = [('Smoothed_Input', 'pre')] if k in PRE_SMOOTH else []
        for nm, key in sheets + [('Baseline_Corrected', 'corr'), ('Normalized', 'norm')]:
            pd.concat([pd.Series(w, name='Raman Shift'), pd.DataFrame(data[k][key], columns=cols)], axis=1) \
                .to_excel(xw, sheet_name=f'O{k}_{nm}', index=False)
for terr, fn in (('Core', 'Cervical_Core.xlsx'), ('Shell', 'Cervical_Shell.xlsx')):
    sel = info[(info.Territory == terr) & info.QC_pass & info.In_primary]
    df = pd.DataFrame({'Wavenumber': w})
    for o, p in zip(sel.Organoid, sel.Point): df[f'S{o}_{p}'] = data[o]['norm'][:, p - 1]
    df.to_excel(os.path.join(OUT, fn), index=False)

# ---------------- 5. figures ----------------
def lbl(ax, s): ax.text(-0.08, 1.04, s, transform=ax.transAxes, fontsize=11, fontweight='bold', color=INK)

# Figure 1: baseline and QC
fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
for a, (k, j, t) in zip(ax[0], [(1, 10, 'Organoid 1, point 11 (passes QC)'), (4, 21, 'Organoid 4, point 22 (fails QC)')]):
    a.plot(w, data[k]['input'][:, j], color=INK, lw=1, label='Input (despiked, smoothed)')
    a.plot(w, data[k]['base'][:, j], color=SHELL_C, lw=1.2, label='ALS baseline')
    a.plot(w, data[k]['corr'][:, j], color=CORE_C, lw=1, label='Baseline-corrected')
    a.set_title(t, color=INK, fontsize=9); a.set_xlabel('Raman shift (cm$^{-1}$)'); a.set_ylabel('Intensity (a.u.)')
ax[0, 0].legend(frameon=False, fontsize=8); lbl(ax[0, 0], 'A'); lbl(ax[0, 1], 'B')
for k in PRIMARY:
    sh = info[info.Organoid == k]; x = (sh.Point - 1) / (sh.Point.max() - 1)
    ax[1, 0].plot(x, sh.QC_r, color=ORG_C[k], marker='o', ms=3.5, lw=1)
    ax[1, 0].text(1.02, sh.QC_r.values[-1], f'O{k}', color=INK2, fontsize=8, va='center')
ax[1, 0].axhline(QC_R, color=INK2, ls='--', lw=0.8); ax[1, 0].text(0.0, QC_R - 0.04, f'QC threshold r = {QC_R}', color=INK2, fontsize=8)
ax[1, 0].set_xlabel('Relative position along scan'); ax[1, 0].set_ylabel('r with median spectrum')
ax[1, 0].set_title('Spectral quality along each scan (organoids 1–5)', fontsize=9, color=INK); lbl(ax[1, 0], 'C')
Xtr, ytr, _ = dataset(TRAIN, True)
mc, ms = Xtr[ytr == 'Core'].mean(0) * 1e3, Xtr[ytr == 'Shell'].mean(0) * 1e3
ax[1, 1].plot(w, mc, color=CORE_C, label='Core (ρ ≤ 0.4)'); ax[1, 1].plot(w, ms, color=SHELL_C, label='Shell (ρ ≥ 0.7)')
ax[1, 1].plot(w, (ms - mc) * 3 - 1.5, color=INK2, lw=1, label='Shell − core (×3, offset)')
ax[1, 1].legend(frameon=False, fontsize=8); ax[1, 1].set_xlabel('Raman shift (cm$^{-1}$)')
ax[1, 1].set_ylabel('Normalized intensity (×10$^{-3}$)'); ax[1, 1].set_title('Mean spectra, training organoids 1–3', fontsize=9, color=INK)
lbl(ax[1, 1], 'D')
plt.tight_layout(); plt.savefig(os.path.join(OUT, 'Fig1_Baseline_QC_MeanSpectra.png'), dpi=300); plt.close()

# Figure 2: PCA-SVM
fig = plt.figure(figsize=(12, 8)); gs = fig.add_gridspec(2, 3); pca = M['pca']
a = fig.add_subplot(gs[0, 0])
for i in range(N_PC):
    a.plot(w, pca.components_[i] - i * 0.12, color=INK if i == 0 else INK2, lw=1)
    a.text(1805, -i * 0.12, f'PC{i+1} {pca.explained_variance_ratio_[i]*100:.1f}%', fontsize=8, color=INK2, va='center')
a.set_yticks([]); a.set_xlabel('Raman shift (cm$^{-1}$)'); a.set_title('PC loadings (training organoids 1–3)', fontsize=9, color=INK); lbl(a, 'A')
a = fig.add_subplot(gs[0, 1])
for terr, col in (('Core', CORE_C), ('Shell', SHELL_C)):
    m = M['ytr'] == terr; a.scatter(M['Ptr'][m, 0], M['Ptr'][m, 1], s=36, color=col, edgecolor='white', lw=1, label=f'{terr}, organoids 1–3')
    for t, mk in ((4, 'D'), (5, 's')):
        m = (M['yte'] == terr) & (M['org_te'] == t)
        a.scatter(M['Pte'][m, 0], M['Pte'][m, 1], s=44, facecolor='none', edgecolor=col, lw=1.5, marker=mk, label=f'{terr}, organoid {t} (test)')
org_tr = dataset(TRAIN, True)[2].Organoid.values
for grp, name in (((2,), 'Organoid 2'), ((1, 3), 'Organoids 1, 3')):
    m = np.isin(org_tr, grp); a.text(M['Ptr'][m, 0].mean(), M['Ptr'][:, 1].max() + 4, name, ha='center', fontsize=8, color=INK2)
a.set_ylim(top=M['Ptr'][:, 1].max() + 8)
a.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)'); a.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
a.legend(frameon=False, fontsize=6.5, ncol=1, loc='lower left'); a.set_title('PCA scores', fontsize=9, color=INK); lbl(a, 'B')
a = fig.add_subplot(gs[0, 2])
s = summary[(summary.Dataset.str.contains('primary')) & (summary.Analysis == 'Train 1–3, test 4 + 5 (pooled)')]
pcs = s.PCs.values; cvm = [float(x.split(' ± ')[0]) for x in s['10-fold CV accuracy (%)']]
a.plot(pcs, s['Training-set accuracy (%)'], color=INK2, marker='s', ms=6, label='Training set')
a.plot(pcs, cvm, color=CORE_C, marker='o', ms=6, label='10-fold CV')
a.plot(pcs, s['Held-out test accuracy (%)'], color=SHELL_C, marker='D', ms=6, label='Organoids 4 + 5 (test)')
a.set_xticks(pcs); a.set_ylim(50, 100); a.set_xlabel('Number of PCs'); a.set_ylabel('Accuracy (%)')
a.legend(frameon=False, fontsize=8); a.set_title('Accuracy vs. number of PCs', fontsize=9, color=INK); lbl(a, 'C')
a = fig.add_subplot(gs[1, 0]); cm = M['cm_te']; a.imshow(cm, cmap='Blues', vmin=0); a.grid(False)
for (i, j), v in np.ndenumerate(cm): a.text(j, i, v, ha='center', va='center', fontsize=12, color='white' if v > cm.max() / 2 else INK)
a.set_xticks([0, 1], ['Core', 'Shell']); a.set_yticks([0, 1], ['Core', 'Shell']); a.set_xlabel('Predicted'); a.set_ylabel('True')
per = ', '.join(f'O{t} {accuracy_score(M["yte"][M["org_te"]==t], M["pred_te"][M["org_te"]==t])*100:.1f}%' for t in TESTS)
a.set_title(f'Test organoids 4 + 5: {M["test"]*100:.1f}%\n({per})', fontsize=9, color=INK); lbl(a, 'D')
a = fig.add_subplot(gs[1, 1]); acc = looo_mean('Organoids 1–5, QC-filtered (primary)')
a.bar(np.arange(1, 6), acc, color=[ORG_C[k] for k in PRIMARY], width=0.6)
for x, v in zip(range(1, 6), acc): a.text(x, v + 1.5, f'{v:.0f}', ha='center', fontsize=8, color=INK)
a.axhline(50, color=INK2, ls='--', lw=0.8); a.text(5.45, 51.5, 'chance', fontsize=7, color=INK2, ha='right')
a.set_xticks(range(1, 6), [f'O{k}' for k in PRIMARY]); a.set_ylim(0, 105); a.set_ylabel('Accuracy on held-out organoid (%)')
a.set_title(f'Leave-one-organoid-out (mean {acc.mean():.1f}%)', fontsize=9, color=INK); lbl(a, 'E')
a = fig.add_subplot(gs[1, 2]); ends = []
for k in PRIMARY:
    ok = data[k]['r'] >= QC_R
    P = M['pca'].transform(M['sc'].transform(data[k]['norm'].T))[:, :N_PC]; dv = M['svm'].decision_function(P)
    x = np.arange(len(dv)) / (len(dv) - 1)
    a.plot(x[ok], dv[ok], color=ORG_C[k], marker='o', ms=3, lw=1)
    ends.append([dv[ok][-1], f'O{k}{" (test)" if k in TESTS else ""}'])
ends.sort(key=lambda e: e[0]); gap = 0.75
for i in range(1, len(ends)):
    if ends[i][0] - ends[i - 1][0] < gap: ends[i][0] = ends[i - 1][0] + gap
for y, t in ends: a.text(1.03, y, t, color=INK2, fontsize=7.5, va='center')
a.axhline(0, color=INK2, lw=0.8); a.set_xlabel('Relative position along scan'); a.set_ylabel('SVM decision value (+ = shell)')
a.set_title('Classifier output along each scan (model 1–3)', fontsize=9, color=INK); lbl(a, 'F')
plt.tight_layout(); plt.savefig(os.path.join(OUT, 'Fig2_PCA_SVM.png'), dpi=300); plt.close()

# Figure 3: Sheet6 fixed-pattern check
fig, ax = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
j = 10
ax[0].plot(w, data[6]['input'][:, j], color='#b5b4ad', lw=1, label='Sheet6 point 11, as received')
ax[0].plot(w, data[6]['pre'][:, j], color=ORG_C[6], lw=1, label=f'After Savitzky–Golay ({PRE_SMOOTH[6][0]} points, order {PRE_SMOOTH[6][1]})')
ax[0].plot(w, data[5]['input'][:, 9] - 0.012, color=INK, lw=1, label='Sheet5 point 10 (offset), for comparison')
ax[0].legend(frameon=False, fontsize=8); ax[0].set_ylabel('Intensity (a.u.)'); lbl(ax[0], 'A')
ax[0].set_title('Smoothing reduces random noise but not the structured pattern', fontsize=9, color=INK)
nrm = lambda v: v / v.std()
ax[1].plot(w, nrm(ref_fs) + 3, color=INK, lw=1); ax[1].text(1805, 3, 'Organoids 1–5', fontsize=8, color=INK2, va='center')
ax[1].plot(w, nrm(fs_mean[6]), color=ORG_C[6], lw=1); ax[1].text(1805, 0, 'Organoid 6', fontsize=8, color=INK2, va='center')
r6 = fs_check.set_index('Organoid').loc[6, 'r with mean of organoids 1–5']
ax[1].set_title(f'Mean fine structure (features < ~60 cm$^{{-1}}$): organoid 6 vs. organoids 1–5, r = {r6}', fontsize=9, color=INK)
ax[1].set_yticks([]); ax[1].set_xlabel('Raman shift (cm$^{-1}$)'); lbl(ax[1], 'B')
plt.tight_layout(); plt.savefig(os.path.join(OUT, 'Fig3_Sheet6_Check.png'), dpi=300); plt.close()

pd.set_option('display.width', 250)
print(org_summary.to_string()); print(fs_check.to_string()); print(fails[['Organoid', 'Point', 'rho', 'QC_r']].to_string())
print(summary.drop(columns=['Cumulative variance (%)']).to_string()); print(bands.to_string())
