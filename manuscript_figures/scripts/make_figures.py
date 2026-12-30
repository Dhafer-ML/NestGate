"""
make_figures.py - data figures of the NestGate manuscript, drawn only from the result tables in ../data
(same plotting style as the authors' previous manuscript: serif text, blue circles for the proposed model,
orange squares for its variant, grey open triangles for alternatives, dashed grids, bold panel titles).

    python scripts/make_figures.py            (from the manuscript folder)

Figure_5  Dice versus false alarms of all compared methods (validation)
Figure_6  robustness and calibration (success curves, per-patient Dice, presence scores, gate trade-off)
Figure_7  asymmetric loss versus operating point (OOF)
Figure_8  decomposition of missed tumour pixels (OOF)
Figure_9  tumour burden: area agreement and Dice by tumour size
Figure_10 published parotid MRI studies versus this study
Figure_11 qualitative test results (needs data/qualitative.npz)
"""
import ast
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
D, F = ROOT / 'data', ROOT / 'figures'
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Liberation Serif', 'Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'font.size': 8.3, 'axes.titlesize': 8.8, 'axes.titleweight': 'bold',
    'axes.labelsize': 8.3, 'legend.fontsize': 7.3, 'xtick.labelsize': 7.6, 'ytick.labelsize': 7.6,
    'axes.linewidth': .7, 'xtick.direction': 'out', 'ytick.direction': 'out', 'xtick.major.size': 2.8,
    'ytick.major.size': 2.8, 'xtick.major.width': .6, 'ytick.major.width': .6, 'legend.frameon': False,
    'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.pad_inches': .02, 'axes.titlepad': 5})
BLUE, ORANGE, GREY, RED, GREEN_BG, DARK = '#2F78BF', '#E0661C', '#8A8A8A', '#C8553D', '#E3EFDA', '#2B2B2B'
W2, W1 = 7.05, 3.35
SPLITS = [('OOF', 'oof_patients_A_anon.csv', 'Development (OOF)', 112), ('Validation', 'val_patients_anon.csv', 'Validation', 25),
          ('Test', 'test_patients_anon.csv', 'Held-out test', 24)]
SPLIT_STYLE = {'OOF': (GREY, '^', 'none'), 'Validation': (ORANGE, 's', ORANGE), 'Test': (BLUE, 'o', BLUE)}


def grid(ax, axis='both'):
    ax.grid(axis=axis, ls=(0, (3, 2)), lw=.5, color='#C8C8C8', zorder=0)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(F / name)
    plt.close(fig)
    print('wrote', name)


def boot(v, n=5000, seed=7):
    v = np.asarray(v, float)
    r = np.random.default_rng(seed)
    m = v[r.integers(0, len(v), (n, len(v)))].mean(1)
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


# ------------------------------------------------------------------------------------------ Figure 5
def fig_tradeoff():
    c = pd.read_csv(D / 'validation_comparison.csv').set_index('method')
    lab = {'NestGate (ours)': 'NestGate', 'nnU-Net 2D, nested regions': 'nnU-Net, nested regions',
           'nnU-Net 2D, binary target': 'nnU-Net, binary target',
           'nnU-Net 2D, nested regions + twin-crop sampling': 'nnU-Net, nested + crop sampling',
           'SAM ViT-B, full fine-tuning': 'SAM ViT-B, full fine-tuning'}
    fig, ax = plt.subplots(figsize=(W1, 2.55))
    others = c.drop('NestGate (ours)')
    fa_min = (others.alarms / others.negatives).min() * 100
    ax.axvspan(0, fa_min, color=GREEN_BG, zorder=0)
    ax.text(1.0, .816, 'fewer false alarms than\nevery alternative', fontsize=6.9, va='top', color='#3F6F2A')
    pos = {'nnU-Net 2D, nested regions': (4, 4), 'nnU-Net 2D, binary target': (4, -9),
           'nnU-Net 2D, nested regions + twin-crop sampling': (4, -9), 'SAM ViT-B, full fine-tuning': (-6, 6)}
    for m, r in others.iterrows():
        x, y = r.alarms / r.negatives * 100, r.slice_dice
        ax.scatter(x, y, marker='^', s=34, facecolor='white', edgecolor=GREY, lw=1.0, zorder=3)
        ha = 'right' if m.startswith('SAM') else 'left'
        ax.annotate(lab[m], (x, y), xytext=pos[m], textcoords='offset points', fontsize=6.8, color='#555555', ha=ha)
    g = c.loc['NestGate (ours)']; n = c.loc['nnU-Net 2D, nested regions']
    xg, yg = g.alarms / g.negatives * 100, g.slice_dice
    ax.annotate('', (xg + .5, yg), (n.alarms / n.negatives * 100 - .5, n.slice_dice),
                arrowprops=dict(arrowstyle='-|>', color=DARK, lw=.9, mutation_scale=8))
    ax.text((xg + n.alarms / n.negatives * 100) / 2, yg - .0065, '+ gate', fontsize=7, ha='center')
    ax.scatter(xg, yg, marker='o', s=46, color=BLUE, edgecolor=DARK, lw=.5, zorder=4)
    ax.annotate('NestGate', (xg, yg), xytext=(-2, -12), textcoords='offset points', fontsize=7.6, fontweight='bold', color=BLUE)
    ax.set_xlim(0, 65); ax.set_ylim(.72, .82)
    ax.set_xlabel('False-alarm rate on 52 tumour-free slices (%)'); ax.set_ylabel('Slice-averaged Dice (validation)')
    grid(ax)
    save(fig, 'Figure_5.pdf')


# ------------------------------------------------------------------------------------------ Figure 6
def fig_robust():
    pp = {k: pd.read_csv(D / f) for k, f, _, _ in SPLITS}
    t = pd.read_csv(D / 'FINAL_TABLE.csv')
    s = pd.read_csv(D / 'oof_presence_scores_A.csv')
    fig, axs = plt.subplots(2, 2, figsize=(W2, 4.65))
    # (a) success curve over patients
    ax = axs[0, 0]
    th = np.linspace(0, 1, 201)
    for k, _, name, n in SPLITS:
        col, mk, fc = SPLIT_STYLE[k]
        v = pp[k].patient_dice.values
        y = np.array([(v >= x).mean() * 100 for x in th])
        ax.plot(th, y, color=col, lw=1.5 if k == 'Test' else 1.1, ls='-' if k != 'OOF' else (0, (4, 2)), zorder=3,
                label=f'{name} ({n})')
        ax.plot(th[::25], y[::25], ls='none', marker=mk, ms=3.6, mfc=fc, mec=col, mew=.9, zorder=4)
    ax.set_xlim(0, 1); ax.set_ylim(0, 102)
    ax.set_xlabel('Patient-level Dice threshold $t$'); ax.set_ylabel(r'Patients with Dice $\geq t$ (%)')
    ax.legend(handles=[Line2D([], [], color=SPLIT_STYLE[k][0], marker=SPLIT_STYLE[k][1], mfc=SPLIT_STYLE[k][2],
                              ms=3.6, lw=1.2, ls='-' if k != 'OOF' else (0, (4, 2)), label=f'{nm} ({n})') for k, _, nm, n in SPLITS],
              loc='lower left', fontsize=6.9)
    ax.set_title('(a) Dice success curve'); grid(ax)
    # (b) per-patient Dice per split and diagnosis
    ax = axs[0, 1]
    rng = np.random.default_rng(3)
    rows = [(k, g) for k, _, _, _ in SPLITS for g in ('benign', 'malignant')]
    for i, (k, g) in enumerate(rows[::-1]):
        v = pp[k][pp[k].diagnosis == g].patient_dice.values
        col = BLUE if g == 'benign' else ORANGE
        mk = 'o' if g == 'benign' else 's'
        ax.scatter(v, i + rng.uniform(-.13, .13, len(v)), marker=mk, s=9, facecolor='none', edgecolor=col, lw=.7, alpha=.75, zorder=2)
        r = t[(t.split.str.startswith(k)) & (t.group == g)].iloc[0]
        ci = r.get('patient_dice_ci95')
        if isinstance(ci, str) and ci.startswith('['):
            lo, hi = ast.literal_eval(ci)
        else:
            _, lo, hi = boot(v)
        ax.plot([lo, hi], [i, i], color=DARK, lw=1.0, zorder=3)
        ax.plot([r.patient_dice] * 2, [i - .3, i + .3], color=DARK, lw=1.8, zorder=4)
        ax.text(1.015, i, f'{r.patient_dice:.3f}', va='center', fontsize=6.9, transform=ax.get_yaxis_transform())
    names = {'OOF': 'OOF', 'Validation': 'Validation', 'Test': 'Test'}
    ax.set_yticks(range(len(rows)), [f'{names[k]}, {g} ({len(pp[k][pp[k].diagnosis == g])})' for k, g in rows[::-1]])
    for yy in (1.5, 3.5):
        ax.axhline(yy, color='#BBBBBB', lw=.6)
    ax.set_xlim(0, 1); ax.set_xlabel('Patient-level Dice (bar: mean; line: 95% CI)')
    ax.set_title('(b) Patient-level Dice per evaluation'); grid(ax, 'x')
    # (c) presence scores
    ax = axs[1, 0]
    negs = np.sort(s[s.tumour_slice == 0].score.values)
    lam = negs[int(np.ceil((len(negs) + 1) * .9)) - 1]
    z = lambda v: -np.log10(np.clip(1 - v, 1e-6, 1))
    neg, pos = s[s.tumour_slice == 0], s[s.tumour_slice == 1]
    bins = np.linspace(0, 6, 49)
    ax.hist(z(pos.score), bins, color=BLUE, alpha=.55, label=f'tumour slices ({len(pos)})', zorder=2)
    ax.hist(z(neg.score), bins, histtype='step', color=DARK, lw=1.0, label=f'tumour-free slices ({len(neg)})', zorder=3)
    ax.set_yscale('log'); ax.axvline(z(lam), color=RED, lw=1, ls=(0, (3, 2)), zorder=4)
    ax.text(z(lam) + .12, 25, rf'$\lambda$ = {lam:.3f}' + '\n(rank 202 of 223)', fontsize=6.9, ha='left', color=RED)
    ax.set_xticks(range(7), ['0', '0.9', '0.99', '0.999', r'$1{-}10^{-4}$', r'$1{-}10^{-5}$', r'$1{-}10^{-6}$'])
    ax.set_xlabel(r'Presence score $s$ (scale stretched near 1)'); ax.set_ylabel('Slices (log scale)')
    ax.legend(loc='upper left', bbox_to_anchor=(.3, 1.0), fontsize=6.9); ax.set_ylim(.7, 2500); ax.set_title('(c) Out-of-fold presence scores'); grid(ax, 'y')
    # (d) trade-off
    ax = axs[1, 1]
    lams = np.unique(np.r_[np.linspace(0, 1, 401), neg.score.values])
    fa = np.array([(neg.score >= l).mean() for l in lams]) * 100
    sup = np.array([(pos.score < l).mean() for l in lams]) * 100
    ax.plot(sup, fa, color=BLUE, lw=1.4, zorder=3)
    f0, s0 = (neg.score >= lam).mean() * 100, (pos.score < lam).mean() * 100
    ax.axhline(10, color=DARK, lw=.7, ls=':'); ax.text(38, 11.2, r'target $\alpha$ = 10%', fontsize=6.9)
    ax.axhline(41 / 223 * 100, color=GREY, lw=.7, ls=(0, (4, 2))); ax.text(38, 41 / 223 * 100 + 1.2, 'no gate, 41 of 223', fontsize=6.9, color='#555555')
    ax.scatter([s0], [f0], color=ORANGE, marker='s', s=30, zorder=5, edgecolor=DARK, lw=.5)
    ax.annotate(f'calibrated gate:\n{f0:.1f}% false alarms,\n{s0:.1f}% tumour slices removed', (s0, f0), xytext=(13, 48),
                textcoords='data', fontsize=6.9, arrowprops=dict(arrowstyle='-', lw=.6, color=DARK))
    ax.set_xlim(0, 60); ax.set_ylim(0, 100)
    ax.set_xlabel('Tumour slices removed by the gate (%)'); ax.set_ylabel('False-alarm rate (%)')
    ax.set_title(r'(d) Gate trade-off as $\lambda$ varies'); grid(ax)
    fig.tight_layout(w_pad=1.3, h_pad=1.2)
    save(fig, 'Figure_6.pdf')


# ------------------------------------------------------------------------------------------ Figure 7
def fig_loss():
    m = pd.read_csv(D / 'oof_malignant_recall_A_vs_T.csv')
    th = pd.read_csv(D / 'oof_thresholds_A_T.csv')
    fig, ax = plt.subplots(1, 3, figsize=(W2, 2.45), gridspec_kw={'width_ratios': [1, 1, 1]})
    a = ax[0]
    a.fill_between([0, 1], [0, 1], [1, 1], color=GREEN_BG, zorder=0)
    a.plot([0, 1], [0, 1], color=DARK, lw=.7, ls=(0, (4, 2)))
    a.scatter(m.reference, m.intervention, s=20, color=ORANGE, marker='s', edgecolor='white', lw=.4, zorder=3)
    better = int((m.intervention > m.reference).sum())
    a.set_xlim(.3, 1); a.set_ylim(.3, 1)
    a.set_xlabel('Recall, A (Dice + BCE)'); a.set_ylabel('Recall, T (Tversky)')
    a.set_title(f'(a) Malignant patients, $\\tau$ = 0.30', fontsize=8.6)
    a.text(.33, .955, f'T higher in {better} of {len(m)} patients', fontsize=6.9, va='top')
    grid(a)
    for j, (g, title) in enumerate([('all', '(b) All patients'), ('malignant', '(c) Malignant patients')], 1):
        for arm, col, mk, mf in [('A', BLUE, 'o', BLUE), ('T', ORANGE, 's', ORANGE)]:
            d = th[(th.arm == arm) & (th.group == g)].sort_values('tau')
            ax[j].plot(d.recall, d.precision, color=col, marker=mk, ms=3.2, mfc=mf, lw=1.2,
                       label='A (Dice + BCE)' if arm == 'A' else 'T (Tversky)', zorder=3)
            r = d[np.isclose(d.tau, .3)].iloc[0]
            ax[j].scatter([r.recall], [r.precision], s=70, facecolor='none', edgecolor=DARK, lw=.9, zorder=4)
        ax[j].set_xlabel('Mean patient recall'); ax[j].set_ylabel('Pooled precision'); ax[j].set_title(title)
        ax[j].legend(loc='lower left', fontsize=6.8, title=r'ring: $\tau$ = 0.30', title_fontsize=6.6); grid(ax[j])
    fig.tight_layout(w_pad=1.0)
    save(fig, 'Figure_7.pdf')


# ------------------------------------------------------------------------------------------ Figure 8
def fig_fail():
    rows = []
    for arm in 'AT':
        d = pd.read_csv(D / f'oof_misses_{arm}.csv').set_index('diagnosis')
        for dx in ['benign', 'malignant']:
            r = d.loc[dx]
            rows.append(dict(arm=arm, dx=dx, **{k: r[k] / r['gt'] * 100 for k in ['empty', 'wrong', 'near', 'far']},
                             env=r['fn_env'] / r['fn'], low=r['fn_low'] / r['fn']))
    t = pd.DataFrame(rows)
    cats = [('empty', 'slice without prediction', '#4D4D4D'), ('wrong', 'prediction elsewhere only', '#B5B5B5'),
            ('near', r'boundary miss ($\leq$ 5 px)', ORANGE), ('far', 'missed tumour part (> 5 px)', RED)]
    fig, ax = plt.subplots(figsize=(W2, 1.95))
    for i, r in t.iterrows():
        left = 0
        for k, lab, col in cats:
            ax.barh(i, r[k], left=left, color=col, height=.6, label=lab if i == 0 else None, zorder=2, edgecolor='white', lw=.4)
            left += r[k]
        ax.text(left + .6, i, f'missed {left:.1f}%   ·   inside predicted envelope {r.env:.0%}   ·   $p_T$ < 0.01 {r.low:.0%}',
                va='center', fontsize=7)
    ax.set_yticks(range(len(t)), [f"{'A (Dice + BCE)' if r.arm == 'A' else 'T (Tversky)'}, {r.dx}" for _, r in t.iterrows()])
    ax.invert_yaxis()
    ax.set_xlim(0, 62); ax.set_xlabel(r'Reference tumour pixels missed at $\tau$ = 0.30, out-of-fold (%)')
    ax.legend(ncol=4, loc='lower center', bbox_to_anchor=(.5, 1.0), fontsize=7, handlelength=1.2)
    grid(ax, 'x')
    save(fig, 'Figure_8.pdf')


# ------------------------------------------------------------------------------------------ Figure 9
def fig_area():
    p = pd.read_csv(D / 'test_patients_anon.csv')
    gt, pr = p.gtx / 1e3, p.prx / 1e3
    r = np.corrcoef(gt, pr)[0, 1]
    fig, ax = plt.subplots(1, 3, figsize=(W2, 2.4), gridspec_kw={'width_ratios': [1, 1.05, 1.15]})
    for dx, col, mk in [('benign', BLUE, 'o'), ('malignant', ORANGE, 's')]:
        q = p.diagnosis == dx
        ax[0].scatter(gt[q], pr[q], s=18, marker=mk, color=col, label=dx, zorder=3, edgecolor='white', lw=.4)
        ax[1].scatter(((gt + pr) / 2)[q], (pr - gt)[q], s=18, marker=mk, color=col, zorder=3, edgecolor='white', lw=.4)
    lim = [0, max(gt.max(), pr.max()) * 1.05]
    ax[0].plot(lim, lim, color=DARK, lw=.7, ls=(0, (4, 2))); ax[0].set_xlim(lim); ax[0].set_ylim(lim)
    ax[0].set_xlabel(r'Reference area ($10^3$ px)'); ax[0].set_ylabel(r'Predicted area ($10^3$ px)')
    ax[0].text(.04, .9, f'Pearson $r$ = {r:.3f}\n$n$ = {len(p)} test patients', transform=ax[0].transAxes, fontsize=6.9, va='top')
    ax[0].legend(loc='lower right', fontsize=6.9); ax[0].set_title('(a) Tumour burden'); grid(ax[0])
    d = pr - gt; md, sd = d.mean(), d.std(ddof=1)
    for v, ls, lab in [(md, '-', f'bias {md:+.1f}'), (md + 1.96 * sd, (0, (4, 2)), f'{md + 1.96 * sd:+.1f}'),
                       (md - 1.96 * sd, (0, (4, 2)), f'{md - 1.96 * sd:+.1f}')]:
        ax[1].axhline(v, color=DARK, lw=.7, ls=ls)
        ax[1].text(.98, v + .8, lab, transform=ax[1].get_yaxis_transform(), ha='right', va='bottom', fontsize=6.6)
    ax[1].set_xlabel(r'Mean of both areas ($10^3$ px)'); ax[1].set_ylabel(r'Predicted $-$ reference ($10^3$ px)')
    ax[1].set_title('(b) Bland–Altman'); grid(ax[1])
    # (c) Dice by tumour-size tertile (tertiles over all patients of the three evaluations)
    a = ax[2]
    pp = {k: pd.read_csv(D / f) for k, f, _, _ in SPLITS}
    allg = np.concatenate([pp[k].gtx.values for k in pp])
    q1, q2 = np.percentile(allg, [100 / 3, 200 / 3])
    off = {'OOF': -.22, 'Validation': 0, 'Test': .22}
    for k, _, name, n in SPLITS:
        col, mk, fc = SPLIT_STYLE[k]
        v = pp[k]
        grp = np.digitize(v.gtx.values, [q1, q2])
        for gi in range(3):
            x = v.patient_dice.values[grp == gi]
            if len(x) < 2:
                continue
            mu, lo, hi = boot(x)
            a.errorbar(gi + off[k], mu, yerr=[[mu - lo], [hi - mu]], fmt=mk, color=col, mfc=fc, ms=4, capsize=2, lw=.9,
                       label=name if gi == 0 else None, zorder=3)
            a.text(gi + off[k], .395, f'{len(x)}', ha='center', fontsize=5.8, color=col)
    a.set_xticks(range(3), [f'small\n< {q1 / 1e3:.0f}k px', f'medium', f'large\n> {q2 / 1e3:.0f}k px'])
    for xx in (.5, 1.5):
        a.axvline(xx, color='#BBBBBB', lw=.6)
    a.set_ylim(.38, 1.06); a.set_xlim(-.5, 2.5); a.set_ylabel('Patient-level Dice (95% CI)')
    a.legend(loc='upper left', fontsize=6.2, handlelength=1, ncol=3, columnspacing=.6, handletextpad=.3); a.set_title('(c) By tumour size (tertiles)'); grid(a, 'y')
    fig.tight_layout(w_pad=1.0)
    save(fig, 'Figure_9.pdf')


# ------------------------------------------------------------------------------------------ Figure 10
def fig_context():
    lit = [('Xia 2022', 285, .855), ('Gao 2023', 187, .809), ('Zhang 2024 (T1WI)', 311, .859), ('Zhang 2024 (FS-T2WI)', 311, .810)]
    fig, ax = plt.subplots(figsize=(W1, 2.45))
    for name, n, d in lit:
        ax.scatter(n, d, marker='^', s=34, facecolor='white', edgecolor=GREY, lw=1.0, zorder=3)
        off = {'Xia 2022': (-6, -11), 'Gao 2023': (6, -3), 'Zhang 2024 (T1WI)': (-2, 6)}.get(name, (-6, -10))
        ax.annotate(name, (n, d), xytext=off, textcoords='offset points', fontsize=6.7, color='#555555',
                    ha='right' if off[0] < 0 else 'left')
    ax.errorbar(161, .835, yerr=[[.835 - .795], [.872 - .835]], fmt='o', color=BLUE, mec=DARK, mew=.5, ms=6, capsize=3, lw=1.1, zorder=4)
    ax.annotate('NestGate, locked test\n(patient-level, 95% CI)', (161, .835), xytext=(8, 4), textcoords='offset points',
                fontsize=6.9, color=BLUE, fontweight='bold')
    ax.scatter(161, .775, marker='o', s=26, facecolor='white', edgecolor=BLUE, lw=1.1, zorder=4)
    ax.annotate('slice-averaged', (161, .775), xytext=(8, -3), textcoords='offset points', fontsize=6.8, color=BLUE)
    ax.set_xlim(120, 345); ax.set_ylim(.75, .89)
    ax.set_xlabel('Patients in the study'); ax.set_ylabel('Reported tumour Dice')
    grid(ax)
    save(fig, 'Figure_10.pdf')


# ------------------------------------------------------------------------------------------ Figure 11
def _gray(a):
    a = a.astype(np.float32)
    lo, hi = np.percentile(a, [1, 99.5])
    return np.clip((a - lo) / (hi - lo + 1e-6), 0, 1)


def fig_qualitative():
    import json
    qf = D / 'qualitative.npz'
    if not qf.exists():
        print('skip Figure_11 (data/qualitative.npz missing)'); return
    z = np.load(qf)
    meta = json.loads((D / 'architecture.json').read_text(encoding='utf-8')).get('qualitative', {})
    tags = [('benign_best', 'Benign, best'), ('benign_median', 'Benign, median'), ('benign_worst', 'Benign, worst'),
            ('malignant_1', 'Malignant 1'), ('malignant_2', 'Malignant 2'), ('malignant_3', 'Malignant 3')]
    fig, axes = plt.subplots(2, 3, figsize=(W2, 4.85))
    for ax, (t, name) in zip(axes.ravel(), tags):
        img, ref, pred = z[f'{t}__image'], z[f'{t}__ref'].astype(bool), z[f'{t}__pred'].astype(bool)
        ax.imshow(_gray(img), cmap='gray', interpolation='bilinear')
        ax.contour(ref, levels=[.5], colors=['#35C24A'], linewidths=1.3)
        ax.contour(pred, levels=[.5], colors=['#E8312B'], linewidths=1.0, linestyles='-')
        m = meta.get(t, {})
        ax.set_title(f"{name}, Dice {m.get('slice_dice', 0):.2f} (patient {m.get('patient_dice', 0):.2f})",
                     fontsize=8, fontweight='normal', pad=3)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(.5)
    fig.legend(handles=[Line2D([], [], color='#35C24A', lw=1.5, label='reference'), Line2D([], [], color='#E8312B', lw=1.5, label='NestGate')],
               loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(.5, -.01), fontsize=7.5)
    fig.subplots_adjust(wspace=.04, hspace=.12, bottom=.05)
    save(fig, 'Figure_11.pdf')


if __name__ == '__main__':
    fig_tradeoff(); fig_robust(); fig_loss(); fig_fail(); fig_area(); fig_context(); fig_qualitative()
