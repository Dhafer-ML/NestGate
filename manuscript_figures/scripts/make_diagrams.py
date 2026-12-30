"""
make_diagrams.py - method diagrams of the NestGate manuscript, each written as an editable draw.io file and as a PDF.
    python scripts/make_diagrams.py        (after scripts/make_from_export.py)

Figure_1  overall architecture of NestGate (encoder-decoder, nested outputs, calibrated presence gate)
Figure_3  detailed structure of (a) an encoder / decoder stage and (b) the presence score
Figure_4  patient-grouped data use and the calibration / pre-specified selection protocol
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from diagram_lib import Panel, Box, Circle, Img, Text, Arrow, render

ROOT = Path(__file__).resolve().parents[1]
TH = ROOT / 'figures' / 'thumbs'
D = ROOT / 'data'
BLACK, GREEN, RED, BROWN, PURPLE, GREY = '#2B2B2B', '#3E9B3A', '#C8382C', '#A67C12', '#7A5BB0', '#888888'
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif', 'DejaVu Serif'], 'mathtext.fontset': 'stix'})


def th(n):
    return str(TH / f'{n}.png')


def arch():
    a = json.loads((D / 'architecture.json').read_text(encoding='utf-8'))
    ak = a.get('arch_kwargs') or a['plan_2d']['architecture']['arch_kwargs']
    fm = [s for _, s in a['encoder_feature_maps']]
    ex = a.get('examples', {})
    return dict(feats=ak['features_per_stage'], fm=[(s[2], s[3]) for s in fm], params=a['network_parameters'] / 1e6,
                gflops=a['gflops_per_patch_forward'], ms=a['gpu_ms_per_forward_fp16'], ex=ex, lam=a.get('lambda', .9618))


def small_plots():
    """chart thumbnails used inside the diagrams (sorted tumour probabilities; OOF presence-score histogram)"""
    z = np.load(D / 'examples.npz')
    fig, ax = plt.subplots(figsize=(2.3, 1.45), dpi=220)
    for tag, col, lab in [('benign', '#2F78BF', 'benign tumour slice'), ('tumour_free_gated', '#E0661C', 'tumour-free slice')]:
        p = np.sort(z[f'{tag}__p_tumour'].astype(np.float32).ravel())[::-1][:1200]
        ax.plot(np.arange(1, len(p) + 1), p, color=col, lw=1.4, label=lab)
    k = 229
    ax.axvspan(1, k, color='#DDF1EC', zorder=0); ax.text(k * .55, .52, f'top $k$={k}', ha='center', fontsize=6.3, rotation=90)
    ax.axhline(.962, color='#C8382C', lw=.8, ls=(0, (3, 2))); ax.text(1150, .9, r'$\lambda$', color='#C8382C', fontsize=7, ha='right', va='top')
    ax.set_xscale('log'); ax.set_xlim(1, 1200); ax.set_ylim(0, 1.04)
    ax.set_xlabel('pixel rank (log)', fontsize=6.3, labelpad=1); ax.set_ylabel('$p_T$', fontsize=6.6, labelpad=1)
    ax.tick_params(labelsize=5.6, length=2, pad=1); ax.legend(fontsize=5.4, frameon=False, loc='lower left')
    for s in ax.spines.values():
        s.set_linewidth(.5)
    fig.tight_layout(pad=.2); fig.savefig(TH / 'f3_sorted.png'); plt.close(fig)
    s = pd.read_csv(D / 'oof_presence_scores_A.csv')
    neg = np.sort(s[s.tumour_slice == 0].score.values)
    lam = neg[int(np.ceil((len(neg) + 1) * .9)) - 1]
    zf = lambda v: -np.log10(np.clip(1 - v, 1e-6, 1))
    fig, ax = plt.subplots(figsize=(2.0, 1.05), dpi=220)
    ax.hist(zf(neg), np.linspace(0, 6, 31), color='#9A9A9A', edgecolor='white', lw=.3)
    ax.axvline(zf(lam), color='#C8382C', lw=1, ls=(0, (3, 2)))
    ax.text(zf(lam) + .15, ax.get_ylim()[1] * .78, r'$\lambda$ = s$_{(202)}$', color='#C8382C', fontsize=6.4)
    ax.set_xticks([0, 1, 2, 3], ['0', '.9', '.99', '.999'], fontsize=5.6); ax.set_yticks([])
    ax.set_xlabel('presence score of 223 OOF tumour-free slices', fontsize=5.6, labelpad=1)
    ax.tick_params(length=2, pad=1)
    for k_ in ['top', 'right', 'left']:
        ax.spines[k_].set_visible(False)
    fig.tight_layout(pad=.2); fig.savefig(TH / 'f4_hist.png'); plt.close(fig)


# ================================================================================================== Figure 1
def figure1():
    A = arch()
    W, H = 1180, 724
    E = []
    # ---- input
    E += [Panel(8, 8, 136, 424, 'Input', 'grey'),
          Img(18, 46, 116, 116, th('f1_image')),
          Text(76, 168, ['MRI slice', '1 channel, z-score', 'patch 896 × 1024', 'batch of 4'], 12),
          Text(76, 238, ['!Reference masks'], 11.5),
          Img(18, 258, 56, 56, th('f1_YG')), Img(78, 258, 56, 56, th('f1_RT')),
          Text(46, 318, ['$Y_G$ gland'], 10.5), Text(106, 318, ['$Y_T$ tumour'], 10.5),
          Text(76, 346, ['~training only;', '~5 patient-grouped', '~folds'], 10.5, color='#555555')]
    # ---- stage 1: encoder-decoder
    E += [Panel(152, 8, 648, 424, 'Stage 1 · Self-Configuring 2D Encoder–Decoder (nnU-Net PlainConvUNet)', 'blue')]
    feats, fm = A['feats'], A['fm']
    cy, step = 222, 39.5
    width = lambda c: 11 + 4.2 * np.log2(c / 32)
    height = lambda i: 236 - 25 * i
    xs_e = [176 + step * i for i in range(8)]
    xs_d = [xs_e[-1] + step * (7 - i) for i in range(7)]          # decoder stage i at mirrored position
    bars = {}
    for i in range(8):
        w, h = width(feats[i]), height(i)
        x = xs_e[i] - w / 2
        bars[('E', i)] = (x, cy - h / 2, w, h)
        E.append(Box(x, cy - h / 2, w, h, [f'E{i + 1}'], 'enc', 10.5, rounded=False, rot=90, depth=5, lw=.9))
        E.append(Text(xs_e[i] + 2, cy + h / 2 + 4, [f'{feats[i]}', f'{fm[i][0]}×{fm[i][1]}'], 9.6, color='#333333'))
    for i in range(6, -1, -1):
        w, h = width(feats[i]), height(i)
        x = xs_d[i] - w / 2
        bars[('D', i)] = (x, cy - h / 2, w, h)
        E.append(Box(x, cy - h / 2, w, h, [f'D{i + 1}'], 'dec', 10.5, rounded=False, rot=90, depth=5, lw=.9))
        E.append(Text(xs_d[i] + 2, cy + h / 2 + 4, [f'{feats[i]}'], 9.6, color='#333333'))
    seq = [('E', i) for i in range(8)] + [('D', i) for i in range(6, -1, -1)]
    for a_, b_ in zip(seq[:-1], seq[1:]):
        xa, ya, wa, ha = bars[a_]; xb, yb, wb, hb = bars[b_]
        E.append(Arrow([(xa + wa + 5, cy), (xb - 1, cy)], color=BLACK, lw=1.0))
    for i in range(7):                                             # skip connections
        xa, ya, wa, ha = bars[('E', i)]; xb, yb, wb, hb = bars[('D', i)]
        yy = ya - 16
        cxa, cxb = xs_e[i] + 2, xs_d[i] + 2
        E.append(Arrow([(cxa, ya - 5), (cxa, yy), (cxb - 7, yy)], color=GREEN, lw=1.0))
        E.append(Circle(cxb, yy, 6.5, 'C', 'white', 9.5))
        E.append(Arrow([(cxb, yy + 6.5), (cxb, yb - 5)], color=GREEN, lw=1.0))
    E += [Text(312, 34, ['!Encoder', '~8 stages, 2 × (3×3 conv–IN–LReLU)'], 11.5),
          Text(640, 34, ['!Decoder', '~7 stages, ↑2 transposed conv + skip'], 11.5)]
    # deep supervision (training only)
    E.append(Box(486, 372, 262, 34, ['1×1 heads at decoder levels 2–7 (deep supervision,', 'weights halved per level; training only)'],
                 'lav', 10.8, dashed=True, ec=PURPLE))
    for i in range(1, 7):
        x, y, w, h = bars[('D', i)]
        E.append(Arrow([(xs_d[i], y + h), (xs_d[i], 372)], color=PURPLE, lw=.8, dashed=True))
    E.append(Text(300, 384, [f'{A["params"]:.1f} M parameters · {A["gflops"]:.0f} GFLOPs and {A["ms"]:.1f} ms (fp16)',
                             'per patch forward pass on an RTX 3080'], 11, color='#333333'))
    E.append(Arrow([(134, 104), (150, 104), (150, cy), (bars[('E', 0)][0] - 1, cy)], color=BLACK, lw=1.1))
    # ---- stage 2: nested outputs
    E += [Panel(808, 8, 364, 424, 'Stage 2 · Anatomy-Nested Outputs (C2)', 'orange')]
    xd1 = bars[('D', 0)][0] + bars[('D', 0)][2] + 5
    E.append(Arrow([(xd1, cy), (814, cy)], color=BLACK, lw=1.1, head=False))
    for yc, lab, pm, ref, plab, rlab, L in [(100, 'Envelope', 'f1_pE', 'f1_RE', '$p_E$  (gland $\\cup$ tumour)', '$R_E = Y_G \\cup Y_T$', '$\\mathcal{L}_E$'),
                                           (262, 'Tumour', 'f1_pT', 'f1_RT', '$p_T$  (tumour)', '$R_T = Y_T \\subseteq R_E$', '$\\mathcal{L}_T$')]:
        E.append(Arrow([(814, cy), (814, yc), (822, yc)], color=BLACK, lw=1.1))
        E.append(Box(822, yc - 27, 98, 54, [f'!{lab} head', '1×1 conv, σ'], 'peach', 12))
        E.append(Arrow([(920, yc), (938, yc)], color=BLACK, lw=1.1))
        E.append(Img(938, yc - 45, 90, 90, th(pm)))
        E.append(Img(1072, yc - 45, 90, 90, th(ref)))
        E.append(Arrow([(1070, yc), (1030, yc)], color=RED, lw=1.2))
        E.append(Text(1050, yc - 25, [L], 13, color=RED))
        E.append(Text(983, yc + 49, [plab], 11))
        E.append(Text(1117, yc + 49, [rlab], 11))
    E += [Text(990, 335, ['!Loss per region $r \\in \\{E, T\\}$: soft Dice + BCE', 'at every supervised decoder level',
                         'independent sigmoids: gland and tumour', 'do not compete at an infiltrative boundary',
                         '~only $p_T$ forms the mask; $p_E$ is auxiliary'], 11.5)]
    E.append(Text(1117, 30, ['~prediction ← reference'], 10.5, color='#555555'))
    # ---- stage 3: gate
    E += [Panel(8, 442, 856, 274, 'Stage 3 · Calibrated Tumour-Presence Gate at Inference (C3)', 'teal')]
    E += [Box(20, 488, 140, 62, ['!Ensemble', '5 folds × 4 mirrored', 'passes, mean $p_E$, $p_T$'], 'blue', 11.5),
          Box(192, 470, 162, 40, ['!Pixel threshold', 'candidates $p_T \\geq \\tau$, $\\tau$ = 0.30'], 'teal', 11.2),
          Box(192, 522, 162, 54, ['!Presence score $s$', 'mean of the $k$ largest $p_T$', '$k$ = max(16, 0.00025 $N$)'], 'teal', 11.2),
          Box(388, 488, 136, 62, ['!Decision', 'keep candidates if $s \\geq \\lambda$,', 'otherwise empty mask'], 'teal', 11.2),
          Box(556, 488, 126, 62, ['!Final mask $\\hat{Y}$', 'tumour slice: mask', 'tumour-free: empty'], 'green', 11.2),
          Box(712, 466, 140, 112, ['!Calibration (OOF only)', '223 tumour-free', 'training slices,', '$\\alpha$ = 0.10 → rank 202',
                                   f'$\\lambda$ = {A["lam"]:.3f}'], 'yellow', 11.2)]
    E += [Arrow([(160, 519), (176, 519), (176, 490), (192, 490)], color=BLACK, lw=1.0),
          Arrow([(176, 519), (176, 549), (192, 549)], color=BLACK, lw=1.0),
          Arrow([(354, 490), (370, 490), (370, 509), (388, 509)], color=BLACK, lw=1.0),
          Arrow([(354, 549), (370, 549), (370, 530), (388, 530)], color=BLACK, lw=1.0),
          Arrow([(524, 519), (556, 519)], color=BLACK, lw=1.0),
          Arrow([(712, 478), (456, 478), (456, 488)], color=BROWN, lw=1.1, dashed=True)]
    ex = A['ex']
    sb = ex.get('benign', {}).get('score', .9997); sf = ex.get('tumour_free_gated', {}).get('score', .300)
    nf = ex.get('tumour_free_gated', {}).get('thresholded_px', 139)
    for x0, imgs, lines in [(20, ['f1_pT', 'f1_cand', 'f1_final'], ['!Benign test slice', f'$s$ = {sb:.4f} ≥ $\\lambda$', '→ tumour mask kept']),
                            (440, ['f1_free_pT', 'f1_free_cand', 'f1_free_final'],
                             ['!Tumour-free test slice', f'$s$ = {sf:.3f} < $\\lambda$', f'→ {nf} candidate pixels', '   removed (empty mask)'])]:
        for j, (im, cap) in enumerate(zip(imgs, ['$p_T$', 'candidates', 'final mask'])):
            E.append(Img(x0 + 70 * j, 598, 64, 64, th(im)))
            E.append(Text(x0 + 70 * j + 32, 666, [cap], 10.5))
        E.append(Text(x0 + 214, 604, lines, 11.5, 'left'))
    E.append(Arrow([(430, 596), (430, 700)], color='#BBBBBB', lw=.8, head=False))
    # ---- legend
    E += [Panel(872, 442, 300, 274, 'Legend', 'grey')]
    lx, ly = 884, 478
    items = [(Box(lx, ly, 14, 18, [''], 'enc', depth=4, rounded=False, lw=.8), 'encoder stage $E_i$'),
             (Box(lx, ly + 28, 14, 18, [''], 'dec', depth=4, rounded=False, lw=.8), 'decoder stage $D_i$'),
             (Box(lx, ly + 56, 22, 16, [''], 'peach'), 'sigmoid output head'),
             (Box(lx, ly + 82, 22, 16, [''], 'lav', dashed=True, ec=PURPLE), 'training only'),
             (Box(lx, ly + 108, 22, 16, [''], 'teal'), 'presence gate'),
             (Box(lx, ly + 134, 22, 16, [''], 'yellow'), 'calibration (OOF data)'),
             (Box(lx, ly + 160, 22, 16, [''], 'green'), 'output')]
    for el, lab in items:
        E += [el, Text(lx + 32, el.y + el.h / 2 - 7, [lab], 11, 'left')]
    rx = 1030
    E += [Circle(rx + 9, ly + 9, 7, 'C', 'white', 9.5), Text(rx + 24, ly + 2, ['concatenation'], 11, 'left'),
          Text(rx + 9, ly + 24, ['→'], 12), Text(rx + 24, ly + 26, ['E: stride-2 conv (↓2)'], 11, 'left'),
          Text(rx + 24, ly + 42, ['D: 2×2 transp. conv (↑2)'], 11, 'left')]
    for k_, (col, dash, lab) in enumerate([(BLACK, False, 'data flow'), (GREEN, False, 'skip connection'), (RED, False, 'loss (supervision)'),
                                            (PURPLE, True, 'deep supervision'), (BROWN, True, 'calibrated threshold')]):
        yy = ly + 74 + 22 * k_
        E += [Arrow([(rx, yy), (rx + 18, yy)], color=col, lw=1.1, dashed=dash), Text(rx + 24, yy - 7, [lab], 11, 'left')]
    E.append(Text(1022, 690, ['~C2, C3: contributions listed in Section 1'], 10.5, color='#555555'))
    render('Figure_1', W, H, E, ROOT / 'figures')


# ================================================================================================== Figure 3
def figure3():
    W, H = 560, 580
    E = [Panel(6, 6, 548, 282, '(a) Encoder and Decoder Stages', 'blue')]
    # encoder row
    y0 = 44
    E += [Text(20, y0 + 2, ['!Encoder stage $E_i$'], 12, 'left'),
          Box(22, y0 + 34, 26, 70, ['$E_{i-1}$'], 'enc', 11, rounded=False, rot=90, depth=5)]
    E.append(Arrow([(54, y0 + 69), (72, y0 + 69)], color=BLACK))
    E.append(Box(66, y0 + 22, 222, 96, [''], 'none', dashed=True, ec='#777777'))
    xs = [76, 146, 216]
    for x, lab, col in zip(xs, ['Conv 3×3', 'InstanceNorm', 'LeakyReLU'], ['white', 'lav', 'peach']):
        E.append(Box(x, y0 + 30, 52, 80, [lab], col, 11.5, rot=90))
    E += [Arrow([(128, y0 + 69), (146, y0 + 69)], color=BLACK), Arrow([(198, y0 + 69), (216, y0 + 69)], color=BLACK),
          Text(270, y0 + 100, ['× 2'], 12),
          Text(178, y0 + 120, ['~first convolution with stride 2 (↓2) for $i$ > 1'], 10.5)]
    E.append(Arrow([(288, y0 + 69), (318, y0 + 69)], color=BLACK))
    E.append(Box(320, y0 + 44, 22, 52, ['$E_i$'], 'enc', 11, rounded=False, rot=90, depth=5))
    E.append(Text(440, y0 + 36, ['$C_i$ channels: 32, 64, 128,', '256, 512, 512, 512, 512', 'map: 896×1024 → 7×8',
                                 '~2 × (3×3 conv–IN–LReLU)'], 11))
    # decoder row
    y1 = 190
    E += [Text(20, y1 - 6, ['!Decoder stage $D_i$'], 12, 'left'),
          Box(22, y1 + 22, 20, 46, ['$D_{i+1}$'], 'dec', 10, rounded=False, rot=90, depth=5),
          Box(56, y1 + 20, 40, 50, ['ConvT', '2×2, ↑2'], 'white', 10.5),
          Circle(118, y1 + 45, 8, 'C', 'white', 10),
          Text(118, y1 + 72, ['skip $E_i$'], 10.5, color=GREEN),
          Box(140, y1 + 14, 150, 62, [''], 'none', dashed=True, ec='#777777')]
    E += [Arrow([(48, y1 + 45), (56, y1 + 45)], color=BLACK), Arrow([(96, y1 + 45), (110, y1 + 45)], color=BLACK),
          Arrow([(118, y1 + 70), (118, y1 + 53)], color=GREEN), Arrow([(126, y1 + 45), (146, y1 + 45)], color=BLACK)]
    for x, lab, col in zip([148, 194, 240], ['Conv 3×3', 'IN', 'LReLU'], ['white', 'lav', 'peach']):
        E.append(Box(x, y1 + 20, 40, 50, [lab], col, 10.5, rot=90))
    E += [Text(276, y1 + 62, ['× 2'], 11), Arrow([(290, y1 + 45), (312, y1 + 45)], color=BLACK),
          Box(314, y1 + 24, 22, 42, ['$D_i$'], 'dec', 10, rounded=False, rot=90, depth=5),
          Arrow([(342, y1 + 45), (366, y1 + 45)], color=PURPLE, dashed=True),
          Box(368, y1 + 20, 64, 50, ['1×1 conv', '2 channels'], 'lav', 10.5, dashed=True, ec=PURPLE),
          Arrow([(432, y1 + 45), (452, y1 + 45)], color=BLACK),
          Box(454, y1 + 18, 90, 54, ['$z_E$, $z_T$ → σ', '$p_E$, $p_T$'], 'peach', 11)]
    # (b) presence score
    E += [Panel(6, 298, 548, 276, '(b) Tumour-Presence Score and Decision', 'teal')]
    E += [Img(18, 338, 92, 92, th('f1_pT')), Text(64, 434, ['$p_T$ (benign slice)'], 10.5),
          Img(18, 456, 92, 92, th('f1_free_pT')), Text(64, 552, ['$p_T$ (tumour-free slice)'], 10.5),
          Arrow([(112, 384), (130, 384), (130, 440), (142, 440)], color=BLACK),
          Arrow([(112, 502), (130, 502), (130, 450), (142, 450)], color=BLACK),
          Img(144, 350, 230, 145, th('f3_sorted')),
          Text(259, 502, ['sort the $N$ pixel probabilities; $s$ = mean of the', '$k$ largest; $k$ = max(16, round(0.00025 $N$)),',
                          '$k$ = 229 for a 1024 × 896 slice'], 10.8),
          Arrow([(376, 420), (396, 420)], color=BLACK),
          Box(398, 350, 146, 70, ['!Decision', '$\\hat{Y} = \\mathbb{1}[p_T \\geq \\tau] \\cdot \\mathbb{1}[s \\geq \\lambda]$',
                                  '$\\tau$ = 0.30,  $\\lambda$ = 0.962'], 'teal', 10.8),
          Box(398, 436, 146, 50, ['benign: $s$ = 0.9997', '→ mask kept'], 'green', 10.8),
          Box(398, 496, 146, 50, ['tumour-free: $s$ = 0.300', '→ empty mask'], 'grey', 10.8),
          Arrow([(471, 420), (471, 436)], color=BLACK)]
    render('Figure_3', W, H, E, ROOT / 'figures')


# ================================================================================================== Figure 4
def figure4():
    W, H = 1180, 348
    E = [Panel(8, 8, 520, 332, '(a) Patient-Grouped Data Use', 'green')]
    E += [Text(268, 40, ['161 patients (140 benign, 21 malignant), split once at patient level'], 12.5)]
    x0, y0, cw, rh = 84, 70, 62, 26
    E.append(Text(84 + 2.5 * cw, y0 - 6, ['!Training: 112 patients (97 B / 15 M), five folds'], 11.5))
    for f in range(5):
        y = y0 + 10 + f * (rh + 6)
        E.append(Text(44, y + 4, [f'Fold {f + 1}'], 11.5))
        for c in range(5):
            held = c == f
            E.append(Box(x0 + c * cw, y, cw - 4, rh, ['OOF' if held else 'Train'], 'orange' if held else 'green', 11,
                         rounded=False, lw=.9))
    E += [Text(84 + 2.5 * cw, 240, ['each training slice is predicted once by the', 'fold model that never saw its patient (OOF)'], 11, color='#444444')]
    E += [Box(410, 80, 108, 72, ['!Validation', '25 patients', '(22 B / 3 M)', 'frozen model'], 'blue', 11.5, rounded=False),
          Box(410, 162, 108, 72, ['!Held-out test', '24 patients', '(21 B / 3 M)', 'evaluated once'], 'purple', 11.5, rounded=False)]
    E += [Text(268, 282, ['tumour-free slices follow their patient: 223 / 52 / 45 (train / validation / test)',
                          'no exact duplicate across splits; 1 near-duplicate patient quarantined'], 11, color='#333333')]
    # (b) protocol
    E += [Panel(538, 8, 634, 332, '(b) Calibration and Pre-Specified Selection (C3, C4)', 'yellow')]
    bx = [(552, 52, 140, 74, ['!OOF predictions', 'candidates A, T, E', '(5 folds each)'], 'blue'),
          (720, 52, 150, 74, ['!Presence scores', 'of the 223 OOF', 'tumour-free slices'], 'teal'),
          (898, 52, 260, 74, ['!Calibrated threshold per candidate', '$\\lambda = s_{(r)}$,  $r = \\lceil (n+1)(1-\\alpha) \\rceil$', '$n$ = 223, $\\alpha$ = 0.10 → $r$ = 202'], 'yellow'),
          (552, 164, 300, 92, ['!Selection rule fixed in a protocol file', 'highest OOF patient-level Dice after the gate;',
                               'benign Dice ≥ A − 0.01; differences < 0.002 are ties,', 'resolved towards the simpler model (A, T, E)'], 'pink'),
          (880, 164, 130, 92, ['!Frozen model', 'A, $\\tau$ = 0.30', '$\\lambda$ = 0.962', 'no retraining'], 'green'),
          (1036, 164, 122, 92, ['!Evaluation', 'validation (25),', 'then test (24)', 'once, locked'], 'purple')]
    for x, y, w, h, l, c in bx:
        E.append(Box(x, y, w, h, l, c, 11.3))
    E += [Arrow([(692, 89), (720, 89)], color=BLACK), Arrow([(870, 89), (898, 89)], color=BLACK),
          Arrow([(1028, 126), (1028, 145), (702, 145), (702, 164)], color=BLACK),
          Arrow([(852, 210), (880, 210)], color=BLACK), Arrow([(1010, 210), (1036, 210)], color=BLACK),
          Text(855, 278, ['~A and T tied (0.818 vs 0.817 OOF patient-level Dice): A selected', '~the test set was not read before the model was frozen'], 11, color='#444444')]
    render('Figure_4', W, H, E, ROOT / 'figures')


if __name__ == '__main__':
    small_plots()
    figure1(); figure3(); figure4()
