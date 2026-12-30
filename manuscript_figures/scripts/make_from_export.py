"""
make_from_export.py - turns the arrays exported on the data machine into the image thumbnails used inside the
draw.io diagrams (Figures 1 and 3) and, when data/audit_examples.npz is present, draws Figure_2 (annotation audit
and target preparation).
    python scripts/make_from_export.py ; python scripts/make_diagrams.py
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
D, TH = ROOT / 'data', ROOT / 'figures' / 'thumbs'
GREEN, RED, BLUE, ORANGE = (np.array(c) / 255 for c in ([53, 194, 74], [232, 49, 43], [64, 140, 230], [240, 140, 30]))


def gray(a):
    a = a.astype(np.float32)
    lo, hi = np.percentile(a, [1, 99.5])
    return np.clip((a - lo) / (hi - lo + 1e-6), 0, 1)


def bbox_crop(mask, pad=.3, minside=120):
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return slice(None), slice(None)
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    side = max(np.ptp(ys), np.ptp(xs), minside) * (1 + 2 * pad)
    H, W = mask.shape
    side = min(side, H, W)
    y0 = int(np.clip(cy - side / 2, 0, H - side)); x0 = int(np.clip(cx - side / 2, 0, W - side))
    return slice(y0, y0 + int(side)), slice(x0, x0 + int(side))


def edge(m):
    m = m.astype(bool)
    e = np.zeros_like(m)
    e[1:-1, 1:-1] = m[1:-1, 1:-1] & ~(m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:])
    return e


def thick(e, r=2):
    out = e.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            out |= np.roll(np.roll(e, dy, 0), dx, 1)
    return out


def save_rgb(rgb, path, size=300):
    Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)).resize((size, size), Image.BILINEAR).save(path)


def mri(a):
    g = gray(a)
    return np.stack([g] * 3, -1)


def overlay(img, mask, col, alpha=.5, contour=True):
    rgb = mri(img)
    m = mask.astype(bool)
    rgb[m] = (1 - alpha) * rgb[m] + alpha * col
    if contour:
        rgb[thick(edge(m), 1)] = col
    return rgb


def heat(p):
    return plt.get_cmap('magma')(np.clip(p.astype(np.float32), 0, 1))[..., :3]


def examples():
    z = np.load(D / 'examples.npz')
    TH.mkdir(parents=True, exist_ok=True)
    t = 'benign__'
    win = bbox_crop((z[t + 'ref_gland'] > 0) | (z[t + 'ref_tumour'] > 0), pad=.22)
    img = z[t + 'image'][win]; g = z[t + 'ref_gland'][win] > 0; tu = z[t + 'ref_tumour'][win] > 0
    save_rgb(mri(img), TH / 'f1_image.png')
    save_rgb(heat(z[t + 'p_envelope'][win]), TH / 'f1_pE.png')
    save_rgb(heat(z[t + 'p_tumour'][win]), TH / 'f1_pT.png')
    save_rgb(overlay(img, g | tu, BLUE), TH / 'f1_RE.png')
    save_rgb(overlay(img, tu, GREEN), TH / 'f1_RT.png')
    save_rgb(overlay(img, z[t + 'thresholded'][win] > 0, ORANGE, .35), TH / 'f1_cand.png')
    save_rgb(overlay(img, z[t + 'final'][win] > 0, RED, .4), TH / 'f1_final.png')
    save_rgb(overlay(img, g, np.array([.85, .3, .3])), TH / 'f1_YG.png')
    t = 'tumour_free_gated__'
    win = bbox_crop((z[t + 'thresholded'] > 0) | (z[t + 'p_tumour'] > .05), pad=0, minside=420)
    img = z[t + 'image'][win]
    save_rgb(mri(img), TH / 'f1_free_image.png')
    save_rgb(heat(z[t + 'p_tumour'][win]), TH / 'f1_free_pT.png')
    save_rgb(overlay(img, z[t + 'thresholded'][win] > 0, ORANGE, .5), TH / 'f1_free_cand.png')
    save_rgb(mri(img), TH / 'f1_free_final.png')
    print('wrote diagram thumbnails')


def audit_figure():
    """Figure_2: data and target preparation (needs data/audit_examples.npz from export_audit_examples.py)."""
    f = D / 'audit_examples.npz'
    if not f.exists():
        print('skip Figure_2 (data/audit_examples.npz missing)'); return
    z = np.load(f)
    meta = json.loads((D / 'audit_examples.json').read_text(encoding='utf-8'))
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif', 'DejaVu Serif'], 'pdf.fonttype': 42,
                         'mathtext.fontset': 'stix'})
    rows = [r for r in ['benign', 'malignant', 'tumour_free'] if f'{r}__image' in z]
    cols = ['MRI slice', 'Exported label\n(as distributed)', 'Label resized onto MRI\n(direct, no registration)',
            'Reference drawing\n(colour-coded)', 'Reconstructed targets\n$R_E$ (blue), $R_T$ (green)',
            'Zoom: resized label\n(orange) vs target']
    fig, axes = plt.subplots(len(rows), 6, figsize=(7.05, 1.32 * len(rows) + .35))
    axes = np.atleast_2d(axes)
    for r, tag in enumerate(rows):
        m = meta[tag]
        img = z[f'{tag}__image'].astype(np.float32)
        lab = z[f'{tag}__label_raw']
        lab_rs = z[f'{tag}__label_resized']
        draw = z[f'{tag}__draw'].astype(np.float32) / 255
        tum = z[f'{tag}__tumour'] > 0; gl = z[f'{tag}__gland'] > 0
        win = bbox_crop(gl | tum | (lab_rs > 0), pad=.25, minside=160)
        panels = []
        panels.append(mri(img)[win])
        panels.append(np.stack([lab.astype(np.float32) / 255] * 3, -1))
        o = mri(img)
        e = thick(edge(lab_rs > 0), 1)
        o[lab_rs > 0] = .55 * o[lab_rs > 0] + .45 * ORANGE
        o[e] = ORANGE
        panels.append(o[win])
        panels.append(draw[win] if draw.ndim == 3 else np.stack([draw] * 3, -1)[win])
        o = mri(img)
        o[gl | tum] = .55 * o[gl | tum] + .45 * BLUE
        o[tum] = .5 * o[tum] + .5 * GREEN
        o[thick(edge(tum), 1)] = GREEN
        panels.append(o[win])
        from scipy import ndimage
        if tum.any():
            ref_z, lab_z, col_z = tum, lab_rs > 200, GREEN
        else:
            cc, n = ndimage.label(gl)
            big = cc == (1 + int(np.argmax(ndimage.sum(gl, cc, range(1, n + 1))))) if n else gl
            ref_z, lab_z, col_z = big, (lab_rs > 0) & ndimage.binary_dilation(big, iterations=60), BLUE
        zw = bbox_crop(ref_z | lab_z, pad=.35, minside=110)
        o = mri(img)
        o[thick(edge(lab_z), 3)] = ORANGE
        o[thick(edge(ref_z), 1)] = col_z
        panels.append(o[zw])
        for c, p in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(p, interpolation='bilinear'); ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(.5)
            if r == 0:
                ax.set_title(cols[c], fontsize=6.9, pad=3)
        name = {'benign': 'Benign tumour', 'malignant': 'Malignant tumour', 'tumour_free': 'Tumour-free'}[tag]
        axes[r, 0].set_ylabel(name, fontsize=7.4)
        if m.get('direct_dice') is not None:
            axes[r, 2].text(.03, .04, f"tumour Dice {m['direct_dice']:.2f}", transform=axes[r, 2].transAxes, fontsize=6,
                            color='white', bbox=dict(fc='black', alpha=.6, lw=0, pad=1))
        if tag == 'tumour_free':
            axes[r, 4].text(.03, .04, '$R_T$ empty (all background)', transform=axes[r, 4].transAxes, fontsize=6,
                            color='white', bbox=dict(fc='black', alpha=.6, lw=0, pad=1))
        h, w = lab.shape[:2]; H, W = img.shape[:2]
        axes[r, 1].text(.03, .04, f'label {w}×{h}\nMRI {W}×{H}', transform=axes[r, 1].transAxes, fontsize=5.6,
                        color='white', bbox=dict(fc='black', alpha=.6, lw=0, pad=1), linespacing=1.1)
    fig.subplots_adjust(wspace=.03, hspace=.05)
    fig.savefig(ROOT / 'figures' / 'Figure_2.pdf', bbox_inches='tight', pad_inches=.02)
    plt.close(fig)
    print('wrote Figure_2.pdf')


if __name__ == '__main__':
    if (D / 'examples.npz').exists():
        examples()
    audit_figure()
