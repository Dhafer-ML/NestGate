"""
export_audit_examples.py - collects the images for the manuscript figure "Annotation audit and target preparation"
(read-only: nothing in the dataset or in the runs is modified).

Run in the nnunet-parotid environment (no GPU needed):
    python export_audit_examples.py
    python export_audit_examples.py "D:\\path\\to\\Pretoid Dataset Models" --src "D:\\path\\to\\DATASET PG"
(--src = the ORIGINAL exported dataset that contains  benign PG\\LABEL  and  benign PG\\DRAW IMAGE ; it is searched
 automatically under the project folder and its parent if not given)

Writes  PG23runs\\T01\\PG24\\paper_export_audit\\  and  AUDIT_EXPORT_for_Claude_<time>.zip  (send this zip):
  audit_examples.npz   for 3 TRAINING slices (benign tumour, malignant tumour, tumour-free):
                       MRI, exported LABEL as distributed, LABEL resized directly onto the MRI grid,
                       colour drawing, reconstructed tumour and gland masks
  audit_examples.json  selection rule, file names, sizes, direct-resize tumour Dice
  slices_*.csv         per-slice results of the PG24 run with anonymised patient codes (for per-fold panels)
  audit_preview.png    quick look
Selection rule (fixed, no manual choice): training split only, quarantined patient excluded;
  malignant  = the slice whose direct-resize tumour Dice is closest to the median over all malignant training slices
  benign     = the benign training slice with the median tumour area
  tumour-free= a tumour-free slice of the same malignant patient (median gland area), else of any training patient
"""
import datetime, json, re, sys, traceback, zipfile
from pathlib import Path
import numpy as np

PROJECT = Path(r'C:\Users\Tabor2021\anaconda3\Pretoid Dataset Models')
args = [a for a in sys.argv[1:]]
SRC = None
if '--src' in args:
    i = args.index('--src'); SRC = Path(args[i + 1]); del args[i:i + 2]
_a = [a for a in args if not a.startswith('-') and Path(a).is_dir()]
if _a:
    PROJECT = Path(_a[0])
SAFE = PROJECT / 'DATASET_PG_LEAKAGE_SAFE'
OUT = PROJECT / 'PG23runs' / 'T01' / 'PG24'
DEST = OUT / 'paper_export_audit'
DEST.mkdir(parents=True, exist_ok=True)
QUARANTINED = {'B070'}
info, errors = {}, {}


def step(name):
    def deco(fn):
        try:
            fn(); print('OK  ', name)
        except Exception as e:
            errors[name] = ''.join(traceback.format_exception_only(type(e), e)).strip()
            print('FAIL', name, '->', errors[name])
        return fn
    return deco


def rd(p, mode=None):
    from PIL import Image
    im = Image.open(p)
    if mode:
        im = im.convert(mode)
    return np.asarray(im)


def name_key(stem):
    nums = tuple(int(x) for x in re.split(r'[.\-]+', stem) if x.isdigit())
    return ('-' if '-' in stem else '.',) + nums


def find_manifest():
    for n in ['manifest_all.csv', 'manifest.csv']:
        c = sorted(SAFE.rglob(n))
        if c:
            return c[0]
    raise FileNotFoundError(f'manifest_all.csv not found under {SAFE}')


def find_src():
    if SRC is not None:
        return SRC
    roots = [PROJECT, PROJECT.parent]
    for r in roots:
        for depth in range(0, 4):
            for d in r.glob('/'.join(['*'] * depth + ['benign PG'])) if depth else [r / 'benign PG']:
                if d.is_dir() and (d / 'LABEL').is_dir() and (d / 'DRAW IMAGE').is_dir() and not (d / 'LABEL_TUMOR').exists():
                    return d.parent
    raise FileNotFoundError('original dataset (folder with "benign PG/LABEL" and "benign PG/DRAW IMAGE") not found; '
                            'run again with  --src "path\\to\\DATASET PG"')


def index_dir(d):
    out = {}
    if d.is_dir():
        for p in d.iterdir():
            if p.suffix.lower() in ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'):
                out.setdefault(name_key(p.stem), p)
    return out


def dice(a, b):
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else float('nan')


@step('examples')
def _examples():
    import pandas as pd
    from PIL import Image
    m = pd.read_csv(find_manifest(), encoding='utf-8-sig')
    m = m[(m.split == 'train') & (~m.patient_id.isin(QUARANTINED))].copy()
    src = find_src()
    info['src_found'] = True
    cat = {'benign': ('benign PG', 'LABEL', 'DRAW IMAGE'), 'malignant': ('malignant PG', 'LABEL', 'DRAW IMAGE'),
           'normal': ('NORMAL PG', 'label', 'draw image')}
    idx = {k: (index_dir(src / f / l), index_dir(src / f / d)) for k, (f, l, d) in cat.items()}

    def files(r):
        stem = Path(r.source_images).stem
        lab_i, drw_i = idx[r.slice_class]
        return lab_i.get(name_key(stem)), drw_i.get(name_key(stem))

    def tumour_of_label(lab):
        g = lab if lab.ndim == 2 else lab[..., 0]
        return g > 200

    # malignant: direct-resize tumour Dice over all malignant training slices
    mal = m[m.slice_class == 'malignant']
    recs = []
    for _, r in mal.iterrows():
        lf, _ = files(r)
        if lf is None:
            continue
        img = rd(SAFE / r.images, 'L'); tum = rd(SAFE / r.masks_tumor, 'L') > 127
        lab = rd(lf, 'L')
        rs = np.asarray(Image.fromarray(lab).resize((img.shape[1], img.shape[0]), Image.NEAREST))
        recs.append((r.name, dice(tumour_of_label(rs), tum), int(tum.sum())))
    d = pd.DataFrame(recs, columns=['row', 'dice', 'area']).dropna()
    med = float(d.dice.median())
    info['malignant_direct_dice'] = dict(n=int(len(d)), mean=float(d.dice.mean()), median=med,
                                         zero_overlap=int((d.dice == 0).sum()))
    d['dist'] = (d.dice - med).abs()
    pick_m = d.sort_values(['dist', 'area'], ascending=[True, False]).iloc[0].row
    ben = m[m.slice_class == 'benign'].copy()
    ben['area'] = [int((rd(SAFE / p, 'L') > 127).sum()) for p in ben.masks_tumor]
    ben = ben.sort_values('area').reset_index()
    pick_b = ben.iloc[len(ben) // 2]['index']
    pm = m.loc[pick_m, 'patient_id']
    nor = m[(m.slice_class == 'normal') & (m.patient_id == pm)]
    if not len(nor):
        nor = m[m.slice_class == 'normal']
    nor = nor.copy()
    nor['garea'] = [int((rd(SAFE / p, 'L') > 127).sum()) for p in nor.masks_gland]
    nor = nor[nor.garea > 0].sort_values('garea').reset_index()
    pick_n = nor.iloc[len(nor) // 2]['index'] if len(nor) else None
    arrays, meta = {}, {}
    for tag, row in [('benign', pick_b), ('malignant', pick_m), ('tumour_free', pick_n)]:
        if row is None:
            continue
        r = m.loc[row]
        lf, df = files(r)
        img = rd(SAFE / r.images, 'L')
        tum = rd(SAFE / r.masks_tumor, 'L') > 127; gl = rd(SAFE / r.masks_gland, 'L') > 127
        lab = rd(lf, 'L') if lf is not None else np.zeros_like(img)
        rs = np.asarray(Image.fromarray(lab).resize((img.shape[1], img.shape[0]), Image.NEAREST))
        drw = rd(df, 'RGB') if df is not None else np.stack([img] * 3, -1)
        if drw.shape[:2] != img.shape:
            drw = np.asarray(Image.fromarray(drw).resize((img.shape[1], img.shape[0]), Image.BILINEAR))
        arrays.update({f'{tag}__image': img.astype(np.uint8), f'{tag}__label_raw': lab.astype(np.uint8),
                       f'{tag}__label_resized': rs.astype(np.uint8), f'{tag}__draw': drw.astype(np.uint8),
                       f'{tag}__tumour': tum.astype(np.uint8), f'{tag}__gland': gl.astype(np.uint8)})
        meta[tag] = dict(image_size=[int(img.shape[1]), int(img.shape[0])], label_size=[int(lab.shape[1]), int(lab.shape[0])],
                         direct_dice=dice(tumour_of_label(rs), tum) if tum.any() else None,
                         tumour_px=int(tum.sum()), gland_px=int(gl.sum()), diagnosis=str(r.patient_diagnosis),
                         label_found=lf is not None, drawing_found=df is not None)
    np.savez_compressed(DEST / 'audit_examples.npz', **arrays)
    meta['rule'] = __doc__.split('Selection rule')[1].strip()
    (DEST / 'audit_examples.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    info['examples'] = {k: v for k, v in meta.items() if k != 'rule'}
    try:
        from matplotlib.figure import Figure
        tags = [t for t in ['benign', 'malignant', 'tumour_free'] if f'{t}__image' in arrays]
        fig = Figure(figsize=(12, 2.2 * len(tags)))
        ax = fig.subplots(len(tags), 6, squeeze=False)
        for i, t in enumerate(tags):
            for j, k in enumerate(['image', 'label_raw', 'label_resized', 'draw', 'tumour', 'gland']):
                a = arrays[f'{t}__{k}']
                ax[i, j].imshow(a, cmap=None if a.ndim == 3 else 'gray'); ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
                ax[i, j].set_title(f'{t}: {k}' if j == 0 else k, fontsize=7)
        fig.tight_layout(); fig.savefig(DEST / 'audit_preview.png', dpi=100)
    except Exception as e:
        errors['preview'] = str(e)


@step('slice tables')
def _slices():
    import pandas as pd
    codes = {}
    for f in ['oof_slices_A.csv', 'oof_slices_T.csv', 'val_slices.csv', 'test_slices.csv']:
        p = OUT / f
        if not p.exists():
            continue
        t = pd.read_csv(p)
        for pid in sorted(t.patient.unique()):
            codes.setdefault(pid, f'P{len(codes) + 1:03d}')
        t['patient'] = t.patient.map(codes)
        t = t.drop(columns=[c for c in ['case'] if c in t.columns])
        t.to_csv(DEST / f'slices_{f}', index=False)


info['errors'] = errors
(DEST / 'audit_export_info.json').write_text(json.dumps(info, indent=2, default=str), encoding='utf-8')
z = DEST / f"AUDIT_EXPORT_for_Claude_{datetime.datetime.now():%Y%m%d_%H%M}.zip"
with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as zf:
    for p in DEST.iterdir():
        if p.suffix in ('.npz', '.json', '.csv', '.png'):
            zf.write(p, p.name)
print('\nSaved in :', DEST)
print('Send     :', z)
if errors:
    print('Some steps failed (details are inside audit_export_info.json); send the zip anyway.')
