"""
export_for_figures.py - collects what the redesigned manuscript figures need from the PG23/PG24 run.
Read-only: nothing in the project is changed.

RUN IN THE nnunet-parotid ENVIRONMENT (it needs torch + nnunetv2):
    conda activate nnunet-parotid
    python export_for_figures.py
(In Jupyter: put the file in the notebook folder and run   !"C:\\Users\\Tabor2021\\anaconda3\\envs\\nnunet-parotid\\python.exe" export_for_figures.py )

Writes  PG23runs\\T01\\PG24\\paper_export\\  and  PAPER_EXPORT_for_Claude_<time>.zip  (send this zip):
  architecture.json   nnU-Net 2D plan, layer widths, strides, feature-map sizes, parameters, GFLOPs, GPU time
  examples.npz        cropped arrays for 3 test slices: MRI, reference gland/tumour, p_envelope, p_tumour,
                      thresholded and final masks, presence score  (used to draw the architecture figure)
  qualitative.npz     cropped MRI / reference / prediction of the 6 fixed-rule test cases (Fig. qualitative)
  examples_preview.png quick look at the exported crops
"""
import json, sys, time, zipfile, datetime, traceback
from pathlib import Path
import numpy as np

PROJECT = Path(r'C:\Users\Tabor2021\anaconda3\Pretoid Dataset Models')
_a = [a for a in sys.argv[1:] if not a.startswith('-') and Path(a).is_dir()]
if _a:
    PROJECT = Path(_a[0])
BASE = PROJECT / 'parotid_nnunet_v21_full' / 'cohort_v2_verified' / 'nnUNet'
DS = 'Dataset703_PGTumourRegions'
ROOT = PROJECT / 'PG23runs' / 'T01'
OUT = ROOT / 'PG24'
DEST = OUT / 'paper_export'
DEST.mkdir(exist_ok=True)
info, errors = {}, {}


def step(name):
    def deco(fn):
        try:
            fn()
            print('OK  ', name)
        except Exception as e:
            errors[name] = ''.join(traceback.format_exception_only(type(e), e)).strip()
            print('FAIL', name, '->', errors[name])
        return fn
    return deco


# ------------------------------------------------------------------ 1. plan
@step('plan')
def _plan():
    plans = json.loads((BASE / 'preprocessed' / DS / 'nnUNetPlans.json').read_text(encoding='utf-8'))
    c = plans['configurations']['2d']
    info['plan_2d'] = {k: c.get(k) for k in ['patch_size', 'batch_size', 'spacing', 'median_image_size_in_voxels',
                                             'normalization_schemes', 'use_mask_for_norm', 'architecture',
                                             'batch_dice', 'data_identifier']}
    ds = json.loads((BASE / 'preprocessed' / DS / 'dataset.json').read_text(encoding='utf-8'))
    info['dataset_json'] = {k: ds.get(k) for k in ['labels', 'regions_class_order', 'channel_names', 'numTraining', 'file_ending']}


# ------------------------------------------------------------------ 2. parameters from the trained checkpoints
@step('parameters')
def _params():
    import torch
    out = {}
    for arm in ['A']:
        ck = ROOT / 'results' / DS / f'PG23{arm}__nnUNetPlans__2d' / 'fold_0' / 'checkpoint_final.pth'
        sd = torch.load(ck, map_location='cpu', weights_only=False)
        w = sd['network_weights']
        n = sum(v.numel() for v in w.values() if hasattr(v, 'numel') and v.dtype.is_floating_point)
        enc = sum(v.numel() for k, v in w.items() if k.startswith('encoder') and v.dtype.is_floating_point)
        dec = sum(v.numel() for k, v in w.items() if k.startswith('decoder') and v.dtype.is_floating_point)
        out[arm] = dict(parameters=int(n), encoder=int(enc), decoder=int(dec), tensors=len(w),
                        trainer=sd.get('trainer_name'), init_args=str(sd.get('init_args', {}).get('configuration')))
    info['checkpoint_parameters'] = out


# ------------------------------------------------------------------ 3. network: feature maps, FLOPs, time
@step('network')
def _net():
    import torch
    from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
    plans = json.loads((BASE / 'preprocessed' / DS / 'nnUNetPlans.json').read_text(encoding='utf-8'))
    a = plans['configurations']['2d']['architecture']
    net = get_network_from_plans(a['network_class_name'], a['arch_kwargs'], a['_kw_requires_import'], 1, 2,
                                 allow_init=True, deep_supervision=False)
    net.eval()
    info['network_class'] = a['network_class_name']
    info['arch_kwargs'] = {k: (v if not isinstance(v, (list, tuple)) else list(v)) for k, v in a['arch_kwargs'].items()
                           if k in ['n_stages', 'features_per_stage', 'kernel_sizes', 'strides', 'n_conv_per_stage',
                                    'n_conv_per_stage_decoder', 'conv_op', 'norm_op', 'nonlin', 'conv_bias']}
    info['network_parameters'] = int(sum(p.numel() for p in net.parameters()))
    ps = plans['configurations']['2d']['patch_size']
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = net.to(dev)
    x = torch.zeros(1, 1, *ps, device=dev)
    shapes = []
    hooks = [s.register_forward_hook(lambda m, i, o, k=k: shapes.append((k, list(o.shape)))) for k, s in enumerate(net.encoder.stages)]
    with torch.no_grad():
        y = net(x)
    for h in hooks:
        h.remove()
    info['encoder_feature_maps'] = shapes
    info['output_shape'] = list(y.shape)
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with torch.no_grad(), FlopCounterMode(display=False) as f:
            net(x)
        info['gflops_per_patch_forward'] = round(f.get_total_flops() / 1e9, 2)
    except Exception as e:
        errors['flops'] = str(e)
    if dev.type == 'cuda':
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            for _ in range(5):
                net(x)
            torch.cuda.synchronize(); t = time.time()
            for _ in range(20):
                net(x)
            torch.cuda.synchronize()
        info['gpu_ms_per_forward_fp16'] = round((time.time() - t) / 20 * 1000, 1)
        info['gpu'] = torch.cuda.get_device_name(0)
        info['inference_note'] = 'deployed ensemble = 5 folds x 4 mirrored passes per slice'


# ------------------------------------------------------------------ 4. example crops
@step('examples')
def _examples():
    import pandas as pd
    from PIL import Image
    cand = json.loads((OUT / 'candidate_PG24.json').read_text(encoding='utf-8'))
    tau, lam = float(cand['tau']), float(cand['presence_threshold'])
    inputs = OUT / 'inputs_test'
    ti = OUT / 'test_inputs.json'
    if ti.exists() and json.loads(ti.read_text()).get('method') == 'existing V21 imagesTs':
        inputs = Path(json.loads(ti.read_text())['folder'])
    src = PROJECT / 'DATASET_PG_LEAKAGE_SAFE' / 'verified_only' / 'test'
    sl = pd.read_csv(OUT / 'test_slices.csv')
    pt = pd.read_csv(OUT / 'test_patients.csv')
    ben = pt[pt.diagnosis == 'benign'].sort_values('patient_dice')
    mal = pt[pt.diagnosis == 'malignant'].sort_values('patient_dice', ascending=False)
    pick = {}
    pick['benign'] = sl[(sl.patient == ben.iloc[-1].patient) & (sl.gtpx > 0)].sort_values('gtpx').iloc[-1].case
    pick['malignant'] = sl[(sl.patient == mal.iloc[1].patient) & (sl.gtpx > 0)].sort_values('gtpx').iloc[-1].case
    neg = sl[(sl.gtpx == 0) & (sl.pred30 > 0)].sort_values('score')
    if len(neg):
        pick['tumour_free_gated'] = neg.iloc[0].case          # tumour-free slice with candidate pixels, lowest score
    arrays, meta = {}, {}

    def rd(p):
        a = np.asarray(Image.open(p))
        return a[..., 0] if a.ndim == 3 else a

    for tag, case in pick.items():
        img = rd(inputs / f'{case}_0000.png').astype(np.float32)
        tum = rd(src / 'masks_tumor' / f'{case}.png') > 127
        gl = rd(src / 'masks_gland' / f'{case}.png') > 127 if (src / 'masks_gland' / f'{case}.png').exists() else np.zeros_like(tum)
        with np.load(OUT / 'pred_test_A' / f'{case}.npz') as z:
            p = z['probabilities'].astype(np.float32)
        if p.ndim == 4:
            p = p[:, 0]
        pe, ptm = p[0], p[1]
        k = min(ptm.size, max(16, round(0.00025 * ptm.size)))
        s = float(np.partition(ptm.ravel(), -k)[-k:].mean())
        thr = ptm >= tau
        fin = thr & (s >= lam)
        m = gl | tum | (pe >= .5) | thr
        ys, xs = np.nonzero(m)
        h, w = img.shape
        if len(ys):
            cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
            side = int(max(ys.max() - ys.min(), xs.max() - xs.min()) * 1.25) + 60
        else:
            cy, cx, side = h // 2, w // 2, min(h, w) // 2
        side = min(side, h, w)
        y0 = int(np.clip(cy - side // 2, 0, h - side)); x0 = int(np.clip(cx - side // 2, 0, w - side))
        sl_ = (slice(y0, y0 + side), slice(x0, x0 + side))
        for nm, arr, dt in [('image', img, np.float16), ('ref_tumour', tum, np.uint8), ('ref_gland', gl, np.uint8),
                            ('p_envelope', pe, np.float16), ('p_tumour', ptm, np.float16), ('thresholded', thr, np.uint8),
                            ('final', fin, np.uint8)]:
            arrays[f'{tag}__{nm}'] = arr[sl_].astype(dt)
        meta[tag] = dict(score=round(s, 6), kept=bool(s >= lam), k=int(k), full_shape=[h, w], crop=[y0, x0, side],
                         ref_tumour_px=int(tum.sum()), final_px=int(fin.sum()), thresholded_px=int(thr.sum()),
                         diagnosis=str(sl[sl.case == case].diagnosis.iloc[0]))
    np.savez_compressed(DEST / 'examples.npz', **arrays)
    info['examples'] = meta
    info['tau'], info['lambda'] = tau, lam
    try:
        from matplotlib.figure import Figure
        tags = list(pick)
        fig = Figure(figsize=(10, 2.2 * len(tags)))
        ax = fig.subplots(len(tags), 6, squeeze=False)
        for r, t in enumerate(tags):
            for c, nm in enumerate(['image', 'ref_tumour', 'p_envelope', 'p_tumour', 'thresholded', 'final']):
                ax[r, c].imshow(arrays[f'{t}__{nm}'].astype(np.float32), cmap='gray' if nm == 'image' else 'viridis')
                ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
                ax[r, c].set_title(f'{t}: {nm}' if c == 0 else nm, fontsize=7)
        fig.tight_layout(); fig.savefig(DEST / 'examples_preview.png', dpi=110)
    except Exception as e:
        errors['preview'] = str(e)



# ------------------------------------------------------------------ 5. qualitative crops (6 fixed-rule test cases)
@step('qualitative')
def _qual():
    import pandas as pd
    from PIL import Image
    cand = json.loads((OUT / 'candidate_PG24.json').read_text(encoding='utf-8'))
    tau, lam = float(cand['tau']), float(cand['presence_threshold'])
    inputs = OUT / 'inputs_test'
    ti = OUT / 'test_inputs.json'
    if ti.exists() and json.loads(ti.read_text()).get('method') == 'existing V21 imagesTs':
        inputs = Path(json.loads(ti.read_text())['folder'])
    src = PROJECT / 'DATASET_PG_LEAKAGE_SAFE' / 'verified_only' / 'test'
    sl = pd.read_csv(OUT / 'test_slices.csv'); pt = pd.read_csv(OUT / 'test_patients.csv')
    ben = pt[pt.diagnosis == 'benign'].sort_values('patient_dice').reset_index(drop=True)
    mal = pt[pt.diagnosis == 'malignant'].sort_values('patient_dice', ascending=False).reset_index(drop=True)
    rows = [('benign_best', ben.iloc[-1]), ('benign_median', ben.iloc[len(ben) // 2]), ('benign_worst', ben.iloc[0])]
    rows += [(f'malignant_{i + 1}', r) for i, r in mal.iterrows()]
    arr, meta = {}, {}

    def rd(p):
        a = np.asarray(Image.open(p))
        return a[..., 0] if a.ndim == 3 else a

    for tag, prow in rows:
        case = sl[(sl.patient == prow.patient) & (sl.gtpx > 0)].sort_values('gtpx').iloc[-1].case
        img = rd(inputs / f'{case}_0000.png').astype(np.float32)
        ref = rd(src / 'masks_tumor' / f'{case}.png') > 127
        with np.load(OUT / 'pred_test_A' / f'{case}.npz') as z:
            p = z['probabilities'].astype(np.float32)
        if p.ndim == 4:
            p = p[:, 0]
        k = min(p[1].size, max(16, round(0.00025 * p[1].size)))
        sc = float(np.partition(p[1].ravel(), -k)[-k:].mean())
        pred = (p[1] >= tau) & (sc >= lam)
        m = ref | pred
        ys, xs = np.nonzero(m); h, w = img.shape
        cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
        side = min(int(max(ys.max() - ys.min(), xs.max() - xs.min())) + 140, h, w)
        y0 = int(np.clip(cy - side // 2, 0, h - side)); x0 = int(np.clip(cx - side // 2, 0, w - side))
        q = (slice(y0, y0 + side), slice(x0, x0 + side))
        arr[f'{tag}__image'] = img[q].astype(np.float16); arr[f'{tag}__ref'] = ref[q].astype(np.uint8)
        arr[f'{tag}__pred'] = pred[q].astype(np.uint8); arr[f'{tag}__p_tumour'] = p[1][q].astype(np.float16)
        inter = int((ref & pred).sum())
        meta[tag] = dict(patient_dice=round(float(prow.patient_dice), 4),
                         slice_dice=round(2 * inter / max(int(ref.sum() + pred.sum()), 1), 4),
                         diagnosis=str(prow.diagnosis), score=round(sc, 6))
    np.savez_compressed(DEST / 'qualitative.npz', **arr)
    info['qualitative'] = meta

info['errors'] = errors
(DEST / 'architecture.json').write_text(json.dumps(info, indent=2, default=str), encoding='utf-8')
z = DEST / f"PAPER_EXPORT_for_Claude_{datetime.datetime.now():%Y%m%d_%H%M}.zip"
with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as f:
    for n in ['architecture.json', 'examples.npz', 'qualitative.npz', 'examples_preview.png']:
        if (DEST / n).exists():
            f.write(DEST / n, n)
print('\nSaved in :', DEST)
print('Send     :', z)
if errors:
    print('Some steps failed (details are inside architecture.json); send the zip anyway.')
