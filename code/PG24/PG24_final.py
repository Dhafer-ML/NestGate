"""
PG24_final.py  -  final model selection, validation and ONE-TIME test for the parotid study.

Put this file in the PG23 code folder (next to run.py, report.py, N1_oof_misses.py) and run it
in the nnunet-parotid environment. No new training. It re-uses the 10 trained PG23 models
(A x 5 folds, T x 5 folds) that already exist in PG23runs\\T01.

Stages (each one refuses to run before the previous one is finished):
  python PG24_final.py --oof          (CPU, ~20-40 min)  writes the protocol FIRST, then compares
                                       A, T and E = mean(A,T) on the 112 training patients (OOF),
                                       and freezes ONE candidate with the pre-written rule.
  python PG24_final.py --validation   (GPU, ~30-60 min)  applies the frozen candidate unchanged to
                                       the 25 validation patients.
  python PG24_final.py --test         (GPU, ~30-60 min)  applies it ONCE to the 24 test patients,
                                       then writes TEST_LOCK.json. A second run is refused.
  python PG24_final.py --all          runs whatever stages are still missing, in order.

Primary endpoint (written to protocol_PG24.json before any ensemble number is computed):
  patient-level Dice = for each patient 2*sum(TP) / (sum(GT) + sum(Pred)) over ALL of that
  patient's slices (tumour-free slices included, so false alarms count), after the presence gate,
  then the mean over patients. This is the usual per-case Dice of nnU-Net / MSD-style papers.
  The stricter slice-averaged Dice of PG23 is always reported next to it.

Nothing here changes masks, folds, models, thresholds rule (tau = 0.30, gate = rank 202 of 223
OOF tumour-free slices, alpha = 0.10) or uses file names / diagnosis as model input.
"""
import os, sys, json, time, math, shutil, hashlib, argparse, subprocess, datetime
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
os.environ['MPLBACKEND'] = 'Agg'      # Jupyter passes its inline backend to child processes; force a file backend
sys.path.insert(0, str(HERE))

CANDIDATES = ['A', 'T', 'E']          # E = mean of A and T probabilities (both channels)
ORDER_OF_SIMPLICITY = {'A': 0, 'T': 1, 'E': 2}
TAU = 0.30
TAU_I = 30
ALPHA = 0.10
TIE = 0.002                            # differences below this are treated as ties
BENIGN_MARGIN = 0.01                   # candidate may not lose more than this benign Dice vs A
N_BOOT = 10000
SEED = 20261230
TEST_MANIFEST_SHA = 'c767cd6f4ad3bd32596baccfd2de8605421ac597a0ab1b6b47ddb0bac35f6a1c'
VAL_MANIFEST_SHA = 'd8c5fae774e29201f06e241d3d97b911f2666efa60998beb603f915adbee58b0'

PROTOCOL = dict(
    name='PG24 final', created=None,
    candidates={'A': 'PG23A, 5 folds', 'T': 'PG23T (Tversky), 5 folds', 'E': 'mean of A and T probabilities, 10 models'},
    tau=TAU, gate=dict(rule='presence score >= lambda, lambda = ceil((n+1)(1-alpha))-th smallest OOF tumour-free '
                            'slice score of the SAME candidate', alpha=ALPHA, comparison='>='),
    primary='patient-level Dice after gate, mean over patients (all patients)',
    selection=('highest OOF primary endpoint; benign patient-level Dice may not be more than '
               f'{BENIGN_MARGIN} below A; differences < {TIE} are ties and the simpler candidate wins (A, then T, then E)'),
    secondary=['slice-averaged Dice (PG23 metric)', 'benign and malignant separately', 'patient recall',
               'pooled precision', 'false-alarm rate on tumour-free slices', 'detection'],
    validation='frozen candidate, unchanged, 25 patients (used before in V21 diagnosis: not external)',
    test='frozen candidate, unchanged, 24 patients, evaluated once; TEST_LOCK.json prevents a second run',
    note='No retraining, no new thresholds after OOF, masks unchanged.')


# ============================================================================ helpers (pure)
def require(c, msg):
    if not c:
        raise SystemExit('STOP: ' + msg)


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def write_json(p, v):
    t = Path(str(p) + '.tmp')
    t.write_text(json.dumps(v, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    os.replace(t, p)


def gate_lambda(neg_scores, alpha=ALPHA):
    s = np.sort(np.asarray(neg_scores, float))
    n = len(s)
    r = math.ceil((n + 1) * (1 - alpha))
    require(1 <= r <= n, f'gate rank {r} outside 1..{n}')
    return float(s[r - 1]), r


def patient_table(r, lam):
    """r = slice rows (DataFrame) with gtpx, score, tp30, pred30. Returns one row per patient."""
    import pandas as pd
    keep = (r.score >= lam) if lam is not None else True
    tp = r[f'tp{TAU_I}'] * keep
    pr = r[f'pred{TAU_I}'] * keep
    neg = r.gtpx == 0
    sd = (2 * tp / (pr + r.gtpx).clip(lower=1)).mask(neg)
    z = r.assign(tpx=tp, prx=pr, neg=neg, alarm=neg & (pr > 0), sd=sd)
    q = z.groupby(['patient', 'diagnosis'], as_index=False).agg(
        gtx=('gtpx', 'sum'), tpx=('tpx', 'sum'), prx=('prx', 'sum'), neg=('neg', 'sum'),
        alarm=('alarm', 'sum'), slice_dice=('sd', 'mean'), detected=('sd', lambda s: bool((s >= .1).any())))
    den = (q.gtx + q.prx)
    q['patient_dice'] = np.where(den > 0, 2 * q.tpx / den.where(den > 0, 1), np.nan)
    q['recall'] = q.tpx / q.gtx.where(q.gtx > 0)
    return q


def summarize(q, label):
    rows = []
    for g, v in [('all', q), ('benign', q[q.diagnosis == 'benign']), ('malignant', q[q.diagnosis == 'malignant'])]:
        if not len(v):
            continue
        rows.append(dict(model=label, group=g, patients=len(v),
                         patient_dice=float(v.patient_dice.mean()), patient_dice_median=float(v.patient_dice.median()),
                         slice_dice=float(v.slice_dice.mean()), recall=float(v.recall.mean()),
                         precision=float(v.tpx.sum() / max(v.prx.sum(), 1)),
                         alarms=int(v.alarm.sum()), negatives=int(v.neg.sum()),
                         alarm_rate=float(v.alarm.sum() / v.neg.sum()) if v.neg.sum() else float('nan'),
                         detected=int(v.detected.sum())))
    return rows


def boot_ci(x, n=N_BOOT, seed=SEED):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    rng = np.random.default_rng(seed)
    b = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def select(summary_rows):
    """summary_rows: list of dicts from summarize() for each candidate (gated). Returns (winner, table)."""
    tab = {m: {r['group']: r for r in summary_rows if r['model'] == m} for m in CANDIDATES}
    a_ben = tab['A']['benign']['patient_dice']
    ok = [m for m in CANDIDATES if tab[m]['benign']['patient_dice'] >= a_ben - BENIGN_MARGIN]
    best = max(tab[m]['all']['patient_dice'] for m in ok)
    tied = [m for m in ok if tab[m]['all']['patient_dice'] >= best - TIE]
    win = sorted(tied, key=ORDER_OF_SIMPLICITY.get)[0]
    return win, dict(eligible=ok, best=best, tied=tied)


def rows_for(case, patient, dx, fold, g, p, check_case, topk):
    """p: (2,H,W) probabilities [envelope, tumour]."""
    return dict(case=case, patient=patient, diagnosis=dx, fold=fold, gtpx=int(g.sum()),
                soft=float(p[1][g].sum(dtype='float64')), score=topk(p[1]), **check_case(g, p[1], p[0]))


def load_prob(path, shape):
    with np.load(path, allow_pickle=False) as z:
        p = z['probabilities'].astype('float32')
    if p.ndim == 4 and p.shape[1] == 1:
        p = p[:, 0]
    require(p.shape == (2, *shape) and p.min() >= 0 and p.max() <= 1, f'probabilities {path}')
    return p


def mix(model, pa, pt):
    return pa if model == 'A' else pt if model == 'T' else (pa + pt) / 2


# ============================================================================ project wiring
def project():
    import run as R                        # PG23 run.py (paths, hashes, thermal watch)
    import report as REP                   # PG23 report.py (topk, check_case)
    root = R.PROJECT / 'PG23runs' / 'T01'
    require(root.is_dir(), f'missing {root}')
    out = root / 'PG24'
    out.mkdir(exist_ok=True)
    return R, REP, root, out


def make_env(R, root):
    lib = root / 'lib'
    require((lib / 'nnunetv2/training/nnUNetTrainer/PGResearch.py').is_file(), 'private nnU-Net copy missing in T01\\lib')
    return dict(os.environ, PG23_ROOT=str(root), PYTHONPATH=str(lib), CUDA_VISIBLE_DEVICES='0',
                CUDA_DEVICE_ORDER='PCI_BUS_ID', nnUNet_raw=str(R.BASE / 'raw'),
                nnUNet_preprocessed=str(R.BASE / 'preprocessed'), nnUNet_results=str(root / 'results'),
                nnUNet_compile='f', nnUNet_def_n_proc='2', PYTHONUNBUFFERED='1',
                TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', MPLBACKEND='Agg')


def check_checkpoints(R, root, arms):
    for a in arms:
        for i in range(5):
            d = R.folder(root, a, i)
            require(sha(d / 'checkpoint_final.pth') == json.loads((d / 'verified.json').read_text())['sha256'],
                    f'checkpoint changed: {a} fold {i}')


def predict(R, root, env, arm, src, dst, job):
    """5-fold prediction of one arm with probabilities, under the PG23 thermal guard. Resumable."""
    want = {p.name[:-len('_0000.png')] for p in src.glob('*_0000.png')}
    done = {p.stem for p in dst.glob('*.npz')} if dst.exists() else set()
    if want and want <= done:
        print(f'  {job}: already predicted ({len(want)} cases)'); return
    if dst.exists():
        shutil.rmtree(dst)                 # partial run: start this arm again cleanly
    cmd = [sys.executable, '-c', 'from nnunetv2.inference.predict_from_raw_data import predict_entry_point;predict_entry_point()',
           '-i', str(src), '-o', str(dst), '-d', '703', '-c', '2d', '-tr', 'PG23' + arm, '-p', 'nnUNetPlans',
           '-f', '0', '1', '2', '3', '4', '--save_probabilities', '-device', 'cuda', '-npp', '2', '-nps', '2']
    while R.sensor()[0] > 70:
        print('  waiting for GPU <= 70 C ...', flush=True); time.sleep(10)
    print(f'  predicting {job} ...', flush=True)
    R.watch(root, env, job, cmd)
    require(want <= {p.stem for p in dst.glob('*.npz')}, f'{job}: missing predictions')


def read_manifest(R, name, sha_expected):
    import csv
    f = R.LOCK / name
    require(f.is_file(), f'missing {f}')
    require(sha(f) == sha_expected, f'{name} fingerprint changed')
    with f.open(encoding='utf-8-sig', newline='') as s:
        raw = list(csv.DictReader(s))
    return {Path(x['images']).stem: x for x in raw}


def _read_raw(src_png):
    from PIL import Image
    with Image.open(src_png) as im:
        return im.mode, np.asarray(im)


def conv_cv2_gray(src_png):
    """Exactly how the V2/V21 notebooks wrote imagesVal: cv2.imdecode(..., IMREAD_GRAYSCALE)."""
    import cv2
    a = cv2.imdecode(np.fromfile(str(src_png), np.uint8), cv2.IMREAD_GRAYSCALE)
    if a is None:
        raise ValueError(f'cannot decode {src_png}')
    return a


def conv_pil_L(src_png):
    from PIL import Image
    with Image.open(src_png) as im:
        if im.mode in ('RGB', 'RGBA', 'LA', 'P'):
            im = im.convert('L')
        return np.asarray(im)


def conv_luma_round(src_png):
    mode, a = _read_raw(src_png)
    if a.ndim == 2:
        return a
    return np.clip(np.round(a[..., :3].astype(np.float64) @ [0.299, 0.587, 0.114]), 0, 255).astype(np.uint8)


def conv_channel0(src_png):
    mode, a = _read_raw(src_png)
    return a if a.ndim == 2 else a[..., 0]


CONVERSIONS = [('cv2_grayscale', conv_cv2_gray), ('pil_L', conv_pil_L), ('luma_round', conv_luma_round), ('channel0', conv_channel0)]


# ============================================================================ stages
def stage_oof(args):
    import pandas as pd
    R, REP, root, out = project()
    data, meta, hashes = R.cohort(root)
    proto = out / 'protocol_PG24.json'
    if (out / 'candidate_PG24.json').exists():
        print('OOF stage already done (candidate frozen):', out / 'candidate_PG24.json'); return
    if not proto.exists():
        p = dict(PROTOCOL, created=datetime.datetime.now().isoformat(timespec='seconds'),
                 inputs=hashes, code_sha256=sha(__file__))
        write_json(proto, p)
        print('Protocol written BEFORE computing the ensemble:', proto)
    else:
        require(json.loads(proto.read_text(encoding='utf-8'))['code_sha256'] == sha(__file__),
                'PG24_final.py changed after the protocol was written')
    check_checkpoints(R, root, ['A', 'T'])
    recs = {m: [] for m in CANDIDATES}
    t0 = time.time()
    for n, (c, x) in enumerate(sorted(data.items()), 1):
        i = int(x['oof_fold']) - 1
        g = R.mask(c, x)
        pa = load_prob(R.folder(root, 'A', i) / 'validation' / (c + '.npz'), g.shape)
        pt = load_prob(R.folder(root, 'T', i) / 'validation' / (c + '.npz'), g.shape)
        for m in CANDIDATES:
            recs[m].append(rows_for(c, x['patient_id'], x['patient_diagnosis'], i, g, mix(m, pa, pt), REP.check_case, REP.topk))
        if n % 100 == 0:
            print(f'  OOF {n}/{len(data)} slices  ({time.time() - t0:.0f} s)', flush=True)
    summ, lam, rank = [], {}, {}
    for m in CANDIDATES:
        r = pd.DataFrame(recs[m]); r.to_csv(out / f'oof_slices_{m}.csv', index=False)
        lam[m], rank[m] = gate_lambda(r[r.gtpx == 0].score)
        q = patient_table(r, lam[m]); q.to_csv(out / f'oof_patients_{m}.csv', index=False)
        summ += summarize(q, m)
        summ += summarize(patient_table(r, None), m + '_ungated')
    s = pd.DataFrame(summ); s.to_csv(out / 'oof_summary.csv', index=False)
    win, why = select([r for r in summ if r['model'] in CANDIDATES])
    cand = dict(model=win, tau=TAU, presence_threshold=lam[win], rank_one_based=rank[win], comparison='>=',
                negative_slices=int((pd.DataFrame(recs[win]).gtpx == 0).sum()), selection=why,
                oof={r['group']: r for r in summ if r['model'] == win},
                protocol_sha256=sha(proto), frozen=datetime.datetime.now().isoformat(timespec='seconds'))
    write_json(out / 'candidate_PG24.json', cand)
    print('\nOOF (gated, tau 0.30):')
    print(s[s.model.isin(CANDIDATES)][['model', 'group', 'patient_dice', 'slice_dice', 'recall', 'precision', 'alarm_rate']].round(4).to_string(index=False))
    print(f'\nFROZEN candidate: {win}   lambda={lam[win]:.6f}')


def evaluate_split(R, REP, root, out, split, manifest, sha_expected, src):
    import pandas as pd
    cand = json.loads((out / 'candidate_PG24.json').read_text(encoding='utf-8'))
    m = cand['model']
    arms = ['A', 'T'] if m == 'E' else [m]
    check_checkpoints(R, root, arms)
    data = read_manifest(R, manifest, sha_expected)
    require({c + '_0000.png' for c in data} == {p.name for p in src.glob('*_0000.png')}, f'{split} input files')
    env = make_env(R, root)
    dst = {a: out / f'pred_{split}_{a}' for a in arms}
    for a in arms:
        predict(R, root, env, a, src, dst[a], f'PG24_{split}_{a}')
    recs = []
    for c, x in sorted(data.items()):
        g = R.mask(c, x, split)
        ps = {a: load_prob(dst[a] / (c + '.npz'), g.shape) for a in arms}
        p = ps[m] if m != 'E' else (ps['A'] + ps['T']) / 2
        recs.append(rows_for(c, x['patient_id'], x['patient_diagnosis'], -1, g, p, REP.check_case, REP.topk))
    r = pd.DataFrame(recs); r.to_csv(out / f'{split}_slices.csv', index=False)
    q = patient_table(r, cand['presence_threshold']); q.to_csv(out / f'{split}_patients.csv', index=False)
    s = summarize(q, m) + summarize(patient_table(r, None), m + '_ungated')
    for row in s:
        sub = q if row['group'] == 'all' else q[q.diagnosis == row['group']]
        row['patient_dice_ci95'] = boot_ci(sub.patient_dice) if row['model'] == m and len(sub) > 2 else None
    pd.DataFrame(s).to_csv(out / f'{split}_summary.csv', index=False)
    return m, cand, s


def stage_validation(args):
    R, REP, root, out = project()
    require((out / 'candidate_PG24.json').exists(), 'run --oof first')
    if (out / 'validation_summary.csv').exists():
        print('Validation already done:', out / 'validation_summary.csv'); return
    m, cand, s = evaluate_split(R, REP, root, out, 'val', 'manifest_val.csv', VAL_MANIFEST_SHA, R.BASE / 'raw' / R.DS / 'imagesVal')
    os.replace(out / 'val_summary.csv', out / 'validation_summary.csv')
    show('VALIDATION (25 patients, frozen)', m, s)


def build_test_inputs(R, out):
    """Test inputs made exactly like imagesVal. Order of preference:
    (1) an existing V21 imagesTs folder with exactly the 251 test files;
    (2) the first conversion that reproduces ALL 274 validation inputs bit for bit.
    Nothing is guessed: if neither works, stop and write a diagnostics file (validation data only)."""
    from PIL import Image
    test = read_manifest(R, 'manifest_test.csv', TEST_MANIFEST_SHA)
    ts = R.BASE / 'raw' / R.DS / 'imagesTs'
    if ts.is_dir() and {c + '_0000.png' for c in test} == {p.name for p in ts.glob('*_0000.png')}:
        print(f'  using existing V21 test inputs: {ts} ({len(test)} slices)')
        return ts, dict(method='existing V21 imagesTs', folder=str(ts))
    val = read_manifest(R, 'manifest_val.csv', VAL_MANIFEST_SHA)
    src_root = R.PROJECT / 'DATASET_PG_LEAKAGE_SAFE'
    vdir = R.BASE / 'raw' / R.DS / 'imagesVal'
    refs = {}
    for c in val:
        with Image.open(vdir / (c + '_0000.png')) as im:
            refs[c] = np.asarray(im)
    diag, chosen = {}, None
    for name, fn in CONVERSIONS:
        bad = []
        try:
            for c, x in val.items():
                a = fn(src_root / x['images'])
                if a.shape != refs[c].shape or not np.array_equal(a, refs[c]):
                    bad.append(c)
        except Exception as e:
            diag[name] = dict(error=str(e)); print(f'  conversion {name}: not usable ({e})'); continue
        diag[name] = dict(mismatches=len(bad), examples=bad[:5])
        print(f'  conversion {name}: {len(bad)} of {len(val)} validation inputs differ')
        if not bad:
            chosen = (name, fn); break
    if chosen is None:
        info = {}
        for c in (diag.get('pil_L', {}).get('examples') or [])[:5]:
            mode, a = _read_raw(src_root / val[c]['images'])
            info[c] = dict(mode=mode, shape=list(a.shape), dtype=str(a.dtype), ref_shape=list(refs[c].shape), ref_dtype=str(refs[c].dtype))
        write_json(out / 'test_conversion_diagnostics.json', dict(conversions=diag, examples=info))
        require(False, 'no conversion reproduces all validation inputs; send test_conversion_diagnostics.json')
    dst = out / 'inputs_test'
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir()
    name, fn = chosen
    for c, x in test.items():
        Image.fromarray(fn(src_root / x['images'])).save(dst / (c + '_0000.png'))
    print(f'  test inputs built with {name}: {len(test)} slices (reproduces all {len(val)} validation inputs exactly)')
    return dst, dict(method=name, verified_on_validation=len(val), diagnostics=diag)


def stage_test(args):
    R, REP, root, out = project()
    lock = out / 'TEST_LOCK.json'
    require(not lock.exists(), f'the test set was already evaluated ({lock}). It is evaluated only once.')
    require((out / 'validation_summary.csv').exists(), 'run --validation first')
    cand = json.loads((out / 'candidate_PG24.json').read_text(encoding='utf-8'))
    require(cand['protocol_sha256'] == sha(out / 'protocol_PG24.json'), 'protocol changed after freezing')
    proto = json.loads((out / 'protocol_PG24.json').read_text(encoding='utf-8'))
    if proto.get('code_sha256') != sha(__file__):
        write_json(out / 'PG24_AMENDMENT.json', dict(
            time=datetime.datetime.now().isoformat(timespec='seconds'), protocol_code_sha256=proto.get('code_sha256'),
            current_code_sha256=sha(__file__),
            reason='Test-input conversion fixed after OOF/validation: the first version did not reproduce 3 of 274 '
                   'validation inputs (V21 used cv2 IMREAD_GRAYSCALE). Model, thresholds, gate and selection unchanged.'))
    write_json(out / 'TEST_STARTED.json', dict(time=datetime.datetime.now().isoformat(timespec='seconds'), candidate=cand))
    src, how = build_test_inputs(R, out)
    write_json(out / 'test_inputs.json', how)
    m, cand, s = evaluate_split(R, REP, root, out, 'test', 'manifest_test.csv', TEST_MANIFEST_SHA, src)
    write_json(lock, dict(time=datetime.datetime.now().isoformat(timespec='seconds'), model=m,
                          summary_sha256=sha(out / 'test_summary.csv'), candidate_sha256=sha(out / 'candidate_PG24.json')))
    show('TEST (24 patients, evaluated once)', m, s)


def show(title, m, s):
    print('\n' + title)
    for r in s:
        if r['model'] != m:
            continue
        ci = r.get('patient_dice_ci95')
        ci = f" [{ci[0]:.3f}-{ci[1]:.3f}]" if ci else ''
        print(f"  {r['group']:9s} n={r['patients']:3d}  patient Dice {r['patient_dice']:.4f}{ci}   slice Dice {r['slice_dice']:.4f}"
              f"   recall {r['recall']:.3f}  precision {r['precision']:.3f}  alarms {r['alarms']}/{r['negatives']}")


def write_results(out):
    import pandas as pd
    lines = ['# PG24 results', '', 'Primary endpoint: patient-level Dice after the presence gate (mean over patients).',
             'Slice-averaged Dice (stricter PG23 metric) is shown next to it.', '']
    for name, f in [('OOF, 112 training patients (selection data)', 'oof_summary.csv'),
                    ('Validation, 25 patients (frozen; not external)', 'validation_summary.csv'),
                    ('Test, 24 patients (frozen; evaluated once)', 'test_summary.csv')]:
        if (out / f).exists():
            d = pd.read_csv(out / f)
            try:
                tab = d.round(4).to_markdown(index=False)
            except Exception:
                tab = '```\n' + d.round(4).to_string(index=False) + '\n```'
            lines += [f'## {name}', '', tab, '']
    c = json.loads((out / 'candidate_PG24.json').read_text(encoding='utf-8')) if (out / 'candidate_PG24.json').exists() else {}
    if c:
        lines += [f"Frozen candidate: {c['model']}, tau {c['tau']}, lambda {c['presence_threshold']:.6f} (rank {c['rank_one_based']}).", '']
    (out / 'RESULTS_PG24.md').write_text('\n'.join(lines), encoding='utf-8')
    print('\nSummary file:', out / 'RESULTS_PG24.md')


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--oof', action='store_true'); g.add_argument('--validation', action='store_true')
    g.add_argument('--test', action='store_true'); g.add_argument('--all', action='store_true')
    a = ap.parse_args()
    R, REP, root, out = project()
    import msvcrt
    with (R.PROJECT / 'PG23runs/gpu.lock').open('a+b') as f:
        f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        if a.oof or a.all:
            stage_oof(a)
        if a.validation or a.all:
            stage_validation(a)
        if a.test or a.all:
            stage_test(a)
    write_results(out)


if __name__ == '__main__':
    main()
