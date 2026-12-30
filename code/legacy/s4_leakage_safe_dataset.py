# # Parotid MRI — leakage-safe dataset (ready for models)
# **المدخلات:** `CORRECT_DATA_FULL` (ناتج دفتر المحاذاة) + `SLICES_MASTER.csv`.
# **المخرجات:** نسخة منفصلة فعليًا لكل قسم (train / val / test) بنسختين: `full` (2,110) و `verified_only` (1,785).
# 
# Checks performed before anything is copied:
# 1. Every file exists; IMAGE is byte-identical to the audited original (SHA-256).
# 2. Every mask has exactly the IMAGE height × width; mask values and classes are valid.
# 3. **Leakage:** each patient in exactly one split / one CV fold; no identical image in two splits;
#    near-duplicates between different patients are found (dHash) and **verified at pixel level**; patient IDs whose
#    scans are duplicated are **merged into one patient group** and moved into one split; DRAW IMAGE is never a model input.
# 4. Normalisation statistics are computed on the **training split only**.
# 5. The final dataset is frozen with a checksum manifest.
# 
# Run all cells in order. Requirements: `numpy pandas pillow` (optional: `torch` for the loader example).

# ============================== SETTINGS ==============================
import os
from pathlib import Path
DATA      = Path(os.environ.get("PG_DATA",   r"C:\Users\Tabor2021\anaconda3\Pretoid Dataset Models\CORRECT_DATA_FULL"))
MASTER    = Path(os.environ.get("PG_MASTER", str(DATA / "QC" / "SLICES_MASTER.csv")))   # put SLICES_MASTER.csv here
OUT_SAFE  = Path(os.environ.get("PG_SAFE",   str(DATA.parent / "DATASET_PG_LEAKAGE_SAFE")))
VARIANTS  = {"full": None, "verified_only": "verified == 1"}    # pandas query per variant
COPY_FILES = True          # physically separate folders per split (recommended)
NEAR_DUP_MAX_HAMMING = 4   # dHash distance (0-64): candidate near-duplicate
CONFIRM_NCC  = 0.98        # pixel-level correlation (body crop, 128 px) that confirms the same scan
PROBABLE_NCC = 0.95        # 0.95-0.98: listed for visual review
MERGE_MIN_CONFIRMED = 2    # confirmed slice pairs needed to treat two patient IDs as one patient
EXCLUDE_DUPLICATE_COPIES = True   # keep one copy of a duplicated slice in the model-ready folders
KNOWN_DIFFERENT = []       # e.g. [("M002", "M018")] if visual review shows two IDs are NOT the same patient
OVERWRITE = True           # rebuild DATASET_PG_LEAKAGE_SAFE (never touches DATA)
print("DATA  :", DATA, DATA.is_dir()); print("MASTER:", MASTER, MASTER.is_file()); print("OUT   :", OUT_SAFE)

import hashlib, json, shutil, time
from datetime import datetime
import numpy as np, pandas as pd
from PIL import Image

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()

m = pd.read_csv(MASTER)
PATH_COLS = ["image_path", "label_path", "label_gland_path", "label_tumor_path", "label_class_id_path"]
print(m.shape); display(pd.crosstab(m.split, m.slice_class, margins=True))
report = {"created": datetime.now().isoformat(timespec="seconds"), "data": str(DATA), "checks": {}}
def record(name, ok, detail):
    report["checks"][name] = {"passed": bool(ok), "detail": detail}
    print(("PASS " if ok else "FAIL ") + name + " — " + (detail if isinstance(detail, str) else json.dumps(detail)[:300]))

# ## 1. File and mask integrity

missing = [str(DATA / p) for c in PATH_COLS for p in m[c] if not (DATA / p).is_file()]
record("files_exist", not missing, f"{len(missing)} missing" + (f", e.g. {missing[:3]}" if missing else ""))

t0 = time.time(); bad_hash, size_bad, value_bad, class_bad, empty_tumor, tumor_in_normal = [], [], [], [], [], []
for r in m.itertuples():
    ip = DATA / r.image_path
    if sha256(ip) != r.image_sha256: bad_hash.append(r.image_path)
    with Image.open(ip) as im: W, H = im.size
    arrs = {}
    for c in PATH_COLS[1:]:
        with Image.open(DATA / getattr(r, c)) as mk:
            a = np.asarray(mk)
        if a.shape[:2] != (H, W): size_bad.append(getattr(r, c))
        arrs[c] = a
    lab, gl, tu, cid = (arrs[c] for c in PATH_COLS[1:])
    if not (set(np.unique(lab)) <= {0, 127, 255} and set(np.unique(gl)) <= {0, 255}
            and set(np.unique(tu)) <= {0, 255} and set(np.unique(cid)) <= {0, 1, 2}):
        value_bad.append(r.image_path); continue
    if lab.shape == gl.shape == tu.shape == cid.shape:
        if not (np.array_equal(lab == 127, gl > 0) and np.array_equal(lab == 255, tu > 0)
                and np.array_equal(cid == 1, gl > 0) and np.array_equal(cid == 2, tu > 0)):
            class_bad.append(r.image_path)
    if r.slice_class == "normal" and (tu > 0).any(): tumor_in_normal.append(r.image_path)
    if r.slice_class != "normal" and not (tu > 0).any(): empty_tumor.append(r.image_path)
print(f"checked {len(m)} slices in {time.time()-t0:.0f}s")
record("image_sha256_matches_audit", not bad_hash, f"{len(bad_hash)} changed images")
record("mask_size_equals_image", not size_bad, f"{len(size_bad)} masks with different size")
record("mask_values_valid", not value_bad, f"{len(value_bad)} files with unexpected values")
record("mask_classes_consistent", not class_bad, f"{len(class_bad)} slices where LABEL/GLAND/TUMOR/CLASS_ID disagree")
record("no_tumor_in_normal", not tumor_in_normal, f"{len(tumor_in_normal)} normal slices with tumor pixels")
report["checks"]["lesion_slices_with_empty_tumor"] = {"passed": True, "detail": f"{len(empty_tumor)} (information only)", "files": empty_tumor}
print(f"INFO lesion slices with empty tumor mask: {len(empty_tumor)}")

# ## 2. Leakage checks

# L1 patient in exactly one split and one CV fold
ps = m.groupby("patient_id").agg(n_split=("split", "nunique"), n_fold=("cv_fold", "nunique"))
record("L1_patient_in_one_split", (ps.n_split == 1).all(), f"{(ps.n_split > 1).sum()} patients in >1 split")
record("L1_patient_in_one_cv_fold", (ps.n_fold == 1).all(), f"{(ps.n_fold > 1).sum()} patients in >1 fold")

# L2 identical images (byte level) anywhere in the dataset
dup = m[m.image_sha256.duplicated(keep=False)]
cross = dup.groupby("image_sha256").split.nunique()
record("L2_no_identical_image_across_splits", (cross <= 1).all() if len(cross) else True,
       f"{len(dup)} slices share a hash; {(cross > 1).sum() if len(cross) else 0} hashes span >1 split")

# L3a candidates: dHash near-duplicates between DIFFERENT patients
def dhash(p, size=8):
    with Image.open(p) as im:
        g = np.asarray(im.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS), dtype=np.int16)
    return np.packbits((g[:, 1:] > g[:, :-1]).ravel())
H = np.stack([dhash(DATA / p) for p in m.image_path])
pop = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1)
pid = m.patient_id.to_numpy()
cand = []
for i in range(len(H) - 1):
    d = pop[np.bitwise_xor(H[i + 1:], H[i])].sum(1)
    for j in np.nonzero(d <= NEAR_DUP_MAX_HAMMING)[0] + i + 1:
        if pid[i] != pid[j]:
            cand.append((i, j, int(d[j - i - 1])))
print(f"dHash candidates between different patients: {len(cand)}")

# L3b pixel-level verification: crop to the body, resize to 128x128, Pearson correlation
_vec = {}
def body_vec(i):
    if i not in _vec:
        g = np.asarray(Image.open(DATA / m.image_path.iat[i]).convert("L"), dtype=np.float32)
        ys, xs = np.nonzero(g > 20)
        if len(xs): g = g[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        v = np.asarray(Image.fromarray(g.astype(np.uint8)).resize((128, 128), Image.Resampling.BILINEAR), np.float32).ravel()
        _vec[i] = (v - v.mean()) / (v.std() + 1e-6)
    return _vec[i]
rows = []
for i, j, h in cand:
    ncc = float(np.mean(body_vec(i) * body_vec(j)))
    rows.append(dict(i=i, j=j, image_a=m.image_path.iat[i], patient_a=pid[i],
                     image_b=m.image_path.iat[j], patient_b=pid[j], hamming=h, ncc=round(ncc, 4),
                     verdict="confirmed" if ncc >= CONFIRM_NCC else ("probable" if ncc >= PROBABLE_NCC else "different")))
nd = pd.DataFrame(rows, columns=["i", "j", "image_a", "patient_a", "image_b", "patient_b", "hamming", "ncc", "verdict"])
display(nd.verdict.value_counts())

# L3c the same patient under two IDs (>= MERGE_MIN_CONFIRMED confirmed slice pairs) -> union-find patient groups
conf = nd[nd.verdict == "confirmed"]
pairs_pp = conf.groupby(["patient_a", "patient_b"]).size()
parent = {p: p for p in m.patient_id.unique()}
def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]; x = parent[x]
    return x
blocked = {tuple(sorted(x)) for x in KNOWN_DIFFERENT}
same = [(a, b, int(n)) for (a, b), n in pairs_pp.items() if n >= MERGE_MIN_CONFIRMED and tuple(sorted((a, b))) not in blocked]
for a, b, n in same:
    ra, rb = find(a), find(b)
    if ra != rb: parent[max(ra, rb)] = min(ra, rb)
groups = {}
for p in parent: groups.setdefault(find(p), []).append(p)
gname = {p: "+".join(sorted(mem)) for mem in groups.values() for p in mem}
m["patient_group"] = m.patient_id.map(gname)
merged = sorted({g for g in m.patient_group if "+" in g})
print("Same patient under two IDs (merged):", same if same else "none")

# duplicate copies inside merged groups: one-to-one best matches; the copy from the later ID is flagged
m["duplicate_of"] = ""
col = m.columns.get_loc("duplicate_of")
for g in merged:
    sub = conf[conf.patient_a.map(gname).eq(g)].sort_values("ncc", ascending=False)
    used = set()
    for r in sub.itertuples():
        if r.i in used or r.j in used: continue
        keep, copy = (r.i, r.j) if m.patient_id.iat[r.i] < m.patient_id.iat[r.j] else (r.j, r.i)
        m.iat[copy, col] = m.image_path.iat[keep]
        used |= {r.i, r.j}

# repair: a merged group goes to ONE split and fold (majority of slices; tie -> test > val > train)
moves, rank = [], {"test": 0, "val": 1, "train": 2}
for g in merged:
    sub = m[m.patient_group == g]
    cnt = sub.split.value_counts()
    target = sorted(cnt.index, key=lambda s: (-cnt[s], rank[s]))[0]
    fold = int(sub[sub.split == target].cv_fold.mode().iat[0])
    for p in sub.patient_id.unique():
        old = sub[sub.patient_id == p].split.iat[0]
        if old != target: moves.append(dict(patient_id=p, group=g, from_split=old, to_split=target))
    m.loc[m.patient_group == g, "split"] = target
    m.loc[m.patient_group == g, "cv_fold"] = fold
report["merged_patient_groups"] = {"pairs": same, "moves": moves, "duplicate_copies": int((m.duplicate_of != "").sum())}
print("Moves:", moves if moves else "none")
print("Duplicate slice copies flagged:", int((m.duplicate_of != "").sum()))

# final leakage checks on patient GROUPS
gs = m.groupby("patient_group").agg(n_split=("split", "nunique"), n_fold=("cv_fold", "nunique"))
record("L1_patient_group_in_one_split", (gs.n_split == 1).all(), f"{(gs.n_split > 1).sum()} groups in >1 split")
record("L1_patient_group_in_one_cv_fold", (gs.n_fold == 1).all(), f"{(gs.n_fold > 1).sum()} groups in >1 fold")
sp = m.split.to_numpy()
nd["group_a"], nd["group_b"] = nd.patient_a.map(gname), nd.patient_b.map(gname)
nd["split_a"], nd["split_b"] = sp[nd.i.to_numpy()] if len(nd) else [], sp[nd.j.to_numpy()] if len(nd) else []
leak = nd[(nd.verdict == "confirmed") & (nd.group_a != nd.group_b) & (nd.split_a != nd.split_b)]
record("L3_no_confirmed_duplicate_across_splits", leak.empty,
       f"{len(conf)} confirmed pixel-level duplicate pairs; {len(leak)} across splits between different patient groups; "
       f"{(nd.verdict == 'probable').sum()} probable pairs listed for visual review")

# L4 DRAW IMAGE is never a model input
record("L4_draw_image_not_an_input", not m[PATH_COLS].apply(lambda c: c.str.contains("DRAW", case=False)).any().any(),
       "manifests contain IMAGE and masks only")
bal = m.groupby("split").agg(slices=("image", "size"), patients=("patient_id", "nunique"),
                             patient_groups=("patient_group", "nunique"),
                             review_share=("verified", lambda v: round(1 - v.mean(), 3)),
                             malignant_patients=("patient_id", lambda s: s[s.str.startswith("M")].nunique()))
display(bal); report["split_balance"] = bal.reset_index().to_dict("records")

# ## 3. Build the leakage-safe folders (one folder per split, unique file names)

critical = [k for k, v in report["checks"].items() if not v["passed"]]
assert not critical, f"Fix these before building: {critical}"
if OUT_SAFE.exists():
    if OVERWRITE: shutil.rmtree(OUT_SAFE)
    else: raise FileExistsError(f"{OUT_SAFE} exists (set OVERWRITE = True to rebuild)")
OUT_SAFE.mkdir(parents=True)
nd.drop(columns=["i", "j"]).to_csv(OUT_SAFE / "NEAR_DUPLICATES_VERIFIED.csv", index=False)
m.to_csv(OUT_SAFE / "SLICES_MASTER_GROUPED.csv", index=False, encoding="utf-8-sig")
rev = OUT_SAFE / "NEAR_DUP_REVIEW"; rev.mkdir()     # side-by-side sheets: merged groups + 30 strongest probable pairs
show = pd.concat([nd[(nd.verdict == "confirmed") & nd.group_a.isin(merged)], nd[nd.verdict == "probable"].nlargest(30, "ncc")])
for k, r in enumerate(show.itertuples()):
    ims = [Image.open(DATA / x).convert("L") for x in (r.image_a, r.image_b)]
    for im in ims: im.thumbnail((400, 400))
    sheet = Image.new("L", (820, 410), 255); sheet.paste(ims[0], (5, 5)); sheet.paste(ims[1], (415, 5))
    sheet.save(rev / f"{k:03d}_{r.verdict}_{r.patient_a}_vs_{r.patient_b}_ncc{r.ncc:.3f}.jpg", quality=88)

SUB = {"image_path": "images", "label_path": "masks_label", "label_gland_path": "masks_gland",
       "label_tumor_path": "masks_tumor", "label_class_id_path": "masks_class_id"}
m["safe_name"] = (m.patient_id + "__" + m.slice_class + "__" +
                  m.image.str.rsplit(".", n=1).str[0].str.replace(r"[^0-9A-Za-z\-]", "_", regex=True) + ".png")
assert m.safe_name.is_unique

manifests = {}
for variant, query in VARIANTS.items():
    v = m.query(query) if query else m
    if EXCLUDE_DUPLICATE_COPIES: v = v[v.duplicate_of == ""]
    rows = []
    for r in v.itertuples():
        row = {k: getattr(r, k) for k in ["patient_id","patient_group","patient_diagnosis","slice_class","has_tumor_slice","side","slice",
                                          "split","cv_fold","verified","review_priority"]}
        for c, sub in SUB.items():
            src = DATA / getattr(r, c)
            rel = Path(variant) / r.split / sub / r.safe_name
            if COPY_FILES:
                dst = OUT_SAFE / rel; dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
                row[sub] = rel.as_posix()
            else:
                row[sub] = str(src)
            row["source_" + sub] = getattr(r, c)
        row["image_sha256"] = r.image_sha256
        rows.append(row)
    man = pd.DataFrame(rows); manifests[variant] = man
    (OUT_SAFE / variant).mkdir(exist_ok=True)
    man.to_csv(OUT_SAFE / variant / "manifest_all.csv", index=False, encoding="utf-8-sig")
    for sp, g in man.groupby("split"):
        g.to_csv(OUT_SAFE / variant / f"manifest_{sp}.csv", index=False, encoding="utf-8-sig")
    man[["patient_id","patient_group","patient_diagnosis","slice_class","cv_fold","images","masks_label","masks_tumor","masks_gland"]] \
        .to_csv(OUT_SAFE / variant / "cv_folds.csv", index=False, encoding="utf-8-sig")
    print(variant, len(man), "slices,", man.patient_group.nunique(), "patients (groups)"); display(pd.crosstab(man.split, man.slice_class, margins=True))

# re-check after copying: no patient folder overlap between split folders
for variant, man in manifests.items():
    if COPY_FILES:
        for sp in man.split.unique():
            files = {man.set_index("patient_id").patient_group.to_dict()[p.name.split("__")[0]]
                     for p in (OUT_SAFE / variant / sp / "images").iterdir()}
            others = set(man[man.split != sp].patient_group)
            assert not (files & others), f"{variant}/{sp}: patient overlap {files & others}"
print("Folder-level patient separation confirmed.")

# ## 4. Normalisation statistics — training split only

for variant, man in manifests.items():
    tr = man[man.split == "train"]
    s = s2 = n = 0.0
    for p in tr.images:
        a = np.asarray(Image.open(OUT_SAFE / p if COPY_FILES else p).convert("L"), dtype=np.float64) / 255.0
        s += a.sum(); s2 += (a ** 2).sum(); n += a.size
    mean = s / n; std = float(np.sqrt(s2 / n - mean ** 2))
    stats = {"computed_on": "train only", "variant": variant, "slices": int(len(tr)), "patients": int(tr.patient_group.nunique()),
             "mean": round(float(mean), 6), "std": round(std, 6), "scale": "grayscale / 255"}
    (OUT_SAFE / variant / "normalization_train_only.json").write_text(json.dumps(stats, indent=2))
    print(stats)

# ## 5. Freeze the dataset version

files = sorted(p for p in OUT_SAFE.rglob("*") if p.is_file() and p.suffix in {".csv", ".json"})
version = {"frozen": datetime.now().isoformat(timespec="seconds"), "source": str(DATA),
           "merged_patient_groups": report.get("merged_patient_groups"),
           "variants": {k: {"slices": int(len(v)), "patients": int(v.patient_group.nunique()),
                            "by_split": v.split.value_counts().to_dict()} for k, v in manifests.items()},
           "manifest_sha256": {str(p.relative_to(OUT_SAFE)): sha256(p) for p in files}}
report["version"] = version["variants"]
(OUT_SAFE / "LEAKAGE_REPORT.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
(OUT_SAFE / "DATASET_VERSION.json").write_text(json.dumps(version, indent=2), encoding="utf-8")
print(json.dumps(version["variants"], indent=2))
fails = [k for k, v in report["checks"].items() if not v["passed"]]
print("ALL LEAKAGE AND INTEGRITY CHECKS PASSED" if not fails else f"Checks needing attention: {fails}")

# ## 6. Rules for the training code (to keep it leakage-free)
# - Choose **one** protocol: hold-out (`split`) **or** 5-fold CV (`cv_fold`, all patients). Do not tune on the test split.
# - Use `patient_group` (not `patient_id`) for any further splitting, sampling or per-patient reporting.
# - Model input = `images` only; targets = `masks_*`. Never use `DRAW IMAGE`.
# - Use `normalization_train_only.json`; fit any scaler / augmentation statistics on train only.
# - Resize image and mask **together** (mask with nearest neighbour); evaluate predictions at the native size.
# - Select thresholds, epochs and hyper-parameters on `val`; evaluate `test` once.
# - Report Dice / IoU per slice **and** per patient; report `full` and `verified_only`.

# Minimal PyTorch dataset example (optional)
try:
    import torch
    from torch.utils.data import Dataset
    class ParotidSlices(Dataset):
        def __init__(self, manifest_csv, root, target="masks_class_id", size=256):
            self.df, self.root, self.target, self.size = pd.read_csv(manifest_csv), Path(root), target, size
            st = json.loads((Path(manifest_csv).parent / "normalization_train_only.json").read_text())
            self.mean, self.std = st["mean"], st["std"]
        def __len__(self): return len(self.df)
        def __getitem__(self, i):
            r = self.df.iloc[i]
            img = Image.open(self.root / r["images"]).convert("L").resize((self.size, self.size), Image.Resampling.BILINEAR)
            msk = Image.open(self.root / r[self.target]).resize((self.size, self.size), Image.Resampling.NEAREST)
            x = (np.asarray(img, np.float32) / 255.0 - self.mean) / self.std
            return torch.from_numpy(x)[None], torch.from_numpy(np.asarray(msk, np.int64)), r["patient_group"]
    ds = ParotidSlices(OUT_SAFE / "full" / "manifest_train.csv", OUT_SAFE)
    x, y, p = ds[0]; print("example:", tuple(x.shape), tuple(y.shape), p, "classes", torch.unique(y).tolist())
except ImportError:
    print("torch not installed - skip the loader example")
