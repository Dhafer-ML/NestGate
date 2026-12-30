# # Parotid MRI — full cohort, every mask on its own IMAGE grid
# **البيانات:** `DATASET PG` (حميد / خبيث / طبيعي) — **لا تُحذف أي شريحة ولا يُعدَّل أي ملف أصلي.**
# 
# What this notebook does (report v2.0, Sections 10–11):
# 1. Inventory of the original data and patient IDs from the file names (171 patients).
# 2. Size check IMAGE vs LABEL vs DRAW IMAGE.
# 3. For every slice: run the **original validated v1.0 method** (benign / malignant / normal).
#    If it passes all gates → `verified`. If a gate fails, the slice is **kept** with the best mask on the IMAGE grid → `review` (with reasons).
# 4. Final check: every mask has exactly the height × width of its IMAGE.
# 5. Visual review of flagged slices.
# 6. Patient-level train / validation / test split (all slices of one patient, incl. normal, in one split).
# 
# Run the cells in order (*Kernel → Restart & Run All*). Requirements: `numpy scipy pillow pandas matplotlib`.
# The full run registers ~2,110 slices and can take a while; progress is printed.

# ============================== SETTINGS ==============================
import os
from pathlib import Path

SOURCE  = Path(os.environ.get("PG_SOURCE", r"C:\Users\pro\Pretoid Dataset Models\Pretoid Dataset Models\DATASET PG"))
OUT     = Path(os.environ.get("PG_OUT",    r"C:\Users\pro\Pretoid Dataset Models\Pretoid Dataset Models\CORRECT_DATA_FULL"))

# Optional: a v1.0 curated dataset (e.g. correct_data_segmentation_v2) whose validated masks are reused
# unchanged (includes the 39 Stage-2 benign recoveries). Leave None to recompute everything from SOURCE.
CURATED = os.environ.get("PG_CURATED") or None

OVERWRITE_OUT = False   # True = delete an existing OUT folder first (never touches SOURCE)
RANDOM_SEED   = 42
SPLIT         = (0.70, 0.15, 0.15)   # train / validation / test, by patient
print("SOURCE :", SOURCE, "| exists:", SOURCE.is_dir())
print("OUT    :", OUT)
print("CURATED:", CURATED)

import csv, hashlib, json, re, shutil, time
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.optimize import minimize
import matplotlib.pyplot as plt

CATS = {   # category folder : (image, draw, label) sub-folders  (NORMAL PG uses lower case)
    "benign PG":    ("IMAGE", "DRAW IMAGE", "LABEL"),
    "malignant PG": ("IMAGE", "DRAW IMAGE", "LABEL"),
    "NORMAL PG":    ("image", "draw image", "label"),
}
AUX = ("LABEL_GLAND", "LABEL_TUMOR", "LABEL_CLASS_ID")
EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

def subdir(root, name):
    hits = [p for p in Path(root).iterdir() if p.is_dir() and p.name.casefold() == name.casefold()]
    return hits[0] if len(hits) == 1 else None

def name_key(stem):
    """Normalised key: 191-1-7 == 191-1-07, 185--2-7 == 185-2-7, 2.53.6 == 2.53..6"""
    return ("-" if "-" in stem else ".",) + tuple(int(x) for x in re.split(r"[.\-]+", stem) if x.isdigit())

def index_folder(folder):
    out = {}
    if folder is None: return out
    for p in folder.iterdir():
        if p.is_file() and p.suffix.lower() in EXTS and not p.name.startswith("."):
            out.setdefault(name_key(p.stem), []).append(p)
    return out

def patient_info(stem):
    """Report Section 10: P.S (malignant) | P.G.S | G.P.S (patients 41-70) | P-G-S"""
    n = [int(x) for x in re.split(r"[.\-]+", stem) if x.isdigit()]
    if len(n) == 2: return f"M{n[0]:03d}", "", n[1]
    if len(n) == 3:
        a, b, c = n
        if "-" not in stem and a in (1, 2) and b > 2: return f"B{b:03d}", a, c
        return f"B{a:03d}", b, c
    return "UNKNOWN", "", ""

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()

def img_size(p):
    with Image.open(p) as im: return im.size[1], im.size[0]   # (h, w)

# ## 1. Inventory and patients

assert SOURCE.is_dir(), f"SOURCE not found: {SOURCE}"
inv, idx = [], {}
for cat, (di, dd, dl) in CATS.items():
    root = SOURCE / cat
    idx[cat] = {k: index_folder(subdir(root, f)) for k, f in (("image", di), ("draw", dd), ("label", dl))}
    for k, files in idx[cat]["image"].items():
        for p in files:
            pid, side, sl = patient_info(p.stem)
            labs, drws = idx[cat]["label"].get(k, []), idx[cat]["draw"].get(k, [])
            inv.append(dict(category=cat, image=p.name, patient_id=pid, side=side, slice=sl,
                            label=labs[0].name if len(labs) == 1 else ("" if not labs else "AMBIGUOUS"),
                            draw=drws[0].name if len(drws) == 1 else ("" if not drws else "AMBIGUOUS")))
inv = pd.DataFrame(inv)
inv["name_variant"] = ((inv.label != "") & (inv.label != inv.image)) | ((inv.draw != "") & (inv.draw != inv.image))

summary = inv.groupby("category").agg(slices=("image", "size"), patients=("patient_id", "nunique"))
display(summary)
B = set(inv[inv.category == "benign PG"].patient_id); M = set(inv[inv.category == "malignant PG"].patient_id)
N = set(inv[inv.category == "NORMAL PG"].patient_id)
print(f"Distinct patients: {len(B | M | N)}  (benign {len(B)}, malignant {len(M)})")
print(f"Normal PG patients also in benign: {len(N & B)}, in malignant: {len(N & M)}, normal only: {sorted(N - B - M)}")
print("Unknown names:", inv[inv.patient_id == "UNKNOWN"].image.tolist())
print("Missing LABEL/DRAW:", inv[(inv.label == "") | (inv.draw == "")][["category", "image", "label", "draw"]].values.tolist())
print("Name variants matched by key:"); display(inv[inv.name_variant][["category", "image", "label", "draw"]])

# ## 2. Size check: IMAGE vs LABEL vs DRAW IMAGE

rows = []
for r in inv.itertuples():
    di, dd, dl = CATS[r.category]; root = SOURCE / r.category
    ih = img_size(subdir(root, di) / r.image)
    lh = img_size(subdir(root, dl) / r.label) if r.label not in ("", "AMBIGUOUS") else None
    dh = img_size(subdir(root, dd) / r.draw) if r.draw not in ("", "AMBIGUOUS") else None
    rows.append(dict(image_hw=ih, label_hw=lh, draw_hw=dh, label_same=(lh == ih), draw_same=(dh == ih)))
inv = pd.concat([inv.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
display(inv.groupby("category")[["label_same", "draw_same"]].agg(["sum", "size"]))
print("Equal size does NOT prove alignment (report Section 2); every mask is checked against the drawing below.")

# ## 3. Original v1.0 functions (copied unchanged from the reproducibility package)

# ---- from Benign_PG_Correction_QC.py
MIN_IMAGE_NCC = 0.985
MAX_IMAGE_MAE = 5.0
MIN_LABEL_DRAW_DICE = 0.95
COLOR_MARGIN = 10

def read_rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float32)

def box(mask):
    y, x = np.where(mask)
    if not len(x):
        raise ValueError("Empty region for bounding box")
    return np.array([x.min(), y.min(), x.max()+1, y.max()+1], dtype=float)

def bodybox(gray):
    lab, _ = ndi.label(gray > 20)
    counts = np.bincount(lab.ravel())
    counts[0] = 0
    if not counts.max():
        raise ValueError("No body region found")
    return box(lab == counts.argmax())

def dice(a, b):
    denom = int(a.sum()) + int(b.sum())
    return float(2*np.count_nonzero(a & b)/denom) if denom else 0.0

def warp(mask, shape, sx, sy, tx, ty):
    # Output pixel in target image -> source DRAW coordinate.
    return ndi.affine_transform(mask.astype(np.uint8),
        [[sy, 0], [0, sx]], [ty, tx], output_shape=shape,
        order=0, mode="constant", cval=0, prefilter=False) > 0

def color_masks(rgb):
    r, g, b = rgb.transpose(2, 0, 1)
    red = (r-g >= COLOR_MARGIN) & (r-b >= COLOR_MARGIN)
    green = (g-r >= COLOR_MARGIN) & (g-b >= COLOR_MARGIN)
    return red, green

def register_image_to_draw(image, draw):
    ih, iw = image.shape[:2]; dh, dw = draw.shape[:2]
    ig = image.mean(2); dg = draw.mean(2)
    color = (np.ptp(draw, axis=2) > 5).astype(np.uint8)
    # Exact same raster outside annotations is the strongest simple match.
    if image.shape == draw.shape:
        outside = color == 0
        if outside.any() and np.array_equal(image[outside], draw[outside]):
            return 1., 1., 0., 0., 1., 0., 1.
    step = max(1, int(max(ih, iw)/225))
    yy, xx = np.mgrid[0:ih:step, 0:iw:step]
    v = ig[yy, xx].ravel()
    xx = xx.ravel().astype(float); yy = yy.ravel().astype(float)
    keep = (v > 10) | ((np.arange(len(v)) % 7) == 0)
    v, xx, yy = v[keep], xx[keep], yy[keep]
    ib, db = bodybox(ig), bodybox(dg)
    s0 = (db[2:]-db[:2])/(ib[2:]-ib[:2])
    t0 = (db[2:]+db[:2])/2-s0*(ib[2:]+ib[:2])/2
    p0 = np.r_[s0, (t0+s0*np.array([iw, ih])/2-np.array([dw, dh])/2)/[dw, dh]]
    foreground_count = max(1, int((v > 10).sum()))

    def assess(p):
        sx, sy, dx, dy = p
        x = (xx-iw/2)*sx+dw/2+dx*dw
        y = (yy-ih/2)*sy+dh/2+dy*dh
        u = ndi.map_coordinates(dg, [y, x], order=1, mode="constant", cval=0, prefilter=False)
        good = ndi.map_coordinates(color, [y, x], order=0, mode="constant", cval=0, prefilter=False) == 0
        good &= ((u>10) | (v>10))
        if good.sum() < 300 or np.std(u[good]) < 1 or np.std(v[good]) < 1:
            return -1., 255., 0.
        corr = float(np.corrcoef(v[good], u[good])[0, 1])
        mae = float(np.mean(np.abs(v[good]-u[good])))
        coverage = float(np.count_nonzero(good & (v>10) & (u>10))/foreground_count)
        return corr, mae, coverage

    def loss(p):
        corr, _, coverage = assess(p)
        return 1-corr + max(0., .80-coverage)
    bounds = [(max(.1, x*.7), x*1.3) for x in s0] + [(p0[k]-.12, p0[k]+.12) for k in (2,3)]
    result = minimize(loss, p0, method="Powell", bounds=bounds,
                      options={"xtol":1e-6, "ftol":1e-8, "maxiter":60})
    p = result.x if loss(result.x) <= loss(p0) else p0
    sx, sy, dx, dy = p
    tx = dw/2-iw/2*sx+dx*dw
    ty = dh/2-ih/2*sy+dy*dh
    ncc, mae, coverage = assess(p)
    return sx, sy, tx, ty, ncc, mae, coverage

# ---- from Parotid_Final_Dataset_QC.py (NORMAL PG)
def recover_normal(image_path, label_path, draw_path, record):
    """Normal diagnosis is inherited from folder, not independently verified.
    A single source foreground class must corroborate colored gland drawing.
    Reject ambiguous source class codings and non-verifiable registration.
    """
    image, label, draw = map(read_rgb,(image_path,label_path,draw_path))
    record.update(image_hw=str(image.shape[:2]), original_label_hw=str(label.shape[:2]),
                  draw_hw=str(draw.shape[:2]))
    r,g,b=label.transpose(2,0,1)
    gray_pixels=(r==g)&(g==b)
    vals=set(int(v) for v in np.unique(r[gray_pixels]))
    foreground_values=vals-{0}
    record["original_label_values"]=str(sorted(vals))
    if len(foreground_values)!=1 or not foreground_values <= {85,127,255}:
        raise ValueError("NORMAL label has ambiguous or absent foreground class")
    label_g=gray_pixels & np.isin(r,list(foreground_values))
    extra=~gray_pixels
    record["unexpected_label_pixels"]=int(extra.sum())
    record["minor_label_artifact_review"]=False
    if extra.any():
        is_tiny_magenta=(extra.sum()<=100 and extra.sum()/max(1,label_g.sum())<=.005
                         and np.all((r[extra]>g[extra]) & (b[extra]>g[extra])))
        if not is_tiny_magenta:
            raise ValueError("Unexpected non-grayscale NORMAL label")
        record["minor_label_artifact_review"]=True

    # Register independent underlying MRI intensity rather than aligning labels alone.
    sx,sy,tx,ty,ncc,mae,coverage=register_image_to_draw(image,draw)
    record.update(image_draw_ncc=ncc,image_draw_mae=mae,image_draw_coverage=coverage,
        image_to_draw_sx=sx,image_to_draw_sy=sy,image_to_draw_tx=tx,image_to_draw_ty=ty)
    if ncc<MIN_IMAGE_NCC or mae>MAX_IMAGE_MAE or coverage<.80 or abs(sx/sy-1)>.03:
        raise ValueError("MRI to DRAW anatomical registration review required")

    dr,dg,db=draw.transpose(2,0,1)
    chromatic=np.ptp(draw,axis=2)>=COLOR_MARGIN
    red=(dr-dg>=COLOR_MARGIN)&(dr-db>=COLOR_MARGIN)
    green=(dg-dr>=COLOR_MARGIN)&(dg-db>=COLOR_MARGIN)
    blue=(db-dr>=COLOR_MARGIN)&(db-dg>=COLOR_MARGIN)
    identity=(image.shape==draw.shape and (sx,sy,tx,ty)==(1.,1.,0.,0.)
              and ncc==1. and mae==0.)
    if identity:
        changed=np.any(image!=draw,axis=2)
        red &= changed; green &= changed; blue &= changed; chromatic &= changed
    # Compare potential overlay colors to source-label shape; no color assumed
    # for the whole dataset. Require corroboration and reject ambiguous domains.
    candidates=[]; unique_masks=[]
    for name,m in [("red",red),("green",green),("blue",blue),("chromatic_union",chromatic)]:
        if not m.any() or any(np.array_equal(m,x) for x in unique_masks):
            continue
        unique_masks.append(m)
        a,c=box(label_g),box(m)
        scale=(c[2:]-c[:2])/(a[2:]-a[:2])
        trans=c[:2]-scale*a[:2]+(scale-1)/2
        if abs(scale[0]/scale[1]-1)>.05: continue
        agreement=dice(label_g,warp(m,label_g.shape,*scale,*trans))
        if agreement<MIN_LABEL_DRAW_DICE: continue
        drawn=warp(m,image.shape[:2],sx,sy,tx,ty)
        source=warp(label_g,image.shape[:2],sx/scale[0],sy/scale[1],
                    (tx-trans[0])/scale[0],(ty-trans[1])/scale[1])
        native_agreement=dice(source,drawn)
        ratio=drawn.sum()/max(1.,m.sum()/(sx*sy))
        if drawn.any() and native_agreement>=.95 and .85<=ratio<=1.15:
            candidates.append((agreement,native_agreement,ratio,name,drawn,source))
    if not candidates:
        raise ValueError("No validated gland overlay candidate")
    candidates.sort(key=lambda c:(c[0]+c[1],c[0]),reverse=True)
    ag,ng,ratio,color,drawn,source=candidates[0]
    for rival in candidates[1:]:
        if abs((ag+ng)-(rival[0]+rival[1]))<.02 and dice(drawn,rival[4])<.98:
            raise ValueError("Ambiguous DRAW color candidates")
    if label_g.shape==image.shape[:2] and dice(label_g,drawn)>=.98:
        gland=label_g; method="verified_native_normal_label"
    else:
        gland=drawn; method="draw_transferred_to_native_mri"
    if not gland.any(): raise ValueError("Empty recovered normal gland")
    record.update(method=method,draw_color=color,label_draw_gland_dice=ag,
        transferred_gland_dice=ng,warp_area_ratio=float(ratio),
        corrected_gland_vs_draw_dice=dice(gland,drawn))
    # Normal group is a negative for lesion segmentation only; gland remains positive.
    return gland, np.zeros(gland.shape,dtype=bool)

# ---- from Malignant_PG_Audit_and_Correction_REPRODUCED.py (helpers renamed m_*)
def m_rgb(p):
    return np.asarray(Image.open(p).convert("RGB"),dtype=np.int16)

def m_box(m):
    y,x=np.nonzero(m)
    if not len(x): raise ValueError("empty mask")
    return np.array([x.min(), y.min(), x.max()+1, y.max()+1],float)

def m_dice(a,b):
    s=a.sum()+b.sum()
    return float(2*(a&b).sum()/s) if s else 1.0

def m_resize(a, size):
    return np.asarray(Image.fromarray(a.astype(np.uint8)).resize(size,Image.Resampling.NEAREST))>0

def m_warp(a,sx,sy,tx,ty,shape):
    return ndi.affine_transform(a.astype(np.uint8),[[1/sy,0],[0,1/sx]],
        offset=[(.5-ty)/sy-.5,(.5-tx)/sx-.5],output_shape=shape,
        order=0,mode="constant",cval=0,prefilter=False)>0

def malignant_v1(im,draw,label,head_proxy=True):
    a,d,l=m_rgb(im),m_rgb(draw),m_rgb(label)
    if a.shape!=d.shape: raise ValueError("IMAGE/DRAW grid mismatch")
    h,w=a.shape[:2]; lh,lw=l.shape[:2]
    changed=np.any(a!=d,axis=2)
    dr=changed&(d[:,:,0]-d[:,:,1]>20)&(d[:,:,0]-d[:,:,2]>20)
    dt=changed&(d[:,:,2]-d[:,:,0]>20)&(d[:,:,2]-d[:,:,1]>20)
    if (dr&dt).any() or (changed&~(dr|dt)).any(): raise ValueError("unexplained DRAW changes")
    if np.any(a[changed,0]!=a[changed,1]) or np.any(a[changed,0]!=a[changed,2]):
        raise ValueError("non-gray original pixels beneath annotation")
    if not dr.any() or not dt.any(): raise ValueError("empty red/blue annotation")
    lg=(l==85).all(axis=2);lt=(l==255).all(axis=2)
    other=~((l==0).all(axis=2)|lg|lt)
    lb,db=m_box(lg|lt),m_box(dr|dt)
    sx,sy=(db[2:]-db[:2])/(lb[2:]-lb[:2])
    tx,ty=db[:2]-lb[:2]*[sx,sy]
    su=((db[2]-db[0])+(db[3]-db[1]))/((lb[2]-lb[0])+(lb[3]-lb[1]))
    ux,uy=(db[:2]+db[2:])/2-su*(lb[:2]+lb[2:])/2
    fits=[]
    for method,sx,sy,tx,ty in [('bbox_axis',sx,sy,tx,ty),('center_uniform',su,su,ux,uy)]:
        fg=m_warp(lg,sx,sy,tx,ty,(h,w));ft=m_warp(lt,sx,sy,tx,ty,(h,w))
        fits.append((m_dice(fg|ft,dr|dt),method,sx,sy,tx,ty,m_dice(ft,dt),m_dice(fg,dr)))
    fit=max(fits,key=lambda v:v[0]); dg,tt=m_resize(lg,(w,h)),m_resize(lt,(w,h))
    row=dict(file=im.name,image_w=w,image_h=h,label_w=lw,label_h=lh,
             dimensions_same=(w,h)==(lw,lh),label_unexpected_color_px=int(other.sum()),
             draw_gland_px=int(dr.sum()),draw_tumor_px=int(dt.sum()),
             direct_tumor_dice=m_dice(tt,dt),direct_gland_dice=m_dice(dg,dr),
             direct_union_dice=m_dice(dg|tt,dr|dt),fitted_union_dice=fit[0],fit_method=fit[1],
             scale_x=fit[2],scale_y=fit[3],offset_x=fit[4],offset_y=fit[5],
             fitted_tumor_dice=fit[6],fitted_gland_dice=fit[7],
             direct_centroid_offset_px=float(np.linalg.norm(np.array(ndi.center_of_mass(tt))-ndi.center_of_mass(dt))),
             manual_review_recommended=bool(fit[6]<.95 or other.any()))
    if head_proxy:
        fg=a.mean(axis=2)>10
        labs,n=ndi.label(fg)
        if n:
            counts=np.bincount(labs.ravel()); counts[0]=0
            head=ndi.binary_closing(labs==counts.argmax(),iterations=5)
            head=ndi.binary_dilation(ndi.binary_fill_holes(head),iterations=3)
            row["direct_tumor_in_head"]=float((tt&head).sum()/max(tt.sum(),1))
            row["draw_tumor_in_head"]=float((dt&head).sum()/dt.sum())
    return row,dr,dt

# ---- v1.0 benign decision, identical to process() in Benign_PG_Correction_QC.py but without writing files
def benign_v1(image_path, label_path, draw_path, record):
    image, label, draw = map(read_rgb, (image_path, label_path, draw_path))
    lt = np.all(label == 255, axis=2)
    lr = np.all(label == 127, axis=2) | np.all(label == 85, axis=2)
    other = np.any(label != 0, axis=2) & ~(lt | lr)
    record["unexpected_label_pixels"] = int(other.sum())
    if other.any():
        r, g, b = label.transpose(2, 0, 1)
        tiny_magenta = (int(other.sum()) <= 100 and other.sum()/max(1., (lt|lr).sum()) <= .005 and
                        np.all((r[other] > g[other]) & (b[other] > g[other])))
        if not tiny_magenta:
            raise ValueError("Unexpected original LABEL pixels; inspect palette manually")
        record["minor_label_artifact_review"] = True
    dr, dt = color_masks(draw)
    if not all(m.any() for m in (lt, lr, dr, dt)):
        raise ValueError("Missing source or DRAW tumour/gland region")
    a, b = box(lt | lr), box(dt | dr)
    s = (b[2:]-b[:2])/(a[2:]-a[:2]); t = b[:2]-s*a[:2]+(s-1)/2
    ag_t = dice(lt, warp(dt, lt.shape, *s, *t)); ag_g = dice(lr, warp(dr, lr.shape, *s, *t))
    record.update(label_draw_tumor_dice=ag_t, label_draw_gland_dice=ag_g)
    if min(ag_t, ag_g) < MIN_LABEL_DRAW_DICE:
        raise ValueError("LABEL and DRAW masks do not sufficiently agree")
    sx, sy, tx, ty, ncc, mae, coverage = register_image_to_draw(image, draw)
    record.update(image_draw_ncc=ncc, image_draw_mae=mae, image_draw_coverage=coverage,
                  image_to_draw_sx=sx, image_to_draw_sy=sy, image_to_draw_tx=tx, image_to_draw_ty=ty)
    if ncc < MIN_IMAGE_NCC or mae > MAX_IMAGE_MAE or coverage < .80:
        raise ValueError("MRI to DRAW anatomical registration review required")
    if abs(sx/sy - 1) > .03:
        raise ValueError("Anisotropic scale requires review")
    shape = image.shape[:2]
    lbl_args = (sx/s[0], sy/s[1], (tx-t[0])/s[0], (ty-t[1])/s[1])
    drawn_t, drawn_g = warp(dt, shape, sx, sy, tx, ty), warp(dr, shape, sx, sy, tx, ty)
    source_t, source_g = warp(lt, shape, *lbl_args), warp(lr, shape, *lbl_args)
    nt, ng = dice(source_t, drawn_t), dice(source_g, drawn_g)
    ar_t = drawn_t.sum()/max(1., dt.sum()/(sx*sy)); ar_g = drawn_g.sum()/max(1., dr.sum()/(sx*sy))
    record.update(transferred_tumor_dice=nt, transferred_gland_dice=ng, tumor_area_ratio=float(ar_t), gland_area_ratio=float(ar_g))
    if min(nt, ng) < .95 or not (.85 <= ar_t <= 1.15 and .85 <= ar_g <= 1.15):
        raise ValueError("Transferred masks disagree or may be clipped")
    if lt.shape == shape and min(dice(lt, drawn_t), dice(lr, drawn_g)) >= .98:
        return lt, lr & ~lt, "verified_native_original_label"
    return drawn_t, drawn_g & ~drawn_t, "draw_transferred_to_native_mri"

# ---- v2.0 fallback: used only when a v1.0 gate fails. The slice is KEPT and flagged "review".
def fallback_mask(cat, image_path, label_path, draw_path, record):
    image = read_rgb(image_path); shape = image.shape[:2]; normal = cat == "NORMAL PG"
    label = read_rgb(label_path) if label_path else None
    draw = read_rgb(draw_path) if draw_path else None
    lt = lr = None
    if label is not None:
        r, g, b = label.transpose(2, 0, 1); grayp = (r == g) & (g == b)
        if normal:
            lr = grayp & (r > 0); lt = np.zeros_like(lr)
        else:
            lt = np.all(label == 255, axis=2)
            lr = np.all(label == 127, axis=2) | np.all(label == 85, axis=2)
    drawn_t = drawn_g = None
    if draw is not None:
        red, green = color_masks(draw)
        bl = (draw[:, :, 2]-draw[:, :, 0] >= COLOR_MARGIN) & (draw[:, :, 2]-draw[:, :, 1] >= COLOR_MARGIN)
        if normal:
            chrom = np.ptp(draw, axis=2) >= COLOR_MARGIN
            dr, dt = (red if red.any() else chrom), np.zeros(red.shape, bool)
        elif cat == "malignant PG":
            dr, dt = red, bl
        else:
            dr, dt = red, green
        try:
            sx, sy, tx, ty, ncc, mae, cov = register_image_to_draw(image, draw)
            record.update(image_draw_ncc=ncc, image_draw_mae=mae, image_draw_coverage=cov,
                          image_to_draw_sx=sx, image_to_draw_sy=sy, image_to_draw_tx=tx, image_to_draw_ty=ty)
            drawn_t, drawn_g = warp(dt, shape, sx, sy, tx, ty), warp(dr, shape, sx, sy, tx, ty)
        except Exception as e:
            record["fallback_registration_error"] = str(e)
    if label is not None and label.shape[:2] == shape and (lt | lr).any():
        tumor, gland, method = lt, lr, "native_label_same_grid_unverified"
        if drawn_g is not None and drawn_g.any():
            record["native_vs_draw_gland_dice"] = dice(lr, drawn_g)
            if not normal and drawn_t.any(): record["native_vs_draw_tumor_dice"] = dice(lt, drawn_t)
    elif drawn_g is not None and (drawn_g.any() or drawn_t.any()):
        tumor, gland, method = drawn_t, drawn_g, "draw_transferred_unverified"
    else:
        tumor, gland, method = np.zeros(shape, bool), np.zeros(shape, bool), "no_mask"
    if normal: tumor = np.zeros(shape, bool)
    return tumor, gland & ~tumor, method

# ## 4. Build the full cohort (no slice is removed)

def save_case(dst_cat, folders, image_path, draw_path, tumor, gland):
    di, dd, dl = folders
    shape = tumor.shape
    lab = np.zeros(shape, np.uint8); lab[gland] = 127; lab[tumor] = 255
    cid = np.zeros(shape, np.uint8); cid[gland] = 1; cid[tumor] = 2
    stem = image_path.stem + ".png"
    for f, arr in {dl: lab, "LABEL_GLAND": gland.astype(np.uint8)*255,
                   "LABEL_TUMOR": tumor.astype(np.uint8)*255, "LABEL_CLASS_ID": cid}.items():
        p = dst_cat / f / stem
        Image.fromarray(arr).save(p)
        with Image.open(p) as im:
            assert np.array_equal(np.asarray(im), arr), f"reload check failed: {p}"
    shutil.copyfile(image_path, dst_cat / di / image_path.name)
    if draw_path is not None:
        shutil.copyfile(draw_path, dst_cat / dd / draw_path.name)

if OUT.exists():
    if OVERWRITE_OUT and OUT.resolve() != SOURCE.resolve() and SOURCE.resolve() not in OUT.resolve().parents:
        shutil.rmtree(OUT)
    else:
        raise FileExistsError(f"OUT already exists: {OUT}  (choose a new folder or set OVERWRITE_OUT = True)")
assert SOURCE.resolve() not in OUT.resolve().parents and OUT.resolve() != SOURCE.resolve(), "OUT must be outside SOURCE"
(OUT / "QC").mkdir(parents=True)

cur_idx = {}
if CURATED:
    for cat, (di, dd, dl) in CATS.items():
        c = Path(CURATED) / cat
        if c.is_dir():
            cur_idx[cat] = {"image": index_folder(subdir(c, di)),
                            "dirs": {f: subdir(c, f) for f in (dd, dl) + AUX}}

audit, t0 = [], time.time()
for cat, folders in CATS.items():
    di, dd, dl = folders
    dst = OUT / cat
    for f in folders + AUX: (dst / f).mkdir(parents=True, exist_ok=True)
    keys = sorted(idx[cat]["image"], key=lambda k: k[1:])
    for k in keys:
        for image_path in idx[cat]["image"][k]:
            labs, drws = idx[cat]["label"].get(k, []), idx[cat]["draw"].get(k, [])
            label_path = labs[0] if len(labs) == 1 else None
            draw_path = drws[0] if len(drws) == 1 else None
            pid, side, sl = patient_info(image_path.stem)
            rec = dict(category=cat, image=image_path.name, patient_id=pid, side=side, slice=sl,
                       label_file=label_path.name if label_path else "", draw_file=draw_path.name if draw_path else "",
                       image_sha256=sha256(image_path))
            reasons = []
            try:
                # (a) reuse a validated v1.0 mask if CURATED is given and the IMAGE is byte-identical
                ci = cur_idx.get(cat, {}).get("image", {}).get(k, [])
                cdirs = cur_idx.get(cat, {}).get("dirs", {})
                if len(ci) == 1 and sha256(ci[0]) == rec["image_sha256"] and \
                   all(cdirs.get(f) is not None and (cdirs[f] / (ci[0].stem + ".png")).is_file() for f in (dl,) + AUX):
                    for f in (dl,) + AUX:
                        shutil.copyfile(cdirs[f] / (ci[0].stem + ".png"), dst / f / (image_path.stem + ".png"))
                    shutil.copyfile(image_path, dst / di / image_path.name)
                    if draw_path: shutil.copyfile(draw_path, dst / dd / draw_path.name)
                    rec["method"] = "v1_curated_copy"
                else:
                    if label_path is None or draw_path is None:
                        raise ValueError("LABEL or DRAW IMAGE missing/ambiguous")
                    # (b) original v1.0 method
                    if cat == "benign PG":
                        tumor, gland, method = benign_v1(image_path, label_path, draw_path, rec)
                    elif cat == "malignant PG":
                        row, gland, tumor = malignant_v1(image_path, draw_path, label_path, head_proxy=False)
                        rec.update(fitted_tumor_dice=row["fitted_tumor_dice"], direct_tumor_dice=row["direct_tumor_dice"])
                        gland = gland & ~tumor; method = "draw_native_grid"
                    else:
                        gland, tumor = recover_normal(image_path, label_path, draw_path, rec)
                        method = rec.get("method", "normal_v1")
                    rec["method"] = method
                    save_case(dst, folders, image_path, draw_path, tumor, gland)
            except Exception as e:
                # (c) gate failed -> keep the slice, best mask on IMAGE grid, flag for review
                reasons.append(f"{type(e).__name__}: {e}")
                tumor, gland, method = fallback_mask(cat, image_path, label_path, draw_path, rec)
                rec["method"] = method
                save_case(dst, folders, image_path, draw_path, tumor, gland)
                if method == "no_mask": reasons.append("no mask could be made")
            rec["status"] = "review" if reasons else "verified"
            rec["reason"] = " | ".join(reasons)
            audit.append(rec)
            if len(audit) % 50 == 0:
                el = time.time() - t0
                print(f"{len(audit):5d}/{len(inv)} slices  ({el/60:.1f} min, ~{el/len(audit)*(len(inv)-len(audit))/60:.0f} min left)")

audit = pd.DataFrame(audit)
audit.to_csv(OUT / "QC" / "FULL_COHORT_AUDIT.csv", index=False, encoding="utf-8-sig")
print(f"Done in {(time.time()-t0)/60:.1f} min")
display(pd.crosstab(audit.category, audit.status, margins=True))
display(pd.crosstab(audit.category, audit.method))

# ## 5. Final check — every mask has the IMAGE height × width

problems = []
for cat, (di, dd, dl) in CATS.items():
    d = OUT / cat
    imgs = {p.stem: p for p in (d / di).iterdir() if p.is_file()}
    for f in (dl,) + AUX:
        masks = {p.stem: p for p in (d / f).iterdir() if p.is_file()}
        if set(masks) != set(imgs):
            problems.append(f"{cat}/{f}: {len(set(imgs) ^ set(masks))} files without partner")
        for s, p in imgs.items():
            if s in masks and img_size(p) != img_size(masks[s]):
                problems.append(f"{cat}/{f}/{s}: mask {img_size(masks[s])} != image {img_size(p)}")
n_out = {cat: sum(1 for p in (OUT / cat / CATS[cat][0]).iterdir() if p.is_file()) for cat in CATS}
print("Slices in OUT:", n_out, "| total", sum(n_out.values()), "(original:", len(inv), ")")
print("SIZE CHECK:", "OK — every mask has exactly its IMAGE size" if not problems else problems[:20])

summary = {"total_slices": int(len(audit)), "patients": int(audit.patient_id.nunique()),
           "size_check_problems": problems, "by_category": {}}
for cat in CATS:
    a = audit[audit.category == cat]
    summary["by_category"][cat] = {"slices": int(len(a)), "patients": int(a.patient_id.nunique()),
        "status": a.status.value_counts().to_dict(), "method": a.method.value_counts().to_dict(),
        "review_reasons": a[a.status == "review"].reason.str.split(":").str[-1].str.strip().value_counts().to_dict()}
(OUT / "QC" / "FULL_COHORT_SUMMARY.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps({c: {k: v[k] for k in ("slices", "patients", "status")} for c, v in summary["by_category"].items()}, indent=2))

# ## 6. Visual review of flagged slices (red = gland, blue = tumour)

def show(rows, n=12, cols=4):
    rows = rows.head(n)
    if rows.empty: print("nothing to show"); return
    r = int(np.ceil(len(rows) / cols))
    fig, axes = plt.subplots(r, cols, figsize=(4.2 * cols, 4.2 * r))
    for ax in np.ravel(axes): ax.axis("off")
    for ax, row in zip(np.ravel(axes), rows.itertuples()):
        di, dd, dl = CATS[row.category]; d = OUT / row.category; stem = Path(row.image).stem + ".png"
        img = np.asarray(Image.open(d / di / row.image).convert("RGB"))
        g = np.asarray(Image.open(d / "LABEL_GLAND" / stem)) > 0
        t = np.asarray(Image.open(d / "LABEL_TUMOR" / stem)) > 0
        ov = img.copy()
        for m, col in ((g, (255, 0, 0)), (t, (0, 80, 255))):
            edge = m & ~ndi.binary_erosion(m, iterations=2)
            ov[edge] = col
        ax.imshow(ov); ax.set_title(f"{row.category.split()[0]} {row.image}\n{row.method}", fontsize=8)
    plt.tight_layout(); plt.show()

review = audit[audit.status == "review"]
print(f"{len(review)} slices flagged for review")
show(review.sample(min(12, len(review)), random_state=RANDOM_SEED) if len(review) else review)

# check a few verified slices as well
show(audit[audit.status == "verified"].sample(min(8, (audit.status == "verified").sum()), random_state=1), n=8)

# ## 7. Patient-level split (no patient in two splits)

rng = np.random.default_rng(RANDOM_SEED)
pat = audit.groupby("patient_id").agg(cohort=("patient_id", lambda s: s.iloc[0][0])).reset_index()
assign = {}
for cohort, grp in pat.groupby("cohort"):          # stratify by cohort (B = benign, M = malignant)
    ids = grp.patient_id.to_numpy(); rng.shuffle(ids)
    n_tr = int(round(SPLIT[0] * len(ids))); n_va = int(round(SPLIT[1] * len(ids)))
    for i, p in enumerate(ids):
        assign[p] = "train" if i < n_tr else ("val" if i < n_tr + n_va else "test")
audit["split"] = audit.patient_id.map(assign)
assert audit.groupby("patient_id").split.nunique().max() == 1, "a patient appears in two splits"
audit.to_csv(OUT / "QC" / "FULL_COHORT_AUDIT.csv", index=False, encoding="utf-8-sig")
audit[["category", "image", "patient_id", "side", "slice", "status", "split"]].to_csv(
    OUT / "QC" / "PATIENT_SPLIT.csv", index=False, encoding="utf-8-sig")
display(pd.crosstab([audit.split], audit.category, margins=True))
display(audit.groupby("split").patient_id.nunique().rename("patients"))
print("Saved:", OUT / "QC" / "PATIENT_SPLIT.csv")

# ## Outputs
# - `CORRECT_DATA_FULL/<class>/IMAGE`, `DRAW IMAGE` — byte-identical copies of the originals
# - `…/LABEL` (0 / 127 gland / 255 tumour), `LABEL_GLAND`, `LABEL_TUMOR`, `LABEL_CLASS_ID` — all at the IMAGE size
# - `QC/FULL_COHORT_AUDIT.csv` — one row per slice (patient, method, metrics, status, reason, split)
# - `QC/FULL_COHORT_SUMMARY.json` — counts for report Table 12
# - `QC/PATIENT_SPLIT.csv` — patient-level train / val / test assignment
# 
# Send `FULL_COHORT_SUMMARY.json` and `FULL_COHORT_AUDIT.csv` to complete the report.
