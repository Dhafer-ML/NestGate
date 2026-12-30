import pandas as pd, numpy as np, sys
audit, split, prio, out = sys.argv[1:5]
a = pd.read_csv(audit); s = pd.read_csv(split); p = pd.read_csv(prio) if prio != '-' else pd.DataFrame(columns=['category','image','priority'])
DIRS = {"benign PG": ("IMAGE","DRAW IMAGE","LABEL"), "malignant PG": ("IMAGE","DRAW IMAGE","LABEL"), "NORMAL PG": ("image","draw image","label")}
m = a.merge(s[['category','image','split_balanced','cv_fold']], on=['category','image'], how='left') \
     .merge(p[['category','image','priority']], on=['category','image'], how='left')
assert m.split_balanced.notna().all() and len(m) == len(a)
stem = m.image.str.rsplit('.', n=1).str[0]
m['image_path'] = [f"{c}/{DIRS[c][0]}/{i}" for c, i in zip(m.category, m.image)]
m['label_path'] = [f"{c}/{DIRS[c][2]}/{st}.png" for c, st in zip(m.category, stem)]
for k in ('LABEL_GLAND','LABEL_TUMOR','LABEL_CLASS_ID'):
    m[k.lower()+'_path'] = [f"{c}/{k}/{st}.png" for c, st in zip(m.category, stem)]
m['patient_diagnosis'] = np.where(m.patient_id.str.startswith('M'), 'malignant', 'benign')
m['slice_class'] = m.category.map({'benign PG':'benign','malignant PG':'malignant','NORMAL PG':'normal'})
m['has_tumor_slice'] = (m.slice_class != 'normal').astype(int)
m['verified'] = (m.status == 'verified').astype(int)
m['review_priority'] = m.priority.fillna('')
m['split'] = m.split_balanced; m['cv_fold'] = m.cv_fold.astype(int); m['side'] = pd.to_numeric(m.side, errors='coerce').astype('Int64')
cols = ['patient_id','patient_diagnosis','slice_class','has_tumor_slice','category','image','side','slice',
        'split','cv_fold','verified','status','review_priority','method','reason',
        'image_path','label_path','label_gland_path','label_tumor_path','label_class_id_path','image_sha256']
m = m[cols].sort_values(['patient_id','slice_class','side','slice'])
m.to_csv(f'{out}/SLICES_MASTER.csv', index=False, encoding='utf-8-sig')
g = m.groupby('patient_id')
pt = pd.DataFrame({'patient_diagnosis': g.patient_diagnosis.first(),
    'benign_slices': g.slice_class.apply(lambda x:(x=='benign').sum()),
    'malignant_slices': g.slice_class.apply(lambda x:(x=='malignant').sum()),
    'normal_slices': g.slice_class.apply(lambda x:(x=='normal').sum()),
    'total_slices': g.size(), 'verified_slices': g.verified.sum(),
    'review_A': g.review_priority.apply(lambda x:(x=='A').sum()), 'review_B': g.review_priority.apply(lambda x:(x=='B').sum()),
    'review_C': g.review_priority.apply(lambda x:(x=='C').sum()),
    'split': g.split.first(), 'cv_fold': g.cv_fold.first()}).reset_index()
assert g.split.nunique().max() == 1 and g.cv_fold.nunique().max() == 1
pt.to_csv(f'{out}/PATIENTS_MASTER.csv', index=False, encoding='utf-8-sig')
print(m.shape, pt.shape); print(pd.crosstab(pt.split, pt.patient_diagnosis, margins=True)); print(pd.crosstab(m.split, m.slice_class, margins=True))
print(pd.crosstab(m.split, m.verified, margins=True))
