
"""sgc.py - SAFEGUARD AI comparison: fitur HOG+LBP, klasifikator KNN+mask GA, lokalisasi B1/B2/B3."""
import json, time
from pathlib import Path
import numpy as np, pandas as pd, cv2, joblib
from skimage.feature import hog, local_binary_pattern

LABELS = ['HELMET', 'NO_HELMET']
LABEL2ID = {'HELMET': 0, 'NO_HELMET': 1}
LABEL_MAPPING = {
    'helm_benar': {'model_label': 'HELMET', 'ui_category': 'HELMET'},
    'tanpa_helm': {'model_label': 'NO_HELMET', 'ui_category': 'NO_HELMET'},
    'topi_biasa': {'model_label': 'NO_HELMET', 'ui_category': 'TOPI BIASA'},
    'helm_dipegang': {'model_label': 'NO_HELMET', 'ui_category': 'NO_HELMET'},
    'helm_dekat_kepala': {'model_label': 'NO_HELMET', 'ui_category': 'NO_HELMET'},
    'helm_salah_posisi': {'model_label': 'NO_HELMET', 'ui_category': 'NO_HELMET'}}
UI_TO_LABEL = {'HELMET': 'HELMET', 'NO_HELMET': 'NO_HELMET', 'TOPI BIASA': 'NO_HELMET'}
METHODS = ['A1', 'B1', 'B2', 'B3']
NOT_DET = 'TIDAK TERDETEKSI'
MIN_BOX = 40

# ---------- preprocessing & fitur (identik dengan eksperimen kedua) ----------
def preprocess(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    g = cv2.resize(g, (128, 128), interpolation=cv2.INTER_AREA)
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)

def features(img):
    g = preprocess(img)
    h = hog(g, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), block_norm='L2-Hys', feature_vector=True)
    l = local_binary_pattern(g, 8, 1, 'uniform'); H, W = l.shape; fs = []
    for i in range(4):
        for j in range(4):
            cell = l[i * H // 4:(i + 1) * H // 4, j * W // 4:(j + 1) * W // 4]
            hist, _ = np.histogram(cell, bins=10, range=(0, 10)); hist = hist.astype(np.float32); hist /= (hist.sum() + 1e-7); fs.append(hist)
    return np.concatenate([h.astype(np.float32)] + fs).astype(np.float32)

# ---------- klasifikator (model eksperimen kedua) ----------
class Clf:
    def __init__(self, path):
        b = joblib.load(path)
        self.knn, self.scaler = b['knn'], b['scaler']; self.mask = np.asarray(b['mask'], bool)
        self.y_train = np.asarray(b['y_train']); self.ood = b.get('ood_threshold')
    def predict(self, F):
        X = np.asarray(F, np.float32)[:, self.mask]; Xs = self.scaler.transform(X)
        pred = self.knn.predict(Xs); dist, idx = self.knn.kneighbors(Xs)
        vote = (self.y_train[idx] == pred[:, None]).mean(1); md = dist.mean(1)
        return pred, vote, md

# ---------- data & geometri ----------
def load_dataset(base):
    d = Path(base) / 'dataset_v2'
    sp = pd.read_csv(d / 'split_plan_v2.csv')
    an = pd.read_csv(d / 'annotations' / 'head_bbox_v2.csv').drop_duplicates('filename', keep='last')
    an = an[['filename', 'x1', 'y1', 'x2', 'y2']].rename(columns={'x1': 'gx1', 'y1': 'gy1', 'x2': 'gx2', 'y2': 'gy2'})
    df = sp.merge(an, on='filename', how='left')
    df['path'] = [str(d / 'fullframe' / c / f) for c, f in zip(df['condition'], df['filename'])]
    return df

def iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0

def clipbox(b, W=640, H=480):
    return (int(max(0, b[0])), int(max(0, b[1])), int(min(W, b[2])), int(min(H, b[3])))

def calibrate_ratios(fb, gt):
    """Median rasio kotak kepala (GT) terhadap kotak wajah. Hanya dipanggil dengan data TRAIN."""
    w = fb[:, 2] - fb[:, 0]; h = fb[:, 3] - fb[:, 1]
    r = np.stack([(gt[:, 0] - fb[:, 0]) / w, (gt[:, 1] - fb[:, 1]) / h, (gt[:, 2] - fb[:, 0]) / w, (gt[:, 3] - fb[:, 1]) / h], 1)
    return np.median(r, 0).tolist(), r.std(0).tolist()

def expand(fb, ratios, shape=(480, 640)):
    x1, y1, x2, y2 = fb; w, h = x2 - x1, y2 - y1; a, b, c, d = ratios
    return clipbox((x1 + a * w, y1 + b * h, x1 + c * w, y1 + d * h), shape[1], shape[0])

# ---------- B1: Haar face ----------
_C = {}
def haar_face(img, cascade, scale=1.1, nn=5, minsize=60):
    if cascade not in _C: _C[cascade] = cv2.CascadeClassifier(cv2.data.haarcascades + cascade)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    f = _C[cascade].detectMultiScale(g, scale, nn, minSize=(minsize, minsize))
    if len(f) == 0: return None, 0
    x, y, w, h = max(f, key=lambda q: q[2] * q[3])
    return (int(x), int(y), int(x + w), int(y + h)), len(f)

def loc_B1(img, P):
    fb, _ = haar_face(img, P['cascade'])
    return None if fb is None else expand(fb, P['ratios'], img.shape)

# ---------- B2: wajah + landmark (MediaPipe FaceMesh) ----------
_M = None
def mesh_face(img):
    global _M
    if _M is None:
        import mediapipe as mp
        _M = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=False, min_detection_confidence=0.5)
    r = _M.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    if not r.multi_face_landmarks: return None
    H, W = img.shape[:2]; lm = r.multi_face_landmarks[0].landmark
    xs = np.array([p.x for p in lm]) * W; ys = np.array([p.y for p in lm]) * H
    return clipbox((xs.min(), ys.min(), xs.max(), ys.max()), W, H)

def loc_B2(img, P):
    fb = mesh_face(img)
    return None if fb is None else expand(fb, P['ratios'], img.shape)

# ---------- B3: detektor kepala (Sliding Window + KNN, HOG+LBP, mask GA) ----------
def windows(shape, scales, stride):
    H, W = shape[:2]; out = []
    for (w, h) in scales:
        w, h = min(int(w), W), min(int(h), H); sx, sy = max(8, int(w * stride)), max(8, int(h * stride))
        for y in range(0, H - h + 1, sy):
            for x in range(0, W - w + 1, sx): out.append((x, y, x + w, y + h))
    return out

class HeadDet:
    def __init__(self, path): self.__dict__.update(joblib.load(path))
    def detect(self, img):
        bx = windows(img.shape, self.scales, self.stride)
        F = np.stack([features(img[y1:y2, x1:x2]) for x1, y1, x2, y2 in bx])
        Xs = self.scaler.transform(F[:, self.mask]); dist, idx = self.knn.kneighbors(Xs)
        s = (self.y[idx] == 1).mean(1) + 0.01 / (1 + dist.mean(1))
        i = int(np.argmax(s)); return bx[i], float(s[i])

# ---------- deteksi terstandar, klasifikasi, metrik ----------
RAW = {'B1': ('05_face_B1', 'det_B1_raw.csv'), 'B2': ('06_landmark_B2', 'det_B2_raw.csv'), 'B3': ('07_head_B3', 'det_B3_raw.csv')}

def load_dets(cmp, method, ds):
    cmp = Path(cmp); out = ds[['filename', 'split', 'condition', 'label', 'gx1', 'gy1', 'gx2', 'gy2', 'path']].copy()
    if method == 'A1':
        out['detected'] = True
        for a, b in zip(['x1', 'y1', 'x2', 'y2'], ['gx1', 'gy1', 'gx2', 'gy2']): out[a] = out[b]
        out['score'] = 1.0; out['time_ms'] = 0.0
    else:
        P = json.load(open(cmp / 'models' / f'loc_{method}.json'))
        raw = pd.read_csv(cmp / RAW[method][0] / RAW[method][1])
        if method == 'B1': raw = raw[raw['cascade'] == P['cascade']]
        raw = raw.drop_duplicates('filename'); out = out.merge(raw, on='filename', how='left')
        if method in ('B1', 'B2'):
            det = out['ok'].fillna(False).astype(bool).values; bx = []
            for r, d in zip(out.itertuples(), det):
                bx.append(expand((r.fx1, r.fy1, r.fx2, r.fy2), P['ratios']) if d else (np.nan,) * 4)
            out[['x1', 'y1', 'x2', 'y2']] = np.array(bx, dtype=float); out['detected'] = det; out['score'] = 1.0
        else:
            out['detected'] = (out['score'].notna() & (out['score'] >= P['thr'])).values
    ious = []
    for r in out.itertuples():
        ious.append(iou((r.x1, r.y1, r.x2, r.y2), (r.gx1, r.gy1, r.gx2, r.gy2)) if r.detected else np.nan)
    out['iou'] = ious; out['time_ms'] = out['time_ms'].fillna(0.0)
    return out

def classify(dets, clf):
    out = dets[['filename', 'split', 'condition', 'label', 'detected', 'x1', 'y1', 'x2', 'y2', 'iou', 'time_ms']].copy()
    feats, idxs, tf = [], [], []
    for i, r in enumerate(dets.itertuples()):
        if not r.detected: continue
        img = cv2.imread(r.path); x1, y1, x2, y2 = [int(v) for v in (r.x1, r.y1, r.x2, r.y2)]
        roi = img[y1:y2, x1:x2]
        if roi.size == 0 or (x2 - x1) < MIN_BOX or (y2 - y1) < MIN_BOX: continue
        t = time.perf_counter(); feats.append(features(roi)); tf.append((time.perf_counter() - t) * 1000); idxs.append(i)
    out['status'] = NOT_DET; out['vote_ratio'] = np.nan; out['mean_dist'] = np.nan; out['ood'] = False; out['t_clf_ms'] = 0.0
    if feats:
        t0 = time.perf_counter(); pred, vote, md = clf.predict(np.stack(feats)); tk = (time.perf_counter() - t0) * 1000 / len(feats)
        ii = out.index[idxs]
        out.loc[ii, 'status'] = [LABELS[p] for p in pred]; out.loc[ii, 'vote_ratio'] = vote; out.loc[ii, 'mean_dist'] = md
        out.loc[ii, 'ood'] = (md > clf.ood) if clf.ood else False; out.loc[ii, 't_clf_ms'] = np.array(tf) + tk
    out['detected'] = out['status'] != NOT_DET
    return out

def clf_metrics(d):
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    n = len(d); det = d[d['status'] != NOT_DET]
    m = {'n': n, 'detected': len(det), 'coverage': len(det) / n if n else np.nan}
    if len(det):
        yt, yp = det['label'].map(LABEL2ID).values, det['status'].map(LABEL2ID).values
        m.update(acc_detected=accuracy_score(yt, yp), prec_macro=precision_score(yt, yp, average='macro', zero_division=0),
                 rec_macro=recall_score(yt, yp, average='macro', zero_division=0), f1_macro=f1_score(yt, yp, average='macro', zero_division=0),
                 f1_weighted=f1_score(yt, yp, average='weighted', zero_division=0),
                 recall_HELMET=recall_score(yt, yp, labels=[0], average=None, zero_division=0)[0],
                 recall_NO_HELMET=recall_score(yt, yp, labels=[1], average=None, zero_division=0)[0])
    m['acc_e2e'] = float((d['status'] == d['label']).sum() / n) if n else np.nan
    nh = d['label'] == 'NO_HELMET'; hh = d['label'] == 'HELMET'
    m['NO_HELMET_pred_HELMET'] = int((nh & (d['status'] == 'HELMET')).sum())
    m['HELMET_pred_NO_HELMET'] = int((hh & (d['status'] == 'NO_HELMET')).sum())
    m['NO_HELMET_undetected'] = int((nh & (d['status'] == NOT_DET)).sum()); m['HELMET_undetected'] = int((hh & (d['status'] == NOT_DET)).sum())
    wrong = det[det['status'] != det['label']]; m['wrong_detected'] = len(wrong); m['wrong_flagged_ood'] = int(wrong['ood'].sum())
    return m

# ---------- pipeline end-to-end (untuk webcam/backend) ----------
def load_ctx(cmp, method):
    cmp = Path(cmp); P = json.load(open(cmp / 'models' / f'loc_{method}.json'))
    ctx = {'method': method, 'P': P, 'clf': Clf(cmp / 'models' / 'model_final_v2.joblib')}
    if method == 'B3': ctx['hd'] = HeadDet(cmp / 'models' / 'head_detector_B3.joblib')
    return ctx

def run_pipeline(img, ctx):
    t0 = time.perf_counter(); m = ctx['method']; box = None
    if m == 'B1': box = loc_B1(img, ctx['P'])
    elif m == 'B2': box = loc_B2(img, ctx['P'])
    elif m == 'B3':
        b, s = ctx['hd'].detect(img); box = b if s >= ctx['P']['thr'] else None
    t1 = time.perf_counter(); res = {'status': NOT_DET, 'box': None, 'vote_ratio': None, 'needs_check': False, 't_loc_ms': (t1 - t0) * 1000, 't_clf_ms': 0.0}
    if box is None: return res
    x1, y1, x2, y2 = box; roi = img[y1:y2, x1:x2]
    if roi.size == 0 or (x2 - x1) < MIN_BOX or (y2 - y1) < MIN_BOX: return res
    pred, vote, md = ctx['clf'].predict(features(roi)[None, :])
    res.update(status=LABELS[int(pred[0])], box=[int(v) for v in box], vote_ratio=float(vote[0]),
               needs_check=bool(ctx['clf'].ood and md[0] > ctx['clf'].ood), t_clf_ms=(time.perf_counter() - t1) * 1000)
    return res
