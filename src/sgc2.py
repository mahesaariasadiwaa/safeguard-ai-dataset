
"""sgc2.py - SAFEGUARD AI comparison (full-head ROI). Fitur A/V/B, GA, KNN, landmark, metrik."""
import time, random, itertools
from pathlib import Path
import numpy as np, pandas as pd, cv2
from skimage.feature import hog, local_binary_pattern
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

LABELS = ['HELMET', 'NO_HELMET']; L2I = {'HELMET': 0, 'NO_HELMET': 1}; NOT_DET = 'TIDAK TERDETEKSI'; MIN_BOX = 40
UI_TO_LABEL = {'HELMET': 'HELMET', 'NO_HELMET': 'NO_HELMET', 'TOPI BIASA': 'NO_HELMET'}

def load_gt(base):
    base = Path(base); d = base / 'dataset_v2'; cmp = base / 'comparison_v3'
    sp = pd.read_csv(d / 'split_plan_v2.csv')
    an = pd.read_csv(cmp / '02_annotation' / 'head_bbox_fullhead.csv').drop_duplicates('filename', keep='last')
    an = an[['filename', 'x1', 'y1', 'x2', 'y2', 'view', 'cut_by_frame']]
    df = sp.merge(an, on='filename', how='left')
    assert len(df) == 600 and df['x1'].notna().all(), 'Anotasi full-head belum 600/600'
    df['session_num'] = df['session'].str.extract(r'(\d+)')[0].astype(int)
    df['path'] = [str(d / 'fullframe' / c / f) for c, f in zip(df['condition'], df['filename'])]
    pm = cmp / '03_split' / 'person_map.csv'
    if pm.exists(): df = df.merge(pd.read_csv(pm)[['session_num', 'person_real']], on='session_num', how='left')
    df['y'] = df['label'].map(L2I)
    return df.reset_index(drop=True)

def crop(img, box):
    H, W = img.shape[:2]; x1, y1, x2, y2 = [int(round(v)) for v in box]
    return img[max(0, y1):min(H, y2), max(0, x1):min(W, x2)]

def _gray(i): return cv2.cvtColor(i, cv2.COLOR_BGR2GRAY) if i.ndim == 3 else i
def _clahe(g): return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)
def _lbp_grid(g, gy, gx):
    l = local_binary_pattern(g, 8, 1, 'uniform'); H, W = l.shape; out = []
    for i in range(gy):
        for j in range(gx):
            h, _ = np.histogram(l[i * H // gy:(i + 1) * H // gy, j * W // gx:(j + 1) * W // gx], bins=10, range=(0, 10))
            h = h.astype(np.float32); h /= (h.sum() + 1e-7); out.append(h)
    return np.concatenate(out)
def _hog(g): return hog(g, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), block_norm='L2-Hys', feature_vector=True)

def feat_A(roi):
    g = _clahe(cv2.resize(_gray(roi), (128, 128), interpolation=cv2.INTER_AREA))
    return np.concatenate([_hog(g), _lbp_grid(g, 4, 4)]).astype(np.float32)
def feat_top(roi):
    top = roi[:max(8, int(0.55 * roi.shape[0]))]
    g = _clahe(cv2.resize(_gray(top), (128, 64), interpolation=cv2.INTER_AREA))
    return np.concatenate([_hog(g), _lbp_grid(g, 2, 4)]).astype(np.float32)

# ---------- landmark (14 titik semantik, sama untuk MediaPipe dan OpenCV-LBF) ----------
SEM = ['eyeL_out', 'eyeL_in', 'eyeR_out', 'eyeR_in', 'nose', 'mouthL', 'mouthR', 'chin', 'jawL', 'jawR',
       'browL_out', 'browL_in', 'browR_out', 'browR_in']          # L/R = sisi kiri/kanan GAMBAR
MP_IDX = dict(eyeL_out=33, eyeL_in=133, eyeR_out=263, eyeR_in=362, nose=1, mouthL=61, mouthR=291, chin=152,
              jawL=234, jawR=454, browL_out=70, browL_in=107, browR_out=300, browR_in=336)
LBF_IDX = dict(eyeL_out=36, eyeL_in=39, eyeR_out=45, eyeR_in=42, nose=30, mouthL=48, mouthR=54, chin=8,
               jawL=0, jawR=16, browL_out=17, browL_in=21, browR_out=26, browR_in=22)
GEO_NAMES = [f'{k}_{ax}' for k in SEM for ax in 'xy'] + ['tilt', 'mouth_w', 'jaw_w', 'brow_eye_gap', 'face_h', 'lm_ok']

class LM:
    def __init__(self, backend, lbf_model=None):
        self.backend = backend
        if backend == 'mediapipe':
            import mediapipe as mp
            self.m = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=False, min_detection_confidence=0.5)
        else:
            self.haar = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            self.fm = cv2.face.createFacemarkLBF(); self.fm.loadModel(str(lbf_model))
    def __call__(self, img):
        H, W = img.shape[:2]
        if self.backend == 'mediapipe':
            r = self.m.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            if not r.multi_face_landmarks: return None, None
            lm = r.multi_face_landmarks[0].landmark
            xs = np.array([p.x for p in lm]) * W; ys = np.array([p.y for p in lm]) * H
            pts = np.array([[xs[MP_IDX[k]], ys[MP_IDX[k]]] for k in SEM], np.float32)
            box = (xs.min(), ys.min(), xs.max(), ys.max())
        else:
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); f = self.haar.detectMultiScale(g, 1.1, 5, minSize=(60, 60))
            if len(f) == 0: return None, None
            x, y, w, h = max(f, key=lambda q: q[2] * q[3]); ok, lms = self.fm.fit(g, np.array([[x, y, w, h]], dtype=np.int32))
            if not ok: return None, None
            p = lms[0][0]; pts = np.array([p[LBF_IDX[k]] for k in SEM], np.float32); box = (x, y, x + w, y + h)
        return pts, (max(0, box[0]), max(0, box[1]), min(W, box[2]), min(H, box[3]))

def geo_features(pts):
    v = np.full(len(GEO_NAMES), np.nan, np.float32); v[-1] = 0.0
    if pts is None: return v
    ix = {k: i for i, k in enumerate(SEM)}; a, b = pts[ix['eyeL_out']], pts[ix['eyeR_out']]; s = float(np.linalg.norm(b - a))
    if s < 3: return v
    c = (a + b) / 2; rel = ((pts - c) / s).reshape(-1)
    d = lambda p, q: float(np.linalg.norm(pts[ix[p]] - pts[ix[q]])) / s
    tilt = np.arctan2(b[1] - a[1], b[0] - a[0])
    bg = ((pts[ix['eyeL_out'], 1] - pts[ix['browL_out'], 1]) + (pts[ix['eyeR_out'], 1] - pts[ix['browR_out'], 1])) / 2 / s
    fh = (pts[ix['chin'], 1] - (pts[ix['browL_out'], 1] + pts[ix['browR_out'], 1]) / 2) / s
    v[:] = np.concatenate([rel, [tilt, d('mouthL', 'mouthR'), d('jawL', 'jawR'), bg, fh, 1.0]])
    return v

# ---------- geometri kotak ----------
def iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1); u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0
def calibrate_ratios(fb, gt):
    w = fb[:, 2] - fb[:, 0]; h = fb[:, 3] - fb[:, 1]
    r = np.stack([(gt[:, 0] - fb[:, 0]) / w, (gt[:, 1] - fb[:, 1]) / h, (gt[:, 2] - fb[:, 0]) / w, (gt[:, 3] - fb[:, 1]) / h], 1)
    return np.median(r, 0).tolist(), r.std(0).tolist()
def expand(fb, ratios, shape=(480, 640)):
    x1, y1, x2, y2 = fb; w, h = x2 - x1, y2 - y1; a, b, c, d = ratios
    return (max(0, x1 + a * w), max(0, y1 + b * h), min(shape[1], x1 + c * w), min(shape[0], y1 + d * h))

# ---------- metrik ----------
def cls_metrics(yt, yp):
    yt, yp = np.asarray(yt), np.asarray(yp)
    m = dict(n=len(yt), accuracy=accuracy_score(yt, yp), prec_macro=precision_score(yt, yp, average='macro', zero_division=0),
             rec_macro=recall_score(yt, yp, average='macro', zero_division=0), f1_macro=f1_score(yt, yp, average='macro', zero_division=0),
             f1_weighted=f1_score(yt, yp, average='weighted', zero_division=0))
    for i, lb in enumerate(LABELS):
        m['recall_' + lb] = recall_score(yt, yp, labels=[i], average=None, zero_division=0)[0]
        m['precision_' + lb] = precision_score(yt, yp, labels=[i], average=None, zero_division=0)[0]
    m['NO_to_HELMET'] = int(((yt == 1) & (yp == 0)).sum()); m['HELMET_to_NO'] = int(((yt == 0) & (yp == 1)).sum())
    return m

# ---------- GA + KNN (SATU prosedur untuk semua pipeline) ----------
GA_DEFAULT = dict(POP=40, NGEN=30, CXPB=0.7, MUTPB=0.3, CX_INDPB=0.5, MUT_INDPB=None, TOURN=3, ELITE=2, INIT_P=0.5, LAMBDA=0.02, K_FIT=5)
GRID_K = [1, 3, 5, 7, 9, 11, 13, 15, 21]; GRID_METRIC = ['euclidean', 'manhattan']; GRID_W = ['uniform', 'distance']

def run_ga(Xtr, ytr, gtr, min_feats, ga, seed, log=print):
    from deap import base, creator, tools, algorithms
    import copy
    random.seed(seed); np.random.seed(seed)
    D = Xtr.shape[1]; folds = list(LeaveOneGroupOut().split(Xtr, ytr, gtr)); mut = ga['MUT_INDPB'] or max(0.01, 1.0 / D); cache = {}
    def cvf1(m):
        key = np.packbits(m).tobytes()
        if key in cache: return cache[key]
        Xm = Xtr[:, np.flatnonzero(m)]; sc = []
        for a, b in folds:
            mu, sd = Xm[a].mean(0), Xm[a].std(0) + 1e-8
            p = KNeighborsClassifier(n_neighbors=ga['K_FIT']).fit((Xm[a] - mu) / sd, ytr[a]).predict((Xm[b] - mu) / sd)
            sc.append(f1_score(ytr[b], p, average='macro'))
        cache[key] = float(np.mean(sc)); return cache[key]
    def ev(ind):
        m = np.array(ind, dtype=bool); n = int(m.sum())
        return (0.0,) if n < min_feats else (cvf1(m) - ga['LAMBDA'] * n / D,)
    if not hasattr(creator, 'FitMaxGA'):
        creator.create('FitMaxGA', base.Fitness, weights=(1.0,)); creator.create('IndGA', list, fitness=creator.FitMaxGA)
    tb = base.Toolbox(); tb.register('attr', lambda: int(random.random() < ga['INIT_P']))
    tb.register('individual', tools.initRepeat, creator.IndGA, tb.attr, D); tb.register('population', tools.initRepeat, list, tb.individual)
    tb.register('mate', tools.cxUniform, indpb=ga['CX_INDPB']); tb.register('mutate', tools.mutFlipBit, indpb=mut)
    tb.register('select', tools.selTournament, tournsize=ga['TOURN'])
    t0 = time.perf_counter(); pop = tb.population(n=ga['POP'])
    for i in pop: i.fitness.values = ev(i)
    hist, best = [], None
    def rec(g):
        nonlocal best
        fits = np.array([i.fitness.values[0] for i in pop]); b = tools.selBest(pop, 1)[0]
        if best is None or b.fitness.values[0] > best[0]: best = (b.fitness.values[0], np.array(b, dtype=bool))
        bm = np.array(b, dtype=bool)
        hist.append(dict(generation=g, fitness_max=fits.max(), fitness_mean=fits.mean(), best_n_features=int(bm.sum()),
                         best_cv_macro_f1=cvf1(bm) if bm.sum() >= min_feats else 0.0))
        if g % 5 == 0 or g == ga['NGEN']: log(f"  Gen {g:>2} | fit max {fits.max():.4f} mean {fits.mean():.4f} | fitur {int(bm.sum())}/{D}")
    rec(0)
    for g in range(1, ga['NGEN'] + 1):
        elite = [copy.deepcopy(i) for i in tools.selBest(pop, ga['ELITE'])]
        off = algorithms.varAnd(tb.select(pop, len(pop) - ga['ELITE']), tb, ga['CXPB'], ga['MUTPB'])
        for i in off:
            if not i.fitness.valid: i.fitness.values = ev(i)
        pop = elite + off; rec(g)
    return best[1], pd.DataFrame(hist), time.perf_counter() - t0

def grid_search(Xc, y, tr, va, groups, mode):
    sc = StandardScaler().fit(Xc[tr]); A = sc.transform(Xc[tr]); rows = []
    B = sc.transform(Xc[va]) if len(va) else None
    folds = list(LeaveOneGroupOut().split(Xc[tr], y[tr], groups[tr])) if mode == 'cv' else None
    for k, met, wt in itertools.product(GRID_K, GRID_METRIC, GRID_W):
        if k > len(tr) - 1: continue
        if mode == 'val':
            p = KNeighborsClassifier(n_neighbors=k, metric=met, weights=wt).fit(A, y[tr]).predict(B); f1 = f1_score(y[va], p, average='macro')
        else:
            f = []
            for a, b in folds:
                s = StandardScaler().fit(Xc[tr][a])
                p = KNeighborsClassifier(n_neighbors=k, metric=met, weights=wt).fit(s.transform(Xc[tr][a]), y[tr][a]).predict(s.transform(Xc[tr][b]))
                f.append(f1_score(y[tr][b], p, average='macro'))
            f1 = float(np.mean(f))
        rows.append(dict(K=k, metric=met, weights=wt, sel_f1_macro=f1))
    return pd.DataFrame(rows).sort_values(['sel_f1_macro', 'K'], ascending=[False, True]).reset_index(drop=True)

def build(X, y, tr, mask, best):
    cols = np.flatnonzero(mask); sc = StandardScaler().fit(X[tr][:, cols]); t = time.perf_counter()
    knn = KNeighborsClassifier(n_neighbors=int(best['K']), metric=best['metric'], weights=best['weights']).fit(sc.transform(X[tr][:, cols]), y[tr])
    return dict(knn=knn, scaler=sc, mask=mask.copy(), ytr=y[tr].copy(), t_fit=time.perf_counter() - t,
                params=dict(K=int(best['K']), metric=best['metric'], weights=best['weights']))

def predict(b, X):
    t = time.perf_counter(); Xs = b['scaler'].transform(np.asarray(X, np.float32)[:, b['mask']]); pred = b['knn'].predict(Xs)
    dist, idx = b['knn'].kneighbors(Xs); vote = (b['ytr'][idx] == pred[:, None]).mean(1)
    return pred, vote, dist.mean(1), (time.perf_counter() - t) * 1000 / max(len(Xs), 1)

def fit_pipeline(X, y, groups, split, min_feats, ga=None, seed=42, mode='val', log=print):
    ga = {**GA_DEFAULT, **(ga or {})}; split = np.asarray(split)
    tr, va = np.where(split == 'train')[0], np.where(split == 'val')[0]
    mask, hist, t_ga = run_ga(X[tr], y[tr], groups[tr], min_feats, ga, seed, log)
    out = dict(t_ga=t_ga, hist=hist, ga=ga, seed=seed, mode=mode)
    for name, m in [('ga', mask), ('noga', np.ones(X.shape[1], bool))]:
        g = grid_search(X[:, m], y, tr, va, groups, mode); b = build(X, y, tr, m, g.iloc[0]); out[name] = b; out['grid_' + name] = g
        if len(va):
            p, _, _, ms = predict(b, X[va]); out['val_' + name] = {**cls_metrics(y[va], p), 't_pred_ms': ms}
    return out


# ==== PATCH_TASKS_V1: LM dengan backend 'tasks' (MediaPipe FaceLandmarker), 'mediapipe' (lama), 'lbf' ====
class LM:
    def __init__(self, backend, lbf_model=None, task_model=None):
        self.backend = backend
        if backend == 'tasks':
            import mediapipe as mp
            from mediapipe.tasks import python as mpp
            from mediapipe.tasks.python import vision
            self.mp = mp
            opts = vision.FaceLandmarkerOptions(base_options=mpp.BaseOptions(model_asset_path=str(task_model)),
                                                running_mode=vision.RunningMode.IMAGE, num_faces=1, min_face_detection_confidence=0.5)
            self.m = vision.FaceLandmarker.create_from_options(opts)
        elif backend == 'mediapipe':
            import mediapipe as mp
            self.m = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=False, min_detection_confidence=0.5)
        else:
            self.haar = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            self.fm = cv2.face.createFacemarkLBF(); self.fm.loadModel(str(lbf_model))
    def __call__(self, img):
        H, W = img.shape[:2]
        if self.backend in ('tasks', 'mediapipe'):
            if self.backend == 'tasks':
                rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                r = self.m.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb))
                if not r.face_landmarks: return None, None
                lm = r.face_landmarks[0]
            else:
                r = self.m.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                if not r.multi_face_landmarks: return None, None
                lm = r.multi_face_landmarks[0].landmark
            xs = np.array([p.x for p in lm]) * W; ys = np.array([p.y for p in lm]) * H
            pts = np.array([[xs[MP_IDX[k]], ys[MP_IDX[k]]] for k in SEM], np.float32)
            box = (xs.min(), ys.min(), xs.max(), ys.max())
        else:
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); f = self.haar.detectMultiScale(g, 1.1, 5, minSize=(60, 60))
            if len(f) == 0: return None, None
            x, y, w, h = max(f, key=lambda q: q[2] * q[3]); ok, lms = self.fm.fit(g, np.array([[x, y, w, h]], dtype=np.int32))
            if not ok: return None, None
            p = lms[0][0]; pts = np.array([p[LBF_IDX[k]] for k in SEM], np.float32); box = (x, y, x + w, y + h)
        return pts, (max(0, box[0]), max(0, box[1]), min(W, box[2]), min(H, box[3]))
