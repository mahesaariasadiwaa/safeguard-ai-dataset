
"""sgc_hybrid.py - GA + KNN dengan pembobotan blok (hybrid SAFEGUARD AI)."""
import time, random, itertools, copy, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

LABELS = ['HELMET', 'NO_HELMET']
GA_PARAMS = dict(POP=40, NGEN=30, CXPB=0.7, MUTPB=0.3, CX_INDPB=0.5, TOURN=3, ELITE=2, INIT_P=0.5, LAMBDA=0.02, K_FIT=5, MIN_FEATS=20)
GRID_K = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21]; GRID_METRIC = ['euclidean', 'manhattan']; GRID_W = ['uniform', 'distance']

def zparams(X):
    mu = X.mean(0); sd = X.std(0); sd = np.where(sd < 1e-6, 1.0, sd); return mu, sd

def block_weights(blocks):
    """Dua kelompok: visual (HOG+LBP) dan wajah (LMK). Tiap kelompok total kontribusi jarak setara (bobot 1/sqrt(n))."""
    blocks = np.asarray(blocks); vis = np.isin(blocks, ['HOG', 'LBP']); w = np.ones(len(blocks), np.float32)
    for g in (vis, ~vis):
        n = int(g.sum())
        if n > 0: w[g] = 1.0 / np.sqrt(n)
    return w

def _w(blocks, cols, wmode):
    return block_weights(np.asarray(blocks)[cols]) if wmode == 'w' else np.ones(len(cols), np.float32)

def cv_f1(Xtr, ytr, folds, cols, blocks, wmode, k):
    Xm = Xtr[:, cols]; w = _w(blocks, cols, wmode); sc = []
    for a, b in folds:
        mu, sd = zparams(Xm[a])
        p = KNeighborsClassifier(n_neighbors=k).fit((Xm[a] - mu) / sd * w, ytr[a]).predict((Xm[b] - mu) / sd * w)
        sc.append(f1_score(ytr[b], p, average='macro'))
    return float(np.mean(sc))

def run_ga(Xtr, ytr, gtr, blocks, wmode, ga=None, seed=42, log=print):
    """GA seleksi fitur. HANYA menerima data train. Fitness = macro-F1 leave-one-session-out - LAMBDA*n/D."""
    from deap import base, creator, tools, algorithms
    ga = {**GA_PARAMS, **(ga or {})}; random.seed(seed); np.random.seed(seed)
    D = Xtr.shape[1]; folds = list(LeaveOneGroupOut().split(Xtr, ytr, gtr)); cache = {}
    def cvf(m):
        key = np.packbits(m).tobytes()
        if key not in cache: cache[key] = cv_f1(Xtr, ytr, folds, np.flatnonzero(m), blocks, wmode, ga['K_FIT'])
        return cache[key]
    def ev(ind):
        m = np.array(ind, dtype=bool); n = int(m.sum())
        return (0.0,) if n < ga['MIN_FEATS'] else (cvf(m) - ga['LAMBDA'] * n / D,)
    if not hasattr(creator, 'FitMaxHY'):
        creator.create('FitMaxHY', base.Fitness, weights=(1.0,)); creator.create('IndHY', list, fitness=creator.FitMaxHY)
    tb = base.Toolbox(); tb.register('attr', lambda: int(random.random() < ga['INIT_P']))
    tb.register('individual', tools.initRepeat, creator.IndHY, tb.attr, D); tb.register('population', tools.initRepeat, list, tb.individual)
    tb.register('mate', tools.cxUniform, indpb=ga['CX_INDPB']); tb.register('mutate', tools.mutFlipBit, indpb=max(0.01, 1.0 / D))
    tb.register('select', tools.selTournament, tournsize=ga['TOURN'])
    cv_all = cvf(np.ones(D, bool)); t0 = time.perf_counter(); pop = tb.population(n=ga['POP'])
    for i in pop: i.fitness.values = ev(i)
    hist, best = [], [None, None]
    def rec(g):
        fits = np.array([i.fitness.values[0] for i in pop]); b = tools.selBest(pop, 1)[0]; bm = np.array(b, dtype=bool)
        if best[0] is None or b.fitness.values[0] > best[0]: best[0], best[1] = b.fitness.values[0], bm.copy()
        hist.append(dict(generation=g, fitness_max=fits.max(), fitness_mean=fits.mean(), best_n_features=int(bm.sum()),
                         best_cv_macro_f1=cvf(bm) if bm.sum() >= ga['MIN_FEATS'] else 0.0))
        if g % 10 == 0 or g == ga['NGEN']: log(f"  gen {g:>2} | fitness {fits.max():.4f} | fitur {int(bm.sum())}/{D}")
    rec(0)
    for g in range(1, ga['NGEN'] + 1):
        elite = [copy.deepcopy(i) for i in tools.selBest(pop, ga['ELITE'])]
        off = algorithms.varAnd(tb.select(pop, len(pop) - ga['ELITE']), tb, ga['CXPB'], ga['MUTPB'])
        for i in off:
            if not i.fitness.valid: i.fitness.values = ev(i)
        pop = elite + off; rec(g)
    mask = best[1]
    return dict(mask=mask, hist=pd.DataFrame(hist), t_ga=time.perf_counter() - t0, cv_all=cv_all, cv_best=cvf(mask),
                best_fit=float(best[0]), ga=ga, seed=seed, wmode=wmode)

def grid_val(Xtr, ytr, Xva, yva, cols, blocks, wmode):
    """Pilih K/metrik/bobot KNN dengan macro-F1 VALIDATION."""
    Xm = Xtr[:, cols]; mu, sd = zparams(Xm); w = _w(blocks, cols, wmode); A = (Xm - mu) / sd * w; Bv = (Xva[:, cols] - mu) / sd * w; rows = []
    for k, met, wt in itertools.product(GRID_K, GRID_METRIC, GRID_W):
        knn = KNeighborsClassifier(n_neighbors=k, metric=met, weights=wt).fit(A, ytr); p = knn.predict(Bv)
        rows.append(dict(K=k, metric=met, weights=wt, train_acc=accuracy_score(ytr, knn.predict(A)), val_acc=accuracy_score(yva, p),
                         val_f1_macro=f1_score(yva, p, average='macro'),
                         val_recall_HELMET=recall_score(yva, p, labels=[0], average=None, zero_division=0)[0],
                         val_recall_NO_HELMET=recall_score(yva, p, labels=[1], average=None, zero_division=0)[0],
                         val_NO_to_HELMET=int(((yva == 1) & (p == 0)).sum())))
    return pd.DataFrame(rows).sort_values(['val_f1_macro', 'val_acc', 'K'], ascending=[False, False, True]).reset_index(drop=True)

def grid_cv(Xtr, ytr, gtr, cols, blocks, wmode):
    """Pilih KNN dengan CV leave-one-session-out pada train (dipakai evaluasi lintas orang)."""
    Xm = Xtr[:, cols]; w = _w(blocks, cols, wmode); fs = []
    for a, b in LeaveOneGroupOut().split(Xm, ytr, gtr):
        mu, sd = zparams(Xm[a]); fs.append(((Xm[a] - mu) / sd * w, ytr[a], (Xm[b] - mu) / sd * w, ytr[b]))
    rows = []
    for k, met, wt in itertools.product(GRID_K, GRID_METRIC, GRID_W):
        sc = [f1_score(yb, KNeighborsClassifier(n_neighbors=min(k, len(ya)), metric=met, weights=wt).fit(A, ya).predict(Bv), average='macro') for A, ya, Bv, yb in fs]
        rows.append(dict(K=k, metric=met, weights=wt, cv_f1_macro=float(np.mean(sc))))
    return pd.DataFrame(rows).sort_values(['cv_f1_macro', 'K'], ascending=[False, True]).reset_index(drop=True)

def build_model(Xtr, ytr, cols, blocks, wmode, params):
    cols = np.asarray(cols); Xm = Xtr[:, cols]; mu, sd = zparams(Xm); w = _w(blocks, cols, wmode); t = time.perf_counter()
    knn = KNeighborsClassifier(n_neighbors=int(params['K']), metric=params['metric'], weights=params['weights']).fit((Xm - mu) / sd * w, ytr)
    return dict(knn=knn, mu=mu, sd=sd, w=w, cols=cols, ytr=np.asarray(ytr), wmode=wmode, t_fit=time.perf_counter() - t,
                params=dict(K=int(params['K']), metric=params['metric'], weights=params['weights']))

def predict_model(m, X):
    t = time.perf_counter(); Xs = (np.asarray(X, np.float32)[:, m['cols']] - m['mu']) / m['sd'] * m['w']
    pred = m['knn'].predict(Xs); dist, idx = m['knn'].kneighbors(Xs); vote = (m['ytr'][idx] == pred[:, None]).mean(1)
    return pred, vote, dist.mean(1), (time.perf_counter() - t) * 1000 / max(len(Xs), 1)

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

def boot_ci(yt, yp, n=1000, seed=42):
    r = np.random.RandomState(seed); yt, yp = np.asarray(yt), np.asarray(yp); a, f = [], []
    for _ in range(n):
        i = r.randint(0, len(yt), len(yt)); a.append((yt[i] == yp[i]).mean()); f.append(f1_score(yt[i], yp[i], average='macro', zero_division=0))
    return np.percentile(a, [2.5, 97.5]), np.percentile(f, [2.5, 97.5])

def load_sets(F31):
    z = np.load(F31 / 'hybrid_matrices.npz'); cfg = json.load(open(F31 / 'feature_config.json')); sets = {}
    for name, c in cfg.items():
        X = z['X_' + c['roi'] + '_hyb']; bl = z['blocks_' + c['roi'] + '_hyb']
        if c['feat'] == 'vis': X, bl = X[:, :c['n_vis']], bl[:c['n_vis']]
        s = dict(c); s.update(X=X, blocks=bl); sets[name] = s
    return sets
