"""
align.py - Uzamsal (geometrik) ve zamansal hizalama.

Uzamsal hizalama
    Her iskelet kalca ortasina (pelvis) gore ortalanir ve govde uzunluguna
    (omuz ortasi - kalca ortasi mesafesi) gore olceklenir. Referans iskelet,
    tum vucuda TEK bir donusum (oteleme + olcek) uygulanarak kullanicinin
    goruntu koordinatlarina tasinir. Uzuvlar tek tek kaydirilmaz; boylece
    gercek hareket farklari gizlenmez. Kameralar ayni acidan cektigi icin
    dondurme uygulanmaz.

Zamansal hizalama
    Her kare icin ozellik vektoru: normalize edilmis 12 eklem koordinati
    (omuz, dirsek, bilek, kalca, diz, ayak bilegi) + 8 eklem acisi.
    Iki ozellik dizisi EGIM SINIRLI DTW ile eslestirilir: izin verilen
    adimlar (1,1), (2,1), (1,2) -> yerel hiz orani 0.5x - 2x arasinda.
    Sinirsiz DTW, kullanicinin hic yapmadigi bir hareketi referansta tek bir
    kareye "sikistirip" atlayabilir ve boylece farki gizler; egim siniri
    bunu engeller. Videolarin uzunluk orani bu sinirlarin disindaysa
    tslearn.metrics.dtw_path (Sakoe-Chiba bandi) yedek olarak kullanilir.
"""

import numpy as np
from scipy.spatial.distance import cdist
from tslearn.metrics import dtw_path

try:
    from numba import njit
except ImportError:          # numba yoksa (yavas ama calisir)
    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f

from pose import (L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST,
                  L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE)

BODY_POINTS = [L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST,
               L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE]

# (a, b, c): b noktasindaki aci
ANGLE_TRIPLETS = {
    "sol_dirsek": (L_SHOULDER, L_ELBOW, L_WRIST),
    "sag_dirsek": (R_SHOULDER, R_ELBOW, R_WRIST),
    "sol_omuz": (L_HIP, L_SHOULDER, L_ELBOW),
    "sag_omuz": (R_HIP, R_SHOULDER, R_ELBOW),
    "sol_kalca": (L_SHOULDER, L_HIP, L_KNEE),
    "sag_kalca": (R_SHOULDER, R_HIP, R_KNEE),
    "sol_diz": (L_HIP, L_KNEE, L_ANKLE),
    "sag_diz": (R_HIP, R_KNEE, R_ANKLE),
}

# Fark gosterimi icin kemikler (uzuv parcalari)
BONES = {
    "sol_ust_kol": (L_SHOULDER, L_ELBOW), "sol_on_kol": (L_ELBOW, L_WRIST),
    "sag_ust_kol": (R_SHOULDER, R_ELBOW), "sag_on_kol": (R_ELBOW, R_WRIST),
    "sol_uyluk": (L_HIP, L_KNEE), "sol_baldir": (L_KNEE, L_ANKLE),
    "sag_uyluk": (R_HIP, R_KNEE), "sag_baldir": (R_KNEE, R_ANKLE),
    "govde_sol": (L_SHOULDER, L_HIP), "govde_sag": (R_SHOULDER, R_HIP),
}


# ----------------------------------------------------------------- uzamsal
def pelvis_center(xy):
    """(T,33,2) -> (T,2) kalca ortasi."""
    return (xy[:, L_HIP] + xy[:, R_HIP]) / 2.0


def torso_length(xy):
    """(T,33,2) -> (T,) omuz ortasi ile kalca ortasi arasi mesafe."""
    sh = (xy[:, L_SHOULDER] + xy[:, R_SHOULDER]) / 2.0
    return np.linalg.norm(sh - pelvis_center(xy), axis=1)


def body_scale(xy):
    """Video boyunca tek olcek: govde uzunlugunun ortancasi (gurultuye dayanikli)."""
    return float(np.median(torso_length(xy)))


def normalize(xy, scale=None):
    """Pelvis merkezli, govde uzunluguna bolunmus koordinatlar."""
    s = body_scale(xy) if scale is None else scale
    return (xy - pelvis_center(xy)[:, None, :]) / max(s, 1e-6)


def transfer_pose(ref_xy_frame, ref_scale, user_center, user_scale):
    """Tek bir referans karesini kullanicinin koordinat sistemine tasir.

    Tum vucuda ayni oteleme + olcek uygulanir:
        p' = (p - c_ref) * (s_user / s_ref) + c_user
    """
    c_ref = (ref_xy_frame[L_HIP] + ref_xy_frame[R_HIP]) / 2.0
    k = user_scale / max(ref_scale, 1e-6)
    return (ref_xy_frame - c_ref) * k + user_center, k, c_ref


# ---------------------------------------------------------------- ozellikler
def joint_angles(xy):
    """(T,33,2) -> (T,8) derece cinsinden eklem acilari."""
    out = []
    for a, b, c in ANGLE_TRIPLETS.values():
        v1 = xy[:, a] - xy[:, b]
        v2 = xy[:, c] - xy[:, b]
        cos = np.sum(v1 * v2, axis=1) / (
            np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-6)
        out.append(np.degrees(np.arccos(np.clip(cos, -1, 1))))
    return np.stack(out, axis=1)


def features(xy):
    """DTW icin kare basina ozellik vektoru (T, 24 + 8)."""
    n = normalize(xy)[:, BODY_POINTS, :].reshape(len(xy), -1)   # (T,24)
    ang = joint_angles(xy) / 90.0                               # ~[0,2]
    return np.concatenate([n, ang], axis=1).astype(np.float64)


# ------------------------------------------------------------------- DTW
@njit(cache=True)
def _slope_dtw(d):
    """Simetrik egim sinirli DTW (adimlar: (1,1), (2,1), (1,2)).

    D(i,j) = min( D(i-1,j-1) + 2 d(i,j),
                  D(i-2,j-1) + 2 d(i-1,j) + d(i,j),
                  D(i-1,j-2) + 2 d(i,j-1) + d(i,j) )
    Donus: toplam maliyet matrisi ve geri izleme icin adim tipi.
    """
    n, m = d.shape
    INF = 1e18
    D = np.full((n, m), INF)
    step = np.zeros((n, m), dtype=np.int8)
    D[0, 0] = 2 * d[0, 0]
    for i in range(n):
        for j in range(m):
            if i == 0 and j == 0:
                continue
            best = INF
            s = 0
            if i >= 1 and j >= 1 and D[i - 1, j - 1] < INF:
                c = D[i - 1, j - 1] + 2 * d[i, j]
                if c < best:
                    best, s = c, 1
            if i >= 2 and j >= 1 and D[i - 2, j - 1] < INF:
                c = D[i - 2, j - 1] + 2 * d[i - 1, j] + d[i, j]
                if c < best:
                    best, s = c, 2
            if i >= 1 and j >= 2 and D[i - 1, j - 2] < INF:
                c = D[i - 1, j - 2] + 2 * d[i, j - 1] + d[i, j]
                if c < best:
                    best, s = c, 3
            D[i, j] = best
            step[i, j] = s
    return D, step


def _backtrack(step, n, m):
    i, j = n - 1, m - 1
    path = [(i, j)]
    while i > 0 or j > 0:
        s = step[i, j]
        if s == 1:
            i, j = i - 1, j - 1
        elif s == 2:
            path.append((i - 1, j))          # ara kare (referans 2 ilerledi)
            i, j = i - 2, j - 1
        elif s == 3:
            path.append((i, j - 1))          # ara kare (kullanici 2 ilerledi)
            i, j = i - 1, j - 2
        else:
            break
        path.append((i, j))
    return path[::-1]


def temporal_align(ref_xy, user_xy, band_ratio=0.25):
    """DTW ile kullanici karelerini referans karelerine eslestirir.

    Donen:
        path      : [(ref_i, user_j), ...] DTW yolu
        user2ref  : (T_user,) her kullanici karesi icin secilen referans karesi
        cost      : DTW maliyeti (adim basina normalize)
    """
    fr, fu = features(ref_xy), features(user_xy)
    n, m = len(fr), len(fu)
    ratio = max(n, m) / max(1, min(n, m))
    path = None
    if ratio < 1.9:                                  # egim sinirli DTW mumkun
        d = cdist(fr, fu).astype(np.float64)
        D, step = _slope_dtw(d)
        if D[n - 1, m - 1] < 1e17:
            path = _backtrack(step, n, m)
            cost = float(D[n - 1, m - 1]) / (2.0 * len(path))
    if path is None:                                 # yedek: tslearn
        radius = int(max(abs(n - m) + 0.1 * max(n, m), band_ratio * max(n, m)))
        path, cost = dtw_path(fr, fu, global_constraint="sakoe_chiba",
                              sakoe_chiba_radius=radius)
        cost = cost / len(path)
    buckets = [[] for _ in range(m)]
    for i, j in path:
        buckets[j].append(i)
    user2ref = np.array([int(np.median(b)) for b in buckets], dtype=int)
    user2ref = np.maximum.accumulate(user2ref)       # zaman hep ileri aksin
    return path, user2ref, cost


def naive_align(n_ref, n_user):
    """Hizalamasiz karsilastirma: ayni kare numarasi (referans bitince son kare)."""
    return np.minimum(np.arange(n_user), n_ref - 1)


# ------------------------------------------------------------ fark olcumu
def bone_differences(ref_pts, user_pts):
    """Tek kare icin her kemigin yon farki (derece). ref_pts hizalanmis olmali."""
    diffs = {}
    for name, (a, b) in BONES.items():
        v1 = ref_pts[b] - ref_pts[a]
        v2 = user_pts[b] - user_pts[a]
        cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
        diffs[name] = float(np.degrees(np.arccos(np.clip(cos, -1, 1))))
    return diffs


def match_score(diffs, valid=None, max_diff=60.0):
    """Kemik farklarindan 0-100 arasi uyum skoru."""
    vals = [d for k, d in diffs.items() if valid is None or valid.get(k, True)]
    if not vals:
        return float("nan")
    return float(np.mean(np.clip(1.0 - np.array(vals) / max_diff, 0, 1)) * 100)