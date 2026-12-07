"""
pose.py - Videodan vucut eklem noktalarini (landmark) cikarma ve temizleme.

Kullanilan model: MediaPipe Pose Landmarker (33 nokta).
- Birincil yol: MediaPipe Tasks API (pose_landmarker_full.task modeli).
- Yedek yol: eski MediaPipe "solutions" API (paket icinde model gelir), Tasks
  modeli bulunamazsa otomatik kullanilir.

Cikti (dict):
    xy        : (T, 33, 2) piksel koordinatlari (temizlenmis, yumusatilmis)
    vis       : (T, 33)    ham guven (visibility) degerleri
    low_conf  : (T, 33)    True ise bu noktanin o karede guveni dusuktu
    mask      : (T, h, w)  kisi segmentasyon maskesi (uint8, 1/4 cozunurluk) veya None
    fps, width, height, n_frames
"""

import os
import hashlib
import numpy as np
import cv2

# 33 noktalik MediaPipe iskeletinde kullandigimiz noktalar
NOSE = 0
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28

# Sol-sag eslesmeleri (ayna cevirme icin)
LEFT_RIGHT_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14),
                    (15, 16), (17, 18), (19, 20), (21, 22), (23, 24), (25, 26),
                    (27, 28), (29, 30), (31, 32)]

MASK_DOWNSCALE = 4          # maskeyi 1/4 cozunurlukte sakla (bellek icin)


def _cache_path(video_path, cache_dir, tag):
    st = os.stat(video_path)
    key = f"{os.path.abspath(video_path)}|{st.st_size}|{st.st_mtime}|{tag}"
    h = hashlib.md5(key.encode()).hexdigest()[:10]
    name = os.path.splitext(os.path.basename(video_path))[0]
    return os.path.join(cache_dir, f"{name}_{h}.npz")


class _TasksBackend:
    """MediaPipe Tasks API (Colab'de varsayilan)."""

    def __init__(self, model_path):
        from mediapipe.tasks.python import vision, BaseOptions
        # Modeli yol yerine icerik olarak ver: Windows'ta Turkce karakterli
        # yollarda (or. "Masaüstü") MediaPipe dosyayi acamiyor.
        with open(model_path, "rb") as f:
            model_bytes = f.read()
        opts = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=model_bytes),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_segmentation_masks=True,
        )
        self.lm = vision.PoseLandmarker.create_from_options(opts)

    def process(self, rgb, timestamp_ms):
        import mediapipe as mp
        res = self.lm.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms)
        if not res.pose_landmarks:
            return None, None, None
        pts = res.pose_landmarks[0]
        xy = np.array([[p.x, p.y] for p in pts], dtype=np.float32)
        vis = np.array([p.visibility if p.visibility is not None else 1.0
                        for p in pts], dtype=np.float32)
        mask = None
        if res.segmentation_masks:
            mask = res.segmentation_masks[0].numpy_view().squeeze()
        return xy, vis, mask

    def close(self):
        self.lm.close()


class _SolutionsBackend:
    """Eski MediaPipe solutions API (yedek)."""

    def __init__(self):
        import mediapipe as mp
        self.pose = mp.solutions.pose.Pose(
            static_image_mode=False, model_complexity=1,
            enable_segmentation=True, min_detection_confidence=0.5,
            min_tracking_confidence=0.5)

    def process(self, rgb, timestamp_ms):
        res = self.pose.process(rgb)
        if res.pose_landmarks is None:
            return None, None, None
        pts = res.pose_landmarks.landmark
        xy = np.array([[p.x, p.y] for p in pts], dtype=np.float32)
        vis = np.array([p.visibility for p in pts], dtype=np.float32)
        mask = res.segmentation_mask
        return xy, vis, mask

    def close(self):
        self.pose.close()


def _make_backend(model_path):
    if model_path and os.path.exists(model_path):
        try:
            return _TasksBackend(model_path), "tasks"
        except Exception as e:  # model okunamadiysa yedege gec
            print(f"[pose] Tasks API acilamadi ({e}); yedek API deneniyor.")
    import mediapipe as mp
    if hasattr(mp, "solutions"):
        return _SolutionsBackend(), "solutions"
    raise RuntimeError(
        "Poz modeli bulunamadi. 'pose_landmarker_full.task' dosyasini indirip "
        "--model ile yolunu verin (README'ye bakin).")


def _interpolate_nans(arr):
    """(T, ...) dizisinde zaman boyunca NaN'leri dogrusal interpolasyonla doldur."""
    T = arr.shape[0]
    flat = arr.reshape(T, -1)
    t = np.arange(T)
    for k in range(flat.shape[1]):
        col = flat[:, k]
        good = ~np.isnan(col)
        if good.sum() == 0:
            col[:] = 0.0
        elif good.sum() < T:
            col[~good] = np.interp(t[~good], t[good], col[good])
    return flat.reshape(arr.shape)


def _smooth(arr, window):
    """Zaman ekseninde hareketli ortalama (kenarlar korunur)."""
    if window <= 1:
        return arr
    pad = window // 2
    padded = np.pad(arr, [(pad, pad)] + [(0, 0)] * (arr.ndim - 1), mode="edge")
    kernel = np.ones(window) / window
    out = np.apply_along_axis(lambda c: np.convolve(c, kernel, mode="valid"),
                              0, padded)
    return out[:arr.shape[0]]


def extract_pose(video_path, model_path=None, cache_dir="cache",
                 vis_threshold=0.5, smooth_window=5, verbose=True):
    """Videodaki her kare icin 33 eklem noktasini cikarir, temizler ve dondurur."""
    os.makedirs(cache_dir, exist_ok=True)
    tag = f"v{vis_threshold}_s{smooth_window}"
    cpath = _cache_path(video_path, cache_dir, tag)
    if os.path.exists(cpath):
        if verbose:
            print(f"[pose] Onbellekten yuklendi: {cpath}")
        d = np.load(cpath, allow_pickle=False)
        out = {k: d[k] for k in d.files}
        out["mask"] = out["mask"] if out["mask"].size > 1 else None
        for k in ("fps",):
            out[k] = float(out[k])
        for k in ("width", "height", "n_frames"):
            out[k] = int(out[k])
        return out

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Video acilamadi: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    backend, name = _make_backend(model_path)
    if verbose:
        print(f"[pose] {os.path.basename(video_path)}: {W}x{H} @ {fps:.2f} fps, "
              f"model={name}")

    xy_list, vis_list, mask_list = [], [], []
    mw, mh = W // MASK_DOWNSCALE, H // MASK_DOWNSCALE
    # MediaPipe bazi goruntu boyutlarinda (or. genislik 478) cokebiliyor.
    # Modele verilen kareyi 16'nin katlarina yuvarlanmis boyuta getir;
    # noktalar normalize (0-1) geldigi icin orijinal boyuta dogru donusur.
    pw, ph = max(16, W // 16 * 16), max(16, H // 16 * 16)
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if (pw, ph) != (frame.shape[1], frame.shape[0]):
            frame = cv2.resize(frame, (pw, ph), interpolation=cv2.INTER_AREA)
        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        xy, vis, mask = backend.process(rgb, int(round(i * 1000.0 / fps)))
        if xy is None:
            xy_list.append(np.full((33, 2), np.nan, np.float32))
            vis_list.append(np.zeros(33, np.float32))
            mask_list.append(np.zeros((mh, mw), np.uint8))
        else:
            xy_list.append(xy * np.array([W, H], np.float32))
            vis_list.append(vis)
            if mask is not None:
                m = cv2.resize(mask.astype(np.float32), (mw, mh))
                mask_list.append((np.clip(m, 0, 1) * 255).astype(np.uint8))
            else:
                mask_list.append(np.zeros((mh, mw), np.uint8))
        i += 1
        if verbose and i % 300 == 0:
            print(f"[pose]   {i} kare islendi")
    cap.release()
    backend.close()

    if i == 0:
        raise RuntimeError(f"Videodan kare okunamadi: {video_path}")

    xy = np.stack(xy_list)            # (T,33,2)
    vis = np.stack(vis_list)          # (T,33)
    mask = np.stack(mask_list)        # (T,mh,mw)

    # Dusuk guvenli noktalari at, zaman icinde interpolasyonla doldur, yumusat
    low_conf = (vis < vis_threshold) | np.isnan(xy[..., 0])
    xy_clean = xy.copy()
    xy_clean[low_conf] = np.nan
    xy_clean = _interpolate_nans(xy_clean)
    xy_clean = _smooth(xy_clean, smooth_window).astype(np.float32)

    n_missing = int(np.isnan(xy[:, 0, 0]).sum())
    if verbose:
        print(f"[pose]   toplam {i} kare, kisi bulunamayan kare: {n_missing}, "
              f"dusuk guvenli nokta orani: {low_conf.mean():.1%}")

    out = dict(xy=xy_clean, vis=vis, low_conf=low_conf, mask=mask,
               fps=float(fps), width=W, height=H, n_frames=int(i))
    np.savez_compressed(cpath, **out)
    return out


def mirror_pose(xy, low_conf, width):
    """Pozu yatayda aynala: x koordinatini cevir, sol-sag noktalari yer degistir."""
    m = xy.copy()
    m[..., 0] = width - m[..., 0]
    lc = low_conf.copy()
    for a, b in LEFT_RIGHT_PAIRS:
        m[:, [a, b]] = m[:, [b, a]]
        lc[:, [a, b]] = lc[:, [b, a]]
    return m, lc