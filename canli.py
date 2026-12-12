"""
canli.py - Canli (gercek zamanli) karsilastirma modu.

Tam ekran bir pencere acar:
  * Buyuk alanda kullanicinin kamera goruntusu (ayna gibi), ustunde
    referans iskeleti (beyaz) ve kullanicinin renkli iskeleti
    (yesil / sari / kirmizi)
  * Sag panelde referans video, anlik uyum yuzdesi, ilerleme cubugu

Akis:
  1) Hazirlik ekrani (kamera onizlemesi), SPACE ile baslar
  2) 3-2-1 geri sayim
  3) Referans video kendi hizinda oynar, kullanici hareketleri yapar
  4) Bitince kullanici kaydi kaydedilir ve main.py ile TAM analiz
     (egim sinirli DTW + uzamsal hizalama) arka planda calistirilir

Canlida zaman eslestirme:
  DTW hareketin tamamini gerektirdigi icin canlida kullanilamaz. Bunun yerine
  her kullanici karesi, referansin "su anki" anina yakin bir pencere icindeki
  (varsayilan: 1.5 sn geri, 0.5 sn ileri) EN BENZER kareyle eslestirilir.
  Boylece kullanici egitmenden biraz geride kalsa da haksiz yere hatali
  sayilmaz. (Online DTW'nin sadelestirilmis bir hali.)

Kullanim:
    python canli.py --ref videos/durus_referans_1dk.mp4
    python canli.py --ref videos/durus_referans_1dk.mp4 --cam 1      (baska kamera)
    python canli.py --ref ref.mp4 --cam test.mp4 --no-window         (test: video dosyasi kamera gibi)

Tuslar: SPACE baslat, ESC / Q cikis.
"""

import argparse
import os
import subprocess
import sys
import time

import cv2
import numpy as np

import align
import render
from pose import extract_pose

HERE = os.path.dirname(os.path.abspath(__file__))
WIN = "Hareket Hizalama - Canli Mod"
CANVAS_W, CANVAS_H = 1600, 900
MAIN_W = 1180                       # kamera alani genisligi
PANEL_X = MAIN_W                    # sag panel baslangici
ACCENT = (140, 70, 20)              # lacivert (BGR)


# ------------------------------------------------------------------ yazi
class Text:
    """Turkce karakterli yazi icin PIL; yoksa OpenCV (ASCII) kullanilir."""

    def __init__(self):
        self.ok = False
        try:
            from PIL import ImageFont  # noqa
            self.ImageFont = ImageFont
            cands = [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf",
                     "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                     "/usr/share/fonts/dejavu/DejaVuSans.ttf",
                     "/System/Library/Fonts/Supplemental/Arial.ttf"]
            bold = [r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf",
                    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                    "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf"]
            self.reg = next((p for p in cands if os.path.exists(p)), None)
            self.bold = next((p for p in bold if os.path.exists(p)), self.reg)
            self.ok = self.reg is not None
            self.cache = {}
        except Exception:
            pass

    def _font(self, size, bold):
        key = (size, bold)
        if key not in self.cache:
            self.cache[key] = self.ImageFont.truetype(self.bold if bold else self.reg, size)
        return self.cache[key]

    def draw(self, img, items):
        """items: [(text, (x, y), size, (B,G,R), bold, anchor)] - tek seferde cizer."""
        if not items:
            return img
        if not self.ok:
            for t, (x, y), size, col, bold, anchor in items:
                t = t.encode("ascii", "replace").decode()
                sc = size / 32.0
                (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, sc, 2 if bold else 1)
                if anchor == "mm":
                    x, y = x - tw // 2, y + th // 2
                else:
                    y = y + th
                cv2.putText(img, t, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, sc, col,
                            2 if bold else 1, cv2.LINE_AA)
            return img
        from PIL import Image, ImageDraw
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(pil)
        for t, (x, y), size, col, bold, anchor in items:
            d.text((x, y), t, font=self._font(size, bold), fill=(col[2], col[1], col[0]),
                   anchor=anchor)
        img[:] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
        return img


# ------------------------------------------------------------- poz modeli
class LivePose:
    """Kamera kareleri icin hafif poz tespiti (segmentasyon maskesi yok)."""

    def __init__(self, model_path):
        self.kind = None
        if model_path and os.path.exists(model_path):
            try:
                from mediapipe.tasks.python import vision, BaseOptions
                with open(model_path, "rb") as f:
                    buf = f.read()
                opts = vision.PoseLandmarkerOptions(
                    base_options=BaseOptions(model_asset_buffer=buf),
                    running_mode=vision.RunningMode.VIDEO, num_poses=1,
                    min_pose_detection_confidence=0.5,
                    min_pose_presence_confidence=0.5,
                    min_tracking_confidence=0.5)
                self.lm = vision.PoseLandmarker.create_from_options(opts)
                self.kind = "tasks"
            except Exception as e:
                print(f"[canli] Tasks API acilamadi ({e}); yedek API deneniyor.")
        if self.kind is None:
            import mediapipe as mp
            if not hasattr(mp, "solutions"):
                raise RuntimeError("Poz modeli bulunamadi (models/pose_landmarker_full.task).")
            self.pose = mp.solutions.pose.Pose(model_complexity=1,
                                               min_detection_confidence=0.5,
                                               min_tracking_confidence=0.5)
            self.kind = "solutions"
        self.last_ts = -1

    def __call__(self, bgr, ts_ms):
        """Normalize (0-1) xy (33,2) ve visibility (33,) dondurur; kisi yoksa None."""
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if self.kind == "tasks":
            import mediapipe as mp
            ts_ms = max(int(ts_ms), self.last_ts + 1)
            self.last_ts = ts_ms
            res = self.lm.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms)
            if not res.pose_landmarks:
                return None, None
            pts = res.pose_landmarks[0]
            xy = np.array([[p.x, p.y] for p in pts], np.float32)
            vis = np.array([p.visibility if p.visibility is not None else 1.0
                            for p in pts], np.float32)
            return xy, vis
        res = self.pose.process(rgb)
        if res.pose_landmarks is None:
            return None, None
        pts = res.pose_landmarks.landmark
        return (np.array([[p.x, p.y] for p in pts], np.float32),
                np.array([p.visibility for p in pts], np.float32))


# ------------------------------------------------------------ yardimcilar
def frame_features(xy, scale):
    """Tek kare icin ozellik: align.features ile ayni yapi, verilen olcekle."""
    c = (xy[align.L_HIP] + xy[align.R_HIP]) / 2.0
    n = ((xy - c) / max(scale, 1e-6))[align.BODY_POINTS].reshape(-1)
    ang = align.joint_angles(xy[None])[0] / 90.0
    return np.concatenate([n, ang])


def fit_into(img, w, h):
    """Goruntuyu oranini koruyarak w x h alana sigdir (kenarlar koyu)."""
    ih, iw = img.shape[:2]
    k = min(w / iw, h / ih)
    nw, nh = int(iw * k), int(ih * k)
    out = np.full((h, w, 3), 18, np.uint8)
    x0, y0 = (w - nw) // 2, (h - nh) // 2
    out[y0:y0 + nh, x0:x0 + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return out, k, x0, y0


def score_color(s):
    return render.C_GOOD if s >= 80 else (render.C_MID if s >= 60 else render.C_BAD)


def open_camera(src):
    if isinstance(src, str) and not src.isdigit():
        return cv2.VideoCapture(src), True
    idx = int(src)
    cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(idx)
    if not cap.isOpened():
        cap = cv2.VideoCapture(idx)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap, False


# --------------------------------------------------------------- arayuz
class Screen:
    def __init__(self, show, record_path, txt):
        self.show = show
        self.txt = txt
        self.writer = None
        self.record_path = record_path
        if show:
            cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
            cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    n = 0

    def push(self, canvas, fps=25):
        self.n += 1
        if self.record_path:
            if self.writer is None:
                self.writer = cv2.VideoWriter(self.record_path, cv2.VideoWriter_fourcc(*"mp4v"),
                                              fps, (CANVAS_W, CANVAS_H))
            self.writer.write(canvas)
        if self.show:
            cv2.imshow(WIN, canvas)
            return cv2.waitKey(1) & 0xFF
        return -1

    def close(self):
        if self.writer is not None:
            self.writer.release()
        if self.show:
            cv2.destroyAllWindows()


def message_screen(cam_view, title, subtitle, txt):
    canvas = np.full((CANVAS_H, CANVAS_W, 3), 18, np.uint8)
    if cam_view is not None:
        v, _, _, _ = fit_into(cam_view, CANVAS_W, CANVAS_H)
        canvas[:] = cv2.addWeighted(v, 0.45, canvas, 0.55, 0)
    items = [(title, (CANVAS_W // 2, CANVAS_H // 2 - 40), 64, (255, 255, 255), True, "mm")]
    if subtitle:
        items.append((subtitle, (CANVAS_W // 2, CANVAS_H // 2 + 40), 26, (220, 220, 220),
                      False, "mm"))
    return txt.draw(canvas, items)


def draw_side_panel(canvas, ref_frame, ref_pts, score, t, total, matched_lag, person_ok, txt):
    x0 = PANEL_X
    canvas[:, x0:] = (245, 243, 240)
    cv2.line(canvas, (x0, 0), (x0, CANVAS_H), (210, 205, 200), 2)
    pad = 22
    pw = CANVAS_W - x0 - 2 * pad
    items = [("REFERANS", (x0 + pad, 22), 20, ACCENT, True, "la")]
    if ref_frame is not None:
        rf = ref_frame.copy()
        render.draw_reference(rf, ref_pts, thick=2)
        v, _, _, _ = fit_into(rf, pw, int(pw * 0.75))
        canvas[56:56 + v.shape[0], x0 + pad:x0 + pad + pw] = v
        y = 56 + v.shape[0] + 34
    else:
        y = 380
    # skor
    items.append(("ANLIK UYUM", (x0 + pad, y), 20, ACCENT, True, "la"))
    if person_ok and not np.isnan(score):
        items.append((f"%{score:.0f}", (x0 + pad, y + 30), 72, score_color(score), True, "la"))
        bw = int(pw * np.clip(score / 100, 0, 1))
        cv2.rectangle(canvas, (x0 + pad, y + 120), (x0 + pad + pw, y + 136), (220, 215, 210), -1)
        cv2.rectangle(canvas, (x0 + pad, y + 120), (x0 + pad + bw, y + 136), score_color(score), -1)
    else:
        items.append(("—", (x0 + pad, y + 30), 72, (150, 150, 150), True, "la"))
    y += 170
    # sure
    items.append(("SÜRE", (x0 + pad, y), 20, ACCENT, True, "la"))
    items.append((f"{int(t) // 60}:{int(t) % 60:02d} / {int(total) // 60}:{int(total) % 60:02d}",
                  (x0 + pad, y + 28), 30, (40, 40, 40), False, "la"))
    cv2.rectangle(canvas, (x0 + pad, y + 76), (x0 + pad + pw, y + 86), (220, 215, 210), -1)
    cv2.rectangle(canvas, (x0 + pad, y + 76),
                  (x0 + pad + int(pw * np.clip(t / max(total, 1e-6), 0, 1)), y + 86), ACCENT, -1)
    y += 112
    if matched_lag is not None:
        lag_txt = "eğitmenle aynı tempoda" if abs(matched_lag) < 0.25 else \
            (f"eğitmenin {matched_lag:.1f} sn gerisinde" if matched_lag > 0
             else f"eğitmenin {-matched_lag:.1f} sn önünde")
        items.append((lag_txt, (x0 + pad, y), 20, (90, 90, 90), False, "la"))
    y += 44
    # renk aciklamasi
    for col, label in [((235, 235, 235), "Referans iskeleti"), (render.C_GOOD, "Uyumlu"),
                       (render.C_MID, "Az farklı"), (render.C_BAD, "Belirgin fark")]:
        cv2.line(canvas, (x0 + pad, y + 11), (x0 + pad + 34, y + 11), col, 6)
        if col == (235, 235, 235):
            cv2.line(canvas, (x0 + pad, y + 11), (x0 + pad + 34, y + 11), (120, 120, 120), 1)
        items.append((label, (x0 + pad + 46, y), 19, (60, 60, 60), False, "la"))
        y += 30
    items.append(("ESC: çıkış", (x0 + pad, CANVAS_H - 40), 17, (130, 130, 130), False, "la"))
    if not person_ok:
        items.append(("Kişi algılanamadı — kameranın karşısına geç",
                      (MAIN_W // 2, CANVAS_H - 50), 28, (60, 60, 235), True, "mm"))
    return items


# ------------------------------------------------------------------ main
def parse_args():
    p = argparse.ArgumentParser(description="Canli karsilastirma modu")
    p.add_argument("--ref", default=os.path.join("videos", "durus_referans_1dk.mp4"))
    p.add_argument("--cam", default="0", help="Kamera numarasi (0,1,...) ya da test icin video dosyasi")
    p.add_argument("--model", default=os.path.join("models", "pose_landmarker_full.task"))
    p.add_argument("--back", type=float, default=1.5, help="Eslestirme penceresi: geriye (sn)")
    p.add_argument("--ahead", type=float, default=0.5, help="Eslestirme penceresi: ileriye (sn)")
    p.add_argument("--no-mirror", action="store_true",
                   help="Kamerayi aynalama (kullanici egitmenle ayni tarafi kullaniyorsa)")
    p.add_argument("--no-window", action="store_true", help="Pencere acma (test icin)")
    p.add_argument("--no-analysis", action="store_true", help="Sonda tam analizi calistirma")
    p.add_argument("--no-ghost", action="store_true", help="Referansin saydam siluetini cizme")
    p.add_argument("--alpha", type=float, default=0.35, help="Siluet saydamligi")
    p.add_argument("--good-deg", type=float, default=15.0)
    p.add_argument("--bad-deg", type=float, default=30.0)
    p.add_argument("--out", default=os.path.join("output", "canli"))
    p.add_argument("--run-dir", default=None, help="Ciktilarin yazilacagi klasor (arayuz icin)")
    p.add_argument("--no-open", action="store_true", help="Bitince klasoru acma")
    return p.parse_args()


def main():
    a = parse_args()
    os.chdir(HERE)
    txt = Text()
    run_dir = a.run_dir or os.path.join(a.out, time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)

    # --- referansi hazirla (pozlar onbellekten gelir)
    print("[canli] Referans videonun pozlari hazirlaniyor...")
    ref = extract_pose(a.ref, a.model, "cache")
    ref_xy, ref_lc = ref["xy"], ref["low_conf"]
    ref_fps, n_ref = ref["fps"], len(ref["xy"])
    ref_scale = align.body_scale(ref_xy)
    ref_feat = align.features(ref_xy)                    # (T, 32)
    total = n_ref / ref_fps
    ref_mask = ref.get("mask")
    cap_r = cv2.VideoCapture(a.ref)
    ref_W = int(cap_r.get(cv2.CAP_PROP_FRAME_WIDTH)) or ref["width"]
    GH_W = 640                                   # siluet icin kucultulmus referans karesi
    gh_d = GH_W / float(ref_W)
    ghost_buf = {}                               # {referans kare no: kucuk kare}

    # --- kamera ve poz modeli
    cam, is_file = open_camera(a.cam)
    if not cam.isOpened():
        print("[HATA] Kamera acilamadi. Baska bir uygulama kamerayi kullaniyor olabilir "
              "ya da --cam 1 deneyin.")
        return
    lp = LivePose(a.model)
    print(f"[canli] Poz modeli: {lp.kind}")
    scr = Screen(not a.no_window, os.path.join(run_dir, "canli_ekran.mp4"), txt)
    mirror = not a.no_mirror

    def read_cam():
        ok, f = cam.read()
        if not ok:
            return None
        return cv2.flip(f, 1) if (mirror and not is_file) else f

    # --- 1) hazirlik: SPACE beklenir (test modunda atlanir)
    t_ready = time.time()
    while not a.no_window:
        f = read_cam()
        if f is None:
            break
        c = message_screen(f, "Hazır olduğunda SPACE",
                           "Baştan ayağa görünecek şekilde kameranın karşısına geç · ESC: çıkış",
                           txt)
        cv2.imshow(WIN, c)
        k = cv2.waitKey(1) & 0xFF
        if k == 32:
            break
        if k in (27, ord("q")):
            scr.close()
            return
        if time.time() - t_ready > 600:
            break

    # --- 2) geri sayim
    for n in (3, 2, 1):
        t0 = time.time()
        while time.time() - t0 < 1.0:
            f = read_cam()
            c = message_screen(f, str(n), "Referans video başlıyor", txt)
            if scr.push(c) in (27, ord("q")):
                scr.close()
                return
            if a.no_window:
                break

    # --- 3) canli dongu
    rec_path = os.path.join(run_dir, "kullanici_kaydi_tmp.mp4")
    rec = None
    n_rec, rec_t0 = 0, None
    ema_pts, scale_hist, scores, lags = None, [], [], []
    ref_cursor, ref_frame, prev_match = -1, None, 0
    disp_score = float("nan")
    start = time.time()
    test_clock = 0.0                      # test modunda sanal saat (video dosyasi kamera)
    cam_fps = cam.get(cv2.CAP_PROP_FPS) or 30.0
    n_before_loop = scr.n
    print("[canli] Basladi.")

    while True:
        f = read_cam()
        if f is None:
            break
        if a.no_window and is_file:
            t = test_clock
            test_clock += 1.0 / cam_fps
        else:
            t = time.time() - start
        if t >= total:
            break

        # referans: zamana gore ilerle
        i_now = min(int(t * ref_fps), n_ref - 1)
        while ref_cursor < i_now:
            ok_r, fr = cap_r.read()
            if not ok_r:
                break
            ref_frame, ref_cursor = fr, ref_cursor + 1
            if not a.no_ghost:
                ghost_buf[ref_cursor] = cv2.resize(fr, (GH_W, int(fr.shape[0] * gh_d)),
                                                   interpolation=cv2.INTER_AREA)
        if ghost_buf:                            # ~2 sn'den eski kareleri at
            oldest = ref_cursor - int((a.back + 0.75) * ref_fps)
            for kk in [kk for kk in ghost_buf if kk < oldest]:
                del ghost_buf[kk]

        # kullanici kaydi (sonraki tam analiz icin)
        if rec is None:
            rec = cv2.VideoWriter(rec_path, cv2.VideoWriter_fourcc(*"mp4v"), 30,
                                  (f.shape[1], f.shape[0]))
            rec_t0 = t
        rec.write(f)
        n_rec += 1

        # poz tespiti (hiz icin kucultulmus karede)
        H, W = f.shape[:2]
        small = cv2.resize(f, (640, int(640 * H / W) // 16 * 16)) if W > 640 else f
        nxy, vis = lp(small, t * 1000)
        person_ok = nxy is not None and vis[[11, 12, 23, 24]].min() > 0.5

        match_i, lag = None, None
        draw_jobs = None

        if person_ok:
            u = nxy * np.array([W, H], np.float32)
            ema_pts = u if ema_pts is None else 0.55 * u + 0.45 * ema_pts
            u = ema_pts
            scale_hist.append(float(align.torso_length(u[None])[0]))
            scale_hist = scale_hist[-45:]
            u_scale = float(np.median(scale_hist))
            u_center = (u[align.L_HIP] + u[align.R_HIP]) / 2.0

            # kayan pencerede en benzer referans karesi
            lo = max(0, i_now - int(a.back * ref_fps), prev_match - int(0.5 * ref_fps))
            hi = min(n_ref, i_now + int(a.ahead * ref_fps) + 1)
            if hi <= lo:
                lo = max(0, hi - 1)
            fu = frame_features(u, u_scale)
            d = np.linalg.norm(ref_feat[lo:hi] - fu, axis=1)
            d += 0.15 * np.abs(np.arange(lo, hi) - i_now) / ref_fps   # simdiki ana yakini tercih et
            match_i = lo + int(np.argmin(d))
            prev_match = match_i
            lag = (i_now - match_i) / ref_fps
            lags.append(lag)

            r_pts, _, _ = align.transfer_pose(ref_xy[match_i], ref_scale, u_center, u_scale)
            diffs = align.bone_differences(r_pts, u)
            lowc = vis < 0.5
            valid = {n: not (lowc[list(ab)].any() or ref_lc[match_i, list(ab)].any())
                     for n, ab in align.BONES.items()}
            s = align.match_score(diffs, valid)
            if not np.isnan(s):
                scores.append(s)
                disp_score = s if np.isnan(disp_score) else 0.8 * disp_score + 0.2 * s

            # referansin saydam silueti: iskeletle AYNI donusumle kullanicinin ustune
            if not a.no_ghost and ghost_buf:
                gi = match_i if match_i in ghost_buf else min(ghost_buf, key=lambda q: abs(q - match_i))
                c_ref = (ref_xy[match_i][align.L_HIP] + ref_xy[match_i][align.R_HIP]) / 2.0
                kk = u_scale / max(ref_scale, 1e-6)
                M = np.float32([[kk / gh_d, 0, u_center[0] - kk * c_ref[0]],
                                [0, kk / gh_d, u_center[1] - kk * c_ref[1]]])
                msk = ref_mask[gi] if ref_mask is not None and gi < len(ref_mask) else None
                f = render.ghost_overlay(f, ghost_buf[gi], msk, M, a.alpha)
            draw_jobs = (r_pts, u, diffs, valid)

        view, k, ox, oy = fit_into(f, MAIN_W, CANVAS_H)
        canvas = np.full((CANVAS_H, CANVAS_W, 3), 18, np.uint8)
        canvas[:, :MAIN_W] = view
        if draw_jobs is not None:
            # iskeletleri ekran koordinatina cevir ve ciz
            r_pts, u, diffs, valid = draw_jobs
            to_screen = lambda p: p * k + np.array([ox, oy], np.float32)
            main = canvas[:, :MAIN_W]
            render.draw_reference(main, to_screen(r_pts), thick=3)
            render.draw_user(main, to_screen(u), diffs, valid, a.good_deg, a.bad_deg, thick=6)

        # panelde akan referans video ve o anki karenin iskeleti
        items = draw_side_panel(canvas, ref_frame, ref_xy[max(ref_cursor, 0)],
                                disp_score, t, total, lag, person_ok, txt)
        txt.draw(canvas, items)
        key = scr.push(canvas)
        if key in (27, ord("q")):
            print("[canli] Kullanici cikti.")
            break

    t_end = t
    loop_wall = time.time() - start
    loop_frames = max(scr.n - n_before_loop, 1)
    cam.release()
    cap_r.release()
    if rec is not None:
        rec.release()

    live_avg = float(np.mean(scores)) if scores else float("nan")
    print(f"[canli] Canli ortalama uyum: {live_avg:.1f} %")

    # kaydi gercek hizina gore duzelt (dongu hizi kameradan yavas olabilir)
    user_video = os.path.join(run_dir, "kullanici_kaydi.mp4")
    dur = max(t_end - (rec_t0 or 0), 1e-3)
    real_fps = n_rec / dur
    from main import find_ffmpeg
    ff = find_ffmpeg()
    if ff and n_rec > 0:
        subprocess.run([ff, "-y", "-loglevel", "error", "-i", rec_path, "-vf",
                        f"setpts=PTS*{30.0 / real_fps:.5f}", "-r", "30", "-an",
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
                        "-pix_fmt", "yuv420p", user_video], check=False)
        if os.path.exists(user_video):
            os.remove(rec_path)
    if not os.path.exists(user_video) and os.path.exists(rec_path):
        os.replace(rec_path, user_video)
    print(f"[canli] Kayit: {user_video} ({n_rec} kare, ~{real_fps:.1f} fps)")

    # --- 4) tam analiz (hocanin istedigi DTW + uzamsal hizalama)
    dtw_score, analysis_rc = None, None
    final_lines = [f"Canlı ortalama uyum: %{live_avg:.0f}" if not np.isnan(live_avg)
                   else "Canlı uyum hesaplanamadı"]
    if not a.no_analysis and n_rec > 30:
        if scr.show:
            c = message_screen(None, "Tam analiz yapılıyor…",
                               "DTW + uzamsal hizalama (birkaç dakika sürebilir)", txt)
            cv2.imshow(WIN, c)
            cv2.waitKey(30)
        out_al = os.path.join(run_dir, "aligned.mp4")
        cmd = [sys.executable, "-u", "main.py", "--ref", a.ref, "--user", user_video,
               "--out", out_al, "--model", a.model]
        print("[canli] Tam analiz:", " ".join(cmd))
        res = subprocess.run(cmd, capture_output=True, text=True)
        log = (res.stdout or "") + (res.stderr or "")
        with open(os.path.join(run_dir, "analiz_log.txt"), "w", encoding="utf-8") as fh:
            fh.write(log)
        analysis_rc = res.returncode
        import re
        m = re.search(r"Ortalama uyum skoru: ([\d.]+) %", log)
        if m:
            dtw_score = float(m.group(1))
            final_lines.append(f"Tam analiz (DTW) uyumu: %{float(m.group(1)):.0f}")
        final_lines.append(f"Çıktılar: {os.path.abspath(run_dir)}")
        if res.returncode != 0:
            final_lines.append("Analizde hata oluştu (konsola bakın).")
            print(log[-2000:])

    # ekran kaydini da gercek hiza getir (sunumda gosterilebilir)
    scr_path = os.path.join(run_dir, "canli_ekran.mp4")
    if scr.writer is not None:
        scr.writer.release()
        scr.writer = None
        if ff and os.path.exists(scr_path) and t_end > 1:
            loop_fps = loop_frames / max(loop_wall, 1e-3) if not a.no_window else 25
            fixed = os.path.join(run_dir, "canli_ekran_h264.mp4")
            subprocess.run([ff, "-y", "-loglevel", "error", "-i", scr_path, "-vf",
                            f"setpts=PTS*{25.0 / max(loop_fps, 1):.5f}", "-r", "25", "-an",
                            "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
                            "-pix_fmt", "yuv420p", fixed], check=False)
            if os.path.exists(fixed):
                os.replace(fixed, scr_path)

    import json
    summary = {
        "canli_uyum": None if np.isnan(live_avg) else round(live_avg, 2),
        "dtw_uyum": dtw_score,
        "ortalama_gecikme_sn": round(float(np.mean(lags)), 2) if lags else None,
        "kayit_suresi_sn": round(float(t_end), 1),
        "referans_suresi_sn": round(float(total), 1),
        "kullanici_kaydi": os.path.abspath(user_video),
        "ekran_kaydi": os.path.abspath(scr_path) if os.path.exists(scr_path) else None,
        "aligned": os.path.abspath(os.path.join(run_dir, "aligned.mp4"))
        if os.path.exists(os.path.join(run_dir, "aligned.mp4")) else None,
        "analiz_hata_kodu": analysis_rc,
    }
    with open(os.path.join(run_dir, "ozet.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    print("\n".join(final_lines))
    if scr.show:
        c = message_screen(None, "Bitti!", "   ·   ".join(final_lines[:2]) +
                           "   ·   bir tuşa basın", txt)
        cv2.imshow(WIN, c)
        cv2.waitKey(0)
        if os.name == "nt" and not a.no_open:
            try:
                os.startfile(os.path.abspath(run_dir))
            except Exception:
                pass
    scr.close()


if __name__ == "__main__":
    main()
