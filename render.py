"""
render.py - Hizalanmis referans ile kullaniciyi ayni goruntu uzerine cizme.

Cizilenler:
  * Kullanici videosu (arka plan)
  * Istege bagli: referans kisinin yari saydam silueti ("ghost"),
    iskeletle AYNI donusumle tasinmis
  * Referans iskelet (beyaz, ince) - hizalanmis
  * Kullanici iskeleti: her kemik fark derecesine gore
    yesil (uyumlu) / sari (az farkli) / kirmizi (farkli)
  * Etiketler, kare eslesmesi (ornek: "User 57 <-> Ref 42"), uyum skoru
  * Sag altta: eslesen referans karesinin kucuk onizlemesi
"""

import cv2
import numpy as np

from align import BONES
from pose import L_SHOULDER, R_SHOULDER, L_HIP, R_HIP, NOSE, MASK_DOWNSCALE

# Renkler (BGR)
C_REF = (255, 255, 255)
C_GOOD = (80, 200, 80)
C_MID = (0, 200, 255)
C_BAD = (60, 60, 235)
C_LOW = (150, 150, 150)
C_PANEL = (30, 30, 30)

EXTRA_LINES = [(L_SHOULDER, R_SHOULDER), (L_HIP, R_HIP)]
JOINTS = sorted({p for ab in BONES.values() for p in ab})


def diff_color(d, good_deg, bad_deg):
    if d < good_deg:
        return C_GOOD
    if d < bad_deg:
        return C_MID
    return C_BAD


def _pt(p):
    return int(round(float(p[0]))), int(round(float(p[1])))


def _head(img, pts, color, thick):
    sh = (pts[L_SHOULDER] + pts[R_SHOULDER]) / 2
    cv2.line(img, _pt(sh), _pt(pts[NOSE]), color, thick, cv2.LINE_AA)


def draw_reference(img, pts, thick=3):
    """Referans iskeleti: koyu kenarli beyaz cizgi (her arka planda gorunur)."""
    for a, b in list(BONES.values()) + EXTRA_LINES:
        cv2.line(img, _pt(pts[a]), _pt(pts[b]), (0, 0, 0), thick + 3, cv2.LINE_AA)
    _head(img, pts, (0, 0, 0), thick + 3)
    for a, b in list(BONES.values()) + EXTRA_LINES:
        cv2.line(img, _pt(pts[a]), _pt(pts[b]), C_REF, thick, cv2.LINE_AA)
    _head(img, pts, C_REF, thick)
    for j in JOINTS:
        cv2.circle(img, _pt(pts[j]), thick + 1, C_REF, -1, cv2.LINE_AA)


def draw_user(img, pts, diffs, valid, good_deg, bad_deg, thick=5):
    """Kullanici iskeleti: kemikler farka gore renkli."""
    for a, b in EXTRA_LINES:
        cv2.line(img, _pt(pts[a]), _pt(pts[b]), (200, 120, 0), thick - 1, cv2.LINE_AA)
    _head(img, pts, (200, 120, 0), thick - 1)
    for name, (a, b) in BONES.items():
        col = diff_color(diffs[name], good_deg, bad_deg) if valid[name] else C_LOW
        cv2.line(img, _pt(pts[a]), _pt(pts[b]), col, thick, cv2.LINE_AA)
    for j in JOINTS:
        cv2.circle(img, _pt(pts[j]), thick, (40, 40, 40), -1, cv2.LINE_AA)
        cv2.circle(img, _pt(pts[j]), thick - 2, (255, 255, 255), -1, cv2.LINE_AA)


def ghost_overlay(user_img, ref_img, ref_mask_small, M, alpha):
    """Referans kisiyi (sadece siluet bolgesi) ayni donusumle tasiyip saydam bindir."""
    h, w = user_img.shape[:2]
    warped = cv2.warpAffine(ref_img, M, (w, h), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT)
    if ref_mask_small is not None:
        mask = cv2.resize(ref_mask_small, (ref_img.shape[1], ref_img.shape[0]))
        mask = cv2.warpAffine(mask, M, (w, h)).astype(np.float32) / 255.0
    else:
        mask = np.ones((h, w), np.float32)
    a = (alpha * mask)[..., None]
    return (user_img.astype(np.float32) * (1 - a) + warped.astype(np.float32) * a
            ).astype(np.uint8)


def put_text(img, text, org, scale=0.6, color=(255, 255, 255), thick=1,
             outline=True):
    if outline:
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0),
                    thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick,
                cv2.LINE_AA)


def draw_panel(img, lines, good_deg, bad_deg, mode_text, aligned=True):
    """Sol ustte bilgi paneli + renk aciklamasi (video genisligine gore olceklenir)."""
    s = float(np.clip(img.shape[1] / 1280.0, 0.62, 1.0))   # dikey/kucuk videoda kucult
    compact = img.shape[1] < 700          # dar videoda renk aciklamasini gosterme
    fs = lambda v: v * s
    px = lambda v: int(round(v * s))
    x0, y0 = px(12), px(12)
    w = min(px(360), img.shape[1] - 2 * x0)
    row = px(24)
    h = px(30) + row * (len(lines) + (0 if compact else 4)) + px(10)
    overlay = img.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + w, y0 + h), C_PANEL, -1)
    cv2.addWeighted(overlay, 0.65, img, 0.35, 0, img)
    th = 1 if s < 0.7 else 2
    y = y0 + px(26)
    put_text(img, mode_text, (x0 + px(10), y), fs(0.6), (0, 220, 255), th, False)
    for t in lines:
        y += row
        put_text(img, t, (x0 + px(10), y), fs(0.55), outline=False)
    if compact:
        return
    items = [(C_REF, 3, "REFERENCE (aligned)" if aligned else "REFERENCE (raw, not aligned)"),
             (C_GOOD, 5, f"USER  match (<{good_deg:.0f} deg)"),
             (C_MID, 5, f"USER  small diff (<{bad_deg:.0f} deg)"),
             (C_BAD, 5, "USER  clear difference")]
    y += px(6)
    for col, lw, text in items:
        y += px(22)
        cv2.line(img, (x0 + px(10), y - px(5)), (x0 + px(45), y - px(5)), col,
                 max(1, px(lw)))
        put_text(img, text, (x0 + px(55), y), fs(0.5), outline=False)


def draw_inset(img, ref_img, ref_pts, ref_idx, width_ratio=None):
    """Sag altta eslesen referans karesinin kucuk onizlemesi."""
    H, W = img.shape[:2]
    if width_ratio is None:                 # dikey videoda onizleme biraz daha genis
        width_ratio = 0.24 if W >= H else 0.42
    iw = int(W * width_ratio)
    ih = int(ref_img.shape[0] * iw / ref_img.shape[1])
    small = cv2.resize(ref_img, (iw, ih))
    k = iw / ref_img.shape[1]
    draw_reference(small, ref_pts * k, thick=1)
    x0, y0 = W - iw - 12, H - ih - 12
    img[y0:y0 + ih, x0:x0 + iw] = small
    s = float(np.clip(W / 1280.0, 0.62, 1.0))
    bar = int(28 * s) + 2
    cv2.rectangle(img, (x0, y0), (x0 + iw, y0 + bar), C_PANEL, -1)
    cv2.rectangle(img, (x0 - 1, y0 - 1), (x0 + iw, y0 + ih), (255, 255, 255), 2)
    put_text(img, f"Ref frame {ref_idx}", (x0 + 6, y0 + bar - int(8 * s)),
             0.5 * s, outline=False)


def draw_label(img, pts, text, color, above=True):
    """Etiket: referans icin iskeletin ustune, kullanici icin ayaklarin altina."""
    H = img.shape[0]
    x = int(pts[JOINTS, 0].mean() - 40)
    if above:
        y = int(pts[JOINTS + [NOSE], 1].min() - 30)
    else:
        y = int(pts[JOINTS, 1].max() + 30)
    s = float(np.clip(img.shape[1] / 1280.0, 0.5, 1.0))
    put_text(img, text, (max(5, x), int(np.clip(y, 20, H - 8))), 0.6 * s, color,
             1 if s < 0.7 else 2)