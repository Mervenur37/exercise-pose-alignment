"""
main.py - Referans ve kullanici hareketini hizalayip ust uste bindirme.

Kullanim:
    python main.py --ref referans.mp4 --user kullanici.mp4 --out sonuc.mp4
    python main.py --ref referans.mp4 --user kullanici.mp4 --out hizasiz.mp4 --no-align

Ciktilar (--out ile ayni klasore):
    sonuc.mp4                 : bindirilmis video
    sonuc_dtw.png             : DTW eslesme yolu grafigi
    sonuc_matches.csv         : her kullanici karesi icin eslesen referans karesi + skor
    sonuc_example_frame.jpg   : rapor/sunum icin ornek eslesme karesi
"""

import argparse
import os
import shutil
import subprocess
import time

import cv2
import numpy as np

import align
import render
from pose import extract_pose, mirror_pose


def parse_args():
    p = argparse.ArgumentParser(description="Referans ve kullanici hareketi hizalama")
    p.add_argument("--ref", required=True, help="Referans video yolu")
    p.add_argument("--user", required=True, help="Kullanici video yolu")
    p.add_argument("--out", default="output/sonuc.mp4", help="Cikti video yolu")
    p.add_argument("--model", default="models/pose_landmarker_full.task",
                   help="MediaPipe Pose Landmarker model dosyasi (.task)")
    p.add_argument("--no-align", action="store_true",
                   help="Hizalamasiz karsilastirma (ayni kare no + ham koordinat)")
    p.add_argument("--mirror", choices=["auto", "yes", "no"], default="auto",
                   help="Referansi aynala (kullanici ayna gibi takip ettiyse). "
                        "auto: DTW maliyetine gore otomatik sec")
    p.add_argument("--no-ghost", action="store_true",
                   help="Referans kisinin saydam siluetini cizme")
    p.add_argument("--alpha", type=float, default=0.35, help="Siluet saydamligi")
    p.add_argument("--good-deg", type=float, default=15.0,
                   help="Bu dereceden kucuk fark = uyumlu (yesil)")
    p.add_argument("--bad-deg", type=float, default=30.0,
                   help="Bu dereceden buyuk fark = farkli (kirmizi)")
    p.add_argument("--vis-threshold", type=float, default=0.5,
                   help="Bu guvenin altindaki noktalar dusuk guvenli sayilir")
    p.add_argument("--smooth", type=int, default=5,
                   help="Eklem yumusatma pencere boyu (kare)")
    p.add_argument("--cache", default="cache", help="Poz onbellek klasoru")
    return p.parse_args()


def save_dtw_plot(path, user2ref, n_ref, n_user, out_png, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 5))
    if path is not None:
        pi, pj = zip(*path)
        ax.plot(pj, pi, lw=1.0, color="#1f77b4", label="DTW path")
    ax.plot([0, n_user - 1], [0, n_ref - 1], "--", color="gray", lw=1,
            label="Equal speed (diagonal)")
    ax.plot(np.arange(n_user), np.minimum(np.arange(n_user), n_ref - 1), ":",
            color="#d62728", lw=1, label="Equal frame index")
    ax.set_xlabel("User frame")
    ax.set_ylabel("Reference frame")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def find_ffmpeg():
    """Sistemdeki ffmpeg'i, yoksa imageio-ffmpeg paketinin getirdigini bul."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def to_h264(src, dst):
    """Tarayicida/Colab'de oynatilabilsin diye ffmpeg ile H.264'e cevir."""
    ff = find_ffmpeg()
    if ff is None:
        shutil.move(src, dst)
        return False
    cmd = [ff, "-y", "-loglevel", "error", "-i", src, "-c:v", "libx264",
           "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p", dst]
    subprocess.run(cmd, check=True)
    os.remove(src)
    return True


def warn_non_ascii_paths(paths):
    """OpenCV/MediaPipe Windows'ta Turkce karakterli yollarda dosya acamayabilir."""
    bad = [p for p in paths if any(ord(c) > 127 for c in os.path.abspath(p))]
    if bad and os.name == "nt":
        print("[UYARI] Su yollarda Turkce/ozel karakter var, OpenCV dosyayi acamayabilir:")
        for p in bad:
            print("        ", os.path.abspath(p))
        print("        Klasoru ornegin C:\\Users\\<kullanici>\\PycharmProjects\\yoga_align "
              "gibi bir yere tasiyin.")


def main():
    a = parse_args()
    t0 = time.time()
    warn_non_ascii_paths([a.ref, a.user, a.out, a.cache])
    out_dir = os.path.dirname(os.path.abspath(a.out))
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(a.out)[0]
    aligned = not a.no_align

    # 1) Poz cikarma
    ref = extract_pose(a.ref, a.model, a.cache, a.vis_threshold, a.smooth)
    usr = extract_pose(a.user, a.model, a.cache, a.vis_threshold, a.smooth)
    ref_xy, ref_lc, ref_mask = ref["xy"], ref["low_conf"], ref["mask"]
    usr_xy, usr_lc = usr["xy"], usr["low_conf"]
    n_ref, n_usr = len(ref_xy), len(usr_xy)

    # 2) Ayna kontrolu (kullanici referansi ayna gibi takip etmis olabilir)
    mirrored = False
    if a.mirror == "yes":
        mirrored = True
    elif a.mirror == "auto" and aligned:
        _, _, c_plain = align.temporal_align(ref_xy, usr_xy)
        m_xy, _ = mirror_pose(ref_xy, ref_lc, ref["width"])
        _, _, c_mirror = align.temporal_align(m_xy, usr_xy)
        mirrored = c_mirror < c_plain * 0.9
        print(f"[align] DTW maliyeti normal={c_plain:.3f}, aynali={c_mirror:.3f} "
              f"-> {'AYNALI' if mirrored else 'NORMAL'} referans kullaniliyor")
    if mirrored:
        ref_xy, ref_lc = mirror_pose(ref_xy, ref_lc, ref["width"])

    # 3) Zamansal hizalama
    if aligned:
        path, user2ref, cost = align.temporal_align(ref_xy, usr_xy)
        print(f"[align] DTW yolu: {len(path)} adim, ortalama maliyet {cost:.3f}")
    else:
        path, user2ref = None, align.naive_align(n_ref, n_usr)
        print("[align] Hizalamasiz mod: ayni kare numarasi kullaniliyor")

    # 4) Uzamsal olcekler
    ref_scale = align.body_scale(ref_xy)
    usr_scale = align.body_scale(usr_xy)
    usr_center = align.pelvis_center(usr_xy)
    sx = usr["width"] / ref["width"]
    sy = usr["height"] / ref["height"]
    print(f"[align] govde uzunlugu: referans {ref_scale:.1f}px, "
          f"kullanici {usr_scale:.1f}px -> olcek {usr_scale / ref_scale:.2f}")

    # 5) Cizim dongusu
    cap_u = cv2.VideoCapture(a.user)
    cap_r = cv2.VideoCapture(a.ref)
    W, H, fps = usr["width"], usr["height"], usr["fps"]
    tmp_out = stem + "_tmp.mp4"
    writer = cv2.VideoWriter(tmp_out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    ref_cursor, ref_frame = -1, None
    rows, scores = [], []
    bone_diffs = {n: [] for n in align.BONES}   # ozet icin: kemik basina gecerli farklar
    best_example = None   # (fark, user_j, ref_i) - rapor icin ornek kare
    mode_text = "ALIGNED (DTW + pelvis/torso)" if aligned else \
        "UNALIGNED (same frame index, raw)"

    for j in range(n_usr):
        ok, frame = cap_u.read()
        if not ok:
            break
        i = int(user2ref[j])
        while ref_cursor < i:                      # referansi sirayla ilerlet
            ok_r, fr = cap_r.read()
            if not ok_r:
                break
            ref_frame, ref_cursor = fr, ref_cursor + 1
        ref_img = cv2.flip(ref_frame, 1) if mirrored else ref_frame
        ref_msk = ref_mask[i] if ref_mask is not None else None
        if mirrored and ref_msk is not None:
            ref_msk = cv2.flip(ref_msk, 1)

        # Referans iskeleti kullanici goruntusune tasi
        if aligned:
            r_pts, k, c_ref = align.transfer_pose(ref_xy[i], ref_scale,
                                                  usr_center[j], usr_scale)
            M = np.float32([[k, 0, usr_center[j][0] - k * c_ref[0]],
                            [0, k, usr_center[j][1] - k * c_ref[1]]])
        else:
            r_pts = ref_xy[i] * np.array([sx, sy], np.float32)
            M = np.float32([[sx, 0, 0], [0, sy, 0]])
        u_pts = usr_xy[j]

        # Farklar ve skor
        diffs = align.bone_differences(r_pts, u_pts)
        valid = {n: not (usr_lc[j, p].any() or ref_lc[i, p].any())
                 for n, p in ((n, list(ab)) for n, ab in align.BONES.items())}
        score = align.match_score(diffs, valid)
        scores.append(score)
        for n, d in diffs.items():
            if valid[n]:
                bone_diffs[n].append(d)
        disp_score = np.nanmean(scores[-10:])

        img = frame.copy()
        if not a.no_ghost and ref_img is not None:
            img = render.ghost_overlay(img, ref_img, ref_msk, M, a.alpha)
        render.draw_reference(img, r_pts)
        render.draw_user(img, u_pts, diffs, valid, a.good_deg, a.bad_deg)
        render.draw_label(img, r_pts, "REFERENCE", render.C_REF)
        render.draw_label(img, u_pts, "USER", (255, 200, 0), above=False)
        lines = [f"User frame {j}  <->  Ref frame {i}",
                 f"Match score: {disp_score:5.1f} %"]
        if mirrored:
            lines.append("Reference mirrored (user mirrored the video)")
        render.draw_panel(img, lines, a.good_deg, a.bad_deg, mode_text, aligned)
        if ref_img is not None:
            render.draw_inset(img, ref_img, ref_xy[i], i)
        writer.write(img)

        rows.append((j, i, score))
        if aligned and 0.3 * n_usr < j < 0.7 * n_usr:
            lag = abs(i - j)
            if best_example is None or lag > best_example[0]:
                best_example = (lag, j, i, img.copy())
        if j % 300 == 0:
            print(f"[render] {j}/{n_usr}")

    cap_u.release()
    cap_r.release()
    writer.release()
    h264 = to_h264(tmp_out, a.out)

    # 6) Yan ciktilar
    np.savetxt(stem + "_matches.csv", np.array(rows),
               fmt=["%d", "%d", "%.2f"], delimiter=",",
               header="user_frame,ref_frame,match_score", comments="")
    save_dtw_plot(path, user2ref, n_ref, n_usr, stem + "_dtw.png",
                  "DTW alignment" if aligned else "Unaligned (equal frame index)")
    if best_example is not None:
        cv2.imwrite(stem + "_example_frame.jpg", best_example[3])

    print("\n========== OZET ==========")
    print(f"Referans: {n_ref} kare, Kullanici: {n_usr} kare")
    print(f"Ortalama uyum skoru: {np.nanmean(scores):.1f} %")
    all_d = np.array([d for v in bone_diffs.values() for d in v], dtype=float)
    if all_d.size:
        print(f"Ortalama aci farki: {all_d.mean():.1f} derece")
        print(f"Yesil esik altinda kemik orani: {100 * np.mean(all_d < a.good_deg):.1f} %")
        means = sorted(((n, float(np.mean(v))) for n, v in bone_diffs.items() if v),
                       key=lambda t: -t[1])
        print("En cok fark: " + ", ".join(f"{n}={v:.1f}" for n, v in means[:3]))
    if aligned:
        sample = np.linspace(0, n_usr - 1, 6).astype(int)
        print("Ornek kare eslesmeleri (kullanici -> referans):")
        for j in sample:
            print(f"   kullanici kare {j:5d}  ->  referans kare {user2ref[j]:5d}")
        if best_example is not None:
            print(f"Rapor icin ornek: kullanici kare {best_example[1]} = "
                  f"referans kare {best_example[2]}  ({stem}_example_frame.jpg)")
    print(f"Cikti video: {a.out} {'(H.264)' if h264 else '(mp4v)'}")
    print(f"Sure: {time.time() - t0:.1f} sn")


if __name__ == "__main__":
    main()