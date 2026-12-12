"""
app.py - Gradio arayuzu.

Referans ve kullanici videosunu yukleyip (ya da webcam ile kaydedip)
tek tusla hizalanmis karsilastirmayi uretir. Arka planda main.py'yi calistirir,
yani komut satiri ile ayni sonucu verir.

Colab'de:
    from app import launch_app
    launch_app(share=True)
Yerelde:
    python app.py            (http://127.0.0.1:7860)
    python app.py --share    (gecici herkese acik link)
"""

import hashlib
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import time

import gradio as gr

HERE = os.path.dirname(os.path.abspath(__file__))
PREP_DIR = os.path.join(HERE, "videos", "prepared")
RUNS_DIR = os.path.join(HERE, "output", "runs")
LIVE_DIR = os.path.join(HERE, "output", "canli")
VIDEOS_DIR = os.path.join(HERE, "videos")
MODEL = os.path.join(HERE, "models", "pose_landmarker_full.task")


# ============================================================ gorunum
# Sade, "laboratuvar araci" gorunumu: acik gri zemin, beyaz paneller,
# tek vurgu rengi (koyu lacivert), gradient / golge / emoji yok.
ACCENT = "#1e3a5f"
ACCENT_HOVER = "#16304f"

THEME = gr.themes.Base(
    primary_hue="slate",
    secondary_hue="slate",
    neutral_hue="slate",
    radius_size="sm",
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
    font_mono=["ui-monospace", "Consolas", "monospace"],
).set(
    body_background_fill="#f5f6f8",
    body_text_color="#1f2937",
    block_background_fill="#ffffff",
    block_border_width="1px",
    block_border_color="#dde1e6",
    block_shadow="none",
    block_radius="4px",
    block_label_text_weight="500",
    block_title_text_weight="500",
    input_shadow="none",
    button_primary_background_fill=ACCENT,
    button_primary_background_fill_hover=ACCENT_HOVER,
    button_primary_border_color=ACCENT,
    button_primary_text_color="#ffffff",
    button_large_text_weight="500",
    button_large_radius="4px",
    slider_color=ACCENT,
    checkbox_background_color_selected=ACCENT,
    checkbox_border_color_selected=ACCENT,
    color_accent=ACCENT,
    color_accent_soft="#e8edf3",
)

CSS = """
.gradio-container {max-width: 1240px !important; margin: auto !important;}
footer {display: none !important;}

/* baslik */
#header {padding: 18px 2px 14px 2px; border-bottom: 1px solid #dde1e6; margin-bottom: 8px;}
#header h1 {font-size: 1.25rem; font-weight: 600; color: #111827; margin: 0;}
#header p {font-size: .88rem; color: #6b7280; margin: 3px 0 0 0;}

/* bolum basliklari */
.sec {font-size: .78rem; font-weight: 600; color: #4b5563; text-transform: uppercase;
      letter-spacing: .05em; margin: 6px 0 2px 2px;}
.note {font-size: .82rem; color: #6b7280; margin: 0 0 4px 2px; line-height: 1.5;}

/* sonuc tablosu */
table.metrics {width: 100%; border-collapse: collapse; font-size: .9rem;
               font-variant-numeric: tabular-nums;}
table.metrics th, table.metrics td {padding: 7px 10px; border-bottom: 1px solid #e5e7eb;
                                    text-align: left;}
table.metrics th {font-weight: 500; color: #6b7280; font-size: .8rem; background: #f9fafb;}
table.metrics td.v {text-align: right; color: #111827; font-weight: 500;}
table.metrics td.d {color: #6b7280; font-size: .84rem;}
.ok {color: #166534 !important;} .mid {color: #92400e !important;} .bad {color: #991b1b !important;}
.status {font-size: .88rem; color: #4b5563; padding: 10px 12px; border: 1px solid #e5e7eb;
         background: #fafbfc; border-radius: 4px;}
.status.err {color: #991b1b; border-color: #f1c4c4; background: #fdf6f6;}

/* renk aciklamasi */
.legend {display: flex; gap: 16px; flex-wrap: wrap; font-size: .82rem; color: #4b5563;
         margin: 6px 2px 0 2px;}
.legend i {display: inline-block; width: 18px; height: 4px; margin-right: 6px;
           vertical-align: middle;}
"""

# Chrome'un sayfayi otomatik "cevirip" Turkce metinleri bozmasini engelle
HEAD = ('<meta name="google" content="notranslate">'
        '<meta http-equiv="Content-Language" content="tr">'
        '<script>document.documentElement.setAttribute("translate", "no");'
        'document.documentElement.setAttribute("lang", "tr");'
        'document.documentElement.classList.add("notranslate");</script>')

HEADER_HTML = """
<div id="header">
  <h1>Hareket Hizalama ve Karşılaştırma</h1>
  <p>Image Processing Dönem Projesi · ESOGÜ</p>
</div>
"""

EMPTY_HTML = ('<div class="status">Henüz sonuç yok. Referans ve kullanıcı videosunu '
              'seçip “Karşılaştır”a basın.</div>')

LEGEND_HTML = """
<div class="legend">
  <span><i style="background:#e5e7eb;outline:1px solid #9ca3af"></i>Referans (hizalanmış)</span>
  <span><i style="background:#22c55e"></i>Uyumlu</span>
  <span><i style="background:#f59e0b"></i>Az farklı</span>
  <span><i style="background:#ef4444"></i>Belirgin fark</span>
  <span><i style="background:#9ca3af"></i>Düşük güven</span>
</div>
"""

METHOD_HTML = """
<div class="note">Zamansal hizalama: DTW · Uzamsal hizalama: pelvis merkezleme +
gövde ölçekleme (tüm vücuda tek dönüşüm) · Poz: MediaPipe Pose, 33 nokta.</div>
"""


def _sec(text):
    return f'<div class="sec" translate="no">{text}</div>'


def _progress_html(text):
    return f'<div class="status">{text}</div>'


# ============================================================ islem
def _file_hash(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()[:12]


def prepare_video(path, max_width=1280, fps=30):
    """Her girdiyi H.264 mp4, sabit 30 fps ve en fazla 1280 px genislige cevirir.

    Webcam kayitlari (webm, degisken fps) ve telefon videolari (dondurme
    bilgisi) boylece sorunsuz okunur. Ayni dosya tekrar gelirse yeniden
    cevrilmez; boylece poz onbellegi de gecerli kalir.
    """
    os.makedirs(PREP_DIR, exist_ok=True)
    out = os.path.join(PREP_DIR, f"{_file_hash(path)}.mp4")
    if os.path.exists(out):
        return out
    from main import find_ffmpeg
    ff = find_ffmpeg()
    if ff is None:
        return path
    # genislik/yukseklik 16'nin kati olsun (MediaPipe/H.264 icin guvenli boyut)
    vf = (f"scale='trunc(min({max_width},iw)/16)*16':'trunc(ow/a/16)*16',"
          f"setsar=1,fps={fps}")
    cmd = [ff, "-y", "-loglevel", "error", "-i", path, "-vf", vf, "-an",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
           "-pix_fmt", "yuv420p", out]
    subprocess.run(cmd, check=True)
    return out


def _run_main(args, log_lines):
    """main.py'yi calistirir, ciktiyi satir satir log_lines'a ekler (generator)."""
    cmd = [sys.executable, "-u", os.path.join(HERE, "main.py")] + args
    proc = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
        line = line.rstrip()
        # MediaPipe/TensorFlow'un teknik uyari satirlarini gizle
        if not line or re.match(r"^(W0000|I0000|E0000|WARNING|INFO: |=== Source|\./third_party)", line) \
                or "inference_feedback" in line or "landmark_projection" in line:
            continue
        log_lines.append(line)
        yield line
    proc.wait()
    if proc.returncode != 0:
        code = proc.returncode
        hint = ""
        if code in (3221225477, -1073741819, -11, 139):
            hint = " Program yerel kodda çöktü (MediaPipe/OpenCV)."
        raise RuntimeError(f"main.py hata ile bitti (çıkış kodu {code}).{hint} "
                           "Ayrıntı için işlem kaydına bakın.")


def _stage(line, current):
    """Log satirindan kullaniciya gosterilecek asamayi cikar."""
    if "[pose]" in line and "kare islendi" in line:
        return f"Vücut noktaları çıkarılıyor… ({line.split(']')[1].strip()})"
    if "[pose]" in line and "@" in line:
        return "Vücut noktaları çıkarılıyor (MediaPipe Pose)…"
    if "[align] DTW" in line:
        return "Zamansal hizalama (DTW) yapılıyor…"
    if "[render]" in line:
        return f"Video oluşturuluyor… ({line.split(']')[1].strip()} kare)"
    return current


def _score_class(v):
    return "ok" if v >= 80 else ("mid" if v >= 60 else "bad")


def _deg_class(d, good_deg, bad_deg):
    return "ok" if d < good_deg else ("mid" if d < bad_deg else "bad")


# align.BONES anahtarlari -> arayuzde gosterilecek Turkce adlar
BONE_NAMES = {
    "sol_ust_kol": "Sol üst kol", "sol_on_kol": "Sol ön kol",
    "sag_ust_kol": "Sağ üst kol", "sag_on_kol": "Sağ ön kol",
    "sol_uyluk": "Sol uyluk", "sol_baldir": "Sol baldır",
    "sag_uyluk": "Sağ uyluk", "sag_baldir": "Sağ baldır",
    "govde_sol": "Gövde (sol)", "govde_sag": "Gövde (sağ)",
}


def _summary_html(log_lines, elapsed, good_deg=15, bad_deg=30):
    text = "\n".join(log_lines)
    # main.py her calistirmada bir OZET yazar: ilk eslesme hizalamali, ikincisi hizalamasiz
    scores = [float(s) for s in re.findall(r"Ortalama uyum skoru: ([\d.]+) %", text)]
    angles = [float(s) for s in re.findall(r"Ortalama aci farki: ([\d.]+) derece", text)]
    greens = [float(s) for s in re.findall(r"Yesil esik altinda kemik orani: ([\d.]+) %", text)]
    worst = re.search(r"En cok fark: (.+)", text)
    scale = re.search(r"olcek ([\d.]+)", text)
    mirror = "AYNALI" in text

    rows = []
    if scores:
        rows.append(("Hizalamalı uyum", f"%{scores[0]:.1f}", _score_class(scores[0]),
                     "Her kemiğin yön farkı puana çevrilip ortalandı: 0° → %100, "
                     "60° ve üstü → %0 (DTW + uzamsal hizalama ile)"))
    if len(scores) > 1:
        gain = scores[0] - scores[1]
        rows.append(("Hizalamasız uyum", f"%{scores[1]:.1f}", _score_class(scores[1]),
                     f"Aynı ölçüt, hizalama yapılmadan · <b>hizalamanın katkısı: "
                     f"{gain:+.1f} puan</b>"))
    if angles:
        rows.append(("Ortalama açı farkı", f"{angles[0]:.1f}°",
                     _deg_class(angles[0], good_deg, bad_deg),
                     "Kemiklerin referanstan ortalama yön sapması (hizalamalı)"))
    if greens:
        rows.append(("Uyumlu kemik oranı", f"%{greens[0]:.1f}", _score_class(greens[0]),
                     f"Referanstan {good_deg:.0f}°'den az sapan (yeşil) kemiklerin oranı"))
    if worst:
        pairs = re.findall(r"(\w+)=([\d.]+)", worst.group(1))
        if pairs:
            names = " · ".join(f"{BONE_NAMES.get(n, n)} {float(v):.0f}°" for n, v in pairs)
            rows.append(("En çok fark eden", names, "",
                         "Ortalama sapması en yüksek 3 kemik: önce bunları düzeltin"))
    if scale:
        rows.append(("Ölçek", f"×{float(scale.group(1)):.2f}", "",
                     "Referans → kullanıcı boy oranı"
                     + (" · referans aynalandı" if mirror else "")))
    rows.append(("Süre", f"{elapsed:.0f} sn", "", "Toplam işlem süresi"))

    body = "".join(f'<tr><td>{n}</td><td class="v {c}">{v}</td><td class="d">{d}</td></tr>'
                   for n, v, c, d in rows)
    return ('<div translate="no" class="notranslate">'
            '<table class="metrics"><thead><tr><th>Ölçüt</th>'
            '<th style="text-align:right">Değer</th><th>Açıklama</th></tr></thead>'
            f'<tbody>{body}</tbody></table>'
            '<div class="note" style="margin-top:6px">Renkler: yüzdelerde ≥%80 yeşil, '
            '%60–80 turuncu, &lt;%60 kırmızı · açılarda yeşil/kırmızı eşikleri '
            'ayarlardaki değerlerdir.</div></div>')


def compare(ref_video, user_video, mirror, ghost, alpha, good_deg, bad_deg,
            make_unaligned):
    """'Karsilastir' butonu. Ilerledikce asamayi ve log'u gunceller.

    Ciktilar: summary_html, aligned_video, unaligned_video, dtw_png, example_jpg, log
    """
    none4 = (None, None, None, None)
    if not ref_video or not user_video:
        yield ('<div class="status err">Lütfen hem referans hem kullanıcı '
               'videosunu seçin.</div>',) + none4 + ("",)
        return

    t0 = time.time()
    log = ["Videolar hazırlanıyor (mp4 / 30 fps)…"]
    yield (_progress_html("Videolar hazırlanıyor…"),) + none4 + ("\n".join(log),)
    ref = prepare_video(ref_video)
    usr = prepare_video(user_video)

    run_dir = os.path.join(RUNS_DIR, time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)
    common = ["--ref", ref, "--user", usr, "--model", MODEL,
              "--mirror", mirror, "--alpha", str(alpha),
              "--good-deg", str(good_deg), "--bad-deg", str(bad_deg),
              "--cache", os.path.join(HERE, "cache")]
    if not ghost:
        common.append("--no-ghost")

    stage = "Başlatılıyor…"
    out_al = os.path.join(run_dir, "aligned.mp4")
    out_un = os.path.join(run_dir, "unaligned.mp4") if make_unaligned else None
    try:
        log.append("\n=== HİZALAMALI ÇALIŞTIRMA ===")
        for line in _run_main(common + ["--out", out_al], log):
            stage = _stage(line, stage)
            yield (_progress_html(f"Adım 1/{2 if make_unaligned else 1} · {stage}"),) \
                + none4 + ("\n".join(log[-40:]),)
        if make_unaligned:
            log.append("\n=== HİZALAMASIZ ÇALIŞTIRMA ===")
            for line in _run_main(common + ["--out", out_un, "--no-align"], log):
                stage = _stage(line, stage)
                yield (_progress_html(f"Adım 2/2 · Hizalamasız karşılaştırma · {stage}"),
                       out_al, None, None, None, "\n".join(log[-40:]))
    except Exception as e:
        log.append(f"\nHATA: {e}")
        yield (f'<div class="status err">Hata: {e}</div>',) + none4 + \
            ("\n".join(log[-60:]),)
        return

    log.append(f"\nBitti. Çıktılar: {run_dir}")
    dtw_png = os.path.join(run_dir, "aligned_dtw.png")
    ex_jpg = os.path.join(run_dir, "aligned_example_frame.jpg")
    yield (_summary_html(log, time.time() - t0, good_deg, bad_deg),
           out_al,
           out_un,
           dtw_png if os.path.exists(dtw_png) else None,
           ex_jpg if os.path.exists(ex_jpg) else None,
           "\n".join(log[-40:]))


# ============================================================ canli mod
def _in_colab():
    try:
        import google.colab  # noqa: F401
        return True
    except Exception:
        return False


def _ref_choices():
    """videos/ klasorundeki referans adaylari (test ve hazirlanmis videolar haric)."""
    names = {"durus_referans_1dk.mp4": "Duruş egzersizleri (53 sn)",
             "referans_video_kisa.mp4": "Sabah sporu (80 sn)"}
    out = []
    if os.path.isdir(VIDEOS_DIR):
        for f in sorted(os.listdir(VIDEOS_DIR)):
            if f.lower().endswith(".mp4") and not f.startswith("test_"):
                out.append((names.get(f, f), os.path.join(VIDEOS_DIR, f)))
    return out


def _live_summary_html(s):
    rows = []
    if s.get("canli_uyum") is not None:
        v = s["canli_uyum"]
        rows.append(("Canlı ortalama uyum", f"%{v:.1f}", _score_class(v),
                     "Hareket yapılırken anlık hesaplanan uyumun ortalaması "
                     "(kayan pencere eşleştirme)"))
    if s.get("dtw_uyum") is not None:
        v = s["dtw_uyum"]
        rows.append(("Tam analiz uyumu", f"%{v:.1f}", _score_class(v),
                     "Kayıt bittikten sonra eğim sınırlı DTW + uzamsal hizalama ile"))
    if s.get("ortalama_gecikme_sn") is not None:
        g = s["ortalama_gecikme_sn"]
        txt = "eğitmenle aynı tempoda" if abs(g) < 0.25 else \
            (f"eğitmenin ortalama {g:.1f} sn gerisinde" if g > 0
             else f"eğitmenin ortalama {-g:.1f} sn önünde")
        rows.append(("Tempo", f"{g:+.1f} sn", "", txt))
    if s.get("kayit_suresi_sn") is not None:
        rows.append(("Kayıt süresi", f"{s['kayit_suresi_sn']:.0f} sn", "",
                     f"Referans süresi {s.get('referans_suresi_sn', 0):.0f} sn"))
    body = "".join(f'<tr><td>{n}</td><td class="v {c}">{v}</td><td class="d">{d}</td></tr>'
                   for n, v, c, d in rows)
    return ('<div translate="no" class="notranslate">'
            '<table class="metrics"><thead><tr><th>Ölçüt</th>'
            '<th style="text-align:right">Değer</th><th>Açıklama</th></tr></thead>'
            f'<tbody>{body}</tbody></table></div>')


def live_run(ref_choice, ref_upload, cam_index, mirror_cam, back_sec, ghost=True):
    """'Canli modu baslat' butonu. canli.py'yi tam ekran baslatir, bitince sonuclari gosterir.

    Ciktilar: summary_html, ekran_kaydi, aligned_video, dtw_png, example_jpg, log
    """
    none4 = (None, None, None, None)
    if _in_colab():
        yield ('<div class="status err">Canlı mod sadece kendi bilgisayarınızda çalışır '
               '(Colab\'in kamerası ve ekranı yok). Projeyi bilgisayarınızda '
               '<b>baslat.bat</b> ile açın.</div>',) + none4 + ("",)
        return
    ref = prepare_video(ref_upload) if ref_upload else ref_choice
    if not ref or not os.path.exists(ref):
        yield ('<div class="status err">Lütfen bir referans video seçin ya da yükleyin.'
               '</div>',) + none4 + ("",)
        return

    run_dir = os.path.join(LIVE_DIR, time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)
    cmd = [sys.executable, "-u", os.path.join(HERE, "canli.py"), "--ref", ref,
           "--cam", str(int(cam_index or 0)), "--back", str(back_sec), "--model", MODEL,
           "--run-dir", run_dir, "--no-open"]
    if not mirror_cam:
        cmd.append("--no-mirror")
    if not ghost:
        cmd.append("--no-ghost")

    log = []
    status = ("Canlı pencere açılıyor… Tam ekranda kendinizi görünce <b>SPACE</b> ile "
              "başlayın, <b>ESC</b> ile çıkın. (İlk seferde referansın hazırlanması "
              "1 dakika kadar sürebilir.)")
    yield (f'<div class="status">{status}</div>',) + none4 + ("",)
    proc = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
        line = line.rstrip()
        if not line or re.match(r"^(W0000|I0000|E0000|WARNING|INFO: |=== Source|\./third_party)",
                                line) or "landmark_projection" in line:
            continue
        log.append(line)
        if "Tam analiz" in line:
            status = "Kayıt tamamlandı. Tam analiz (DTW + uzamsal hizalama) yapılıyor…"
        elif "Basladi" in line:
            status = "Canlı mod çalışıyor… Bitince sonuçlar burada görünecek."
        yield (f'<div class="status">{status}</div>',) + none4 + ("\n".join(log[-40:]),)
    proc.wait()

    sp = os.path.join(run_dir, "ozet.json")
    if not os.path.exists(sp):
        msg = ("Canlı mod tamamlanmadı (pencere erken kapatıldı ya da kamera açılamadı). "
               "Ayrıntı için işlem kaydına bakın. Tarayıcıda webcam açıksa kapatıp "
               "tekrar deneyin.")
        yield (f'<div class="status err">{msg}</div>',) + none4 + ("\n".join(log[-60:]),)
        return
    with open(sp, encoding="utf-8") as fh:
        s = json.load(fh)

    html = _live_summary_html(s)
    alog = os.path.join(run_dir, "analiz_log.txt")
    if os.path.exists(alog):
        with open(alog, encoding="utf-8", errors="replace") as fh:
            alines = fh.read().splitlines()
        detail = re.sub(r"<tr><td>Süre</td>.*?</tr>", "", _summary_html(alines, 0))
        html += ('<div class="sec" style="margin-top:14px" translate="no">'
                 'Tam analiz ayrıntıları</div>' + detail)
    if s.get("analiz_hata_kodu"):
        html += '<div class="status err">Tam analizde hata oluştu (işlem kaydına bakın).</div>'
    pick = lambda p: p if p and os.path.exists(p) else None
    yield (html,
           pick(s.get("ekran_kaydi")),
           pick(s.get("aligned")),
           pick(os.path.join(run_dir, "aligned_dtw.png")),
           pick(os.path.join(run_dir, "aligned_example_frame.jpg")),
           "\n".join(log[-40:]))


# ============================================================ arayuz
def build_app():
    with gr.Blocks(title="Hareket Hizalama", elem_classes="notranslate") as demo:
        gr.HTML(HEADER_HTML)
        with gr.Tabs():
            with gr.Tab("Video ile karşılaştır"):

                # ---- 1. girdiler: iki video yan yana, ayni boyutta
                gr.HTML(_sec("1 · Girdiler"))
                with gr.Row(equal_height=True):
                    ref_in = gr.Video(sources=["upload"], label="Referans video (eğitmen)",
                                      height=340)
                    usr_in = gr.Video(sources=["upload", "webcam"],
                                      label="Kullanıcı videosu (dosya yükle veya webcam ile kaydet)",
                                      height=340)

                # ---- 2. ayarlar: tek yatay serit
                gr.HTML(_sec("2 · Ayarlar"))
                with gr.Group():
                    with gr.Row(equal_height=True):
                        mirror = gr.Dropdown(
                            choices=[("Otomatik algıla", "auto"), ("Aynala", "yes"),
                                     ("Aynalama", "no")],
                            value="auto", label="Ayna modu", scale=2,
                            info="Ayna gibi takip edildiyse referans aynalanır")
                        unal = gr.Checkbox(value=True, label="Hizalamasız karşılaştırmayı da üret",
                                           scale=2)
                        ghost = gr.Checkbox(value=True, label="Referansın saydam silueti", scale=2)
                with gr.Accordion("Ayrıntılı parametreler", open=False):
                    with gr.Row():
                        alpha = gr.Slider(0.1, 0.8, value=0.35, step=0.05,
                                          label="Siluet saydamlığı")
                        good = gr.Slider(5, 30, value=15, step=1, label="Yeşil eşiği (°)")
                        bad = gr.Slider(15, 60, value=30, step=1, label="Kırmızı eşiği (°)")

                with gr.Row():
                    btn = gr.Button("Karşılaştır", variant="primary", elem_id="run-btn",
                                    size="lg")
                gr.HTML(METHOD_HTML)

                # ---- 3. sonuclar: tam genislik
                gr.HTML(_sec("3 · Sonuçlar"))
                summary = gr.HTML(EMPTY_HTML)
                with gr.Tabs():
                    with gr.Tab("Hizalanmış video"):
                        out_al = gr.Video(show_label=False, height=520)
                        gr.HTML(LEGEND_HTML)
                    with gr.Tab("Hizalamasız video"):
                        out_un = gr.Video(show_label=False, height=520)
                    with gr.Tab("DTW eşleşme grafiği"):
                        dtw_img = gr.Image(show_label=False, type="filepath", height=520)
                    with gr.Tab("Örnek kare"):
                        ex_img = gr.Image(show_label=False, type="filepath", height=520)
                with gr.Accordion("İşlem kaydı", open=False):
                    logs = gr.Textbox(show_label=False, lines=14, max_lines=20,
                                      autoscroll=True)

                btn.click(compare,
                          inputs=[ref_in, usr_in, mirror, ghost, alpha, good, bad, unal],
                          outputs=[summary, out_al, out_un, dtw_img, ex_img, logs])
            with gr.Tab("Canlı mod"):
                gr.HTML(_sec("1 · Referans"))
                choices = _ref_choices()
                with gr.Row(equal_height=True):
                    live_ref = gr.Dropdown(choices=choices,
                                           value=choices[0][1] if choices else None,
                                           label="Hazır referans videolar", scale=2)
                    live_up = gr.Video(sources=["upload"], height=200, scale=2,
                                       label="… ya da başka bir referans yükle (seçimi geçersiz kılar)")
                gr.HTML(_sec("2 · Ayarlar"))
                with gr.Group():
                    with gr.Row(equal_height=True):
                        live_cam = gr.Number(value=0, precision=0, label="Kamera numarası",
                                             info="Dahili kamera genelde 0, harici kamera 1")
                        live_mirror = gr.Checkbox(value=True, label="Kamerayı aynala",
                                                  info="Eğitmeni ayna gibi takip ediyorsanız açık kalsın")
                        live_ghost = gr.Checkbox(value=True, label="Referansın saydam silueti",
                                                 info="Eğitmen yarı saydam olarak üzerinize bindirilir")
                        live_back = gr.Slider(0.5, 3.0, value=1.5, step=0.25,
                                              label="Tempo toleransı (sn)",
                                              info="Eğitmenin en fazla bu kadar gerisinde kalmak hata sayılmaz")
                with gr.Row():
                    live_btn = gr.Button("Canlı modu başlat", variant="primary", size="lg",
                                         elem_id="run-btn-live")
                gr.HTML('<div class="note">Butona basınca kamera görüntünüzle tam ekran bir '
                        'pencere açılır: SPACE ile başlar, ESC ile çıkar. Referans video bitince '
                        'kaydınız otomatik olarak tam analizden (DTW + uzamsal hizalama) geçer ve '
                        'sonuçlar aşağıda görünür. Tarayıcıda webcam açıksa önce kapatın.</div>')
                gr.HTML(_sec("3 · Sonuçlar"))
                live_summary = gr.HTML(EMPTY_HTML)
                with gr.Tabs():
                    with gr.Tab("Canlı ekran kaydı"):
                        live_scr = gr.Video(show_label=False, height=520)
                    with gr.Tab("Hizalanmış video (tam analiz)"):
                        live_al = gr.Video(show_label=False, height=520)
                        gr.HTML(LEGEND_HTML)
                    with gr.Tab("DTW eşleşme grafiği"):
                        live_dtw = gr.Image(show_label=False, type="filepath", height=520)
                    with gr.Tab("Örnek kare"):
                        live_ex = gr.Image(show_label=False, type="filepath", height=520)
                with gr.Accordion("İşlem kaydı", open=False):
                    live_logs = gr.Textbox(show_label=False, lines=14, max_lines=20,
                                           autoscroll=True)
                live_btn.click(live_run,
                               inputs=[live_ref, live_up, live_cam, live_mirror, live_back,
                                       live_ghost],
                               outputs=[live_summary, live_scr, live_al, live_dtw, live_ex,
                                        live_logs])
    return demo


def launch_app(share=False, **kwargs):
    """Tema ve stili Gradio surumune uygun sekilde verip arayuzu baslatir."""
    demo = build_app()
    params = inspect.signature(demo.launch).parameters
    if "theme" in params:            # Gradio 6+: tema/stil launch()'a verilir
        kwargs.setdefault("theme", THEME)
        kwargs.setdefault("css", CSS)
        if "head" in params:
            kwargs.setdefault("head", HEAD)
    else:                            # eski Gradio: Blocks ozelliklerine yaz
        demo.theme, demo.css, demo.head = THEME, CSS, HEAD
    return demo.launch(share=share, **kwargs)


if __name__ == "__main__":
    launch_app(share="--share" in sys.argv, inbrowser="--open" in sys.argv)