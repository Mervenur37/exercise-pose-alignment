"""
sunucu.py - Yeni web arayuzunun arka ucu (Flask).

Tanitim sayfasi + yan menulu uygulama (web/ klasoru) sunar ve su islemleri
arka planda calistirir:
  * Video karsilastirma : main.py (hizalamali + istege bagli hizalamasiz)
  * Canli mod           : canli.py (tam ekran OpenCV penceresi bu bilgisayarda acilir)

Calistirma:
    python sunucu.py            -> http://127.0.0.1:5050 (tarayici kendiliginden acilir)
    python sunucu.py --no-open  -> tarayiciyi acma

Not: Colab icin Gradio arayuzu (app.py) kullanilmaya devam eder.
"""

import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
import webbrowser

from flask import Flask, abort, jsonify, request, send_from_directory

HERE = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(HERE, "web")
VIDEOS_DIR = os.path.join(HERE, "videos")
UPLOAD_DIR = os.path.join(VIDEOS_DIR, "yuklenen")
PREP_DIR = os.path.join(VIDEOS_DIR, "prepared")
RUNS_DIR = os.path.join(HERE, "output", "runs")
LIVE_DIR = os.path.join(HERE, "output", "canli")
MODEL = os.path.join(HERE, "models", "pose_landmarker_full.task")
SETTINGS_PATH = os.path.join(HERE, "ayarlar.json")
PORT = 5050

DEFAULT_SETTINGS = {
    "ayna": "auto",            # video karsilastirma: auto / yes / no
    "siluet": True,
    "siluet_saydamlik": 0.35,
    "hizasiz_uret": True,
    "yesil_esik": 15,
    "kirmizi_esik": 30,
    "kamera": 0,
    "kamera_ayna": True,
    "tempo_toleransi": 1.5,
}

REF_NAMES = {"durus_referans_1dk.mp4": "Duruş egzersizleri",
             "referans_video_kisa.mp4": "Sabah sporu",
             "sabah_sporu_ilk3.mp4": "Sabah sporu (ilk 3 hareket)"}

BONE_NAMES = {
    "sol_ust_kol": "Sol üst kol", "sol_on_kol": "Sol ön kol",
    "sag_ust_kol": "Sağ üst kol", "sag_on_kol": "Sağ ön kol",
    "sol_uyluk": "Sol uyluk", "sol_baldir": "Sol baldır",
    "sag_uyluk": "Sağ uyluk", "sag_baldir": "Sağ baldır",
    "govde_sol": "Gövde (sol)", "govde_sag": "Gövde (sağ)",
}

NOISE = re.compile(r"^(W0000|I0000|E0000|WARNING|INFO: |=== Source|\./third_party)")

app = Flask(__name__, static_folder=None)
JOBS = {}
JOBS_LOCK = threading.Lock()


# ------------------------------------------------------------------ yardimcilar
def load_settings():
    s = dict(DEFAULT_SETTINGS)
    try:
        with open(SETTINGS_PATH, encoding="utf-8") as fh:
            s.update(json.load(fh))
    except Exception:
        pass
    return s


def save_settings(new):
    s = load_settings()
    for k, v in new.items():
        if k in DEFAULT_SETTINGS:
            s[k] = type(DEFAULT_SETTINGS[k])(v) if not isinstance(DEFAULT_SETTINGS[k], bool) \
                else bool(v)
    with open(SETTINGS_PATH, "w", encoding="utf-8") as fh:
        json.dump(s, fh, ensure_ascii=False, indent=2)
    return s


def file_url(path):
    """Proje klasoru icindeki bir dosya icin /dosya/... adresi."""
    if not path or not os.path.exists(path):
        return None
    rel = os.path.relpath(os.path.abspath(path), HERE).replace("\\", "/")
    return f"/dosya/{rel}?v={int(os.path.getmtime(path))}"


def find_ffmpeg():
    sys.path.insert(0, HERE)
    from main import find_ffmpeg as _f
    return _f()


def _hash(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()[:12]


def prepare_video(path, max_width=1280, fps=30):
    """Girdiyi H.264 mp4 / 30 fps / 16'nin kati boyuta cevirir (webcam webm dahil)."""
    os.makedirs(PREP_DIR, exist_ok=True)
    out = os.path.join(PREP_DIR, f"{_hash(path)}.mp4")
    if os.path.exists(out):
        return out
    ff = find_ffmpeg()
    if ff is None:
        return path
    vf = (f"scale='trunc(min({max_width},iw)/16)*16':'trunc(ow/a/16)*16',"
          f"setsar=1,fps={fps}")
    subprocess.run([ff, "-y", "-loglevel", "error", "-i", path, "-vf", vf, "-an",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                    "-pix_fmt", "yuv420p", out], check=True)
    return out


def video_duration(path):
    try:
        import cv2
        cap = cv2.VideoCapture(path)
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        cap.release()
        return round(n / fps, 1) if n > 0 else None
    except Exception:
        return None


def thumbnail(path):
    """Videonun ortasindan kucuk bir kapak resmi (onbellekli)."""
    out = os.path.join(PREP_DIR, "kapak_" + os.path.basename(path) + ".jpg")
    if not os.path.exists(out):
        try:
            import cv2
            os.makedirs(PREP_DIR, exist_ok=True)
            cap = cv2.VideoCapture(path)
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, n // 3))
            ok, fr = cap.read()
            cap.release()
            if ok:
                h, w = fr.shape[:2]
                fr = cv2.resize(fr, (480, int(480 * h / w)))
                cv2.imwrite(out, fr)
        except Exception:
            return None
    return file_url(out)


def parse_summary(lines):
    """main.py OZET satirlarindan sonuc sozlugu (birden fazla calistirma olabilir)."""
    text = "\n".join(lines)
    scores = [float(s) for s in re.findall(r"Ortalama uyum skoru: ([\d.]+) %", text)]
    angles = [float(s) for s in re.findall(r"Ortalama aci farki: ([\d.]+) derece", text)]
    greens = [float(s) for s in re.findall(r"Yesil esik altinda kemik orani: ([\d.]+) %", text)]
    worst = re.search(r"En cok fark: (.+)", text)
    scale = re.search(r"olcek ([\d.]+)", text)
    ex = re.search(r"kullanici kare (\d+) = referans kare (\d+)", text)
    res = {
        "uyum_hizali": scores[0] if scores else None,
        "uyum_hizasiz": scores[1] if len(scores) > 1 else None,
        "aci_farki": angles[0] if angles else None,
        "uyumlu_oran": greens[0] if greens else None,
        "olcek": float(scale.group(1)) if scale else None,
        "aynali": "AYNALI" in text,
        "ornek_kullanici": int(ex.group(1)) if ex else None,
        "ornek_referans": int(ex.group(2)) if ex else None,
        "en_cok_fark": [],
    }
    if worst:
        for n, v in re.findall(r"(\w+)=([\d.]+)", worst.group(1)):
            res["en_cok_fark"].append({"ad": BONE_NAMES.get(n, n), "derece": float(v)})
    return res


# --------------------------------------------------------------------- isler
def new_job(kind, run_dir, meta):
    jid = uuid.uuid4().hex[:10]
    job = {"id": jid, "tur": kind, "durum": "calisiyor", "asama": "Başlatılıyor…",
           "ilerleme": 0, "log": [], "sonuc": None, "run_dir": run_dir, "meta": meta,
           "baslangic": time.time()}
    with JOBS_LOCK:
        JOBS[jid] = job
    return job


def _progress_from_line(line, job, offset, span):
    """Log satirindan ilerleme yuzdesi ve asama metni."""
    m = re.search(r"\[pose\]\s+(\d+) kare islendi", line)
    if m:
        job["asama"] = f"Vücut noktaları çıkarılıyor… ({m.group(1)} kare)"
        job["ilerleme"] = max(job["ilerleme"], offset + span * 0.15)
        return
    if "[pose]" in line and "Onbellek" in line:
        job["asama"] = "Vücut noktaları önbellekten okundu"
        job["ilerleme"] = max(job["ilerleme"], offset + span * 0.2)
    elif "[pose]" in line and "@" in line:
        job["asama"] = "Vücut noktaları çıkarılıyor (MediaPipe Pose)…"
        job["ilerleme"] = max(job["ilerleme"], offset + span * 0.05)
    elif "[align] DTW" in line:
        job["asama"] = "Zamansal hizalama (DTW) yapılıyor…"
        job["ilerleme"] = max(job["ilerleme"], offset + span * 0.45)
    elif "[align] Hizalamasiz" in line:
        job["asama"] = "Hizalamasız karşılaştırma hazırlanıyor…"
    m = re.search(r"\[render\] (\d+)/(\d+)", line)
    if m:
        frac = int(m.group(1)) / max(1, int(m.group(2)))
        job["asama"] = f"Sonuç videosu oluşturuluyor… (%{100 * frac:.0f})"
        job["ilerleme"] = max(job["ilerleme"], offset + span * (0.5 + 0.48 * frac))


def _run_proc(cmd, job, offset=0, span=100):
    proc = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1, encoding="utf-8", errors="replace")
    job["proc"] = proc
    for line in proc.stdout:
        line = line.rstrip()
        if not line or NOISE.match(line) or "landmark_projection" in line:
            continue
        job["log"].append(line)
        job["log"] = job["log"][-400:]
        _progress_from_line(line, job, offset, span)
    proc.wait()
    return proc.returncode


def _compare_worker(job, ref, usr, st):
    run_dir = job["run_dir"]
    try:
        job["asama"] = "Videolar hazırlanıyor (mp4 / 30 fps)…"
        ref_p, usr_p = prepare_video(ref), prepare_video(usr)
        common = [sys.executable, "-u", "main.py", "--ref", ref_p, "--user", usr_p,
                  "--model", MODEL, "--mirror", st["ayna"],
                  "--alpha", str(st["siluet_saydamlik"]),
                  "--good-deg", str(st["yesil_esik"]), "--bad-deg", str(st["kirmizi_esik"])]
        if not st["siluet"]:
            common.append("--no-ghost")
        span = 70 if st["hizasiz_uret"] else 100
        rc = _run_proc(common + ["--out", os.path.join(run_dir, "aligned.mp4")], job, 0, span)
        if rc != 0:
            raise RuntimeError(f"main.py hata ile bitti (kod {rc})")
        if st["hizasiz_uret"]:
            job["log"].append("=== HİZALAMASIZ ===")
            rc = _run_proc(common + ["--out", os.path.join(run_dir, "unaligned.mp4"),
                                     "--no-align"], job, 70, 30)
            if rc != 0:
                raise RuntimeError(f"main.py (hizalamasız) hata ile bitti (kod {rc})")
        res = parse_summary(job["log"])
        res.update({
            "tur": "video", "tarih": time.strftime("%d.%m.%Y %H:%M"),
            "sure_sn": round(time.time() - job["baslangic"], 1),
            "referans_adi": job["meta"].get("referans_adi"),
            "kullanici_adi": job["meta"].get("kullanici_adi"),
        })
        with open(os.path.join(run_dir, "sonuc.json"), "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=2)
        with open(os.path.join(run_dir, "log.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(job["log"]))
        job["sonuc"] = result_payload(run_dir)
        job["durum"], job["asama"], job["ilerleme"] = "bitti", "Tamamlandı", 100
    except Exception as e:
        job["durum"], job["asama"] = "hata", f"Hata: {e}"
        job["log"].append(f"HATA: {e}")


def _live_worker(job, ref, st):
    run_dir = job["run_dir"]
    try:
        cmd = [sys.executable, "-u", "canli.py", "--ref", ref, "--model", MODEL,
               "--cam", str(int(st["kamera"])), "--back", str(st["tempo_toleransi"]),
               "--alpha", str(st["siluet_saydamlik"]),
               "--good-deg", str(st["yesil_esik"]), "--bad-deg", str(st["kirmizi_esik"]),
               "--run-dir", run_dir, "--no-open"]
        if not st["kamera_ayna"]:
            cmd.append("--no-mirror")
        if not st["siluet"]:
            cmd.append("--no-ghost")
        job["asama"] = "Canlı pencere açılıyor… Kendinizi görünce SPACE ile başlayın."
        proc = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1,
                                encoding="utf-8", errors="replace")
        job["proc"] = proc
        for line in proc.stdout:
            line = line.rstrip()
            if not line or NOISE.match(line) or "landmark_projection" in line:
                continue
            job["log"].append(line)
            job["log"] = job["log"][-400:]
            if line.startswith("[pose]"):
                _progress_from_line(line, job, 0, 20)
                job["asama"] = "Referans hazırlanıyor: " + job["asama"][0].lower() + job["asama"][1:]
            elif "Referansin pozlari" in line or "Referans videonun" in line:
                job["asama"], job["ilerleme"] = "Referans hazırlanıyor…", 5
            elif "Basladi" in line:
                job["asama"], job["ilerleme"] = "Canlı mod çalışıyor — hareketleri yapın", 20
            elif "Kayit:" in line:
                job["asama"], job["ilerleme"] = "Kayıt tamamlandı", 70
            elif "Tam analiz" in line:
                job["asama"], job["ilerleme"] = "Tam analiz (DTW + uzamsal hizalama) yapılıyor…", 75
        proc.wait()
        if not os.path.exists(os.path.join(run_dir, "ozet.json")):
            raise RuntimeError("Canlı mod tamamlanmadı (pencere erken kapatıldı ya da kamera "
                               "açılamadı). Tarayıcıda kamera açıksa kapatıp tekrar deneyin.")
        job["sonuc"] = result_payload(run_dir)
        job["durum"], job["asama"], job["ilerleme"] = "bitti", "Tamamlandı", 100
    except Exception as e:
        job["durum"], job["asama"] = "hata", f"{e}"
        job["log"].append(f"HATA: {e}")


def result_payload(run_dir):
    """Bir calistirma klasorunden ekranda gosterilecek sonuc."""
    p = lambda name: os.path.join(run_dir, name)
    out = {"klasor": os.path.abspath(run_dir), "id": os.path.basename(run_dir)}
    if os.path.exists(p("ozet.json")):                       # canli mod
        with open(p("ozet.json"), encoding="utf-8") as fh:
            oz = json.load(fh)
        lines = []
        if os.path.exists(p("analiz_log.txt")):
            with open(p("analiz_log.txt"), encoding="utf-8", errors="replace") as fh:
                lines = fh.read().splitlines()
        det = parse_summary(lines)
        meta = {}
        if os.path.exists(p("meta.json")):
            with open(p("meta.json"), encoding="utf-8") as fh:
                meta = json.load(fh)
        det.update({
            "tur": "canli", "referans_adi": meta.get("referans_adi"),
            "canli_uyum": oz.get("canli_uyum"),
            "uyum_hizali": oz.get("dtw_uyum", det.get("uyum_hizali")),
            "gecikme_sn": oz.get("ortalama_gecikme_sn"),
            "kayit_suresi_sn": oz.get("kayit_suresi_sn"),
            "tarih": time.strftime("%d.%m.%Y %H:%M", time.localtime(os.path.getmtime(p("ozet.json")))),
        })
        out["ozet"] = det
        out["videolar"] = {"ekran": file_url(p("canli_ekran.mp4")),
                           "hizali": file_url(p("aligned.mp4")),
                           "kayit": file_url(p("kullanici_kaydi.mp4"))}
    else:                                                    # video karsilastirma
        with open(p("sonuc.json"), encoding="utf-8") as fh:
            out["ozet"] = json.load(fh)
        out["videolar"] = {"hizali": file_url(p("aligned.mp4")),
                           "hizasiz": file_url(p("unaligned.mp4"))}
    out["gorseller"] = {"dtw": file_url(p("aligned_dtw.png")),
                        "ornek": file_url(p("aligned_example_frame.jpg"))}
    return out


def job_public(job):
    return {k: job[k] for k in ("id", "tur", "durum", "asama", "sonuc")} | {
        "ilerleme": round(job["ilerleme"]), "log": job["log"][-60:],
        "gecen_sn": round(time.time() - job["baslangic"])}


def busy_job():
    with JOBS_LOCK:
        for j in JOBS.values():
            if j["durum"] == "calisiyor":
                return j
    return None


# --------------------------------------------------------------------- rotalar
@app.get("/")
def index():
    return send_from_directory(WEB_DIR, "index.html")


@app.get("/web/<path:name>")
def web_static(name):
    return send_from_directory(WEB_DIR, name)


@app.get("/dosya/<path:rel>")
def serve_file(rel):
    top = rel.split("/", 1)[0]
    if top not in ("output", "videos", "docs"):
        abort(404)
    full = os.path.abspath(os.path.join(HERE, rel))
    if not full.startswith(os.path.abspath(HERE) + os.sep) or not os.path.isfile(full):
        abort(404)
    return send_from_directory(HERE, rel, conditional=True)


@app.get("/api/referanslar")
def api_refs():
    out = []
    if os.path.isdir(VIDEOS_DIR):
        for f in sorted(os.listdir(VIDEOS_DIR)):
            full = os.path.join(VIDEOS_DIR, f)
            if f.lower().endswith(".mp4") and not f.startswith("test_") and os.path.isfile(full):
                out.append({"id": f, "ad": REF_NAMES.get(f, os.path.splitext(f)[0]),
                            "sure": video_duration(full), "kapak": thumbnail(full),
                            "url": file_url(full)})
    return jsonify(out)


@app.route("/api/ayarlar", methods=["GET", "POST"])
def api_settings():
    if request.method == "POST":
        return jsonify(save_settings(request.get_json(force=True) or {}))
    return jsonify(load_settings())


def _save_upload(fs, prefix):
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    ext = os.path.splitext(fs.filename or "")[1].lower() or ".mp4"
    if ext not in (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"):
        ext = ".mp4"
    path = os.path.join(UPLOAD_DIR, f"{prefix}_{uuid.uuid4().hex[:8]}{ext}")
    fs.save(path)
    return path


def _resolve_ref(form, files):
    if "referans_dosya" in files and files["referans_dosya"].filename:
        f = files["referans_dosya"]
        return _save_upload(f, "ref"), f.filename
    rid = form.get("referans_id", "")
    full = os.path.join(VIDEOS_DIR, os.path.basename(rid))
    if rid and os.path.isfile(full):
        return full, REF_NAMES.get(rid, rid)
    return None, None


@app.post("/api/karsilastir")
def api_compare():
    if busy_job():
        return jsonify({"hata": "Başka bir işlem sürüyor, bitmesini bekleyin."}), 409
    ref, ref_name = _resolve_ref(request.form, request.files)
    if not ref:
        return jsonify({"hata": "Referans video seçin ya da yükleyin."}), 400
    uf = request.files.get("kullanici_dosya")
    if not uf or not uf.filename:
        return jsonify({"hata": "Kullanıcı videosu yükleyin ya da kameradan kaydedin."}), 400
    usr = _save_upload(uf, "kullanici")
    run_dir = os.path.join(RUNS_DIR, time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)
    job = new_job("video", run_dir, {"referans_adi": ref_name,
                                     "kullanici_adi": uf.filename or "webcam kaydı"})
    threading.Thread(target=_compare_worker, args=(job, ref, usr, load_settings()),
                     daemon=True).start()
    return jsonify({"id": job["id"]})


@app.post("/api/canli")
def api_live():
    if busy_job():
        return jsonify({"hata": "Başka bir işlem sürüyor, bitmesini bekleyin."}), 409
    ref, ref_name = _resolve_ref(request.form, request.files)
    if not ref:
        return jsonify({"hata": "Referans video seçin ya da yükleyin."}), 400
    if ref.startswith(UPLOAD_DIR):
        ref = prepare_video(ref)
    run_dir = os.path.join(LIVE_DIR, time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump({"referans_adi": ref_name}, fh, ensure_ascii=False)
    job = new_job("canli", run_dir, {})
    threading.Thread(target=_live_worker, args=(job, ref, load_settings()), daemon=True).start()
    return jsonify({"id": job["id"]})


@app.get("/api/is/<jid>")
def api_job(jid):
    job = JOBS.get(jid)
    if not job:
        abort(404)
    return jsonify(job_public(job))


@app.post("/api/is/<jid>/durdur")
def api_job_stop(jid):
    job = JOBS.get(jid)
    if job and job.get("proc") and job["durum"] == "calisiyor":
        job["proc"].terminate()
        job["durum"], job["asama"] = "hata", "Kullanıcı tarafından durduruldu"
    return jsonify({"ok": True})


@app.get("/api/gecmis")
def api_history():
    items = []
    for base, kind in ((RUNS_DIR, "video"), (LIVE_DIR, "canli")):
        if not os.path.isdir(base):
            continue
        for d in os.listdir(base):
            full = os.path.join(base, d)
            if os.path.exists(os.path.join(full, "sonuc.json")) or \
                    os.path.exists(os.path.join(full, "ozet.json")):
                try:
                    r = result_payload(full)
                    r["kaynak"] = kind
                    r["zaman"] = os.path.getmtime(full)
                    items.append(r)
                except Exception:
                    pass
    items.sort(key=lambda r: r["zaman"], reverse=True)
    return jsonify(items[:50])


@app.get("/api/gecmis/<kind>/<rid>")
def api_history_item(kind, rid):
    base = RUNS_DIR if kind == "video" else LIVE_DIR
    full = os.path.join(base, os.path.basename(rid))
    if not os.path.isdir(full):
        abort(404)
    return jsonify(result_payload(full))


@app.get("/api/ozet")
def api_overview():
    """Tanitim sayfasindaki sayilar icin: varsa son sonuclar."""
    return jsonify({"referans_sayisi": len([f for f in os.listdir(VIDEOS_DIR)
                                            if f.endswith(".mp4") and not f.startswith("test_")])
                    if os.path.isdir(VIDEOS_DIR) else 0})


def main():
    url = f"http://127.0.0.1:{PORT}"
    print(f"Arayuz: {url}  (kapatmak icin bu pencereyi kapatin)")
    if "--no-open" not in sys.argv:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    app.run(host="127.0.0.1", port=PORT, threaded=True, debug=False)


if __name__ == "__main__":
    main()
