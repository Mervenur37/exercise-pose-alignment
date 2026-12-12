# AI asistanı için proje notu (Antigravity / başka bir kod asistanı)

Bu dosya, projeyi devralan bir yapay zekâ kod asistanının projeyi hızlıca anlaması
ve **arayüzü bozmadan düzenlemesi** için yazılmıştır.

## 1. Proje nedir?

ESOGÜ Bilgisayar Mühendisliği, **Image Processing dersi dönem projesi**.
Hocanın brief'i: `docs/proje_brief.docx`.

Bir **referans hareket videosu** ile aynı hareketleri yapan bir **kullanıcı videosu**
alınır. İkisi **zamansal** (DTW) ve **uzamsal** (pelvis merkezleme + gövde ölçekleme)
olarak hizalanır, referans iskelet (ve saydam siluet) kullanıcının videosu üzerine
bindirilir. Farklı uzuvlar renklerle gösterilir.

Hocanın zorunlu şartları (bunlar bozulmamalı):
- İki hizalama aşaması da olmalı: **zamansal (DTW)** + **uzamsal (tüm vücuda tek dönüşüm)**.
- Uzuvlar tek tek kaydırılmamalı (farkları gizler).
- Referans poz **kullanıcının video koordinatlarına** taşınıp çizilmeli.
- Hizalamasız bir örnek de gösterilebilmeli (`--no-align`).
- Komut satırından çalıştırılabilir kaynak kod + README teslim edilecek.

## 2. Dosya yapısı

```
yoga_align/
├── main.py      # CLI giriş noktası: poz -> hizalama -> çizim -> çıktılar
├── pose.py      # MediaPipe Pose Landmarker, düşük güven temizleme, yumuşatma, cache
├── align.py     # uzamsal hizalama, eğim sınırlı DTW (numba; yedek: tslearn), uzuv fark ölçümü, skor
├── render.py    # OpenCV çizimleri (video İÇİNE gömülen iskelet, panel, etiketler)
├── app.py       # Gradio web arayüzü  <-- ARAYÜZ DÜZENLEMESİ BURADA
├── canli.py     # canlı webcam modu (OpenCV tam ekran; kayan pencere eşleştirme; sonda main.py ile tam analiz)
├── baslat_canli.bat  # Windows: canlı modu başlatır (referans seçtirir)
├── requirements.txt
├── README.md                    # İngilizce, teslim edilecek README
├── Yoga_Alignment_Colab.ipynb   # Colab notebook (kod dosyalarını %%writefile ile içerir)
├── videos/
│   ├── referans_video_kisa.mp4  # referans 1: sabah sporu, 80 sn, 8 egzersiz ("evde fit")
│   ├── durus_referans_1dk.mp4   # referans 2: duruş egzersizleri, 53 sn, sadece önden çekimler
│   ├── test_ref.mp4             # hızlı test: referansın ilk 30 sn'si
│   ├── test_user_slow_small.mp4 # yapay kullanıcı: yavaşlatılmış + küçültülmüş + kaydırılmış
│   ├── test_user_mirrored.mp4   # yapay kullanıcı: aynalanmış (ayna algılama testi)
│   └── sahte_testler/           # referans_video_kisa.mp4'ten üretilmiş 4 test (hocanın test durumları)
│       ├── test_kullanici_1_yavas.mp4       # 25-50 sn %70 hız, 1.5 sn duraklama, sonra 1.25x
│       ├── test_kullanici_2_uzak_kenar.mp4  # kişi %60 boyutta, sol altta
│       ├── test_kullanici_3_hatali.mp4      # 10-20 sn: yana eğilme yerine hareketsiz duruyor
│       └── test_kullanici_4_zor_an.mp4      # 30-36 sn gövde kapatılmış, 60-66 sn bulanık
├── models/                      # pose_landmarker_full.task buraya indirilmeli (aşağıya bakın)
└── docs/                        # brief, ekran görüntüleri, örnek çıktılar
```

## 3. Arayüz (app.py) nasıl çalışıyor?

- **Gradio 6** kullanılıyor. Gradio 6'da `theme` ve `css`, `gr.Blocks()`'a değil
  **`launch()`'a** verilir. Bunu `launch_app()` fonksiyonu sürüme göre otomatik yapıyor.
  Arayüzü her zaman `launch_app()` ile başlatın.
- Görünüm: `THEME` (gr.themes.Soft, indigo/teal) + `CSS` string'i + HTML blokları
  (`HERO_HTML`, `EMPTY_HTML`, `LEGEND_HTML`, `_step()`, `_summary_html()`).
- "Karşılaştır" butonu `compare()` generator'ını çağırır. Bu fonksiyon:
  1. Girdileri `prepare_video()` ile H.264 / 30 fps mp4'e çevirir (webcam webm ve
     telefon videoları için gerekli).
  2. `main.py`'yi **subprocess** ile çalıştırır (önce hizalamalı, isteğe bağlı olarak
     hizalamasız). Çıktıyı satır satır okuyup ilerleme mesajına çevirir.
  3. Sırayla şunları `yield` eder (**sıra ve sayı değişmemeli**, `btn.click` outputs ile eşleşir):
     `summary_html, aligned_video, unaligned_video, dtw_png, example_jpg, log_text`
- Çıktılar `output/runs/<zaman damgası>/` klasörüne yazılır.

### Düzenlerken dikkat
- `compare()` imzası / yield sırası değişirse `btn.click(... outputs=[...])` da güncellenmeli.
- `_summary_html()` sonuçları `main.py`'nin yazdığı log satırlarından **regex ile**
  çıkarıyor ("Ortalama uyum skoru: X %", "kullanici kare A = referans kare B",
  "olcek X", "AYNALI"). `main.py` çıktı metinlerini değiştirirsen regex'leri de güncelle.
- Video içindeki yazılar/iskelet `render.py`'de OpenCV ile çiziliyor (İngilizce ve
  ASCII: `cv2.putText` Türkçe karakter çizemez). Web arayüzündeki metinler Türkçe olabilir.
- Hizalama mantığına (`align.py`) ve `main.py` CLI parametrelerine dokunma; README ve
  rapor bunlara dayanıyor.

## 4. Yerelde çalıştırma (Windows)

Python **3.10–3.12** önerilir (MediaPipe desteği).

**Önemli:** Proje klasörünün yolunda Türkçe/özel karakter olmamalı (ör. `Masaüstü`).
OpenCV (`VideoCapture`, `VideoWriter`, `imwrite`) Windows'ta böyle yollarda dosya açamıyor.
Önerilen konum: `C:\Users\<kullanıcı>\PycharmProjects\yoga_align` (OneDrive dışı).

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
mkdir models
curl -L -o models\pose_landmarker_full.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
```

`ffmpeg` ayrıca kurulmak zorunda değil: sistemde yoksa `imageio-ffmpeg` paketinin
getirdiği kullanılır (`main.find_ffmpeg()`).

Kısayol: `kurulum.bat` (bir kere) ve `baslat.bat` (arayüzü açar) çift tıklanarak da çalışır.

Arayüz:
```powershell
python app.py            # http://127.0.0.1:7860
python app.py --share    # geçici herkese açık link
```

Hızlı test (CLI, ~1-2 dk):
```powershell
python main.py --ref videos/test_ref.mp4 --user videos/test_user_slow_small.mp4 --out output/test.mp4
```
Beklenen: ortalama uyum ~%98, örnek eşleşme ~ "kullanici kare 733 = referans kare 554",
ölçek ~0.65. `--no-align` ile ~%75.

## 5. Sahte test sonuçları (referans_video_kisa.mp4 ile)

| Test | Sonuç |
|---|---|
| 1 yavaş | kullanıcı kare 1815 -> referans 1492 (beklenen ~1496), uyum ~%98.6 |
| 2 uzak/kenar | ölçek 0.60 (beklenen 0.60), uyum ~%99 |
| 3 hatalı | hareketsiz bölüm uyum ~%81 (diğer bölümler ~%99); eğim sınırı olmadan ~%99'du (fark gizleniyordu) |
| 4 zor an | kapalı bölüm ~%80, bulanık bölüm ~%92, normal ~%99.6 |

## 6. Durum

- [x] Kod + CLI + README + Colab notebook, Colab'de test edildi (Tasks API çalışıyor)
- [x] Gradio arayüzü (yükleme + webcam), sade "laboratuvar aracı" tasarımı, sonuç tablosu
- [x] GitHub reposu: `exercise-pose-alignment`
- [x] Canlı webcam modu (canli.py), videoyu kamera gibi kullanarak test edildi
- [ ] Gerçek kullanıcı videoları (normal / yavaş / uzakta-kenarda / bilerek hatalı)
- [ ] 1 sayfalık rapor (`docs/proje_brief.docx` içindeki şablon)
- [ ] ~5 dk sunum + kısa demo videosu
