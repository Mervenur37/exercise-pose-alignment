/* Hareket Hizalama — arayuz mantigi (cerceve yok, duz JavaScript) */
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const durum = {
  ayarlar: {}, referanslar: [],
  secim: { video: null, canli: null },       // secilen referans id'si ya da "yukle"
  refDosya: { video: null, canli: null },    // kullanicinin yukledigi referans dosyasi
  kulDosya: null,                            // kullanici videosu (File ya da Blob)
  kaynak: "dosya",
  akis: null, kaydedici: null, parcalar: [], kayitBas: 0, kayitSayac: null,
  isler: { video: null, canli: null },
};

const fmt = (v, ek = "", ond = 1) => (v === null || v === undefined || Number.isNaN(v)) ? "–"
  : Number(v).toLocaleString("tr-TR", { maximumFractionDigits: ond, minimumFractionDigits: ond }) + ek;
const yuzde = v => (v === null || v === undefined) ? "–" : "%" + fmt(v, "", 1);
const sure = s => { s = Math.max(0, Math.round(s)); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; };

function bildir(metin, ms = 2600) {
  const b = $("#bildirim"); b.textContent = metin; b.classList.remove("gizli");
  clearTimeout(bildir.t); bildir.t = setTimeout(() => b.classList.add("gizli"), ms);
}

async function api(yol, secenek = {}) {
  const r = await fetch(yol, secenek);
  let veri = null;
  try { veri = await r.json(); } catch { /* bos */ }
  if (!r.ok) throw new Error((veri && veri.hata) || `Sunucu hatası (${r.status})`);
  return veri;
}

/* ======================================================== gorunumler */
function gorunumAc(ad) {
  $("#tanitim").classList.toggle("gizli", ad !== "tanitim");
  $("#uygulama").classList.toggle("gizli", ad !== "uygulama");
  if (ad === "uygulama") { history.replaceState(null, "", "#uygulama"); if (!durum.referanslar.length) referanslariYukle(); }
  else history.replaceState(null, "", location.pathname);
  window.scrollTo(0, 0);
}

function sayfaAc(ad) {
  $$(".sayfa").forEach(s => s.classList.toggle("gizli", s.id !== "sayfa-" + ad));
  $$(".menu-ogesi[data-sayfa]").forEach(b => b.classList.toggle("aktif", b.dataset.sayfa === ad));
  if (ad === "gecmis") gecmisiYukle();
  if (ad !== "video") kamerayiKapat();
  window.scrollTo(0, 0);
}

$$("[data-ac]").forEach(b => b.addEventListener("click", () => gorunumAc(b.dataset.ac)));
$$(".menu-ogesi[data-sayfa]").forEach(b => b.addEventListener("click", () => sayfaAc(b.dataset.sayfa)));

/* tanitim: kaydirinca bolumleri belirgin yap */
const gozlemci = new IntersectionObserver(girdiler => {
  girdiler.forEach(g => { if (g.isIntersecting) { g.target.classList.add("gorundu"); gozlemci.unobserve(g.target); } });
}, { threshold: .15 });
$$(".bolum, .sayilar").forEach(el => gozlemci.observe(el));

/* ======================================================== referanslar */
async function referanslariYukle() {
  try { durum.referanslar = await api("/api/referanslar"); }
  catch (e) { durum.referanslar = []; bildir(e.message); }
  ["video", "canli"].forEach(grup => {
    const kutu = $(`[data-ref-grup="${grup}"]`);
    kutu.innerHTML = "";
    const sablon = $("#ref-kart-sablon");
    durum.referanslar.forEach((r, i) => {
      const kart = sablon.content.firstElementChild.cloneNode(true);
      const inp = $("input", kart);
      inp.name = "ref-" + grup; inp.value = r.id;
      if (r.kapak) $("img", kart).src = r.kapak; else $("img", kart).remove();
      $(".ref-sure", kart).textContent = r.sure ? sure(r.sure) : "";
      $(".ref-ad", kart).textContent = r.ad;
      kart.title = r.id;
      inp.addEventListener("change", () => { durum.secim[grup] = r.id; });
      if (i === 0 && !durum.secim[grup]) { inp.checked = true; durum.secim[grup] = r.id; }
      else if (durum.secim[grup] === r.id) inp.checked = true;
      kutu.appendChild(kart);
    });
    // kendi referansini yukle karti
    const yk = sablon.content.firstElementChild.cloneNode(true);
    yk.classList.add("ref-yukle");
    const yinp = $("input", yk); yinp.name = "ref-" + grup; yinp.value = "yukle";
    $("img", yk).remove();
    $(".ref-kapak", yk).insertAdjacentText("afterbegin", "+");
    $(".ref-ad", yk).textContent = durum.refDosya[grup] ? durum.refDosya[grup].name : "Kendi referansını yükle";
    const dosya = document.createElement("input");
    dosya.type = "file"; dosya.accept = "video/*"; dosya.hidden = true;
    yk.appendChild(dosya);
    yk.addEventListener("click", e => { if (e.target !== dosya) { e.preventDefault(); dosya.click(); } });
    dosya.addEventListener("change", () => {
      if (!dosya.files.length) return;
      durum.refDosya[grup] = dosya.files[0]; durum.secim[grup] = "yukle";
      yinp.checked = true; $(".ref-ad", yk).textContent = dosya.files[0].name;
    });
    if (durum.secim[grup] === "yukle") yinp.checked = true;
    kutu.appendChild(yk);
  });
}

function refFormaEkle(fd, grup) {
  if (durum.secim[grup] === "yukle") {
    if (!durum.refDosya[grup]) throw new Error("Referans video dosyası seçilmedi.");
    fd.append("referans_dosya", durum.refDosya[grup]);
  } else if (durum.secim[grup]) fd.append("referans_id", durum.secim[grup]);
  else throw new Error("Bir referans video seç.");
}

/* ======================================================== kullanici videosu */
$$("#kul-kaynak button").forEach(b => b.addEventListener("click", () => {
  durum.kaynak = b.dataset.k;
  $$("#kul-kaynak button").forEach(x => x.classList.toggle("aktif", x === b));
  $("#kul-dosya-alani").classList.toggle("gizli", durum.kaynak !== "dosya");
  $("#kul-kamera-alani").classList.toggle("gizli", durum.kaynak !== "kamera");
  if (durum.kaynak !== "kamera") kamerayiKapat();
}));

function kullaniciDosyasiAyarla(f, ad) {
  durum.kulDosya = f; durum.kulDosyaAd = ad || f.name;
  const v = $("#kul-onizleme");
  if (v.dataset.url) URL.revokeObjectURL(v.dataset.url);
  v.dataset.url = URL.createObjectURL(f); v.src = v.dataset.url; v.classList.remove("gizli");
  $(".birak-metin").innerHTML = `<b>${durum.kulDosyaAd}</b> seçildi — değiştirmek için <u>tıkla</u>`;
}
$("#kul-dosya").addEventListener("change", e => { if (e.target.files.length) kullaniciDosyasiAyarla(e.target.files[0]); });
const birak = $("#kul-birak");
["dragenter", "dragover"].forEach(t => birak.addEventListener(t, e => { e.preventDefault(); birak.classList.add("uzerinde"); }));
["dragleave", "drop"].forEach(t => birak.addEventListener(t, e => { e.preventDefault(); birak.classList.remove("uzerinde"); }));
birak.addEventListener("drop", e => { const f = e.dataTransfer.files[0]; if (f) kullaniciDosyasiAyarla(f); });

/* kamera kaydi (tarayicida) */
async function kamerayiAc() {
  try {
    durum.akis = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
    $("#kamera-goruntu").srcObject = durum.akis;
    $("#kamera-baslat").classList.add("gizli");
    $("#kayit-baslat").classList.remove("gizli");
    $("#kamera-ipucu").textContent = "Tüm vücudun kadrajda olacak şekilde dur.";
    $("#kamera-ipucu").classList.remove("hata");
  } catch (e) {
    $("#kamera-ipucu").textContent = "Kamera açılamadı: başka bir uygulama kullanıyor olabilir ya da izin verilmedi.";
    $("#kamera-ipucu").classList.add("hata");
  }
}
function kamerayiKapat() {
  if (durum.kaydedici && durum.kaydedici.state === "recording") durum.kaydedici.stop();
  if (durum.akis) { durum.akis.getTracks().forEach(t => t.stop()); durum.akis = null; }
  $("#kamera-goruntu").srcObject = null;
  $("#kamera-baslat").classList.remove("gizli");
  $("#kayit-baslat").classList.add("gizli"); $("#kayit-durdur").classList.add("gizli");
  $("#kayit-rozet").classList.add("gizli");
  clearInterval(durum.kayitSayac);
}
$("#kamera-baslat").addEventListener("click", kamerayiAc);
$("#kayit-baslat").addEventListener("click", () => {
  durum.parcalar = [];
  const tur = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm", "video/mp4"].find(t => MediaRecorder.isTypeSupported(t));
  durum.kaydedici = new MediaRecorder(durum.akis, tur ? { mimeType: tur, videoBitsPerSecond: 5e6 } : undefined);
  durum.kaydedici.ondataavailable = e => e.data.size && durum.parcalar.push(e.data);
  durum.kaydedici.onstop = () => {
    const blob = new Blob(durum.parcalar, { type: durum.kaydedici.mimeType || "video/webm" });
    if (blob.size < 1000) return;
    const ek = (blob.type.includes("mp4") ? "mp4" : "webm");
    const f = new File([blob], `kamera_kaydi.${ek}`, { type: blob.type });
    kamerayiKapat();
    $$("#kul-kaynak button")[0].click();
    kullaniciDosyasiAyarla(f, `Kamera kaydı (${sure((Date.now() - durum.kayitBas) / 1000)})`);
    bildir("Kayıt hazır. Önizlemeyi kontrol edip Karşılaştır'a bas.");
  };
  durum.kaydedici.start(500);
  durum.kayitBas = Date.now();
  $("#kayit-rozet").classList.remove("gizli");
  $("#kayit-baslat").classList.add("gizli"); $("#kayit-durdur").classList.remove("gizli");
  durum.kayitSayac = setInterval(() => { $("#kayit-sure").textContent = sure((Date.now() - durum.kayitBas) / 1000); }, 250);
});
$("#kayit-durdur").addEventListener("click", () => durum.kaydedici && durum.kaydedici.stop());

/* ======================================================== isler */
$("#karsilastir").addEventListener("click", async () => {
  const ipucu = $("#video-ipucu"); ipucu.classList.remove("hata"); ipucu.textContent = "";
  try {
    const fd = new FormData();
    refFormaEkle(fd, "video");
    if (!durum.kulDosya) throw new Error("Önce kendi videonu yükle ya da kameradan kaydet.");
    fd.append("kullanici_dosya", durum.kulDosya, durum.kulDosya.name || "kamera_kaydi.webm");
    $("#karsilastir").disabled = true;
    ipucu.textContent = "Videolar gönderiliyor…";
    const { id } = await api("/api/karsilastir", { method: "POST", body: fd });
    ipucu.textContent = "";
    isiIzle("video", id);
  } catch (e) { ipucu.textContent = e.message; ipucu.classList.add("hata"); $("#karsilastir").disabled = false; }
});

$("#canli-baslat").addEventListener("click", async () => {
  const ipucu = $("#canli-ipucu"); ipucu.classList.remove("hata"); ipucu.textContent = "";
  try {
    kamerayiKapat();
    const fd = new FormData();
    refFormaEkle(fd, "canli");
    $("#canli-baslat").disabled = true;
    const { id } = await api("/api/canli", { method: "POST", body: fd });
    isiIzle("canli", id);
  } catch (e) { ipucu.textContent = e.message; ipucu.classList.add("hata"); $("#canli-baslat").disabled = false; }
});

function isiIzle(tur, id) {
  durum.isler[tur] = id;
  const kutu = $(`[data-ilerleme="${tur}"]`);
  $(`[data-sonuc="${tur}"]`).classList.add("gizli");
  kutu.classList.remove("gizli");
  kutu.innerHTML = `
    <div class="ilerleme-ust"><span class="asama">Başlatılıyor…</span>
      <span><span class="gecen">0:00</span> <button class="btn btn-cizgi btn-kucuk durdur">Durdur</button></span></div>
    <div class="ilerleme-cubuk"><i></i></div>
    <details class="log"><summary>Ayrıntılı kayıt (log)</summary><pre></pre></details>`;
  $(".durdur", kutu).addEventListener("click", () => fetch(`/api/is/${id}/durdur`, { method: "POST" }));
  kutu.scrollIntoView({ behavior: "smooth", block: "center" });
  const dongu = async () => {
    let is;
    try { is = await api(`/api/is/${id}`); }
    catch { setTimeout(dongu, 1500); return; }
    $(".asama", kutu).textContent = is.asama;
    $(".gecen", kutu).textContent = sure(is.gecen_sn);
    const cubuk = $(".ilerleme-cubuk", kutu);
    cubuk.classList.toggle("belirsiz", tur === "canli" && is.ilerleme >= 20 && is.ilerleme < 70);
    $("i", cubuk).style.width = is.ilerleme + "%";
    const pre = $("pre", kutu), altta = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 8;
    pre.textContent = is.log.join("\n"); if (altta) pre.scrollTop = pre.scrollHeight;
    if (is.durum === "calisiyor") { setTimeout(dongu, 1000); return; }
    $(tur === "video" ? "#karsilastir" : "#canli-baslat").disabled = false;
    $(".durdur", kutu).remove();
    if (is.durum === "bitti") {
      kutu.classList.add("gizli");
      sonucuGoster(tur, is.sonuc);
    } else {
      cubuk.classList.remove("belirsiz");
      kutu.insertAdjacentHTML("beforeend", `<div class="hata-kutu">${is.asama}</div>`);
      $("details", kutu).open = true;
    }
  };
  dongu();
}

/* ======================================================== sonuc gosterimi */
function skorKarti(baslik, deger, alt, ana = false) {
  return `<div class="skor${ana ? " ana" : ""}"><small>${baslik}</small><b>${deger}</b>${alt ? `<em>${alt}</em>` : ""}</div>`;
}

function sonucuGoster(hedef, s) {
  const kutu = $(`[data-sonuc="${hedef}"]`);
  const o = s.ozet || {}, v = s.videolar || {}, g = s.gorseller || {};
  const canli = o.tur === "canli";
  let skorlar;
  if (canli) {
    skorlar = skorKarti("Tam analiz uyumu (DTW)", yuzde(o.uyum_hizali), "kayıttan sonra, hizalı", true)
      + skorKarti("Canlı uyum", yuzde(o.canli_uyum), "oynarken anlık ortalama")
      + skorKarti("Ortalama gecikme", fmt(o.gecikme_sn, " sn", 2), "referansa göre")
      + skorKarti("Kayıt süresi", o.kayit_suresi_sn ? sure(o.kayit_suresi_sn) : "–", "dk:sn");
  } else {
    const fark = (o.uyum_hizali != null && o.uyum_hizasiz != null) ? `hizasıza göre +${fmt(o.uyum_hizali - o.uyum_hizasiz)} puan` : "DTW + uzamsal hizalama";
    skorlar = skorKarti("Hizalı uyum", yuzde(o.uyum_hizali), fark, true)
      + skorKarti("Hizasız uyum", yuzde(o.uyum_hizasiz), "aynı kare numarası")
      + skorKarti("Ortalama açı farkı", fmt(o.aci_farki, "°"), "tüm uzuvlar")
      + skorKarti("Uyumlu uzuv oranı", yuzde(o.uyumlu_oran), "yeşil eşiğin altında");
  }
  const sekmeler = canli
    ? [["ekran", "Canlı ekran kaydı", v.ekran, "video"], ["hizali", "Hizalı sonuç", v.hizali, "video"],
       ["dtw", "DTW grafiği", g.dtw, "img"], ["ornek", "Örnek kare", g.ornek, "img"]]
    : [["hizali", "Hizalı sonuç", v.hizali, "video"], ["hizasiz", "Hizasız (karşılaştırma)", v.hizasiz, "video"],
       ["dtw", "DTW grafiği", g.dtw, "img"], ["ornek", "Örnek kare", g.ornek, "img"]];
  const mevcut = sekmeler.filter(x => x[2]);
  const maxFark = Math.max(60, ...(o.en_cok_fark || []).map(f => f.derece));
  const farklar = (o.en_cok_fark || []).map(f => {
    const renk = f.derece < (durum.ayarlar.yesil_esik || 15) ? "var(--yesil)" : f.derece < (durum.ayarlar.kirmizi_esik || 30) ? "var(--sari)" : "var(--kirmizi)";
    return `<li><div class="fark-satir"><span>${f.ad}</span><b>${fmt(f.derece, "°")}</b></div>
      <div class="bar"><i style="width:${100 * f.derece / maxFark}%;background:${renk}"></i></div></li>`;
  }).join("") || `<li class="ipucu">Bilgi yok</li>`;
  const bilgi = [
    ["Tarih", o.tarih], ["Referans", o.referans_adi], ["Kullanıcı", o.kullanici_adi],
    ["Ölçek (kullanıcı/ref.)", o.olcek != null ? fmt(o.olcek, "", 2) : null],
    ["Aynalı referans", o.olcek != null ? (o.aynali ? "Evet" : "Hayır") : null],
    ["İşlem süresi", o.sure_sn ? sure(o.sure_sn) : null],
  ].filter(x => x[1]).map(([a, b]) => `<dt>${a}</dt><dd>${b}</dd>`).join("");

  kutu.innerHTML = `
    <div class="sonuc-ust"><h2>Sonuçlar</h2><span>${s.id || ""}</span></div>
    <div class="skorlar">${skorlar}</div>
    <div class="sonuc-govde">
      <div class="kart">
        <div class="sekmeler">${mevcut.map((x, i) => `<button data-s="${x[0]}" class="${i ? "" : "aktif"}">${x[1]}</button>`).join("")}</div>
        <div class="sekme-icerik"></div>
      </div>
      <div>
        <div class="kart"><div class="kart-baslik">En çok farklı uzuvlar</div><ul class="fark-listesi">${farklar}</ul></div>
        <div class="kart yan-bilgi"><div class="kart-baslik">Bilgi</div><dl>${bilgi}</dl>
          <div class="yol">Klasör: <span class="kopyala" title="Kopyala">${s.klasor || ""}</span></div></div>
      </div>
    </div>`;
  const icerik = $(".sekme-icerik", kutu);
  const goster = anahtar => {
    const x = mevcut.find(m => m[0] === anahtar); if (!x) { icerik.innerHTML = `<p class="bos">Bu çıktı üretilmedi.</p>`; return; }
    const ad = x[2].split("?")[0].split("/").pop();
    icerik.innerHTML = (x[3] === "video" ? `<video src="${x[2]}" controls playsinline preload="metadata"></video>` : `<img src="${x[2]}" alt="${x[1]}">`)
      + `<a class="indir" href="${x[2]}" download="${ad}">İndir (${ad})</a>`;
    $$(".sekmeler button", kutu).forEach(b => b.classList.toggle("aktif", b.dataset.s === anahtar));
  };
  $$(".sekmeler button", kutu).forEach(b => b.addEventListener("click", () => goster(b.dataset.s)));
  if (mevcut.length) goster(mevcut[0][0]); else icerik.innerHTML = `<p class="bos">Çıktı bulunamadı.</p>`;
  const yol = $(".kopyala", kutu);
  yol.addEventListener("click", () => navigator.clipboard && navigator.clipboard.writeText(yol.textContent).then(() => bildir("Klasör yolu kopyalandı")));
  kutu.classList.remove("gizli");
  kutu.scrollIntoView({ behavior: "smooth", block: "start" });
}

/* ======================================================== gecmis */
async function gecmisiYukle() {
  const tb = $("#gecmis-tablo tbody"); tb.innerHTML = "";
  let liste = [];
  try { liste = await api("/api/gecmis"); } catch (e) { bildir(e.message); }
  $("#gecmis-bos").classList.toggle("gizli", liste.length > 0);
  liste.forEach(s => {
    const o = s.ozet || {};
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${o.tarih || ""}</td>
      <td><span class="rozet ${s.kaynak}">${s.kaynak === "canli" ? "Canlı" : "Video"}</span></td>
      <td>${o.referans_adi || "–"}</td><td><b>${yuzde(o.uyum_hizali)}</b></td>
      <td>${s.kaynak === "canli" ? "canlı " + yuzde(o.canli_uyum) : yuzde(o.uyum_hizasiz)}</td>
      <td><button class="btn btn-cizgi btn-kucuk">Aç</button></td>`;
    tr.addEventListener("click", () => sonucuGoster("gecmis", s));
    tb.appendChild(tr);
  });
}
$("#gecmis-yenile").addEventListener("click", gecmisiYukle);

/* ======================================================== ayarlar */
const cekmece = $("#ayarlar"), perde = $("#perde");
const VARSAYILAN = { ayna: "auto", siluet: true, siluet_saydamlik: 0.35, hizasiz_uret: true, yesil_esik: 15,
                     kirmizi_esik: 30, kamera: 0, kamera_ayna: true, tempo_toleransi: 1.5 };
function ayarlariFormaYaz(a) {
  $$("[name]", cekmece).forEach(el => {
    if (!(el.name in a)) return;
    if (el.type === "checkbox") el.checked = !!a[el.name]; else el.value = a[el.name];
    const out = el.parentElement.querySelector("output"); if (out) out.textContent = el.value;
  });
}
function formdanAyarlar() {
  const a = {};
  $$("[name]", cekmece).forEach(el => { a[el.name] = el.type === "checkbox" ? el.checked : (el.type === "range" ? Number(el.value) : el.value); });
  a.kamera = Number(a.kamera);
  return a;
}
function ayarOzetiniYaz() {
  const a = durum.ayarlar;
  $("#ayar-ozeti").innerHTML = `Eşikler: ${a.yesil_esik}° / ${a.kirmizi_esik}°<br>Siluet: ${a.siluet ? "açık" : "kapalı"} · Ayna: ${{ auto: "otomatik", yes: "evet", no: "hayır" }[a.ayna] || a.ayna}`;
  $("#canli-ayar-cipleri").innerHTML = `<span class="cip">Kamera ${a.kamera}</span>
    <span class="cip">${a.kamera_ayna ? "Ayna görüntü" : "Normal görüntü"}</span>
    <span class="cip">Siluet ${a.siluet ? "açık" : "kapalı"}</span>
    <span class="cip">Tempo toleransı ${fmt(a.tempo_toleransi, " sn")}</span>
    <button class="cip-btn" id="cip-ayar">Değiştir</button>`;
  $("#cip-ayar").addEventListener("click", ayarlariAc);
}
function ayarlariAc() { ayarlariFormaYaz(durum.ayarlar); cekmece.classList.add("acik"); perde.classList.remove("gizli"); cekmece.setAttribute("aria-hidden", "false"); }
function ayarlariKapat() { cekmece.classList.remove("acik"); perde.classList.add("gizli"); cekmece.setAttribute("aria-hidden", "true"); }
$("#ayarlar-ac").addEventListener("click", ayarlariAc);
$("#ayarlar-kapat").addEventListener("click", ayarlariKapat);
perde.addEventListener("click", ayarlariKapat);
document.addEventListener("keydown", e => { if (e.key === "Escape") ayarlariKapat(); });
$$("input[type=range]", cekmece).forEach(r => r.addEventListener("input", () => { r.parentElement.querySelector("output").textContent = r.value; }));
$("#ayarlar-varsayilan").addEventListener("click", () => ayarlariFormaYaz(VARSAYILAN));
$("#ayarlar-kaydet").addEventListener("click", async () => {
  const a = formdanAyarlar();
  if (a.kirmizi_esik <= a.yesil_esik) { bildir("Kırmızı eşik, yeşil eşikten büyük olmalı."); return; }
  try {
    durum.ayarlar = await api("/api/ayarlar", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(a) });
    ayarOzetiniYaz(); ayarlariKapat(); bildir("Ayarlar kaydedildi");
  } catch (e) { bildir(e.message); }
});

/* ======================================================== baslangic */
(async function baslat() {
  try { durum.ayarlar = await api("/api/ayarlar"); } catch { durum.ayarlar = { ...VARSAYILAN }; }
  ayarOzetiniYaz();
  if (location.hash === "#uygulama") gorunumAc("uygulama");
})();
