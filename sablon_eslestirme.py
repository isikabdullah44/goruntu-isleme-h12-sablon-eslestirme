"""
Goruntu Isleme - Hafta 12: Sablon Eslestirme (Template Matching)

Kurulum:     pip install -r requirements.txt
Calistirma:  python sablon_eslestirme.py

Veri seti veri/ klasorunde (hocanin paylastigi template_matching_veri_seti.zip).
Sonuc gorselleri ve videolar sonuclar/ klasorune, butun tablolar sonuclar/rapor.md dosyasina yazilir.
"""

import json
import math
import os
import time

import cv2
import numpy as np

VERI = "veri"
SONUC = "sonuclar"
CIZGI_X = 480  # sayim cizgisi
BANT_HIZI = 6  # piksel / kare (BENIOKU.txt)

rapor = []


def yaz(satir=""):
    print(satir)
    rapor.append(satir)


# ---------------------------------------------------------------- yardimci fonksiyonlar


def oku_gri(ad):
    img = cv2.imread(os.path.join(VERI, ad), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(os.path.join(VERI, ad))
    return img


def json_oku(ad):
    with open(os.path.join(VERI, ad), encoding="utf-8") as f:
        return json.load(f)


def goster(skor):
    """skor haritasini 0-255 araligina olcekler (sadece gorsellestirme icin)"""
    s = skor.astype(np.float64)
    mn, mx = s.min(), s.max()
    if mx <= mn:
        return np.zeros(s.shape, np.uint8)
    return np.uint8(255 * (s - mn) / (mx - mn))


def etiket(img, yazi):
    out = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(out, (0, 0), (out.shape[1] - 1, 22), (0, 0, 0), -1)
    cv2.putText(out, yazi, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def yerel_tepeler(skor, alt_esik):
    """skor >= alt_esik olan ve 9x9 komsulugunda en buyuk olan noktalar: [(x, y, skor), ...] (sol ust kose)"""
    yerel = cv2.dilate(skor, np.ones((9, 9), np.uint8))
    ys, xs = np.where((skor >= alt_esik) & (skor >= yerel))
    return [(int(x), int(y), float(skor[y, x])) for x, y in zip(xs, ys)]


def nms(adaylar, esik, tw, th, ortusme=0.3):
    """esigi gecen adaylari cv2.dnn.NMSBoxes ile seyreltir. Donus: [(merkez_x, merkez_y, skor), ...]"""
    secili = [a for a in adaylar if a[2] >= esik]
    if not secili:
        return []
    kutular = [[a[0], a[1], tw, th] for a in secili]
    skorlar = [a[2] for a in secili]
    idx = np.array(cv2.dnn.NMSBoxes(kutular, skorlar, esik, ortusme)).flatten()
    return [(secili[i][0] + tw // 2, secili[i][1] + th // 2, secili[i][2]) for i in idx]


def beklenen_durum(cep):
    """dogru cevap dosyasindaki cebi rapordaki dort duruma cevirir"""
    if cep["durum"] == "bos":
        return "bos"
    if cep["durum"] == "kusurlu":
        return "kusurlu"
    if "aci_derece" in cep:
        return "ters/egik"
    return "dogru"


def en_yakin_cep(x, y, cepler):
    cep = min(cepler, key=lambda c: math.hypot(c["merkez_xy"][0] - x, c["merkez_xy"][1] - y))
    return cep, math.hypot(cep["merkez_xy"][0] - x, cep["merkez_xy"][1] - y)


def medyan_sure(f, tekrar):
    sureler = []
    for _ in range(tekrar):
        t0 = time.perf_counter()
        f()
        sureler.append((time.perf_counter() - t0) * 1000)
    return float(np.median(sureler))


# ---------------------------------------------------------------- 1) fiksturde tek parca, 6 yontem

YONTEMLER = [
    ("TM_SQDIFF", cv2.TM_SQDIFF),
    ("TM_SQDIFF_NORMED", cv2.TM_SQDIFF_NORMED),
    ("TM_CCORR", cv2.TM_CCORR),
    ("TM_CCORR_NORMED", cv2.TM_CCORR_NORMED),
    ("TM_CCOEFF", cv2.TM_CCOEFF),
    ("TM_CCOEFF_NORMED", cv2.TM_CCOEFF_NORMED),
]


def madde1():
    renkli = cv2.imread(os.path.join(VERI, "fikstur_A.png"))
    gri = cv2.cvtColor(renkli, cv2.COLOR_BGR2GRAY)
    sablon = oku_gri("sablon_parca.png")
    th, tw = sablon.shape
    cepler = json_oku("fikstur_A_dogru_cevap.json")["cepler"]

    yaz("## 1. Fikstürde tek parça bulma (fikstur_A, 6 yöntem)")
    yaz()
    yaz("En iyi konum: SQDIFF yöntemlerinde en küçük, diğerlerinde en büyük skor. "
        "Bulunan merkez doğru yönlü dolu bir cebin merkezine 10 pikselden yakınsa sonuç doğru sayıldı.")
    yaz()
    yaz("| # | Yöntem | Bulunan merkez | En yakın cep | Sonuç |")
    yaz("|---|---|---|---|---|")

    paneller = []
    isaretli = renkli.copy()
    for i, (ad, yontem) in enumerate(YONTEMLER):
        skor = cv2.matchTemplate(gri, sablon, yontem)
        _, _, min_yer, max_yer = cv2.minMaxLoc(skor)
        kucuk_iyi = yontem in (cv2.TM_SQDIFF, cv2.TM_SQDIFF_NORMED)
        yer = min_yer if kucuk_iyi else max_yer
        cx, cy = yer[0] + tw // 2, yer[1] + th // 2
        cep, d = en_yakin_cep(cx, cy, cepler)
        durum = beklenen_durum(cep)
        dogru = d <= 10 and durum == "dogru"

        renk = (0, 200, 0) if dogru else (0, 0, 255)
        harita = cv2.cvtColor(goster(skor), cv2.COLOR_GRAY2BGR)
        cv2.circle(harita, yer, 10, renk, 2)
        paneller.append(etiket(harita, f"{i + 1}) {ad} ({'min' if kucuk_iyi else 'max'}): {'dogru' if dogru else 'YANLIS'}"))
        cv2.rectangle(isaretli, yer, (yer[0] + tw, yer[1] + th), renk, 2)
        cv2.putText(isaretli, str(i + 1), (yer[0] + 3, yer[1] + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, renk, 2)

        cep_yazi = f"satır {cep['satir']}, sütun {cep['sutun']} ({durum}), {d:.0f} px uzakta"
        yaz(f"| {i + 1} | {ad} | ({cx}, {cy}) | {cep_yazi} | {'doğru' if dogru else 'yanlış'} |")

    izgara = np.vstack([np.hstack(paneller[0:3]), np.hstack(paneller[3:6])])
    cv2.imwrite(os.path.join(SONUC, "m1_skor_haritalari.png"), izgara)
    cv2.imwrite(os.path.join(SONUC, "m1_bulunan_konumlar.png"), isaretli)
    yaz()
    yaz("Görseller: `m1_skor_haritalari.png` (altı skor haritası yan yana), `m1_bulunan_konumlar.png`.")
    yaz()


# ---------------------------------------------------------------- 2) fikstur doluluk kontrolu


def disk_ortalama(gri, cx, cy, r):
    yy, xx = np.ogrid[: gri.shape[0], : gri.shape[1]]
    return float(gri[(xx - cx) ** 2 + (yy - cy) ** 2 <= r * r].mean())


def halka_ortalama(gri, cx, cy, r1, r2):
    yy, xx = np.ogrid[: gri.shape[0], : gri.shape[1]]
    d2 = (xx - cx) ** 2 + (yy - cy) ** 2
    return float(gri[(d2 >= r1 * r1) & (d2 <= r2 * r2)].mean())


def bos_mu(gri, cx, cy):
    """Bos cep koyu, parca takili cep acik. Mutlak parlaklik fikstur_B'de ise yaramaz: vinyet koselerdeki
    dolu cepleri ortadaki bos ceplerden daha koyu yapiyor. Bu yuzden cebin ortalamasi cevresindeki fikstur
    plakasinin ortalamasina bolunur; isik ikisini ayni oranda degistirdigi icin oran isiktan bagimsizdir.
    Bos cepte oran yaklasik 0.5, dolu cepte 1'in uzerinde; 0.75 aradaki sinir."""
    return disk_ortalama(gri, cx, cy, 25) / halka_ortalama(gri, cx, cy, 42, 52) < 0.75


def delik_var(gri, cx, cy):
    """parcanin ortasindaki koyu delik var mi: merkez, parcanin acik halkasindan belirgin koyu olmali"""
    return disk_ortalama(gri, cx, cy, 3) < 0.6 * halka_ortalama(gri, cx, cy, 14, 22)


def dondur(sablon, aci):
    h, w = sablon.shape
    M = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), aci, 1.0)
    return cv2.warpAffine(sablon, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def en_iyi_aci(gri, sablon, cx, cy, yaricap=50):
    """cep cevresinde sablonu -180..178 derece arasinda 2'ser derece dondurerek arar.
    Donus: (en iyi aci, en iyi skor, 0 derecedeki skor)"""
    roi = gri[max(cy - yaricap, 0): cy + yaricap + 1, max(cx - yaricap, 0): cx + yaricap + 1]
    en_aci, en_skor, s0 = 0, -1.0, -1.0
    for aci in range(-180, 180, 2):
        s = float(cv2.matchTemplate(roi, dondur(sablon, aci), cv2.TM_CCOEFF_NORMED).max())
        if aci == 0:
            s0 = s
        if s > en_skor:
            en_aci, en_skor = aci, s
    return en_aci, en_skor, s0


def cep_durumlari(gri, sablon, cepler, esik):
    """1) TM_CCOEFF_NORMED + esik + NMSBoxes ile butun parcalar bulunur.
    2) Her cep: cevresindeki plakaya gore koyuysa bos. Yakininda tespit varsa ve dondurmek skoru belirgin artirmiyorsa
       parca dogru yonlu; ortasinda delik yoksa kusurlu. Tespit yoksa dondurulmus sablonla aranir:
       esigi gecen bir aci varsa ters/egik, yoksa kusurlu."""
    th, tw = sablon.shape
    skor = cv2.matchTemplate(gri, sablon, cv2.TM_CCOEFF_NORMED)
    tespitler = nms(yerel_tepeler(skor, esik), esik, tw, th)
    sonuclar = []
    for cep in cepler:
        cx, cy = cep["merkez_xy"]
        if bos_mu(gri, cx, cy):
            sonuclar.append({"durum": "bos", "aci": None})
            continue
        yakin = [t for t in tespitler if math.hypot(t[0] - cx, t[1] - cy) <= 15]
        aci, s_aci, s0 = en_iyi_aci(gri, sablon, cx, cy)
        dondurunce_iyilesiyor = abs(aci) >= 4 and s_aci - s0 > 0.03
        if yakin and not dondurunce_iyilesiyor:
            px, py = yakin[0][0], yakin[0][1]
            sonuclar.append({"durum": "dogru" if delik_var(gri, px, py) else "kusurlu", "aci": None})
        elif s_aci >= esik:
            sonuclar.append({"durum": "ters/egik", "aci": aci})
        else:
            sonuclar.append({"durum": "kusurlu", "aci": None})
    return sonuclar, len(tespitler)


RENKLER = {"dogru": (0, 200, 0), "bos": (160, 160, 160), "ters/egik": (0, 140, 255), "kusurlu": (0, 0, 255)}


def madde2():
    yaz("## 2. Fikstür doluluk kontrolü (TM_CCOEFF_NORMED + eşik + NMSBoxes)")
    yaz()
    sablon = oku_gri("sablon_parca.png")
    for ad in ("A", "B"):
        renkli = cv2.imread(os.path.join(VERI, f"fikstur_{ad}.png"))
        gri = cv2.cvtColor(renkli, cv2.COLOR_BGR2GRAY)
        cepler = json_oku(f"fikstur_{ad}_dogru_cevap.json")["cepler"]
        beklenen = [beklenen_durum(c) for c in cepler]

        sonuc_esik = {}
        for esik in (0.6, 0.8):
            sonuclar, n_tespit = cep_durumlari(gri, sablon, cepler, esik)
            sonuc_esik[esik] = (sonuclar, n_tespit)
            cizim = renkli.copy()
            for cep, s in zip(cepler, sonuclar):
                cx, cy = cep["merkez_xy"]
                cv2.circle(cizim, (cx, cy), 36, RENKLER[s["durum"]], 3)
                yazi = s["durum"] + (f" {s['aci']}" if s["aci"] is not None else "")
                cv2.putText(cizim, yazi, (cx - 34, cy + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.4, RENKLER[s["durum"]], 1, cv2.LINE_AA)
            cv2.imwrite(os.path.join(SONUC, f"m2_fikstur_{ad}_esik_{esik}.png"), cizim)

        yaz(f"### fikstur_{ad}")
        yaz()
        yaz("| Cep (satır, sütun) | Doğru cevap | Eşik 0,6 | Eşik 0,8 |")
        yaz("|---|---|---|---|")
        for i, cep in enumerate(cepler):
            hucreler = []
            for esik in (0.6, 0.8):
                s = sonuc_esik[esik][0][i]
                yazi = s["durum"] + (f" ({s['aci']}°)" if s["aci"] is not None else "")
                hucreler.append(yazi + ("" if s["durum"] == beklenen[i] else " ✗"))
            gercek = beklenen[i] + (f" ({cep['aci_derece']}°)" if "aci_derece" in cep else "")
            yaz(f"| ({cep['satir']}, {cep['sutun']}) | {gercek} | {hucreler[0]} | {hucreler[1]} |")
        yaz()
        for esik in (0.6, 0.8):
            sonuclar, n_tespit = sonuc_esik[esik]
            dogru_sayisi = sum(s["durum"] == b for s, b in zip(sonuclar, beklenen))
            dogru_yonlu = sum(s["durum"] == "dogru" for s in sonuclar)
            yaz(f"- Eşik {esik}: NMS sonrası {n_tespit} tespit, {dogru_yonlu} cep doğru yönlü dolu bulundu "
                f"(dosyada {sum(b == 'dogru' for b in beklenen)}), 24 cepten {dogru_sayisi} tanesinin durumu doğru cevapla aynı.")
        yaz(f"- Görseller: `m2_fikstur_{ad}_esik_0.6.png`, `m2_fikstur_{ad}_esik_0.8.png`")
        yaz()


# ---------------------------------------------------------------- 3) kendi SSD ve NCC fonksiyonlarimiz


def pencere_toplami(a, h, w):
    """her h x w penceredeki degerlerin toplami (integral goruntu ile)"""
    s = np.pad(a, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return s[h:, w:] - s[:-h, w:] - s[h:, :-w] + s[:-h, :-w]


def capraz_terim(img, tpl):
    """her konum icin toplam(pencere * sablon). Sablonun her pikseli icin goruntunun kaydirilmis
    hali o pikselin degeriyle carpilip toplanir; bellekte buyuk ara dizi olusmaz."""
    H, W = img.shape
    h, w = tpl.shape
    out = np.zeros((H - h + 1, W - w + 1))
    for k in range(h):
        for m in range(w):
            out += tpl[k, m] * img[k: k + H - h + 1, m: m + W - w + 1]
    return out


def my_ssd(img, tpl):
    """SSD(x, y) = toplam (I - T)^2 = toplam I^2 - 2 toplam I*T + toplam T^2  (OpenCV TM_SQDIFF)"""
    img = img.astype(np.float64)
    tpl = tpl.astype(np.float64)
    h, w = tpl.shape
    return pencere_toplami(img * img, h, w) - 2 * capraz_terim(img, tpl) + (tpl * tpl).sum()


def my_ncc(img, tpl):
    """NCC(x, y) = toplam (I - ort(I)) (T - ort(T)) / sqrt(toplam (I - ort(I))^2 * toplam (T - ort(T))^2)
    (OpenCV TM_CCOEFF_NORMED). Pay icin toplam I * (T - ort(T)) yeterli, cunku toplam (T - ort(T)) = 0."""
    img = img.astype(np.float64)
    tpl = tpl.astype(np.float64)
    h, w = tpl.shape
    n = h * w
    t = tpl - tpl.mean()
    pay = capraz_terim(img, t)
    s1 = pencere_toplami(img, h, w)
    s2 = pencere_toplami(img * img, h, w)
    pencere_varyans = np.maximum(s2 - s1 * s1 / n, 0)
    payda = np.sqrt(pencere_varyans * (t * t).sum())
    return np.where(payda > 1e-9, pay / np.maximum(payda, 1e-9), 0.0)


def en_iyi_k(skor, k, tw, th):
    """skor haritasindaki birbiriyle cakismayan en iyi k tepe (merkez koordinatlari).
    NMSBoxes eksi skor kabul etmedigi icin skor once 0-1 araligina olceklenir; siralama degismez."""
    skor = ((skor - skor.min()) / (skor.max() - skor.min() + 1e-12)).astype(np.float32)
    adaylar = yerel_tepeler(skor, 0.0)
    secilen = nms(adaylar, 0.0, tw, th)
    secilen.sort(key=lambda a: -a[2])
    return secilen[:k]


def madde3():
    yaz("## 3. Kendi SSD ve NCC fonksiyonlarımız (NumPy)")
    yaz()
    sablon = oku_gri("sablon_parca.png")
    th, tw = sablon.shape
    A = oku_gri("fikstur_A.png")

    ssd = my_ssd(A, sablon)
    ncc = my_ncc(A, sablon)
    cv_ssd = cv2.matchTemplate(A.astype(np.float32), sablon.astype(np.float32), cv2.TM_SQDIFF)
    cv_ncc = cv2.matchTemplate(A.astype(np.float32), sablon.astype(np.float32), cv2.TM_CCOEFF_NORMED)

    yaz("Piksel farkı ve çalışma süresi (fikstur_A; kendi fonksiyonlarımızda 3, OpenCV'de 20 tekrarın medyanı):")
    yaz()
    yaz("| Karşılaştırma | En büyük mutlak fark | Ortalama mutlak fark | En büyük fark / değer aralığı | Kendi (ms) | OpenCV (ms) |")
    yaz("|---|---|---|---|---|---|")
    for ad, bizim, cv, f_bizim, f_cv in (
        ("my_ssd - TM_SQDIFF", ssd, cv_ssd, lambda: my_ssd(A, sablon),
         lambda: cv2.matchTemplate(A, sablon, cv2.TM_SQDIFF)),
        ("my_ncc - TM_CCOEFF_NORMED", ncc, cv_ncc, lambda: my_ncc(A, sablon),
         lambda: cv2.matchTemplate(A, sablon, cv2.TM_CCOEFF_NORMED)),
    ):
        fark = np.abs(bizim - cv)
        aralik = float(cv.max() - cv.min())
        t_bizim = medyan_sure(f_bizim, 3)
        t_cv = medyan_sure(f_cv, 20)
        yaz(f"| {ad} | {fark.max():.6g} | {fark.mean():.6g} | {fark.max() / aralik:.2e} | {t_bizim:.1f} | {t_cv:.2f} |")
    yaz()

    # egimli isikta dayaniklilik: fikstur_B'de her yontemin en iyi K tepesi dogru yonlu ceplere mi dusuyor
    B = oku_gri("fikstur_B.png")
    renkli_B = cv2.imread(os.path.join(VERI, "fikstur_B.png"))
    cepler = json_oku("fikstur_B_dogru_cevap.json")["cepler"]
    hedef_cepler = [c for c in cepler if beklenen_durum(c) == "dogru"]
    k = len(hedef_cepler)
    yaz(f"fikstur_B (eğimli ışık): her yöntemin birbiriyle çakışmayan en iyi {k} tepesi "
        f"({k} = dosyadaki doğru yönlü parça sayısı) doğru yönlü bir cebin 10 piksel yakınına düşüyor mu?")
    yaz()
    yaz("| Fonksiyon | Doğru cebe düşen | Yanlış yere düşen |")
    yaz("|---|---|---|")
    paneller = []
    for ad, skor in (("my_ssd (en kucuk iyi)", -my_ssd(B, sablon)), ("my_ncc (en buyuk iyi)", my_ncc(B, sablon))):
        tepeler = en_iyi_k(skor, k, tw, th)
        isabet = 0
        cizim = renkli_B.copy()
        for x, y, _ in tepeler:
            cep, d = en_yakin_cep(x, y, cepler)
            iyi = d <= 10 and beklenen_durum(cep) == "dogru"
            isabet += iyi
            cv2.rectangle(cizim, (x - tw // 2, y - th // 2), (x + tw // 2, y + th // 2), (0, 200, 0) if iyi else (0, 0, 255), 2)
        yaz(f"| {ad.split(' ')[0]} | {isabet} / {k} | {len(tepeler) - isabet} |")
        paneller.append(etiket(cizim, f"{ad}: {isabet}/{k} dogru cep"))
    cv2.imwrite(os.path.join(SONUC, "m3_fikstur_B_ssd_ncc.png"), np.hstack(paneller))
    yaz()
    yaz("Görsel: `m3_fikstur_B_ssd_ncc.png` (yeşil: doğru yönlü cep, kırmızı: yanlış yer).")
    yaz()


# ---------------------------------------------------------------- 4-5) videoda parca sayimi


def kare_adaylari(video, sablon, alt_esik=0.5):
    """her karede TM_CCOEFF_NORMED skoru alt_esik'i gecen yerel tepeler. Skor haritalari bir kez hesaplanir,
    farkli esikler icin bu liste tekrar kullanilir."""
    cap = cv2.VideoCapture(os.path.join(VERI, video))
    if not cap.isOpened():
        raise FileNotFoundError(os.path.join(VERI, video))
    kareler, en_yuksek = [], -1.0
    while True:
        ok, kare = cap.read()
        if not ok:
            break
        gri = cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)
        skor = cv2.matchTemplate(gri, sablon, cv2.TM_CCOEFF_NORMED)
        en_yuksek = max(en_yuksek, float(skor.max()))
        kareler.append(yerel_tepeler(skor, alt_esik))
    cap.release()
    return kareler, en_yuksek


def say(kareler, esik, tw, th):
    """Basit takip: her iz bir sonraki karede yaklasik BANT_HIZI piksel saga gitmis olarak aranir.
    Bir izin merkezi x = CIZGI_X cizgisini soldan saga gectiginde bir kez sayilir.
    Donus: (gecis kareleri, her kare icin (tespitler, o anki sayac))"""
    izler, gecisler, cizim = [], [], []
    for kare_no, adaylar in enumerate(kareler):
        tespitler = nms(adaylar, esik, tw, th)
        kullanilan = set()
        for iz in izler:
            beklenen_x = iz["x"] + BANT_HIZI * (iz["kayip"] + 1)
            en_iyi, en_iyi_d = None, None
            for j, (x, y, _) in enumerate(tespitler):
                if j in kullanilan or abs(x - beklenen_x) > 15 or abs(y - iz["y"]) > 15:
                    continue
                d = math.hypot(x - beklenen_x, y - iz["y"])
                if en_iyi is None or d < en_iyi_d:
                    en_iyi, en_iyi_d = j, d
            if en_iyi is None:
                iz["kayip"] += 1
                continue
            kullanilan.add(en_iyi)
            x, y, _ = tespitler[en_iyi]
            if not iz["sayildi"] and iz["x"] < CIZGI_X <= x:
                iz["sayildi"] = True
                gecisler.append(kare_no)
            iz.update(x=x, y=y, kayip=0)
        izler = [iz for iz in izler if iz["kayip"] <= 5]  # 5 kare gorulmeyen iz silinir
        for j, (x, y, _) in enumerate(tespitler):
            if j not in kullanilan:  # yeni iz; cizginin sagında baslayan iz sayilmaz
                izler.append({"x": x, "y": y, "kayip": 0, "sayildi": x >= CIZGI_X})
        cizim.append((tespitler, len(gecisler)))
    return gecisler, cizim


def degerlendir(gecisler, dogru, tolerans=3):
    """bizim saydigimiz her gecisi +-tolerans kare icindeki dogru cevap gecisiyle eslestirir"""
    gt = [dict(g, eslesti=False) for g in dogru["gecisler"]]
    sonuc = {"hedef": 0, "square": 0, "hex": 0, "fazla": 0}
    for k in gecisler:
        adaylar = [g for g in gt if not g["eslesti"] and abs(g["kare"] - k) <= tolerans]
        if adaylar:
            g = min(adaylar, key=lambda g: abs(g["kare"] - k))
            g["eslesti"] = True
            sonuc[g["tur"]] = sonuc.get(g["tur"], 0) + 1
        else:
            sonuc["fazla"] += 1
    sonuc["kacirilan"] = sum(1 for g in gt if g["tur"] == "hedef" and not g["eslesti"])
    return sonuc


def hata(s):
    return s["square"] + s["hex"] + s["fazla"] + s["kacirilan"]


def video_yaz(video, cikti, cizim, tw, th):
    cap = cv2.VideoCapture(os.path.join(VERI, video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    yazici = cv2.VideoWriter(os.path.join(SONUC, cikti), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for tespitler, sayac in cizim:
        ok, kare = cap.read()
        if not ok:
            break
        cv2.line(kare, (CIZGI_X, 0), (CIZGI_X, h - 1), (0, 0, 255), 2)
        for x, y, s in tespitler:
            cv2.rectangle(kare, (x - tw // 2, y - th // 2), (x + tw // 2, y + th // 2), (0, 220, 0), 2)
            cv2.putText(kare, f"{s:.2f}", (x - tw // 2, y - th // 2 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 0), 1)
        cv2.rectangle(kare, (10, 10), (230, 55), (0, 0, 0), -1)
        cv2.putText(kare, f"Sayac: {sayac}", (20, 43), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        yazici.write(kare)
    yazici.release()
    cap.release()


ESIKLER = [round(e, 2) for e in np.arange(0.5, 0.901, 0.05)]


def madde4_5():
    sablon = oku_gri("sablon_konveyor.png")
    th, tw = sablon.shape
    tablolar = {}

    yaz("## 4. Videoda parça sayımı")
    yaz()
    for ad in ("kolay", "zor"):
        video = f"konveyor_{ad}.mp4"
        dogru = json_oku(f"konveyor_{ad}_dogru_cevap.json")
        kareler, en_yuksek = kare_adaylari(video, sablon)
        tablo = []
        for esik in ESIKLER:
            gecisler, cizim = say(kareler, esik, tw, th)
            tablo.append((esik, gecisler, cizim, degerlendir(gecisler, dogru)))
        tablolar[ad] = (tablo, dogru, en_yuksek)

        # cikti videosu icin en az hata yapan esik
        esik, gecisler, cizim, s = min(tablo, key=lambda r: (hata(r[3]), abs(r[0] - 0.7)))
        video_yaz(video, f"m4_{ad}_sayim.mp4", cizim, tw, th)
        yaz(f"### konveyor_{ad}.mp4")
        yaz()
        yaz(f"- Çıktı videosu için en az hata yapan eşik seçildi: **{esik}** (`m4_{ad}_sayim.mp4`).")
        yaz(f"- Bizim sayım: **{len(gecisler)}**. Doğru cevap: {dogru['cizgiyi_gecen_hedef_parca']} hedef parça "
            f"(çizgiyi geçen diğer parça: {dogru['cizgiyi_gecen_diger_parca']}).")
        yaz(f"- Eşleşme (±3 kare): {s['hedef']} doğru hedef, {s['square'] + s['hex']} hedef olmayan parça sayıldı, "
            f"{s['fazla']} fazla sayım, {s['kacirilan']} hedef kaçırıldı.")
        yaz(f"- Bizim geçiş kareleri: {gecisler}")
        yaz(f"- Dosyadaki hedef geçiş kareleri: {[g['kare'] for g in dogru['gecisler'] if g['tur'] == 'hedef']}")
        yaz()

    yaz("## 5. Eşik ve şablon analizi (konveyor_zor.mp4)")
    yaz()
    tablo, dogru, _ = tablolar["zor"]
    yaz(f"Doğru cevap: {dogru['cizgiyi_gecen_hedef_parca']} hedef parça; çizgiyi ayrıca "
        f"{dogru['cizgiyi_gecen_diger_parca']} kare pul / altıgen somun geçiyor ve bunlar sayılmamalı.")
    yaz()
    yaz("| Eşik | Sayılan | Doğru hedef | Kare pul sayıldı | Somun sayıldı | Fazla sayım | Kaçırılan hedef |")
    yaz("|---|---|---|---|---|---|---|")
    for esik, gecisler, _, s in tablo:
        yaz(f"| {esik} | {len(gecisler)} | {s['hedef']} | {s['square']} | {s['hex']} | {s['fazla']} | {s['kacirilan']} |")
    yaz()
    kacan = [r[0] for r in tablo if r[3]["kacirilan"] > 0]
    yanlis = [r[0] for r in tablo if r[3]["square"] + r[3]["hex"] > 0]
    yaz(f"- Parçaların kaçmaya başladığı eşik (eşik yükselirken ilk kaçırma): "
        f"**{min(kacan) if kacan else 'bu aralıkta kaçırma yok'}**")
    yaz(f"- Kare pul / somunun yanlışlıkla sayılmaya başladığı eşik (eşik düşerken ilk yanlış sayım): "
        f"**{max(yanlis) if yanlis else 'bu aralıkta yanlış sayım yok'}**")
    yaz()

    # fikstur sablonu videoda: iki sablon iki videoda ayni eslestirme + takip + sayimla, genis bir esik araliginda
    sablon_f = oku_gri("sablon_parca.png")
    fth, ftw = sablon_f.shape
    f_esikler = [round(e, 2) for e in np.arange(0.4, 0.951, 0.05)]
    yaz("Fikstür şablonu (`sablon_parca.png`) ile videodan kırpılmış şablon (`sablon_konveyor.png`) aynı sayım "
        "yöntemiyle iki videoda karşılaştırıldı. Hücrelerde: sayılan / doğru cevap; parantez içinde hata "
        "(k = kaçırılan hedef, y = yanlışlıkla sayılan kare pul veya somun, f = fazla sayım). ✓ = hatasız.")
    yaz()
    sonuc = {}
    for ad in ("kolay", "zor"):
        dogru = json_oku(f"konveyor_{ad}_dogru_cevap.json")
        for s_ad, sab in (("konveyor", sablon), ("fikstur", sablon_f)):
            sh, sw = sab.shape
            kareler, en_yuksek = kare_adaylari(f"konveyor_{ad}.mp4", sab, min(f_esikler))
            satirlar = []
            for esik in f_esikler:
                gecisler, _ = say(kareler, esik, sw, sh)
                satirlar.append((len(gecisler), degerlendir(gecisler, dogru)))
            sonuc[(ad, s_ad)] = (en_yuksek, satirlar, dogru["cizgiyi_gecen_hedef_parca"])

    sutunlar = [(ad, s_ad) for ad in ("kolay", "zor") for s_ad in ("konveyor", "fikstur")]
    yaz("| Eşik | " + " | ".join(f"{ad}, {s_ad} şablonu" for ad, s_ad in sutunlar) + " |")
    yaz("|---|" + "---|" * len(sutunlar))
    for i, esik in enumerate(f_esikler):
        hucreler = []
        for anahtar in sutunlar:
            _, satirlar, n = sonuc[anahtar]
            sayi, s = satirlar[i]
            hatalar = [f"{s['kacirilan']}k" if s["kacirilan"] else "",
                       f"{s['square'] + s['hex']}y" if s["square"] + s["hex"] else "",
                       f"{s['fazla']}f" if s["fazla"] else ""]
            hatalar = " ".join(h for h in hatalar if h)
            hucreler.append(f"{sayi} / {n} " + (f"({hatalar})" if hatalar else "✓"))
        yaz(f"| {esik} | " + " | ".join(hucreler) + " |")
    yaz()
    yaz("| Video, şablon | Videodaki en yüksek skor | Hatasız sayım yapan eşikler |")
    yaz("|---|---|---|")
    for anahtar in sutunlar:
        en_yuksek, satirlar, _ = sonuc[anahtar]
        iyi = [str(e) for e, (_, s) in zip(f_esikler, satirlar) if hata(s) == 0]
        yaz(f"| {anahtar[0]}, {anahtar[1]} şablonu | {en_yuksek:.3f} | {', '.join(iyi) if iyi else 'yok'} |")
    yaz()


# ----------------------------------------------------------------

if __name__ == "__main__":
    os.makedirs(SONUC, exist_ok=True)
    yaz("# Şablon Eşleştirme: program çıktısı")
    yaz()
    madde1()
    madde2()
    madde3()
    madde4_5()
    with open(os.path.join(SONUC, "rapor.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(rapor) + "\n")
    print(f"\nrapor: {os.path.join(SONUC, 'rapor.md')}")
