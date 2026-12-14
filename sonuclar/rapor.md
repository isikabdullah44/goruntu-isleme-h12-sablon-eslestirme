# Şablon Eşleştirme: program çıktısı

## 1. Fikstürde tek parça bulma (fikstur_A, 6 yöntem)

En iyi konum: SQDIFF yöntemlerinde en küçük, diğerlerinde en büyük skor. Bulunan merkez doğru yönlü dolu bir cebin merkezine 10 pikselden yakınsa sonuç doğru sayıldı.

| # | Yöntem | Bulunan merkez | En yakın cep | Sonuç |
|---|---|---|---|---|
| 1 | TM_SQDIFF | (100, 320) | satır 2, sütun 0 (dogru), 0 px uzakta | doğru |
| 2 | TM_SQDIFF_NORMED | (100, 320) | satır 2, sütun 0 (dogru), 0 px uzakta | doğru |
| 3 | TM_CCORR | (430, 210) | satır 1, sütun 3 (dogru), 0 px uzakta | doğru |
| 4 | TM_CCORR_NORMED | (100, 320) | satır 2, sütun 0 (dogru), 0 px uzakta | doğru |
| 5 | TM_CCOEFF | (210, 210) | satır 1, sütun 1 (dogru), 0 px uzakta | doğru |
| 6 | TM_CCOEFF_NORMED | (100, 430) | satır 3, sütun 0 (dogru), 0 px uzakta | doğru |

Görseller: `m1_skor_haritalari.png` (altı skor haritası yan yana), `m1_bulunan_konumlar.png`.

## 2. Fikstür doluluk kontrolü (TM_CCOEFF_NORMED + eşik + NMSBoxes)

### fikstur_A

| Cep (satır, sütun) | Doğru cevap | Eşik 0,6 | Eşik 0,8 |
|---|---|---|---|
| (0, 0) | dogru | dogru | dogru |
| (0, 1) | dogru | dogru | dogru |
| (0, 2) | dogru | dogru | dogru |
| (0, 3) | dogru | dogru | dogru |
| (0, 4) | bos | bos | bos |
| (0, 5) | dogru | dogru | dogru |
| (1, 0) | dogru | dogru | dogru |
| (1, 1) | dogru | dogru | dogru |
| (1, 2) | ters/egik (90°) | ters/egik (90°) | ters/egik (90°) |
| (1, 3) | dogru | dogru | dogru |
| (1, 4) | dogru | dogru | dogru |
| (1, 5) | dogru | dogru | dogru |
| (2, 0) | dogru | dogru | dogru |
| (2, 1) | bos | bos | bos |
| (2, 2) | dogru | dogru | dogru |
| (2, 3) | dogru | dogru | dogru |
| (2, 4) | dogru | dogru | dogru |
| (2, 5) | dogru | dogru | dogru |
| (3, 0) | dogru | dogru | dogru |
| (3, 1) | dogru | dogru | dogru |
| (3, 2) | dogru | dogru | dogru |
| (3, 3) | dogru | dogru | dogru |
| (3, 4) | dogru | dogru | dogru |
| (3, 5) | bos | bos | bos |

- Eşik 0.6: NMS sonrası 20 tespit, 20 cep doğru yönlü dolu bulundu (dosyada 20), 24 cepten 24 tanesinin durumu doğru cevapla aynı.
- Eşik 0.8: NMS sonrası 20 tespit, 20 cep doğru yönlü dolu bulundu (dosyada 20), 24 cepten 24 tanesinin durumu doğru cevapla aynı.
- Görseller: `m2_fikstur_A_esik_0.6.png`, `m2_fikstur_A_esik_0.8.png`

### fikstur_B

| Cep (satır, sütun) | Doğru cevap | Eşik 0,6 | Eşik 0,8 |
|---|---|---|---|
| (0, 0) | bos | bos | bos |
| (0, 1) | dogru | dogru | dogru |
| (0, 2) | dogru | dogru | dogru |
| (0, 3) | ters/egik (6°) | ters/egik (6°) | ters/egik (6°) |
| (0, 4) | dogru | dogru | dogru |
| (0, 5) | dogru | dogru | dogru |
| (1, 0) | dogru | dogru | dogru |
| (1, 1) | dogru | dogru | dogru |
| (1, 2) | dogru | dogru | dogru |
| (1, 3) | bos | bos | bos |
| (1, 4) | dogru | dogru | dogru |
| (1, 5) | dogru | dogru | dogru |
| (2, 0) | dogru | dogru | dogru |
| (2, 1) | dogru | dogru | dogru |
| (2, 2) | ters/egik (35°) | ters/egik (34°) | ters/egik (34°) |
| (2, 3) | dogru | dogru | dogru |
| (2, 4) | dogru | dogru | dogru |
| (2, 5) | bos | bos | bos |
| (3, 0) | dogru | dogru | dogru |
| (3, 1) | dogru | dogru | dogru |
| (3, 2) | bos | bos | bos |
| (3, 3) | dogru | dogru | dogru |
| (3, 4) | kusurlu | kusurlu | kusurlu |
| (3, 5) | dogru | dogru | dogru |

- Eşik 0.6: NMS sonrası 19 tespit, 17 cep doğru yönlü dolu bulundu (dosyada 17), 24 cepten 24 tanesinin durumu doğru cevapla aynı.
- Eşik 0.8: NMS sonrası 18 tespit, 17 cep doğru yönlü dolu bulundu (dosyada 17), 24 cepten 24 tanesinin durumu doğru cevapla aynı.
- Görseller: `m2_fikstur_B_esik_0.6.png`, `m2_fikstur_B_esik_0.8.png`

## 3. Kendi SSD ve NCC fonksiyonlarımız (NumPy)

Piksel farkı ve çalışma süresi (fikstur_A; kendi fonksiyonlarımızda 3, OpenCV'de 20 tekrarın medyanı):

| Karşılaştırma | En büyük mutlak fark | Ortalama mutlak fark | En büyük fark / değer aralığı | Kendi (ms) | OpenCV (ms) |
|---|---|---|---|---|---|
| my_ssd - TM_SQDIFF | 9 | 3.95207 | 3.88e-07 | 581.6 | 2.84 |
| my_ncc - TM_CCOEFF_NORMED | 7.12946e-06 | 4.9719e-07 | 5.49e-06 | 604.0 | 2.99 |

fikstur_B (eğimli ışık): her yöntemin birbiriyle çakışmayan en iyi 17 tepesi (17 = dosyadaki doğru yönlü parça sayısı) doğru yönlü bir cebin 10 piksel yakınına düşüyor mu?

| Fonksiyon | Doğru cebe düşen | Yanlış yere düşen |
|---|---|---|
| my_ssd | 12 / 17 | 5 |
| my_ncc | 17 / 17 | 0 |

Görsel: `m3_fikstur_B_ssd_ncc.png` (yeşil: doğru yönlü cep, kırmızı: yanlış yer).

## 4. Videoda parça sayımı

### konveyor_kolay.mp4

- Çıktı videosu için en az hata yapan eşik seçildi: **0.7** (`m4_kolay_sayim.mp4`).
- Bizim sayım: **19**. Doğru cevap: 19 hedef parça (çizgiyi geçen diğer parça: 0).
- Eşleşme (±3 kare): 19 doğru hedef, 0 hedef olmayan parça sayıldı, 0 fazla sayım, 0 hedef kaçırıldı.
- Bizim geçiş kareleri: [115, 142, 177, 207, 241, 260, 284, 319, 344, 361, 394, 419, 439, 466, 497, 519, 545, 574, 598]
- Dosyadaki hedef geçiş kareleri: [115, 142, 177, 207, 241, 260, 284, 319, 344, 361, 394, 420, 439, 466, 497, 519, 545, 574, 598]

### konveyor_zor.mp4

- Çıktı videosu için en az hata yapan eşik seçildi: **0.75** (`m4_zor_sayim.mp4`).
- Bizim sayım: **14**. Doğru cevap: 14 hedef parça (çizgiyi geçen diğer parça: 7).
- Eşleşme (±3 kare): 14 doğru hedef, 0 hedef olmayan parça sayıldı, 0 fazla sayım, 0 hedef kaçırıldı.
- Bizim geçiş kareleri: [113, 124, 164, 192, 209, 242, 261, 292, 364, 396, 412, 443, 482, 573]
- Dosyadaki hedef geçiş kareleri: [113, 125, 164, 192, 209, 242, 261, 292, 364, 396, 412, 443, 482, 573]

## 5. Eşik ve şablon analizi (konveyor_zor.mp4)

Doğru cevap: 14 hedef parça; çizgiyi ayrıca 7 kare pul / altıgen somun geçiyor ve bunlar sayılmamalı.

| Eşik | Sayılan | Doğru hedef | Kare pul sayıldı | Somun sayıldı | Fazla sayım | Kaçırılan hedef |
|---|---|---|---|---|---|---|
| 0.5 | 21 | 14 | 4 | 3 | 0 | 0 |
| 0.55 | 21 | 14 | 4 | 3 | 0 | 0 |
| 0.6 | 18 | 14 | 4 | 0 | 0 | 0 |
| 0.65 | 18 | 14 | 4 | 0 | 0 | 0 |
| 0.7 | 18 | 14 | 4 | 0 | 0 | 0 |
| 0.75 | 14 | 14 | 0 | 0 | 0 | 0 |
| 0.8 | 14 | 14 | 0 | 0 | 0 | 0 |
| 0.85 | 14 | 14 | 0 | 0 | 0 | 0 |
| 0.9 | 10 | 10 | 0 | 0 | 0 | 4 |

- Parçaların kaçmaya başladığı eşik (eşik yükselirken ilk kaçırma): **0.9**
- Kare pul / somunun yanlışlıkla sayılmaya başladığı eşik (eşik düşerken ilk yanlış sayım): **0.7**

Fikstür şablonu (`sablon_parca.png`) ile videodan kırpılmış şablon (`sablon_konveyor.png`) aynı sayım yöntemiyle iki videoda karşılaştırıldı. Hücrelerde: sayılan / doğru cevap; parantez içinde hata (k = kaçırılan hedef, y = yanlışlıkla sayılan kare pul veya somun, f = fazla sayım). ✓ = hatasız.

| Eşik | kolay, konveyor şablonu | kolay, fikstur şablonu | zor, konveyor şablonu | zor, fikstur şablonu |
|---|---|---|---|---|
| 0.4 | 19 / 19 ✓ | 19 / 19 ✓ | 21 / 14 (7y) | 14 / 14 ✓ |
| 0.45 | 19 / 19 ✓ | 19 / 19 ✓ | 21 / 14 (7y) | 14 / 14 ✓ |
| 0.5 | 19 / 19 ✓ | 19 / 19 ✓ | 21 / 14 (7y) | 14 / 14 ✓ |
| 0.55 | 19 / 19 ✓ | 19 / 19 ✓ | 21 / 14 (7y) | 14 / 14 ✓ |
| 0.6 | 19 / 19 ✓ | 19 / 19 ✓ | 18 / 14 (4y) | 14 / 14 ✓ |
| 0.65 | 19 / 19 ✓ | 19 / 19 ✓ | 18 / 14 (4y) | 10 / 14 (4k) |
| 0.7 | 19 / 19 ✓ | 19 / 19 ✓ | 18 / 14 (4y) | 8 / 14 (6k) |
| 0.75 | 19 / 19 ✓ | 19 / 19 ✓ | 14 / 14 ✓ | 0 / 14 (14k) |
| 0.8 | 19 / 19 ✓ | 0 / 19 (19k) | 14 / 14 ✓ | 0 / 14 (14k) |
| 0.85 | 19 / 19 ✓ | 0 / 19 (19k) | 14 / 14 ✓ | 0 / 14 (14k) |
| 0.9 | 19 / 19 ✓ | 0 / 19 (19k) | 10 / 14 (4k) | 0 / 14 (14k) |
| 0.95 | 19 / 19 ✓ | 0 / 19 (19k) | 7 / 14 (7k) | 0 / 14 (14k) |

| Video, şablon | Videodaki en yüksek skor | Hatasız sayım yapan eşikler |
|---|---|---|
| kolay, konveyor şablonu | 0.998 | 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95 |
| kolay, fikstur şablonu | 0.791 | 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75 |
| zor, konveyor şablonu | 0.980 | 0.75, 0.8, 0.85 |
| zor, fikstur şablonu | 0.744 | 0.4, 0.45, 0.5, 0.55, 0.6 |

