# Görüntü İşleme H12: Şablon Eşleştirme (Template Matching)

Python 3, OpenCV ve NumPy. Veri seti hocanın paylaştığı `template_matching_veri_seti.zip` dosyası, `veri/` klasöründe.

## Ödev maddeleri

1. **Fikstürde tek parça bulma:** `fikstur_A.png` üzerinde `sablon_parca.png` şablonunu `cv2.matchTemplate` ile altı yöntemle aramak, `cv2.minMaxLoc` ile en iyi konumu işaretlemek. Altı skor haritasını yan yana göstermek, hangi yöntemlerin doğru sonuç verip hangilerinin yanıldığını açıklamak.
2. **Fikstür doluluk kontrolü:** `TM_CCOEFF_NORMED` sonucuna eşik ve `cv2.dnn.NMSBoxes` uygulayarak iki fikstürdeki bütün parçaları bulmak, her cebi "doğru, boş, ters/eğik veya kusurlu" olarak raporlamak. Sonucu `*_dogru_cevap.json` ile karşılaştırmak, 0,6 ve 0,8 eşiklerinin `fikstur_B` üzerindeki farkını yorumlamak.
3. **Kendi eşleştirme fonksiyonlarımız:** `my_ssd` ve `my_ncc` fonksiyonlarını NumPy ile yazmak, OpenCV'nin `TM_SQDIFF` ve `TM_CCOEFF_NORMED` sonuçlarıyla piksel farkı ve süre açısından karşılaştırmak. İkisini `fikstur_B` üzerinde deneyip eğimli ışıkta hangisinin neden daha dayanıklı olduğunu açıklamak.
4. **Videoda parça sayımı:** `konveyor_kolay.mp4` ve `konveyor_zor.mp4` videolarında `sablon_konveyor.png` ile parçaları bulmak, x = 480 çizgisini soldan sağa geçen her parçayı bir kez saymak. Sayacın ekranda göründüğü çıktı videosunu kaydetmek, sonucu doğru cevap dosyalarıyla karşılaştırmak.
5. **Eşik ve şablon analizi:** Zor videoda eşiği 0,5'ten 0,9'a kadar değiştirip sayımları tabloya yazmak. Parçaların kaçmaya başladığı ve kare pul ile somunların yanlışlıkla sayılmaya başladığı eşikleri belirlemek. Fikstür şablonunu videoda deneyip şablonun neden arandığı sahneden kırpılması gerektiğini açıklamak.

## Çalıştırma

```
pip install -r requirements.txt
python sablon_eslestirme.py
```

Program bütün maddeleri sırayla çalıştırır, yaklaşık yarım dakika sürer. Görseller ve videolar `sonuclar/` klasörüne, bütün tablolar `sonuclar/rapor.md` dosyasına yazılır. Aşağıdaki sayılar bu rapordan alındı (OpenCV 5.1, NumPy 2.5).

## Özet

| Madde | Sonuç |
|---|---|
| 1. Altı yöntem, fikstur_A | Altısı da doğru yönlü bir parça buldu |
| 2. Doluluk kontrolü | fikstur_A ve fikstur_B'de iki eşikte de 24 cebin 24'ü doğru cevapla aynı |
| 3. my_ssd / my_ncc | OpenCV ile farkı değer aralığının yüz binde birinden küçük. Eğimli ışıkta en iyi 17 tepe: SSD 12/17, NCC 17/17 doğru cebe düştü |
| 4. Video sayımı | Kolay: 19 / 19, zor: 14 / 14. Kare pul veya somun sayılmadı, fazla sayım yok |
| 5. Eşik analizi | Zor videoda hatasız eşik aralığı 0,75–0,85 |

## 1. Altı yöntem

| Yöntem | Ne hesaplıyor | En iyi konum |
|---|---|---|
| `TM_SQDIFF` | Σ (I − T)², piksel farklarının karesi | en küçük |
| `TM_SQDIFF_NORMED` | aynısı, √(ΣI² · ΣT²) ile bölünmüş | en küçük |
| `TM_CCORR` | Σ I · T, düz çarpım | en büyük |
| `TM_CCORR_NORMED` | aynısı, √(ΣI² · ΣT²) ile bölünmüş | en büyük |
| `TM_CCOEFF` | Σ (I − Ī)(T − T̄), ortalaması çıkarılmış çarpım | en büyük |
| `TM_CCOEFF_NORMED` | aynısı, iki standart sapmayla bölünmüş (korelasyon katsayısı, −1 ile 1 arası) | en büyük |

`fikstur_A`'da 20 tane birbirinin aynısı doğru yönlü parça var. En iyi konum bunlardan herhangi birinin üstüne düşerse sonuç doğru sayılıyor. Program bunu doğru cevap dosyasındaki cep merkezleriyle kendisi kontrol ediyor: bulunan merkez doğru yönlü bir cebe 10 pikselden yakınsa doğru.

**Sonuç: altı yöntemin altısı da doğru yönlü bir parça buldu**, hepsi cep merkezinden 0 piksel uzakta. Yöntemler aynı parçayı seçmedi (toplam dört farklı cep), çünkü 20 parça neredeyse aynı skoru alıyor ve en iyiyi piksel düzeyindeki farklar belirliyor. `fikstur_A` temiz bir sahne: ışık düzgün, şablon sahnedeki parçalarla aynı parlaklıkta. Bu koşullarda hiçbir yöntem yanılmıyor.

Yöntemler arasındaki fark skor haritalarında (`m1_skor_haritalari.png`) görünüyor:

- **`TM_CCORR`:** Haritası neredeyse düz. Doğru parçalar, 90° dönük parça ve parçaların arası hemen hemen aynı açıklıkta; yalnızca üç boş cep koyu. Σ I · T şekle değil büyük ölçüde parlaklığa bakıyor, bu yüzden parlak her bölge yüksek skor alıyor. Burada en iyi konumu doğru bulması şans: sahnede parçadan daha parlak bir yüzey olsaydı onu seçerdi.
- **`TM_SQDIFF`:** Parçaların merkezinde keskin tepeler veriyor. Ama ham parlaklık farkına baktığı için ışık değişince bozuluyor (madde 3).
- **Normalize yöntemler:** Bu etkiyi pencerenin enerjisine bölerek azaltıyor. `TM_CCOEFF_NORMED` ortalamayı da çıkardığı için en temiz haritayı veriyor: her doğru parçada tek, keskin bir tepe var ve dönük parçanın cebi belirgin biçimde sönük.

Normalize edilmemiş yöntemlerin skoru sahneye bağlı olduğundan onlar için "şu değerin üstü eşleşmedir" diye bir eşik koyulamaz. `TM_CCOEFF_NORMED` ise her zaman −1 ile 1 arasında. Madde 2'den sonrası bu yüzden onu kullanıyor.

## 2. Doluluk kontrolü

Her eşik için (0,6 ve 0,8) şu adımlar uygulanıyor:

1. **Tespit:** `TM_CCOEFF_NORMED` skor haritasında eşiği geçen yerel tepeler bulunur ve `cv2.dnn.NMSBoxes` ile üst üste binenler elenir. Her parça için tek bir kutu kalır.
2. **Boş cep:** Boş cepler koyu, parça takılı cepler açık. Ama `fikstur_B`'de mutlak parlaklık işe yaramıyor: vinyet köşeleri o kadar karartıyor ki köşedeki dolu cepler (73) ortadaki boş ceplerden (63) daha koyu. Bu yüzden cebin ortalaması, çevresindeki fikstür plakasının ortalamasına bölünüyor. Işık ikisini aynı oranda değiştirdiği için bu oran ışıktan bağımsız: iki fikstürde de boş cepte 0,5, dolu cepte 1,03 ve üstü. Sınır 0,75.
3. **Doğru yönlü / kusurlu:** Cebin 15 piksel yakınında tespit varsa parça şablona benziyor demektir. Sonra parçanın ortasındaki koyu delik kontrol edilir: merkez, parçanın açık halkasından belirgin koyu değilse parça kusurlu. Fikstür B'deki kusurlu parçanın merkez deliği yok.
4. **Ters / eğik:** Tespit yoksa, ya da şablonu döndürmek skoru belirgin artırıyorsa, şablon −180° ile 178° arasında 2'şer derece döndürülerek cepte aranır. Eşiği geçen bir açı bulunursa parça ters/eğik sayılır ve açısı yazılır. Hiçbir açı eşiği geçmiyorsa parça kusurlu sayılır.

**Sonuç:** İki fikstürde, iki eşikte de 24 cebin 24'ü doğru cevapla aynı. Eğik parçaların açısı da doğru bulundu:

| Parça | Bulunan açı | Doğru cevap |
|---|---|---|
| fikstur_A, cep (1, 2) | 90° | 90° |
| fikstur_B, cep (0, 3) | 6° | 6° |
| fikstur_B, cep (2, 2) | 34° | 35° (arama adımı 2 derece) |

**0,6 ile 0,8 eşiğinin farkı (fikstur_B).** `TM_CCOEFF_NORMED` skorları:

| Parça | Skor |
|---|---|
| Doğru yönlü parçalar | en düşük 0,93 (eğimli ışıkta bile) |
| 6° eğik parça | 0,88 |
| Kusurlu parça (delik yok) | 0,68 |
| 35° eğik parça | 0,49 |

- **Eşik 0,6:** 19 tespit var. Kusurlu parça da eşiği geçiyor; onu kusurlu olarak işaretleyen şablon eşleştirme değil, delik kontrolü. Yalnızca eşiğe güvenilseydi kusurlu parça "doğru" sayılırdı.
- **Eşik 0,8:** 18 tespit var. Kusurlu parça daha eşleştirme aşamasında eleniyor; döndürerek arama da onu bulamadığı için kusurlu sayılıyor. Doğru parçaların en düşük skoru 0,93 olduğu için bu eşikte doğru parça kaybedilmiyor.
- **İki eşikte de** 6° eğik parça (0,88) eşiği geçiyor. Yani eşik tek başına 6°'lik eğikliği ayıramıyor. Onu yakalayan, döndürülmüş şablonla skorun belirgin artıp artmadığına bakan kontrol.

Bu veri setinde 0,8 daha iyi seçim, çünkü doğru parçalar ile kusurlu parça arasındaki skor boşluğu (0,93'e karşı 0,68) tam onun etrafında. Işık daha da kötüleşip doğru parçaların skoru 0,8'in altına düşerse 0,8 eşiği doğru parçaları kaçırmaya başlar. 0,6 eşiği o durumda da onları yakalar ama kusurlu parçayı da geçirir.

Görseller: `m2_fikstur_A_esik_0.6.png`, `m2_fikstur_B_esik_0.6.png` ve 0.8 karşılıkları.

## 3. my_ssd ve my_ncc

İki fonksiyon da kayan pencereyi döngüyle gezmek yerine toplamları parçalara ayırıyor:

- **SSD:** Σ (I − T)² = Σ I² − 2 Σ I·T + Σ T²
- **NCC:** Σ I·(T − T̄) / √(Σ (I − Ī)² · Σ (T − T̄)²). Pay için Σ I·(T − T̄) yeterli, çünkü Σ (T − T̄) = 0.

Her penceredeki Σ I ve Σ I² integral görüntüyle (iki yönlü kümülatif toplam) hesaplanıyor; her biri pencere başına 4 işlem. Σ I·T terimi için şablonun her pikseli bir kez dolaşılıyor: görüntünün o piksel kadar kaydırılmış hali piksel değeriyle çarpılıp toplanıyor. Böylece bellekte pencere sayısı × şablon boyutu büyüklüğünde bir ara dizi oluşmuyor.

**OpenCV ile karşılaştırma (fikstur_A):**

| Karşılaştırma | En büyük mutlak fark | En büyük fark / değer aralığı | Kendi | OpenCV |
|---|---|---|---|---|
| `my_ssd` – `TM_SQDIFF` | 9 | 3,9 × 10⁻⁷ | 580 ms | 2,9 ms |
| `my_ncc` – `TM_CCOEFF_NORMED` | 7,1 × 10⁻⁶ | 5,5 × 10⁻⁶ | 597 ms | 3,0 ms |

- **Piksel farkı:** Sonuçlar aynı. SSD'deki 9'luk fark büyük görünse de SSD değerleri 10⁷ mertebesinde; fark değer aralığının on milyonda dördü. Fark kayan nokta hassasiyetinden geliyor: bizim fonksiyonlar float64 ile doğrudan topluyor, OpenCV ise float32 kullanıyor ve büyük şablonlarda hesabı Fourier dönüşümüyle yapıyor.
- **Süre:** OpenCV yaklaşık 200 kat hızlı. Optimize edilmiş C++ kodu ve DFT kullanıyor. Bizim fonksiyonumuz şablonun 68 × 68 = 4624 pikselinin her biri için bütün görüntü üzerinde bir NumPy işlemi yapıyor.

**Eğimli ışıkta hangisi daha dayanıklı? NCC.** `fikstur_B`'de iki fonksiyonun birbiriyle çakışmayan en iyi 17 tepesine bakıldı (17 = dosyadaki doğru yönlü parça sayısı):

| Fonksiyon | Doğru yönlü cebe düşen | Yanlış yere düşen |
|---|---|---|
| `my_ssd` | 12 / 17 | 5 |
| `my_ncc` | 17 / 17 | 0 |

`m3_fikstur_B_ssd_ncc.png`'de görüldüğü gibi SSD'nin hataları ışıkla açıklanıyor:
- Sol taraftaki karanlık doğru parçaların beşini kaçırıyor.
- Buna karşılık sağdaki aydınlık bölgede 6° eğik parçayı, kusurlu parçayı ve hiç parça olmayan üç düz plaka bölgesini seçiyor.

SSD ham parlaklıkları karşılaştırıyor: karanlık bölgedeki doğru parça, sırf koyu olduğu için şablondan büyük fark alıyor. Şablonla aynı parlaklıkta ama şekli farklı bir bölge ise daha küçük fark alıyor. NCC her pencerenin ortalamasını çıkarıp standart sapmasına böldüğü için pencere içindeki a·I + b biçimindeki parlaklık ve kontrast değişikliklerinden etkilenmiyor; yalnızca desenin şekline bakıyor.

## 4. Videoda sayım

1. Her karede `TM_CCOEFF_NORMED` skor haritası bir kez hesaplanıyor. Eşiği geçen yerel tepeler saklanıyor, böylece farklı eşikler için video yeniden işlenmeden sayım tekrarlanabiliyor.
2. Seçilen eşik ve `NMSBoxes` ile her karedeki parçalar bulunuyor.
3. **Takip:** Bant sağa 6 piksel/kare gidiyor. Her iz bir sonraki karede yaklaşık 6 piksel sağda aranıyor; en fazla 15 piksel sapmaya izin veriliyor. Parça birkaç karede bulunamazsa beklenen konum her kare için 6 piksel ilerletiliyor. 5 kare boyunca görülmeyen iz siliniyor.
4. **Sayım:** İzin merkezi bir karede çizginin solundayken sonraki karede x = 480'e ulaşır ya da geçerse iz sayılıyor. Her iz bir kez sayılıyor; çizginin sağında başlayan iz hiç sayılmıyor.
5. **Doğru cevapla karşılaştırma:** Saydığımız her geçiş, doğru cevap dosyasındaki ±3 kare içindeki geçişle eşleştiriliyor. Böylece yalnızca toplam değil, neyin sayıldığı da belli oluyor: doğru hedef, kare pul, somun, fazla sayım ya da kaçırılan hedef.

**Sonuç:**

| Video | Eşik | Sayım | Doğru cevap | Hata |
|---|---|---|---|---|
| `konveyor_kolay.mp4` | 0,7 | 19 | 19 | yok |
| `konveyor_zor.mp4` | 0,75 | 14 | 14 hedef (+7 kare pul / somun) | yok |

Geçiş kareleri de dosyadakilerle aynı. Yalnızca iki geçiş dosyadakinden bir kare önce sayıldı (419'a karşı 420, 124'e karşı 125). Çıktı videolarında (`m4_kolay_sayim.mp4`, `m4_zor_sayim.mp4`) sayım çizgisi, bulunan parçaların kutuları ve skorları, sol üstte de sayaç görünüyor.

## 5. Eşik ve şablon analizi

**Zor videoda eşik taraması** (`sablon_konveyor.png`):

| Eşik | Sayılan | Doğru hedef | Kare pul sayıldı | Somun sayıldı | Kaçırılan hedef |
|---|---|---|---|---|---|
| 0,50 | 21 | 14 | 4 | 3 | 0 |
| 0,55 | 21 | 14 | 4 | 3 | 0 |
| 0,60 | 18 | 14 | 4 | 0 | 0 |
| 0,65 | 18 | 14 | 4 | 0 | 0 |
| 0,70 | 18 | 14 | 4 | 0 | 0 |
| **0,75** | **14** | **14** | 0 | 0 | 0 |
| **0,80** | **14** | **14** | 0 | 0 | 0 |
| **0,85** | **14** | **14** | 0 | 0 | 0 |
| 0,90 | 10 | 10 | 0 | 0 | 4 |

- **Parçaların kaçmaya başladığı eşik: 0,90.** ±10° dönme, ışık titremesi ve gürültü bazı hedeflerin skorunu bazı karelerde 0,90'ın altına düşürüyor. O karelerde parça bulunamıyor ve iz kopuyor.
- **Hedef olmayan parçaların yanlışlıkla sayılmaya başladığı eşik:** kare pul için 0,70, altıgen somun için 0,55. İkisi de ortası delikli metal parçalar ve şablonla korelasyonları orta düzeyde. Kare pulun skoru daha yüksek, çünkü yüzeyi hedef parça gibi açık renkli ve düz. Somun daha koyu ve köşeli.
- **Güvenli aralık 0,75–0,85.** İki sınırın arası yalnızca 0,15. Işık biraz daha kötüleşirse bu aralık kapanabilir; o zaman tek şablonla güvenilir sayım yapılamaz.

**Fikstür şablonu videoda.** `sablon_parca.png` ile `sablon_konveyor.png` aynı sayım yöntemiyle iki videoda 0,40–0,95 eşikleriyle denendi (tablonun tamamı `rapor.md`'de):

| Video, şablon | Videodaki en yüksek skor | Hatasız sayım yapan eşikler |
|---|---|---|
| kolay, kırpılmış şablon | 0,998 | 0,40–0,95 (hepsi) |
| kolay, fikstür şablonu | 0,791 | 0,40–0,75 |
| zor, kırpılmış şablon | 0,980 | 0,75–0,85 |
| zor, fikstür şablonu | 0,744 | 0,40–0,60 |

Fikstür şablonu videoda büsbütün başarısız değil: uygun eşik bulunursa iki videoda da hatasız sayıyor, zor videoda kare pul ve somunu da saymıyor. Sorun, skorların düşmesi ve kayması:

- **En yüksek skor 0,74–0,79'a düşüyor.** Fikstür şablonunda parçanın etrafında cep halkası ve fikstürün metal zemini var; videoda ise parçanın etrafı koyu konveyör bandı. Işık, kenar yumuşaklığı ve gürültü de farklı. Şablon eşleştirme pikselleri doğrudan karşılaştırdığı için bu farkların hepsi skoru düşürüyor. Doğru parça artık "1'e yakın skor alan şey" değil.
- **Çalışan eşik aralığı videodan videoya kayıyor, iki şablonun aralıkları da örtüşmüyor.** Zor videoda kırpılmış şablonun çalıştığı 0,75–0,85 eşiğinde fikstür şablonu 14 parçanın 14'ünü de kaçırıyor. Fikstür şablonunun çalıştığı 0,40–0,60'ta ise kırpılmış şablon kare pul ve somunları sayıyor. Fikstür şablonu zor videoda 0,65'te parça kaçırmaya başlıyor, kolay videoda 0,75'e kadar çalışıyor. Yani bir sahnede bulunan eşik ötekine taşınamıyor.
- **Doğru eşiği bilmenin yolu yok.** Bunu burada ancak doğru cevap dosyası olduğu için görebiliyoruz. Gerçek bir üretim hattında eşiği belirlemenin tek dayanağı, doğru parçanın skorunun bilinen bir seviyede (1'e yakın) olması. O da yalnızca şablon arandığı sahneden, aynı ışık, ölçek ve arka planla kırpıldığında sağlanıyor. BENIOKU dosyasındaki not da bunu söylüyor.
