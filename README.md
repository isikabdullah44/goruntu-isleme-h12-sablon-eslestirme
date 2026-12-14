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

Program bütün maddeleri sırayla çalıştırır. Görseller ve videolar `sonuclar/` klasörüne, bütün tablolar ve sayılar `sonuclar/rapor.md` dosyasına yazılır. Aşağıdaki açıklamalar yöntemleri ve beklenen davranışı anlatıyor; ölçülen değerler o rapordadır.

## 1. Altı yöntem

| Yöntem | Ne hesaplıyor | En iyi konum |
|---|---|---|
| `TM_SQDIFF` | Σ (I − T)², piksel farklarının karesi | en küçük |
| `TM_SQDIFF_NORMED` | aynısı, √(ΣI² · ΣT²) ile bölünmüş | en küçük |
| `TM_CCORR` | Σ I · T, düz çarpım | en büyük |
| `TM_CCORR_NORMED` | aynısı, √(ΣI² · ΣT²) ile bölünmüş | en büyük |
| `TM_CCOEFF` | Σ (I − Ī)(T − T̄), ortalaması çıkarılmış çarpım | en büyük |
| `TM_CCOEFF_NORMED` | aynısı, iki standart sapmayla bölünmüş (korelasyon katsayısı, −1 ile 1 arası) | en büyük |

`fikstur_A`'da 20 tane birbirinin aynısı doğru yönlü parça var, yani en iyi konum bunlardan herhangi birinin üstüne düşerse sonuç doğru sayılıyor. Program bunu doğru cevap dosyasındaki cep merkezleriyle kendisi kontrol ediyor. Bulunan merkez doğru yönlü bir cebe 10 pikselden yakınsa doğru, değilse yanlış. Sonucu `rapor.md`'deki tabloya yazıyor.

Yanılmaya en yatkın yöntem `TM_CCORR`. Σ I · T yalnızca şekle değil parlaklığa da bağlı: pencere ne kadar parlaksa skor o kadar büyür. Bu yüzden şablona benzemeyen ama daha parlak bir bölge, örneğin parçanın yarısı ile parlak zeminin bir kısmını içeren kaymış bir pencere, gerçek parçadan daha yüksek skor alabilir. Normalleştirilmiş yöntemler bu etkiyi pencerenin enerjisine bölerek azaltıyor. `TM_CCOEFF` ve `TM_CCOEFF_NORMED` ortalamayı da çıkardığı için genel parlaklıktan hiç etkilenmiyor. `TM_SQDIFF` temiz ışıkta iyi çalışır, çünkü fikstür A'da şablon ile parçalar aynı parlaklıkta. Normalleştirilmemiş yöntemlerin skor haritalarında, parlak ve kontrastlı bölgeler gerçek eşleşmeden bağımsız olarak yüksek değer aldığı için tepeler daha az belirgin görünür.

## 2. Doluluk kontrolü

Her eşik için (0,6 ve 0,8) şu adımlar uygulanıyor:

1. **Tespit:** `TM_CCOEFF_NORMED` skor haritasında eşiği geçen yerel tepeler bulunur ve `cv2.dnn.NMSBoxes` ile üst üste binenler elenir. Her parça için tek bir kutu kalır.
2. **Boş cep:** Boş cepler koyu, parça takılı cepler açık. Program 24 cebin merkezindeki ortalama parlaklığı sıralayıp en büyük boşluğun ortasını eşik alıyor. Sabit bir eşik yerine bu yöntem seçildi, çünkü fikstür B'deki vinyet köşeleri karartıyor.
3. **Doğru yönlü / kusurlu:** Cebin 15 piksel yakınında tespit varsa parça şablona benziyor demektir. Bu parçanın ortasındaki koyu delik kontrol edilir: merkez, parçanın açık halkasından belirgin koyu değilse parça "kusurlu" (fikstür B'deki kusurlu parçanın merkez deliği yok).
4. **Ters / eğik:** Tespit yoksa, ya da şablonu döndürmek skoru belirgin artırıyorsa, şablon −180° ile 178° arasında 2'şer derece döndürülerek cepte aranır. Eşiği geçen bir açı bulunursa parça "ters/eğik" sayılır ve açı yazılır. Hiçbir açı eşiği geçmiyorsa parça "kusurlu" sayılır.

Sonuç her cep için doğru cevap dosyasıyla karşılaştırılıyor. Dosyada `aci_derece` olan dolu cepler "ters/eğik", diğer dolu cepler "doğru" olarak kabul ediliyor.

**0,6 ile 0,8 eşiğinin farkı (fikstur_B).** Eşik bir ödünleşim:
- **Düşük eşik (0,6):** Eğimli ışık, gürültü ve bulanıklık yüzünden skoru düşen doğru parçalar yine bulunur. Ama şablona yeterince benzeyen hatalı parçalar da eşiği geçer. 6° eğik parça şablondan çok az farklı olduğu için eşiği rahatça geçip doğru yönlü sayılabilir. Kusurlu parçayı ise yalnızca delik kontrolü yakalar.
- **Yüksek eşik (0,8):** Hatalı parçalar elenir. Ama vinyetin kararttığı köşelerdeki ya da gürültünün skorunu düşürdüğü doğru parçalar da tespit edilemeyebilir ve "ters/eğik" ya da "kusurlu" diye yanlış raporlanabilir.

Hangi cebin hangi eşikte değiştiği `rapor.md`'deki tabloda ✗ işaretiyle görünüyor.

## 3. my_ssd ve my_ncc

İki fonksiyon da kayan pencereyi döngüyle gezmek yerine toplamları parçalara ayırıyor:

- **SSD:** Σ (I − T)² = Σ I² − 2 Σ I·T + Σ T²
- **NCC:** Σ I·(T − T̄) / √(Σ (I − Ī)² · Σ (T − T̄)²). Pay için Σ I·(T − T̄) yeterli, çünkü Σ (T − T̄) = 0.

Her penceredeki Σ I ve Σ I² integral görüntüyle (iki yönlü kümülatif toplam) hesaplanıyor, her biri pencere başına 4 işlem. Σ I·T terimi için şablonun her pikseli bir kez dolaşılıyor: görüntünün o piksel kadar kaydırılmış hali piksel değeriyle çarpılıp toplanıyor. Böylece bellekte pencere sayısı × şablon boyutu büyüklüğünde bir ara dizi oluşmuyor.

OpenCV ile karşılaştırma iki ölçüyle yapılıyor:
- **Piksel farkı:** En büyük mutlak fark, ortalama mutlak fark ve en büyük farkın skor aralığına oranı. Fark sıfır olmayabilir, ama çok küçük olması beklenir. Bizim fonksiyonlar float64 ile doğrudan topluyor, OpenCV ise float32 ve büyük şablonlarda Fourier dönüşümüyle hesaplıyor. SSD'nin değerleri 10⁸ mertebesinde olduğu için mutlak fark büyük görünebilir; bu yüzden aralığa oranı da yazdırılıyor.
- **Süre:** OpenCV'nin çok daha hızlı olması beklenir. Optimize edilmiş C++ kodu, SIMD ve DFT kullanıyor. Bizim fonksiyonumuz ise şablonun 68 × 68 = 4624 pikselinin her biri için bütün görüntü üzerinde bir NumPy işlemi yapıyor.

**Eğimli ışıkta hangisi daha dayanıklı?** NCC. SSD ham parlaklıkları karşılaştırıyor. Fikstür B'de ışık bir yandan öbür yana azalıyor, köşeler de vinyetle kararıyor. Karanlık bölgedeki doğru bir parça, sırf daha koyu olduğu için şablondan büyük fark alır. Şablonla aynı parlaklıkta ama şekli farklı bir bölge ise daha küçük fark alabilir. NCC her pencerenin ortalamasını çıkarıp standart sapmasına böldüğü için pencere içindeki a·I + b biçimindeki her parlaklık ve kontrast değişikliğinden etkilenmiyor; yalnızca desenin şekline bakıyor. Program iki fonksiyonun birbiriyle çakışmayan en iyi 17 tepesinin (17 = dosyadaki doğru yönlü parça sayısı) kaçının doğru cebe düştüğünü sayıyor ve `m3_fikstur_B_ssd_ncc.png` dosyasında gösteriyor.

## 4. Videoda sayım

1. Her karede `TM_CCOEFF_NORMED` skor haritası bir kez hesaplanıyor. 0,5'i geçen yerel tepeler saklanıyor, böylece farklı eşikler için video yeniden işlenmeden sayım tekrarlanabiliyor.
2. Seçilen eşik ve `NMSBoxes` ile her karedeki parçalar bulunuyor.
3. **Takip:** Bant sağa 6 piksel/kare gidiyor. Her iz bir sonraki karede yaklaşık 6 piksel sağda aranıyor; en fazla 15 piksel sapmaya izin veriliyor. Bir parça birkaç karede bulunamazsa beklenen konum her kare için 6 piksel ilerletiliyor. 5 kare boyunca görülmeyen iz siliniyor.
4. **Sayım:** Bir izin merkezi bir karede çizginin solundayken sonraki karede x = 480'e ulaşır ya da geçerse iz sayılıyor. Her iz yalnızca bir kez sayılıyor. Çizginin sağında başlayan iz hiç sayılmıyor.
5. **Doğru cevapla karşılaştırma:** Bizim saydığımız her geçiş, doğru cevap dosyasındaki ±3 kare içindeki geçişle eşleştiriliyor. Böylece yalnızca toplam sayı değil, neyin sayıldığı da belli oluyor: doğru hedef, kare pul, somun, fazla sayım ya da kaçırılan hedef.

Çıktı videoları (`m4_kolay_sayim.mp4`, `m4_zor_sayim.mp4`) o video için en az hata yapan eşikle yazılıyor. Videolarda sayım çizgisi, bulunan parçaların kutuları ve skorları, sol üstte de sayaç görünüyor.

## 5. Eşik ve şablon analizi

Zor videoda eşik 0,50'den 0,90'a 0,05'lik adımlarla değiştiriliyor. Her eşik için tabloya şunlar yazılıyor: toplam sayım, doğru hedef, sayılan kare pul ve somun, fazla sayım ve kaçırılan hedef. Program iki sınırı tablodan kendisi buluyor:

- **Parçaların kaçmaya başladığı eşik:** Eşik yükselirken ilk kez hedef kaçırılan değer. ±10° dönme, ışık titremesi ve gürültü bazı karelerde hedefin skorunu düşürüyor. Eşik bunun üstüne çıkınca parça o karelerde bulunamıyor ve iz kopuyor.
- **Kare pul ve somunun sayılmaya başladığı eşik:** Eşik düşerken ilk kez hedef olmayan parçanın sayıldığı değer. Kare pul ve somun da açık renkli, ortası delikli metal parçalar. Şablonla korelasyonları sıfır değil, orta düzeyde. Eşik bu seviyeye inince onlar da "parça" sayılıyor.

İyi bir eşik bu iki sınırın arasında olmalı. Aralık darsa, yani iki sınır birbirine yakınsa, tek şablonla güvenilir sayım zorlaşır.

**Fikstür şablonu videoda.** `sablon_parca.png` kolay videoda da aranıyor. Program iki şablonun videodaki en yüksek skorunu ve aynı eşikle yaptığı sayımı yan yana yazıyor. Fikstür şablonunun skoru belirgin düşük çıkıyorsa, aynı eşikle parçaların çoğu kaçırılır. Bunun nedeni şablonun yalnızca parçayı değil, çevresini de içermesi. Fikstür şablonunda parçanın etrafında cep halkası ve fikstürün metal zemini var; videoda ise parçanın etrafı konveyör bandı. Ayrıca ışık, ölçek, kenar yumuşaklığı ve gürültü iki sahnede farklı. Şablon eşleştirme pikselleri doğrudan karşılaştırdığı için bu farkların hepsi skoru düşürüyor. Eşiği düşürmek bunu çözmez, çünkü o zaman kare pul ve somun gibi benzer cisimler de eşiği geçer. Bu yüzden şablon, arandığı sahneden, aynı ışık ve ölçekte kırpılmalı. BENIOKU dosyasındaki not da bunu söylüyor.
