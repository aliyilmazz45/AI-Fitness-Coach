# AI Fitness Coach — yerel kullanım

Proje klasöründeki **Baslat.cmd** dosyasına çift tıkla. Mevcut yerel Python ortamı ve kayıtlı modeller kullanılır. Eğitim başlatıcısını tekrar açman gerekmez; bilgisayarın kapanması ağırlıkları silmez.

## Hazır kaynak videosu

Manuel modda hareketi seç, **Hazır video aç** ile indirilmiş veri setinden bir kayıt aç. Kayıtlı kaynak video bittikten sonra hareket ve uygun manuel seçimde form modeli sonucu aşağıdaki ayrı alanda görünür. Kaynak dışı veya kapalı test videosunda bu analiz yapılmaz. Otomatik modda manuel sınıf varsayılmadığından form sonucu üretilmez.

Bu sonuç video/koşullu tekrar içi/tekrar görünümü etiket birimine aittir. Ekrandaki kaynak dağılımı canlı tekrar sayacı değildir; canlı sayım ve tekrar formu (D79) aynı video oynarken ayrıca ekranda görünür.

## Kamera ve hazırlık

Kamera numarasını seçip **Kamerayı başlat** düğmesini kullan. Kişi ve gerekli eklemler görünür olmalı. Ghost yalnız hazırlık rehberidir; piksel piksel üstüne gelmen gerekmez. Kararlı kadraj ve geri sayımdan sonra Ghost gizlenir, canlı iskelet kalır. Görünmeyen eklem yanlış form sayılmaz.

D79 kontrolünde bu bilgisayarda Kamera 0 açıldı (DirectShow, 640×480). Açılmazsa Windows Ayarlar → Gizlilik → Kamera altında masaüstü uygulamalarının kameraya erişimine izin ver ve başka bir uygulamanın kamerayı kullanmadığından emin ol. Kamera görüntüsü eğitim verisine veya video kaydına dönüştürülmez.

## Sayım ve form (D79)

**Manuel mod:** hareketi seç → Ghost/kadraj hazırlığı ve geri sayım → "Hazır" olunca tam çevrim sayımı başlar. Sayaç senin kendi hareket aralığını hareket sırasında öğrenir; sabit açı eşiği yoktur. Her tamamlanan tekrar için form sonucu (Doğru / Hatalı / Belirsiz) ve hatalıysa en belirgin sapan ölçüm metin ve kırmızı iskelet bölgesiyle gösterilir. Toplam = Doğru + Hatalı + Belirsiz.

**Otomatik mod:** "Otomatik tanıma (canlı)" seç. Son 3 saniyelik hareketten egzersiz tanınır; ~2 saniye kararlı kalınca o hareket için sayım başlar (ilk 1–2 tekrar bu sürede sayılmayabilir). Hareket yoksa "Dinlenme", güven düşükse "Bilinmeyen hareket" yazar ve sayım yapılmaz.

Doğrulama durumu: E01, E08–E13 sayacı kaynak tekrar etiketleriyle doğrulandı; E02–E07 sayacı çalışır ama kaynakta tekrar sayısı olmadığından doğrulanamadı. E02–E07 formu set (video) düzeyinde değerlendirilir. Ayrıntılı sonuçlar: [D79_RESULTS](D79_RESULTS.md).

**D80 güncellemesi:** Form artık omuz kaldırma, başı yana eğme, kolu öne/yana kaçırma, topuk kalkması ve gövde dönmesi gibi hataları da ölçer. E13 (omuz ekstansiyonu) sayımı kolun gövdeye göre öne/arkaya açısıyla yapılır. Kadraj hazır olduktan sonraki ilk tekrar artık kaybolmaz. En iyi sonuç için egzersiz yapan kol/bacak kameraya dönük olmalı (önden tam karşıdan değil, hafif çapraz durmak çoğu harekette daha iyi ölçülür).

**D81 güncellemesi:** E12 (V-W kol egzersizi) formu yalnız vücut kameraya yandan ya da çapraz (yaklaşık 30–90°) dönükken değerlendirilir; tam önden çekimde tekrar sayılmaya devam eder ama formu "belirsiz" gösterilir ve hazırlık ekranı ve Ghost rehberi çapraz duruşu gösterir. Diğer hareketlerde açı kısıtı yoktur.

## Oturma duruşu

Oturma modunu seç. Yandan baş, omuz ve kalçanın görünmesini sağla. Deneysel duruş sınıfı ve uygun/uygunsuz/ölçülemeyen süreleri ayrı gösterilir. Bu mod tekrar saymaz. Kaynak görüntü pilotu fiziksel kamera doğrulamasının veya tıbbi değerlendirmenin yerini tutmaz.

## Durdurma

**Durdur** düğmesi tamamlanmamış çevrimi keser, eski uyarıları temizler ve varsa kaynak model işini iptal eder. Yarım bırakılan videonun tam kaynak sonucu gösterilmez. Hareket/mod değiştirince önceki sonuç yeni seansa taşınmaz. Hazır kaynak analizi için yeni seçime uygun videoyu yeniden aç.

Güncel kabul durumu: [PUBLIC_STATUS](PUBLIC_STATUS.md). PDF/PPTX bu teslim paketine dahil değildir.
