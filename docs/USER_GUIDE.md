# AI Fitness Coach — yerel kullanım

Proje klasöründeki **Baslat.cmd** dosyasına çift tıkla. Mevcut yerel Python ortamı ve kayıtlı modeller kullanılır. Eğitim başlatıcısını tekrar açman gerekmez; bilgisayarın kapanması ağırlıkları silmez.

## Hazır kaynak videosu

Manuel modda hareketi seç, **Hazır video aç** ile indirilmiş veri setinden bir kayıt aç. Kayıtlı kaynak video bittikten sonra hareket ve uygun manuel seçimde form modeli sonucu aşağıdaki ayrı alanda görünür. Kaynak dışı veya kapalı test videosunda bu analiz yapılmaz. Otomatik modda manuel sınıf varsayılmadığından form sonucu üretilmez.

Bu sonuç video/koşullu tekrar içi/tekrar görünümü etiket birimine aittir. Ekrandaki kaynak dağılımı canlı tekrar sayacı değildir. Form modeli henüz güvenilir canlı kullanım için kabul edilmedi.

## Kamera ve hazırlık

Kamera numarasını seçip **Kamerayı başlat** düğmesini kullan. Kişi ve gerekli eklemler görünür olmalı. Ghost yalnız hazırlık rehberidir; piksel piksel üstüne gelmen gerekmez. Kararlı kadraj ve geri sayımdan sonra Ghost gizlenir, canlı iskelet kalır. Görünmeyen eklem yanlış form sayılmaz.

Bu çalışma ortamında kamera0 açılamadı. Bilgisayarındaki kamera erişimini ve seçili numarayı kontrol et; açılamıyorsa hazır video akışı kullanılabilir. Kamera görüntüsü eğitim verisine veya video kaydına dönüştürülmez.

13 hareketin sayaç motoru vardır ancak gerçek profiller kabul edilmediği için canlı sayaçlar henüz açılmamıştır. Uygulamada belirsiz veya doğrulama bekleniyor yazması bu sınırlamayı gösterir. Canlı otomatik tanıma/unknown-rest ve güvenilir form tamamlanmış değildir.

## Oturma duruşu

Oturma modunu seç. Yandan baş, omuz ve kalçanın görünmesini sağla. Deneysel duruş sınıfı ve uygun/uygunsuz/ölçülemeyen süreleri ayrı gösterilir. Bu mod tekrar saymaz. Kaynak görüntü pilotu fiziksel kamera doğrulamasının veya tıbbi değerlendirmenin yerini tutmaz.

## Durdurma

**Durdur** düğmesi tamamlanmamış çevrimi keser, eski uyarıları temizler ve varsa kaynak model işini iptal eder. Yarım bırakılan videonun tam kaynak sonucu gösterilmez. Hareket/mod değiştirince önceki sonuç yeni seansa taşınmaz. Hazır kaynak analizi için yeni seçime uygun videoyu yeniden aç.

Güncel kabul durumu: [PUBLIC_STATUS](PUBLIC_STATUS.md). PDF/PPTX bu teslim paketine dahil değildir.
