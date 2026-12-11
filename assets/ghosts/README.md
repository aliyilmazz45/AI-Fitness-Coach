# Ghost referansları V3.0

13 hareket için mevcut kaynaklarda doğru etiketlenmiş örneklerden yerel statik JSON rehberleri üretilir: `scripts/build_ghost_references.py`. Gerekli yerel veri/grup/pilot hazırlığı docs/DEVELOPMENT.md içinde açıklanır. Türetilmiş JSON dosyaları ve örnek provenance public Git'e dahil değildir; kaynak veri lisansları geçerlidir, atıflar docs/DATA_SOURCES.md içindedir.

Rehberler provisional source-local train gruplarından seçilir; final split sonrası yeniden kontrol/üretim gerekir. Video düzeyi doğru etiketi anatomik doğruluk veya başlangıç pozu sertifikası değildir. Piksel çakışması/hizalanma şartı yoktur. Hazırlık sonrası Ghost gizlenir, canlı kullanıcı iskeleti kalır. Dosya yoksa uygulama metinsel rehber gösterir. Yeni kamera kaydı oluşturulmaz.
