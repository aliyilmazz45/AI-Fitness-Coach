"""Render completed G4 evidence as a readable Markdown report; no data processing."""
import csv
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/g4_data_audit"


def main():
    audit=json.loads((OUT/"audit.json").read_text(encoding="utf-8"))
    gate=json.loads((OUT/"quality_gates.json").read_text(encoding="utf-8"))
    with (OUT/"exercise_source_matrix.csv").open(encoding="utf-8",newline="") as handle:
        matrix=list(csv.DictReader(handle))
    lines=["# G4 — gerçek dosya, etiket ve sızıntı denetimi", "",
      "7 Aralık 2026. Otomatik dosya/etiket denetimi ve ilk kalite kapıları tamamlandı; G4'ün kişi/yakın kopya/indexleme sorunları açık. Eğitim veya nihai split oluşturulmadı.","",
      "## Gerçek kaynak kapsamı","",
      "| Kaynak | Dosyalar | Etiket kapsamı |","|---|---|---|",
      "| Seven Fitness V3 | 1.042 RGB video | Video düzeyinde good/bad; hazır tekrar sınırı yok |",
      "| REHAB24-6 | 130 RGB video, 65 eşzamanlı kayıt grubu, 10 kişi ID | 1.072 fiziksel tekrar; 2.144 tekrar/görünüm satırı |",
      "| REHAB26 | 90 NPY: 45 pixel +45 world; 15 kayıt grubu, 5 kişi ID | 1.665 fiziksel tekrar; 4.995 tekrar/görünüm satırı |",
      "| Sitting | 1.595 görüntü | Önceki1.580 tek etiketli aday ve15 etiket karantinası korunur |","",
      f"13 hareketin tamamının dosyası var. 1.172 RGB videonun başlangıç/orta/son kare probu geçti; toplam kamera süresi {audit['total_rgb_duration_s']/3600:.2f} saat. Eşzamanlı açıların süreleri bu toplamda ayrı, fiziksel tekrar sayısında tek sayılır. Üç kare probu tüm videonun bozulmadan açıldığını kanıtlamaz. REHAB26'nın90 dizisi tarandı, NaN/Inf içeren eklem-kare sayısı {audit['rehab26_invalid_joint_frames']}; düşük visibility ayrı maskelenmelidir.","",
      "## Kritik kalite bulguları","",
      f"- Video SHA-256 denetimi: {len(audit['exact_video_duplicate_groups'])} byte-identik grup, {sum(len(g['paths'])-1 for g in audit['exact_video_duplicate_groups'])} fazla kopya. Bazı gruplarda form/hareket/kişi metadata çelişiyor.",
      f"- Seven: {gate['seven_quarantined_videos']} çelişkili/uygunsuz kayıt karantina manifestinde; {gate['seven_redundant_exact_copies']} tutarlı tam kopya aday listesinden ayrıldı. Kalan **{gate['seven_candidate_videos']} kaynak adayı**, nihai eğitim verisi onayı değildir. Ham dosyalar ve etiketleri değiştirilmedi.",
      f"- Seven26 kişi ID'si, aynı içerik farklı ID'lerde görüldüğü için {gate['seven_conservative_subject_groups']} konservatif split grubuyla temsil edilir. Bu gerçek kişi kimliği eşlemesi değil, sızıntıyı önleyen bir kısıttır.",
      f"- REHAB24: sıfır tabanlı/dahil aralık varsayımı altında {gate['flagged_physical_repetitions']} fiziksel tekrarın {gate['flagged_repetition_views']} kamera görünümü sınır adayı. Bu6 RGB dosyası ayrıca sırayla sonuna kadar decode edildi. İndeks başlangıcı/uzunluk çözülmeden bu tekrar-görünüm satırları eğitime alınmaz; sınırları sessizce kırpılmaz. REHAB26'da4.995 sınır satırı world uzunlukları içinde.",
      f"- Sitting: {len(audit['sitting_exact_pixel_duplicate_groups'])} birebir piksel kopya grubu; sunulan split'ler arasında bu tür kopya grubu {len(audit['sitting_exact_pixel_cross_split_groups'])}. Bunun yanında farklı dosya aileleri arasında {audit['sitting_near_duplicate_candidates']} dHash benzerlik adayı, bunların {audit['sitting_near_candidates_cross_split']} tanesi sunulan split sınırını geçiyor. Bunlar674 kesin kopya değildir; otomatik etiket/split değişikliği yapılmadı.",
      "- Bir cross-split oturma görüntü çifti görsel incelendi: çok benzer sahne/poz kareleri var. Tam kişi/oturum kimliği kanıtlanmadı; hazır train/test'e güvenerek başarı raporlanamaz.",
      "- REHAB24 extra-person işaretleri görünüm bazında taşındı. Arka plandaki kişiye pose çıkarma riski G5'te hedef kişi takibiyle denetlenmeli. Mocap kalite işareti RGB'nin bozuk olduğu anlamına gelmez.","",
      "## Hareket-kaynak matrisi — ham dosya ve gerçek etiket sayımı","",
      "Sayım öncesi/sonrası karıştırılmaz: aşağıdaki Seven sayıları ham video etiketidir; aday sayıları sonraki tabloda. REHAB etiket sayıları fiziksel tekrar başınadır, farklı kameralarla çarpılmaz. Kişi sayıları kaynak içi ID'dir, kaynaklar arasında toplanmaz.","",
      "| ID / hareket | Kaynak | Dosya | Kişi ID | Doğru | Hatalı | Birim | Sınır adayı görünüm |",
      "|---|---|---:|---:|---:|---:|---|---:|"]
    for r in matrix:
        lines.append(f"| {r['exercise_id']} {r['exercise']} | {r['source_id']} | {r['asset_count']} | {r['source_subject_count']} | {r['correct_label_units']} | {r['incorrect_label_units']} | {r['label_unit']} | {r['out_of_bounds_rep_views']} |")
    lines += ["","### Seven kalite kapısı sonrası kaynak adayları","","| ID | Tekil aday video |","|---|---:|"]
    for key,count in sorted(gate["seven_candidate_class_counts"].items()):
        lines.append(f"| {key} | {count} |")
    lines += ["","## Açık kapılar ve sonraki adım","",
      "G4 açık: REHAB24/26 katılımcı örtüşmesi; oturma yakın kopya/oturum grupları ve kişi bağımsızlığı; REHAB24 indeks sınırlarının çözümü; bütün RGB karelerinin tam decode'u. Aynı ID farklılığı farklı insan kanıtı değildir. Bu konular çözülmeden birleşik kişi-bağımsız skor veya eğitime hazır onayı yok.","",
      "G5 sıradaki bağımsız iş: karantina dışı küçük RGB örneklerde aynı Full pose modelinden image/world çıkarımı; REHAB26 pixel/world adaptörü ve33×4+mask+timestamp ortak şeması. Pilot kayıtları eğitim/validation/test olarak ayrılmış sayılmaz; model eğitimi güvenli split sonrasında.","",
      "## Yeniden üretim ve kanıt","",
      "```powershell", ".\\.venv\\Scripts\\python.exe scripts/audit_training_data.py",
      ".\\.venv\\Scripts\\python.exe scripts/build_audited_candidates.py",
      ".\\.venv\\Scripts\\python.exe scripts/write_g4_report.py",
      ".\\.venv\\Scripts\\python.exe tests/test_data_audit.py",
      ".\\.venv\\Scripts\\python.exe tests/test_data_quality_gates.py","```","",
      "Video hash/prob önbelleği boyut, mtime ve OpenCV sürümüyle geçersizleşir; üç kare probu sürümünü de saklar. İlk tam koşu385,58 saniye sürdü; bu otomatik çalışma süresidir, aktif insan iş yükü ölçümü değildir. İlk ad/suffix varsayımı PM_117a/b kayıtlarını dışarıda bırakıyordu; fark sayımla tespit edilip parser düzeltildi ve tüm1.172 videoyla denetim yeniden yapıldı.","",
      "4 anlamlı denetim testi geçti: harf ekli kayıt kimliği ve sınırın kırpılmaması; byte-identik çelişkilerin tümünün karantinası ve farklı kaynak ID'li kopyaların tek konservatif split grubunda kalması. Bunlar model başarısı veya gerçek tekrar sayma testi değildir.","",
      "Makine raporları: [audit.json](../results/g4_data_audit/audit.json), [quality_gates.json](../results/g4_data_audit/quality_gates.json), [matris CSV](../results/g4_data_audit/exercise_source_matrix.csv), [Seven karantina](../results/g4_data_audit/seven_quarantine.csv), [tekrar/görünüm karantinası](../results/g4_data_audit/repetition_view_quarantine.csv), [oturma benzerlik adayları](../results/g4_data_audit/sitting_near_duplicate_candidates.csv).","",
      "Hiçbir özel eğitim kaydı, yeni büyük indirme, manuel yeniden etiketleme veya model eğitimi yapılmadı.13 egzersiz kapsamı korunur."]
    target=ROOT/"docs/DATA_AUDIT_G4.md"
    target.write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(target)


if __name__=="__main__":
    main()
