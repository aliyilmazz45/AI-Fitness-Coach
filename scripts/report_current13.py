"""Write the actual comparison as a reviewable report after verified training."""
from datetime import datetime, timedelta, timezone
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def report():
    pointer = json.loads((ROOT / 'results/current13_training/latest.json').read_text())
    source = ROOT / pointer['summary_path']
    summary = json.loads(source.read_text())
    verification = json.loads(source.with_name('verification.json').read_text())
    if not verification['passed']:
        raise ValueError('Generate a report only after independent verification')
    lines = ['# Ortak 13 hareket — güncel RGB deney sonuçları', '',
             'Oluşturma: ' + datetime.now(timezone(timedelta(hours=3))).isoformat(), '',
             '**Bu rapor koşullu kaynak doğrulamasıdır. Canlı ürün kabulü, nihai test veya kaynaklar arası kişi bağımsızlığı kanıtı değildir.**', '',
             '13 hareketin tanıma ve form başlıkları aynı world_torso_v1 RGB özelliklerinden eğitildi. '
             'Model seçimi validation ile yapıldı; scaler yalnız TRAIN verisinde fit edildi. '
             'Seven form etiketleri video, REHAB24 etiketleri koşullu tekrar içi görünüm, REHAB26 etiketleri kaynak tekrar görünümü düzeyindedir. '
             'Bu birimler kare doğruluğu veya bağımsız tekrar sayısı olarak yorumlanamaz.', '',
             '| Mimari | Seçilen epoch | Çalışan epoch | Tanıma accuracy | Tanıma Macro F1 | Manuel form Macro F1 |',
             '| --- | ---: | ---: | ---: | ---: | ---: |']
    for arch, result in summary['architectures'].items():
        metrics = result['validation']
        lines.append(f"| {arch.upper()} | {result['best_epoch']} | {result['epochs_run']} | {metrics['recognition']['accuracy']:.4f} | {metrics['recognition']['macro_f1']:.4f} | {metrics['manual_form']['macro_f1']:.4f} |")
    lines += ['', 'Seçilen aday: **' + summary['selected_architecture'].upper() + '**. Seçim ölçütü: tanıma Macro F1 + 0,3 × manuel form Macro F1.', '',
              '| Mimari / kaynak | Referans görünüm | Kullanılabilir | Tanıma Macro F1 | Manuel form Macro F1 |',
              '| --- | ---: | ---: | ---: | ---: |']
    for arch, result in summary['architectures'].items():
        for name, metrics in result['validation_by_source'].items():
            lines.append(f"| {arch.upper()} / {name} | {metrics['reference_bags']} | {metrics['covered_bags']} | {metrics['recognition']['macro_f1']:.4f} | {metrics['manual_form']['macro_f1']:.4f} |")
    lines += ['', 'Boş/ölçülemeyen kaynak görünümleri değerlendirmeden çıkarılarak başarı şişirilmedi. '
              'Ayrıntılı precision, recall, F1 ve confusion matrix değerleri JSON kanıtındadır. '
              'İki mimarinin checkpoint yeniden yüklemesi, validation tekrarı ve TRAIN scaler yeniden fit kontrolü geçti.', '',
              'Kanıt: `' + pointer['summary_path'] + '`; aynı klasörde `index.json`, `verification.json` ve mimari eğitim geçmişleri.', '',
              'Checkpoint: `' + summary['selected_checkpoint'] + '`.', '',
              'Sonraki ürün paketi: modelin canlı/tekrar birimine uygunluğu, güvenli otomatik tanıma, form belirsizliği, '
              '13 hareket sayacı/Ghost entegrasyonu ve gerçek kullanıcı arayüzü kabulü. Mevcut modeller otomatik olarak arayüzde etkinleştirilmedi.', '']
    text = '\n'.join(lines)
    out = source.parent
    (out / 'report.md').write_text(text, encoding='utf-8')
    # A dependency-free readable local preview; exact metrics stay in the JSON.
    body = '<!doctype html><meta charset="utf-8"><title>AI Fitness Coach · 13 hareket</title><style>body{max-width:1100px;margin:48px auto;padding:0 24px;background:#101827;color:#edf2f7;font:16px/1.65 system-ui}pre{white-space:pre-wrap;font:inherit}h1{color:#7dd3fc}</style><h1>AI Fitness Coach · Ortak 13 hareket</h1><pre>' + html.escape(text) + '</pre>'
    (out / 'report.html').write_text(body, encoding='utf-8')
    (ROOT / 'docs/CURRENT13_RESULTS.md').write_text(text, encoding='utf-8')
    print(json.dumps(dict(report_path=(out / 'report.md').relative_to(ROOT).as_posix(),
                          preview_path=(out / 'report.html').relative_to(ROOT).as_posix())))


if __name__ == '__main__': report()
