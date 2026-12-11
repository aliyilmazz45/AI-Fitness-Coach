"""Save measured gains, regressions and coverage as a source-unit report."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]


def report():
    pointer = json.loads((ROOT / 'results/form_duration_trial/latest.json').read_text())
    path = ROOT / pointer['summary_path']; s = json.loads(path.read_text())
    if not json.loads(path.with_name('verification.json').read_text())['passed']: raise ValueError('Verify before reporting')
    old = s['original_joint_CNN_validation']; new = s['conditional_validation']
    old_good_error = old['confusion_matrix'][1][0]; old_bad_error = old['confusion_matrix'][0][1]
    new_bad_error = new['form']['confusion_matrix'][0][1]
    text = f'''# Form değerlendirmesi — süre ve öğrenme hedefi deneyi

Run: `{s['run_id']}`. Kaynak birimi video / koşullu tekrar içi görünüm / tekrar görünümüdür. Sonuçlar koşullu doğrulamadır; global kişi bağımsızlığı, nihai test veya canlı kullanım kabulü değildir.

## Sonuç

| Ölçüm | Önceki ortak CNN | Yeni ayrı form modeli |
| --- | ---: | ---: |
| Doğrulama doğruluğu | %{old['accuracy']*100:.2f} | %{new['form']['accuracy']*100:.2f} |
| Doğrulama Macro F1 | {old['macro_f1']:.5f} | {new['form']['macro_f1']:.5f} |
| Hatalı hareketi doğru sayma | {old_good_error} | {new['false_correct']} |
| Doğru hareketi hatalı sayma | {old_bad_error} | {new_bad_error} |
| Ölçülemeyen doğrulama örneği | 6 | {new['unknown']} |

Doğruluk kazancı {(new['form']['accuracy']-old['accuracy'])*100:.2f} yüzde puandır; sınırlıdır. Hatalı hareketi doğru sayma azalırken gereksiz hatalı uyarılar artmıştır. Form başarısı hâlâ yeterli değildir. Mevcut %95,35 tanıma modeli değiştirilmedi. Yeni model kamera/GUI/sayaçta otomatik etkinleştirilmedi.

## Teşhis ve kontrollü karşılaştırma

Eski TRAIN envanterinde 5207 kaynak referansın816'sında pencere yoktu; 808'i iki saniyelik pencereye kısa geliyordu; 6'sı kaynak sınırı karantinasında, 2'si kalite koşulları nedeniyle kullanılamıyordu. Yeni20örnek/20Hz form penceresi veri uydurmadan veya görünürlük eşiğini düşürmeden kısa tekrarları kullanabilir kıldı. Kullanılamayan TRAIN referansı `{s['empty_TRAIN_by_variant']['form_40']}` → `{s['empty_TRAIN_by_variant']['form_20']}`. Doğrulama paydasındaki1571referansın tamamı korunur; boş örnekler unknown sayılır.

Her kaynağın orijinal TRAIN kişileri3gruba ayrıldı; toplam18gerçek iç fit +1seçilmiş final fit yapıldı. Aynı kişi/kayıt/kamera bütünlüğü korundu. Her fold scaler'ı yalnız o fold'un TRAIN kişileriyle fit edildi. Dış validation,1s/2s kararına veya epoch seçimine girmedi; sabit12epoch sonu kullanıldı. Finalde13hareketin tamamı aynı form dalında var.

| İç TRAIN grup değerlendirmesi | 2 saniye | 1 saniye |
| --- | ---: | ---: |
| Tüm referanslarla accuracy | %{s['internal_OOF']['form_40']['form']['accuracy']*100:.2f} | %{s['internal_OOF']['form_20']['form']['accuracy']*100:.2f} |
| Tüm referanslarla Macro F1 | {s['internal_OOF']['form_40']['form']['macro_f1']:.5f} | {s['internal_OOF']['form_20']['form']['macro_f1']:.5f} |
| Her iki yöntemin ölçebildiği örneklerde hatalı→doğru | {s['selection']['common_false_correct_control']} | {s['selection']['common_false_correct_candidate']} |

Önceden tanımlı pooled/eşit-kaynak F1 ve ortak ölçülebilir örneklerde yanlış doğru kararı koşulları geçti.1s penceresi bu TRAIN kanıtıyla seçildi; final doğrulamada yeniden seçilmedi.

Kontrol ve aday aynı CNN/mean pooling, aynı başlangıç ağırlıkları, aynı TRAIN kaynak etiketleri ve aynı egzersiz×form hücresi dengeli loss kullanır; fark süre penceresidir. Önceki ortak CNN ile final karşılaştırmada ise hem formun ayrı öğrenilmesi hem egzersiz dengesi hem süre değişmiştir; final kazancın tamamı tek başına pencere süresine atfedilemez.

NumPy1.26/2.5 ortamları arasındaki tam %45 sınırındaki float32 karşılaştırması da saptandı. Yeni indeks görünür eklem sayılarını tam kesirle karşılaştırır. Eski40örnekli pencerelerin tamamı bu yöntemle birebir yeniden üretildi: değişen kontrol referansı `{sum(s['exact_fraction_control_window_changes_by_source'].values())}`. Eski veri, kod, model veya raporların üzerine yazılmadı. Düşük güvenli/görünmeyen eklemler doldurulmadı; etiketler karelere kopyalanmadı.

## Kaynak bazlı final doğrulama

| Kaynak | Referans | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
'''
    for source, m in s['per_source_validation'].items():
        text += f"| {source} | {m['references']} | %{m['form']['accuracy']*100:.2f} | {m['form']['macro_f1']:.5f} |\n"
    text += f'''
Kaynaklar arasında ve bazı hareketlerde genelleme zayıf kalıyor. Basit pencere düzeltmesi bu problemi tamamen çözmedi. Sonraki çalışma formun hangi eklem/hata türlerinde gerçekten gözlenebildiği, bedene göre geometrik temsil ve güvenilir belirsizlik kararı ile ürün entegrasyonudur. Validation tekrar tekrar eşik ayarlamak için kullanılmayacak.

## Kanıt

- Frozen model teşhisi: `results/current13_form_diagnostics/latest.json`, ilgili run'da `predictions.csv` ve `summary.json`.
- Süre/kaynak sınırı ayrımı: aynı run altındaki `duration_exclusion_audit.json` (yalnız TRAIN metadata).
- Deney: `results/form_duration_trial/{s['run_id']}/`; protocol,train_index,fold_plan,folds,OOFpredictions ve selection_before_validation kayıtları.
- Bağımsız `verification.json`:18checkpoint/scaler refit ve tahmin replay'i, final TRAIN scaler ve validation replay'i PASS. Kapalı test açılmadı.
- Form checkpoint: `{s['final_checkpoint']}`. Strict research loader: `inference/duration_form.py`;1s kaynak-birimli form başlığı, tanıma ağı değildir.

![Ölçülen değişiklikler](../results/form_duration_trial/{s['run_id']}/comparison.png)
'''
    replacements = {'referansın816': 'referansın 816', 'bunların813': 'bunların 813', 'Yeni20örnek/20Hz': 'Yeni 20 örnek / 20 Hz',
                    'paydasındaki1571referansın': 'paydasındaki 1.571 referansın', 'kişileri3gruba': 'kişileri 3 gruba',
                    'toplam18gerçek': 'toplam 18 gerçek', '+1seçilmiş': '+ 1 seçilmiş', 'validation,1s/2s': 'validation, 1 s / 2 s',
                    'sabit12epoch': 'sabit 12 epoch', 'Finalde13hareketin': 'Finalde 13 hareketin', 'geçti.1s': 'geçti. 1 s',
                    'NumPy1.26/2.5': 'NumPy 1.26 / 2.5', 'Eski40örnekli': 'Eski 40 örnekli', 'protocol,train_index,fold_plan,folds,OOFpredictions': 'protocol, train_index, fold_plan, folds, OOF predictions',
                    ':18checkpoint': ': 18 checkpoint', ';1s': '; 1 s'}
    for a, b in replacements.items(): text = text.replace(a, b)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    panels = [('Form accuracy (conditional validation)', [old['accuracy']*100, new['form']['accuracy']*100], ['Joint CNN', 'Form-only 1 s'], 100),
              ('Form Macro F1 (conditional validation)', [old['macro_f1']*100, new['form']['macro_f1']*100], ['Joint CNN', 'Form-only 1 s'], 100),
              ('Incorrect movement predicted correct (validation)', [old_good_error, new['false_correct']], ['Joint CNN', 'Form-only 1 s'], 770),
              ('Usable TRAIN source units (%)', [(5207-s['empty_TRAIN_by_variant'][v])/5207*100 for v in ['form_40','form_20']], ['2 s control', '1 s candidate'], 100)]
    for ax, (title, values, names, maximum) in zip(axes.flat, panels):
        bars = ax.bar(names, values, color=['#64748b', '#0891b2']); ax.set_title(title, fontsize=10); ax.set_ylim(0, maximum * 1.08)
        ax.bar_label(bars, labels=[f'{v:.2f}' if maximum == 100 else str(int(v)) for v in values], padding=3)
    fig.suptitle('Duration-aware form study: limited accuracy gain, coverage improvement', fontsize=12)
    fig.tight_layout(); fig.savefig(path.with_name('comparison.png'), dpi=160); plt.close(fig)
    (ROOT / 'docs/FORM_DURATION_RESULTS.md').write_text(text, encoding='utf-8')
    path.with_name('report.md').write_text(text.replace('../results/form_duration_trial/' + s['run_id'] + '/', ''), encoding='utf-8')
    print('REPORT', path.with_name('report.md'))


if __name__ == '__main__': report()
