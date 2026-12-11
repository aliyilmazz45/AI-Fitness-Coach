"""Account for every delivery requirement without promoting research to acceptance."""
import csv,json,re,sys
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]


def build():
    out=ROOT/'results/final_review';out.mkdir(exist_ok=True)
    counts=json.loads((ROOT/'results/all_counters/summary.json').read_text())
    camera=json.loads((ROOT/'results/camera_final_smoke.json').read_text())
    perf=json.loads((out/'performance_video.json').read_text())['worker_performance']
    models={eid:json.loads((out/'source_models'/f'{eid}.json').read_text()) for eid in [f'E{i:02d}' for i in range(1,14)]}
    assert set(models)==set(counts['results']) and len(models)==13
    assert all(s['test_arrays_opened'] is False and s['new_model_fits']==0 and s['counter_updated'] is False for s in models.values())
    log=(out/'runtime_tests.log').read_text();assert 'Ran 227 tests' in log and 'OK (skipped=12)' in log
    with (ROOT/'tests/test_cases.csv').open(encoding='utf-8',newline='') as stream:cases=list(csv.DictReader(stream))
    coverage=[]
    blocked={'automatic':'Live recognizer/unknown-rest not accepted; only registered-source inference',
             'correct_form':'Source-unit form accuracy 58.18%; no accepted live provider',
             'incorrect_form':'No accepted per-error live form localization',
             'counter':'13 counter profiles unaccepted; see measured errors/no-GT sources',
             'camera_angle':'No accepted live view/angle classifier'}
    for case in cases:
        status='BLOCKED' if case['scenario'] in blocked else 'PARTIAL_SOFTWARE_EVIDENCE_LIVE_NOT_RUN'
        reason=blocked.get(case['scenario'],'Unit/integration infrastructure checked; physical end-to-end scenario not accepted')
        if case['exercise_id']=='POSTURE':
            status='BLOCKED_CAMERA_ACCEPTANCE';reason='Source posture pilot exists; physical camera could not be opened'
        coverage.append(dict(case_id=case['case_id'],exercise_id=case['exercise_id'],scenario=case['scenario'],delivery_status=status,
            original_product_status=case['status'],reason=reason,software_test_log='results/final_review/runtime_tests.log'))
    assert len(coverage)==154
    with (out/'acceptance_coverage.csv').open('w',encoding='utf-8',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(coverage[0]));w.writeheader();w.writerows(coverage)
    report=dict(schema='non_document_delivery_review_v1',checked_at_utc=datetime.now(timezone.utc).isoformat(),
        requested_scope='All remaining project work except PDF/PPTX',all_requested_work_completed=False,
        requirements_removed=False,PDF_created=False,PPTX_created=False,required_exercises=13,posture_required=True,
        source_inference_exercise_coverage=sorted(models),source_inference_reference_units=sum(s['reference_units'] for s in models.values()),
        counter_geometry_parity_checks=counts['geometry_scalar_parity_checks'],runtime_tests=dict(total=227,passed=215,skipped=12),model_tests_passed=25,
        camera_opened=bool(camera['worker_processed_frames']),camera_errors=camera['errors'],recorded_camera_frames=0,
        recorded_video_performance=perf,active_real_counter_profiles=0,live_form_provider_active=False,live_recognizer_accepted=False,
        form_accuracy_conditional_validation=.5817950350095481,recognition_accuracy_conditional_validation=.9535327816677276,
        product_cases_reviewed=154,product_cases_changed_to_PASS=0,new_model_fits=0,test_arrays_opened=False,
        blockers=['Reliable count acceptance is missing: Seven has no rep-count GT, measured source count errors remain high',
            'Reliable live form is not accepted; current source-unit form accuracy is 58.18 percent',
            'Live automatic recognition including rest/unknown is not accepted',
            'Physical camera access failed; real camera exercise/posture/angle acceptance not performed',
            '154 product cases have no full live acceptance; global REHAB24/26 identity remains unresolved',
            'Fresh machine/network installation and hardware endurance acceptance not performed'])
    (out/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    text=['# PDF/PPTX dışındaki teslim durumu — D78 / 11 Aralık 2026','',
        '**İstenen bütün işler tamamlanmış değildir.** Bu paket kalan yazılımı ve kabul durumunu birlikte ölçtü; başarısız veya ölçülemeyen özellikler açılmadı. PDF ve PPTX hazırlanmadı.13 egzersiz+bağımsız POSTURE kapsamı değişmedi.','',
        '## Tamamlanan çalışma','',
        '-13 hareketin her biri için gerçek validation kaydında frozen tanıma/form model hattı çalıştırıldı. Toplam '+str(report['source_inference_reference_units'])+' kaynak birimi; yeni bir accuracy ölçümü değildir.',
        '-13 sayacın güncel world özellikleriyle ortak TRAIN kalibrasyon adayı ve kesintisiz validation değerlendirmesi yapıldı.3.371 bağımsız skaler geometri eşleşmesi kontrol edildi.',
        '-Her işlenen kareyi kapsayan performans ölçümü eklendi; GUI tarafından gösterilmeyen kareler ölçümden düşmez.',
        '-227 runtime test:215PASS/12 bağımlılık SKIP; ayrı Torch ortamında25 model testi PASS. Kamera kaydı yapılmadı, yeni eğitim/test-set değerlendirmesi yok.',
        '-154 ürün kabul vakası tek tek nedenleriyle listelendi; fixture testlerinden ürün PASS sonucu türetilmedi. Orijinal test_cases.csv korunur.','',
        '## Sayaç sonuçları','',
        'Sabit protokol: yalnız TRAIN kayıtlarından p10/p90 aralıkları, kayıt başına eşit ağırlıklı medyan; validation üzerinde tekrar eşik arama yok. Baseline/target sabit0,2/0,8; mevcut tam çevrim motoru. Sayım ile form ayrıdır; tüm olayların formu belirsizdir.','',
        '| Hareket | Validation kayıt | Sayı etiketiyle karşılaştırılan kayıt | MAE | Tam sayı eşleşmesi |',
        '| --- | ---: | ---: | ---: | ---: |']
    for eid,r in counts['results'].items():
        mae='ölçülemez' if r['validation_count_MAE'] is None else f"{r['validation_count_MAE']:.2f}"
        exact='ölçülemez' if r['exact_count_fraction'] is None else f"%{100*r['exact_count_fraction']:.1f}"
        text.append(f"| {eid} | {r['validation_recordings']} | {r['comparison_recordings']} | {mae} | {exact} |")
    text+=['','Seven video etiketleri tekrar sayısı GTsi değildir. REHAB24 sayıları koşullu kaynak anotasyonu; kesin olay sınırları doğrulanmadı. REHAB26 yayımlanmış tekrar görünümü sayılarıdır; kamera görünümleri bağımsız kişi/tekrar sanılmaz. Yan/aktif bacak bilgisi uygun yerde kaynak metadatasıdır; canlı taraf tanıma başarısı değildir. Görüntü kadrajı/ready kapıları bu world-only replay içinde kabul edilmiş sayılmaz. Bu nedenle13 sayaç profili kapalı kaldı.','',
        '## Performans ve kamera','',
        f"Gerçek129RGBkarelik hazır dosyada işleme {perf['processing_fps']:.2f} FPS; pose p95 {perf['pose_p95_ms']:.2f} ms, worker pipeline p95 {perf['pipeline_p95_ms']:.2f} ms. Bütün129işlenen kare ölçüldü. Bu tek dosya/CPU koşusudur; kamera FPSsi veya tüm13hareket için genel performans garantisi değildir.",
        'Kamera0 gerçek açılış denemesi başarısız: '+('; '.join(camera['errors']) or 'kare alınamadı')+'. Kamera/özel video kaydı yok. Donanım envanteri CIM erişimi de izin vermedi; kamera erişimi sağlandı iddia edilmez.','',
        '## Tamamlanmayı engelleyen işler','']
    text += ['- '+b for b in ['Sayaç hataları ve Seven Fitness videolarındaki tekrar sayısı GT eksikliği.',
        'Canlı otomatik tanıma/unknown-rest kabulü; mevcut%95,35 kaynak-birimli sonucun frame modeli gibi kullanılamaması.',
        'Form başarısının%58,18 olması ve güvenilir canlı hata açıklaması kabulünün bulunmaması.',
        'Fiziksel kamera,13 hareket+POSTURE kabulü, görüş/kimlik ve uzun süre testleri.',
        'Temiz makinede kurulum ve154 ürün vakasının tam kabulü.']]
    text += ['','## Çalıştırma ve kanıt','',
        'Baslat.cmd mevcut yerel uygulamayı açar. Kullanım: [USER_GUIDE](USER_GUIDE.md). Modeller diskte kayıtlıdır; bilgisayar kapanınca yeniden eğitmek gerekmez. Kayıtlı hazır-video modeli çalışır; eksik canlı modüller belirsiz/uyarı gösterir.','',
        'Ana makine çıktısı results/final_review/summary.json;154 vaka dökümü acceptance_coverage.csv;13 model çıktısı source_models/E01…E13.json; sayaç ayrıntıları results/all_counters/summary.json; kamera results/camera_final_smoke.json; performans performance_video.json; testler runtime_tests.log.','',
        'Bu rapor bir tamamlanma sertifikası değildir. Kullanıcının tek promptta bütün işleri bitirme talebine rağmen, ölçülen engeller varken projeye tamamlandı etiketi verilmedi.']
    (ROOT/'docs/DELIVERY_STATUS.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    print(json.dumps(dict(all_requested_work_completed=False,source_model_exercises=13,runtime_tests=227,acceptance_cases_reviewed=154,blockers=len(report['blockers']))))


if __name__=='__main__':build()
