"""Distinguish live writers from abandoned JSON status after external termination."""
from datetime import datetime, timezone
import json
from pathlib import Path
from ai_fitness_coach.data.pose_cache import cache_lock


def inspect_job(directory, *, now=None, stale_after_s=60.):
    directory = Path(directory)
    path = directory / 'latest.json'
    if not path.exists():
        return dict(observed_status='not_started', metadata_status=None, writer_active=False, report=None)
    snapshot = path.read_bytes()
    report = json.loads(snapshot)
    metadata_status = report.get('status')
    instant = datetime.now(timezone.utc).timestamp() if now is None else float(now)
    age = max(0., instant - path.stat().st_mtime)
    active = False
    # OS locks disappear on process death; an old PID/status alone is not evidence.
    try:
        with cache_lock(directory):
            pass
    except RuntimeError as exc:
        if 'Another extraction process holds this cache' not in str(exc):
            raise
        active = True
    if metadata_status in {'running', 'running_not_completed'}:
        observed = 'running' if active and age <= stale_after_s else 'running_heartbeat_stale' if active else 'interrupted_no_writer'
    elif active:
        observed = 'writer_active_check_transition'
    else:
        observed = metadata_status
    return dict(observed_status=observed, metadata_status=metadata_status, writer_active=active,
                heartbeat_age_s=round(age, 2), report=report)


def background_status(root):
    root = Path(root)
    current = inspect_job(root / 'results/recognition_counter')
    if current['report'] is not None:
        state = current['observed_status']
        stage = current['report'].get('stage', '')
        if state == 'running':
            return f'Tanima ve sayac deneyi calisiyor: {stage}.'
        if state == 'complete':
            return 'Tanima ve sayac deneyi tamamlandi. Sonuclari_Ac.cmd ile raporu acabilirsin.'
        if state in {'failed','interrupted_no_writer','running_heartbeat_stale'}:
            return 'Tanima/sayac zinciri durdu veya kaydi gecikti; results/recognition_counter/latest.json kontrol edilmeli.'
    raw = inspect_job(root / 'results/rehab26_current_rgb')
    pipeline = inspect_job(root / 'results/current13_pipeline')
    lifecycle = inspect_job(root / 'results/current13_lifecycle')
    count = raw['report'].get('completed_videos', 0) if raw['report'] else 0
    if raw['observed_status'] == 'running':
        return f'Veri hazırlanıyor: {count}/27 video tamamlandı. Yeni eğitim veri hazırlığından sonra başlayacak.'
    if pipeline['observed_status'] == 'running':
        stage = pipeline['report'].get('stage')
        return {'validation_RGB': 'Doğrulama verisi hazırlanıyor; model eğitimi sırada.',
                'assemble_current13': '13 hareketin tanıma ve form eğitim verileri birleştiriliyor.',
                'train_compare_current13': '13 hareket için tanıma ve form modelleri eğitiliyor.',
                'verify_current13': 'Eğitim sonuçları yeniden yüklenerek doğrulanıyor.',
                'report_current13': 'Gerçek eğitim sonuçları raporlanıyor.'}.get(stage, 'Eğitim zinciri veri hazırlığını bekliyor.')
    if lifecycle['observed_status'] == 'running':
        return 'Veri ve eğitim zinciri başlatılıyor; tamamlanan dosyalar korunuyor.'
    if any(j['observed_status'] == 'running_heartbeat_stale' for j in [raw, pipeline, lifecycle]):
        return 'Arka plan ilerleme kaydı gecikti; işlem durumu kontrol edilmeli.'
    if pipeline['observed_status'] in {'failed_or_stopped_requires_inspection', 'stopped_resumable'}:
        return 'Eğitim zinciri durdu; aşama kayıtları kontrol edilmeli.'
    if pipeline['observed_status'] == 'complete_conditional_current13_package_not_live_acceptance':
        return 'Model deneyi tamamlandı; canlı kullanım doğrulaması bekleniyor.'
    if raw['observed_status'] in {'interrupted_no_writer', 'failed_resumable', 'stopped_resumable'}:
        return f'Veri hazırlığı kesildi: {count}/27 video korunuyor. Yeni model eğitimi henüz başlamadı.'
    if raw['report'] and count == 27:
        return '27 eğitim videosu hazır; eğitim zincirinin sonraki aşaması bekleniyor.'
    return ''
