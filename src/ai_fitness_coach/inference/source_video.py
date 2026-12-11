"""Complete registered-source evaluation; no live/partial-window label transfer."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from ai_fitness_coach.data.pose_cache import sha256
from ai_fitness_coach.data.form_duration import rebuild_windows


def load_verified_summary(root, relative):
    path=root/relative
    summary=json.loads(path.read_text(encoding='utf-8'))
    qa=json.loads(path.with_name('verification.json').read_text(encoding='utf-8'))
    if not qa.get('passed') or qa.get('summary_sha256')!=sha256(path):
        raise ValueError('Source model independent verification is missing or stale')
    return summary


def resolve_record(root, index, video):
    """Resolve role/path before reading a video, feature or test array."""
    path=Path(video).resolve()
    matches=[r for r in index['recordings'] if (root/r['source_path']).resolve()==path]
    if len(matches)!=1:
        raise ValueError('Bu video doğrulanmış kaynak envanterinde yok; kaynak-birimli analiz çalıştırılmadı.')
    r=matches[0]
    if r['partition'] not in {'train','validation'}:
        raise ValueError('Kapalı test kaydı bu analizde kullanılamaz.')
    if r.get('source_domain')!='current_rgb_full_world':
        raise ValueError('Source domain does not match the frozen RGB checkpoints')
    if sha256(path)!=r['source_sha256']:
        raise ValueError('Kaynak video değişmiş; kayıtlı özellikler bu dosya için kullanılamaz.')
    return r


def source_video_analysis(root, video, *, exercise_id=None):
    root=Path(root).resolve()
    cfg=json.loads((root/'configs/source_video.json').read_text(encoding='utf-8'))
    if (cfg['schema']!='source_video_analysis_v1' or cfg['runtime_activation_allowed'] is not False
            or cfg['test_evaluation_allowed'] is not False or set(cfg['allowed_partitions'])!={'train','validation'}):
        raise ValueError('Invalid source-video analysis contract')
    parent=load_verified_summary(root,cfg['recognition_summary'])
    index_path=(root/cfg['recognition_summary']).with_name('index.json')
    if sha256(index_path)!=parent['index_sha256']:raise ValueError('Source index changed')
    index=json.loads(index_path.read_text(encoding='utf-8'))
    record=resolve_record(root,index,video)
    catalog=json.loads((root/'configs/exercises.json').read_text(encoding='utf-8'))['exercises']
    ids=[e['id'] for e in catalog]
    if exercise_id is not None and exercise_id not in ids:raise ValueError('Unknown selected exercise')
    refs=[b for b in index['bags'] if b['feature_path']==record['feature_path']]
    if not refs or any(b['partition']!=record['partition'] or b['source_sha256']!=record['source_sha256'] for b in refs):
        raise ValueError('Source-unit boundaries do not belong to this recording')
    feature_path=root/record['feature_path']
    if sha256(feature_path)!=record['feature_sha256']:raise ValueError('Source features changed')
    raw=np.load(feature_path,mmap_mode='r',allow_pickle=False)
    if raw.shape!=(record['frames'],314) or not np.isfinite(raw).all():raise ValueError('Invalid source feature timeline')
    import torch
    torch.set_num_threads(cfg['cpu_threads'])
    from ai_fitness_coach.inference.current13 import Current13Checkpoint
    from ai_fitness_coach.inference.duration_form import DurationFormCheckpoint
    selected=parent['architectures'][parent['selected_architecture']]
    recognition=Current13Checkpoint(root/selected['checkpoint'],allow_conditional_research=True)
    if sha256(root/selected['checkpoint'])!=selected['checkpoint_sha256']:raise ValueError('Recognizer no longer matches verified run')
    form=None;form_summary=None
    form_status='manual_selection_required' if exercise_id is None else 'manual_exercise_mismatch'
    if exercise_id==record['exercise_id']:
        form_summary=load_verified_summary(root,cfg['form_summary'])
        if form_summary['parent_index_sha256']!=parent['index_sha256']:
            raise ValueError('Form and recognition candidates use different source indexes')
        form=DurationFormCheckpoint(root/form_summary['final_checkpoint'],allow_research=True)
        if sha256(root/form_summary['final_checkpoint'])!=form_summary['final_checkpoint_sha256']:
            raise ValueError('Form checkpoint no longer matches verified run')
        form_status='conditional_manual_source_unit'
    predictions=[]
    for b in refs:
        windows=np.stack([raw[w['window_start']:w['window_stop']] for w in b['windows']]) if b['windows'] else np.empty((0,40,314),np.float32)
        result=recognition.predict_source_unit(windows,source_domain='current_rgb_full_world')
        probabilities=result['exercise_probabilities']
        predicted=None if probabilities is None else ids[int(np.argmax(probabilities))]
        fprob=None
        if form is not None:
            settings=dict(index['settings'],window_frames=form.metadata['window_frames'],stride_frames=form.metadata['window_frames']//2)
            fw=rebuild_windows(b,record,raw,settings)
            fx=np.stack([raw[w['window_start']:w['window_stop']] for w in fw]) if fw else np.empty((0,form.metadata['window_frames'],314),np.float32)
            fprob=form.predict_source_unit(fx,exercise_id)['form_probabilities']
        predictions.append(dict(bag_id=b['bag_id'],annotation_unit=b['annotation_unit'],
            native_start=b.get('source_first_frame'),native_last_inclusive=b.get('source_last_frame'),
            conditional_core=b.get('core'),predicted_exercise_id=predicted,
            exercise_probabilities=None if probabilities is None else probabilities.tolist(),
            form_label=None if fprob is None else ['correct','incorrect'][int(np.argmax(fprob))],
            form_probabilities=None if fprob is None else fprob.tolist()))
    return dict(schema='source_video_result_v1',source_path=record['source_path'],source_sha256=record['source_sha256'],
        partition=record['partition'],source_id=record['source_id'],source_domain='current_rgb_full_world',
        output_unit='complete_source_annotation_units',unit_kinds=sorted({b['annotation_unit'] for b in refs}),
        reference_units=len(refs),exercise_histogram=dict(Counter(p['predicted_exercise_id'] or 'unknown' for p in predictions)),
        form_histogram=dict(Counter(p['form_label'] or 'unknown' for p in predictions)),
        manual_exercise_id=exercise_id,form_status=form_status,predictions=predictions,
        recognition_checkpoint=selected['checkpoint'],recognition_checkpoint_sha256=selected['checkpoint_sha256'],
        form_checkpoint=None if form_summary is None else form_summary['final_checkpoint'],
        source_index_sha256=parent['index_sha256'],feature_sha256=record['feature_sha256'],
        input_uses_complete_verified_cache=True,live_prediction=False,counter_updated=False,
        runtime_activation_allowed=False,test_arrays_opened=False,new_model_fits=0)


def format_source_result(result, names):
    if result.get('schema')!='source_video_result_v1' or result.get('live_prediction') is not False or result.get('counter_updated') is not False:
        raise ValueError('Only complete source-unit research summaries can be displayed here')
    unit_names={'video':'video etiketi','repetition':'kaynak tekrar görünümü','repetition_core_view':'koşullu tekrar içi görünüm'}
    units=', '.join(unit_names.get(v,v) for v in result['unit_kinds'])
    recognized=' · '.join(f"{names.get(k,k)}: {v}" for k,v in result['exercise_histogram'].items())
    text=f"Tamamlanan kaynak analizi • {result['reference_units']} {units}\nTanıma: {recognized}"
    if 'source_id' in result and 'partition' in result:
        sources={'seven':'Seven Fitness','rehab24':'REHAB24','rehab26':'REHAB26'}
        text+=f"\nKaynak: {sources.get(result['source_id'],result['source_id'])} · {result['partition']}"
    if result['form_status']=='conditional_manual_source_unit':
        h=result['form_histogram']
        text+=f"\nSeçilen harekete göre form tahmini: uygun {h.get('correct',0)} · hatalı {h.get('incorrect',0)} · belirsiz {h.get('unknown',0)} kaynak birimi."
    elif result['form_status']=='manual_exercise_mismatch':
        text+='\nSeçilen hareket kaynak hareketiyle uyuşmuyor; form kararı üretilmedi.'
    else:text+='\nForm için manuel hareket seçimi gerekir; tahmin edilen sınıf form koşulu yapılmadı.'
    return text+'\nAraştırma çıktısıdır; canlı form kararı veya ölçülmüş tekrar sayısı değildir.'
