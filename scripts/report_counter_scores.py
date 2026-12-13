"""Recompute deployed counter percentages, not a manufactured 100-nMAE accuracy."""
import argparse,csv,html,json,pickle,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from ai_fitness_coach.analysis.count_only import AutomaticCounter,RepCoach
from ai_fitness_coach.analysis.live_recognition import WindowRecognizer
from evaluate_rep_counters import match_events
from improve_counter import metric


def main(out):
    with (ROOT/'data/interim/rep_dataset/recordings.pkl').open('rb') as f:records=pickle.load(f)['recordings']
    records=[r for r in records if r.get('reps')]
    fake=np.zeros((33,4));fake[:,3]=1
    rows_manual=[];rows_auto=[];model=WindowRecognizer()
    for i,r in enumerate(records):
        if r['partition']!='validation':continue
        with (out/'cache'/f'{i}.pkl').open('rb') as f:data=pickle.load(f)
        auto=AutomaticCounter(model);manual=RepCoach(r['exercise_id'],scope='manual')
        for j,t in enumerate(r['times']):
            values={e:{k:(float(v[j]) if np.isfinite(v[j]) else None) for k,v in ch.items()} for e,ch in data['channels'].items()}
            world=fake if data['valid'][j] else None
            auto.update(world,float(t),recognition_state=data['states'][j],channel_values=values)
            manual.update(world,float(t),channel_values=values[r['exercise_id']])
        eid=r['exercise_id'];coach=auto.coaches.get(eid);events=coach.counter.events if coach else []
        counts=auto.summary()['per_exercise']
        rows_auto.append(dict(exercise_id=eid,gt=len(r['reps']),pred=len(events),tp=match_events(events,r['reps']),wrong=sum(v for k,v in counts.items() if k!=eid)))
        events=manual.counter.events
        rows_manual.append(dict(exercise_id=eid,gt=len(r['reps']),pred=len(events),tp=match_events(events,r['reps'])))
        print('DEPLOYED REPLAY',len(rows_auto),eid,flush=True)
    before=json.loads((out/'summary.json').read_text())
    parity=all((a['pred'],a['tp'],a['wrong'])==(b['pred'],b['tp'],b['wrong']) for a,b in zip(rows_auto,before['baseline_records']))
    if not parity:raise RuntimeError('Manual-only tuning unexpectedly changed automatic outputs')
    result=dict(active_automatic=metric(rows_auto),active_manual=metric(rows_manual),automatic_unchanged_verified=parity,
        records=39,reference_repetitions=1459,closed_test_used=False,manual_changed=['E08'],automatic_changed=False,
        event_matching='Completion within reference start/end interval +/-0.5s, one-to-one greedy; not exact boundary accuracy',
        manual_records=rows_manual,automatic_records=rows_auto)
    (out/'deployed_scores.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    names={x['id']:x['turkish_name'] for x in json.loads((ROOT/'configs/exercises.json').read_text(encoding='utf-8'))['exercises']}
    fields=['exercise','name','recordings','manual_event_F1_percent','automatic_event_F1_percent','automatic_exact_percent','automatic_within_one_percent','automatic_MAE','automatic_relative_error_percent']
    table=[]
    for eid,name in names.items():
        a=result['active_automatic']['per_exercise'].get(eid);m=result['active_manual']['per_exercise'].get(eid)
        table.append(dict(exercise=eid,name=name,recordings=a['recordings'] if a else 0,
            manual_event_F1_percent=100*m['system_event_F1'] if m else None,
            automatic_event_F1_percent=100*a['system_event_F1'] if a else None,
            automatic_exact_percent=100*a['exact'] if a else None,
            automatic_within_one_percent=100*a['off_by_one'] if a else None,
            automatic_MAE=a['MAE'] if a else None,
            automatic_relative_error_percent=100*a['normalized_MAE'] if a else None))
    with (out/'movement_scores.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fields);writer.writeheader();writer.writerows(table)
    def fmt(v,percent=False):return '-' if v is None else f'{v:.2f}'+('%' if percent else '')
    tr=''.join('<tr><td>'+html.escape(r['exercise']+' '+r['name'])+'</td>'+''.join('<td>'+fmt(r[k],True)+'</td>' for k in fields[3:7])+f"<td>{fmt(r['automatic_MAE'])}</td></tr>" for r in table)
    a=result['active_automatic']['overall'];m=result['active_manual']['overall']
    page=f'''<!doctype html><html lang="tr"><meta charset="utf-8"><title>Sayac sonuclari D83</title>
<style>body{{font:17px Segoe UI,sans-serif;background:#101827;color:#e2e8f0;margin:40px auto;max-width:1200px;padding:20px}}h1,h2{{color:#6ee7b7}}table{{border-collapse:collapse;width:100%}}td,th{{border-bottom:1px solid #334155;padding:12px;text-align:left}}a{{color:#93c5fd}}</style>
<h1>Otomatik sayac: yuzdelik sonuclar</h1><p>39 dogrulama kaydi,1459 referans tekrar;7 hareket. Diger6 hareket icin bu kaynakta tekrar referansi yok. Kapali final test kullanilmadi.</p>
<h2>Aktif otomatik sistem</h2><p>Tekrar tespiti F1: <b>{a['event_F1']:.2%}</b> | Kesinlik: {a['event_precision']:.2%} | Yakalama: {a['event_recall']:.2%}</p>
<p>Tam dogru kayit: {a['exact']:.2%}; en fazla1 tekrar hata: {a['within_one']:.2%}; ortalama goreli sayim hatasi: {a['mean_relative_error']:.2%}. F1 ve kayit sonunda tam sayim farkli olcumlerdir.</p>
<h2>Hareket biliniyorken sayac</h2><p>Tekrar tespiti F1: {m['event_F1']:.2%}; tam dogru kayit: {m['exact']:.2%}; en fazla1 hata: {m['within_one']:.2%}.</p>
<table><tr><th>Hareket</th><th>Manuel F1</th><th>Otomatik F1</th><th>Tam dogru</th><th>En fazla1 hata</th><th>Ort. hata (tekrar)</th></tr>{tr}</table>
<h2>Ne degisti?</h2><p>3 kisi-gruplu OOF tanima modeli egitildi;113 TRAIN kaydinda9 sayac ayari ve4 kesinti toleransi karsilastirildi. Genel otomatik degisiklikler yeterli yarar saglamadigi icin uygulanmadi. Yalniz manuel E08 yumusatmasi0.25s yerine0.4s oldu: MAE2.50->2.25; tam eslesme0%->25% (yalniz4 kayit).</p>
<h2>Olcumlerin anlami</h2><p>Kesinlik: sayilan olaylarin kaci referansla eslesti. Yakalama: referans tekrarlarin kaci bulundu. Yanlis hareket adina yazilan tekrarlar otomatik kesinlikte cezalandirildi. F1 bu ikisinin harmonik ortalamasidir, kare siniflandirma dogrulugu degildir. Eslesme, tekrar bitisinin referans araligina +/-0.5s toleransla dusmesidir; kesin sinir bulma basarisi degildir.</p>
<p>111 yerine110 sayilan kayit tam dogru sayilmaz. Hata yuzdesini100'den cikarip dogruluk diye sunmuyoruz. Sonuclar kaynak iskelet yeniden oynatimindan; fiziksel kamera kabul testi degil. Kamera gorunumleri iliskili, kaynaklar arasi kisi ortusmesi belirsiz. D83 ayarlari validation ile kabul/reddedildi; rakamlar gelistirme dogrulamasidir.</p>
<p><a href="deployed_scores.json">Tum olcumler</a> | <a href="movement_scores.csv">Hareket tablosu</a> | <a href="final_decision.json">Kabul/ret gerekcesi</a></p></html>'''
    (out/'SAYAC_SONUCLARI.html').write_text(page,encoding='utf-8')
    print('SCORES',json.dumps(dict(automatic=a,manual=m)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);main(p.parse_args().out)
