"""Persistent D82 train/verify/evaluate/demo chain. No camera or closed test."""
import argparse
from datetime import datetime,timezone
import hashlib
import html
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from ai_fitness_coach.data.pose_cache import cache_lock

HOME=ROOT/'results/recognition_counter'
RUNTIME=ROOT/'.venv/Scripts/python.exe'


def write(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    text=json.dumps(data,indent=2,ensure_ascii=False)
    tmp=path.with_suffix('.partial');tmp.write_text(text,encoding='utf-8')
    for attempt in range(10):
        try:tmp.replace(path);return
        except PermissionError:time.sleep(.05)
    # Windows readers/endpoint protection can deny replacing an open destination.
    # The job lock still guarantees one writer; readers handle incomplete JSON.
    path.write_text(text,encoding='utf-8')


def status(stage,state='running',**extra):
    data=dict(status=state,stage=stage,pid=os.getpid(),updated_at_utc=datetime.now(timezone.utc).isoformat(),**extra)
    write(HOME/'latest.json',data)


def stage(run,name,command):
    status(name,run=str(run.relative_to(ROOT)))
    print('\nSTAGE',name,flush=True)
    env=dict(os.environ,PYTHONUNBUFFERED='1',PYTHONUTF8='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
    if name == 'gui_video':env['QT_QPA_PLATFORM']='offscreen'
    with (run/f'{name}.log').open('w',encoding='utf-8') as log:
        child=subprocess.Popen([str(x) for x in command],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=env)
        try:
            while child.poll() is None:
                status(name,run=str(run.relative_to(ROOT)),child_pid=child.pid,log=str((run/f'{name}.log').relative_to(ROOT)))
                time.sleep(2)
        except BaseException:
            child.terminate()
            try:child.wait(timeout=10)
            except subprocess.TimeoutExpired:child.kill();child.wait()
            raise
        if child.returncode:raise RuntimeError(f'{name} failed ({child.returncode}); see {name}.log')


def verify_model(run):
    import numpy as np
    from ai_fitness_coach.analysis.live_recognition import WindowRecognizer
    comparison=json.loads((run/'comparison.json').read_text());win=comparison['winner']
    checks=[]
    for candidate in comparison['candidates']:
        model=WindowRecognizer(run/candidate['artifact'])
        reference=np.load(run/'candidates'/f"{candidate['name']}_validation.npz")
        predicted=np.array([model.probabilities(x) for x in reference['X']])
        error=float(np.max(np.abs(predicted-reference['p'])))
        if error>2e-5 or len(model.classes)!=13:raise RuntimeError(f'Export mismatch: {candidate["name"]}: {error}')
        checks.append(dict(name=candidate['name'],max_probability_difference=error,samples=len(predicted)))
    path=run/win['artifact']
    write(run/'export_verification.json',dict(passed=True,candidates=checks))
    target=ROOT/'models/live_recognition_d79/model.json'
    if not (run/'previous_runtime_model.json').exists():
        shutil.copy2(target,run/'previous_runtime_model.json')
    write(target,json.loads(path.read_text(encoding='utf-8')))
    print('MODEL INSTALLED',win['name'],'all9 exports verified',flush=True)


def demo_clip(run):
    import cv2,pickle
    with (ROOT/'data/interim/rep_dataset/recordings.pkl').open('rb') as f:
        records=pickle.load(f)['recordings']
    r=next(r for r in records if r['partition']=='validation' and r['exercise_id']=='E01' and r.get('reps')
           and float(r['times'][-1]-r['times'][0])>=30 and (ROOT/r['source_path']).is_file())
    capture=cv2.VideoCapture(str(ROOT/r['source_path']));fps=capture.get(cv2.CAP_PROP_FPS)
    if not 1<fps<120:fps=30.
    # Existing validation media derivative only, no camera recording.
    n=capture.get(cv2.CAP_PROP_FRAME_COUNT);capture.set(cv2.CAP_PROP_POS_FRAMES,int(max(0,n*.2)))
    path=run/'demo_squat.avi';writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'MJPG'),fps,(640,480))
    if not writer.isOpened():raise RuntimeError('Demo clip writer unavailable')
    try:
        for _ in range(int(fps*25)):
            ok,frame=capture.read()
            if not ok:break
            writer.write(cv2.resize(frame,(640,480)))
    finally:writer.release();capture.release()
    return path


def report(run):
    c=json.loads((run/'comparison.json').read_text());e=json.loads((run/'counter_evaluation.json').read_text())
    names={x['id']:x['turkish_name'] for x in json.loads((ROOT/'configs/exercises.json').read_text(encoding='utf-8'))['exercises']}
    rows=''.join(f"<tr><td>{x['name']}</td><td>{x['train_oof_macro_f1']:.3f}</td><td>{x['validation_accuracy']:.2%}</td><td>{x['validation_recording_accuracy']:.2%}</td></tr>" for x in c['candidates'])
    counters=''.join(f"<tr><td>{eid} - {html.escape(names[eid])}</td><td>{m['MAE']:.2f}</td><td>{e['automatic'][eid]['MAE']:.2f}</td><td>{e['automatic'][eid]['exact']:.1%}</td></tr>" for eid,m in e['manual'].items())
    winner=c['winner']
    recognition_rows=''.join(f"<tr><td>{eid} - {html.escape(names[eid])}</td><td>{v['n']}</td><td>{v['accuracy']:.2%}</td></tr>" for eid,v in winner['per_exercise'].items())
    gui=json.loads((run/'ui_demo.json').read_text())
    fps=gui.get('worker_performance',{}).get('processing_fps',0)
    wrong=sum(r['wrong_exercise_counts'] for r in e['automatic_records'])
    exact=sum(int(round(v['exact']*v['recordings'])) for v in e['automatic'].values())
    text=f'''<!doctype html><html lang="tr"><meta charset="utf-8"><title>AI Fitness Coach - Sonuclar</title>
<style>body{{background:#101827;color:#e2e8f0;font:17px Segoe UI,sans-serif;max-width:1050px;margin:40px auto;padding:20px}}h1,h2{{color:#6ee7b7}}table{{border-collapse:collapse;width:100%;margin:20px 0}}td,th{{text-align:left;border-bottom:1px solid #334155;padding:12px}}img{{width:100%;border-radius:14px}}a{{color:#93c5fd}}</style>
<h1>Otomatik hareket tanima ve tekrar sayaci</h1><p>Form siniflandirma ve hata aciklamalari aktif urunden kaldirildi. 13 hareket korundu.</p>
<h2>Egitim tamamlandi</h2><p>Secilen model: <b>{winner['name']}</b>. Secim yalniz TRAIN kisi gruplu capraz dogrulamayla yapildi.</p>
<p>Dogrulama pencere dogrulugu: <b>{winner['validation_accuracy']:.2%}</b>; kayit dogrulugu: <b>{winner['validation_recording_accuracy']:.2%}</b>. Bunlar farkli olcum birimleridir.</p>
<table><tr><th>Aday</th><th>TRAIN OOF F1</th><th>VAL pencere</th><th>VAL kayit</th></tr>{rows}</table>
<h2>Hareket bazinda tanima</h2><table><tr><th>Hareket</th><th>Pencere sayisi</th><th>Dogruluk</th></tr>{recognition_rows}</table>
<h2>Sayac: bilinen hareket ve tam otomatik hat</h2><table><tr><th>Hareket</th><th>Manuel MAE</th><th>Otomatik MAE</th><th>Otomatik tam dogru</th></tr>{counters}</table>
<p><b>Tam otomatik sayim: {exact}/{e['records']} kayitta referansla birebir eslesme.</b> Tum13 harekette guvenilir sayim iddiasi yoktur.</p>
<p>MAE kayit basina ortalama tekrar hatasidir. Bu tablo 39 etiketli kayit ve 7 hareketi kapsar; diger 6 hareket icin tekrar referansi yoktur. Otomatik sonuc tanima hatalarini da icerir. Kaynak iskelet yeniden oynatimi fiziksel kamera kabul testi degildir.</p>
<p>Bu kayitlarda yanlis hareket adina yazilan toplam tekrar: {wrong}. Ayrintilar sayac raporundadir. Gercek RGB demo isleme hizi: {fps:.1f} FPS; bu kisa hazir-video denemesidir, evrensel kamera hizi degildir.</p>
<h2>Gercek video ile yeni arayuz</h2><img src="ui_demo.png" alt="Yeni otomatik sayac arayuzu">
<p><a href="demo_squat.avi">Deneme videosu</a> | <a href="ui_demo.json">GUI test sonucu</a> | <a href="comparison.json">Model karsilastirmasi</a> | <a href="counter_evaluation.json">Sayac raporu</a></p>
<p>Kapali final test kullanilmadi. Veri kaynaklari arasinda kisi ortusmesi belirsizligi suruyor. Uzun pencere baslangic ve gecis gecikmesini artirabilir. Dinlenme/bilinmeyen hareket icin kapsamli fiziksel dogrulama henuz yok.</p></html>'''
    (run/'SONUCLAR.html').write_text(text,encoding='utf-8')
    write(HOME/'last_completed.json',dict(status='complete',run=str(run.relative_to(ROOT)),report=str((run/'SONUCLAR.html').relative_to(ROOT)),winner=winner))
    (ROOT/'Sonuclari_Ac.cmd').write_text('@echo off\nstart "" "%~dp0'+str((run/'SONUCLAR.html').relative_to(ROOT)).replace('/','\\')+'"\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true')
    parser.add_argument('--resume-run',type=Path);args=parser.parse_args()
    HOME.mkdir(parents=True,exist_ok=True)
    if not args.run:
        print((HOME/'latest.json').read_text(encoding='utf-8') if (HOME/'latest.json').exists() else 'Not started');return
    with cache_lock(HOME):
        run=(args.resume_run.resolve() if args.resume_run else HOME/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S'))
        if not run.resolve().is_relative_to(HOME.resolve()):raise RuntimeError('Resume directory outside experiment root')
        run.mkdir(exist_ok=True)
        train_python=shutil.which('python')
        if not train_python:raise RuntimeError('Training Python not found')
        write(run/'protocol.json',dict(decision='D82',recognition_windows=[3,6,8],architectures=['LR C0.3','LR C1.0','MLP90-128-64-13 SiLU'],
            train_group_folds=3,mlp_epochs=40,seed=42,selection='TRAIN OOF macroF1; within0.005 prefer shorter window then LR',
            form_enabled=False,closed_test_used=False,training_python=train_python,runtime_python=str(RUNTIME)))
        print('OUTPUT',run,flush=True)
        try:
            if not all((run/f'windows_{w}.npz').is_file() for w in (3,6,8)) or not (run/'feature_protocol.json').is_file():
                stage(run,'features',[RUNTIME,'-u','-X','utf8','scripts/train_recognition_counter.py','--stage','features','--out',run])
            else:print('REUSE verified completed feature stage',flush=True)
            stage(run,'training',[train_python,'-u','-X','utf8','scripts/train_recognition_counter.py','--stage','fit','--out',run])
            status('export_verification',run=str(run.relative_to(ROOT)));verify_model(run)
            stage(run,'runtime_tests',[RUNTIME,'-X','utf8','-m','unittest','discover','-s','tests','-t','tests'])
            stage(run,'automatic_count_evaluation',[RUNTIME,'-u','-X','utf8','scripts/evaluate_recognition_counter.py','--out',run])
            clip=demo_clip(run)
            stage(run,'gui_video',[RUNTIME,'-X','utf8','scripts/run_app.py','--video',clip,'--mode','automatic','--quit-after-video','--screenshot',run/'ui_demo.png','--report',run/'ui_demo.json'])
            demo=json.loads((run/'ui_demo.json').read_text())
            if demo['errors'] or not demo['pose_frames'] or not (run/'ui_demo.png').is_file():raise RuntimeError('GUI demo failed')
            report(run)
            status('complete','complete',run=str(run.relative_to(ROOT)),report=str((run/'SONUCLAR.html').relative_to(ROOT)))
            print('COMPLETE. Open Sonuclari_Ac.cmd or',run/'SONUCLAR.html',flush=True)
        except Exception:
            traceback.print_exc()
            rollback=run/'previous_runtime_model.json'
            if rollback.exists():
                shutil.copy2(rollback,ROOT/'models/live_recognition_d79/model.json')
            status('failed','failed',run=str(run.relative_to(ROOT)),error=traceback.format_exc(),
                   previous_model_restored=rollback.exists())
            raise


if __name__=='__main__':
    # Prevent idle system sleep only for this process lifetime; do not change
    # persistent power settings or keep the display awake.
    if os.name == 'nt':
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:main()
    finally:
        if os.name == 'nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
