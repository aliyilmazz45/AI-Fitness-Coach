"""Local-terminal handoff: wait for an existing writer, then resume safely.

Run this from the user's own terminal for a long job independent of chat tool
sessions. It never kills another worker or removes a deliberate STOP request.
"""
from pathlib import Path
import subprocess
import sys
from time import sleep

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from ai_fitness_coach.data.pose_cache import cache_lock


def main():
    print('Yerel veri isleme: tamamlanan videolar korunur, kamera kaydi yapilmaz.',flush=True)
    while True:
        if (ROOT/'results/g6_pose_extraction/STOP').exists():
            print('STOP dosyasi var. Devam etmek istediginde bu durdurma isaretini kaldir.',flush=True)
            return 2
        try:
            with cache_lock(ROOT/'data/interim/rgb_pose_cache'): pass
            break
        except RuntimeError:
            print('Mevcut cikarma islemi calisiyor; ikinci yazici acilmadan bekleniyor.',flush=True)
            sleep(5)
    return subprocess.call([sys.executable,'-X','utf8',str(ROOT/'scripts/extract_pose_cache.py'),
                            '--limit','1112','--time-budget-s','28800'],cwd=ROOT)


if __name__=='__main__':
    try:raise SystemExit(main())
    except KeyboardInterrupt:raise SystemExit(2)
