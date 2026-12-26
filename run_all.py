"""Chạy toàn bộ quy trình s01 → s18 theo thứ tự, ghi log từng bước vào outputs/logs/.

Ví dụ:
    python run_all.py                 # chạy đầy đủ (khoảng vài giờ trên máy 2 nhân)
    python run_all.py --quick         # 1 seed mỗi cấu hình, chỉ để kiểm tra code chạy thông suốt
    python run_all.py --from s06      # chạy tiếp từ bước 6 (các bước trước phải đã chạy xong)
    python run_all.py --only s04 s05  # chỉ chạy vài bước
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = sorted(p.name for p in (ROOT / 'steps').glob('s[0-9][0-9]_*.py'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true', help='1 seed mỗi cấu hình (ELLIPTIC_QUICK=1)')
    ap.add_argument('--from', dest='start', default=None, help='bắt đầu từ bước, ví dụ s06')
    ap.add_argument('--only', nargs='*', default=None, help='chỉ chạy các bước này, ví dụ s04 s05')
    args = ap.parse_args()

    todo = STEPS
    if args.start:
        todo = [s for s in todo if s[:3] >= args.start[:3]]
    if args.only:
        todo = [s for s in todo if s[:3] in {o[:3] for o in args.only}]

    env = dict(os.environ, PYTHONIOENCODING='utf-8', MPLBACKEND='Agg')
    if args.quick:
        env['ELLIPTIC_QUICK'] = '1'
    logs = ROOT / 'outputs' / 'logs'
    logs.mkdir(parents=True, exist_ok=True)

    t_all = time.time()
    for step in todo:
        t0 = time.time()
        print(f'▶ {step} …', flush=True)
        with open(logs / step.replace('.py', '.log'), 'w', encoding='utf-8') as fh:
            r = subprocess.run([sys.executable, str(ROOT / 'steps' / step)], cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT)
        dt = time.time() - t0
        if r.returncode != 0:
            print(f'✗ {step} lỗi sau {dt:.0f}s — xem outputs/logs/{step.replace(".py", ".log")}')
            sys.exit(r.returncode)
        print(f'✓ {step} xong sau {dt:.0f}s', flush=True)
    print(f'Hoàn tất {len(todo)} bước sau {(time.time() - t_all) / 60:.1f} phút.')


if __name__ == '__main__':
    main()
