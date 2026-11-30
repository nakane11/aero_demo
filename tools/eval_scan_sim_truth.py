#!/usr/bin/env python3
# -*- coding:utf-8 -*-

"""閉ループの合成 (``crowd_sim_camera.py --scan``) で、ノードの押し込み前の補正が
測った台車の移動量を、本当の移動量と比べる.

ノードのログの ``scan_correction`` (順につないだ照合を使ったときは一度に合わせる
照合との差 ``direct_gap`` も入る) と、合成が書いた本当の台車の姿勢
(``<log>_truth.jsonl``: 時刻ごとの odom と本当の姿勢) を合わせる。補正の基準の
時刻は、ノードが書いた odom の移動量 (``odom_delta``) に合う時刻を記録から探す。

使い方::

    python3 tools/eval_scan_sim_truth.py <出力ディレクトリ>...

各ディレクトリは ``logs/person_*.log`` と ``sim_truth.jsonl`` を持つこと。
"""

import argparse
import datetime
import glob
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), 'src'))
from aero_demo import scan_matching as sm  # noqa: E402


def load_truth(path):
    rows = [json.loads(line) for line in open(path)]
    wall = np.array([r['wall'] for r in rows])
    odom = np.array([r['odom'] for r in rows])
    true = np.array([r['true'] for r in rows])
    return wall, odom, true


def load_events(log_path, day):
    events = []
    for line in open(log_path):
        if '[debug] {"event": "scan_correction"' not in line:
            continue
        hms = line[:12]
        h, m, s = hms.split(':')
        wall = day + int(h) * 3600 + int(m) * 60 + float(s)
        rec = json.loads(line[line.index('{'):])
        rec['wall'] = wall
        events.append(rec)
    return events


def nearest(wall, t):
    return int(np.argmin(np.abs(wall - t)))


def evaluate(out_dir):
    wall, odom, true = load_truth(os.path.join(out_dir, 'sim_truth.jsonl'))
    lt = datetime.datetime.fromtimestamp(wall[0])
    day = wall[0] - (lt.hour * 3600 + lt.minute * 60 + lt.second
                     + lt.microsecond / 1e6)
    rows = []
    for log in sorted(glob.glob(os.path.join(out_dir, 'logs', 'person_*.log'))):
        events = load_events(log, day)
        # 同じ attempt の一度の照合 (chained なし) と順につないだ照合を組にする。
        for i, ev in enumerate(events):
            k = nearest(wall, ev['wall'])
            odom_delta = np.asarray(ev['odom_delta'])
            # 基準の時刻 s: relative(odom(s), odom(k)) が odom_delta に最も近い。
            cand = np.array([sm.relative(odom[j], odom[k]) for j in range(k + 1)])
            diff = np.hypot(cand[:, 0] - odom_delta[0], cand[:, 1] - odom_delta[1]) \
                + 0.5 * np.abs([sm.wrap_angle(v) for v in cand[:, 2] - odom_delta[2]])
            s = int(np.argmin(diff))
            truth = sm.relative(true[s], true[k])
            est = np.asarray(ev['scan_delta'])
            kind = 'chain' if ev.get('chained') else 'direct'
            err = sm.relative(truth, est)
            row = dict(kind=kind, attempt=ev['attempt'], ok=ev['ok'],
                       trans=float(math.hypot(err[0], err[1])),
                       yaw=float(abs(math.degrees(err[2]))),
                       base_match=float(diff[s]),
                       slip=float(math.hypot(*sm.relative(odom_delta, truth)[:2])),
                       slip_yaw=float(abs(math.degrees(
                           sm.relative(odom_delta, truth)[2]))))
            if ev.get('direct_gap') is not None:
                direct = sm.compose(est, np.asarray(ev['direct_gap']))
                derr = sm.relative(truth, direct)
                row['direct_trans'] = float(math.hypot(derr[0], derr[1]))
                row['direct_yaw'] = float(abs(math.degrees(derr[2])))
            rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('dirs', nargs='+')
    p.add_argument('--out', default=None)
    args = p.parse_args()
    allrows = {}
    for d in args.dirs:
        try:
            rows = evaluate(d)
        except (IOError, OSError, ValueError) as exc:
            print('[skip]', d, exc)
            continue
        allrows[d] = rows
        for r in rows:
            line = '{} attempt={} {:6s}'.format(os.path.basename(d.rstrip('/')),
                                                r['attempt'], r['kind'])
            if r['kind'] == 'chain':
                line += ' 順につなぐ {:5.1f}mm {:4.2f}°'.format(
                    1e3 * r['trans'], r['yaw'])
                if 'direct_trans' in r:
                    line += ' / 一度に合わせる {:5.1f}mm {:4.2f}°'.format(
                        1e3 * r['direct_trans'], r['direct_yaw'])
            else:
                line += ' 一度に合わせる {:5.1f}mm {:4.2f}° (品質 {})'.format(
                    1e3 * r['trans'], r['yaw'], 'OK' if r['ok'] else 'NG')
            line += ' (odom のずれ {:4.0f}mm {:4.1f}°、基準の時刻の合い {:.3f})'.format(
                1e3 * r['slip'], r['slip_yaw'], r['base_match'])
            print(line)
    if args.out:
        with open(args.out, 'w') as f:
            json.dump(allrows, f, indent=1)


if __name__ == '__main__':
    main()
