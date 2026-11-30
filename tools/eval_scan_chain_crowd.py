#!/usr/bin/env python3
# -*- coding:utf-8 -*-

"""人だかりで、順につなぐ照合 (ScanOdometry) と一度に合わせる照合を比べる.

実機の bag の /scan の区間 (台車が動いている所) を先頭から順に流し、人 (脚 2 本
の円) を時刻ごとの位置で光線の計算で書き込む。半分の人は一定の速さで歩き、残り
は少し揺れるだけ。正解は人を足す前のスキャンを 0.1 秒ごとに照合してつないだ姿勢
(``eval_scan_crowd.chain_poses``)。odom は正解に、時間とともに積もるずれ (ランダ
ムウォーク) を足したもの。

区間の終わりで次を比べる (ノードの押し込み前の補正と同じ使い方)。

- ``direct``: 先頭のスキャンと終わりのスキャンを、odom を初期値に一度に照合
  (今のノードが最初に試す照合)。
- ``chain``: ノードと同じ ``ScanOdometry`` (キーフレーム 10°・0.25 m、品質が
  足りないスキャンは odom の増分で埋める) の終わりの姿勢。
- ``node``: 今のノードの選び方 (direct が品質を通ればそれ、だめなら chain)。
- ``odom``: odom のまま。

座標はすべてレーザーの座標系。正解も同じ照合をつないだものなので、chain に少し
有利な比べ方になる (同じスキャンの組を照合する) ことに注意。

例::

    source /opt/ros/noetic/setup.bash
    PYTHONPATH=src:tools python3 tools/eval_scan_chain_crowd.py \\
        --bag data/bags/camera_pipeline_2026-11-27-17-12-34.bag --start 24 --end 34
"""

import argparse
import json
import math
import time

import numpy as np

from aero_demo import scan_matching as sm
import eval_scan_crowd as esc

ODOMETRY_PERIOD = 0.05  # ノードの SCAN_ODOMETRY_PERIOD
MIN_LASER_DISTANCE = 0.35  # これより近い脚は書き込まない (台車に重なる)


def odom_with_drift(chain, times, rng, sigma_xy, sigma_yaw_deg, total_time):
    """正解の姿勢に、``total_time`` 秒で標準偏差 ``sigma`` になるランダム
    ウォークのずれを増分として足した odom。"""
    keys = sorted(chain)
    out = {keys[0]: np.zeros(3)}
    prev_gt = chain[keys[0]]
    prev = np.zeros(3)
    for k in keys[1:]:
        dt = max(times[k] - times[keys[keys.index(k) - 1]], 1e-3)
        scale = math.sqrt(dt / total_time)
        noise = np.array([rng.normal(0, sigma_xy * scale),
                          rng.normal(0, sigma_xy * scale),
                          math.radians(rng.normal(0, sigma_yaw_deg * scale))])
        step = sm.compose(sm.relative(prev_gt, chain[k]), noise)
        prev = sm.compose(prev, step)
        out[k] = prev
        prev_gt = chain[k]
    return out


class Crowd(object):
    """先頭の台車 (レーザー) 系で動く人たち."""

    def __init__(self, n, moving_ratio, rng, path):
        # 台車の通り道 (path: (K, 2)) の周り 0.6〜4 m に置く。
        anchor = path[rng.integers(0, len(path), n)] if n else np.zeros((0, 2))
        r = rng.uniform(0.6, 4.0, n)
        a = rng.uniform(-math.pi, math.pi, n)
        self.start = anchor + np.column_stack([r * np.cos(a), r * np.sin(a)])
        self.heading = rng.uniform(-math.pi, math.pi, n)
        speed = np.zeros(n)
        n_moving = int(round(moving_ratio * n))
        speed[:n_moving] = rng.uniform(0.2, 0.8, n_moving)
        direction = rng.uniform(-math.pi, math.pi, n)
        self.velocity = np.column_stack([speed * np.cos(direction),
                                         speed * np.sin(direction)])
        self.sway = rng.uniform(0, 2 * math.pi, n)
        self.n = n

    def legs(self, t):
        if self.n == 0:
            return np.zeros((0, 2))
        sway = 0.03 * np.column_stack([np.sin(2.0 * t + self.sway),
                                       np.cos(1.7 * t + self.sway)])
        centers = self.start + self.velocity * t + sway
        heading = np.where(np.linalg.norm(self.velocity, axis=1) > 0,
                           np.arctan2(self.velocity[:, 1], self.velocity[:, 0]),
                           self.heading)
        # 歩く人は脚を前後に開く。
        legs = []
        for c, h, v in zip(centers, heading, self.velocity):
            side = 0.5 * esc.LEG_SEPARATION * np.array([-math.sin(h), math.cos(h)])
            stride = (0.15 * math.sin(6.0 * t) * np.array([math.cos(h), math.sin(h)])
                      if v @ v > 0 else np.zeros(2))
            legs += [c + side + stride, c - side - stride]
        return np.array(legs)


def scan_points_with_people(scan, crowd, t, pose):
    """先頭の系の人を、姿勢 ``pose`` (先頭の系) のスキャンに書き込んだ点."""
    legs = sm.transform_points(crowd.legs(t), sm.inverse(pose))
    if len(legs):
        legs = legs[np.linalg.norm(legs, axis=1) > MIN_LASER_DISTANCE]
    return esc.to_points(scan, esc.raycast(scan, legs))


def quality_ok(m):
    return (m['inlier_ratio'] >= esc.MIN_INLIER_RATIO
            and m['n_inliers'] >= esc.MIN_INLIERS and m['rms'] <= esc.MAX_RMS)


def run_trial(scans, chain, idx_end, n_people, args, rng):
    keys = [k for k in sorted(chain) if k <= idx_end]
    times = {k: scans[k]['t'] - scans[keys[0]]['t'] for k in keys}
    total = times[keys[-1]]
    odom = odom_with_drift(chain, times, rng, args.drift_xy, args.drift_yaw,
                           max(total, 1e-3))
    path = np.array([chain[k][:2] for k in keys])
    if args.around_start:
        path = path[:1]
    crowd = Crowd(n_people, args.moving_ratio, rng, path)

    ref_pts = scan_points_with_people(scans[keys[0]], crowd, 0.0, chain[keys[0]])
    odometry = sm.ScanOdometry(
        ref_pts, 0.0, min_inlier_ratio=esc.MIN_INLIER_RATIO,
        min_inliers=esc.MIN_INLIERS, max_rms=esc.MAX_RMS)
    # ノードは約 0.05 秒ごと (処理時間込み) に最新のスキャンを使う。
    last_t = 0.0
    chain_time = 0.0
    max_chain_err = 0.0
    used = 0
    for k in range(keys[0] + 1, idx_end + 1):
        t = scans[k]['t'] - scans[keys[0]]['t']
        if k != idx_end and t - last_t < ODOMETRY_PERIOD:
            continue
        if k not in chain:
            continue
        pts = scan_points_with_people(scans[k], crowd, t, chain[k])
        t0 = time.perf_counter()
        pose, _, _ = odometry.update(pts, t, odom[k])
        chain_time += time.perf_counter() - t0
        used += 1
        err = sm.relative(chain[k], pose)
        max_chain_err = max(max_chain_err, math.hypot(err[0], err[1]))
        last_t = t

    gt = chain[idx_end]
    end_pts = scan_points_with_people(scans[idx_end], crowd, total, gt)
    direct = sm.icp_2d(ref_pts, end_pts, odom[idx_end])
    direct_ok = quality_ok(direct)
    _, chain_pose, _, _ = odometry.latest()
    results = {}
    candidates = dict(
        direct=(np.asarray(direct['pose']), direct_ok),
        chain=(chain_pose, True),
        node=((np.asarray(direct['pose']), True) if direct_ok
              else (chain_pose, True)),
        odom=(odom[idx_end], True))
    for name, (pose, ok) in candidates.items():
        err = sm.relative(gt, pose)
        results[name] = dict(trans=float(math.hypot(err[0], err[1])),
                             yaw=float(abs(math.degrees(err[2]))), ok=bool(ok))
    results['meta'] = dict(
        duration=float(total), moved=float(math.hypot(gt[0], gt[1])),
        turned=float(abs(math.degrees(gt[2]))), direct_ok=bool(direct_ok),
        fallback=float(odometry.n_fallback / max(used, 1)),
        chain_ms=float(1e3 * chain_time / max(used, 1)),
        chain_max_err=float(max_chain_err))
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--bag', action='append', required=True)
    p.add_argument('--start', type=float, action='append', required=True)
    p.add_argument('--end', type=float, action='append', required=True)
    p.add_argument('--people', type=int, nargs='+', default=[0, 10, 20, 30])
    p.add_argument('--moving-ratio', type=float, default=0.5)
    p.add_argument('--trials', type=int, default=20,
                   help='区間ごと・人数ごとの試行の数 (人の配置と odom のずれを変える)')
    p.add_argument('--duration', type=float, nargs=2, default=[3.0, 8.0],
                   help='先頭から終わりまでの秒数の範囲 (試行ごとに選ぶ)')
    p.add_argument('--drift-xy', type=float, default=0.07,
                   help='区間の終わりでの odom のずれの標準偏差 [m]')
    p.add_argument('--drift-yaw', type=float, default=7.0,
                   help='同 [deg]')
    p.add_argument('--around-start', action='store_true',
                   help='人を先頭の位置の周りだけに置く (eval_scan_crowd.py と同じ'
                        '置き方。既定は通り道の周り)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', default=None)
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)

    segments = []
    for bag, start, end in zip(args.bag, args.start, args.end):
        scans = esc.read_scans(bag, start, end)
        chain = esc.chain_poses(scans)
        if chain is None:
            print('[skip] 正解の照合が通らない', bag, start, end)
            continue
        segments.append((scans, chain))
        print('[bag]', bag, start, end, 'scans', len(scans), 'chain', len(chain))
    if not segments:
        return

    # 試行ごとに区間と開始・終わりを選ぶ (人数で同じ組を使う)。
    plans = []
    for s, (scans, chain) in enumerate(segments):
        keys = sorted(chain)
        for _ in range(args.trials):
            for _retry in range(50):
                i0 = keys[rng.integers(0, len(keys))]
                span = rng.uniform(*args.duration)
                ends = [k for k in keys
                        if k > i0 and scans[k]['t'] - scans[i0]['t'] <= span]
                if not ends:
                    continue
                i1 = ends[-1]
                gt = sm.relative(chain[i0], chain[i1])
                if (scans[i1]['t'] - scans[i0]['t'] >= args.duration[0]
                        and (math.hypot(gt[0], gt[1]) > 0.05
                             or abs(gt[2]) > 0.05)):
                    plans.append((s, i0, i1))
                    break

    summary = {}
    for n in args.people:
        rows = []
        for s, i0, i1 in plans:
            scans, chain = segments[s]
            sub_scans = scans[i0:]
            base = chain[i0]
            sub_chain = {k - i0: sm.relative(base, chain[k])
                         for k in chain if i0 <= k <= i1}
            rows.append(run_trial(sub_scans, sub_chain, i1 - i0, n, args, rng))
        summary[n] = {}
        meta = [r['meta'] for r in rows]
        for name in ('direct', 'chain', 'node', 'odom'):
            tr = np.array([r[name]['trans'] for r in rows])
            yw = np.array([r[name]['yaw'] for r in rows])
            ok = np.array([r[name]['ok'] for r in rows])
            bad = (tr > 0.10) | (yw > 3.0)
            summary[n][name] = dict(
                trans_median=float(np.median(tr)),
                trans_p90=float(np.percentile(tr, 90)),
                yaw_p90=float(np.percentile(yw, 90)),
                bad=float(bad.mean()), ok=float(ok.mean()),
                ok_but_bad=float((ok & bad).mean()))
            s_ = summary[n][name]
            print('人 {:2d} {:6s} 誤差 中央値 {:5.1f}mm p90 {:6.1f}mm 向き p90 {:5.2f}° '
                  '大きく外れ {:4.0%} (うち使われる {:4.0%})'.format(
                      n, name, 1e3 * s_['trans_median'], 1e3 * s_['trans_p90'],
                      s_['yaw_p90'], s_['bad'], s_['ok_but_bad']))
        summary[n]['meta'] = dict(
            trials=len(rows),
            direct_ok=float(np.mean([m['direct_ok'] for m in meta])),
            fallback_median=float(np.median([m['fallback'] for m in meta])),
            chain_ms_median=float(np.median([m['chain_ms'] for m in meta])),
            chain_max_err_p90=float(np.percentile(
                [m['chain_max_err'] for m in meta], 90)),
            moved_median=float(np.median([m['moved'] for m in meta])),
            turned_median=float(np.median([m['turned'] for m in meta])))
        m_ = summary[n]['meta']
        print('人 {:2d} 試行 {} 一度の照合が品質を通る {:4.0%} chain の odom 代用 '
              '中央値 {:4.0%} chain 1 回 {:4.1f}ms 途中の最大誤差 p90 {:5.1f}mm '
              '(移動 中央値 {:.2f}m・{:.0f}°)'.format(
                  n, m_['trials'], m_['direct_ok'], m_['fallback_median'],
                  m_['chain_ms_median'], 1e3 * m_['chain_max_err_p90'],
                  m_['moved_median'], m_['turned_median']))
    if args.out:
        with open(args.out, 'w') as f:
            json.dump(summary, f, indent=1)


if __name__ == '__main__':
    main()
