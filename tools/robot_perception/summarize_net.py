#!/usr/bin/env python3
"""ロボットの回線の記録 (netlog.sh) と PC のトピックごとの記録 (busstats.py) を
まとめる (細い回線の通信量の計測).

    scp leus@100.90.41.113:aero_perception/netlog/net_<時刻>.csv data/net_usage/
    python3 tools/robot_perception/summarize_net.py data/net_usage/net_<時刻>.csv \
        [data/net_usage/bus_<時刻>.csv]

区間ごとに、SIM の口の受信・送信 (MB、平均と 1 秒の最大の Mbit/s)、そのうち
tailscale の中の量 (差は中継・暗号化の上乗せと、tailscale を通らない通信
(Google の音声認識など))、トピックごとの量 (ロボットとのつながりだけ、ROS の
メッセージの中身) を出す。区間は bus の記録の状態 (``~status``) から切る:

- 起動: run_camera_pipeline_test が立ち上がってから「待機中」(準備が終わる) まで
- 待機: 「待機中」から最初の ARM まで、と試行の終わりから次の ARM まで
- 試行 N: ARM (IDLE・終わった試行の後で ARMED になったとき) から「実行を終了
  しました」(エラーなら「実行中にエラー」) か IDLE (実行が終わると自動で戻る) まで。
  計画の失敗で ARMED に戻るのは同じ試行に含める。実機を動かす前に RESET した
  ものは「ARM の後に RESET」と書く
- 全体: 記録の全部
ロボットと PC の時計のずれ (数十 ms) は 1 秒刻みなので無視する。
"""
import collections
import csv
import sys

STAGE_IDLE = '待機中'
STAGE_ENDS = ('実行を終了しました', '実行中にエラーが起きました')


def read_net(path):
    rows = []
    with open(path) as f:
        for line in f:
            if line.startswith('#') or line.startswith('time'):
                continue
            t, a, b, c, d = line.strip().split(',')
            rows.append((float(t), int(a), int(b), int(c), int(d)))
    return rows


def read_bus(path):
    """時刻順の (時刻, 状態, 段階) と、(dir, topic) ごとの (時刻, 増えたバイト) の列."""
    timeline = {}
    raw = collections.defaultdict(list)
    with open(path) as f:
        for r in csv.DictReader(f):
            t = float(r['time'])
            timeline[t] = (r['state'], r['stage'])
            raw[(r['dir'], r['topic'])].append((t, int(r['bytes'])))
    increments = {}
    for key, vals in raw.items():
        out, prev = [], 0
        for t, v in vals:
            # 購読し直すと数え直しになる (減ったらその値が増えた分)。
            out.append((t, v - prev if v >= prev else v))
            prev = v
        increments[key] = out
    return [(t,) + timeline[t] for t in sorted(timeline)], increments


def segments(timeline):
    """(名前, 始め, 終わり) の列."""
    if not timeline:
        return []
    out = []
    # 最初の行には立ち上がりから読んだときまでの分も入るので、少し前から数える。
    start = timeline[0][0] - 0.5
    ready = next((t for t, s, g in timeline if g == STAGE_IDLE or s == 'armed'),
                 None)
    out.append(('起動', start, ready if ready is not None else timeline[-1][0]))
    trial, trial_start, prev_state = 0, None, None
    executed = False  # この試行で実機の実行 (result) まで進んだか
    wait_start = ready  # 待機の始まり (試行の外で IDLE になった時刻)
    for t, state, stage in timeline:
        if state == 'armed' and trial_start is None and prev_state != 'armed':
            if wait_start is not None and t > wait_start:
                name = '待機 (最初の ARM まで)' if trial == 0 else \
                    '待機 (試行 {} の後)'.format(trial)
                out.append((name, wait_start, t))
            wait_start = None
            trial += 1
            trial_start, executed = t, False
        elif trial_start is not None:
            executed = executed or state == 'result'
            if stage in STAGE_ENDS or state == 'idle':
                if stage == STAGE_ENDS[1]:
                    how = ' (エラー)'
                elif stage in STAGE_ENDS or executed:
                    how = ''
                else:
                    how = ' (ARM の後に RESET)'
                out.append(('試行 {}{}'.format(trial, how), trial_start, t))
                trial_start = None
                wait_start = t if state == 'idle' else None
        elif state == 'idle' and wait_start is None and t >= (ready or t):
            wait_start = t  # エラーの後に RESET して IDLE に戻った
        prev_state = state
    if trial_start is not None:
        out.append(('試行 {} (記録の終わりまで)'.format(trial), trial_start,
                    timeline[-1][0]))
    return out


def report(name, a, b, net, increments):
    rows = [(net[k], net[k + 1]) for k in range(len(net) - 1)
            if a < net[k + 1][0] <= b]
    span = max(b - a, 1e-3)
    print('== {} ({:.0f} 秒)'.format(name, b - a))
    if rows:
        span = max(sum(q[0] - p[0] for p, q in rows), 1e-3)
        for label, i, j in (('送信 ロボット→PC', 2, 4), ('受信 PC→ロボット', 1, 3)):
            total = sum(q[i] - p[i] for p, q in rows)
            inner = sum(q[j] - p[j] for p, q in rows)
            peak = max((q[i] - p[i]) / max(q[0] - p[0], 1e-3) for p, q in rows)
            print('  {}: {:.2f} MB (平均 {:.3f} Mbit/s、1 秒の最大 {:.2f} Mbit/s)、'
                  'うち tailscale の中 {:.2f} MB'.format(
                      label, total / 1e6, total * 8 / span / 1e6,
                      peak * 8 / 1e6, inner / 1e6))
        total = sum(q[1] - p[1] + q[2] - p[2] for p, q in rows)
        print('  合計 {:.2f} MB'.format(total / 1e6))
    else:
        print('  (ロボットの記録がこの区間にありません)')
    if increments is None:
        return
    topics = []
    for (direction, topic), vals in increments.items():
        total = sum(v for t, v in vals if a < t <= b)
        if total > 0:
            topics.append((total, direction, topic))
    for total, direction, topic in sorted(topics, reverse=True):
        print('    {:3s} {:46s} {:7.3f} MB ({:.3f} Mbit/s)'.format(
            direction, topic, total / 1e6, total * 8 / span / 1e6))


def main():
    net = read_net(sys.argv[1])
    if len(sys.argv) > 2:
        timeline, increments = read_bus(sys.argv[2])
        for name, a, b in segments(timeline):
            report(name, a, b, net, increments)
        report('全体', net[0][0], net[-1][0], net, increments)
    else:
        report('全体', net[0][0], net[-1][0], net, None)


if __name__ == '__main__':
    main()
