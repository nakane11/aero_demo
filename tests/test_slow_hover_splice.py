"""台車を止まって直すときの腕の差し替えの連鎖 (ゆっくり hover へ -> 到着を遅らせる ->
hover に着く時刻から押し込みへ続ける) で、腕の軌道が途切れず、hover を行き過ぎ
ず、hover で止まらないことを、実機ノードと同じ no_stop_press の関数で確かめる。

    python -m pytest tests/test_slow_hover_splice.py
"""
import os
import sys

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
for _path in (os.path.join(_THIS_DIR, '..', 'scripts'),
              os.path.join(_THIS_DIR, '..', 'src')):
    sys.path.insert(0, os.path.abspath(_path))

import no_stop_press as nsp  # noqa: E402

MAX_VEL = np.array([1.0, 1.0])
START = np.array([0.0, 0.0])
HOVER = np.array([0.5, 0.25])


def _approach_track():
    # 送った腕の軌道: 0 秒に start、1 秒に手前の hover、2.5 秒に hover (止まる)。
    points = [START, np.array([0.4, 0.2]), HOVER]
    times = [1.0, 1.5]
    return nsp.HermiteTrack(points, nsp.point_velocities(points, times), times)


def test_delaying_single_hover_point_overshoots():
    # 今の速さのまま hover 1 点で到着だけ 3 秒遅らせると行き過ぎて戻る
    # (slow_approach を使う理由)。
    track = _approach_track()
    angles, vels, times, _ = nsp.splice_in_dwell(
        track, 1.2, 4.2, HOVER, [], [], MAX_VEL)
    vels = np.zeros_like(np.asarray(vels))
    spliced = track.spliced(1.2, angles, vels, times)
    assert not nsp.monotone_toward(spliced, 1.2, 4.3,
                                   track.state(1.2)[0], HOVER)


def test_slow_approach_then_press_does_not_stop():
    track = _approach_track()
    # 1.2 秒に「止まって直す」と決め、腕は 3 秒かけてゆっくり hover へ。
    t_hold = 1.2
    angles, vels, times = nsp.slow_approach(track, t_hold, HOVER, 3.0,
                                            MAX_VEL)
    track = track.spliced(t_hold, angles, vels, times)
    t_arrive = t_hold + sum(times)
    assert t_arrive > t_hold + 1.4
    assert nsp.monotone_toward(track, t_hold, t_arrive + 0.5,
                               track.state(t_hold)[0], HOVER)
    # 補正が終わった時点で残りが短ければ、到着を遅らせる (行き過ぎない)。
    t_ext = t_arrive - 0.4
    approach = nsp.slow_approach(track, t_ext, HOVER, 1.2, MAX_VEL)
    assert approach is not None
    angles, vels, times = approach
    track = track.spliced(t_ext, angles, vels, times)
    t_arrive = t_ext + sum(times)
    assert nsp.monotone_toward(track, t_ext, t_arrive + 0.5,
                               track.state(t_ext)[0], HOVER)
    # 解き直しが終わったら、hover を通って押し込みへ続ける。
    press = [np.array([0.55, 0.3]), np.array([0.6, 0.35])]
    for t_press in (t_arrive - 1.0, t_arrive - 0.5):
        _check_press(track, t_press, t_arrive, press)


def _check_press(track, t_press, t_arrive, press):
    angles, vels, times, _, via_hover = nsp.slow_hover_press_splice(
        track, t_press, t_arrive, [HOVER] + press, [0.5, 0.5], MAX_VEL,
        catchup=0.8)
    track = track.spliced(t_press, angles, vels, times)
    t_end = t_press + sum(times)
    # 位置は連続で、押し込みの終わりまで腕は止まらず、どの関節も後戻りしない。
    ts = np.linspace(0.0, t_end, 2001)
    positions = np.array([track.state(t)[0] for t in ts])
    assert np.max(np.linalg.norm(np.diff(positions, axis=0), axis=1)) < 0.01
    speeds = [np.linalg.norm(track.state(t)[1])
              for t in np.linspace(t_press, t_end - 0.05, 200)]
    assert min(speeds) > 1e-3
    np.testing.assert_allclose(track.state(t_end + 1.0)[0], press[-1])
    assert nsp.monotone_toward(track, 0.0, t_end + 0.5, START, press[-1])
