"""台車の車輪の速度の上限 (execution_timing.BASE_MAX_WHEEL_SPEED)。"""

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from aero_demo import execution_timing as et  # noqa: E402


def _wheels_like_controller(vx, vy, wz):
    """aero_description/typeJSK/controllers/AeroBaseController.hh の
    VelocityToWheel と同じ 4 輪の速度 [rad/s]。"""
    ktheta, kv = -5.58199, 13.1579
    dy, dx = vx, vy
    return np.array([
        ktheta * wz + kv * (-dx - dy),
        ktheta * wz + kv * (-dx + dy),
        ktheta * wz + kv * (dx + dy),
        ktheta * wz + kv * (dx - dy)])


def test_wheel_speed_matches_controller():
    rng = np.random.default_rng(0)
    for v in rng.uniform(-1.0, 1.0, size=(200, 3)):
        expected = np.abs(_wheels_like_controller(*v)).max()
        assert math.isclose(float(et.base_wheel_speed(v)), expected,
                            rel_tol=1e-9)


def _sampled_wheel_peak(points, times, n=2000):
    """区間を細かく刻んで、台車の系の速度から最も速い車輪の速度を数値で求める。"""
    pts = np.vstack([np.zeros(3), np.asarray(points, dtype=np.float64)])
    deltas = np.diff(pts, axis=0)
    times = np.asarray(times, dtype=np.float64)
    point_vel = et.base_point_velocities(deltas, times)
    a, b, v0 = et._hermite_coefficients(deltas, times, point_vel)
    peak = 0.0
    for k, seg in enumerate(times):
        t = np.linspace(0.0, seg, n)[:, None]
        pos = pts[k] + a[k] * t ** 3 + b[k] * t ** 2 + v0[k] * t
        vel = 3.0 * a[k] * t ** 2 + 2.0 * b[k] * t + v0[k]
        yaw = pos[:, 2]
        body = np.stack([np.cos(yaw) * vel[:, 0] + np.sin(yaw) * vel[:, 1],
                         -np.sin(yaw) * vel[:, 0] + np.cos(yaw) * vel[:, 1],
                         vel[:, 2]], axis=1)
        peak = max(peak, float(et.base_wheel_speed(body).max()))
    return peak


def _spiral(n=12, turn=math.pi, length=1.6):
    """回りながら進む接近のような列 (先頭の系の累積 [dx, dy, dyaw])。"""
    s = np.linspace(0.0, 1.0, n + 1)[1:]
    return np.stack([length * s, 0.3 * np.sin(math.pi * s), turn * s], axis=1)


def test_fast_spiral_fits_wheel_limit():
    points = _spiral()
    times = et.limited_time_list(None, None, points,
                                 [et.MIN_SEGMENT_TIME] * len(points))
    peak = _sampled_wheel_peak(points, times)
    assert peak <= et.BASE_MAX_WHEEL_SPEED * 1.01


def test_wheel_limit_lengthens_only_when_needed(monkeypatch):
    fast = _spiral()
    slow = np.stack([np.linspace(0.1, 1.0, 10), np.zeros(10), np.zeros(10)],
                    axis=1)
    with_limit = {}
    for name, points in (('fast', fast), ('slow', slow)):
        with_limit[name] = sum(et.limited_time_list(
            None, None, points, [et.MIN_SEGMENT_TIME] * len(points)))
    monkeypatch.setattr(et, 'BASE_MAX_WHEEL_SPEED', np.inf)
    without = {}
    for name, points in (('fast', fast), ('slow', slow)):
        without[name] = sum(et.limited_time_list(
            None, None, points, [et.MIN_SEGMENT_TIME] * len(points)))
    # 速く回りながら進む列は延び、まっすぐ進むだけの列 (車輪 271 deg/s) は同じ。
    assert with_limit['fast'] > without['fast'] * 1.05
    assert math.isclose(with_limit['slow'], without['slow'], rel_tol=1e-6)


def test_start_velocity_over_wheel_limit_does_not_diverge():
    # 走っている台車の始点の速度が車輪の上限を超えていても、時間は発散しない。
    points = _spiral()
    start = [et.BASE_MAX_VEL * et.VEL_LIMIT_RATIO, 0.0,
             et.BASE_MAX_ANGVEL * et.VEL_LIMIT_RATIO]
    times = et.limited_time_list(None, None, points,
                                 [et.MIN_SEGMENT_TIME] * len(points),
                                 base_start_velocity=start)
    assert np.all(np.isfinite(times))
    assert sum(times) < 30.0
