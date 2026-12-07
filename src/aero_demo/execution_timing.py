"""waypoint 列を実機で実行するときの区間の時間 (速度上限) と、その補間。

実機ノード (``scripts/ros/run_camera_pipeline_test.py``) が実機へ送る time_list を決め、
表示ツールのシミュレーション表示が同じ時間・同じ補間で計画を動かす。ROS に依存しない。

実機のコントローラは waypoint 間を 3 次エルミートで補間し、各点の速度は
``point_velocities`` の規則 (skrobot の ``angle_vector_sequence`` と同じ) で付く。
区間の時間は、その補間の速度・加速度の最大値が上限 (× ``VEL_LIMIT_RATIO``) に
収まる最短の時間にする (``limited_time_list``)。
"""

import math

import numpy as np


# 実機再生時の waypoint 間の所要時間の下限 [秒] (腕の制御周期 15Hz の 1 周期)。
MIN_SEGMENT_TIME = 1.0 / 15.0

# 台車の速度上限。実機の aero_base_link.yaml の max_velocity と一致させること。
BASE_MAX_VEL = 0.40  # [m/s] 実機の base_link_x/y の max_velocity
BASE_MAX_ANGVEL = 1.2  # [rad/s] 実機の base_link_pan の max_velocity

# 台車の 4 輪 (メカナム) の速度の係数。ロボットの aero_ros_controller が指令速度
# から車輪の速度を出す式 (aero_description/typeJSK/controllers/
# AeroBaseController.hh の ktheta・kv) と同じ。最も速い車輪の速度 [rad/s] は
# 台車の系の速度で |WHEEL_K_YAW·ω| + WHEEL_K_XY·(|vx| + |vy|)。
WHEEL_K_YAW = 5.58199
WHEEL_K_XY = 13.1579
# 最も速い車輪の速度の上限 [rad/s]。実機では約 500 deg/s を超えるとモーターが
# 頭打ちになり、回転も並進も指令より少なくなる (600〜700 deg/s で回転 0.85 倍・
# 並進 0.73 倍)。上の速度上限を回転と並進で同時に出すと 600〜730 deg/s になる。
BASE_MAX_WHEEL_SPEED = math.radians(480.0)

# 指令で使う速度上限の割合。3 次スプライン瞬間速度の最大がこの割合になるよう
# 区間の時間を決める (limited_time_list)。
VEL_LIMIT_RATIO = 0.9
# 上限速度 (× VEL_LIMIT_RATIO) まで加速するのにかける時間 [秒]。
ACCEL_TIME = 0.4
TIME_LIMIT_MAX_ITERATIONS = 100
# 反復の後に残った超過を、超えている区間だけ延ばして直す回数の上限と、
# 延ばすときに掛ける余裕 (ちょうど 1 倍で止まって振動しないように)。
LOCAL_STRETCH_MAX_ITERATIONS = 200
LOCAL_STRETCH_MARGIN = 1.001


def point_velocities(deltas, times):
    """各点の速度 ``(区間数 + 1, 軸数)``。skrobot の ``angle_vector_sequence`` と
    同じ規則 (途中は前後区間の平均速度の平均、符号が逆の軸と始点・終点は 0)。"""
    n_segments = len(times)
    seg_vel = deltas / times[:, None]
    point_vel = np.zeros((n_segments + 1, deltas.shape[1]))
    if n_segments > 1:
        same_sign = deltas[:-1] * deltas[1:] >= 0.0
        point_vel[1:n_segments] = np.where(
            same_sign, 0.5 * (seg_vel[:-1] + seg_vel[1:]), 0.0)
    return point_vel


# 台車がこれ以下しか動かない区間は「止まっている区間」とみなす [m, rad]。
BASE_REST_TOLERANCE = 1e-6


def base_point_velocities(deltas, times, tolerance=BASE_REST_TOLERANCE):
    """台車 (``[dx, dy, dyaw]`` の区間ごとの差) の各点の速度。
    ``point_velocities`` と同じだが、軸ごとに、その軸が止まっている区間
    (差が ``tolerance`` 以下) の両端の点の速度は 0 にする。

    区間の先頭は今の姿勢の waypoint なので、台車の 1 区間目は長さ 0 になる
    (腕だけ先頭の姿勢へ動かす区間)。``point_velocities`` のままだと
    その終点に次の区間の半分の速度が付き、3 次補間で 1 区間目に台車が
    後ろへ振れ、速度・加速度の上限で 1 区間目が延びて止まって見える。
    向きを変えない区間 (待機点への直進) の次に回る区間が続くときの yaw も同じ。
    """
    point_vel = point_velocities(deltas, times)
    rest = np.abs(deltas) <= tolerance
    point_vel[:-1][rest] = 0.0
    point_vel[1:][rest] = 0.0
    return point_vel


def _hermite_coefficients(deltas, times, point_vel):
    """各区間の 3 次エルミート ``p(t) = a t^3 + b t^2 + v0 t`` の ``(a, b, v0)``。"""
    seg_times = times[:, None]
    v0 = point_vel[:-1]
    v1 = point_vel[1:]
    a = (v0 + v1) / seg_times ** 2 - 2.0 * deltas / seg_times ** 3
    b = 3.0 * deltas / seg_times ** 2 - (2.0 * v0 + v1) / seg_times
    return a, b, v0


def hermite_peaks(deltas, times, point_vel, norm=False):
    """各区間を点の速度 ``point_vel`` の 3 次エルミート補間で動かしたときの速度と
    加速度の最大値 (絶対値) を返す。形状は ``deltas`` と同じ、``norm=True`` なら
    ベクトルの大きさで ``(区間数,)`` (このときの速度は 101 点で評価する)。"""
    n_samples = 101
    seg_times = times[:, None]
    a, b, v0 = _hermite_coefficients(deltas, times, point_vel)
    v1 = point_vel[1:]
    acc0 = 2.0 * b
    acc1 = 6.0 * a * seg_times + 2.0 * b
    if norm:
        # t: (区間数, n_samples, 1)、速度: (区間数, n_samples, 軸数)
        t = (np.linspace(0.0, 1.0, n_samples)[None, :]
             * seg_times)[:, :, None]
        vel = (3.0 * a[:, None] * t ** 2 + 2.0 * b[:, None] * t
               + v0[:, None])
        return (np.max(np.linalg.norm(vel, axis=2), axis=1),
                np.maximum(np.linalg.norm(acc0, axis=1),
                           np.linalg.norm(acc1, axis=1)))
    peak = np.maximum(np.abs(v0), np.abs(v1))
    with np.errstate(divide='ignore', invalid='ignore'):
        t_star = -b / (3.0 * a)
        v_star = v0 - b ** 2 / (3.0 * a)
    inside = (a != 0.0) & (t_star > 0.0) & (t_star < seg_times)
    return (np.where(inside, np.maximum(peak, np.abs(v_star)), peak),
            np.maximum(np.abs(acc0), np.abs(acc1)))


def base_wheel_speed(velocity):
    """台車の系の速度 ``[..., (vx, vy, vyaw)]`` で最も速い車輪の速度 [rad/s]。"""
    v = np.asarray(velocity, dtype=np.float64)
    return (WHEEL_K_YAW * np.abs(v[..., 2])
            + WHEEL_K_XY * (np.abs(v[..., 0]) + np.abs(v[..., 1])))


def base_wheel_peaks(deltas, times, point_vel, start_yaws):
    """台車の各区間 (先頭の系の ``[dx, dy, dyaw]``) を 3 次エルミート補間で
    動かしたときの、最も速い車輪の速度の最大値 ``(区間数,)``。並進の速度は
    各時刻の向き (区間の始めの向き ``start_yaws`` + 区間内の回転) で台車の系へ
    回してから見る (101 点で評価する)。"""
    n_samples = 101
    seg_times = times[:, None]
    a, b, v0 = _hermite_coefficients(deltas, times, point_vel)
    # t: (区間数, n_samples, 1)、速度: (区間数, n_samples, 3)
    t = (np.linspace(0.0, 1.0, n_samples)[None, :] * seg_times)[:, :, None]
    vel = 3.0 * a[:, None] * t ** 2 + 2.0 * b[:, None] * t + v0[:, None]
    turned = (a[:, None, 2:] * t ** 3 + b[:, None, 2:] * t ** 2
              + v0[:, None, 2:] * t)[:, :, 0]
    yaw = np.asarray(start_yaws, dtype=np.float64)[:, None] + turned
    cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
    body = np.stack([cos_yaw * vel[..., 0] + sin_yaw * vel[..., 1],
                     -sin_yaw * vel[..., 0] + cos_yaw * vel[..., 1],
                     vel[..., 2]], axis=-1)
    return np.max(base_wheel_speed(body), axis=1)


def joint_max_velocities(joints, controlled_joint_names=None):
    """関節ごとの速度上限 × ``VEL_LIMIT_RATIO``。上限の無い関節と
    ``controlled_joint_names`` (None なら全関節) に無い関節は判定から外す (inf)。"""
    return np.array([
        joint.max_joint_velocity * VEL_LIMIT_RATIO
        if ((controlled_joint_names is None
             or joint.name in controlled_joint_names)
            and joint.max_joint_velocity > 0)
        else np.inf
        for joint in joints])


def base_trajectory_points(waypoints):
    """waypoint 列の台車の、先頭 waypoint 基準の累積 ``[dx, dy, dyaw]`` 列
    (先頭の向きの系。``move_trajectory_sequence`` に送る形)。"""
    points = []
    first = None
    for wp in waypoints:
        bx, by, byaw = (wp['base_position'][0], wp['base_position'][1],
                        wp['base_yaw'])
        if first is None:
            first = (bx, by, byaw)
        x0, y0, yaw0 = first
        dx_world = bx - x0
        dy_world = by - y0
        cos_yaw, sin_yaw = math.cos(yaw0), math.sin(yaw0)
        points.append([cos_yaw * dx_world + sin_yaw * dy_world,
                       -sin_yaw * dx_world + cos_yaw * dy_world,
                       byaw - yaw0])
    return points


def prepend_base_move(waypoints, base_move):
    """``waypoints`` (先頭が今の姿勢として送る waypoint) の前に、台車がまだ
    ``base_move`` (今の台車の系の ``[dx, dy, dyaw]``) だけ動いていない同じ姿勢の
    waypoint を足したリストを返す。``base_trajectory_points`` で送ると、腕は
    先頭の姿勢のまま台車が ``base_move`` だけ動き、そのまま残りへ続く。
    移動が無ければ ``waypoints`` をそのまま返す。"""
    move = [float(v) for v in base_move]
    if all(abs(v) <= 1e-6 for v in move):
        return waypoints
    first = waypoints[0]
    x, y, yaw = (first['base_position'][0], first['base_position'][1],
                 first['base_yaw'])
    # 今の姿勢 = first ∘ move^-1。向きは折り返さない (base_trajectory_points は
    # 向きの差で回す量を出す)。
    now_yaw = yaw - move[2]
    c, s = math.cos(now_yaw), math.sin(now_yaw)
    now_x = x - (c * move[0] - s * move[1])
    now_y = y - (s * move[0] + c * move[1])
    now = dict(first, base_position=[now_x, now_y, 0.0], base_yaw=now_yaw)
    return [now] + list(waypoints)


def compose_planar(a, b):
    """平面の姿勢 ``a`` の系で表した ``b`` (どちらも ``[x, y, yaw]``) を
    ``a`` の親の系へ移す (向きは折り返さない)。"""
    c, s = math.cos(a[2]), math.sin(a[2])
    return np.array([a[0] + c * b[0] - s * b[1],
                     a[1] + s * b[0] + c * b[1], a[2] + b[2]])


# 走っている台車を待機点から接近へつなぐとき、待機点からこの距離 [m] までの
# lead-in の点は通らず、今の位置からその先の点へ 1 区間でつなぐ (待機点で
# 曲がる・回り始めるところで減速しないように)。0.25 m 以上なら螺旋の入口まで
# min(差し替え時の速さ, lead-in の速さ) を下回らない (0.15 m では落ちる)。
SPLICE_LOOKAHEAD = 0.25


def _waypoint_pose(wp):
    return np.array([wp['base_position'][0], wp['base_position'][1],
                     wp['base_yaw']], dtype=np.float64)


def spliced_start(waypoints, offset):
    """``waypoints`` (先頭は区間先頭 = 動く前の姿勢、次が待機点) の先頭の台車を、
    そこから ``offset`` (先頭の系の ``[dx, dy, dyaw]``) だけ動いた今の姿勢に
    替えたリスト。走っている台車の今の位置から残りへつないで送るときに使う。"""
    first = waypoints[0]
    pose = compose_planar(_waypoint_pose(first), offset)
    now = dict(first, base_position=[float(pose[0]), float(pose[1]), 0.0],
               base_yaw=float(pose[2]))
    return [now] + list(waypoints[1:])


def splice_target_index(waypoints, max_index, lookahead=SPLICE_LOOKAHEAD):
    """走っている台車を今の位置から最初につなぐ点の添字。``waypoints`` は
    先頭が動く前の姿勢、次 (添字 1) が待機点。待機点から ``lookahead`` 以上
    離れた最初の点 (添字 ``max_index`` まで、ふつうは lead-in の終わり =
    接近の始点) で、それより前の点 (待機点を含む) は通らない (曲がり角・
    回り始めを 1 区間の 3 次補間でならす)。"""
    max_index = min(max_index, len(waypoints) - 1)
    if max_index < 1:
        return max(max_index, 0)
    standby = _waypoint_pose(waypoints[1])
    for j in range(1, max_index + 1):
        if np.linalg.norm(_waypoint_pose(waypoints[j])[:2]
                          - standby[:2]) >= lookahead:
            return j
    return max_index


def limited_time_list(arm_deltas, arm_max_vel, base_points, time_list,
                      log=None, base_start_velocity=None):
    """区間ごとの所要時間を、律速する軸の指令の速度・加速度の最大値がちょうど
    上限 (× ``VEL_LIMIT_RATIO``、加速度は ``ACCEL_TIME``) になるよう決めて返す。
    台車は最も速い車輪の速度も ``BASE_MAX_WHEEL_SPEED`` に収める。
    ``time_list`` は区間ごとの下限。

    ``arm_deltas``: 区間ごとの関節角の差 ``(区間数, 関節数)``、``arm_max_vel``:
    関節ごとの上限 (``joint_max_velocities``)。``base_points``: 区間先頭からの
    累積 ``[dx, dy, dyaw]`` 列 (``base_trajectory_points``)。どちらも None/空なら
    判定から外す。``log``: 上限内に収まらず一律に延ばしたときに文を渡す関数。
    ``base_start_velocity``: 台車が動いている途中から送るときの始点の速度
    (区間先頭の系の ``[vx, vy, vyaw]``、None なら静止)。
    """
    base_deltas = None
    if base_points is not None and len(base_points):
        points = np.vstack([np.zeros(3),
                            np.asarray(base_points, dtype=np.float64)])
        base_deltas = np.diff(points, axis=0)
    if arm_deltas is not None and not len(arm_deltas):
        arm_deltas = None
    if arm_deltas is None and base_deltas is None:
        return [float(t) for t in time_list]
    if arm_deltas is not None:
        # 型は呼び出し側のまま (実機ノードと同じ結果にするため)。
        arm_deltas = np.asarray(arm_deltas)
        arm_max_vel = np.asarray(arm_max_vel)

    if base_start_velocity is not None:
        # 始点の速度が上限を超えていると、区間をいくら延ばしても超過が残り、
        # 下の反復で時間が発散する (odom の速度の揺れなど)。時間を決めるときは
        # 上限で頭打ちにする。
        start = np.array(base_start_velocity, dtype=np.float64)
        limit_xy = BASE_MAX_VEL * VEL_LIMIT_RATIO
        limit_yaw = BASE_MAX_ANGVEL * VEL_LIMIT_RATIO
        speed = float(np.linalg.norm(start[:2]))
        if (speed > limit_xy * 1.05 or abs(start[2]) > limit_yaw * 1.05) \
                and log is not None:
            log('[debug][segment] 台車の始点の速度 ({:.2f} m/s, {:+.2f} rad/s) '
                'が上限を超えているため、時間を決めるときは上限で頭打ちに'
                'します。'.format(speed, start[2]))
        if speed > limit_xy:
            start[:2] *= limit_xy / speed
        start[2] = float(np.clip(start[2], -limit_yaw, limit_yaw))
        # 車輪の速度も同じく頭打ちにする (区間先頭の系 = 台車の系)。
        wheel = float(base_wheel_speed(start))
        if wheel > BASE_MAX_WHEEL_SPEED:
            start *= BASE_MAX_WHEEL_SPEED / wheel
        base_start_velocity = start

    def peak_ratios(times):
        # 区間・軸ごとの 速度/上限 と sqrt(加速度/上限)。
        vel_ratios = []
        acc_ratios = []
        if arm_deltas is not None:
            point_vel = point_velocities(arm_deltas, times)
            vel, acc = hermite_peaks(arm_deltas, times, point_vel)
            vel_ratios.append(vel / arm_max_vel)
            acc_ratios.append(acc / (arm_max_vel / ACCEL_TIME))
        if base_deltas is not None:
            point_vel = base_point_velocities(base_deltas, times)
            if base_start_velocity is not None:
                point_vel[0] = base_start_velocity
            # 並進は向きによらず超えないようベクトルの大きさで判定する。
            vel_xy, acc_xy = hermite_peaks(
                base_deltas[:, :2], times, point_vel[:, :2], norm=True)
            vel_yaw, acc_yaw = hermite_peaks(
                base_deltas[:, 2:], times, point_vel[:, 2:])
            vel_limit = np.array([BASE_MAX_VEL, BASE_MAX_ANGVEL]) \
                * VEL_LIMIT_RATIO
            vel_ratios.append(
                np.stack([vel_xy, vel_yaw[:, 0]], axis=1) / vel_limit)
            wheel = base_wheel_peaks(base_deltas, times, point_vel,
                                     points[:-1, 2])
            vel_ratios.append(wheel[:, None] / BASE_MAX_WHEEL_SPEED)
            acc_ratios.append(
                np.stack([acc_xy, acc_yaw[:, 0]], axis=1)
                / (vel_limit / ACCEL_TIME))
        return np.concatenate(
            vel_ratios + [np.sqrt(r) for r in acc_ratios], axis=1)

    min_times = np.array(time_list, dtype=np.float64)
    times = min_times.copy()
    for _ in range(TIME_LIMIT_MAX_ITERATIONS):
        # ratio 倍そのままだと振動するので平方根で半分だけ動かす。
        ratio = np.max(peak_ratios(times), axis=1)
        new_times = np.maximum(min_times, times * np.sqrt(ratio))
        if np.allclose(new_times, times, rtol=1e-4, atol=0.0):
            times = new_times
            break
        times = new_times
    # 残った超過は、超えている区間だけをその超過率で延ばす (短い区間どうしが
    # 点の速度で影響し合って上の反復が収まらないことがある。全区間を一律に
    # 延ばすと、1 区間の超過で接近全体が 1.2〜1.3 倍に延びる)。
    # 延ばしても超過が 1 を下回らない区間 (始点の速度そのものが上限を超える
    # など) では収まらないので、そのときと一律より長くなるときは
    # 全区間を一律に延ばす。
    worst = float(np.max(peak_ratios(times)))
    if worst <= 1.0:
        return [float(t) for t in times]
    uniform = times * worst
    local = times.copy()
    n_local = 0
    fitted = False
    for n_local in range(1, LOCAL_STRETCH_MAX_ITERATIONS + 1):
        ratio = np.max(peak_ratios(local), axis=1)
        if not np.all(np.isfinite(local)) or \
                np.sum(local) >= np.sum(uniform):
            break
        if float(np.max(ratio)) <= 1.0:
            fitted = True
            break
        over = ratio > 1.0
        local[over] *= ratio[over] * LOCAL_STRETCH_MARGIN
    if fitted:
        if worst > 1.01 and log is not None:
            log('[debug][segment] 速度上限の反復で収まらなかった区間 '
                '(最大 {:.3f} 倍) だけを延ばしました ({} 回、計 {:.2f} 秒、'
                '一律なら {:.2f} 秒)。'.format(
                    worst, n_local, float(np.sum(local)),
                    float(np.sum(uniform))))
        return [float(t) for t in local]
    if worst > 1.01 and log is not None:
        log('[debug][segment] 速度上限の反復で収まらなかったため '
            '全区間を {:.3f} 倍に延ばします。'.format(worst))
    return [float(t) for t in uniform]


class SegmentMotion(object):
    """1 ゴールで送る waypoint 列 (先頭が動き始めの姿勢) を、実機と同じ時間・
    同じ 3 次エルミート補間で動かしたときの姿勢を時刻で引けるようにしたもの。

    ``joint_names`` の関節角と台車 (world 系の x, y, yaw) を補間する。台車は
    実機と同じく先頭 waypoint の向きの系の累積移動量で補間してから world 系に戻す。
    """

    def __init__(self, waypoints, joint_names, joints_by_name,
                 min_segment_time=MIN_SEGMENT_TIME):
        """``joints_by_name``: 関節名 -> skrobot の関節 (速度上限に使う)。"""
        self.joint_names = list(joint_names)
        angles = np.array([wp['joint_angle_vector'] for wp in waypoints],
                          dtype=np.float64)
        self._angles = angles
        first = waypoints[0]
        self._base0 = (float(first['base_position'][0]),
                       float(first['base_position'][1]),
                       float(first['base_yaw']))
        # 先頭 waypoint を原点にした累積移動量 (先頭は 0)。
        self._base_points = np.asarray(
            base_trajectory_points(waypoints), dtype=np.float64)
        n_segments = len(waypoints) - 1
        if n_segments <= 0:
            self.times = np.zeros(0)
            self.duration = 0.0
            return
        arm_max_vel = joint_max_velocities(
            [joints_by_name[name] for name in self.joint_names])
        self.times = np.asarray(limited_time_list(
            np.diff(angles, axis=0), arm_max_vel, self._base_points[1:],
            [min_segment_time] * n_segments), dtype=np.float64)
        self.duration = float(np.sum(self.times))
        self._starts = np.concatenate([[0.0], np.cumsum(self.times)[:-1]])
        self._arm = _hermite_coefficients(
            np.diff(angles, axis=0), self.times,
            point_velocities(np.diff(angles, axis=0), self.times))
        base_deltas = np.diff(self._base_points, axis=0)
        self._base = _hermite_coefficients(
            base_deltas, self.times,
            base_point_velocities(base_deltas, self.times))

    def waypoint_time(self, index):
        """``index`` 番目の waypoint に着く時刻 [秒] (先頭が 0)。"""
        return float(np.sum(self.times[:index]))

    def sample(self, t):
        """時刻 ``t`` [秒] の ``(関節角 (joint_names の順), (x, y, yaw), 区間の
        番号 + 区間内の割合)`` を返す (範囲外は端の姿勢)。"""
        if len(self.times) == 0 or t <= 0.0:
            return self._angles[0].copy(), self._base_world(
                self._base_points[0]), 0.0
        if t >= self.duration:
            return self._angles[-1].copy(), self._base_world(
                self._base_points[-1]), float(len(self.times))
        k = int(np.searchsorted(self._starts, t, side='right') - 1)
        tau = t - self._starts[k]
        a, b, v0 = self._arm
        angles = (self._angles[k] + a[k] * tau ** 3 + b[k] * tau ** 2
                  + v0[k] * tau)
        a, b, v0 = self._base
        base = (self._base_points[k] + a[k] * tau ** 3 + b[k] * tau ** 2
                + v0[k] * tau)
        return angles, self._base_world(base), k + tau / self.times[k]

    def _base_world(self, point):
        x0, y0, yaw0 = self._base0
        dx, dy, dyaw = point
        cos_yaw, sin_yaw = math.cos(yaw0), math.sin(yaw0)
        return (x0 + cos_yaw * dx - sin_yaw * dy,
                y0 + sin_yaw * dx + cos_yaw * dy,
                yaw0 + dyaw)
