# -*- coding:utf-8 -*-
"""横並び移動 (``side_by_side_transition``) で下ろし方・掌の向きを選ぶのに使う、人の楽さの指標 (人の項)。

人の項は 11 成分 (``TERM_NAMES``、各 e/ε):
  [モーメント, LUBA 7 成分 (肩の屈曲・外転は負の側だけ), 届かない量, 上腕の挙上, 可操作度のヒンジ]。

座標: 人の肩を原点、右手の正準座標 (x = 前、y = 左、z = 上、差し出す腕の外向き = -y)。左手は y を反転して写す
(``canonical_basis``)。位置は人ごとの腕の長さ (上腕 + 前腕) で割る。

``xp`` は numpy か jax.numpy (このモジュールは jax を import しない)。
"""

import math

import numpy as np

# 標準の腕 (合成データ 67 人の中央値)。人の項は掌の位置を人ごとの腕の長さで割り、この腕に写して測る。
UPPER = 0.236
FORE = 0.240
LENGTH = UPPER + FORE
# 押し込み時の手首の、掌の座標系 (指先・法線・指先 x 法線) での位置 [m] (既定の手首)。
WRIST_IN_PALM = np.array([-0.041, 0.0, 0.0])
# Winter の標準値 (質量比、重心の近位からの割合)。
MASS = (('upper', 0.028), ('fore', 0.016), ('hand', 0.006))
COM = dict(upper=0.43, fore=0.43, hand=0.50)
JOINTS = ('shoulder_flexion', 'shoulder_abduction', 'shoulder_rotation',
          'elbow_flexion', 'pronation', 'wrist_flexion', 'wrist_deviation')
ROTATION_WEIGHT_DEG = (10.0, 30.0)
MANIP_THETA = np.radians(np.arange(0.0, 180.01, 0.5))
MANIP_AXIS_EPS = 1e-9
MOMENT_EPS = 0.0099
REACH_EPS = 0.05
ELEVATION_EPS = 90.0
# 可操作度のヒンジの下限 (最大値に対する割合、ε = 下限)。
MANIP_MIN = 0.4
# 人の項の成分の名前 (残差の並び)。
TERM_NAMES = ('moment',) + JOINTS + ('reach', 'elevation', 'manipulability')

DOWN = np.array([0.0, 0.0, -1.0])
UP = np.array([0.0, 0.0, 1.0])
FWD = np.array([1.0, 0.0, 0.0])
OUT = np.array([0.0, -1.0, 0.0])
EXT_SIGN = 1.0 if float(np.dot(np.cross(FWD, OUT), DOWN)) > 0.0 else -1.0
MEDIAL = 1.0 if float(np.dot(np.cross(FWD, DOWN), -OUT)) > 0.0 else -1.0


def luba_limits():
    """LUBA の限界 [度] (正の側、負の側。無い側は inf)。"""
    import side_by_side_transition as sbs
    pos, neg = [], []
    for key in JOINTS:
        p, n = sbs.luba_limit(key, True), sbs.luba_limit(key, False)
        pos.append(math.inf if p is None else p)
        neg.append(math.inf if n is None else n)
    return np.array(pos), np.array(neg)


def finger_length():
    import side_by_side_transition as sbs
    return float(sbs.HUMAN_FINGER_LENGTH)


def constants():
    """人の項が使う定数 (LUBA の限界・指の長さ)。"""
    pos, neg = luba_limits()
    return dict(limit_pos=pos, limit_neg=neg, finger_length=finger_length())


# --- 人の項 -----------------------------------------------------------------

def _unit(xp, v):
    return v / xp.sqrt(xp.sum(v * v) + 1e-12)


def _skew(xp, v):
    return xp.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def _rotation_between(xp, a, b):
    a, b = _unit(xp, a), _unit(xp, b)
    k = _skew(xp, xp.cross(a, b))
    c = xp.dot(a, b)
    return xp.eye(3) + k + k @ k / (1.0 + c + 1e-6)


def _signed_angle(xp, a, b, axis):
    axis = _unit(xp, axis)
    a = a - xp.dot(a, axis) * axis
    b = b - xp.dot(b, axis) * axis
    return xp.degrees(xp.arctan2(xp.dot(xp.cross(a, b), axis), xp.dot(a, b)))


def _two_link_elbow(xp, wrist, upper, fore):
    dist = xp.sqrt(xp.sum(wrist * wrist) + 1e-12)
    e1 = wrist / dist
    reach = xp.minimum(dist, upper + fore - 1e-6)
    a = (upper ** 2 - fore ** 2 + reach ** 2) / (2.0 * reach)
    r = xp.sqrt(xp.maximum(upper ** 2 - a ** 2, 0.0) + 1e-10)
    pref = xp.asarray(DOWN + 0.3 * OUT)
    q = pref - xp.dot(pref, e1) * e1
    return a * e1 + r * _unit(xp, q), dist


def comfort(xp, pos_n, rot, upper_ratio, consts, elbow_n=None, wrist_n=None):
    """正準座標の掌 ``pos_n``・``rot``、上腕の比 ``upper_ratio`` の腕の角度・モーメント・可操作度など。

    ``elbow_n``・``wrist_n`` (正準座標、腕の長さで割った肘・手首) を与えると、
    手首を掌から 4.1 cm・肘を 2 リンクの規則で決める代わりに、その肘・手首を使う (``sbs.HumanArm`` の腕)。
    角度の定義は ``sbs`` の ``human_arm_joint_angles``・``human_wrist_angles`` と同じ式。"""
    L = LENGTH
    upper = upper_ratio * L
    fore = L - upper
    pos = pos_n * L
    if wrist_n is None:
        wrist = pos + rot @ xp.asarray(WRIST_IN_PALM)
        elbow, dist = _two_link_elbow(xp, wrist, upper, fore)
    else:
        wrist = xp.asarray(wrist_n) * L
        elbow = xp.asarray(elbow_n) * L
        dist = xp.sqrt(xp.sum(wrist * wrist) + 1e-12)
    ua = _unit(xp, elbow)
    fa = _unit(xp, wrist - elbow)
    f, o, up, down = (xp.asarray(v) for v in (FWD, OUT, UP, DOWN))
    normal = rot[:, 1]
    sagittal = xp.sqrt(xp.dot(ua, f) ** 2 + xp.dot(ua, up) ** 2)
    flexion = xp.where(sagittal > 0.2, xp.degrees(xp.arctan2(
        xp.dot(ua, f), -xp.dot(ua, up))), 0.0)
    abduction = xp.degrees(xp.arcsin(xp.clip(xp.dot(ua, o), -0.999999, 0.999999)))
    elbow_flex = xp.degrees(xp.arctan2(
        xp.sqrt(xp.sum(xp.cross(ua, fa) ** 2) + 1e-12), xp.dot(ua, fa)))
    carry = _rotation_between(xp, down, ua)
    neutral_fore = carry @ f
    rotation = EXT_SIGN * _signed_angle(xp, neutral_fore, fa, ua)
    hi = elbow_flex >= 20.0
    ref_hi = MEDIAL * xp.cross(fa, ua)
    ref_lo = _rotation_between(xp, ua, fa) @ (MEDIAL * xp.cross(neutral_fore, ua))
    ref = xp.where(hi, ref_hi, ref_lo)
    pronation = -MEDIAL * _signed_angle(xp, ref, normal, fa)
    fingers, radial = rot[:, 0], rot[:, 2]
    along = xp.dot(fa, fingers)
    wrist_flexion = xp.degrees(xp.arctan2(-xp.dot(fa, normal), along))
    wrist_dev = xp.degrees(xp.arctan2(-xp.dot(fa, radial), along))
    angles = xp.stack([flexion, abduction, rotation, elbow_flex, pronation,
                       wrist_flexion, wrist_dev])
    lim_pos = xp.asarray(consts['limit_pos'])
    lim_neg = xp.asarray(consts['limit_neg'])
    limit = xp.where(angles >= 0.0, lim_pos, lim_neg)
    finite = xp.isfinite(limit)
    usage = xp.where(finite, xp.abs(angles) / xp.where(finite, limit, 1.0), 0.0)
    lo, hi_deg = ROTATION_WEIGHT_DEG
    rotation_weight = xp.clip((elbow_flex - lo) / (hi_deg - lo), 0.0, 1.0)
    usage = usage * xp.asarray([1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0]) + \
        usage * xp.asarray([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]) * rotation_weight
    tip = pos + fingers * consts['finger_length']
    coms = dict(upper=COM['upper'] * elbow,
                fore=elbow + COM['fore'] * (wrist - elbow),
                hand=wrist + COM['hand'] * (tip - wrist))
    moment = sum(m * xp.sqrt(coms[k][0] ** 2 + coms[k][1] ** 2 + 1e-12)
                 for k, m in MASS) / L
    elevation = xp.degrees(xp.arccos(xp.clip(xp.dot(ua, down), -0.999999, 0.999999)))
    pref = xp.asarray(DOWN + 0.3 * OUT)
    axis = _unit(xp, xp.cross(elbow, wrist - elbow) + MANIP_AXIS_EPS * xp.cross(elbow, pref))
    js = xp.cross(xp.eye(3), pos).T
    je = xp.cross(axis, pos - elbow)
    jac = xp.concatenate([js, je[:, None]], axis=1) / L
    w = xp.sqrt(xp.maximum(xp.linalg.det(jac @ jac.T), 0.0) + 1e-12)
    l1 = upper / L
    l2 = 1.0 - l1
    th = xp.asarray(MANIP_THETA)
    w_max = xp.max(l1 * l2 * xp.sin(th) * xp.sqrt(l1 ** 2 + l2 ** 2 + 2.0 * l1 * l2 * xp.cos(th)))
    return dict(moment=moment, usage=usage, reach=dist / L, angles=angles,
                elbow_flex=elbow_flex, elevation=elevation, manipulability=w / w_max)


def errors(xp, pos_n, rot, upper_ratio, consts, elbow_n=None, wrist_n=None):
    """人の項の 11 成分 (``TERM_NAMES`` の順、各 e/ε)。``elbow_n``・``wrist_n`` は ``comfort`` と同じ。"""
    c = comfort(xp, pos_n, rot, upper_ratio, consts, elbow_n, wrist_n)
    first_two = xp.asarray([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    e_joint = c['usage'] * (1.0 - first_two * (c['angles'] >= 0.0))
    e_reach = xp.maximum(c['reach'] - 1.0, 0.0) / REACH_EPS
    e_elev = c['elevation'] / ELEVATION_EPS
    e_manip = xp.maximum(MANIP_MIN - c['manipulability'], 0.0) / MANIP_MIN
    return xp.concatenate([xp.reshape(c['moment'] / MOMENT_EPS, (1,)), e_joint,
                           xp.stack([e_reach, e_elev, e_manip])])


def canonical(xp, palm_pos, palm_rot, p):
    """世界の掌を人の正準座標へ (位置は腕の長さで割る)。``p`` は ``person_values``。"""
    basis = p['human_basis'].reshape(3, 3)
    pos = basis @ (palm_pos - p['human_shoulder']) / p['human_length'][0]
    rot = basis @ palm_rot
    fingers, normal = rot[:, 0], rot[:, 1]
    return pos, xp.stack([fingers, normal, xp.cross(fingers, normal)], axis=1)


# --- 1 人分の値 (numpy) ---------------------------------------------------

def canonical_basis(forward, outward):
    """正準座標への行列 (行が 前・-外向き・上)。左手は鏡映 (行列式 -1) になり、y を反転して右手に写す。"""
    f = np.array([forward[0], forward[1], 0.0], dtype=np.float64)
    f = f / np.linalg.norm(f)
    o = np.asarray(outward, dtype=np.float64)
    return np.array([f, -o, [0.0, 0.0, 1.0]])


def person_values(joints, hand):
    """人の肩・正準座標の行列・腕の長さ・上腕の比 (``sbs.HumanArm`` と同じ骨格の値)。"""
    import side_by_side_transition as sbs
    import solve_palm_ik as spik
    shoulder = np.asarray(joints['{}Shoulder'.format(hand)], dtype=np.float64)
    elbow = np.asarray(joints['{}Elbow'.format(hand)], dtype=np.float64)
    wrist = np.asarray(joints['{}Wrist'.format(hand)], dtype=np.float64)
    upper = float(np.linalg.norm(elbow - shoulder))
    fore = float(np.linalg.norm(wrist - elbow))
    facing = spik.human_facing_direction(joints)
    basis = canonical_basis(facing, sbs._outward(joints, hand))
    return dict(human_shoulder=shoulder, human_basis=basis.ravel(),
                human_length=[upper + fore], human_ratio=[upper / (upper + fore)])
