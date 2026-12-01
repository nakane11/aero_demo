#!/usr/bin/env python3
# -*- coding:utf-8 -*-

"""掌の位置姿勢 JSON (``estimate_palm_poses.py`` の出力) から、Aero が手を繋ぐ
全身 IK (台車移動を含む) を人物ごとにバッチで解き、結果を JSON に保存する
オフライン処理。``offered_hand`` が null の人物は ``target: false`` の JSON
だけを書く。

人物は Aero の前方 ``HUMAN_FRONT_DISTANCE`` に平行移動してから解く。収束した
候補のうち、厳密形状での事後検証と後処理判定を通ったものを採用する
(``pick_verified_candidate``)。

Usage
-----
    rosrun aero_demo generate_random_human_poses.py --num-samples 100
    rosrun aero_demo estimate_palm_poses.py
    rosrun aero_demo solve_palm_ik.py

(既定の入出力先は data/synthetic/ 直下の random_human_poses/ ->
random_palm_poses/ -> random_handshake_poses/)
"""

import argparse
import collections
import contextlib
import copy
import itertools
import json
import math
import os
import sys
import threading
import time
import zlib

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SYNTHETIC_DIR = os.path.join(_THIS_DIR, '..', 'data', 'synthetic')
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
_PKG_SRC_DIR = os.path.join(os.path.dirname(_THIS_DIR), 'src')
if _PKG_SRC_DIR not in sys.path:
    sys.path.insert(0, _PKG_SRC_DIR)

from aero_demo import json_io  # noqa: E402  (パス追加後に import)
from aero_demo import xla_flags  # noqa: E402

xla_flags.enable_while_command_buffer()

# jax の永続コンパイルキャッシュ (jax の import 前に設定する必要がある)。
os.environ.setdefault(
    'JAX_COMPILATION_CACHE_DIR',
    os.path.expanduser('~/.cache/jax_compilation_cache'))
os.environ.setdefault('JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS', '0')
os.environ.setdefault('JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES', '0')

from skrobot.coordinates import CascadedCoords  # noqa: E402
from skrobot.coordinates import Coordinates  # noqa: E402
from skrobot.coordinates.math import matrix2ypr, normalize_mask  # noqa: E402
from skrobot.coordinates.math import quaternion2matrix  # noqa: E402
from skrobot.coordinates.math import rpy_matrix  # noqa: E402
from skrobot.model import Link  # noqa: E402
from skrobot.model import RobotModel  # noqa: E402
from skrobot.model.primitives import Cylinder  # noqa: E402
from skrobot.models import Aero  # noqa: E402

from aero_demo.collision_model import build_collision_model_urdf  # noqa: E402

# 掌の +Y (甲->掌) まわりの回転角 [deg] で、ロボットの手首側 (grasp_link の
# -X) が人間の親指側/小指側に来るもの。差し出す手の左右で符号が逆。
THUMB_SIDE_DEG_BY_HAND = {'R': 90.0, 'L': -90.0}
PINKY_SIDE_DEG_BY_HAND = {'R': -90.0, 'L': 90.0}

# 掌の法線の z 成分がこれを超えれば上向き、-これ未満なら下向き、間は横向き。
PALM_VERTICAL_THRESHOLD = math.sin(math.radians(30.0))


def turn_candidates_deg(hand, palm):
    """差し出す手 ``hand`` ('R'/'L') と掌 ``palm`` から、試す向き [deg] を優先順に
    返す (上向き: 親指側、下向き: 小指側、横向き: 0 度が先頭)。"""
    thumb_deg = THUMB_SIDE_DEG_BY_HAND[hand]
    pinky_deg = PINKY_SIDE_DEG_BY_HAND[hand]
    normal_z = float(np.asarray(palm['y_axis'], dtype=np.float64)[2])
    if normal_z > PALM_VERTICAL_THRESHOLD:
        return (thumb_deg, 0.0, pinky_deg)
    if normal_z < -PALM_VERTICAL_THRESHOLD:
        return (pinky_deg, 0.0, thumb_deg)
    return (0.0, thumb_deg, pinky_deg)


# ``turn_candidates_deg`` が返す候補数。
NUM_TURN_CANDIDATES = 3

# 人の手に対して使うロボットの腕 (同じ方向を向いて反対側の手で繋ぐ)。
DEFAULT_ROBOT_ARM = {'L': 'r', 'R': 'l'}

# 人物をこの距離だけ Aero (原点) の前方 (+x) に平行移動してから解く。
HUMAN_FRONT_DISTANCE = 3.0  # [m]

# 差し出された掌 1 回に対する計画 (IK -> 接近の軌道計画 -> 動く前に確保する
# 横並び移動) 全体の時間の上限 [秒]。超えたら残りの探索をやめる。実機ノード
# (run_camera_pipeline_test.py --plan-time-limit) と合成 (solve_palm_ik.py・
# plan_handshake_motion.py の --plan-time-limit) で共有する。
PLAN_TIME_LIMIT = 5.0

# 台車の可動域の半幅 (人物の立ち位置中心)。
BASE_X_MOVABLE_HALF_RANGE = 3.0  # [m]
BASE_Y_MOVABLE_HALF_RANGE = 3.0  # [m]

# 台車の [x, y, yaw] の既定の (下限, 上限) (IK 開始位置 = 原点基準)。
DEFAULT_BASE_X_RANGE = (HUMAN_FRONT_DISTANCE - BASE_X_MOVABLE_HALF_RANGE,
                        HUMAN_FRONT_DISTANCE + BASE_X_MOVABLE_HALF_RANGE)
DEFAULT_BASE_Y_RANGE = (-BASE_Y_MOVABLE_HALF_RANGE, BASE_Y_MOVABLE_HALF_RANGE)
DEFAULT_BASE_YAW_RANGE = (-math.pi / 2.0, math.pi / 2.0)


# 1 目標姿勢あたりの初期値の数 (0 番目は seed_arm_pose、残りは一様乱数)。
DEFAULT_ATTEMPTS_PER_POSE = 256

# 干渉回避付きバッチ IK の反復回数・収束閾値。
DEFAULT_COLLISION_IK_STOP = 80
DEFAULT_COLLISION_IK_THRE = 0.03  # [m]
DEFAULT_COLLISION_IK_RTHRE = math.radians(8.0)  # [rad]

# 人体との干渉ペナルティの重みとマージン [m] (マージンは軌道最適化の効き始めと同じ。
# 事後検証の距離は DEFAULT_HOVER_HUMAN_CLEARANCE)。
DEFAULT_COLLISION_WEIGHT = 10.0
DEFAULT_COLLISION_MARGIN = 0.06

# 自己干渉ペナルティのマージン [m] (重みの既定は collision_weight と同じ)。
DEFAULT_SELF_COLLISION_MARGIN = 0.02

# バッチ IK の干渉ペナルティでのロボット側の形状 (事後検証と同じ箱・円柱・球)。
DEFAULT_IK_COLLISION_GEOMETRY = 'primitive'

# hover 目標は、押し込みの最終目標を掌の法線方向に PRESS_IN_LIFT 浮かせ、
# ロボットの指先と逆向きに PRESS_IN_SLIDE ずらした位置。押し込みは指先方向へ
# 押し出しながら詰める曲線 (press_in_target_position)。
PRESS_IN_LIFT = 0.04  # [m]
PRESS_IN_SLIDE = 0.15  # [m]
# 最終目標を掌の位置からさらに指先方向へ進める量。hover の位置は変えずに、押し出す
# 距離が PRESS_IN_SLIDE + PRESS_IN_ADVANCE になる。
PRESS_IN_ADVANCE = 0.0  # [m]
# 指先方向の進み u (0 -> 1) に対し、法線方向は 1 - u**指数 で詰める
# (大きいほど押し出しの終盤で詰める、1 で直線)。
PRESS_IN_CURVE_EXPONENT = 4.0
# 押し込み中に台車が受け持つ、指先方向の押し出しの水平成分の割合 (0 で台車固定)。
PRESS_IN_BASE_RATIO = 1.0
# 押し込み区間の手先目標の数 (hover を含まず最終目標を含む)。
PRESS_IN_PATH_POINTS = 8
# 押し込み区間で腰を上げないか: 'strict' は脚を腰が高くなる側へ動かさない
# (解けなければ失敗)、'fallback' は解けないときだけ制限なし。
PRESS_IN_LEG_RISE = 'strict'
PRESS_IN_LEG_RISE_MODES = ('strict', 'fallback')
# 押し込みで腰が上がってよい量 [m]。LEG_RISE_PIN_TOLERANCE は脚の関節を直前の
# 角度に合わせるときの許容 [rad] (その 2 倍)。
LEG_RISE_ALLOW = 0.20  # [m]
LEG_RISE_PIN_TOLERANCE = 2.0 * LEG_RISE_ALLOW

# hover 姿勢の事後検証でロボットと人体 (全身) の間に空ける距離 [m]。
# 接近・押し込み区間・横並び移動の検証と揃える (IK のペナルティは
# DEFAULT_COLLISION_MARGIN のまま)。
DEFAULT_HOVER_HUMAN_CLEARANCE = 0.05  # [m]

# 差し出した手 (掌・指) と同じ側の前腕だけに空ける距離 [m] (hover・接近)。
OFFERED_HAND_CLEARANCE = 0.02  # [m]

# 押し込み区間で、差し出した手まわり以外の人体に空ける距離 [m]。
PRESS_IN_HUMAN_CLEARANCE = 0.05  # [m]

# 後処理判定の目標の掌からのオフセット [m] (負 = 掌にわずかにめり込む)。
POST_PROCESS_TARGET_HOVER_OFFSET = -0.01  # [m]

# 後処理判定の腕 IK (ヤコビアン法、干渉回避・台車なし) の反復回数・収束閾値。
DEFAULT_POST_PROCESS_IK_STOP = 40
DEFAULT_POST_PROCESS_IK_THRE = 0.01  # [m]
DEFAULT_POST_PROCESS_IK_RTHRE = math.radians(5.0)  # [rad]

# 押し込み直前の最終補正で、目標の変化がこれを超えたら補正しない (誤検出対策)。
REFINE_MAX_POSITION_CHANGE = 0.25  # [m]
REFINE_MAX_ROTATION_CHANGE = math.radians(60.0)  # [rad]
# 最終補正が脚を動かす段階 (名前, 脚を IK で固定するか, 動かせる角度 [rad] or None)。
REFINE_LEG_STAGES = (('fixed', True, None),
                     ('limited', False, math.radians(8.0)))
# 最終補正の 'fixed' の段では、押し込みの区間で hover から計画の押し込み後への関節の補間を IK の
# 初期値にし、押し込み後は脚を計画の角度に固定する (hover の脚のままだと腰で合わせることになり、
# 腰ピッチが計画と違う向きに大きく動く)。
# 'limited' の段 (脚を hover から ±leg_range) では、腰を上げない側の制限 (_pin_leg_floor) の基準を
# 幅で狭めた後の可動域にし、両側とも ±leg_range を上限にする。
# 検出した掌の向きのままでは解けないとき、向きを計画時の掌へ寄せる割合 (0: 検出した向き、
# 1: 計画時の向き、位置は常に検出した位置)。この順に試す (``refine_post_process``)。
REFINE_ROTATION_BLENDS = (0.0, 0.5, 1.0)
# True: 脚の段階ごとに向きの寄せを順に試す (脚固定で寄せた解を、脚を動かす解より
# 先に試す)。False: 向きの寄せごとに脚の段階を順に試す。
REFINE_STAGE_MAJOR = True

# pick_verified_candidate が事後検証・後処理を試す候補数の上限 (None = 無制限)。
DEFAULT_POST_PROCESS_MAX_CANDIDATES = None

# 後処理判定の視線 IK (首 3 関節、rotation_mask='xy') の反復回数・収束閾値。
# 反復は腕と同じ (最終補正 (refine_post_process) は視線も腕と同じ反復で解くため)。
DEFAULT_POST_PROCESS_GAZE_IK_STOP = DEFAULT_POST_PROCESS_IK_STOP
DEFAULT_POST_PROCESS_GAZE_IK_RTHRE = math.radians(5.0)  # [rad]
# 腕と視線の同時 IK が解けないときは腕だけで押し込み、首だけで掌へ向け直す。
# 視線のずれがこれ未満なら採用する。
POST_PROCESS_ARM_ONLY_GAZE_TOLERANCE = math.radians(15.0)  # [rad]

# head_link -> camera_link (launch/decompress.launch の head_to_camera_link と
# 同じ値、四元数は (x, y, z, w))。視線 IK は head_end_coords ではこの光軸を使う。
HEAD_TO_CAMERA_LINK_POS = (0.02918, 0.00703, 0.19434)  # [m]
HEAD_TO_CAMERA_LINK_QUAT_XYZW = (-0.004963, -0.024023, 0.012764, 0.999618)
# camera_link -> optical frame の回転 (REP 103、列が optical の各軸)。
CAMERA_LINK_TO_OPTICAL_ROT = np.array([[0.0, 0.0, 1.0],
                                       [-1.0, 0.0, 0.0],
                                       [0.0, -1.0, 0.0]])

# 差し出した手へ首を向けるときの視線の基準点 (``gaze_coords`` の ratio)。接近中・hover は
# カメラが手を画角に捉えられるよう 0.5、押し込みの最終姿勢は顔が手を向くよう 1.0
# (hover で再検出が終わった後でカメラは手を見なくてよい)。
GAZE_HOVER_RATIO = 0.5
GAZE_FINAL_RATIO = 1.0

# 肘の下限 [deg] (0 度 = 伸ばした状態)。曲げきった不自然な解を避ける。
ELBOW_MIN_ANGLE_DEG = -120.0

# 脚 (ankle: 0〜90 度、knee: -90〜0 度) の腰が低くなる側を削る比率。
LEG_LOW_SIDE_MARGIN_RATIO = 0.3

# 腰ピッチの上限 [deg]。URDF は 34.95 度だが実機は 32.96 度で止まる (ハード上限)。
WAIST_P_MAX_ANGLE_DEG = 32.5

# 首ピッチの上限 [deg]。URDF は 55 度だが実機は 45.44 度で止まる。
NECK_P_MAX_ANGLE_DEG = 44.5

# 首ロールを視線 IK で使わず固定する角度 [deg] (実機の首は差動アクチュエータで、
# ロールを付けると頭打ちになり /joint_states の符号も逆のため)。
NECK_ROLL_FIXED_ANGLE = 0.0

# 干渉回避付きバッチ IK だけに適用する関節可動域の上下マージン比率
# (端に張り付いた解では押し込みの IK が解けにくいため)。
DEFAULT_COLLISION_IK_JOINT_LIMIT_MARGIN_RATIO = 0.05

# 候補選択の「関節の曲げ量コスト」(関節角 [rad] の重み付き二乗和) の対象
# 関節 ({arm}_{接尾辞}_joint) と重み。ヨー軸・首・台車は含めない。
JOINT_BEND_COST_JOINTS = {
    'shoulder_p': 0.3,
    'shoulder_r': 1.5,
    'elbow': 1.0,
    'wrist_p': 1.0,
    'wrist_r': 3.0,
}


# 候補のコストに足す hover の腰の沈み込み (CROUCH_REFERENCE_WAIST_Z からの
# 下がり量 [m]) の重み (0 で無効)。
CROUCH_WEIGHT = 300.0
# 候補のコストに足す hover の腰の前傾 (waist_p が正) [rad] の二乗の重み
# (0 で無効)。
BOW_WEIGHT = 200.0
# 沈み込みの基準にする腰の高さ [m] (接近の始点の姿勢: 足首 30°・膝 -30°)。
CROUCH_REFERENCE_WAIST_Z = 0.853


def _joint_bend_cost_indices(robot, robot_arm):
    """曲げ量コストの各関節の ``angle_vector`` 中の添字と重みのリストを返す。"""
    index_by_name = {joint.name: i for i, joint in enumerate(robot.joint_list)}
    return [(index_by_name['{}_{}_joint'.format(robot_arm, suffix)], weight)
           for suffix, weight in JOINT_BEND_COST_JOINTS.items()]


def _joint_bend_cost_from_vector(angle_vector, bend_cost_indices):
    """``angle_vector`` の曲げ量コスト (小さいほど自然な姿勢) を返す。"""
    cost = 0.0
    for index, weight in bend_cost_indices:
        cost += weight * float(angle_vector[index]) ** 2
    return cost

# 人体の干渉回避用の円柱: (関節名 A, 関節名 B, 半径 [m])。HeadCenter は
# _fill_missing_joints_straight_down が補う頭の中心。
HUMAN_COLLISION_SEGMENTS = (
    ('HeadCenter', 'Neck', 0.10),
    ('Neck', 'RShoulder', 0.09),
    ('Neck', 'LShoulder', 0.09),
    ('RShoulder', 'RElbow', 0.06),
    ('LShoulder', 'LElbow', 0.06),
    ('RElbow', 'RWrist', 0.04),
    ('LElbow', 'LWrist', 0.04),
    ('RShoulder', 'RHip', 0.13),
    ('LShoulder', 'LHip', 0.13),
    ('RHip', 'LHip', 0.13),
    ('RHip', 'RKnee', 0.09),
    ('RKnee', 'RAnkle', 0.06),
    ('LHip', 'LKnee', 0.09),
    ('LKnee', 'LAnkle', 0.06),
)

# 人の足 (靴を含む) の円柱。骨格に足先・かかとの点は無いので、足首から腰の
# 正面方向 (``human_foot_segments``) を FOOT_TOE_OUT_DEG だけ外へ開いた向きに、
# かかと側 FOOT_HEEL_LENGTH・つま先側 FOOT_TOE_LENGTH の軸を床から半径の高さに
# 置く。寸法は SMPL の裸足 (足首から前 0.11〜0.20 m・後ろ 0.05〜0.08 m・
# 外向き 15°・幅 ±0.05 m) に靴の約 2 cm を足した値。床は z = 0。
FOOT_TOE_LENGTH = 0.20
FOOT_HEEL_LENGTH = 0.09
FOOT_TOE_OUT_DEG = 15.0
FOOT_RADIUS = 0.05
# 人の向きが求まらないときは、足首の真下に向きによらず足を覆う鉛直の円柱を置く。
FOOT_FALLBACK_RADIUS = FOOT_TOE_LENGTH
HUMAN_FOOT_SIDES = ('R', 'L')
# 胴体の 3 本の円柱の半径を決める幅の関節。半径は前後の厚みで、肩幅・腰幅から概算する。
_TORSO_SEGMENT_WIDTH_JOINTS = {
    ('RShoulder', 'RHip'): ('RShoulder', 'LShoulder'),
    ('LShoulder', 'LHip'): ('RShoulder', 'LShoulder'),
    ('RHip', 'LHip'): ('RHip', 'LHip'),
}
# 体幹の前後の厚み / 左右の幅 (経験則)。
TORSO_DEPTH_TO_WIDTH_RATIO = 0.55
# 衣服等の安全マージン [m]。実カメラの骨格 (``SURFACE_SHIFTED_MARKER`` あり)
# では 0 にする。
TORSO_RADIUS_MARGIN = 0.03
SURFACE_TORSO_RADIUS_MARGIN = 0.0
# 誤検出対策の半径のクリップ範囲 [m]。
MIN_TORSO_RADIUS = 0.08
MAX_TORSO_RADIUS = 0.20


def _torso_segment_radius(name_a, name_b, default_radius, joint_positions):
    """胴体の辺なら肩幅/腰幅から概算した半径を、それ以外は ``default_radius`` を返す。"""
    width_joints = _TORSO_SEGMENT_WIDTH_JOINTS.get((name_a, name_b))
    if width_joints is None:
        return default_radius
    joint_a, joint_b = width_joints
    if joint_a not in joint_positions or joint_b not in joint_positions:
        return default_radius
    width = float(np.linalg.norm(
        np.asarray(joint_positions[joint_a], dtype=np.float64)
        - np.asarray(joint_positions[joint_b], dtype=np.float64)))
    margin = (SURFACE_TORSO_RADIUS_MARGIN
              if SURFACE_SHIFTED_MARKER in joint_positions
              else TORSO_RADIUS_MARGIN)
    radius = 0.5 * width * TORSO_DEPTH_TO_WIDTH_RATIO + margin
    return float(np.clip(radius, MIN_TORSO_RADIUS, MAX_TORSO_RADIUS))


# 実カメラの骨格の関節は表面の点なので、体幹の関節をカメラから離れる水平方向へずらす。
TORSO_SURFACE_JOINTS = ('Neck', 'RShoulder', 'LShoulder', 'RHip', 'LHip')
DEFAULT_TORSO_SURFACE_OFFSET = 0.07  # [m]
# 頭・腕・脚の関節も表面の点なので、部位の太さ程度奥へずらす [m]。
LIMB_SURFACE_OFFSETS = {
    'Nose': 0.08,
    'REar': 0.05, 'LEar': 0.05,
    'RElbow': 0.04, 'LElbow': 0.04,
    'RWrist': 0.03, 'LWrist': 0.03,
    'RKnee': 0.05, 'LKnee': 0.05,
    'RAnkle': 0.05, 'LAnkle': 0.05,
}
# ``shift_torso_joints_from_surface`` でずらした骨格の目印 (値は点)。
SURFACE_SHIFTED_MARKER = 'SurfaceShifted'


def shift_torso_joints_from_surface(joint_positions, viewpoint_xy,
                                    offset=DEFAULT_TORSO_SURFACE_OFFSET):
    """体幹の関節を ``viewpoint_xy`` (カメラの x/y) から離れる水平方向へ ``offset`` [m]、
    頭・腕・脚の関節を ``LIMB_SURFACE_OFFSETS`` ずつずらし、目印を加えたコピーを返す。
    ``offset`` が 0 以下なら何もしない。"""
    if offset <= 0.0 or not joint_positions:
        return joint_positions
    offsets = dict(LIMB_SURFACE_OFFSETS)
    offsets.update((name, offset) for name in TORSO_SURFACE_JOINTS)
    viewpoint_xy = np.asarray(viewpoint_xy, dtype=np.float64)[:2]
    shifted = dict(joint_positions)
    for name, joint_offset in offsets.items():
        if name not in shifted:
            continue
        pos = np.array(shifted[name], dtype=np.float64)
        direction = pos[:2] - viewpoint_xy
        norm = float(np.linalg.norm(direction))
        if norm < 1e-6:
            continue
        pos[:2] += direction / norm * joint_offset
        shifted[name] = pos.tolist()
    shifted[SURFACE_SHIFTED_MARKER] = list(shifted.get('Neck', [0.0, 0.0, 0.0]))
    return shifted


# 検出できなかった関節を親関節から鉛直に埋めるための
# (親関節名, 子関節名, z オフセット [m]、負が下)。親->子の順に並べる。
_CHAIN_FALLBACK_OFFSETS = (
    ('Neck', 'Nose', 0.12),         # 頭は首の上
    ('RShoulder', 'RElbow', -0.30),  # 上腕
    ('LShoulder', 'LElbow', -0.30),
    ('RElbow', 'RWrist', -0.25),     # 前腕
    ('LElbow', 'LWrist', -0.25),
    ('RShoulder', 'RHip', -0.50),   # 体幹の側面 (肩から腰)
    ('LShoulder', 'LHip', -0.50),
    ('RHip', 'RKnee', -0.40),        # 大腿
    ('LHip', 'LKnee', -0.40),
    ('RKnee', 'RAnkle', -0.40),      # 下腿
    ('LKnee', 'LAnkle', -0.40),
)


def _fill_missing_joints_straight_down(joint_positions):
    """欠けた関節を ``_CHAIN_FALLBACK_OFFSETS`` で親関節から補い、頭の中心
    ``HeadCenter`` を加え、前腕の手首端を掌の円柱の表面まで延ばしたコピーを返す。"""
    filled = dict(joint_positions)
    for parent_name, child_name, z_offset in _CHAIN_FALLBACK_OFFSETS:
        if parent_name in filled and child_name not in filled:
            parent_pos = np.asarray(filled[parent_name], dtype=np.float64)
            filled[child_name] = parent_pos + np.array([0.0, 0.0, z_offset])
    # 頭の中心は両耳の中点 (Nose は顔の表面にあり頭の円柱が前に出るため)。
    # 耳が欠けたら Nose で代用する。
    if 'REar' in filled and 'LEar' in filled:
        filled['HeadCenter'] = 0.5 * (
            np.asarray(filled['REar'], dtype=np.float64)
            + np.asarray(filled['LEar'], dtype=np.float64))
    elif 'Nose' in filled:
        filled['HeadCenter'] = filled['Nose']
    # 骨格の手首と掌の landmark は別の推定器由来なので、前腕の端を掌の円柱に
    # 接する位置へ置き直す (点が足りなければ Hand0 で代用)。
    for side in ('R', 'L'):
        wrist_name = '{}Wrist'.format(side)
        elbow_name = '{}Elbow'.format(side)
        palm_names = ['{}Hand{}'.format(side, idx)
                     for idx in HAND_PALM_LANDMARKS]
        available = [np.asarray(filled[name], dtype=np.float64)
                    for name in palm_names if name in filled]
        if len(available) >= PALM_OBSTACLE_MIN_POINTS:
            palm_center = np.mean(available, axis=0)
            if elbow_name in filled:
                elbow_pos = np.asarray(filled[elbow_name], dtype=np.float64)
                direction = palm_center - elbow_pos
                dist = np.linalg.norm(direction)
                if dist > 1e-6:
                    filled[wrist_name] = (
                        palm_center
                        - (direction / dist) * HAND_PALM_RADIUS)
                else:
                    filled[wrist_name] = palm_center
            else:
                filled[wrist_name] = palm_center
        elif '{}Hand0'.format(side) in filled:
            filled[wrist_name] = filled['{}Hand0'.format(side)]
    return filled

# 手の干渉回避用ジオメトリ (MediaPipe 形式の {R,L}Hand0..20): 掌は平たい円柱、各指は細い円柱。
HAND_PALM_LANDMARKS = (0, 5, 9, 13, 17)  # 手首 + 4 指の付け根 (MCP)
HAND_FINGER_LANDMARKS = (
    (1, 4),    # 親指: CMC -> 指先
    (5, 8),    # 人差し指: MCP -> 指先
    (9, 12),   # 中指: MCP -> 指先
    (13, 16),  # 薬指: MCP -> 指先
    (17, 20),  # 小指: MCP -> 指先
)
# 各指の名前 (--collision-pairs JSON で使う)。
HAND_FINGER_LABELS = ('thumb', 'index', 'middle', 'ring', 'pinky')
HAND_PALM_RADIUS = 0.05  # [m] 掌の円柱の半径
HAND_PALM_HEIGHT = 0.02  # [m] 掌の円柱の厚み (平たくする)
HAND_FINGER_RADIUS = 0.008  # [m] 指の円柱の半径 (細くする)

# 掌の円柱を置くのに必要な landmark 数 (palm_plane.MIN_PALM_POINTS と同じ)。
PALM_OBSTACLE_MIN_POINTS = 3

# 障害物の個数を固定にする (JAX の再コンパイル回避) ためのダミーの距離 [m]。
DUMMY_OBSTACLE_DISTANCE = 100.0  # [m]


def _turn_about_y(rot, turn_deg):
    """``rot`` の局所 +X/+Z を、+Y 軸まわりに ``turn_deg`` 度だけ回す
    (+Y はそのまま)。"""
    x_axis, y_axis, z_axis = rot[:, 0], rot[:, 1], rot[:, 2]
    phi = math.radians(turn_deg)
    turned_x = math.cos(phi) * x_axis + math.sin(phi) * z_axis
    turned_z = -math.sin(phi) * x_axis + math.cos(phi) * z_axis
    return np.column_stack([turned_x, y_axis, turned_z])


def _correct_grasp_frame(rot, arm):
    """左腕用に +Y/+Z を反転する (局所 +X まわり 180 度)。URDF で左の
    ``l_eef_grasp_link`` の +Y が掌->甲を向くため。"""
    if arm != 'l':
        return rot
    return np.column_stack([rot[:, 0], -rot[:, 1], -rot[:, 2]])


def palm_to_target_rots(palm, hand, robot_arm):
    """掌から手先 (``{arm}_eef_grasp_link``, +X=指方向, +Y=甲->掌) の目標姿勢の候補を
    ``turn_candidates_deg`` の順に返す。+Y は掌の法線の逆向き。"""
    return [palm_target_rot(palm, deg, robot_arm)
           for deg in turn_candidates_deg(hand, palm)]


def palm_target_rot(palm, turn_deg, robot_arm):
    """向き ``turn_deg`` [度] の目標姿勢を 1 つだけ返す。"""
    x_axis = np.asarray(palm['x_axis'], dtype=np.float64)
    normal = np.asarray(palm['y_axis'], dtype=np.float64)
    y_axis = -normal
    z_axis = np.cross(x_axis, y_axis)
    base_rot = np.column_stack([x_axis, y_axis, z_axis])
    return _correct_grasp_frame(_turn_about_y(base_rot, turn_deg), robot_arm)


def press_in_slide_direction(palm, target_rot):
    """押し込みで手先を押し出す向き: ロボットの指先方向 (手先の +Z) から
    掌の法線成分を除いた単位ベクトル。"""
    normal = np.asarray(palm['y_axis'], dtype=np.float64)
    finger = np.asarray(target_rot, dtype=np.float64)[:, 2]
    along = finger - normal * float(normal.dot(finger))
    norm = float(np.linalg.norm(along))
    return finger if norm < 1e-6 else along / norm


def press_in_final_position(palm, target_rot):
    """押し込みの最終目標の手先位置: 掌から法線方向に ``POST_PROCESS_TARGET_HOVER_OFFSET``、
    指先方向に ``PRESS_IN_ADVANCE``。"""
    position = np.asarray(palm['position'], dtype=np.float64)
    normal = np.asarray(palm['y_axis'], dtype=np.float64)
    return (position + normal * POST_PROCESS_TARGET_HOVER_OFFSET
            + press_in_slide_direction(palm, target_rot) * PRESS_IN_ADVANCE)


# 低い掌で滑らせる向きが縦に近いとき (滑らせる向きの上下成分が LOW_PALM_SLIDE_UP を超えて hover が掌の下に
# なり、かつ既定の形の hover の高さが H [m] 未満) だけ、縦の滑らせを <長さ> [m] に縮め、法線の浮きを <浮き> [m]
# にする。押し込みの最終目標 (掌が重なる位置) は変えない。低い掌では掌の 15 cm 下から指を上に
# 向けて差し上げる形になり、手先が届かない・押し込みで脚が追いつかないため。
# 条件に入っても先に既定の形で解き、押し込み後まで解けないときだけ低い掌の形で解き直す
# (初めから低い形にすると横並び移動が計画時間の上限に収まらないことがある)。
# 低い掌の形で解いた結果は post_process の 'low_palm_press' が True で、hover での解き直し
# (refine_post_process) もその形で解く。
# (H [m], <長さ> [m], <浮き> [m])。
LOW_PALM_PRESS = (0.95, 0.05, 0.10)
LOW_PALM_SLIDE_UP = 0.7
# 低い掌の形を使う区間 (low_palm_press_shape の中) か。ノードの解き直しは別スレッドのことがあるので
# スレッドごとに持つ。
_LOW_PALM_STATE = threading.local()


@contextlib.contextmanager
def low_palm_press_shape(active=True):
    """この中だけ (``active`` が真なら) 低い掌の形を使う。"""
    previous = getattr(_LOW_PALM_STATE, 'active', False)
    _LOW_PALM_STATE.active = bool(active)
    try:
        yield
    finally:
        _LOW_PALM_STATE.active = previous


def _low_palm_shape_applies(palm, target_rot, slide=None):
    """掌・向きが低い掌の形の条件 (縦の滑らせ・既定の形の hover の高さ < H) に入るか。"""
    if slide is None:
        slide = press_in_slide_direction(palm, target_rot)
    if float(slide[2]) <= LOW_PALM_SLIDE_UP:
        return False
    normal = np.asarray(palm['y_axis'], dtype=np.float64)
    final = press_in_final_position(palm, target_rot)
    hover_z = float(final[2] - slide[2] * (PRESS_IN_SLIDE + PRESS_IN_ADVANCE)
                    + normal[2] * PRESS_IN_LIFT)
    return hover_z < LOW_PALM_PRESS[0]


def low_palm_shape_differs(palm, target_rots):
    """低い掌の形での解き直しで形が変わる向きが ``target_rots`` に 1 つでもあるか。"""
    return any(_low_palm_shape_applies(palm, rot) for rot in target_rots)


def press_in_shape(palm, target_rot):
    """押し込みの形 ``(滑らせる向き, 長さ, 法線の浮き)``。既定は ``PRESS_IN_SLIDE``・``PRESS_IN_LIFT``、
    ``low_palm_press_shape`` の中で ``LOW_PALM_PRESS`` の低い掌のとき短い縦の滑らせ・大きい浮きにする。"""
    slide = press_in_slide_direction(palm, target_rot)
    length = PRESS_IN_SLIDE
    lift = PRESS_IN_LIFT
    use = getattr(_LOW_PALM_STATE, 'active', False)
    if use and _low_palm_shape_applies(palm, target_rot, slide):
        _, length, lift = LOW_PALM_PRESS
    return slide, length, lift


def press_in_target_position(palm, target_rot, u):
    """押し込み区間の手先目標位置 (``u``: 指先方向の進み、0 = hover、1 = 最終目標)。"""
    normal = np.asarray(palm['y_axis'], dtype=np.float64)
    final = press_in_final_position(palm, target_rot)
    slide, length, lift = press_in_shape(palm, target_rot)
    return (final - slide * (length + PRESS_IN_ADVANCE) * (1.0 - u)
            + normal * lift * (1.0 - u ** PRESS_IN_CURVE_EXPONENT))


def press_in_base_shift(palm, target_rot, u):
    """押し込み区間の進み ``u`` での台車の hover からの平行移動量 (z = 0)。"""
    slide, length, _ = press_in_shape(palm, target_rot)
    shift = (slide * (length + PRESS_IN_ADVANCE)
             * PRESS_IN_BASE_RATIO * u)
    shift[2] = 0.0
    return shift


def palm_target_position(palm, target_rot):
    """向き ``target_rot`` の hover 目標位置 (IK の目標位置) を返す。"""
    return press_in_target_position(palm, target_rot, 0.0)


def human_standing_xy(joint_positions):
    """人物の立ち位置 (x, y) を返す (腰の中点、無ければ Neck、無ければ None)."""
    hips = [joint_positions[name] for name in ('RHip', 'LHip')
           if name in joint_positions]
    if hips:
        xy = np.mean(np.asarray(hips, dtype=np.float64), axis=0)[:2]
    elif 'Neck' in joint_positions:
        xy = np.asarray(joint_positions['Neck'], dtype=np.float64)[:2]
    else:
        return None
    return xy


def human_translation_offset(joint_positions, front_distance=HUMAN_FRONT_DISTANCE):
    """立ち位置を ``(front_distance, 0)`` に移す平行移動量 (dx, dy) (求まらなければ (0, 0))。"""
    person_xy = human_standing_xy(joint_positions)
    if person_xy is None:
        return (0.0, 0.0)
    target_xy = np.array([front_distance, 0.0])
    offset = target_xy - person_xy
    return (float(offset[0]), float(offset[1]))


def translate_joint_positions(joint_positions, offset):
    """全関節位置を x/y だけ ``offset`` 平行移動したコピーを返す."""
    dx, dy = offset
    if dx == 0.0 and dy == 0.0:
        return joint_positions
    translated = {}
    for name, pos in joint_positions.items():
        pos = np.array(pos, dtype=np.float64)
        pos[0] += dx
        pos[1] += dy
        translated[name] = pos.tolist()
    return translated


def translate_palm(palm, offset):
    """掌の ``position`` を x/y だけ ``offset`` 平行移動したコピーを返す."""
    dx, dy = offset
    if dx == 0.0 and dy == 0.0:
        return palm
    translated = dict(palm)
    position = list(palm['position'])
    position[0] += dx
    position[1] += dy
    translated['position'] = position
    return translated


def transform_palm(palm, rot, pos):
    """掌を剛体変換 ``x -> rot @ x + pos`` で移したコピーを返す。"""
    rot = np.asarray(rot, dtype=np.float64)
    pos = np.asarray(pos, dtype=np.float64)
    transformed = dict(palm)
    transformed['position'] = (
        rot @ np.asarray(palm['position'], dtype=np.float64) + pos).tolist()
    for key in ('x_axis', 'y_axis', 'z_axis'):
        if palm.get(key) is not None:
            transformed[key] = (
                rot @ np.asarray(palm[key], dtype=np.float64)).tolist()
    if palm.get('rot') is not None:
        transformed['rot'] = (
            rot @ np.asarray(palm['rot'], dtype=np.float64)).tolist()
    return transformed


def human_facing_direction(joint_positions):
    """人物の正面方向 (xy 単位ベクトル) を右肩->左肩 (無ければ腰) と鉛直上向きの外積で返す。"""
    def get(name):
        v = joint_positions.get(name)
        return None if v is None else np.asarray(v, dtype=np.float64)

    for a, b in (('RShoulder', 'LShoulder'), ('RHip', 'LHip')):
        pa, pb = get(a), get(b)
        if pa is None or pb is None:
            continue
        right_to_left = pb - pa
        right_to_left[2] = 0.0
        if np.linalg.norm(right_to_left) < 1e-6:
            continue
        forward = np.cross(right_to_left, np.array([0.0, 0.0, 1.0]))
        return forward[:2] / np.linalg.norm(forward[:2])
    return None


def human_facing_yaw(joint_positions):
    """``human_facing_direction`` を world yaw [rad] に変換する。求まらなければ None。"""
    direction = human_facing_direction(joint_positions)
    if direction is None:
        return None
    return math.atan2(direction[1], direction[0])


def offered_hand_side_sign(human_hand, joint_positions, palm):
    """差し出した手が立ち位置から見て y のどちら側かを +1.0/-1.0 で返す (不明なら None)。"""
    if joint_positions is None:
        return None
    center_xy = human_standing_xy(joint_positions)
    if center_xy is None:
        return None
    wrist_name = '{}Wrist'.format(human_hand)
    if wrist_name in joint_positions:
        hand_xy = np.asarray(
            joint_positions[wrist_name], dtype=np.float64)[:2]
    elif palm is not None:
        hand_xy = np.asarray(palm['position'], dtype=np.float64)[:2]
    else:
        return None
    diff_y = float(hand_xy[1] - center_xy[1])
    if abs(diff_y) < 1e-6:
        return None
    return 1.0 if diff_y > 0.0 else -1.0


def restrict_base_y_range_to_hand_side(base_y_range, side_sign):
    """台車の y 範囲を ``side_sign`` の側 (人物は y=0) に制限する。None・空になる場合はそのまま。"""
    if side_sign is None:
        return base_y_range
    lo, hi = base_y_range
    if side_sign > 0.0:
        restricted_lo = max(lo, 0.0)
        return (restricted_lo, hi) if restricted_lo <= hi else base_y_range
    restricted_hi = min(hi, 0.0)
    return (lo, restricted_hi) if lo <= restricted_hi else base_y_range


# 台車の x を人の立ち位置 ± この幅 [m] に絞る窓。狭い順に試す (負は絞らない)。
DEFAULT_BASE_X_STANDING_MARGINS = (0.15, 0.3, -1.0)

# 候補の並べ替えで曲げ量コストに足す、台車の人の正面方向へのずれ [m] の重み。
DEFAULT_FRONT_OFFSET_WEIGHT = 30.0

# 同じく、台車の向きの人の正面方向からのずれ [rad] の重み。
DEFAULT_FACING_YAW_WEIGHT = 30.0


def restrict_base_x_range_to_human_standing(base_x_range, standing_x,
                                            margin):
    """台車の x 範囲を ``standing_x ± margin`` との積集合に絞る。None・負の margin・空集合ならそのまま。"""
    if standing_x is None or margin is None or margin < 0.0:
        return base_x_range
    lo, hi = base_x_range
    restricted_lo = max(lo, standing_x - margin)
    restricted_hi = min(hi, standing_x + margin)
    if restricted_lo > restricted_hi:
        return base_x_range
    return (restricted_lo, restricted_hi)


# 台車の yaw を人の正面方向 ± この角度 [deg] に絞る。
DEFAULT_BASE_YAW_FACING_MARGIN_DEG = 30.0


def restrict_base_yaw_range_to_human_facing(base_yaw_range, human_yaw,
                                            margin=math.radians(
                                                DEFAULT_BASE_YAW_FACING_MARGIN_DEG)):
    """台車の yaw 範囲を ``human_yaw ± margin`` [rad] で置き換える (``human_yaw`` が None ならそのまま)。"""
    if human_yaw is None:
        return base_yaw_range
    return (human_yaw - margin, human_yaw + margin)


def seed_arm_pose(robot, robot_arm):
    """バッチ IK の attempt 0 の種の姿勢をロボットに作る (台車は原点、使わない腕は
    肘を伸ばして体の横に下ろす)。"""
    robot.reset_pose()
    robot.newcoords(Coordinates())
    robot.base_link.newcoords(Coordinates())
    other_arm = 'l' if robot_arm == 'r' else 'r'
    getattr(robot, '{}_elbow_joint'.format(other_arm)).joint_angle(0.0)
    mirror = 1.0 if robot_arm == 'l' else -1.0
    getattr(robot, '{}_shoulder_p_joint'.format(robot_arm)).joint_angle(0.0)
    getattr(robot, '{}_shoulder_r_joint'.format(robot_arm)) \
        .joint_angle(0.8 * mirror)
    getattr(robot, '{}_shoulder_y_joint'.format(robot_arm)).joint_angle(0.0)
    getattr(robot, '{}_elbow_joint'.format(robot_arm)).joint_angle(-1.0)
    getattr(robot, '{}_wrist_y_joint'.format(robot_arm)).joint_angle(0.0)
    getattr(robot, '{}_wrist_p_joint'.format(robot_arm)).joint_angle(0.087)
    getattr(robot, '{}_wrist_r_joint'.format(robot_arm)).joint_angle(0.0)


# 差し出さない腕の姿勢の候補 (shoulder_p, elbow) [deg] を曲げの小さい順に。
# 腰が低いと指先が台車前方の箱に入るため、入らない最初の候補に差し替える。
OTHER_ARM_POSTURES_DEG = (
    (-14.0, 0.0),
    (-20.0, -30.0),
    (-30.0, -45.0),
    (-40.0, -60.0),
)
# 差し出さない手 (指先を含む) と台車の箱の間に最低限空ける距離 [m]。
OTHER_ARM_BASE_CLEARANCE = 0.02

# 干渉形状を差し替えた指ありモデルの雛形 (読み込んだときの姿勢のまま、姿勢を変えない)。
_HAND_MODEL_TEMPLATE = None
_HAND_MODEL_LOCK = threading.Lock()


def hand_model_template():
    """干渉形状を差し替えた指ありモデルの雛形を返す (プロセスで 1 回だけ読み込む)。
    姿勢を変えてはいけない。姿勢を変えるなら ``new_hand_model`` を使う。"""
    global _HAND_MODEL_TEMPLATE
    with _HAND_MODEL_LOCK:
        if _HAND_MODEL_TEMPLATE is None:
            from aero_demo.aero_urdf_setup import load_aero
            model = load_aero(use_hand=True)
            apply_collision_model(model)
            _HAND_MODEL_TEMPLATE = model
        return _HAND_MODEL_TEMPLATE


def new_hand_model():
    """干渉形状を差し替えた指ありモデルの新しいインスタンスを返す (雛形の複製。
    URDF を読み直すより速く、読み込んだときの姿勢・形状と同じ)。"""
    template = hand_model_template()
    with _HAND_MODEL_LOCK:
        return copy.deepcopy(template)


# side ('r'/'l') -> 指ありモデルの手・指の表面サンプル (hand_yaw_link 座標系)
_OTHER_HAND_POINTS_CACHE = {}


def other_hand_points(side):
    """指ありモデルの ``side`` 側の手と指の表面サンプルを
    ``{side}_hand_yaw_link`` 座標系で返す。"""
    cached = _OTHER_HAND_POINTS_CACHE.get(side)
    if cached is not None:
        return cached
    # 左右まとめて作る。
    model = new_hand_model()
    model.reset_pose()
    for s in ('r', 'l'):
        hand_yaw = getattr(model, '{}_hand_yaw_link'.format(s))
        points = []
        for link in model.link_list:
            if link.collision_mesh is None or \
                    not link.name.startswith(s + '_'):
                continue
            if 'feetech' not in link.name and link.name != s + '_hand_link':
                continue
            world = (link_surface_samples(link) @ link.worldrot().T
                     + link.worldpos())
            points.append((world - hand_yaw.worldpos()) @ hand_yaw.worldrot())
        _OTHER_HAND_POINTS_CACHE[s] = np.vstack(points)
    return _OTHER_HAND_POINTS_CACHE[side]


def other_hand_base_clearance(robot, robot_arm):
    """差し出さない手 (指先を含む) と台車の箱の最短距離 [m] を返す (入り込めば負)。"""
    side = 'l' if robot_arm == 'r' else 'r'
    hand_yaw = getattr(robot, '{}_hand_yaw_link'.format(side))
    world = (other_hand_points(side) @ hand_yaw.worldrot().T
             + hand_yaw.worldpos())
    boxes = [robot.wheel_base_link] + [
        link for link in getattr(robot, 'extra_collision_links', [])
        if link.parent_link is robot.wheel_base_link]
    clearance = float('inf')
    for box in boxes:
        prim = getattr(box, 'collision_primitive', None)
        if prim is None or prim.get('type') != 'box':
            continue
        rot = box.worldrot() @ np.asarray(prim['rotation'])
        center = box.worldpos() + box.worldrot() @ np.asarray(prim['center'])
        q = np.abs((world - center) @ rot) - np.asarray(prim['half_extents'])
        dist = (np.linalg.norm(np.maximum(q, 0.0), axis=1)
                + np.minimum(q.max(axis=1), 0.0))
        clearance = min(clearance, float(dist.min()))
    return clearance


def apply_other_arm_posture(robot, robot_arm, posture_index):
    """差し出さない腕を ``OTHER_ARM_POSTURES_DEG[posture_index]`` にする。"""
    side = 'l' if robot_arm == 'r' else 'r'
    shoulder_p, elbow = OTHER_ARM_POSTURES_DEG[posture_index]
    getattr(robot, '{}_shoulder_p_joint'.format(side)).joint_angle(
        math.radians(shoulder_p))
    getattr(robot, '{}_elbow_joint'.format(side)).joint_angle(
        math.radians(elbow))


def select_other_arm_posture(robot, robot_arm):
    """現在の姿勢で差し出さない手が台車の箱から ``OTHER_ARM_BASE_CLEARANCE`` 以上離れる
    最初の ``OTHER_ARM_POSTURES_DEG`` の添字を返す (無ければ None)。"""
    for index in range(len(OTHER_ARM_POSTURES_DEG)):
        apply_other_arm_posture(robot, robot_arm, index)
        if other_hand_base_clearance(robot, robot_arm) \
                >= OTHER_ARM_BASE_CLEARANCE:
            return index
    return None


def with_other_arm_posture(robot, angle_vector, robot_arm, posture_index):
    """``angle_vector`` の差し出さない腕だけを ``posture_index`` の姿勢にした関節角ベクトルを返す。"""
    robot.angle_vector(angle_vector)
    apply_other_arm_posture(robot, robot_arm, posture_index)
    return robot.angle_vector().copy()


def restrict_elbow_range(robot):
    """両肘の下限を ``ELBOW_MIN_ANGLE_DEG`` にする。"""
    min_angle = math.radians(ELBOW_MIN_ANGLE_DEG)
    for arm in ('r', 'l'):
        getattr(robot, '{}_elbow_joint'.format(arm)).min_angle = min_angle


def restrict_leg_range(robot):
    """ankle の上限と knee の下限 (腰が低くなる側) を全域幅の ``LEG_LOW_SIDE_MARGIN_RATIO``
    だけ狭める (``_urdf_range`` に元の可動域を覚えるので 2 回呼んでも重ならない)。"""
    for joint, low_side_is_max in ((robot.ankle_joint, True),
                                   (robot.knee_joint, False)):
        if not hasattr(joint, '_urdf_range'):
            joint._urdf_range = (joint.min_angle, joint.max_angle)
        lo, hi = joint._urdf_range
        margin = LEG_LOW_SIDE_MARGIN_RATIO * (hi - lo)
        if low_side_is_max:
            joint.max_angle = hi - margin
        else:
            joint.min_angle = lo + margin
        joint.joint_angle(min(max(joint.joint_angle(), joint.min_angle),
                              joint.max_angle))


def restrict_waist_range(robot):
    """``waist_p_joint`` の上限を ``WAIST_P_MAX_ANGLE_DEG`` まで狭める。"""
    _restrict_max_angle(robot.waist_p_joint, WAIST_P_MAX_ANGLE_DEG)


def restrict_neck_range(robot):
    """``neck_p_joint`` の上限を ``NECK_P_MAX_ANGLE_DEG`` まで狭める。"""
    _restrict_max_angle(robot.neck_p_joint, NECK_P_MAX_ANGLE_DEG)


def _restrict_max_angle(joint, max_angle_deg):
    """``joint`` の上限を ``max_angle_deg`` まで狭める (URDF より広げない)。"""
    if not hasattr(joint, '_urdf_range'):
        joint._urdf_range = (joint.min_angle, joint.max_angle)
    joint.max_angle = min(joint._urdf_range[1], math.radians(max_angle_deg))
    joint.joint_angle(min(max(joint.joint_angle(), joint.min_angle),
                          joint.max_angle))


def lock_fixed_joints(robot):
    """実機にモータが無い関節 (``{r,l}_hand_y_joint``) の可動域を 0 に潰す。
    手の取り付け位置も指ありモデルに合わせ、IK の手先を指先側へずらす。"""
    for name in robot._FIXED_JOINT_NAMES:
        joint = getattr(robot, name)
        joint.min_angle = 0.0
        joint.max_angle = 0.0
        joint.joint_angle(0.0)
    align_hand_mount_with_hand_model(robot)
    shift_grasp_point(robot)


# IK の手先を eef_grasp_link から局所 +X (指先側) にずらす量 [m]。
GRASP_POINT_OFFSET_X = 0.04


def _urdf_rpy_matrix(rpy):
    r, p, y = rpy
    return rpy_matrix(y, p, r)  # skrobot の rpy_matrix は (yaw, pitch, roll)


_HAND_MODEL_GRASP_CACHE = {}


def hand_model_grasp_in_hand_link(side):
    """IK の手先の親にする ``{side}_eef_grasp_link`` の ``{side}_hand_link`` から見た 4x4 の姿勢。

    指なしの ``aero_nohand.urdf`` の姿勢 (手首 = feetech_hand の flexible_wrist がある
    前提) を、指ありの URDF (aero_with_feetech_hand.urdf、手首の有無に合わせて作ったもの)
    との ``hand_link`` の z (手首の方向) の差だけ平行移動したもの。手首のある側は
    指なしの URDF と同じ、無い側は手首の長さだけ hand_link 寄りになる。指ありの URDF の
    横 (x, y) のずれと向きは使わない。"""
    from aero_demo.aero_urdf_setup import ensure_feetech_hand_urdf_cached
    from skrobot.data import aero_urdfpath
    T = _urdf_grasp_in_hand_link(aero_urdfpath(use_hand=False), side).copy()
    T[2, 3] = _urdf_grasp_in_hand_link(
        ensure_feetech_hand_urdf_cached(), side)[2, 3]
    return T


def _urdf_grasp_in_hand_link(path, side):
    """URDF ``path`` の ``{side}_eef_grasp_link`` の ``{side}_hand_link`` から見た 4x4 の姿勢
    (軽い XML の解析だけ、URDF の更新時刻ごとにキャッシュ)。"""
    import xml.etree.ElementTree as ET
    key = (path, os.path.getmtime(path), side)
    cached = _HAND_MODEL_GRASP_CACHE.get(key)
    if cached is not None:
        return cached
    joints = {j.find('child').get('link'): j
              for j in ET.parse(path).getroot().findall('joint')}
    T = np.eye(4)
    link = '{}_eef_grasp_link'.format(side)
    while link != '{}_hand_link'.format(side):
        joint = joints[link]
        origin = joint.find('origin')
        local = np.eye(4)
        if origin is not None:
            local[:3, :3] = _urdf_rpy_matrix(
                [float(v) for v in origin.get('rpy', '0 0 0').split()])
            local[:3, 3] = [float(v)
                            for v in origin.get('xyz', '0 0 0').split()]
        T = local @ T
        link = joint.find('parent').get('link')
    _HAND_MODEL_GRASP_CACHE[key] = T
    return T


def shift_grasp_point(robot):
    """``{r,l}arm_end_coords`` を、``hand_model_grasp_in_hand_link`` の姿勢から局所 +X に
    ``GRASP_POINT_OFFSET_X`` [m] の位置に置き直す (親のリンクは変えない)。

    指なしのロボット (``Aero(use_hand=False)``) でも指ありのロボットでも同じ手先になり、
    手首の無い側だけ手首の長さだけ hand_link 寄りになる。"""
    for side in ('r', 'l'):
        end_coords = getattr(robot, '{}arm_end_coords'.format(side), None)
        hand_link = getattr(robot, '{}_hand_link'.format(side), None)
        if end_coords is None or hand_link is None:
            continue
        parent = end_coords.parent
        # 親 (eef_grasp_link) の hand_link から見た姿勢 (このロボットの URDF の値)
        parent_in_hand = (np.linalg.inv(hand_link.worldcoords().T())
                          @ parent.worldcoords().T())
        # 位置だけ置き直し、向きは end_coords の元の向き (親から見た) のままにする。
        tip = (np.linalg.inv(parent_in_hand)
               @ hand_model_grasp_in_hand_link(side)
               @ np.array([GRASP_POINT_OFFSET_X, 0.0, 0.0, 1.0]))
        local = end_coords.copy_coords()
        local.translation = tip[:3]
        end_coords.newcoords(local)


# {r,l}_hand_y_joint の origin [m] (指ありの URDF の値)。
HAND_Y_JOINT_ORIGIN = (0.0, 0.0, -0.04)


def align_hand_mount_with_hand_model(robot):
    """``{r,l}_hand_y_joint`` の取り付け位置を ``HAND_Y_JOINT_ORIGIN`` に合わせる。"""
    for side in ('r', 'l'):
        joint = getattr(robot, '{}_hand_y_joint'.format(side), None)
        if joint is None:
            continue
        origin = np.asarray(HAND_Y_JOINT_ORIGIN, dtype=np.float64)
        if np.allclose(joint.default_coords.translation, origin):
            continue
        # default_coords を変えても子リンクは動かないので両方書き換える (子リンクは newcoords で)。
        joint.default_coords.translation = origin
        local = joint.child_link.copy_coords()
        local.translation = origin.copy()
        joint.child_link.newcoords(local)


def restrict_joint_range_margin(link_list, margin_ratio):
    """``link_list`` の各関節の可動域を上下とも全域幅の ``margin_ratio`` だけ一時的に狭め、元に戻す関数を返す。"""
    joints = []
    seen_ids = set()
    for link in link_list:
        joint = link.joint
        if joint is None or id(joint) in seen_ids:
            continue
        seen_ids.add(id(joint))
        joints.append(joint)

    originals = []
    for joint in joints:
        lo, hi = float(joint.min_angle), float(joint.max_angle)
        width = hi - lo
        if not np.isfinite(lo) or not np.isfinite(hi) or width <= 0:
            continue
        originals.append((joint, lo, hi))
        margin = width * margin_ratio
        joint.min_angle = lo + margin
        joint.max_angle = hi - margin

    def restore():
        for joint, lo, hi in originals:
            joint.min_angle = lo
            joint.max_angle = hi

    return restore


def _cylinder_between(p0, p1, radius):
    """``p0``-``p1`` を軸 (ローカル +Z) とする ``Cylinder`` を作る。"""
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    diff = p1 - p0
    height = float(np.linalg.norm(diff))
    if height < 1e-6:
        height = 1e-6
        z_axis = np.array([0.0, 0.0, 1.0])
    else:
        z_axis = diff / height
    seed = np.array([0.0, 0.0, 1.0]) if abs(z_axis[2]) < 0.9 \
        else np.array([1.0, 0.0, 0.0])
    x_axis = np.cross(seed, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    rot = np.column_stack([x_axis, y_axis, z_axis])
    return Cylinder(radius=radius, height=height,
                    pos=((p0 + p1) / 2.0).tolist(), rot=rot)


def _palm_obstacle(points):
    """掌 (``HAND_PALM_LANDMARKS`` の 5 点) を近似する平たい ``Cylinder`` (軸は掌面の法線) を作る。"""
    points = np.asarray(points, dtype=np.float64)
    center = points.mean(axis=0)
    wrist, index_mcp, pinky_mcp = points[0], points[1], points[-1]
    normal = np.cross(index_mcp - wrist, pinky_mcp - wrist)
    norm = np.linalg.norm(normal)
    z_axis = normal / norm if norm > 1e-6 else np.array([0.0, 0.0, 1.0])
    seed = np.array([0.0, 0.0, 1.0]) if abs(z_axis[2]) < 0.9 \
        else np.array([1.0, 0.0, 0.0])
    x_axis = np.cross(seed, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    rot = np.column_stack([x_axis, y_axis, z_axis])
    return Cylinder(radius=HAND_PALM_RADIUS, height=HAND_PALM_HEIGHT,
                    pos=center.tolist(), rot=rot)


def _palm_obstacle_partial(points):
    """一部の掌 landmark から SVD 平面フィットで掌の ``Cylinder`` を作る。点不足・ほぼ一直線なら None。"""
    points = np.asarray(points, dtype=np.float64)
    if len(points) < PALM_OBSTACLE_MIN_POINTS:
        return None
    center = points.mean(axis=0)
    centered = points - center
    _u, s, vt = np.linalg.svd(centered, full_matrices=False)
    if len(s) < 3 or s[0] < 1e-9 or (s[1] / s[0]) < 0.15:
        return None
    z_axis = vt[2]
    seed = np.array([0.0, 0.0, 1.0]) if abs(z_axis[2]) < 0.9 \
        else np.array([1.0, 0.0, 0.0])
    x_axis = np.cross(seed, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    rot = np.column_stack([x_axis, y_axis, z_axis])
    return Cylinder(radius=HAND_PALM_RADIUS, height=HAND_PALM_HEIGHT,
                    pos=center.tolist(), rot=rot)


def _dummy_cylinder(radius):
    """欠けた部位の代わりに遠くに置くダミー ``Cylinder``。"""
    return Cylinder(radius=radius, height=1e-3,
                    pos=[DUMMY_OBSTACLE_DISTANCE] * 3)


def human_foot_segments(joint_positions):
    """左右の足の円柱の ``(p0, p1, 半径)`` のリスト (``HUMAN_FOOT_SIDES`` の順、
    足首が無ければ None)。``joint_positions`` は ``_fill_missing_joints_straight_down``
    後のもの。実カメラの骨格では足首を表面から奥へずらした後の点から置く。
    足の向きは腰 (右腰 -> 左腰) の正面 (肩は体幹のひねりの分ずれるため)、
    腰が無ければ ``human_facing_direction``。"""
    forward = human_facing_direction(
        {name: joint_positions[name] for name in ('RHip', 'LHip')
         if name in joint_positions})
    if forward is None:
        forward = human_facing_direction(joint_positions)
    segments = []
    for side in HUMAN_FOOT_SIDES:
        ankle = joint_positions.get('{}Ankle'.format(side))
        if ankle is None:
            segments.append(None)
            continue
        ankle = np.asarray(ankle, dtype=np.float64)
        if forward is None:
            p0 = np.array([ankle[0], ankle[1], 0.0])
            p1 = np.array([ankle[0], ankle[1], 2.0 * FOOT_RADIUS])
            segments.append((p0, p1, FOOT_FALLBACK_RADIUS))
            continue
        # 右足は右 (上から見て時計回り)、左足は左へ開く。
        angle = math.radians(FOOT_TOE_OUT_DEG) * (-1.0 if side == 'R' else 1.0)
        c, s = math.cos(angle), math.sin(angle)
        direction = np.array([c * forward[0] - s * forward[1],
                              s * forward[0] + c * forward[1], 0.0])
        base = np.array([ankle[0], ankle[1], FOOT_RADIUS])
        segments.append((base - FOOT_HEEL_LENGTH * direction,
                         base + FOOT_TOE_LENGTH * direction, FOOT_RADIUS))
    return segments


def human_body_obstacles(joint_positions):
    """骨格の関節位置から全身 (差し出した手・足を含む) の障害物 ``Cylinder`` のリストを作る。
    個数・順序は常に一定 (``human_obstacle_names``) で、欠けた部位はダミーで埋める。"""
    return _human_body_obstacles(
        joint_positions, _cylinder_between, _palm_obstacle,
        _palm_obstacle_partial, _dummy_cylinder)


def _human_body_obstacles(joint_positions, cylinder_between, palm_obstacle,
                          palm_obstacle_partial, dummy_cylinder):
    """``human_body_obstacles`` の本体。円柱を作る関数を引数で受け取る
    (``human_body_obstacles_reused`` は同じ入力の円柱を使い回す関数を渡す)。"""
    joint_positions = _fill_missing_joints_straight_down(joint_positions)
    obstacles = []
    for name_a, name_b, default_radius in HUMAN_COLLISION_SEGMENTS:
        if name_a in joint_positions and name_b in joint_positions:
            radius = _torso_segment_radius(
                name_a, name_b, default_radius, joint_positions)
            obstacles.append(cylinder_between(
                joint_positions[name_a], joint_positions[name_b], radius))
        else:
            obstacles.append(dummy_cylinder(default_radius))
    for side in ('R', 'L'):
        palm_names = ['{}Hand{}'.format(side, idx)
                     for idx in HAND_PALM_LANDMARKS]
        available = [joint_positions[name] for name in palm_names
                    if name in joint_positions]
        if len(available) == len(palm_names):
            obstacles.append(palm_obstacle(available))
        else:
            partial = palm_obstacle_partial(available)
            obstacles.append(
                partial if partial is not None
                else dummy_cylinder(HAND_PALM_RADIUS))
        for base_idx, tip_idx in HAND_FINGER_LANDMARKS:
            base_name = '{}Hand{}'.format(side, base_idx)
            tip_name = '{}Hand{}'.format(side, tip_idx)
            if base_name in joint_positions and tip_name in joint_positions:
                obstacles.append(cylinder_between(
                    joint_positions[base_name], joint_positions[tip_name],
                    HAND_FINGER_RADIUS))
            else:
                obstacles.append(dummy_cylinder(HAND_FINGER_RADIUS))
    # 足は既存の添字を変えないよう末尾に置く。
    for segment in human_foot_segments(joint_positions):
        obstacles.append(dummy_cylinder(FOOT_RADIUS) if segment is None
                         else cylinder_between(*segment))
    return obstacles


# 人体の障害物の円柱を、同じ入力 (端点・点・半径の値のバイト列) なら作り直さず
# 使い回す (``human_body_obstacles_reused``)。横並び移動・寄せの検証
# (``TransitionChecker``) は差し出した腕だけ動かした骨格で何度も作り直すので、
# 胴・脚・頭・反対の腕は同じ円柱になる。使い回した円柱は読むだけで、動かさないこと。
_OBSTACLE_REUSE_CACHE = {}
_OBSTACLE_REUSE_MAX = 20000
_NONE = object()


def _value_key(x):
    a = np.asarray(x, dtype=np.float64)
    return a.shape, a.tobytes()


def _scalar_key(r):
    return type(r).__name__, float(r).hex()


def _obstacle_reused(key, make):
    value = _OBSTACLE_REUSE_CACHE.get(key)
    if value is None:
        value = make()
        if value is None:
            value = _NONE
        if len(_OBSTACLE_REUSE_CACHE) >= _OBSTACLE_REUSE_MAX:
            _OBSTACLE_REUSE_CACHE.clear()
        _OBSTACLE_REUSE_CACHE[key] = value
    return None if value is _NONE else value


def _cylinder_between_reused(p0, p1, radius):
    return _obstacle_reused(
        ('cyl', _value_key(p0), _value_key(p1), _scalar_key(radius)),
        lambda: _cylinder_between(p0, p1, radius))


def _palm_obstacle_reused(points):
    return _obstacle_reused(('palm', _value_key(points)),
                            lambda: _palm_obstacle(points))


def _palm_obstacle_partial_reused(points):
    return _obstacle_reused(('palm_partial', _value_key(points)),
                            lambda: _palm_obstacle_partial(points))


def _dummy_cylinder_reused(radius):
    return _obstacle_reused(('dummy', _scalar_key(radius)),
                            lambda: _dummy_cylinder(radius))


def human_body_obstacles_reused(joint_positions):
    """``human_body_obstacles`` と同じ値の円柱のリスト。円柱は同じ入力なら前に
    作ったものを使い回す (読むだけの呼び出し元向け)。"""
    return _human_body_obstacles(
        joint_positions, _cylinder_between_reused, _palm_obstacle_reused,
        _palm_obstacle_partial_reused, _dummy_cylinder_reused)


def offered_hand_obstacle_indices(hand):
    """差し出された手 (掌・指) と同じ側の前腕の障害物の添字の集合。"""
    forearm = '{0}Elbow-{0}Wrist'.format(hand)
    return {i for i, name in enumerate(human_obstacle_names())
            if name.startswith('{}_'.format(hand)) or name == forearm}


# 差し出された手・前腕とのペナルティを掛けるロボット側のリンク ({} は腕)。
OFFERED_HAND_PENALTY_LINKS = ('{}_hand_link', '{}_thumb_box_link',
                              '{}_hand_yaw_link', '{}_forearm_link')

# --- 人の前腕・手の甲とロボットの前腕 ---------------------------------------
# 押し込み区間と横並び移動で、ロボットの差し出す腕の肘・前腕・手首
# (FOREARM_CHECK_LINKS、手は人の掌に触れるので除く) を、人の差し出した前腕
# (肘 -> 手首) と手の甲 (``hand_back_segment``) から離す距離 [m]。押し込み区間
# は PRESS_IN_FOREARM_CLEARANCE。
FOREARM_CHECK_LINKS = ('{}_elbow_link', '{}_forearm_link', '{}_hand_yaw_link')
PRESS_IN_FOREARM_CLEARANCE = OFFERED_HAND_CLEARANCE
HUMAN_FOREARM_RADIUS = 0.04  # HUMAN_COLLISION_SEGMENTS の肘-手首と同じ
HUMAN_FINGER_LENGTH = 0.08
HUMAN_HAND_BACK_RADIUS = 0.02


def hand_back_segment(wrist, palm_pos, palm_rot):
    """人の手の甲側の円柱 (半径 ``HUMAN_HAND_BACK_RADIUS``) の軸の両端: 手首を
    掌の面に移した点から掌 + 指先 ``HUMAN_FINGER_LENGTH`` まで、掌の面から甲側
    へ半径分ずらす (掌の側の面が掌の面に接し、接触面を含まない)。
    ``palm_rot`` は列が指先・法線の回転行列。"""
    palm_pos = np.asarray(palm_pos, dtype=np.float64)
    palm_rot = np.asarray(palm_rot, dtype=np.float64)
    fingers, normal = palm_rot[:, 0], palm_rot[:, 1]
    wrist = np.asarray(wrist, dtype=np.float64)
    base = wrist - normal * float(np.dot(wrist - palm_pos, normal))
    tip = palm_pos + fingers * HUMAN_FINGER_LENGTH
    shift = -normal * HUMAN_HAND_BACK_RADIUS
    return base + shift, tip + shift


def forearm_obstacles(elbow, wrist, palm_pos, palm_rot):
    """人の前腕と手の甲側の ``Cylinder`` 2 つ (この順)。"""
    return [_cylinder_between(elbow, wrist, HUMAN_FOREARM_RADIUS),
            _cylinder_between(*hand_back_segment(wrist, palm_pos, palm_rot),
                              HUMAN_HAND_BACK_RADIUS)]


def forearm_obstacles_reused(elbow, wrist, palm_pos, palm_rot):
    """``forearm_obstacles`` と同じ値。円柱は同じ入力なら使い回す
    (``human_body_obstacles_reused``)。"""
    return [_cylinder_between_reused(elbow, wrist, HUMAN_FOREARM_RADIUS),
            _cylinder_between_reused(
                *hand_back_segment(wrist, palm_pos, palm_rot),
                HUMAN_HAND_BACK_RADIUS)]


def palm_rotation(palm):
    """掌 dict (``x_axis`` 指先・``y_axis`` 法線) の回転行列 (列が指先・
    法線・指先 x 法線)。"""
    x = np.asarray(palm['x_axis'], dtype=np.float64)
    x = x / np.linalg.norm(x)
    n = np.asarray(palm['y_axis'], dtype=np.float64)
    n = n - np.dot(n, x) * x
    n = n / np.linalg.norm(n)
    return np.column_stack([x, n, np.cross(x, n)])


def forearm_clearance_pairs(source, robot_arm):
    """人体との距離の組 ``source`` のリンクから、``FOREARM_CHECK_LINKS`` と
    ``forearm_obstacles`` (添字 0: 前腕、1: 手の甲) の組を作る。"""
    if source is None:
        return None
    names = {name.format(robot_arm) for name in FOREARM_CHECK_LINKS}
    links = []
    for pair in source:
        if (isinstance(pair[1], int) and pair[0].name in names
                and pair[0] not in links):
            links.append(pair[0])
    pairs = [(link, i) for link in links for i in (0, 1)]
    return (source.with_pairs(pairs) if isinstance(source, VerificationPairs)
            else pairs)


def human_clearance_thresholds(hand, clearance,
                               hand_clearance=OFFERED_HAND_CLEARANCE):
    """人体の障害物ごとに空ける距離 [m] の配列 (``human_obstacle_names`` の順)。
    差し出した手 ``hand`` の手まわりだけ ``hand_clearance`` (None なら見ない = -inf)。"""
    thresholds = np.full(len(human_obstacle_names()), float(clearance))
    if hand is not None:
        indices = sorted(offered_hand_obstacle_indices(hand))
        thresholds[indices] = (-np.inf if hand_clearance is None
                               else min(hand_clearance, clearance))
    return thresholds


def below_elbow(link, robot_arm):
    """``link`` が ``robot_arm`` の腕の肘から先 (肘・手・指を含む) か。"""
    elbow = '{}_elbow_joint'.format(robot_arm)
    while link is not None:
        joint = getattr(link, 'joint', None)
        if joint is not None and joint.name == elbow:
            return True
        link = getattr(link, 'parent_link', None)
    return False


def split_offered_hand_pairs(source, hand, robot_arm):
    """人体との距離の組 ``source`` を、ロボットの差し出す腕 ``robot_arm`` の肘から先
    (``below_elbow``) x 差し出した手まわり (``offered_hand_obstacle_indices``) の組と、
    それ以外の組に分けて ``(肘から先, それ以外)`` を返す。"""
    offered = offered_hand_obstacle_indices(hand)
    near, rest = [], []
    for pair in source:
        if (isinstance(pair[1], int) and pair[1] in offered
                and below_elbow(pair[0], robot_arm)):
            near.append(pair)
        else:
            rest.append(pair)
    if isinstance(source, VerificationPairs):
        return source.with_pairs(near), source.with_pairs(rest)
    return near, rest


# (id(source), hand, robot_arm) -> (source, 肘から先, それ以外)。分けた組は距離計算の
# 段取り (_pair_plan) を持つので、同じ組を何度も測る呼び出し元で使い回す。
_OFFERED_HAND_SPLIT_CACHE = {}


def offered_hand_clearance_groups(source, hand, robot_arm, clearance,
                                  hand_clearance=OFFERED_HAND_CLEARANCE,
                                  cache=False):
    """人体との距離の事後検証で測る ``[(組, 障害物ごとの閾値, 説明), ...]``。

    ロボットの差し出す腕 ``robot_arm`` の肘から先 x 差し出した手 ``hand`` の手まわり
    は ``hand_clearance`` (None なら見ない)、それ以外の組は手まわりも含めて
    ``clearance``。``robot_arm`` が None なら分けずに、手まわりを全リンク
    ``hand_clearance`` にする (``human_clearance_thresholds``)。``cache`` なら分けた組を
    ``source`` ごとに覚えて使い回す (``source`` を長く使う呼び出し元向け)。"""
    if source is None:
        return []
    if hand is None or robot_arm is None:
        return [(source, human_clearance_thresholds(
            hand, clearance, hand_clearance=hand_clearance), '')]
    key = (id(source), hand, robot_arm)
    cached = _OFFERED_HAND_SPLIT_CACHE.get(key) if cache else None
    if cached is None or cached[0] is not source:
        cached = (source,) + split_offered_hand_pairs(source, hand, robot_arm)
        if cache:
            _OFFERED_HAND_SPLIT_CACHE[key] = cached
    _, near, rest = cached
    n = len(human_obstacle_names())
    groups = [(rest, np.full(n, float(clearance)), '')]
    if hand_clearance is not None and len(near):
        groups.append((near, np.full(n, float(min(hand_clearance, clearance))),
                       'ロボットの肘から先'))
    return groups


def grouped_clearance_shortfall(robot, groups, obstacle_links):
    """``offered_hand_clearance_groups`` の組ごとに人体との距離を測り、閾値を引いた
    余裕が最小の ``(添字, 余裕, 距離, 説明)`` (無ければ ``(None, inf, inf, '')``)。"""
    best = (None, float('inf'), float('inf'), '')
    for pairs, thresholds, label in groups:
        clearances = human_obstacle_clearances(
            robot, pairs, obstacle_links,
            cull_distance=float(np.max(thresholds)))
        index, margin = clearance_shortfall(clearances, thresholds)
        if index is not None and margin < best[1]:
            best = (index, margin, clearances[index], label)
    return best


def clearance_shortfall(clearances, thresholds):
    """``human_obstacle_clearances`` の結果 ``{添字: 距離}`` で、距離から ``thresholds`` を
    引いた余裕が最小の ``(添字, 余裕)`` (無ければ ``(None, inf)``)。"""
    best = (None, float('inf'))
    for index, distance in clearances.items():
        margin = distance - thresholds[index]
        if margin < best[1]:
            best = (index, margin)
    return best


def offered_hand_penalty_obstacle(obstacle, margin):
    """バッチ IK の干渉ペナルティ (マージン ``margin`` は共通) で前腕との距離を
    ``OFFERED_HAND_CLEARANCE`` にするため、半径と長さを ``margin - OFFERED_HAND_CLEARANCE`` 細らせた
    円柱を返す。"""
    shrink = max(margin - OFFERED_HAND_CLEARANCE, 0.0)
    return Cylinder(radius=max(obstacle.radius - shrink, 1e-3),
                    height=max(obstacle.height - 2.0 * shrink, 1e-3),
                    pos=obstacle.worldpos().tolist(),
                    rot=obstacle.worldrot())


def human_obstacle_names():
    """``human_body_obstacles`` と同じ順序の名前のリスト。"""
    names = ['{}-{}'.format(name_a, name_b)
            for name_a, name_b, _ in HUMAN_COLLISION_SEGMENTS]
    for side in ('R', 'L'):
        names.append('{}_palm'.format(side))
        for label in HAND_FINGER_LABELS:
            names.append('{}_{}'.format(side, label))
    names += ['{}Foot'.format(side) for side in HUMAN_FOOT_SIDES]
    return names


def segment_points_distance(p0, p1, points):
    """線分 ``p0``-``p1`` と各点 ``points`` (N, 3) の最短距離 (N,)。"""
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    d = p1 - p0
    denom = float(np.dot(d, d))
    if denom < 1e-12:
        t = np.zeros(len(points))
    else:
        t = np.clip((points - p0) @ d / denom, 0.0, 1.0)
    closest = p0 + t[:, np.newaxis] * d
    return np.linalg.norm(points - closest, axis=1)


def human_capsules(joint_positions):
    """``human_body_obstacles`` と同じ順序のカプセル (p0, p1, 半径) のリストと名前のリストを返す。"""
    joint_positions = _fill_missing_joints_straight_down(joint_positions)
    caps = []
    names = []
    dummy = np.array([DUMMY_OBSTACLE_DISTANCE] * 3)
    for name_a, name_b, default_radius in HUMAN_COLLISION_SEGMENTS:
        if name_a in joint_positions and name_b in joint_positions:
            p0 = np.asarray(joint_positions[name_a], dtype=np.float64)
            p1 = np.asarray(joint_positions[name_b], dtype=np.float64)
            radius = _torso_segment_radius(
                name_a, name_b, default_radius, joint_positions)
        else:
            p0 = p1 = dummy
            radius = default_radius
        caps.append((p0, p1, radius))
        names.append('{}-{}'.format(name_a, name_b))
    for side in ('R', 'L'):
        palm_names = ['{}Hand{}'.format(side, idx)
                     for idx in HAND_PALM_LANDMARKS]
        available = [joint_positions[name] for name in palm_names
                    if name in joint_positions]
        if len(available) >= PALM_OBSTACLE_MIN_POINTS:
            center = np.mean(available, axis=0)
        else:
            center = dummy
        caps.append((center, center, HAND_PALM_RADIUS))
        names.append('{}_palm'.format(side))
        for (base_idx, tip_idx), label in zip(
                HAND_FINGER_LANDMARKS, HAND_FINGER_LABELS):
            base_name = '{}Hand{}'.format(side, base_idx)
            tip_name = '{}Hand{}'.format(side, tip_idx)
            if base_name in joint_positions and tip_name in joint_positions:
                p0 = np.asarray(joint_positions[base_name], dtype=np.float64)
                p1 = np.asarray(joint_positions[tip_name], dtype=np.float64)
            else:
                p0 = p1 = dummy
            caps.append((p0, p1, HAND_FINGER_RADIUS))
            names.append('{}_{}'.format(side, label))
    for side, segment in zip(HUMAN_FOOT_SIDES,
                             human_foot_segments(joint_positions)):
        caps.append((dummy, dummy, FOOT_RADIUS) if segment is None
                    else segment)
        names.append('{}Foot'.format(side))
    return caps, names


# 事後検証で許す自己干渉の貫通深さ [m] (人体との組は距離で見る)。
DEFAULT_COLLISION_VERIFY_TOLERANCE = 0.0  # [m]

# 円柱の表面サンプルの周方向・軸方向の点数。
CYLINDER_SAMPLES_N_THETA = 16
CYLINDER_SAMPLES_N_HEIGHT = 5


def cylinder_surface_samples(obstacle):
    """円柱の表面をワールド座標でサンプルし、``(points, center, radius)`` (包含球は足切り用) を返す。"""
    n_theta = CYLINDER_SAMPLES_N_THETA
    n_height = CYLINDER_SAMPLES_N_HEIGHT
    thetas = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    heights = np.linspace(-obstacle.height / 2.0, obstacle.height / 2.0,
                          n_height)
    ring = np.column_stack([obstacle.radius * np.cos(thetas),
                            obstacle.radius * np.sin(thetas),
                            np.zeros(n_theta)])
    side = (np.tile(ring, (n_height, 1))
            + np.repeat(np.column_stack(
                [np.zeros(n_height), np.zeros(n_height), heights]),
                n_theta, axis=0))
    caps = np.array([[0.0, 0.0, obstacle.height / 2.0],
                     [0.0, 0.0, -obstacle.height / 2.0]])
    local_pts = np.vstack([side, caps])
    center = obstacle.worldpos()
    radius = math.hypot(obstacle.radius, obstacle.height / 2.0)
    return local_pts @ obstacle.worldrot().T + center, center, radius


# id(link) -> link_collision_shape の結果。
_LINK_COLLISION_SHAPE_CACHE = {}


def link_collision_shape(link):
    """``link.collision_mesh`` (凸プリミティブ) をローカル座標の ``(bounds, normals, offsets, radius)``
    で返す (キャッシュ)。``normals @ p - offsets`` が全て 0 以下なら ``p`` は内部。
    ``bounds`` (AABB) と ``radius`` は足切り用。"""
    cached = _LINK_COLLISION_SHAPE_CACHE.get(id(link))
    if cached is not None:
        return cached
    mesh = link.collision_mesh
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces)
    normals = np.asarray(mesh.face_normals, dtype=np.float64)
    face_points = verts[faces[:, 0]]
    # 面の向きが保証されないので、法線を重心から外向きに揃える。
    outward = np.einsum(
        'ij,ij->i', normals, verts[faces].mean(axis=1) - verts.mean(axis=0))
    normals = normals * np.where(outward < 0.0, -1.0, 1.0)[:, np.newaxis]
    offsets = np.einsum('ij,ij->i', normals, face_points)
    radius = float(np.linalg.norm(verts, axis=1).max())
    shape = ((verts.min(axis=0), verts.max(axis=0)), normals, offsets, radius)
    _LINK_COLLISION_SHAPE_CACHE[id(link)] = shape
    return shape


def obstacle_into_link_depth(samples, link, shape):
    """円柱の表面サンプルがリンクの形状に入り込んだ深さ [m] (正 = 貫通) を返す。
    リンクの頂点だけでは面の途中の貫通を見逃すため円柱側からも見る。"""
    points, obstacle_center, obstacle_radius = samples
    (lo, hi), normals, offsets, link_radius = shape
    # ホットパスなので np.linalg.norm ではなく math.sqrt で足切りする。
    center_diff = obstacle_center - link.worldpos()
    center_dist = math.sqrt(
        center_diff[0] * center_diff[0] + center_diff[1] * center_diff[1]
        + center_diff[2] * center_diff[2])
    if center_dist > link_radius + obstacle_radius:
        return -float('inf')
    local_pts = (points - link.worldpos()) @ link.worldrot()
    bbox_depth = np.minimum(local_pts - lo, hi - local_pts).min(axis=1)
    inside_bbox = bbox_depth > 0.0
    if not inside_bbox.any():
        return float(bbox_depth.max())
    plane_dist = local_pts[inside_bbox] @ normals.T - offsets
    return float(-plane_dist.max(axis=1).min())


# id(link) -> link_surface_samples の結果。
_LINK_SURFACE_SAMPLES_CACHE = {}

# 自己干渉判定の表面サンプルの間隔 [m] と 1 リンクあたりの点数の上限。
SELF_COLLISION_SAMPLE_SPACING = 0.01
SELF_COLLISION_MAX_SAMPLES = 2000


def link_surface_samples(link):
    """``link.collision_mesh`` の表面をほぼ等間隔にサンプルした点 (ローカル座標、決定的) を返す。"""
    cached = _LINK_SURFACE_SAMPLES_CACHE.get(id(link))
    if cached is not None:
        return cached
    import trimesh
    mesh = link.collision_mesh
    spacing = max(SELF_COLLISION_SAMPLE_SPACING,
                  math.sqrt(2.0 * float(mesh.area)
                            / SELF_COLLISION_MAX_SAMPLES))
    verts, _ = trimesh.remesh.subdivide_to_size(
        np.asarray(mesh.vertices, dtype=np.float64),
        np.asarray(mesh.faces), max_edge=spacing)
    points = np.asarray(verts, dtype=np.float64)
    _LINK_SURFACE_SAMPLES_CACHE[id(link)] = points
    return points


def _obb_separated(link_a, link_b):
    """2 リンクの包む直方体 (OBB) 同士が分離軸判定で離れているか。"""
    (lo_a, hi_a) = link_collision_shape(link_a)[0]
    (lo_b, hi_b) = link_collision_shape(link_b)[0]
    rot_a, rot_b = link_a.worldrot(), link_b.worldrot()
    half_a, half_b = (hi_a - lo_a) / 2.0, (hi_b - lo_b) / 2.0
    center_a = link_a.worldpos() + rot_a @ ((hi_a + lo_a) / 2.0)
    center_b = link_b.worldpos() + rot_b @ ((hi_b + lo_b) / 2.0)
    # 分離軸の候補: 面の法線 6 本と辺同士の外積 9 本。
    cross = np.cross(rot_a.T[:, np.newaxis, :],
                     rot_b.T[np.newaxis, :, :]).reshape(9, 3)
    axes = np.vstack([rot_a.T, rot_b.T, cross])
    extent_a = np.abs(axes @ rot_a) @ half_a
    extent_b = np.abs(axes @ rot_b) @ half_b
    return bool(np.any(np.abs(axes @ (center_b - center_a))
                       > extent_a + extent_b + 1e-9))


def _obb_separated_batch(lo, hi, rots, positions, index_a, index_b):
    """``_obb_separated`` のバッチ版。``lo``/``hi``: (L, 3)、``rots``:
    (L, 3, 3)、``positions``: (L, 3)、``index_a``/``index_b``: (J,)。
    (J,) の bool を返す。"""
    rot_a, rot_b = rots[index_a], rots[index_b]
    half_a = (hi[index_a] - lo[index_a]) / 2.0
    half_b = (hi[index_b] - lo[index_b]) / 2.0
    center_a = positions[index_a] + np.einsum(
        'jmn,jn->jm', rot_a, (hi[index_a] + lo[index_a]) / 2.0)
    center_b = positions[index_b] + np.einsum(
        'jmn,jn->jm', rot_b, (hi[index_b] + lo[index_b]) / 2.0)
    axes_a = rot_a.transpose(0, 2, 1)
    axes_b = rot_b.transpose(0, 2, 1)
    cross = np.cross(axes_a[:, :, np.newaxis, :],
                     axes_b[:, np.newaxis, :, :]).reshape(-1, 9, 3)
    axes = np.concatenate([axes_a, axes_b, cross], axis=1)
    extent_a = np.einsum('jkm,jm->jk', np.abs(axes @ rot_a), half_a)
    extent_b = np.einsum('jkm,jm->jk', np.abs(axes @ rot_b), half_b)
    gap = np.abs(np.einsum('jkm,jm->jk', axes, center_b - center_a))
    return np.any(gap > extent_a + extent_b + 1e-9, axis=1)


# id(link) -> _link_sample_chunks の結果。
_LINK_SAMPLE_CHUNKS_CACHE = {}
SELF_COLLISION_CHUNK_SIZE = 128


def _link_sample_chunks(link):
    """表面サンプルを ``SELF_COLLISION_CHUNK_SIZE`` 点以下の塊に分け、``(塊の点のリスト, 中心 (C, 3), 半径 (C,))`` を返す。"""
    cached = _LINK_SAMPLE_CHUNKS_CACHE.get(id(link))
    if cached is not None:
        return cached
    chunks = []
    stack = [link_surface_samples(link)]
    while stack:
        pts = stack.pop()
        if len(pts) <= SELF_COLLISION_CHUNK_SIZE:
            chunks.append(pts)
            continue
        axis = int(np.argmax(pts.max(axis=0) - pts.min(axis=0)))
        order = np.argsort(pts[:, axis], kind='stable')
        half = len(pts) // 2
        stack += [pts[order[:half]], pts[order[half:]]]
    centers = np.array([(c.max(axis=0) + c.min(axis=0)) / 2.0
                        for c in chunks])
    radii = np.array([np.linalg.norm(c - center, axis=1).max()
                      for c, center in zip(chunks, centers)])
    cached = (chunks, centers, radii)
    _LINK_SAMPLE_CHUNKS_CACHE[id(link)] = cached
    return cached


def _link_samples_into_link_depth(src, dst):
    """``src`` の表面サンプルが ``dst`` の凸形状に入り込んだ最大の深さ [m] (無ければ 0)。"""
    (lo, hi), normals, offsets, _ = link_collision_shape(dst)
    chunks, centers, radii = _link_sample_chunks(src)
    # src のローカル座標 -> dst のローカル座標
    rot = dst.worldrot().T @ src.worldrot()
    trans = dst.worldrot().T @ (src.worldpos() - dst.worldpos())
    local_centers = centers @ rot.T + trans
    reach = np.all((local_centers + radii[:, np.newaxis] > lo)
                   & (local_centers - radii[:, np.newaxis] < hi), axis=1)
    depth = 0.0
    for i in np.nonzero(reach)[0]:
        local_pts = chunks[i] @ rot.T + trans
        inside_bbox = np.all((local_pts > lo) & (local_pts < hi), axis=1)
        if not inside_bbox.any():
            continue
        plane_dist = local_pts[inside_bbox] @ normals.T - offsets
        inside = plane_dist.max(axis=1) < 0.0
        if inside.any():
            depth = max(depth, float(-plane_dist[inside].max(axis=1).min()))
    return depth


def _penetration_depth(link_a, link_b):
    """両方向の表面サンプルによる貫通深さ (OBB 判定の後に使う)。"""
    return max(_link_samples_into_link_depth(link_a, link_b),
               _link_samples_into_link_depth(link_b, link_a))


def self_collision_depth(link_a, link_b):
    """ロボットの 2 リンクの貫通深さ [m] (無ければ 0)。両方向の表面サンプルの大きい方 (過小評価しうる)。"""
    if _obb_separated(link_a, link_b):
        return 0.0
    return _penetration_depth(link_a, link_b)


def collision_pair_name(pair):
    """組 ``(Link, Link)``/``(Link, int)`` を名前の組にする。"""
    link_a, other = pair
    if isinstance(other, (int, np.integer)):
        return (link_a.name, human_obstacle_names()[other])
    return (link_a.name, other.name)


def collision_pairs_min_distance(robot, collision_pairs, joint_positions,
                                 obstacle_links=None, obstacle_samples=None,
                                 return_pair=False):
    """``collision_pair_distances`` の最小値 [m] を返す (組が無ければ inf)。``return_pair`` なら ``(距離, 組)``。"""
    if not collision_pairs:
        return (float('inf'), None) if return_pair else float('inf')
    dists = collision_pair_distances(
        robot, collision_pairs, joint_positions,
        obstacle_links=obstacle_links, obstacle_samples=obstacle_samples)
    index = int(np.argmin(dists))
    if not return_pair:
        return dists[index]
    return dists[index], collision_pairs[index]


def collision_pair_distances(robot, collision_pairs, joint_positions,
                             obstacle_links=None, obstacle_samples=None):
    """現在の姿勢での ``collision_pairs`` の組ごとの距離 [m] のリストを返す
    (負は貫通、人体が無ければ人体との組は inf)。正の値は粗い近似。

    人体側は円柱に対し、リンクの頂点が入る深さと円柱の表面がリンクに入る深さの
    大きい方を採る。``obstacle_links``/``obstacle_samples`` は人体が同じままループで
    呼ぶときの事前計算。
    """
    if not collision_pairs:
        return []
    # 別モデルで判定するペア (VerificationPairs) なら姿勢を robot に合わせる。
    sync_from = getattr(collision_pairs, 'sync_from', None)
    if sync_from is not None:
        sync_from(robot)
    if obstacle_links is None:
        obstacle_links = human_body_obstacles(joint_positions) \
            if joint_positions else None
    plan = _pair_plan(collision_pairs)
    dists = np.empty(len(collision_pairs))
    world_vertices_by_link = {}
    samples_by_obstacle = {}

    def _world_vertices(link):
        if link not in world_vertices_by_link:
            local = np.asarray(link.collision_mesh.vertices, dtype=np.float64)
            world_vertices_by_link[link] = (
                local @ link.worldrot().T + link.worldpos())
        return world_vertices_by_link[link]

    def _samples(index):
        if obstacle_samples is not None:
            return obstacle_samples[index]
        if index not in samples_by_obstacle:
            samples_by_obstacle[index] = cylinder_surface_samples(
                obstacle_links[index])
        return samples_by_obstacle[index]

    # 包含球同士の隙間 (真の距離以下) を全組まとめて求め、正の組は厳密判定を
    # 省いてその値を使う。
    links = plan['links']
    positions = np.array([link.worldpos() for link in links])
    radii = plan['radii']

    self_k, self_a, self_b = plan['self_k'], plan['self_a'], plan['self_b']
    if len(self_k):
        diff = positions[self_b] - positions[self_a]
        margins = (np.sqrt(np.einsum('ij,ij->i', diff, diff))
                   - radii[self_a] - radii[self_b])
        dists[self_k] = margins
        rigid = _rigid_self_pairs(collision_pairs, plan)
        near = np.nonzero(~(margins > 0.0))[0]
        if len(near):
            # OBB の分離判定と、片方が箱 (頂点 8 個) の組の頂点間距離をまとめて計算。
            lo, hi, box_verts, padded_verts, n_verts = _pair_plan_boxes(plan)
            rots = np.array([link.worldrot() for link in links])
            near_a, near_b = self_a[near], self_b[near]
            separated = _obb_separated_batch(
                lo, hi, rots, positions, near_a, near_b)
            a_is_box = n_verts[near_a] == 8
            b_is_box = n_verts[near_b] == 8
            box_pair = a_is_box | b_is_box
            box_dist = np.full(len(near), np.nan)
            box_side = np.where(a_is_box, near_a, near_b)
            other_side = np.where(a_is_box, near_b, near_a)
            # 箱同士と、片方だけ箱 (相手は NaN で埋めた頂点) に分けて計算。
            for group, other_verts in ((a_is_box & b_is_box, box_verts),
                                       (a_is_box ^ b_is_box, padded_verts)):
                if not group.any():
                    continue
                box_dist[group] = _min_vertex_distances(
                    box_verts, other_verts, rots, positions,
                    box_side[group], other_side[group])
        for i, j in enumerate(near):
            link_a, link_b = links[self_a[j]], links[self_b[j]]
            key = (link_a, link_b)
            if rigid[j] and key in _RIGID_PAIR_DISTANCE_CACHE:
                dists[self_k[j]] = _RIGID_PAIR_DISTANCE_CACHE[key]
                continue
            # 貫通していれば -深さ、なければ頂点同士の最短距離 (過大な近似)。
            depth = 0.0 if separated[i] else _penetration_depth(
                link_a, link_b)
            if depth > 0.0:
                dist = -depth
            elif box_pair[i]:
                dist = float(box_dist[i])
            else:
                verts_a = _world_vertices(link_a)
                verts_b = _world_vertices(link_b)
                dist = float(np.linalg.norm(
                    verts_a[:, np.newaxis, :]
                    - verts_b[np.newaxis, :, :], axis=-1).min())
            if rigid[j]:
                _RIGID_PAIR_DISTANCE_CACHE[key] = dist
            dists[self_k[j]] = dist

    human_k, human_a, human_o = (plan['human_k'], plan['human_a'],
                                 plan['human_o'])
    if len(human_k):
        if obstacle_links is None:
            dists[human_k] = float('inf')
        else:
            if obstacle_samples is not None:
                centers = np.array([s[1] for s in obstacle_samples])
                obstacle_radii = np.array([s[2] for s in obstacle_samples])
            else:
                centers = np.array([o.worldpos() for o in obstacle_links])
                obstacle_radii = np.array([
                    math.hypot(o.radius, o.height / 2.0)
                    for o in obstacle_links])
            diff = centers[human_o] - positions[human_a]
            margins = (np.sqrt(np.einsum('ij,ij->i', diff, diff))
                       - radii[human_a] - obstacle_radii[human_o])
            dists[human_k] = margins
            for j in np.nonzero(~(margins > 0.0))[0]:
                link_a = links[human_a[j]]
                shape_a = link_collision_shape(link_a)
                obstacle = obstacle_links[human_o[j]]
                samples = _samples(human_o[j])
                verts_a = _world_vertices(link_a)
                local_pts = ((verts_a - obstacle.worldpos())
                            @ obstacle.worldrot())
                radial = np.sqrt(local_pts[:, 0] ** 2 + local_pts[:, 1] ** 2)
                axial = np.abs(local_pts[:, 2])
                depth = float(np.minimum(
                    obstacle.radius - radial,
                    obstacle.height / 2.0 - axial).max())
                depth = max(depth, obstacle_into_link_depth(
                    samples, link_a, shape_a))
                dists[human_k[j]] = -depth
    return dists.tolist()


# (Link, Link) -> 相対姿勢が変わらない自己干渉の組の距離。
_RIGID_PAIR_DISTANCE_CACHE = {}


def _pair_plan(collision_pairs):
    """距離計算をまとめて行うための添字の配列とリンクの包含球の半径の dict (``VerificationPairs`` ならキャッシュ)。"""
    plan = getattr(collision_pairs, '_plan', None)
    if plan is not None and plan['n'] == len(collision_pairs):
        return plan
    links = []
    index_of = {}

    def link_index(link):
        if link not in index_of:
            index_of[link] = len(links)
            links.append(link)
        return index_of[link]

    self_rows, human_rows = [], []
    for k, (link_a, other) in enumerate(collision_pairs):
        if isinstance(other, int):
            human_rows.append((k, link_index(link_a), other))
        else:
            self_rows.append((k, link_index(link_a), link_index(other)))

    def columns(rows):
        arr = np.array(rows, dtype=np.int64).reshape(-1, 3)
        return arr[:, 0], arr[:, 1], arr[:, 2]

    self_k, self_a, self_b = columns(self_rows)
    human_k, human_a, human_o = columns(human_rows)
    plan = dict(
        n=len(collision_pairs), links=links,
        radii=np.array([link_collision_shape(link)[3] for link in links]),
        self_k=self_k, self_a=self_a, self_b=self_b,
        human_k=human_k, human_a=human_a, human_o=human_o)
    if isinstance(collision_pairs, VerificationPairs):
        collision_pairs._plan = plan
    return plan


def _ragged_arange(starts, counts):
    """``np.concatenate([np.arange(s, s + c) for s, c in zip(starts, counts)])`` をループなしで作る。"""
    offsets = np.r_[0, np.cumsum(counts)[:-1]]
    return (np.repeat(starts - offsets, counts)
            + np.arange(int(np.sum(counts))))


def _human_pair_plan(plan):
    """``human_obstacle_clearances`` 用に ``plan`` へキャッシュする値 (人体と組むリンクの
    通し番号、詰め直した ``local_a``、表面サンプルの塊の配列と範囲。座標はリンクのローカル)。"""
    human_plan = plan.get('human_plan')
    if human_plan is not None:
        return human_plan
    link_ids, local_a = np.unique(plan['human_a'], return_inverse=True)
    spacing = np.zeros(len(plan['links']))
    chunk_centers, chunk_radii, chunk_points, chunk_count = [], [], [], []
    for i in link_ids:
        spacing[i] = _link_surface_sample_spacing(plan['links'][i])
        chunks, centers, radii = _link_sample_chunks(plan['links'][i])
        chunk_points += chunks
        chunk_centers.append(centers)
        chunk_radii.append(radii)
        chunk_count.append(len(chunks))
    chunk_count = np.array(chunk_count)
    chunk_point_count = np.array([len(c) for c in chunk_points])
    human_plan = dict(
        link_ids=link_ids, local_a=local_a.reshape(-1),
        obstacles=np.unique(plan['human_o']).tolist(), spacing=spacing,
        chunk_centers=np.vstack(chunk_centers),
        chunk_radii=np.concatenate(chunk_radii),
        points=np.vstack(chunk_points),
        chunk_count=chunk_count,
        chunk_start=np.r_[0, np.cumsum(chunk_count)[:-1]],
        chunk_point_count=chunk_point_count,
        chunk_point_start=np.r_[0, np.cumsum(chunk_point_count)[:-1]])
    plan['human_plan'] = human_plan
    return human_plan


def _min_vertex_distances(verts_a, verts_b, rots, positions, index_a,
                          index_b):
    """組ごとの頂点同士の最短距離 (J,) を返す。``verts_a``/``verts_b``: リンクごとのローカル頂点 (L, V, 3)、NaN は無視。"""
    rot_a, rot_b = rots[index_a], rots[index_b]
    world_a = (np.einsum('jvn,jmn->jvm', verts_a[index_a], rot_a)
               + positions[index_a][:, np.newaxis, :])
    local_a = np.einsum('jvm,jmn->jvn',
                        world_a - positions[index_b][:, np.newaxis, :], rot_b)
    local_b = verts_b[index_b]
    sq = (np.einsum('jan,jan->ja', local_a, local_a)[:, :, np.newaxis]
          + np.einsum('jbn,jbn->jb', local_b, local_b)[:, np.newaxis, :]
          - 2.0 * np.einsum('jan,jbn->jab', local_a, local_b))
    return np.sqrt(np.maximum(
        np.fmin.reduce(sq.reshape(len(sq), -1), axis=1), 0.0))


def _pair_plan_boxes(plan):
    """``plan`` のリンクごとの ``(lo, hi, 箱の頂点 (L, 8, 3), NaN で埋めた
    全頂点 (L, V, 3), 頂点数 (L,))`` (``plan`` にキャッシュ)。"""
    boxes = plan.get('boxes')
    if boxes is not None:
        return boxes
    links = plan['links']
    bounds = [link_collision_shape(link)[0] for link in links]
    verts = [np.asarray(link.collision_mesh.vertices, dtype=np.float64)
             for link in links]
    n_verts = np.array([len(v) for v in verts])
    padded = np.full((len(links), n_verts.max(), 3), np.nan)
    box_verts = np.full((len(links), 8, 3), np.nan)
    for i, v in enumerate(verts):
        padded[i, :len(v)] = v
        if len(v) == 8:
            box_verts[i] = v
    boxes = (np.array([b[0] for b in bounds]),
             np.array([b[1] for b in bounds]), box_verts, padded, n_verts)
    plan['boxes'] = boxes
    return boxes


def _rigid_self_pairs(collision_pairs, plan):
    """自己干渉の組ごとに相対姿勢が常に同じか (bool の配列)。別モデルで ``sync_from`` されない関節 (指) だけでつながる組が True。"""
    rigid = plan.get('rigid')
    if rigid is not None:
        return rigid
    rigid = np.zeros(len(plan['self_k']), dtype=bool)
    joint_map = getattr(collision_pairs, '_joint_map', None)
    if getattr(collision_pairs, 'model', None) is not None and joint_map:
        movable = {model_joint for model_joint, _ in joint_map}

        def rigid_root(link):
            # 動かされる関節の子リンクまで親をたどる。
            while True:
                if getattr(link, 'joint', None) in movable:
                    return link
                parent = getattr(link, 'parent_link', None)
                if parent is None:
                    return link
                link = parent

        roots = [rigid_root(link) for link in plan['links']]
        rigid = np.array([roots[a] is roots[b] for a, b in
                          zip(plan['self_a'], plan['self_b'])], dtype=bool)
    plan['rigid'] = rigid
    return rigid


def _link_surface_sample_spacing(link):
    """``link_surface_samples`` のサンプル間隔 [m]。"""
    return max(SELF_COLLISION_SAMPLE_SPACING,
               math.sqrt(2.0 * float(link.collision_mesh.area)
                         / SELF_COLLISION_MAX_SAMPLES))


def points_cylinder_distance(points, obstacle):
    """点群 (N, 3) と円柱の符号付き距離 [m] (N,) (負なら内部)。"""
    local = (points - obstacle.worldpos()) @ obstacle.worldrot()
    dr = np.sqrt(local[:, 0] ** 2 + local[:, 1] ** 2) - obstacle.radius
    da = np.abs(local[:, 2]) - obstacle.height / 2.0
    outside = np.sqrt(np.maximum(dr, 0.0) ** 2 + np.maximum(da, 0.0) ** 2)
    return np.where((dr > 0.0) | (da > 0.0), outside, np.maximum(dr, da))


def human_obstacle_clearances(robot, collision_pairs, obstacle_links,
                              cull_distance):
    """人体の障害物ごとのロボットとの最短距離 [m] を ``{添字: 距離}`` で返す。

    サンプル間隔分だけ安全側に見積もる。``cull_distance`` 以上離れた組は下界で
    済ませる。深い貫通は測れないので貫通判定は ``collision_pair_distances`` で行う。
    """
    sync_from = getattr(collision_pairs, 'sync_from', None)
    if sync_from is not None:
        sync_from(robot)
    plan = _pair_plan(collision_pairs)
    human_a, human_o = plan['human_a'], plan['human_o']
    if not len(human_a):
        return {}
    human_plan = _human_pair_plan(plan)
    links = plan['links']
    positions = np.array([links[i].worldpos()
                          for i in human_plan['link_ids']])
    centers = np.array([o.worldpos() for o in obstacle_links])
    obstacle_radii = np.array([math.hypot(o.radius, o.height / 2.0)
                               for o in obstacle_links])
    diff = centers[human_o] - positions[human_plan['local_a']]
    gaps = (np.sqrt(np.einsum('ij,ij->i', diff, diff))
            - plan['radii'][human_a] - obstacle_radii[human_o])
    near = np.nonzero(gaps < cull_distance)[0]
    if len(near):
        obstacle_rots = np.array([o.worldrot() for o in obstacle_links])
        obstacle_r = np.array([o.radius for o in obstacle_links])
        obstacle_half_h = np.array([o.height / 2.0 for o in obstacle_links])
        rots = np.array([links[i].worldrot() for i in human_plan['link_ids']])

        def cylinder_distances(local_points, a, o):
            # 点ごとに別の円柱での points_cylinder_distance。
            world = (np.einsum('nij,nj->ni', rots[a], local_points)
                     + positions[a])
            local = np.einsum('ni,nij->nj', world - centers[o],
                              obstacle_rots[o])
            dr = np.sqrt(local[:, 0] ** 2 + local[:, 1] ** 2) - obstacle_r[o]
            da = np.abs(local[:, 2]) - obstacle_half_h[o]
            outside = np.sqrt(np.maximum(dr, 0.0) ** 2
                              + np.maximum(da, 0.0) ** 2)
            return np.where((dr > 0.0) | (da > 0.0), outside,
                            np.maximum(dr, da))

        # 「組 x 塊」を一度に計算する。塊の点の距離は「中心の距離 ± 包む球の
        # 半径」に収まるので、下限が組の上限の最小を超える塊は省ける。
        a = human_plan['local_a'][near]
        o = human_o[near]
        n_chunks = human_plan['chunk_count'][a]
        pair_of_chunk = np.repeat(np.arange(len(near)), n_chunks)
        chunk = _ragged_arange(human_plan['chunk_start'][a], n_chunks)
        chunk_a, chunk_o = a[pair_of_chunk], o[pair_of_chunk]
        center_dist = cylinder_distances(
            human_plan['chunk_centers'][chunk], chunk_a, chunk_o)
        radii = human_plan['chunk_radii'][chunk]
        lower = center_dist - radii
        chunk_offsets = np.r_[0, np.cumsum(n_chunks)[:-1]]
        upper = np.minimum.reduceat(center_dist + radii, chunk_offsets)
        # 表面上のどの点もサンプル点から spacing / sqrt(3) 以内にある。
        margin = human_plan['spacing'][human_a[near]] / math.sqrt(3.0)
        # cull_distance 未満になり得ない塊も省く (組の値は塊の下限の最小)。
        keep = ((lower <= upper[pair_of_chunk])
                & (lower - margin[pair_of_chunk] < cull_distance))
        gaps[near] = np.minimum.reduceat(lower, chunk_offsets) - margin
        if keep.any():
            kept, kept_pair = chunk[keep], pair_of_chunk[keep]
            n_points = human_plan['chunk_point_count'][kept]
            pair_of_point = np.repeat(kept_pair, n_points)
            point = _ragged_arange(human_plan['chunk_point_start'][kept],
                                   n_points)
            dist = cylinder_distances(human_plan['points'][point],
                                      a[pair_of_point], o[pair_of_point])
            # 点は組の順に並んでいる。残った組は下限を実際の最小値で置き換える。
            point_offsets = np.r_[
                0, np.flatnonzero(np.diff(pair_of_point)) + 1]
            pairs = pair_of_point[point_offsets]
            gaps[near[pairs]] = (np.minimum.reduceat(dist, point_offsets)
                                 - margin[pairs])
    per_obstacle = np.full(len(obstacle_links), np.inf)
    np.minimum.at(per_obstacle, human_o, gaps)
    return {int(i): float(per_obstacle[i]) for i in human_plan['obstacles']}


_HAND_BOX_CACHE = {}

# apply_hand_box が足す親指の箱のリンク名 ({} は腕)。
HAND_THUMB_BOX_LINK = '{}_thumb_box_link'

# 手のリンク自身の箱とは別の箱にする部位 (リンク名に含まれる文字列, 箱のリンク名)。
HAND_SPLIT_BOXES = ((('thumb',), HAND_THUMB_BOX_LINK),)


def hand_box_primitives(robot):
    """指なしの ``robot`` の手のリンクの代わりに使う、指ありモデルの手と指を包む箱の一覧
    ``[(手のリンク, 名前, primitive dict), ...]`` を返す (``robot`` ごとにキャッシュ)。
    名前が None の箱は手のリンク自身の形状を置き換え、名前付き (親指) は干渉専用のリンクにする。"""
    cached = _HAND_BOX_CACHE.get(id(robot))
    if cached is not None:
        return cached
    # 読み込んだときの姿勢で測る (読むだけなので雛形をそのまま使う)。
    model = hand_model_template()
    movable = {joint.name for joint in robot.joint_list}

    def rigid_root(link):
        # 指なしのロボットにある関節 (= 動かす関節) の子リンクまでたどる。
        while True:
            joint = getattr(link, 'joint', None)
            if joint is not None and joint.name in movable:
                return link
            parent = getattr(link, 'parent_link', None)
            if parent is None:
                return link
            link = parent

    groups = {}
    for link in collision_link_list_for_arm(model):
        groups.setdefault(rigid_root(link), []).append(link)
    robot_links = {link.name: link
                   for link in collision_link_list_for_arm(robot)}

    def box_around(root, members):
        points = np.vstack([
            (np.asarray(m.collision_mesh.vertices) @ m.worldrot().T
             + m.worldpos() - root.worldpos()) @ root.worldrot()
            for m in members])
        lo, hi = points.min(axis=0), points.max(axis=0)
        # 手首側 (+z) は元の手の形状の端まで (手首と常に重なるのを防ぐ)。
        original = np.asarray(
            robot_links[root.name].collision_mesh.vertices)
        hi[2] = min(hi[2], original[:, 2].max())
        return dict(type='box', center=(lo + hi) / 2.0, rotation=np.eye(3),
                    half_extents=(hi - lo) / 2.0)

    boxes = []
    for root, members in groups.items():
        # 指がぶら下がっているリンクだけ。
        if root.name not in robot_links or all(
                m.name in robot_links for m in members):
            continue
        # 横に張り出す親指は別の箱にする。
        side = root.name.split('_')[0]
        parent = robot_links[root.name]
        rest = list(members)
        split = []
        for part, link_name in HAND_SPLIT_BOXES:
            group = [m for m in rest if any(k in m.name for k in part)]
            if group:
                rest = [m for m in rest if m not in group]
                split.append((parent, link_name.format(side),
                              box_around(root, group)))
        boxes.append((parent, None, box_around(root, rest)))
        boxes.extend(split)
    _HAND_BOX_CACHE[id(robot)] = boxes
    return boxes


def apply_hand_box(robot):
    """指なしの ``robot`` の手を ``hand_box_primitives`` の箱で表す (親指は ``extra_collision_links`` に追加)。
    skrobot が干渉形状をキャッシュするので、IK を解く前に 1 回だけ呼ぶこと。"""
    import trimesh
    extra_links = list(getattr(robot, 'extra_collision_links', []))
    for parent, name, prim in hand_box_primitives(robot):
        transform = np.eye(4)
        transform[:3, 3] = prim['center']
        mesh = trimesh.creation.box(
            extents=2.0 * np.asarray(prim['half_extents']),
            transform=transform)
        if name is None:
            link = parent
        else:
            link = Link(name=name)
            link.newcoords(parent.copy_worldcoords())
            parent.assoc(link)
            link.add_parent_link(parent)
            extra_links.append(link)
        link.collision_mesh = mesh
        link.collision_primitive = prim
    robot.extra_collision_links = extra_links


# 干渉を見ない手首のリンク (feetech_hand の flexible_wrist の受動関節とアダプタ)。
# 手の箱・事後検証・差し出さない手の点のいずれにも入れない。
WRIST_COLLISION_IGNORED_LINKS = frozenset(
    '{}_wrist_{}_link'.format(s, k)
    for s in ('r', 'l') for k in ('adapter', 'base', 'bottom', 'top'))


def apply_collision_model(robot):
    """``robot`` の各リンクの ``collision_mesh`` をプリミティブ近似形状に差し替え、
    干渉モデルにだけあるリンクを ``robot.extra_collision_links`` に足す。"""
    collision_urdf_path = build_collision_model_urdf(robot.urdf_path)

    collision_robot = RobotModel()
    collision_robot.load_urdf_file(
        str(collision_urdf_path), include_mimic_joints=False)
    collision_links_by_name = {
        link.name: link for link in collision_robot.link_list}

    n_replaced = 0
    for link in robot.link_list:
        collision_link = collision_links_by_name.get(link.name)
        mesh = (getattr(collision_link, 'collision_mesh', None)
               if collision_link is not None else None)
        if mesh is not None:
            link.collision_mesh = mesh
            # 軌道最適化が同じ形状を使えるようプリミティブのパラメータも渡す。
            link.collision_primitive = getattr(
                collision_link, 'collision_primitive', None)
            n_replaced += 1

    # 手首 (feetech_hand の flexible_wrist) のリンクは干渉を見ない。
    n_ignored = 0
    for link in robot.link_list:
        if link.name in WRIST_COLLISION_IGNORED_LINKS:
            link.collision_mesh = None
            link.collision_primitive = None
            n_ignored += 1

    # 干渉モデルにだけあるリンクは、親リンクに assoc した干渉専用のリンクにする (parent_link も設定)。
    robot_links_by_name = {link.name: link for link in robot.link_list}
    extra_links = [link for link in getattr(robot, 'extra_collision_links',
                                            [])]
    extra_names = {link.name for link in extra_links}
    for collision_link in collision_robot.link_list:
        mesh = getattr(collision_link, 'collision_mesh', None)
        if (collision_link.name in robot_links_by_name
                or collision_link.name in extra_names or mesh is None):
            continue
        src_parent = collision_link.parent_link
        parent = (robot_links_by_name.get(src_parent.name)
                  if src_parent is not None else None)
        if parent is None:
            raise ValueError(
                '{} のリンク {!r} の親リンクがロボットに見つかりません。'
                .format(collision_urdf_path, collision_link.name))
        relative = src_parent.copy_worldcoords().inverse_transformation() \
            .transform(collision_link.copy_worldcoords())
        link = Link(name=collision_link.name)
        link.newcoords(parent.copy_worldcoords().transform(relative))
        parent.assoc(link)
        link.add_parent_link(parent)
        link.collision_mesh = mesh
        link.collision_primitive = getattr(
            collision_link, 'collision_primitive', None)
        extra_links.append(link)
        extra_names.add(link.name)
    robot.extra_collision_links = extra_links

    print('[collision-model] {} 個のリンクの干渉ジオメトリを ({}) から '
          '差し替えました{}{}。'.format(
              n_replaced, collision_urdf_path,
              ' (干渉専用のリンク {} を追加)'.format(
                  ', '.join(link.name for link in extra_links))
              if extra_links else '',
              '、手首の {} 個のリンクは干渉を見ません'.format(n_ignored)
              if n_ignored else ''))


def collision_link_list_for_arm(robot):
    """干渉ジオメトリを持つ全身のリンクの一覧を返す。干渉専用のリンクは親リンクの
    直後に並べる (``ignore_adjacent`` で親子の組を除くため)。"""
    extras_by_parent = {}
    for link in getattr(robot, 'extra_collision_links', []):
        extras_by_parent.setdefault(link.parent_link, []).append(link)
    links = []
    for link in robot.link_list:
        if getattr(link, 'collision_mesh', None) is not None:
            links.append(link)
        links.extend(extras_by_parent.get(link, []))
    return links


def load_collision_pairs(path, robot):
    """``--collision-pairs`` の JSON (``[[名前A, 名前B], ...]``) を ``(Link, Link)``/
    ``(Link, 人体の障害物の添字)`` のリストにする。名前 A は常にロボットのリンク名。"""
    with open(path) as f:
        pair_names = json.load(f)
    links_by_name = {link.name: link for link in
                     list(robot.link_list)
                     + list(getattr(robot, 'extra_collision_links', []))}
    obstacle_index_by_name = {
        name: idx for idx, name in enumerate(human_obstacle_names())}
    pairs = []
    for name_a, name_b in pair_names:
        if name_a not in links_by_name:
            raise ValueError(
                '{} (--collision-pairs) に含まれるリンク名 {!r} が ロボット'
                'に見つかりません。'.format(path, name_a))
        link_a = links_by_name[name_a]
        if name_b in links_by_name:
            pairs.append((link_a, links_by_name[name_b]))
        elif name_b in obstacle_index_by_name:
            pairs.append((link_a, obstacle_index_by_name[name_b]))
        else:
            raise ValueError(
                '{} (--collision-pairs) に含まれる名前 {!r} が、ロボットの '
                'リンク名にも human_obstacle_names() の人体セグメント名にも '
                '一致しません。'.format(path, name_b))
    return pairs


# 自己干渉の事後検証から除く、関節のつながりが近い組の段数。
SELF_COLLISION_IGNORE_LINK_DISTANCE = 3

# 段数では除けないが、実機では当たらないので除く組 ({} は腕)。
SELF_COLLISION_IGNORE_PAIRS = (
    ('{}_forearm_link', '{}_feetech_thumb0_link'),
)


def _collision_parent(link, collision_links):
    parent = link.parent_link
    while parent is not None and parent not in collision_links:
        parent = parent.parent_link
    return parent


def self_collision_ignored(robot, collision_link_list):
    """自己干渉の事後検証から除く組 (``frozenset`` の集合): つながりが ``SELF_COLLISION_IGNORE_LINK_DISTANCE`` 段以内、
    既定の姿勢で既に貫通、``SELF_COLLISION_IGNORE_PAIRS``。``robot`` の姿勢は戻す。"""
    collision_links = set(collision_link_list)
    ignore_names = {frozenset((a.format(side), b.format(side)))
                    for a, b in SELF_COLLISION_IGNORE_PAIRS
                    for side in ('r', 'l')}
    parent_of = {link: _collision_parent(link, collision_links)
                 for link in collision_link_list}

    def ancestors(link):
        chain = [link]
        while parent_of.get(chain[-1]) is not None:
            chain.append(parent_of[chain[-1]])
        return chain

    ancestor_depth = {link: {a: i for i, a in enumerate(ancestors(link))}
                      for link in collision_link_list}
    ignored = set()
    for link_a, link_b in itertools.combinations(collision_link_list, 2):
        depth_a, depth_b = ancestor_depth[link_a], ancestor_depth[link_b]
        common = [depth_a[a] + depth_b[a] for a in depth_a if a in depth_b]
        if ((common
             and min(common) <= SELF_COLLISION_IGNORE_LINK_DISTANCE)
                or frozenset((link_a.name, link_b.name)) in ignore_names):
            ignored.add(frozenset((link_a, link_b)))

    saved_av = robot.angle_vector().copy()
    saved_coords = robot.copy_worldcoords()
    try:
        try:
            robot.reset_pose()
        except NotImplementedError:
            robot.init_pose()
        for link_a, link_b in itertools.combinations(collision_link_list, 2):
            key = frozenset((link_a, link_b))
            if key not in ignored and self_collision_depth(
                    link_a, link_b) > DEFAULT_COLLISION_VERIFY_TOLERANCE:
                ignored.add(key)
    finally:
        robot.angle_vector(saved_av)
        robot.newcoords(saved_coords)
    return ignored


def build_collision_verification_pairs(robot):
    """事後検証用の総当たりのペア (``load_collision_pairs`` と同じ形式): ``self_collision_ignored`` を除いた
    自己干渉の全組と、全リンク x 全人体セグメント。"""
    collision_link_list = collision_link_list_for_arm(robot)
    ignored = self_collision_ignored(robot, collision_link_list)
    pairs = [(link_a, link_b) for link_a, link_b in
             itertools.combinations(collision_link_list, 2)
             if frozenset((link_a, link_b)) not in ignored]
    for link in collision_link_list:
        for obstacle_index in range(len(human_obstacle_names())):
            pairs.append((link, obstacle_index))
    return pairs


class VerificationPairs(list):
    """事後検証のペアのリストに判定用のモデルを添えたもの。``model`` が None でなければペアのリンクは
    ``model`` のもので、判定前に ``sync_from`` で姿勢を IK のロボットに合わせる。"""

    def __init__(self, pairs, model=None):
        super().__init__(pairs)
        self.model = model
        self._joint_map = None
        # 人体から離れている量を別のモデルで測る組 (human_clearance_pairs)。
        self.clearance_pairs = None

    def with_pairs(self, pairs):
        """同じ ``model`` で、ペアだけを差し替えたものを返す。"""
        result = VerificationPairs(pairs, self.model)
        result._joint_map = self._joint_map
        return result

    def sync_from(self, robot):
        if self.model is None or self.model is robot:
            return
        if self._joint_map is None:
            by_name = {joint.name: joint for joint in robot.joint_list}
            self._joint_map = [(joint, by_name[joint.name])
                               for joint in self.model.joint_list
                               if joint.name in by_name]
        for model_joint, robot_joint in self._joint_map:
            model_joint.joint_angle(robot_joint.joint_angle())
        # 台車は robot と base_link のどちらでも与えられるので、base_link のワールド座標に合わせる。
        self.model.newcoords(robot.base_link.copy_worldcoords())


def self_collision_pairs(verification_pairs):
    """``verification_pairs`` のうち自己干渉の組だけ (None ならそのまま)。"""
    if verification_pairs is None:
        return None
    pairs = [pair for pair in verification_pairs
             if not isinstance(pair[1], int)]
    if isinstance(verification_pairs, VerificationPairs):
        return verification_pairs.with_pairs(pairs)
    return pairs


def human_clearance_pairs(verification_pairs):
    """人体との距離を測る組 (``build_verification_pairs_for_model`` のものなら指ありモデルの組)。"""
    return getattr(verification_pairs, 'clearance_pairs', None) \
        or verification_pairs


def build_verification_pairs_for_model(robot):
    """事後検証する ``VerificationPairs`` を作る: 自己干渉を ``robot`` で、人体との距離を
    指ありモデルで測る。"""
    pairs = VerificationPairs(build_collision_verification_pairs(robot))
    model = new_hand_model()
    hand = VerificationPairs(build_collision_verification_pairs(model), model)
    pairs.clearance_pairs = hand.with_pairs(
        [pair for pair in hand if isinstance(pair[1], int)])
    return pairs


def attach_camera_optical_coords(robot, pos=None, rot=None):
    """``robot.head_link`` に実機カメラの光軸を +Z とする座標 ``robot.camera_optical_coords`` を取り付けて返す。
    ``pos``/``rot`` は head_link から見た位置 [m]・回転行列 (省略時は ``HEAD_TO_CAMERA_LINK_*``)。
    """
    if pos is None:
        pos = HEAD_TO_CAMERA_LINK_POS
    if rot is None:
        qx, qy, qz, qw = HEAD_TO_CAMERA_LINK_QUAT_XYZW
        rot = quaternion2matrix([qw, qx, qy, qz], normalize=True).dot(
            CAMERA_LINK_TO_OPTICAL_ROT)
    coords = getattr(robot, 'camera_optical_coords', None)
    if coords is None:
        coords = CascadedCoords(parent=robot.head_link,
                                name='camera_optical_coords')
        robot.camera_optical_coords = coords
    coords.newcoords(Coordinates(pos=list(pos), rot=np.asarray(rot)))
    return coords


def camera_optical_coords(robot):
    """``robot.camera_optical_coords`` を返す (無ければ既定値で取り付ける)。"""
    coords = getattr(robot, 'camera_optical_coords', None)
    if coords is None:
        coords = attach_camera_optical_coords(robot)
    return coords


def gaze_coords(robot, ratio):
    """カメラ光軸と同じ向きで、原点をカメラから ``head_link`` の方へ ``ratio`` (0〜1) だけ
    寄せた視線の基準座標 (``ratio`` 0 はカメラそのもの、1 は顔 = ``head_link`` の高さ)。

    カメラは ``head_link`` の約 19 cm 上にあり、光軸を手へ向けると顔の向きは手より下を
    向く。原点を下げて手へ向けると、顔が手を向く代わりに掌がカメラ画像の下へ寄る。"""
    camera = camera_optical_coords(robot)
    if ratio <= 0.0:
        return camera
    name = 'gaze_coords_{:.2f}'.format(ratio)
    coords = getattr(robot, name, None)
    if coords is None:
        coords = CascadedCoords(parent=robot.head_link, name=name)
        setattr(robot, name, coords)
    pos = np.array(camera.translation, dtype=np.float64)
    pos[2] *= 1.0 - ratio
    coords.newcoords(Coordinates(pos=pos.tolist(), rot=camera.rotation))
    return coords


def gaze_link_list(robot):
    """視線 IK で動かす首のリンク (首ロールを除く)。首ロールを ``NECK_ROLL_FIXED_ANGLE`` にしてから返す。"""
    robot.neck_r_joint.joint_angle(NECK_ROLL_FIXED_ANGLE)
    return [link for link in robot.head.link_list
            if link.joint is not robot.neck_r_joint]


def _gaze_target(gaze_coords, position):
    """``gaze_coords`` の +Z を ``position`` へ向ける視線 IK の目標座標。
    rotation_mask='xy' はひねりが大きいと収束しないので現在の向きからの最小回転にする。"""
    return Coordinates(
        pos=list(position), rot=gaze_coords.worldrot()).align_axis_to_direction(
            np.asarray(position) - gaze_coords.worldpos())


def _gaze_error(gaze_coords, position):
    """``gaze_coords`` の +Z と ``position`` への方向のなす角 [rad]。"""
    direction = np.asarray(position) - gaze_coords.worldpos()
    direction = direction / np.linalg.norm(direction)
    return float(math.acos(np.clip(
        np.dot(gaze_coords.worldrot()[:, 2], direction), -1.0, 1.0)))


LEG_JOINT_NAMES = ('ankle_joint', 'ankle_joint_mimic', 'knee_joint',
                   'knee_joint_mimic')


def sync_leg_mimics(robot):
    """脚の平行リンクのミミック関節を主関節 (足首・膝) に合わせ直す。脚を含む IK は
    ミミックを食い違わせることがあり、主関節だけを送る実機では手先がずれるため。"""
    for name in ('ankle_joint', 'knee_joint'):
        joint = getattr(robot, name, None)
        if joint is not None:
            joint.joint_angle(float(joint.joint_angle()))


# 人ごと・計画ごとにロボットを warmup の後の状態へ戻し、リンクの座標を角度から作り直す
# (``restore_robot_state``)。


def refresh_link_coords(robot):
    """関節の角度はそのままに、各関節の子リンクの局所座標を角度 0 の形 (``default_coords``) から 1 回の回転
    (直動は 1 回の平行移動) で作り直す。

    skrobot は関節を前の角度との差で回すので、角度が同じでもリンクの座標の下位ビット (5e-8 程度) が
    それまでの角度の通り道で変わる。作り直すと FK が関節の角度と根の座標だけで決まる。"""
    from skrobot.model.joint import LinearJoint, RotationalJoint
    for link in robot.link_list:
        joint = getattr(link, 'joint', None)
        if not isinstance(joint, (RotationalJoint, LinearJoint)):
            continue
        child = joint.child_link
        child.newcoords(joint.default_coords.copy_coords())
        angle = joint.joint_angle()
        if angle:
            if isinstance(joint, RotationalJoint):
                child.rotate(angle, joint.axis, skip_normalization=True)
            else:
                child.translate(angle * joint.axis)


def robot_state(robot):
    """``restore_robot_state`` で戻すロボットの状態 (根の座標と、全関節の角度をそのままの値で)。"""
    from skrobot.model.joint import LinearJoint, RotationalJoint
    angles = [(link.joint, link.joint.joint_angle()) for link in robot.link_list
              if isinstance(getattr(link, 'joint', None), (RotationalJoint, LinearJoint))]
    return robot.copy_worldcoords(), angles


def restore_robot_state(robot, state):
    """``robot_state`` の状態に戻し、リンクの座標を角度から作り直す。人ごとの計算の始めに呼び、
    結果が前に処理した人 (角度の引き継ぎ・リンクの座標の丸めの履歴) によらないようにする。
    ``state`` が None なら何もしない。"""
    if state is None:
        return
    coords, angles = state
    robot.newcoords(coords.copy_worldcoords())
    # 値は保存したそのもの (可動域の切り詰め・ミミックのフックを通さない。リンクの座標は下で作り直す)。
    for joint, angle in angles:
        joint._joint_angle = angle
    refresh_link_coords(robot)


def settle_legs(robot, target_coords, move_target, whole_body, stop, thre,
                rthre):
    """脚を含む IK の直後に、ミミックを主関節に合わせ、脚を固定して腕・腰だけで
    ``target_coords`` へ解き直す。解けなければ False。"""
    sync_leg_mimics(robot)
    upper = [link for link in whole_body.link_list
             if link.joint.name not in LEG_JOINT_NAMES]
    return robot.inverse_kinematics(
        target_coords, move_target=move_target, link_list=upper,
        stop=stop, thre=thre, rthre=rthre, revert_if_fail=True) is not False


# _reaim_gaze の最大繰り返し回数。
POST_PROCESS_GAZE_REAIM_ROUNDS = 3


def _reaim_gaze(robot, gaze_coords, position, stop, rthre,
                rounds=POST_PROCESS_GAZE_REAIM_ROUNDS):
    """腕・首の同時 IK の後、首だけで視線を ``position`` へ向け直す (同時 IK の視線目標は
    解く前の頭の位置で固定されるため)。最大 ``rounds`` 回繰り返し、悪化したら戻す。
    """
    link_list = gaze_link_list(robot)
    head_joints = [link.joint for link in link_list]
    for _ in range(rounds):
        error = _gaze_error(gaze_coords, position)
        if error < rthre:
            return
        before = [joint.joint_angle() for joint in head_joints]
        robot.inverse_kinematics(
            _gaze_target(gaze_coords, position), move_target=gaze_coords,
            link_list=link_list, position_mask=False,
            rotation_mask='xy', stop=stop, rthre=rthre,
            revert_if_fail=False)
        if _gaze_error(gaze_coords, position) >= error:
            for joint, angle in zip(head_joints, before):
                joint.joint_angle(angle)
            return


def _body_link_list(whole_body, fix_legs):
    """IK で動かすリンク。``fix_legs`` なら脚 (足首・膝) を除く。"""
    if not fix_legs:
        return whole_body.link_list
    return [link for link in whole_body.link_list
            if link.joint.name not in LEG_JOINT_NAMES]


def _hover_head_angles(robot, position, stop, rthre):
    """いまの姿勢のまま、首だけで hover の視線の基準 (``GAZE_HOVER_RATIO``) を ``position`` へ
    向けたときの首の関節角 (``{関節名: 角度}``)。``robot`` の首は元に戻す。"""
    head_joints = [link.joint for link in robot.head.link_list]
    final = [joint.joint_angle() for joint in head_joints]
    _reaim_gaze(robot, gaze_coords(robot, GAZE_HOVER_RATIO), position, stop,
                rthre)
    angles = {joint.name: float(joint.joint_angle()) for joint in head_joints}
    for joint, angle in zip(head_joints, final):
        joint.joint_angle(angle)
    return angles


def solve_post_process(robot, robot_arm, palm, target_rot,
                       stop=DEFAULT_POST_PROCESS_IK_STOP,
                       thre=DEFAULT_POST_PROCESS_IK_THRE,
                       rthre=DEFAULT_POST_PROCESS_IK_RTHRE,
                       gaze_ik_stop=DEFAULT_POST_PROCESS_GAZE_IK_STOP,
                       gaze_ik_rthre=DEFAULT_POST_PROCESS_GAZE_IK_RTHRE,
                       gaze=True, arm_only_fallback=True, fix_legs=False):
    """後処理判定: 台車を動かさずに、腕で掌から ``POST_PROCESS_TARGET_HOVER_OFFSET`` の位置へ
    ``target_rot`` で押し付けるのと、カメラの光軸を掌へ向ける (``gaze=False`` なら省く) のを同時に解く。

    同時に解けなければ ``arm_only_fallback`` で腕だけ押し込み、首だけで掌へ向け直して視線のずれが
    ``POST_PROCESS_ARM_ONLY_GAZE_TOLERANCE`` 未満なら採用する (``arm_only`` が True)。

    ``robot`` の現在の姿勢を初期値に書き換える (失敗時は元に戻る)。両方収束したら結果 dict、
    そうでなければ None を返す。
    """
    start_time = time.time()
    initial_angle_vector = robot.angle_vector().copy()
    position = np.asarray(palm['position'], dtype=np.float64)
    target_pos = press_in_final_position(palm, target_rot)
    target_coords = Coordinates(pos=target_pos.tolist(), rot=target_rot)

    whole_body = getattr(robot, '{}arm_whole_body'.format(robot_arm))
    body_links = _body_link_list(whole_body, fix_legs)
    move_target = getattr(robot, '{}arm_end_coords'.format(robot_arm))
    head_move_target = gaze_coords(robot, GAZE_FINAL_RATIO)
    head_target = _gaze_target(head_move_target, position)

    def solve_arm_only():
        return robot.inverse_kinematics(
            target_coords, move_target=move_target,
            link_list=body_links,
            stop=stop, thre=thre, rthre=rthre, revert_if_fail=True)

    arm_only = False
    try:
        if gaze:
            # タスクごとのマスクは normalize_mask 済みのリストで渡す (そう
            # しないと 1 つのマスク指定と誤解釈される)。
            result = robot.inverse_kinematics(
                target_coords=[target_coords, head_target],
                move_target=[move_target, head_move_target],
                link_list=[body_links, gaze_link_list(robot)],
                position_mask=[normalize_mask(True), normalize_mask(False)],
                rotation_mask=[normalize_mask(True), normalize_mask('xy')],
                stop=max(stop, gaze_ik_stop),
                thre=[thre, thre], rthre=[rthre, gaze_ik_rthre],
                revert_if_fail=True)
            if result is False and arm_only_fallback:
                result = solve_arm_only()
                arm_only = result is not False
        else:
            result = solve_arm_only()
    except Exception as e:
        print('  [post-process] 押し付け/視線 IK で例外が発生したため '
              '棄却します: {}'.format(e))
        robot.angle_vector(initial_angle_vector)
        return None
    if result is False:
        return None
    if not settle_legs(robot, target_coords, move_target, whole_body, stop,
                       thre, rthre):
        robot.angle_vector(initial_angle_vector)
        sync_leg_mimics(robot)
        return None
    if gaze:
        _reaim_gaze(robot, head_move_target, position,
                    gaze_ik_stop, gaze_ik_rthre)
        if arm_only and (_gaze_error(head_move_target, position)
                         >= POST_PROCESS_ARM_ONLY_GAZE_TOLERANCE):
            robot.angle_vector(initial_angle_vector)
            return None

    hover_head = None
    if gaze:
        hover_head = _hover_head_angles(robot, position, gaze_ik_stop,
                                        gaze_ik_rthre)

    yaw, _, _ = matrix2ypr(robot.base_link.worldrot())
    return dict(
        hover_head=hover_head,
        target_position=[float(v) for v in target_pos],
        target_rot=[[float(v) for v in row] for row in target_rot],
        hand_position=[float(v) for v in move_target.worldpos()],
        hand_rot=[[float(v) for v in row] for row in move_target.worldrot()],
        base_position=[float(v) for v in robot.base_link.worldpos()],
        base_yaw=float(yaw),
        joint_names=[j.name for j in robot.joint_list],
        joint_angle_vector=[float(v) for v in robot.angle_vector()],
        arm_only=arm_only,
        compute_time=time.time() - start_time,
    )


def _pin_leg_floor(robot, limits):
    """脚の可動域を、いまの角度から腰が高くなる側へ動けないよう狭める (``limits`` は ``_leg_limits`` の元の可動域)。"""
    (ankle_min, _), (_, knee_max) = limits
    robot.ankle_joint.min_angle = max(
        ankle_min, float(robot.ankle_joint.joint_angle())
        - LEG_RISE_PIN_TOLERANCE)
    robot.knee_joint.max_angle = min(
        knee_max, float(robot.knee_joint.joint_angle())
        + LEG_RISE_PIN_TOLERANCE)


def _leg_limits(robot):
    return ((robot.ankle_joint.min_angle, robot.ankle_joint.max_angle),
            (robot.knee_joint.min_angle, robot.knee_joint.max_angle))


def _restore_leg_limits(robot, limits):
    (robot.ankle_joint.min_angle, robot.ankle_joint.max_angle), \
        (robot.knee_joint.min_angle, robot.knee_joint.max_angle) = limits


def _narrow_leg_limits(robot, limits, leg_range):
    """脚の可動域を、いまの角度から両側に ``leg_range`` [rad] までに狭める (``limits`` は ``_leg_limits`` の元の可動域)。"""
    (ankle_min, ankle_max), (knee_min, knee_max) = limits
    ankle = float(robot.ankle_joint.joint_angle())
    knee = float(robot.knee_joint.joint_angle())
    robot.ankle_joint.min_angle = max(ankle_min, ankle - leg_range)
    robot.ankle_joint.max_angle = min(ankle_max, ankle + leg_range)
    robot.knee_joint.min_angle = max(knee_min, knee - leg_range)
    robot.knee_joint.max_angle = min(knee_max, knee + leg_range)


def solve_press_in(robot, robot_arm, palm, target_rot, leg_rise=None,
                   **kwargs):
    """``_solve_press_in`` を ``leg_rise`` (None なら ``PRESS_IN_LEG_RISE``) の
    方針で解く。脚の角度を ``posture_goal`` で決めるとき (``fix_legs`` と一緒) は、腰を上げない側の制限は
    使わない (計画の押し込み後の脚へ動かすため)。"""
    global LAST_PRESS_IN_PARTIAL, LAST_PRESS_IN_FAILURE
    if leg_rise is None:
        leg_rise = PRESS_IN_LEG_RISE
    if (kwargs.get('posture_goal') is not None
            and kwargs.get('fix_legs')):
        return _solve_press_in(robot, robot_arm, palm, target_rot,
                               limit_legs=False, **kwargs)
    start_time = time.time()
    post = _solve_press_in(robot, robot_arm, palm, target_rot,
                           limit_legs=True, **kwargs)
    if post is None and leg_rise == 'fallback':
        first =(LAST_PRESS_IN_PARTIAL, LAST_PRESS_IN_FAILURE)
        post = _solve_press_in(robot, robot_arm, palm, target_rot,
                               limit_legs=False, **kwargs)
        # 途中までの経路は、最終目標に近い方を残す。
        if post is None and first[0] is not None and (
                LAST_PRESS_IN_PARTIAL is None
                or first[0]['remaining'] < LAST_PRESS_IN_PARTIAL['remaining']):
            LAST_PRESS_IN_PARTIAL, LAST_PRESS_IN_FAILURE = first
        if post is not None:
            post['leg_rise_fallback'] = True
    if post is not None:
        post['compute_time'] = time.time() - start_time
    return post


def _solve_press_in(robot, robot_arm, palm, target_rot,
                    stop=DEFAULT_POST_PROCESS_IK_STOP,
                    thre=DEFAULT_POST_PROCESS_IK_THRE,
                    rthre=DEFAULT_POST_PROCESS_IK_RTHRE,
                    gaze_ik_stop=DEFAULT_POST_PROCESS_GAZE_IK_STOP,
                    gaze_ik_rthre=DEFAULT_POST_PROCESS_GAZE_IK_RTHRE,
                    gaze=True, arm_only_fallback=True,
                    n_points=PRESS_IN_PATH_POINTS, limit_legs=False,
                    fix_legs=False, leg_range=None, skip_unreachable=False,
                    posture_goal=None):
    """hover 姿勢の ``robot`` から押し込みの曲線 (``press_in_target_position``) を ``n_points`` 等分した
    手先目標を、途中は腕だけの IK、最終目標は ``solve_post_process`` で順に解く。

    台車は各点で ``press_in_base_shift`` だけ平行移動し、途中の点の首は最終姿勢の角度にする。
    ``solve_post_process`` の結果に、途中の点の関節角のリスト ``press_in_path`` (``robot.joint_list`` 順、
    最終姿勢を含まない) と台車 ``[x, y, yaw]`` のリスト ``press_in_base_path`` を足して返す。
    解けなければ ``robot`` を元に戻して None。

    ``limit_legs``: 各点の IK の前に脚を直前の姿勢から腰が高くなる側へ動けないよう狭める。
    ``fix_legs``: 脚を IK で動かさない。``leg_range`` [rad]: 足首・膝を今の角度から両側にこの幅まで。
    ``skip_unreachable``: 先頭の点が可動域で届かないとき、届く点から始める (最終目標より手前のみ)。
    ``posture_goal`` (``fix_legs`` のときだけ): 押し込み後の姿勢 ``{関節名: 角度}`` (計画の押し込み後)。押し込み
    後はこの姿勢を初期値に脚を固定して解く。途中の点は、直前の点の解から hover → 押し込み後 (``PRESS_IN_PATH_FINAL_FIRST``
    なら先に解いた押し込み後) の補間の進みだけ寄せた姿勢を初期値に、脚を固定して解けなければ脚も動かして解く。
    手先目標は ``PRESS_IN_PATH_BLEND_FROM_HOVER`` なら hover の手先から押し込みの曲線へ寄せる。
    """
    if not fix_legs:
        posture_goal = None
    leg_limits = _leg_limits(robot)
    # 狭める順は、幅 → 腰を上げない側。腰を上げない側の基準 (pin_base) は、幅で狭めた後の可動域 (両側とも
    # ±leg_range を上限にする。元の可動域を基準にすると、腰が上がる側は 1 点ごとに LEG_RISE_PIN_TOLERANCE
    # まで動け ±leg_range が効かない)。押し込みの計画 (leg_range なし) は元の可動域。
    # 終わったら元の可動域に戻す。
    pin_base = leg_limits
    if leg_range is not None:
        _narrow_leg_limits(robot, leg_limits, leg_range)
        pin_base = _leg_limits(robot)
    if limit_legs:
        _pin_leg_floor(robot, pin_base)
    try:
        return _solve_press_in_path(
            robot, robot_arm, palm, target_rot, stop, thre, rthre,
            gaze_ik_stop, gaze_ik_rthre, gaze, arm_only_fallback, n_points,
            pin_base if limit_legs else None, fix_legs, skip_unreachable,
            posture_goal)
    finally:
        _restore_leg_limits(robot, leg_limits)


# 直前の _solve_press_in_path が失敗した点: ``point`` は失敗した点
# (1 から、``n_points`` は最終目標)、``stage`` は 'ik'・'settle'・'final'。
# 成功したら None。
LAST_PRESS_IN_FAILURE = None

# 直前の _solve_press_in_path が失敗したとき、途中まで解けた経路: dict(
# path (関節角のリスト、hover の次の点から)、base_path ([x, y, yaw] のリスト)、
# hand_position (最後に解けた点の手先位置)、reached (進めた割合 0〜1)、
# remaining (最終目標までの手先の距離 [m]))。成功したら None。
LAST_PRESS_IN_PARTIAL = None

# 押し込みが最後まで解けないとき、途中まで進んで人に押し込んでもらう姿勢
# (行けるところまで) を採る、最終目標までの手先の距離の上限 [m]
# (pick_verified_candidate の partial_press_max_remaining の既定)。
PARTIAL_PRESS_MAX_REMAINING = 0.08

# ``posture_goal`` で解く押し込み (hover での解き直し) で、押し込み後の姿勢を先に解き、途中の点を hover と
# その姿勢の間の補間 (直前の点の解から寄せる) を初期値に、脚を補間の角度に固定して解くか (解けなければ脚も
# 動かす)。途中の点の脚を IK に任せると、最初の点で脚・腰が大きく動き、押し込み後で posture_goal の脚へ
# 戻る (11/30 試行1 で腰・膝が往復した)。押し込み後が解けなければ従来の順に解く。
PRESS_IN_PATH_FINAL_FIRST = True
# ``posture_goal`` で解く押し込みの途中の点の手先目標を、hover の手先から始め、進み u とともに検出し直した掌の
# 押し込みの曲線へ寄せるか (hover の手先とのずれを (1 - u) 倍で足し、向きも hover の向きから寄せる)。
# 検出し直した掌の曲線の先頭は hover から数 cm 離れ、前へ傾かないと届かず押し込み後で戻る。
PRESS_IN_PATH_BLEND_FROM_HOVER = True
# PRESS_IN_PATH_FINAL_FIRST で解く途中の点で、直前の点からの関節の変化 (首を除く最大) がこれ [度] を超えたら、
# 別の初期値からも解いて変化の最も小さい解を採る (11/27 16:24 の試行で腰が 1 点だけ別の曲げ方へ移り、押し込み後で
# 戻った)。
PRESS_IN_PATH_MAX_STEP_DEG = 8.0


def _blend_rotation(rot_a, rot_b, fraction):
    """回転行列 ``rot_a`` から ``rot_b`` へ ``fraction`` だけ寄せた回転 (重み付き和の最も近い回転)。"""
    mixed = ((1.0 - fraction) * np.asarray(rot_a, dtype=np.float64)
             + fraction * np.asarray(rot_b, dtype=np.float64))
    u, _, vt = np.linalg.svd(mixed)
    rot = u @ vt
    if np.linalg.det(rot) < 0.0:
        u[:, -1] *= -1.0
        rot = u @ vt
    return rot

# 押し込みが解けなかった段 (``_solve_press_in_path`` の最後の失敗) と、候補選び (``pick_verified_candidate``)
# で押し込みに落ちた候補の段ごとの数。ログにだけ使い、結果は変えない。
PRESS_IN_FAIL = {'stage': None}
PICK_PRESS_FAILS = collections.Counter()
PRESS_FAIL_LABELS = {
    'press_ik': '押し込み区間の IK', 'settle': '押し込み区間の脚の整え',
    'post': '押し込み後 (押し付け/視線 IK)',
    'check': '押し込み区間の干渉・人との距離の確かめ', None: '段が不明'}


def press_fail_summary():
    """``PICK_PRESS_FAILS`` を「段 N 候補、…」の文字列にする (無ければ '')。"""
    return '、'.join('{} {} 候補'.format(PRESS_FAIL_LABELS.get(k, k), n)
                    for k, n in PICK_PRESS_FAILS.most_common())


def _solve_press_in_path(robot, robot_arm, palm, target_rot, stop, thre,
                         rthre, gaze_ik_stop, gaze_ik_rthre, gaze,
                         arm_only_fallback, n_points, pin_limits,
                         fix_legs=False, skip_unreachable=False,
                         posture_goal=None):
    global LAST_PRESS_IN_FAILURE, LAST_PRESS_IN_PARTIAL
    LAST_PRESS_IN_FAILURE = None
    LAST_PRESS_IN_PARTIAL = None
    start_time = time.time()
    initial_angle_vector = robot.angle_vector().copy()
    initial_coords = robot.copy_worldcoords()
    if posture_goal is not None:
        goal_angle_vector = initial_angle_vector.copy()
        for i, joint in enumerate(robot.joint_list):
            if joint.name in posture_goal:
                goal_angle_vector[i] = posture_goal[joint.name]

    # 直前に解けた点の姿勢と進み u (初めは hover)。
    seed = dict(angle_vector=initial_angle_vector.copy(), u=0.0)

    def move_posture(u):
        # 各点の IK の初期値を、直前に解けた点の姿勢から hover → posture_goal の補間の進みの差だけ
        # posture_goal へ寄せた姿勢にする。毎回補間の姿勢から解き直すと、脚・腰が点ごとに別の解へ
        # 飛んで行ったり来たりする。押し込み後 (u = 1) は posture_goal から脚を固定して解く。
        if posture_goal is None:
            return
        if u >= 1.0:
            robot.angle_vector(goal_angle_vector.copy())
        else:
            robot.angle_vector(seed['angle_vector'] + (
                goal_angle_vector - initial_angle_vector) * (u - seed['u']))
        sync_leg_mimics(robot)
    whole_body = getattr(robot, '{}arm_whole_body'.format(robot_arm))
    # posture_goal があるときは、途中の点の脚は IK で動かす (脚を補間の角度に縛ると、腰の高さが合わず途中の点で
    # 届かないことがある)。押し込み後だけ脚を固定する。PRESS_IN_PATH_FINAL_FIRST で押し込み後が先に解けたときは、
    # 途中の点もまず脚を補間の角度に固定して (upper_links) 解く。
    body_links = _body_link_list(whole_body, fix_legs and posture_goal is None)
    upper_links = _body_link_list(whole_body, True)
    move_target = getattr(robot, '{}arm_end_coords'.format(robot_arm))
    final_position = press_in_final_position(palm, target_rot)
    last_hand = [np.asarray(move_target.worldpos(), dtype=np.float64).copy()]
    reached = [0.0]

    def keep_partial():
        # 失敗した点の手前まで解けた経路を残す (restore の前に呼ぶ)。
        global LAST_PRESS_IN_PARTIAL
        LAST_PRESS_IN_PARTIAL = dict(
            path=[[float(v) for v in angle_vector] for angle_vector in path],
            base_path=[list(b) for b in base_path],
            hand_position=[float(v) for v in last_hand[0]],
            reached=float(reached[0]),
            remaining=float(np.linalg.norm(last_hand[0] - final_position)))

    def restore():
        # 狭めた可動域のままだと元の脚の角度を戻せない。
        if pin_limits is not None:
            _restore_leg_limits(robot, pin_limits)
        robot.newcoords(initial_coords)
        robot.angle_vector(initial_angle_vector)

    def move_base(u):
        robot.newcoords(Coordinates(
            pos=(initial_coords.worldpos()
                 + press_in_base_shift(palm, target_rot, u)).tolist(),
            rot=initial_coords.worldrot()))

    def solve_final():
        move_base(1.0)
        move_posture(1.0)
        # 押し込み後の確かめ (手先・視線の IK) がリンクの座標の丸めの履歴によらないように。
        refresh_link_coords(robot)
        return solve_post_process(
            robot, robot_arm, palm, target_rot, stop=stop, thre=thre,
            rthre=rthre, gaze_ik_stop=gaze_ik_stop,
            gaze_ik_rthre=gaze_ik_rthre, gaze=gaze,
            arm_only_fallback=arm_only_fallback, fix_legs=fix_legs)

    def press_target(u):
        position = press_in_target_position(palm, target_rot, u)
        if hover_hand is None:
            return Coordinates(pos=position.tolist(), rot=target_rot)
        return Coordinates(
            pos=(position + hover_hand[0] * (1.0 - u)).tolist(),
            rot=_blend_rotation(hover_hand[1], target_rot, u))

    # hover の手先と検出し直した掌の曲線の先頭とのずれ・hover の手先の向き (PRESS_IN_PATH_BLEND_FROM_HOVER)。
    hover_hand = None
    if posture_goal is not None and PRESS_IN_PATH_BLEND_FROM_HOVER:
        hover_hand = (np.asarray(move_target.worldpos(), dtype=np.float64)
                      - press_in_target_position(palm, target_rot, 0.0),
                      np.asarray(move_target.worldrot(), dtype=np.float64).copy())

    # 押し込み後を先に解く (PRESS_IN_PATH_FINAL_FIRST)。解けたら途中の点はその姿勢へ向けて補間する。
    final_first = None
    if posture_goal is not None and PRESS_IN_PATH_FINAL_FIRST:
        final_post = solve_final()
        if final_post is not None:
            final_first = (final_post, robot.copy_worldcoords(),
                           robot.angle_vector().copy())
            goal_angle_vector = final_first[2].copy()
        robot.newcoords(initial_coords)
        robot.angle_vector(initial_angle_vector)
        sync_leg_mimics(robot)

    head_joints = {link.joint for link in robot.head.link_list}
    body_mask = np.array([joint not in head_joints
                          for joint in robot.joint_list])

    def step_deg(angle_vector):
        # 直前の点 (初めは hover) からの関節の変化の最大 [度] (首は後で補間するので除く)。
        return math.degrees(float(np.max(np.abs(
            (angle_vector - seed['angle_vector'])[body_mask]))))

    def hand_error():
        return float(np.linalg.norm(
            move_target.worldpos() - target_coords_now[0].worldpos()))

    target_coords_now = [None]

    def pick_smoother(u, target_coords):
        # 直前の点から大きく動いた解 (腰が別の曲げ方へ移るなど) は、直前の点の解・hover と押し込み後の補間を
        # 初期値に解き直し、手先の誤差が大きくならない解のうち直前の点からの変化が最も小さい解を採る (直前の点の
        # 解からだと、目標との差が IK の許容内に収まって動かないまま解けたことになることがあり、誤差で落とす)。
        best = robot.angle_vector().copy()
        best_step = step_deg(best)
        if best_step <= PRESS_IN_PATH_MAX_STEP_DEG:
            return
        target_coords_now[0] = target_coords
        max_error = hand_error() + 1e-3
        interpolated = (initial_angle_vector
                        + (goal_angle_vector - initial_angle_vector) * u)
        for start in (seed['angle_vector'], interpolated):
            robot.angle_vector(start.copy())
            sync_leg_mimics(robot)
            if robot.inverse_kinematics(
                    target_coords, move_target=move_target,
                    link_list=upper_links, stop=stop, thre=thre,
                    rthre=rthre, revert_if_fail=True) is False:
                continue
            if not settle_legs(robot, target_coords, move_target, whole_body,
                               stop, thre, rthre):
                continue
            step = step_deg(robot.angle_vector())
            if step < best_step and hand_error() <= max_error:
                best_step, best = step, robot.angle_vector().copy()
        robot.angle_vector(best)
        sync_leg_mimics(robot)

    path = []
    base_path = []
    for k in range(1, n_points):
        move_base(k / float(n_points))
        move_posture(k / float(n_points))
        target_coords = press_target(k / float(n_points))
        try:
            result = False
            if final_first is not None:
                # 脚を補間の角度のまま腕・腰で解く。解けなければ脚も動かす (掌の向こうの点へ届くよう前へ
                # 傾く。先頭の点を飛ばすと押し込み後まで一度に動くので飛ばさない)。
                result = robot.inverse_kinematics(
                    target_coords, move_target=move_target,
                    link_list=upper_links,
                    stop=stop, thre=thre, rthre=rthre, revert_if_fail=True)
            if result is False:
                result = robot.inverse_kinematics(
                    target_coords, move_target=move_target,
                    link_list=body_links,
                    stop=stop, thre=thre, rthre=rthre, revert_if_fail=True)
        except Exception as e:
            print('  [press-in] 押し込み区間の IK で例外が発生したため棄却'
                  'します: {}'.format(e))
            result = False
        if result is False:
            if skip_unreachable and not path:
                print('  [press-in] 押し込み区間の {}/{} 点目は届かないため、'
                      '飛ばします。'.format(k, n_points))
                continue
            print('  [press-in] 押し込み区間の {}/{} 点目 (u={:.3f}) の IK が解けない'
                  .format(k, n_points, k / float(n_points)))
            PRESS_IN_FAIL['stage'] = 'press_ik'
            LAST_PRESS_IN_FAILURE = dict(point=k, n_points=n_points,
                                         stage='ik')
            keep_partial()
            restore()
            return None
        if not settle_legs(robot, target_coords, move_target, whole_body, stop,
                           thre, rthre):
            print('  [press-in] 押し込み区間の {}/{} 点目 (u={:.3f}) の脚の整えで解けない'
                  .format(k, n_points, k / float(n_points)))
            PRESS_IN_FAIL['stage'] = 'settle'
            LAST_PRESS_IN_FAILURE = dict(point=k, n_points=n_points,
                                         stage='settle')
            keep_partial()
            restore()
            return None
        if final_first is not None:
            pick_smoother(k / float(n_points), target_coords)
        path.append(robot.angle_vector().copy())
        seed.update(angle_vector=path[-1].copy(), u=k / float(n_points))
        last_hand[0] = np.asarray(move_target.worldpos(),
                                  dtype=np.float64).copy()
        reached[0] = k / float(n_points)
        if pin_limits is not None:
            _pin_leg_floor(robot, pin_limits)
        yaw, _, _ = matrix2ypr(robot.base_link.worldrot())
        base_path.append([float(v) for v in robot.base_link.worldpos()[:2]]
                         + [float(yaw)])
    if final_first is not None:
        post, final_coords, final_angle_vector = final_first
        robot.newcoords(final_coords)
        robot.angle_vector(final_angle_vector)
        refresh_link_coords(robot)
    else:
        post = solve_final()
    if post is None:
        PRESS_IN_FAIL['stage'] = 'post'
        LAST_PRESS_IN_FAILURE = dict(point=n_points, n_points=n_points,
                                     stage='final')
        keep_partial()
        restore()
        return None
    final_angle_vector = robot.angle_vector()
    head_joints = [link.joint for link in robot.head.link_list]
    head_indices = [i for i, joint in enumerate(robot.joint_list)
                    if joint in head_joints]
    # 途中の点の首は、hover の視線 (post['hover_head']) から最終姿勢の視線へ線形に補間する
    # (視線を解かないときは最終姿勢の角度のまま)。
    hover_head = post.get('hover_head')
    if hover_head is None:
        hover_vector = final_angle_vector[head_indices]
    else:
        hover_vector = np.array(
            [hover_head.get(robot.joint_list[i].name, final_angle_vector[i])
             for i in head_indices], dtype=np.float64)
    for k, angle_vector in enumerate(path):
        t = (k + 1) / float(len(path) + 1)
        angle_vector[head_indices] = (
            hover_vector + (final_angle_vector[head_indices] - hover_vector) * t)
    post['press_in_path'] = [[float(v) for v in angle_vector]
                             for angle_vector in path]
    post['press_in_base_path'] = base_path
    post['compute_time'] = time.time() - start_time
    return post


def partial_press_post(robot, palm, target_rot, partial,
                       max_remaining=PARTIAL_PRESS_MAX_REMAINING):
    """押し込みが最後まで解けなかったときの途中までの経路 ``partial``
    (``LAST_PRESS_IN_PARTIAL``) から、そこまで進んで人に押し込んでもらう姿勢を
    ``solve_press_in`` の結果と同じ形の dict で返す (``partial`` が True)。

    最後に解けた点が最終姿勢 (``joint_angle_vector``) になる。``target_position``
    は人の掌が来てつなぐ位置 (その点の手先位置)、``press_target_position`` は
    本来の押し込みの最終目標。経路が無い (hover の次の点も解けない) か、最終目標
    まで ``max_remaining`` [m] を超えて残るなら None。
    """
    if partial is None or not partial['path'] \
            or partial['remaining'] > max_remaining:
        return None
    path = partial['path']
    bases = partial['base_path']
    yaw = float(bases[-1][2])
    return dict(
        partial=True,
        press_reached=float(partial['reached']),
        press_remaining=float(partial['remaining']),
        press_target_position=[
            float(v) for v in press_in_final_position(palm, target_rot)],
        hover_head=None,
        target_position=list(partial['hand_position']),
        target_rot=[[float(v) for v in row] for row in target_rot],
        hand_position=list(partial['hand_position']),
        base_position=[float(bases[-1][0]), float(bases[-1][1]), 0.0],
        base_yaw=yaw,
        joint_names=[j.name for j in robot.joint_list],
        joint_angle_vector=list(path[-1]),
        arm_only=False,
        press_in_path=[list(v) for v in path[:-1]],
        press_in_base_path=[list(b) for b in bases[:-1]],
        compute_time=0.0)


def blend_palm_rotation(palm, planned_palm, fraction):
    """``palm`` の位置はそのままに、掌の向き (x・y 軸) を ``planned_palm`` の向きへ
    ``fraction`` (0〜1) だけ寄せた掌を返す。"""
    if fraction <= 0.0:
        return palm
    blended = dict(palm)
    x = ((1.0 - fraction) * np.asarray(palm['x_axis'], dtype=np.float64)
         + fraction * np.asarray(planned_palm['x_axis'], dtype=np.float64))
    y = ((1.0 - fraction) * np.asarray(palm['y_axis'], dtype=np.float64)
         + fraction * np.asarray(planned_palm['y_axis'], dtype=np.float64))
    x = x / np.linalg.norm(x)
    y = y - np.dot(y, x) * x
    y = y / np.linalg.norm(y)
    blended['x_axis'] = x
    blended['y_axis'] = y
    return blended


def _rotation_angle_between(rot_a, rot_b):
    rel = np.asarray(rot_a).T @ np.asarray(rot_b)
    return float(math.acos(np.clip((np.trace(rel) - 1.0) / 2.0, -1.0, 1.0)))


def refine_post_process(robot, robot_arm, palm, turn_deg, planned_post,
                        **kwargs):
    """``_refine_post_process`` を計画と同じ押し込みの形で解く (計画が低い掌の形で解けていれば
    (``planned_post['low_palm_press']``) 低い掌の形)。"""
    with low_palm_press_shape(bool(planned_post.get('low_palm_press'))):
        return _refine_post_process(robot, robot_arm, palm, turn_deg,
                                    planned_post, **kwargs)


def _refine_post_process(robot, robot_arm, palm, turn_deg, planned_post,
                         leg_stages=REFINE_LEG_STAGES, planned_palm=None,
                         rotation_blends=REFINE_ROTATION_BLENDS,
                         partial_press_max_remaining=None):
    """hover 到達後、検出し直した掌 ``palm`` で押し込み姿勢を解き直す最終補正。

    ``robot`` は hover 目標の姿勢、``palm`` はそのワールド系、``planned_post`` は計画時の
    ``result['post_process']``。脚は ``leg_stages`` の順に動かす範囲を広げて解く。
    検出した向きで解けないときは、``planned_palm`` (計画時の掌、``palm`` と同じ系) があれば
    ``rotation_blends`` の順に掌の向きを計画時の向きへ寄せて解き直す (位置は検出した掌のまま)。
    向きの変化が大きすぎる (``REFINE_MAX_ROTATION_CHANGE`` 超) 割合は飛ばす。
    ``post_process``/``position_change`` [m]/``rotation_change`` [rad]/``reason``
    ('ok'/'ok_arm_only'/'too_large'/'ik_failed')/``legs`` (採用した段階)/``blend`` (採用した
    向きを寄せた割合)/``compute_time`` の dict を返す。``position_change``/``rotation_change`` は
    検出した掌そのものの計画時からの変化。

    ``partial_press_max_remaining`` [m] を与えると、最後まで解けないとき、
    途中まで進めて最終目標まで残りがこれ以内の押し込み (``partial_press_post``
    の形) を返す (``reason`` は 'partial')。計画が途中まで (``planned_post`` の
    ``partial``) のときの比べる位置は、本来の押し込みの最終目標。
    """
    start_time = time.time()
    # skrobot は可動域の重み (joint_angle_limit_weight_maps) を前の IK から
    # 持ち越すので、同じ入力でも前に解いた IK で解が変わる。空にしてから解く。
    if hasattr(robot, 'joint_angle_limit_weight_maps'):
        robot.joint_angle_limit_weight_maps = {}
    if planned_post.get('partial'):
        planned_post = dict(
            planned_post, target_position=planned_post['press_target_position'])
    best_partial = [None]

    def keep_partial(candidate, target_rot):
        partial = LAST_PRESS_IN_PARTIAL
        if partial_press_max_remaining is None or partial is None:
            return
        if best_partial[0] is None \
                or partial['remaining'] < best_partial[0][0]['remaining']:
            best_partial[0] = (partial, candidate, target_rot,
                               robot.angle_vector().copy(),
                               robot.copy_worldcoords())

    def changes(candidate):
        target_rot = palm_target_rot(candidate, turn_deg, robot_arm)
        target_pos = press_in_final_position(candidate, target_rot)
        return (target_rot,
                float(np.linalg.norm(
                    target_pos - np.asarray(planned_post['target_position']))),
                _rotation_angle_between(planned_post['target_rot'],
                                        target_rot))

    _, position_change, rotation_change = changes(palm)
    info = dict(post_process=None, position_change=position_change,
                rotation_change=rotation_change, blend=None)
    if position_change > REFINE_MAX_POSITION_CHANGE:
        info.update(reason='too_large', compute_time=time.time() - start_time)
        return info
    planned_angles = dict(zip(planned_post['joint_names'],
                              planned_post['joint_angle_vector']))
    # 脚を固定する段は、脚を計画の押し込み後の角度に固定する (hover の脚のままだと腰で合わせる
    # ことになり、計画の押し込み後・横並び移動と脚・腰が大きく違う)。
    posture_goal = {name: float(angle)
                    for name, angle in planned_angles.items()}
    blends = rotation_blends if planned_palm is not None else (0.0,)
    candidates = []
    for blend in blends:
        candidate = (palm if planned_palm is None
                     else blend_palm_rotation(palm, planned_palm, blend))
        target_rot, _, rotation = changes(candidate)
        if rotation <= REFINE_MAX_ROTATION_CHANGE:
            candidates.append((blend, candidate, target_rot))
    post = None
    reason = 'too_large' if not candidates else 'ik_failed'
    legs = None
    used = None
    # 脚の段階を外側に回す (脚を固定したまま向きを寄せた解を、脚を動かす解より
    # 先に試す)。実機の補正はほぼ脚固定で解けるので、脚を動かす段階の失敗を待つと遅い。
    order = ([(stage, c) for stage in leg_stages for c in candidates]
             if REFINE_STAGE_MAJOR else
             [(stage, c) for c in candidates for stage in leg_stages])
    for (legs, fix_legs, leg_range), (blend, candidate, target_rot) in order:
        stage = dict(fix_legs=fix_legs, leg_range=leg_range,
                     posture_goal=posture_goal if fix_legs else None)
        post = solve_press_in(robot, robot_arm, candidate, target_rot,
                              arm_only_fallback=False,
                              skip_unreachable=True, **stage)
        if post is not None:
            reason = 'ok'
            used = blend
            break
        keep_partial(candidate, target_rot)
        # 首が可動域の端で視線 IK が収束しにくいので、首は計画時の角度にして腕だけ解き直す。
        for link in robot.head.link_list:
            if link.joint.name in planned_angles:
                link.joint.joint_angle(planned_angles[link.joint.name])
        post = solve_press_in(robot, robot_arm, candidate, target_rot,
                              gaze=False, skip_unreachable=True, **stage)
        if post is not None:
            reason = 'ok_arm_only'
            used = blend
            break
        keep_partial(candidate, target_rot)
    if post is None and best_partial[0] is not None:
        partial, candidate, target_rot, _, _ = best_partial[0]
        post = partial_press_post(robot, candidate, target_rot, partial,
                                  max_remaining=partial_press_max_remaining)
        if post is not None:
            reason = 'partial'
            legs = None
    info.update(post_process=post, reason=reason,
                legs=legs if post is not None else None, blend=used,
                compute_time=time.time() - start_time)
    return info


def simulate_final_correction(robot, robot_arm, result, palm, angle_vector,
                              base_pose, trials, slip_xy, slip_yaw, rng):
    """hover 目標で台車が一様乱数 (x/y ±``slip_xy`` [m]、yaw ±``slip_yaw`` [rad]) だけスリップしたと
    仮定して ``refine_post_process`` を ``trials`` 回解き、各回の結果 (``slip`` 付き) のリストを返す。"""
    robot.angle_vector(angle_vector)
    robot.newcoords(base_pose)
    base_rot = robot.base_link.worldrot().copy()
    base_pos = robot.base_link.worldpos().copy()
    records = []
    for _ in range(trials):
        dx, dy = rng.uniform(-slip_xy, slip_xy, size=2)
        dyaw = rng.uniform(-slip_yaw, slip_yaw)
        c, s = math.cos(dyaw), math.sin(dyaw)
        slip_rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        # スリップ後の台車から見た掌を hover 目標のワールド系へ (B S^-1 B^-1)。
        rot = base_rot @ slip_rot.T @ base_rot.T
        pos = (base_pos - rot @ base_pos
               - base_rot @ slip_rot.T @ np.array([dx, dy, 0.0]))
        observed = transform_palm(palm, rot, pos)
        robot.angle_vector(angle_vector)
        robot.newcoords(base_pose)
        info = refine_post_process(
            robot, robot_arm, observed, result['turn_deg'],
            result['post_process'])
        info.pop('post_process')
        info['slip'] = [float(dx), float(dy), float(dyaw)]
        records.append(info)
    return records


def _base_front_offset(base_pose, standing_xy, facing):
    """台車が人の立ち位置から人の正面方向 ``facing`` にどれだけ前 [m] にあるか (後ろなら負)。"""
    base_xy = np.asarray(base_pose.worldpos(), dtype=np.float64)[:2]
    return float(np.dot(base_xy - standing_xy, facing))


def _base_yaw_offset(base_pose, facing):
    """台車の +x 軸の人の正面方向からのずれ [rad] (左回りが正)。"""
    x_axis = np.asarray(base_pose.worldrot(), dtype=np.float64)[:2, 0]
    return float(math.atan2(
        facing[0] * x_axis[1] - facing[1] * x_axis[0],
        facing[0] * x_axis[0] + facing[1] * x_axis[1]))


def base_placement_metrics(joint_positions, base_position, base_yaw):
    """最終の台車位置と人の位置関係の指標 dict を返す (求まらなければ None).

    ``bearing_deg``: 台車から見た人の方向 (正面 0、左回りが正)。
    ``front_offset``: 台車が人の正面方向にどれだけ前か [m]。
    ``yaw_offset_deg``: 台車の向きのずれ (人のいる側へ回る向きが正)。
    """
    standing_xy = human_standing_xy(joint_positions)
    facing = human_facing_direction(joint_positions)
    if standing_xy is None or facing is None:
        return None
    base_xy = np.asarray(base_position, dtype=np.float64)[:2]
    d = standing_xy - base_xy
    c, s = math.cos(-base_yaw), math.sin(-base_yaw)
    bearing = math.atan2(s * d[0] + c * d[1], c * d[0] - s * d[1])
    yaw_offset = base_yaw - math.atan2(facing[1], facing[0])
    yaw_offset = math.atan2(math.sin(yaw_offset), math.cos(yaw_offset))
    return dict(
        bearing_deg=math.degrees(bearing),
        front_offset=float(np.dot(base_xy - standing_xy, facing)),
        yaw_offset_deg=math.degrees(yaw_offset) * (
            1.0 if bearing > 0.0 else -1.0))


def pick_verified_candidate(robot, success_flags, angle_vectors, base_poses,
                            verification_pairs, joint_positions,
                            collision_verify_tolerance,
                            robot_arm, palm, hand, rots,
                            attempts_per_pose=DEFAULT_ATTEMPTS_PER_POSE,
                            post_process_ik_stop=DEFAULT_POST_PROCESS_IK_STOP,
                            post_process_thre=DEFAULT_POST_PROCESS_IK_THRE,
                            post_process_rthre=DEFAULT_POST_PROCESS_IK_RTHRE,
                            post_process_max_candidates=(
                                DEFAULT_POST_PROCESS_MAX_CANDIDATES),
                            front_offset_weight=DEFAULT_FRONT_OFFSET_WEIGHT,
                            facing_yaw_weight=DEFAULT_FACING_YAW_WEIGHT,
                            hover_human_clearance=(
                                DEFAULT_HOVER_HUMAN_CLEARANCE),
                            placement_joint_positions=None,
                            excluded_turns=(),
                            collect=None, exhaustive=False, accept=None,
                            partial_press_max_remaining=None,
                            deadline=None):
    """バッチ IK の候補から、事後検証と後処理判定を通る候補をコストの低い順に探す。

    候補の添字は 向き * ``attempts_per_pose`` + 初期値。収束・事後検証
    (自己干渉の貫通なし、人体から ``hover_human_clearance`` 以上、ロボットの差し出す腕の肘から先と
    差し出した手まわりの組だけ ``OFFERED_HAND_CLEARANCE`` 以上)・後処理判定 (``solve_press_in`` が
    解け、自己干渉と、肘から先 x 手まわり以外の人体距離 ``PRESS_IN_HUMAN_CLEARANCE`` を満たす) を
    すべて通る候補を探す。``excluded_turns`` (向きの添字の集合) の候補は使わない。

    コストは関節の曲げ量に、台車の正面方向のずれ x ``front_offset_weight`` と向きのずれ x
    ``facing_yaw_weight`` を足したもの。後処理だけ失敗した場合は、事後検証を通った最小コストの候補を
    ``post_process_result=None`` で採用する。

    ``(turn_index, angle_vector, base_pose, post_process_result)`` または None を返す。
    ``robot`` は最後に調べた候補の姿勢のままになる。

    ``collect`` (list) を与えると、調べた候補ごとに結果の dict (``time``・
    ``cost``・``outcome``・押し込みが失敗した点 ``press_failure`` など) を足す。
    ``exhaustive`` が True なら、通った候補で止めずに残りも調べる (戻り値は
    最初に通った候補)。

    ``accept`` (``picked`` を受けて bool を返す関数) を与えると、押し込みまで
    通った候補をさらにそれで判定し (例: 横並び移動が解けるか)、False なら次の
    候補を調べる。どれも通らなければ、最初に押し込みまで通った候補の
    ``post_process_result`` に ``accept_rejected=True`` を付けて返す。

    ``partial_press_max_remaining`` [m] を与えると、最後まで押し込める候補が
    無いとき、押し込みを途中まで進めて最終目標まで残りがこれ以内の最初の候補を
    ``partial_press_post`` の形 (``partial`` が True) で返す (後処理前の解より
    優先)。

    ``deadline`` (``time.time()`` の値) を過ぎたら残りの候補は調べず、それまでに
    見つけた解 (途中までの押し込み・後処理前の解) を上と同じ順で返す。
    """
    turn_degs = turn_candidates_deg(hand, palm)
    bend_cost_indices = _joint_bend_cost_indices(robot, robot_arm)

    standing_xy = facing = None
    if placement_joint_positions is None:
        placement_joint_positions = joint_positions
    if (front_offset_weight > 0.0 or facing_yaw_weight > 0.0) \
            and placement_joint_positions:
        standing_xy = human_standing_xy(placement_joint_positions)
        facing = human_facing_direction(placement_joint_positions)

    leg_indices = [i for i, joint in enumerate(robot.joint_list)
                   if joint.name in ('ankle_joint', 'knee_joint')]
    waist_p_index = [i for i, joint in enumerate(robot.joint_list)
                     if joint.name == 'waist_p_joint'][0]
    waist_z_cache = {}

    def waist_drop(angle_vector):
        # 腰の高さは脚の角度だけで決まる (台車は床面)。同じ脚の角度は 1 回だけ。
        key = tuple(round(float(angle_vector[i]), 4) for i in leg_indices)
        if key not in waist_z_cache:
            robot.angle_vector(angle_vector)
            waist_z_cache[key] = float(robot.waist_link.worldpos()[2]) \
                - float(robot.base_link.worldpos()[2])
        return max(0.0, CROUCH_REFERENCE_WAIST_Z - waist_z_cache[key])

    def candidate_cost(candidate_index):
        cost = _joint_bend_cost_from_vector(
            angle_vectors[candidate_index], bend_cost_indices)
        if CROUCH_WEIGHT > 0.0:
            cost += CROUCH_WEIGHT * waist_drop(angle_vectors[candidate_index])
        if BOW_WEIGHT > 0.0:
            cost += BOW_WEIGHT * max(0.0, float(
                angle_vectors[candidate_index][waist_p_index])) ** 2
        if standing_xy is not None and facing is not None:
            # 台車の置き方は押し込み後 (台車も近づいた後) の位置で見る。
            hover_base = base_poses[candidate_index]
            base_pose = Coordinates(
                pos=(hover_base.worldpos() + press_in_base_shift(
                    palm, rots[candidate_index // attempts_per_pose],
                    1.0)).tolist(),
                rot=hover_base.worldrot())
            if front_offset_weight > 0.0:
                cost += front_offset_weight * abs(_base_front_offset(
                    base_pose, standing_xy, facing))
            if facing_yaw_weight > 0.0:
                cost += facing_yaw_weight * abs(_base_yaw_offset(
                    base_pose, facing))
        return cost

    # 収束した候補をコスト昇順に (同着は添字順)。除く向きの候補は使わない。
    excluded_turns = set(excluded_turns or ())
    candidates = sorted(
        ((candidate_cost(candidate_index), candidate_index)
         for candidate_index, ok in enumerate(success_flags)
         if ok and candidate_index // attempts_per_pose
         not in excluded_turns),
        key=lambda item: (item[0], item[1]))

    # 人体の障害物と表面サンプルは候補ループの外で 1 回だけ作る。
    obstacle_links = human_body_obstacles(joint_positions) \
        if joint_positions else None
    obstacle_samples = (
        [cylinder_surface_samples(o) for o in obstacle_links]
        if obstacle_links else None)

    # 差し出さない腕 (後で姿勢を差し替える) に関わる組とそれ以外に分け、それ以外は後処理の前に検証する。
    other_prefix = ('l' if robot_arm == 'r' else 'r') + '_'

    def _subset(keep, source=verification_pairs):
        if source is None:
            return None
        pairs = [pair for pair in source if keep(pair)]
        if isinstance(source, VerificationPairs):
            return source.with_pairs(pairs)
        return pairs

    def _involves_other_arm(pair):
        link_a, other = pair
        return link_a.name.startswith(other_prefix) or (
            not isinstance(other, int) and other.name.startswith(other_prefix))

    early_verification_pairs = _subset(
        lambda pair: not _involves_other_arm(pair))
    other_arm_verification_pairs = _subset(_involves_other_arm)
    self_verification_pairs = _subset(
        lambda pair: not isinstance(pair[1], int))
    # 人体との距離を検証しない場合だけ、人体との組も貫通で見る。
    if hover_human_clearance is not None and obstacle_links:
        early_penetration_pairs = self_collision_pairs(
            early_verification_pairs)
        other_arm_penetration_pairs = self_collision_pairs(
            other_arm_verification_pairs)
    else:
        early_penetration_pairs = early_verification_pairs
        other_arm_penetration_pairs = other_arm_verification_pairs
    clearance_source = human_clearance_pairs(verification_pairs)
    early_clearance_pairs = _subset(
        lambda pair: not _involves_other_arm(pair), clearance_source)
    other_arm_clearance_pairs = _subset(_involves_other_arm, clearance_source)
    # ロボットの差し出す腕の肘から先 x 差し出した手まわりは、hover は
    # OFFERED_HAND_CLEARANCE、押し込み区間は見ない。それ以外の組は手まわりも含めて
    # hover は hover_human_clearance、押し込み区間は PRESS_IN_HUMAN_CLEARANCE。
    early_hover_groups = other_arm_hover_groups = None
    if hover_human_clearance is not None:
        early_hover_groups = offered_hand_clearance_groups(
            early_clearance_pairs, hand, robot_arm, hover_human_clearance)
        other_arm_hover_groups = offered_hand_clearance_groups(
            other_arm_clearance_pairs, hand, robot_arm, hover_human_clearance)
    press_groups = offered_hand_clearance_groups(
        clearance_source, hand, robot_arm, PRESS_IN_HUMAN_CLEARANCE,
        hand_clearance=None)
    # 押し込み区間で、ロボットの前腕まわりを人の前腕・手の甲から離す。
    press_forearm_pairs = press_forearm_obstacles = None
    if (joint_positions
            and '{}Elbow'.format(hand) in joint_positions
            and '{}Wrist'.format(hand) in joint_positions):
        press_forearm_pairs = forearm_clearance_pairs(clearance_source,
                                                      robot_arm)
        press_forearm_obstacles = forearm_obstacles(
            joint_positions['{}Elbow'.format(hand)],
            joint_positions['{}Wrist'.format(hand)], palm['position'],
            palm_rotation(palm))

    def _forearm_too_close(label, k):
        if not press_forearm_pairs:
            return False
        clearances = human_obstacle_clearances(
            robot, press_forearm_pairs, press_forearm_obstacles,
            cull_distance=PRESS_IN_FOREARM_CLEARANCE)
        for index, part in ((0, '前腕'), (1, '手の甲')):
            if clearances.get(index, np.inf) < PRESS_IN_FOREARM_CLEARANCE:
                print('  [press-in-forearm] {} の候補は押し込み区間の {} 点目で'
                      'ロボットの前腕が人の{}まで {:.3f} m のため棄却します。'
                      .format(label, k + 1, part, clearances[index]))
                return True
        return False

    def _too_close_to_human(groups, label, what='hover-clearance'):
        if not groups or not obstacle_links:
            return False
        index, margin, distance, part = grouped_clearance_shortfall(
            robot, groups, obstacle_links)
        if index is None or margin >= 0.0:
            return False
        print('  [{}] {} の候補は{}人体 ({}) まで {:.3f} m しか離れていない'
              'ため棄却します。'.format(
                  what, label, part + 'から' if part else '',
                  human_obstacle_names()[index], distance))
        return True

    def _press_in_path_rejected(path, bases, posture, label):
        # 押し込み区間の途中の姿勢 (差し出さない腕を差し替えたもの、台車は bases の [x, y, yaw]) を
        # 自己干渉と、肘から先 x 手まわり以外の人体距離で検証し、差し替えた関節角のリストを返す
        # (通らなければ None、通らなかった点 (0 から) を path_rejected_at[0] に)。
        replaced = []
        path_rejected_at[0] = None
        for k, (angle_vector, base) in enumerate(zip(path, bases)):
            path_rejected_at[0] = k
            robot.newcoords(Coordinates(
                pos=[base[0], base[1], 0.0],
                rot=rpy_matrix(base[2], 0.0, 0.0)))
            angle_vector = with_other_arm_posture(
                robot, angle_vector, robot_arm, posture)
            dist, pair = collision_pairs_min_distance(
                robot, self_verification_pairs, joint_positions,
                obstacle_links=obstacle_links,
                obstacle_samples=obstacle_samples, return_pair=True)
            dist = min(dist, other_hand_base_clearance(robot, robot_arm))
            if dist < -collision_verify_tolerance:
                print('  [collision-verify] {} の候補は押し込み区間の {} 点目'
                      'で {:.4f} m 自己干渉していたため、後処理判定を失敗扱い'
                      'にします。'.format(label, k + 1, dist))
                return None
            if _too_close_to_human(press_groups, label, 'press-in-clearance'):
                return None
            if _forearm_too_close(label, k):
                return None
            replaced.append([float(v) for v in angle_vector])
        path_rejected_at[0] = None
        return replaced

    path_rejected_at = [None]
    first_passed = None
    first_rejected = None
    first_partial = None

    def record(outcome, **fields):
        if collect is not None:
            collect.append(dict(
                time=time.time(), cost=float(cost),
                candidate_index=int(candidate_index),
                turn_index=int(turn_index), outcome=outcome, **fields))

    fallback = None
    examined = 0
    PICK_PRESS_FAILS.clear()
    for cost, candidate_index in candidates:
        if (post_process_max_candidates is not None
                and examined >= post_process_max_candidates):
            break
        if deadline is not None and time.time() >= deadline:
            print('  [post-process] 計画の時間の上限を過ぎたため、残りの候補 '
                  '{} 個は調べません。'.format(len(candidates) - examined))
            break
        examined += 1
        turn_index = candidate_index // attempts_per_pose
        attempt_index = candidate_index % attempts_per_pose
        label = 'turn={:.0f}deg/初期値 {} (bend_cost={:.4f})'.format(
            turn_degs[turn_index], attempt_index, cost)
        robot.angle_vector(angle_vectors[candidate_index])
        robot.newcoords(base_poses[candidate_index])
        hover_av = robot.angle_vector().copy()
        hover_waist_z = float(robot.waist_link.worldpos()[2])
        min_dist, pair = collision_pairs_min_distance(
            robot, early_penetration_pairs, joint_positions,
            obstacle_links=obstacle_links, obstacle_samples=obstacle_samples,
            return_pair=True)
        if min_dist < -collision_verify_tolerance:
            print('  [collision-verify] {} の候補は IK は収束'
                  'したが、事後検証で {:.4f} m 貫通 ({} x {}) していたため'
                  '棄却します。'.format(label, min_dist,
                                       *collision_pair_name(pair)))
            record('hover_collision')
            continue
        if _too_close_to_human(early_hover_groups, label):
            record('hover_clearance')
            continue
        # 押し込みを解き、腰が低い方の姿勢で差し出さない腕の姿勢を決め、hover・押し込みの両方に差し替える。
        PRESS_IN_FAIL['stage'] = None
        post_result = solve_press_in(
            robot, robot_arm, palm, rots[turn_index],
            stop=post_process_ik_stop, gaze_ik_stop=post_process_ik_stop,
            thre=post_process_thre, rthre=post_process_rthre)
        fail_stage = None
        press_failure = (None if post_result is not None
                         else LAST_PRESS_IN_FAILURE)
        partial = (LAST_PRESS_IN_PARTIAL if post_result is None
                   and partial_press_max_remaining is not None else None)
        if post_result is None:
            fail_stage = PRESS_IN_FAIL['stage']
            print('  [press-in] {} の候補は押し込みが解けませんでした ({})。'.format(
                label, PRESS_FAIL_LABELS.get(fail_stage, fail_stage)))
        if post_result is None or \
                float(robot.waist_link.worldpos()[2]) >= hover_waist_z:
            robot.angle_vector(hover_av)
        posture = select_other_arm_posture(robot, robot_arm)
        if posture is None:
            print('  [other-arm] {} の候補は差し出さない手の指先が台車に'
                  'かからない腕の姿勢が無いため棄却します。'.format(label))
            record('other_arm')
            continue
        # 押し込みで台車が動いているので hover の位置に戻す。
        robot.newcoords(base_poses[candidate_index])
        hover_av = with_other_arm_posture(robot, hover_av, robot_arm, posture)
        min_dist, pair = collision_pairs_min_distance(
            robot, other_arm_penetration_pairs, joint_positions,
            obstacle_links=obstacle_links, obstacle_samples=obstacle_samples,
            return_pair=True)
        if min_dist < -collision_verify_tolerance:
            print('  [collision-verify] {} の候補は差し出さない腕を差し替えた'
                  '姿勢で {:.4f} m 貫通 ({} x {}) していたため棄却します。'
                  .format(label, min_dist, *collision_pair_name(pair)))
            record('other_arm_collision')
            continue
        if _too_close_to_human(other_arm_hover_groups, label):
            record('other_arm_clearance')
            continue
        if fallback is None:
            fallback = (turn_index, hover_av, base_poses[candidate_index],
                        cost)
        if post_result is not None:
            # 押し込み区間はロボットの肘から先が差し出した手まわりに触れるので、その組は見ない。
            replaced = _press_in_path_rejected(
                post_result['press_in_path']
                + [post_result['joint_angle_vector']],
                post_result['press_in_base_path'] + [
                    post_result['base_position'][:2]
                    + [post_result['base_yaw']]],
                posture, label)
            if replaced is None:
                n_path = len(post_result['press_in_path']) + 1
                press_failure = dict(point=path_rejected_at[0] + 1,
                                     n_points=n_path, stage='verify')
                post_result = None
                fail_stage = 'check'
            else:
                post_result = dict(
                    post_result,
                    press_in_path=replaced[:-1],
                    joint_angle_vector=replaced[-1],
                    other_arm_posture=list(OTHER_ARM_POSTURES_DEG[posture]))
        if post_result is not None:
            picked = (turn_index, hover_av, base_poses[candidate_index],
                      post_result)
            record('press_ok', hover_av=hover_av,
                   base_pose=base_poses[candidate_index],
                   post_result=post_result)
            if accept is not None and not accept(picked):
                print('  [post-process] {} の候補は押し込みまで通ったが、'
                      '採否の判定 (横並び移動など) に通らないため、次の候補を'
                      '試します。'.format(label))
                if first_rejected is None:
                    first_rejected = (turn_index, hover_av,
                                      base_poses[candidate_index],
                                      dict(post_result, accept_rejected=True))
                continue
            if not exhaustive:
                return picked
            if first_passed is None:
                first_passed = picked
            continue
        PICK_PRESS_FAILS[fail_stage] += 1
        record('press_fail', hover_av=hover_av,
               base_pose=base_poses[candidate_index],
               press_failure=press_failure)
        print('  [post-process] {} の候補は干渉検証を通過した '
              'が、後処理判定 ({}) には失敗したため、次に '
              '曲げ量コストが低い候補を試します。'.format(
                  label, PRESS_FAIL_LABELS.get(fail_stage, fail_stage)))
        if first_partial is None and partial is not None:
            # 行けるところまで押し込んで待つ姿勢 (最後まで押し込める候補が
            # 無いときに使う)。
            pp = partial_press_post(robot, palm, rots[turn_index], partial,
                                    max_remaining=partial_press_max_remaining)
            if pp is None:
                print('  [press-in] {} の候補は押し込みを {:.0f}% まで (最終目標'
                      'まで {:.0f}mm) しか進められないため、途中まで進めて待つ'
                      '候補にもしません。'.format(
                          label, partial['reached'] * 100,
                          partial['remaining'] * 1e3))
            if pp is not None:
                replaced = _press_in_path_rejected(
                    pp['press_in_path'] + [pp['joint_angle_vector']],
                    pp['press_in_base_path'] + [
                        pp['base_position'][:2] + [pp['base_yaw']]],
                    posture, label)
                if replaced is not None:
                    pp.update(press_in_path=replaced[:-1],
                              joint_angle_vector=replaced[-1],
                              other_arm_posture=list(
                                  OTHER_ARM_POSTURES_DEG[posture]))
                    first_partial = (turn_index, hover_av,
                                     base_poses[candidate_index], pp)
                    print('  [press-in] {} の候補は押し込みの {:.0f}% まで進め'
                          'ます (最終目標まで {:.0f}mm)。最後まで押し込める候補が'
                          '無ければ、ここまで進んで人の手を待ちます。'.format(
                              label, pp['press_reached'] * 100,
                              pp['press_remaining'] * 1e3))

    if first_passed is not None:
        return first_passed
    if first_rejected is not None:
        return first_rejected
    if first_partial is not None:
        return first_partial
    if fallback is None:
        return None
    turn_index, angle_vector, base_pose, fallback_cost = fallback
    print('  [post-process] 調べた範囲の候補で後処理判定に全て失敗 '
          'した (または上限に達した) ため、turn={:.0f}deg '
          '(bend_cost={:.4f}) の候補を後処理前の解として採用します (落ちた段: {})。'
          .format(turn_degs[turn_index], fallback_cost,
                  press_fail_summary() or '-'))
    return (turn_index, angle_vector, base_pose, None)


def solve_person_ik(robot, palm, hand, robot_arm, collision_obstacles,
                    attempts_per_pose=DEFAULT_ATTEMPTS_PER_POSE,
                    base_limits=None,
                    collision_weight=DEFAULT_COLLISION_WEIGHT,
                    collision_margin=DEFAULT_COLLISION_MARGIN,
                    self_collision=True,
                    collision_pairs=None,
                    self_collision_weight=None,
                    self_collision_margin=DEFAULT_SELF_COLLISION_MARGIN,
                    collision_ik_stop=DEFAULT_COLLISION_IK_STOP,
                    collision_ik_thre=DEFAULT_COLLISION_IK_THRE,
                    collision_ik_rthre=DEFAULT_COLLISION_IK_RTHRE,
                    collision_joint_limit_margin_ratio=(
                        DEFAULT_COLLISION_IK_JOINT_LIMIT_MARGIN_RATIO),
                    joint_positions=None,
                    verification_pairs=None,
                    collision_verify_tolerance=(
                        DEFAULT_COLLISION_VERIFY_TOLERANCE),
                    post_process_ik_stop=DEFAULT_POST_PROCESS_IK_STOP,
                    post_process_thre=DEFAULT_POST_PROCESS_IK_THRE,
                    post_process_rthre=DEFAULT_POST_PROCESS_IK_RTHRE,
                    post_process_max_candidates=(
                        DEFAULT_POST_PROCESS_MAX_CANDIDATES),
                    front_offset_weight=DEFAULT_FRONT_OFFSET_WEIGHT,
                    facing_yaw_weight=DEFAULT_FACING_YAW_WEIGHT,
                    n_turn_candidates=None,
                    hover_human_clearance=DEFAULT_HOVER_HUMAN_CLEARANCE,
                    collision_geometry=DEFAULT_IK_COLLISION_GEOMETRY,
                    placement_joint_positions=None,
                    excluded_turns=(),
                    collect=None, exhaustive=False, accept=None,
                    partial_press_max_remaining=None, deadline=None):
    """1 人分の全ての向き x 初期値を、人体と ``collision_pairs`` の自己干渉を回避する
    バッチ IK (jax) で解き、``pick_verified_candidate`` で 1 つ選ぶ。

    ``palm``/``joint_positions`` は前方に平行移動済み。``verification_pairs`` (総当たり) で事後検証する。
    ``collision_pairs`` が None/空なら干渉回避なし (None は事後検証もなし)。
    ``collision_joint_limit_margin_ratio`` はバッチ IK の間だけ適用。``n_turn_candidates`` は解く向きの数。

    ``(picked, collision_ik_time, candidate_selection_time)`` を返す (時間は秒)。
    ``collect``・``exhaustive``・``accept``・
    ``partial_press_max_remaining``・``deadline`` は ``pick_verified_candidate``
    へ渡す。
    """
    seed_arm_pose(robot, robot_arm)
    whole_body = getattr(robot, '{}arm_whole_body'.format(robot_arm))
    move_target = getattr(robot, '{}arm_end_coords'.format(robot_arm))
    rots = palm_to_target_rots(palm, hand, robot_arm)[:n_turn_candidates]
    target_coords = [Coordinates(
        pos=palm_target_position(palm, rot).tolist(), rot=rot)
        for rot in rots]
    # 人体の障害物が無いときは、人体との組 (添字が範囲外になる) を除く。
    effective_collision_pairs = collision_pairs
    effective_self_collision = self_collision
    effective_collision_obstacles = collision_obstacles
    effective_collision_link_list = None
    if not collision_pairs:
        # 干渉回避を切るとヤコビアン法になり人ごとに再コンパイルするので、
        # リンク 1 つだけの自己干渉 (コスト 0) で同じ勾配降下法にする。
        effective_collision_pairs = None
        effective_self_collision = True
        effective_collision_obstacles = []
        effective_collision_link_list = [robot.body_link]
    elif collision_pairs is not None and not collision_obstacles:
        effective_collision_pairs = [
            (link_a, other) for link_a, other in collision_pairs
            if not isinstance(other, int)]
        if not effective_collision_pairs:
            # 空リストだと ValueError になるので自己干渉を無効にする。
            effective_self_collision = False
    else:
        # 差し出された前腕とロボットの手先側のリンクの組を足す。掌・指は組に入れず (事後検証で見る)、前腕は細らせて同じ距離にする。
        forearm = human_obstacle_names().index(
            '{0}Elbow-{0}Wrist'.format(hand))
        effective_collision_obstacles = list(collision_obstacles)
        effective_collision_obstacles[forearm] = \
            offered_hand_penalty_obstacle(
                collision_obstacles[forearm], collision_margin)
        links_by_name = {link.name: link for link in
                         list(robot.link_list)
                         + list(getattr(robot, 'extra_collision_links', []))}
        effective_collision_pairs = list(collision_pairs) + [
            (links_by_name[name.format(robot_arm)], forearm)
            for name in OFFERED_HAND_PENALTY_LINKS
            if name.format(robot_arm) in links_by_name]
    restore_joint_range = restrict_joint_range_margin(
        whole_body.link_list, collision_joint_limit_margin_ratio)
    collision_ik_start = time.time()
    try:
        # 全初期値の解を候補にする (並びは目標優先)。
        angle_vectors, base_poses, success_flags, _ = \
            robot.batch_inverse_kinematics(
                target_coords=target_coords,
                move_target=move_target,
                link_list=whole_body.link_list,
                position_mask=True, rotation_mask=True,
                stop=collision_ik_stop,
                thre=collision_ik_thre,
                rthre=collision_ik_rthre,
                initial_angles='current',
                attempts_per_pose=attempts_per_pose,
                return_all_attempts=True,
                backend='jax',
                use_base='planar', base_limits=base_limits,
                collision_link_list=effective_collision_link_list,
                collision_obstacles=effective_collision_obstacles,
                collision_weight=collision_weight,
                collision_margin=collision_margin,
                self_collision=effective_self_collision,
                collision_pairs=effective_collision_pairs,
                self_collision_weight=self_collision_weight,
                self_collision_margin=self_collision_margin,
                collision_geometry=collision_geometry)
    finally:
        restore_joint_range()
    collision_ik_time = time.time() - collision_ik_start
    effective_verification_pairs = verification_pairs
    if verification_pairs is not None and not collision_obstacles:
        self_pairs = [(link_a, other) for link_a, other in verification_pairs
                      if not isinstance(other, int)]
        effective_verification_pairs = (
            verification_pairs.with_pairs(self_pairs)
            if isinstance(verification_pairs, VerificationPairs)
            else self_pairs)
    candidate_selection_start = time.time()
    picked = pick_verified_candidate(
        robot, success_flags, angle_vectors, base_poses,
        effective_verification_pairs, joint_positions,
        collision_verify_tolerance, robot_arm, palm, hand, rots,
        attempts_per_pose=attempts_per_pose,
        post_process_ik_stop=post_process_ik_stop,
        post_process_thre=post_process_thre,
        post_process_rthre=post_process_rthre,
        post_process_max_candidates=post_process_max_candidates,
        front_offset_weight=front_offset_weight,
        facing_yaw_weight=facing_yaw_weight,
        hover_human_clearance=hover_human_clearance,
        placement_joint_positions=placement_joint_positions,
        excluded_turns=excluded_turns,
        collect=collect, exhaustive=exhaustive, accept=accept,
        partial_press_max_remaining=partial_press_max_remaining,
        deadline=deadline)
    candidate_selection_time = time.time() - candidate_selection_start
    return picked, collision_ik_time, candidate_selection_time


# 押し込み姿勢の肩ヨーの大きさ [deg] がこれを超える解は、肘を外へ大きく回した枝。
# 狭い窓の解がこの枝なら次の窓も解く。
TWISTED_SHOULDER_YAW_DEG = 60.0


def _twisted_shoulder_yaw_deg(robot, robot_arm, angle_vector):
    """``angle_vector`` の肩ヨー [deg] が ``TWISTED_SHOULDER_YAW_DEG`` を超えればその値、収まれば None。"""
    names = [joint.name for joint in robot.joint_list]
    yaw = math.degrees(float(angle_vector[names.index(
        '{}_shoulder_y_joint'.format(robot_arm))]))
    return yaw if abs(yaw) > TWISTED_SHOULDER_YAW_DEG else None


def solve_person_ik_side_by_side(robot, palm, hand, robot_arm,
                                 collision_obstacles, base_limits,
                                 standing_x,
                                 x_margins=DEFAULT_BASE_X_STANDING_MARGINS,
                                 deadline=None, **kwargs):
    """``_solve_person_ik_side_by_side`` を既定の押し込みの形で解き、押し込み後まで解けず
    (``picked`` が None か後処理の結果が None)、低い掌の形で形が変わる向きがあれば
    (``LOW_PALM_PRESS``)、低い掌の形で解き直す。``deadline`` を過ぎていれば解き直さない。
    解き直しで押し込み後まで解ければその結果 (後処理の結果の 'low_palm_press' が True)、解けなければ
    既定の形の結果を返す。時間は両方の合計。返り値は ``_solve_person_ik_side_by_side`` と同じ。
    """
    # 解き直しは既定の形で解いたときと同じ乱数の状態から始める。
    random_state = np.random.get_state()
    with low_palm_press_shape(False):
        first = _solve_person_ik_side_by_side(
            robot, palm, hand, robot_arm, collision_obstacles, base_limits,
            standing_x, x_margins=x_margins, deadline=deadline, **kwargs)
    picked = first[0]
    if picked is not None and picked[3] is not None:
        return first
    rots = palm_to_target_rots(palm, hand, robot_arm)[
        :kwargs.get('n_turn_candidates')]
    if not low_palm_shape_differs(palm, rots):
        return first
    if deadline is not None and time.time() >= deadline:
        print('  [low-palm] 計画の時間の上限を過ぎたため、低い掌の押し込みの形では'
              '解き直しません。')
        return first
    print('  [low-palm] 既定の押し込みの形では押し込み後まで解けなかったため、'
          '低い掌の形 (縦の滑らせ {:.2f} m・浮き {:.2f} m) で解き直します。'.format(
              LOW_PALM_PRESS[1], LOW_PALM_PRESS[2]))
    first_random_state = np.random.get_state()
    np.random.set_state(random_state)
    with low_palm_press_shape(True):
        second = _solve_person_ik_side_by_side(
            robot, palm, hand, robot_arm, collision_obstacles, base_limits,
            standing_x, x_margins=x_margins, deadline=deadline, **kwargs)
    collision_ik_time = first[1] + second[1]
    candidate_selection_time = first[2] + second[2]
    picked = second[0]
    if picked is not None and picked[3] is not None:
        picked[3]['low_palm_press'] = True
        print('  [low-palm] 低い掌の形で押し込み後まで解けました。')
        return (picked, collision_ik_time, candidate_selection_time,
                second[3], second[4])
    print('  [low-palm] 低い掌の形でも押し込み後まで解けませんでした。')
    # 解き直さなかったときと同じ乱数で後を続ける。
    np.random.set_state(first_random_state)
    return (first[0], collision_ik_time, candidate_selection_time,
            first[3], first[4])


def _solve_person_ik_side_by_side(robot, palm, hand, robot_arm,
                                  collision_obstacles, base_limits,
                                  standing_x,
                                  x_margins=DEFAULT_BASE_X_STANDING_MARGINS,
                                  deadline=None, **kwargs):
    """台車の x を ``standing_x ± x_margins`` の窓 (負は絞らない) に狭い順に絞って ``solve_person_ik`` を解き、
    後処理まで解けた最初の結果を返す。肩ヨーがねじれた解なら、次の有限の窓でねじれずに解ければそちらを返す。
    ``deadline`` (``time.time()`` の値) を過ぎたら次の窓を解かない。

    ``(picked, collision_ik_time, candidate_selection_time, base_limits, x_margin)`` を返す
    (時間は合計、窓は採った解のもの)。
    """
    if standing_x is None or not x_margins:
        x_margins = (-1.0,)
    collision_ik_time = candidate_selection_time = 0.0
    # 後処理まで通ってねじれていない解が無ければ、ねじれた解、それも無ければ
    # 最初に見つかった後処理前の解を返す。
    chosen = fallback = twisted = rejected = partial = None
    for i, x_margin in enumerate(x_margins):
        if twisted is not None and x_margin < 0.0:
            break
        if i > 0 and deadline is not None and time.time() >= deadline:
            print('  [base-x] 計画の時間の上限を過ぎたため、立ち位置 ±{} m '
                  '以降の窓は解きません。'.format(
                      x_margin if x_margin >= 0.0 else 'inf'))
            break
        person_base_limits = [restrict_base_x_range_to_human_standing(
            base_limits[0], standing_x, margin=x_margin),
            base_limits[1], base_limits[2]]
        picked, ik_time, selection_time = solve_person_ik(
            robot, palm, hand, robot_arm, collision_obstacles,
            base_limits=person_base_limits, deadline=deadline, **kwargs)
        collision_ik_time += ik_time
        candidate_selection_time += selection_time
        if (picked is not None and picked[3] is not None
                and picked[3].get('partial')):
            # 途中までしか押し込めない。次の窓で最後まで押し込める解を探し、
            # 無ければこれを返す。
            if partial is None:
                partial = (picked, person_base_limits, x_margin)
            print('  [base-x] 立ち位置 ±{} m では押し込みが途中までしか解け'
                  'ませんでした。'.format(
                      x_margin if x_margin >= 0.0 else 'inf'))
            continue
        if (picked is not None and picked[3] is not None
                and picked[3].get('accept_rejected')):
            # 押し込みまで通ったが採否の判定 (accept) に通らなかった。次の窓を試し、
            # どの窓でも通らなければこれを返す。
            if rejected is None:
                rejected = (picked, person_base_limits, x_margin)
            print('  [base-x] 立ち位置 ±{} m では採否の判定に通る候補が'
                  'ありませんでした。'.format(
                      x_margin if x_margin >= 0.0 else 'inf'))
            continue
        if picked is not None and picked[3] is not None:
            yaw = _twisted_shoulder_yaw_deg(robot, robot_arm, picked[1])
            if yaw is None:
                chosen = (picked, person_base_limits, x_margin)
                break
            if twisted is None:
                twisted = (picked, person_base_limits, x_margin)
                print('  [base-x] 立ち位置 ±{} m の解は肩ヨーが {:.0f} 度と'
                      'ねじれているため、次の窓も試します。'.format(
                          x_margin, yaw))
            continue
        if picked is not None and fallback is None:
            fallback = (picked, person_base_limits, x_margin)
        print('  [base-x] 立ち位置 ±{} m では{}後処理まで解けませんでした。'
              .format(x_margin if x_margin >= 0.0 else 'inf',
                      '' if twisted is None else 'ねじれずに'))
    if chosen is None:
        chosen = (twisted or partial or rejected or fallback
                  or (picked, person_base_limits, x_margin))
    picked, person_base_limits, x_margin = chosen
    return (picked, collision_ik_time, candidate_selection_time,
            person_base_limits, x_margin)


def base_movable_region(base_limits):
    """``base_limits`` をワールド座標の台車の可動域の dict にする。"""
    x_range, y_range, yaw_range = base_limits
    return dict(
        x_range=[float(x_range[0]), float(x_range[1])],
        y_range=[float(y_range[0]), float(y_range[1])],
        yaw_range=[float(yaw_range[0]), float(yaw_range[1])],
    )


def _palm_fields(palm):
    """結果 dict に入れる掌の位置・法線 (hover 目標は指先方向にもずれるため掌の向きはこちらを使う)。"""
    return dict(
        palm_position=[float(v) for v in palm['position']],
        palm_normal=[float(v) for v in palm['y_axis']])


def solved_result(robot, robot_arm, target_rot, turn_index,
                  angle_vector, base_pose, base_limits, post_process_result,
                  collision_ik_time, candidate_selection_time, hand, palm):
    """採用した解をロボットに反映して結果 dict を組む (後処理の結果は ``post_process`` キー)。"""
    robot.angle_vector(angle_vector)
    robot.newcoords(base_pose)
    hand_coords = getattr(robot, '{}arm_end_coords'.format(robot_arm))
    yaw, _, _ = matrix2ypr(robot.base_link.worldrot())
    result = dict(
        target=True,
        solved=True,
        turn_deg=turn_candidates_deg(hand, palm)[turn_index],
        target_position=[float(v) for v in
                         palm_target_position(palm, target_rot)],
        target_rot=[[float(v) for v in row] for row in target_rot],
        **_palm_fields(palm),
        hand_position=[float(v) for v in hand_coords.worldpos()],
        hand_rot=[[float(v) for v in row] for row in hand_coords.worldrot()],
        base_position=[float(v) for v in robot.base_link.worldpos()],
        base_yaw=float(yaw),
        base_movable_region=base_movable_region(base_limits),
        joint_names=[j.name for j in robot.joint_list],
        joint_angle_vector=[float(v) for v in robot.angle_vector()],
        collision_ik_time=collision_ik_time,
        candidate_selection_time=candidate_selection_time,
    )
    result['post_process'] = post_process_result
    return result


def unsolved_result(robot, robot_arm, target_rot, base_limits,
                    collision_ik_time, candidate_selection_time, hand, palm):
    """解けなかった人物の結果 dict (種の姿勢、向きは最後の候補)。"""
    seed_arm_pose(robot, robot_arm)
    hand_coords = getattr(robot, '{}arm_end_coords'.format(robot_arm))
    yaw, _, _ = matrix2ypr(robot.base_link.worldrot())
    return dict(
        target=True,
        solved=False,
        turn_deg=turn_candidates_deg(hand, palm)[-1],
        target_position=[float(v) for v in
                         palm_target_position(palm, target_rot)],
        target_rot=[[float(v) for v in row] for row in target_rot],
        **_palm_fields(palm),
        hand_position=[float(v) for v in hand_coords.worldpos()],
        hand_rot=[[float(v) for v in row] for row in hand_coords.worldrot()],
        base_position=[float(v) for v in robot.base_link.worldpos()],
        base_yaw=float(yaw),
        base_movable_region=base_movable_region(base_limits),
        joint_names=[j.name for j in robot.joint_list],
        joint_angle_vector=[float(v) for v in robot.angle_vector()],
        collision_ik_time=collision_ik_time,
        candidate_selection_time=candidate_selection_time,
    )


def not_target_result(offered_hand, reason):
    """IK の対象外の人物の結果 dict (``reason``: 'no_offered_hand'/'no_palm')。"""
    return dict(target=False, solved=False, offered_hand=offered_hand,
                robot_arm=None, not_target_reason=reason)


def load_palm_json(path):
    """``estimate_palm_poses.save_json`` が保存した 1 人分の JSON を読む."""
    with open(path) as f:
        return json.load(f)


def save_json(result, path):
    """IK の結果 dict を JSON として保存する."""
    json_io.save_json(path, result)


iter_palm_files = json_io.iter_json_files
load_skeleton_json = json_io.load_skeleton_json

# バッチ IK のウォームアップ用のダミー掌 (値に意味は無い)。
_WARMUP_PALM = dict(
    position=[0.5, 0.0, 1.0],
    x_axis=[1.0, 0.0, 0.0],
    y_axis=[0.0, 1.0, 0.0],
)


def _warmup_batch_ik(robot, base_limits, ik_kwargs):
    """人物ループの前にダミー目標で ``solve_person_ik`` を解き、jax のコンパイルを済ませる (結果は捨てる)。
    ``ik_kwargs`` は人物ループと同じものを渡すこと (違うと別のコンパイル)。"""
    collision_obstacles = human_body_obstacles({})
    for robot_arm, hand in (('l', 'R'), ('r', 'L')):
        t0 = time.time()
        solve_person_ik(
            robot, _WARMUP_PALM, hand, robot_arm, collision_obstacles,
            base_limits=base_limits, joint_positions={}, **ik_kwargs)
        print('[warmup] {}腕: バッチIKのトレース/コンパイル {:.1f} 秒'
              .format(robot_arm, time.time() - t0))


def main():
    global PRESS_IN_ADVANCE, BOW_WEIGHT, PRESS_IN_LEG_RISE, \
        LEG_RISE_PIN_TOLERANCE, LEG_LOW_SIDE_MARGIN_RATIO
    parser = argparse.ArgumentParser(
        description='掌の位置姿勢 JSON から、手を繋ぐ全身 IK (台車移動を含む) '
                    'を人物ごとに解いて JSON に保存する。')
    parser.add_argument(
        '--input-dir', type=str,
        default=os.path.join(_SYNTHETIC_DIR, 'random_palm_poses'),
        help='掌の位置姿勢 JSON の入力ディレクトリ。')
    parser.add_argument(
        '--output-dir', type=str,
        default=os.path.join(_SYNTHETIC_DIR, 'random_handshake_poses'),
        help='IK の結果 JSON の保存先 (入力と同じファイル名)。')
    parser.add_argument(
        '--attempts-per-pose', type=int,
        default=DEFAULT_ATTEMPTS_PER_POSE,
        help='1 つの目標姿勢に対して振る初期値の数 (既定 {})。'.format(
            DEFAULT_ATTEMPTS_PER_POSE))
    parser.add_argument(
        '--skeleton-dir', type=str,
        default=os.path.join(_SYNTHETIC_DIR, 'random_human_poses'),
        help='骨格 JSON のディレクトリ (--input-dir と同じファイル名で対応)。'
            '人体の障害物を作るのに使う。')
    parser.add_argument(
        '--collision-pairs', type=str,
        default=os.path.join(_THIS_DIR, 'collision_pairs.json'),
        help='干渉回避でチェックする組の JSON (tools/build_collision_pairs.py '
            'が生成)。無ければ干渉回避と事後検証を無効にする (0 組なら干渉'
            '回避だけ無効)。')
    parser.add_argument(
        '--post-process-max-candidates', type=int,
        default=DEFAULT_POST_PROCESS_MAX_CANDIDATES,
        help='事後検証・後処理を試す候補数の上限 (既定・0 以下は無制限)。')
    parser.add_argument(
        '--final-correction-trials', type=int, default=0,
        help='押し込み直前の最終補正を台車のスリップを乱数で与えてこの回数'
            'だけ解き直し、結果の final_correction に記録する (既定 0)。')
    parser.add_argument(
        '--final-correction-slip', type=float, nargs=2, default=[0.03, 3.0],
        metavar=('XY', 'YAW_DEG'),
        help='--final-correction-trials のスリップの範囲 (±XY [m]、'
            '±YAW_DEG [度])。')
    parser.add_argument(
        '--base-x-standing-margins', type=float, nargs='+',
        default=list(DEFAULT_BASE_X_STANDING_MARGINS),
        help='台車の x を人の立ち位置 ±この幅 [m] に絞る。先頭から順に試す。'
            '負は絞らない (既定 {})。'
            .format(' '.join(str(m) for m in DEFAULT_BASE_X_STANDING_MARGINS)))
    parser.add_argument(
        '--front-offset-weight', type=float,
        default=DEFAULT_FRONT_OFFSET_WEIGHT,
        help='候補のコストに足す、台車の人の正面方向へのずれ [m] の重み '
            '(既定 {})。'.format(DEFAULT_FRONT_OFFSET_WEIGHT))
    parser.add_argument(
        '--facing-yaw-weight', type=float,
        default=DEFAULT_FACING_YAW_WEIGHT,
        help='候補のコストに足す、台車の向きのずれ [rad] の重み (既定 {})。'
            .format(DEFAULT_FACING_YAW_WEIGHT))
    # 以下は tools/grid_search_collision_ik.py でパラメータを振るためのもの。
    parser.add_argument(
        '--collision-ik-stop', type=int, default=DEFAULT_COLLISION_IK_STOP,
        help='干渉回避付きバッチ IK の反復回数 (既定 {})。'.format(
            DEFAULT_COLLISION_IK_STOP))
    parser.add_argument(
        '--collision-ik-joint-limit-margin-ratio', type=float,
        default=DEFAULT_COLLISION_IK_JOINT_LIMIT_MARGIN_RATIO,
        help='干渉回避付きバッチ IK だけ関節可動域を上下とも全域幅のこの比率'
            'だけ狭める (既定 {})。'.format(
                DEFAULT_COLLISION_IK_JOINT_LIMIT_MARGIN_RATIO))
    parser.add_argument(
        '--collision-weight', type=float, default=DEFAULT_COLLISION_WEIGHT,
        help='バッチ IK の人体との干渉ペナルティの重み (既定 {})。'.format(
            DEFAULT_COLLISION_WEIGHT))
    parser.add_argument(
        '--collision-margin', type=float, default=DEFAULT_COLLISION_MARGIN,
        help='バッチ IK の人体との干渉ペナルティが効き始める距離 [m] '
            '(既定 {})。'.format(DEFAULT_COLLISION_MARGIN))
    parser.add_argument(
        '--self-collision-weight', type=float, default=None,
        help='バッチ IK の自己干渉ペナルティの重み (既定は '
            '--collision-weight と同じ)。')
    parser.add_argument(
        '--self-collision-margin', type=float,
        default=DEFAULT_SELF_COLLISION_MARGIN,
        help='バッチ IK の自己干渉ペナルティが効き始める距離 [m] (既定 {})。'
            .format(DEFAULT_SELF_COLLISION_MARGIN))
    parser.add_argument(
        '--turn-candidates', type=int, default=None,
        help='バッチに載せる向きの候補数 (turn_candidates_deg の先頭から、'
            '既定は全部の {})。'.format(NUM_TURN_CANDIDATES))
    parser.add_argument(
        '--plan-time-limit', type=float, default=PLAN_TIME_LIMIT,
        help='1 人の計画全体 (IK -> 軌道計画 -> 横並び移動) の時間の上限 '
             '[秒] (実機ノードと同じ、既定 {})。IK はこの時間を過ぎたら次の '
             'x の窓を解かない。0 以下なら上限なし。'.format(PLAN_TIME_LIMIT))
    parser.add_argument(
        '--base-y-half-range', type=float, default=BASE_Y_MOVABLE_HALF_RANGE,
        help='台車の y の可動域の半幅 [m] (既定 {})。'.format(
            BASE_Y_MOVABLE_HALF_RANGE))
    parser.add_argument(
        '--post-process-ik-stop', type=int,
        default=DEFAULT_POST_PROCESS_IK_STOP,
        help='後処理 IK (押し込み・視線) の反復回数の上限 (既定 {})。'.format(
            DEFAULT_POST_PROCESS_IK_STOP))
    parser.add_argument(
        '--post-process-thre', type=float,
        default=DEFAULT_POST_PROCESS_IK_THRE,
        help='後処理 IK の腕の位置の収束閾値 [m] (既定 {})。'.format(
            DEFAULT_POST_PROCESS_IK_THRE))
    parser.add_argument(
        '--post-process-rthre', type=float,
        default=math.degrees(DEFAULT_POST_PROCESS_IK_RTHRE),
        help='後処理 IK の腕の姿勢の収束閾値 [deg] (既定 {:.1f})。'.format(
            math.degrees(DEFAULT_POST_PROCESS_IK_RTHRE)))
    parser.add_argument(
        '--press-in-advance', type=float, default=PRESS_IN_ADVANCE,
        help='押し込みの最終目標を掌の位置からさらにロボットの指先方向へ進める '
            '距離 [m]。hover は変わらない (既定 {})。'.format(PRESS_IN_ADVANCE))
    parser.add_argument(
        '--bow-weight', type=float, default=BOW_WEIGHT,
        help='hover の腰の前傾 [rad] の二乗を候補のコストに足す重み '
            '(0 で無効、既定 {})。'.format(BOW_WEIGHT))
    parser.add_argument(
        '--press-in-leg-rise', choices=PRESS_IN_LEG_RISE_MODES,
        default=PRESS_IN_LEG_RISE,
        help='押し込みで腰を上げるか (strict: 脚を腰が高く'
            'なる側へ動かさない、fallback: 解けないときだけ制限なし、'
            '既定 {})。'.format(PRESS_IN_LEG_RISE))
    parser.add_argument(
        '--leg-low-margin', type=float, default=None,
        help='足首の上限・膝の下限 (腰が低くなる側) を全域幅のこの割合だけ'
            '狭める (既定 {})。'.format(LEG_LOW_SIDE_MARGIN_RATIO))
    parser.add_argument(
        '--leg-rise-allow', type=float, default=None,
        help='strict のとき、押し込みで腰が上がってよい量の目安 [m] (足首・'
            '膝の下限・上限の余裕を 2 倍の [rad] にする。既定 {})。'.format(
                LEG_RISE_ALLOW))
    parser.add_argument(
        '--torso-surface-offset', type=float, default=0.0,
        help='干渉判定用に体幹の関節をカメラから離れる水平方向へずらす距離 '
            '[m]。実カメラの骨格では {} を指定する (既定 0)。'.format(
                DEFAULT_TORSO_SURFACE_OFFSET))
    args = parser.parse_args()
    PRESS_IN_ADVANCE = args.press_in_advance
    BOW_WEIGHT = args.bow_weight
    PRESS_IN_LEG_RISE = args.press_in_leg_rise
    if args.leg_rise_allow is not None:
        LEG_RISE_PIN_TOLERANCE = 2.0 * args.leg_rise_allow
    if args.leg_low_margin is not None:
        LEG_LOW_SIDE_MARGIN_RATIO = args.leg_low_margin

    files = iter_palm_files(args.input_dir)
    if not files:
        print('{} に掌の位置姿勢 JSON が見つかりません。先に '
              'estimate_palm_poses.py を実行してください。'.format(
                  args.input_dir))
        return

    import qprof
    qprof.install()  # MFIX_QPROF のときだけ時間の内訳を測る (無ければ何もしない)
    np.random.seed(0)
    os.makedirs(args.output_dir, exist_ok=True)
    robot = Aero(use_hand=False)
    restrict_elbow_range(robot)
    restrict_leg_range(robot)
    restrict_waist_range(robot)
    restrict_neck_range(robot)
    lock_fixed_joints(robot)
    apply_collision_model(robot)
    apply_hand_box(robot)
    other_hand_points('r')  # 指ありモデルの読み込みを先に済ませる

    collision_pairs = None
    verification_pairs = None
    if os.path.exists(args.collision_pairs):
        collision_pairs = load_collision_pairs(args.collision_pairs, robot)
        print('[collision-pairs] {} 組の干渉ペアを {} から読み込みました。'
              .format(len(collision_pairs), args.collision_pairs))
        # 事後検証は総当たりの組で行う。
        verification_pairs = build_verification_pairs_for_model(robot)
        print('[collision-verify] 事後検証は mixed モデルの {} 組で行います。'
              .format(len(verification_pairs)))
    else:
        print('[collision-pairs] {} が見つからないため、干渉回避 (自己干渉'
              '・人体との干渉の両方) を無効にして IK を解きます。'.format(
                  args.collision_pairs))

    base_limits = [DEFAULT_BASE_X_RANGE,
                   (-args.base_y_half_range, args.base_y_half_range),
                   DEFAULT_BASE_YAW_RANGE]

    # 人物ごとに変わらない solve_person_ik の引数 (warmup と共通)。
    ik_kwargs = dict(
        attempts_per_pose=args.attempts_per_pose,
        collision_weight=args.collision_weight,
        collision_margin=args.collision_margin,
        self_collision=(collision_pairs is not None),
        collision_pairs=collision_pairs,
        self_collision_weight=args.self_collision_weight,
        self_collision_margin=args.self_collision_margin,
        collision_ik_stop=args.collision_ik_stop,
        collision_ik_thre=DEFAULT_COLLISION_IK_THRE,
        collision_ik_rthre=DEFAULT_COLLISION_IK_RTHRE,
        collision_joint_limit_margin_ratio=(
            args.collision_ik_joint_limit_margin_ratio),
        verification_pairs=verification_pairs,
        collision_verify_tolerance=DEFAULT_COLLISION_VERIFY_TOLERANCE,
        post_process_ik_stop=args.post_process_ik_stop,
        post_process_thre=args.post_process_thre,
        post_process_rthre=math.radians(args.post_process_rthre),
        post_process_max_candidates=(
            args.post_process_max_candidates
            if args.post_process_max_candidates
            and args.post_process_max_candidates > 0 else None),
        n_turn_candidates=args.turn_candidates,
        hover_human_clearance=DEFAULT_HOVER_HUMAN_CLEARANCE)

    # IK 対象が 1 人もいなければウォームアップしない。
    has_target = any(
        load_palm_json(path).get('offered_hand') in ('L', 'R')
        for path in files)
    if has_target:
        _warmup_batch_ik(robot, base_limits, ik_kwargs)

    n_solved = 0
    n_total = 0
    n_not_target = 0
    initial_state = robot_state(robot)
    for i, path in enumerate(files):
        # 結果が処理順に依存しないよう、人物ごとにシードとロボットの状態を決め直す。
        np.random.seed(zlib.crc32(os.path.basename(path).encode()))
        restore_robot_state(robot, initial_state)
        out_path = os.path.join(args.output_dir, os.path.basename(path))
        palms = load_palm_json(path)
        human_hand = palms.get('offered_hand')
        palm = palms.get(human_hand) if human_hand in ('L', 'R') else None
        if palm is None:
            reason = ('no_palm' if human_hand in ('L', 'R')
                      else 'no_offered_hand')
            save_json(not_target_result(human_hand, reason), out_path)
            n_not_target += 1
            print('[{}/{}] {} -> {} (not target: {})'.format(
                i + 1, len(files), os.path.basename(path), out_path, reason))
            continue
        robot_arm = DEFAULT_ROBOT_ARM[human_hand]

        # 骨格があれば人物を前方 HUMAN_FRONT_DISTANCE へ平行移動し、身体を
        # 障害物にする (無ければ人体との干渉回避なし)。
        skeleton_path = os.path.join(args.skeleton_dir,
                                     os.path.basename(path))
        if os.path.exists(skeleton_path):
            joint_positions = load_skeleton_json(skeleton_path)
            offset = human_translation_offset(
                joint_positions, front_distance=HUMAN_FRONT_DISTANCE)
            joint_positions = translate_joint_positions(
                joint_positions, offset)
            # 干渉判定用の骨格 (カメラは平行移動後 offset の位置)。
            collision_joints = shift_torso_joints_from_surface(
                joint_positions, offset, args.torso_surface_offset)
            collision_obstacles = (
                [] if collision_pairs is None
                else human_body_obstacles(collision_joints))
            palm = translate_palm(palm, offset)
        else:
            print('  {} に骨格 JSON が無いため、この人物は人体との干渉回避 '
                  'なしで解きます。'.format(skeleton_path))
            collision_obstacles = []
            joint_positions = collision_joints = None

        # 台車の y を差し出した手の側に、yaw を人の正面方向付近に絞る。
        person_base_limits = base_limits
        side_sign = offered_hand_side_sign(
            human_hand, joint_positions, palm)
        if side_sign is not None:
            person_base_limits = [
                base_limits[0],
                restrict_base_y_range_to_hand_side(
                    base_limits[1], side_sign),
                base_limits[2]]

        if joint_positions is not None:
            human_yaw = human_facing_yaw(joint_positions)
            if human_yaw is not None:
                person_base_limits = [
                    person_base_limits[0],
                    person_base_limits[1],
                    restrict_base_yaw_range_to_human_facing(
                        person_base_limits[2], human_yaw)]

        standing_xy = (None if joint_positions is None
                       else human_standing_xy(joint_positions))
        standing_x = None if standing_xy is None else float(standing_xy[0])

        rots = palm_to_target_rots(palm, human_hand, robot_arm)
        # 計画全体の締め切り (実機ノードと同じ。軌道計画以降は
        # plan_handshake_motion.py が IK の時間を引いた残りで解く)。
        deadline = (time.time() + args.plan_time_limit
                    if args.plan_time_limit > 0 else None)
        (picked, collision_ik_time, candidate_selection_time,
         person_base_limits, x_margin) = solve_person_ik_side_by_side(
            robot, palm, human_hand, robot_arm, collision_obstacles,
            person_base_limits, standing_x,
            x_margins=args.base_x_standing_margins,
            front_offset_weight=args.front_offset_weight,
            facing_yaw_weight=args.facing_yaw_weight,
            joint_positions=collision_joints,
            placement_joint_positions=joint_positions, deadline=deadline,
            **ik_kwargs)
        if picked is None:
            result = unsolved_result(
                robot, robot_arm, rots[-1], person_base_limits,
                collision_ik_time, candidate_selection_time, human_hand,
                palm)
        else:
            turn_index, angle_vector, base_pose, post_process_result \
                = picked
            result = solved_result(
                robot, robot_arm, rots[turn_index],
                turn_index, angle_vector, base_pose,
                person_base_limits, post_process_result, collision_ik_time,
                candidate_selection_time, human_hand, palm)
            if (args.final_correction_trials > 0
                    and post_process_result is not None):
                # 共有の np.random を進めないよう別の乱数で。
                result['final_correction'] = simulate_final_correction(
                    robot, robot_arm, result, palm, angle_vector, base_pose,
                    args.final_correction_trials,
                    args.final_correction_slip[0],
                    math.radians(args.final_correction_slip[1]),
                    np.random.RandomState(i))
        result['offered_hand'] = human_hand
        result['robot_arm'] = robot_arm
        result['base_x_standing_margin'] = x_margin
        n_total += 1
        n_solved += int(result['solved'])
        save_json(result, out_path)
        print('[{}/{}] {} -> {} ({}Hand -> {}arm, {})'.format(
            i + 1, len(files), os.path.basename(path), out_path,
            human_hand, robot_arm,
            'solved' if result['solved'] else 'NOT solved'))

    print('{}/{} solved (対象外 {} 人: 掌推定の offered_hand が null 等)。'
          .format(n_solved, n_total, n_not_target))


if __name__ == '__main__':
    main()
