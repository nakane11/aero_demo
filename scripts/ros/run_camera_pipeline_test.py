#!/usr/bin/env python3
# -*- coding:utf-8 -*-

"""実カメラ + ``PeoplePoseEstimator`` の骨格に対し、ARM 後に差し出し手が決まった
瞬間の掌推定・IK・軌道計画を行う対話的な ROS ノード。

IK は指なしロボットで解き、画面の干渉表示は指ありでの事後検証。
``--auto-execute`` なら計画成功時 (干渉検証 OK) に実機を動かす。

Usage
-----
    python3 scripts/ros/run_camera_pipeline_test.py
    python3 scripts/ros/run_camera_pipeline_test.py --save-dir /tmp/camera_handshake_poses
    python3 scripts/ros/run_camera_pipeline_test.py --auto-arm --auto-execute
"""

import argparse
import base64
import collections
import copy
import json
import glob
import hashlib
import math
import multiprocessing
import os
import pickle
import re
import shutil
import subprocess
import sys
import threading
import time
import zlib
from urllib.parse import urlparse

import cv2
import numpy as np

import control_msgs.msg
import rospy
import message_filters
import tf2_ros
import trajectory_msgs.msg
from sensor_msgs.msg import (
    CameraInfo, CompressedImage, Image, JointState, LaserScan)
from std_msgs.msg import String, UInt8MultiArray
from speech_recognition_msgs.msg import SpeechRecognitionCandidates
from std_srvs.srv import Empty, SetBool, Trigger, TriggerResponse

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS_DIR = os.path.dirname(_THIS_DIR)
_PKG_SRC_DIR = os.path.join(_SCRIPTS_DIR, '..', 'src')
if _PKG_SRC_DIR not in sys.path:
    sys.path.insert(0, _PKG_SRC_DIR)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

# GPU メモリの一括確保の失敗ログ (RESOURCE_EXHAUSTED) を出さないため。
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

from aero_demo import xla_flags  # noqa: E402

xla_flags.enable_while_command_buffer()

# jax の永続コンパイルキャッシュ (jax の import より前に設定)。
os.environ.setdefault(
    'JAX_COMPILATION_CACHE_DIR',
    os.path.expanduser('~/.cache/jax_compilation_cache'))
os.environ.setdefault('JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS', '0')
os.environ.setdefault('JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES', '0')

from aero_demo import execution_timing  # noqa: E402
from aero_demo import hand_offer_advice  # noqa: E402
from aero_demo.handshake_stages import (  # noqa: E402
    BACKGROUND_TRANSITION_EARLY, BACKGROUND_TRANSITION_REFINE, STAGE_ARMED,
    STAGE_ARMED_RETRY,
    STAGE_BASE_CORRECTION, STAGE_DONE, STAGE_ERROR, STAGE_GRASP,
    STAGE_HOVER_SETTLE, STAGE_IDLE, STAGE_INITIAL_POSE, STAGE_LEAD_IN,
    STAGE_NOD_WAIT, STAGE_PARTIAL_WAIT, STAGE_PLAN_APPROACH, STAGE_PLAN_IK,
    STAGE_PRESS_IN, STAGE_PRESS_REFINE, STAGE_RELEASE_BACK, STAGE_RESULT,
    STAGE_SPIRAL,
    STAGE_STARTING, STAGE_TRANSITION, STAGE_TRANSITION_WAIT,
    STAGE_WALK_FORWARD, TRANSITION_MIN_SEGMENT_TIME, numbered_title)
from aero_demo import in_motion_correction  # noqa: E402
from aero_demo import json_io  # noqa: E402
from aero_demo import palm_plane_view  # noqa: E402
from aero_demo import skeleton_drawing  # noqa: E402
from aero_demo import viewer_nav  # noqa: E402
from aero_demo.people_pose_estimator import (  # noqa: E402
    FAR_MASK_DEPTH, CameraIntrinsics, PeoplePoseEstimator)
from aero_demo.people_pose_types import INDEX2LIMBNAME  # noqa: E402
from aero_demo import remote_perception  # noqa: E402
from aero_demo import scan_matching  # noqa: E402
from aero_demo import skeleton_filters  # noqa: E402
from aero_demo.ros_camera_utils import (  # noqa: E402
    imgmsg_to_ndarray, lookup_camera_to_base, lookup_frame_position,
    ndarray_to_imgmsg, transform_to_matrix)

import estimate_palm_poses as epp  # noqa: E402
import solve_palm_ik as spik  # noqa: E402
import plan_handshake_motion as phm  # noqa: E402
import no_stop_press as nsp  # noqa: E402
import side_by_side_transition as sbs  # noqa: E402
from handshake_viewer_common import HUMAN_COLLISION_OBSTACLE_COLOR  # noqa: E402
from handshake_viewer_common import apply_robot_pose as apply_result_pose  # noqa: E402,E501
from handshake_viewer_common import apply_waypoint_pose  # noqa: E402
from handshake_viewer_common import build_display_waypoints  # noqa: E402
from handshake_viewer_common import build_press_in_waypoints  # noqa: E402
from handshake_viewer_common import build_robot_collision_overlay  # noqa: E402
from handshake_viewer_common import colliding_link_pairs  # noqa: E402
from handshake_viewer_common import display_transition  # noqa: E402
from handshake_viewer_common import collision_pairs_text as common_collision_pairs_text  # noqa: E402,E501
from handshake_viewer_common import remove_joint_angle_gui  # noqa: E402
from handshake_viewer_common import remove_obstacles_gui  # noqa: E402
from handshake_viewer_common import set_link_visible as common_set_link_visible  # noqa: E402,E501
from handshake_viewer_common import sync_robot_collision_overlay  # noqa: E402
from handshake_viewer_common import transition_waypoints  # noqa: E402
from aero_demo.aero_urdf_setup import load_aero  # noqa: E402
from skrobot.coordinates import Coordinates  # noqa: E402
from skrobot.coordinates.math import matrix2ypr  # noqa: E402
from skrobot.interfaces.ros import AeroROSRobotInterface  # noqa: E402
from skrobot.model import Axis  # noqa: E402
from skrobot.model import LinearJoint  # noqa: E402
from skrobot.models import Aero  # noqa: E402
from skrobot.planner.trajectory_optimization.solvers import (  # noqa: E402
    create_solver)
from skrobot.viewers import ViserViewer  # noqa: E402

INITIAL_POSE_AXIS_LENGTH = 0.2
INITIAL_POSE_AXIS_RADIUS = 0.008

DEFAULT_PLAYBACK_FPS = 40.0  # [waypoint/秒]

# ARM 時に初期姿勢へ戻す時間は、最も大きく動く関節の角度を ARM_INITIAL_POSE_SPEED_DEG
# で割った時間 (ARM_INITIAL_POSE_MIN_TIME〜ARM_INITIAL_POSE_MAX_TIME。動かす間は首の
# 追従が止まるので、初期姿勢の近くにいれば短くする)。15 deg/s なら 10 秒で 150 度。
# どの関節も ARM_INITIAL_POSE_SKIP_DEG 未満なら動かさない。
ARM_INITIAL_POSE_SPEED_DEG = 15.0  # [deg/s]
ARM_INITIAL_POSE_MIN_TIME = 1.0  # [秒]
ARM_INITIAL_POSE_MAX_TIME = 10.0  # [秒]
ARM_INITIAL_POSE_SKIP_DEG = 1.0  # [deg]
# うなずきで下げる首ピッチ角 [deg] (neck_p_joint 既定 25 度から)。
HEAD_NOD_PITCH_DEG = 40.0
HEAD_NOD_MOVE_TIME = 0.5  # [秒] 下げる・戻すそれぞれの時間の下限

# 差し出し手が決まったら待機点を決め、計画は待機点から解く。うなずき始める
# 前 (動く前) に基準スキャンを取り、うなずきで首を戻し始めたら腕を下ろした
# まま台車だけ待機点へ動かす (計画の終わりは待たない)。実行は走っている
# 台車の今の位置・速度から待機点の先の lead-in へつないで差し替え、待機点で
# 減速しない (区間先頭 = 補正の基準は動く前の位置)。台車が待機点で止まる
# のは、止まるまでに計画が終わらなかったときだけ。
# 掌へ向かって直進し (向きは変えない)、掌と人の立ち位置のどちらにも
# PRE_MOVE_STANDOFF より近づかない点 (待機点) へ向かう。
# 接近開始位置の円 (最終台車位置と掌の距離 + 接近の上乗せ 0.3 m、多くは
# 0.7〜0.9 m) の外側。移動量は PRE_MOVE_MAX_DISTANCE、所要時間は
# PRE_MOVE_MAX_TIME で動ける距離まで (腕の動き出しを待たせない)。
PRE_MOVE_STANDOFF = 1.1  # [m]
PRE_MOVE_MAX_DISTANCE = 0.8  # [m]
PRE_MOVE_MAX_TIME = 1.5  # [s]
PRE_MOVE_MIN_DISTANCE = 0.05  # [m] これより短ければ動かさない
PRE_MOVE_SEARCH_STEP = 0.01  # [m]

# 接近の実行中に解く横並び移動 (寄せなし) の時間の上限 [秒]。接近 (約 10 秒)
# の間に解き終えて押し込みの後に使う (押し込みの後までに解けなければ横並びに
# ならずに終える)。
EARLY_APPROACH_TRANSITION_TIME = 8.0

# 押し込み後の姿勢から横並び移動 (寄せまで) を別プロセスで解き直す探索の上限
# [秒] (過ぎたらそれまでの一番良い解)。横並び移動を始める時点で終わっていなけ
# れば待たずに予備 (裏の計画・確保済みの解) を使う。
TRANSITION_RESOLVE_TIME_LIMIT = 6.0

# 接近中の横並び移動が解けなかったときも、押し込みを解き直せたらその姿勢から
# 横並び移動を解き直す (予備が無いので、握った後に最大この時間 [秒] 待つ。
# 待ちは握って待つ時間 SIDE_BY_SIDE_DELAY と重なる)。
TRANSITION_RESOLVE_FALLBACK_WAIT = 4.0

# 差し出しの確定に要る掌の静止時間 [秒]。スコアが OFFER_FAST_STILLNESS_SCORE
# 以上の手は OFFER_FAST_STILLNESS_WINDOW で確定する (閾値ぎりぎりの手は
# epp.STILLNESS_WINDOW のまま)。本物の差し出しの確定時のスコアは多くが 0.8
# 以上、逆の手が一時的に閾値を超えるのは 0.76 以下 (0.3 秒だけにすると誤って
# 確定する)。
OFFER_FAST_STILLNESS_WINDOW = 0.3
OFFER_FAST_STILLNESS_SCORE = 0.8

# 計画の時間の上限 (PLAN_TIME_LIMIT) で切れて実機を動かせなかったときの発話。
SPEECH_TIMEOUT_FAIL_TEXT = ('ごめんなさい、考えるのに時間がかかってしまいました。'
                            'もう一度手を出してください')

# ARMED 中の首の動き (_head_tracking_loop)。人が見えれば光軸を体幹へ向け、
# 見えなければ首ヨーを 0 -> ±HEAD_SCAN_YAW_DEG と往復して探す (端・中央で止まり
# 首ピッチを変えて下も見る)。
HEAD_TRACK_PERIOD = 0.2  # [秒] 首の指令を見直す周期
# 首の追従は ri.angle_vector() (呼んだ時刻より新しい /joint_states を最長 3 秒待つ)
# ではなく、最後に届いた /joint_states を使う。細い回線では届くのが 0.1〜2 秒遅れ、
# 待つと首の指令が止まる。これより古ければ (届いていない) 送らない。
HEAD_JOINT_STATES_MAX_AGE = 1.0  # [秒]
HEAD_TRACK_TARGET_JOINTS = ('Neck', 'RShoulder', 'LShoulder', 'RHip', 'LHip')
# 光軸と体幹のずれがこれ未満なら動かさない (カメラ揺れ防止)。
HEAD_TRACK_DEADBAND_DEG = 8.0
HEAD_TRACK_IK_STOP = 40
HEAD_TRACK_IK_RTHRE = math.radians(2.0)
HEAD_TRACK_SPEED_DEG = 45.0  # [deg/s] 人の方を向くときの首の速さの上限
HEAD_TRACK_MIN_MOVE_TIME = 0.3  # [秒]
HEAD_SCAN_START_DELAY = 2.0  # [秒]
HEAD_SCAN_YAW_DEG = 60.0
# 止まった位置で見る首ピッチの初期角度からの差 [deg] (負が上向き)。
HEAD_SCAN_PITCH_OFFSETS_DEG = (0.0, 15.0)
HEAD_SCAN_DWELL = 1.0  # [秒] 止まった各向きで骨格を検出する時間
HEAD_SCAN_SPEED_DEG = 30.0  # [deg/s] 見渡すときの首の速さ
# 条件付きの見渡し (複数人の見張りがあるとき): 選んだ人が
# しばらく手を出さなければ (条件は MultiPersonWatcher が決める)、首を左右の端へ
# 素早く振って元の人へ戻る (人が見えないときの見渡しより短い、約 5 秒)。
HEAD_GLANCE_YAW_DEG = 60.0  # 端の首ヨー
HEAD_GLANCE_SPEED_DEG = 80.0  # [deg/s]
HEAD_GLANCE_DWELL = 0.6  # [秒] 各端で止まって見る時間
HEAD_GLANCE_BACK_TIME = 1.5  # [秒] 元の人へ戻す時間
# 実行中に顔 (鼻、なければ両耳の中点、体幹) を追う首の動き。見えた位置を odom 系で
# 覚え、見失っても向き続ける。
HEAD_FACE_TRACK_DEADBAND_DEG = 4.0
HEAD_FACE_TRACK_SPEED_DEG = 80.0  # [deg/s] (実機の首ヨーの上限は約 92 deg/s)
# 指令の変化がこれ未満なら送り直さない (毎周期の再送で head_controller のゴールが
# 終わらなくなるため)。
HEAD_TRACK_RESEND_DEG = 0.5
# 実行中の顔・掌の追従で、目標の方位が首ヨーの可動域からこの角度 [度] を超えて
# 外れたら追わない。今の首ヨーと目標の方位の差がこの角度 [度] を超えたら、視線
# IK を方位から解き直す (``_seed_neck_yaw``)。
HEAD_TRACK_YAW_OUT_MARGIN_DEG = 10.0
HEAD_TRACK_RESEED_DEG = 45.0
# 実行中は人の体が近づき、体の一部を人と誤検出して顔が低く出る (高さ 20〜50cm
# ずれる。正常な検出のずれは高さ 11cm・水平 20cm 以内)。実行開始時の顔・体幹から
# これ以上離れた検出は追従の目標に使わない。
HEAD_TRACK_MAX_DZ = 0.15  # [m]
HEAD_TRACK_MAX_DXY = 0.30  # [m]

# トピック・フレーム。
COLOR_TOPIC = '/camera/color/image_raw/decompressed'
DEPTH_TOPIC = '/camera/depth/image_raw/decompressed'
CAMERA_INFO_TOPIC = '/camera/color/camera_info'
JOINT_STATES_TOPIC = '/joint_states'  # 画面のロボットを実機の姿勢で出す関節角
SCAN_TOPIC = '/scan'
ODOM_FRAME = 'odom'
BASE_FRAME = 'base_link'
# 視線 IK のカメラ光軸のフレーム (TF が引けなければ既定値)。
CAMERA_OPTICAL_FRAME = 'camera_color_optical_frame'
ROBOT_HAND_FRAME = 'r_eef_grasp_link'  # 差し出し手の判定の基準にする手先
TF_CACHE_TIME = 30.0  # [秒] tf2 バッファの保持時間 (マシン間の時計ずれ対策)

# 差し出し手の判定 (実カメラ)。スコアの閾値 (合成骨格は epp.OFFER_SCORE_MIN) と、
# 人物からロボット手先までの距離の上限 [m]。
OFFER_SCORE_MIN = 0.65
MAX_PERSON_DISTANCE = 3.0
# 複数人の見張りの PoseLandmarker のモデル (無ければ見張りなし、1 人前提)。
MULTI_PERSON_MODEL = '~/.mediapipe/models/pose_landmarker_lite.task'
# 見張りの候補スコア (0〜1) が MULTI_PERSON_SWITCH_SCORE 以上で、今見ている人より
# MULTI_PERSON_SWITCH_MARGIN 高い状態が MULTI_PERSON_SWITCH_HOLD 秒続いたら切り替える。
MULTI_PERSON_SWITCH_SCORE = 0.5
MULTI_PERSON_SWITCH_MARGIN = 0.25
MULTI_PERSON_SWITCH_HOLD = 0.1  # [秒]

GRASP_CAPTURE_DURATION = 3.0  # [秒] 押し込み後にカメラ画像を保存する時間
SIDE_BY_SIDE_DELAY = 4.0  # [秒] 押し込み終了から横並び移動を始めるまで

# 実機再生時の区間の時間・速度上限 (表示ツールのシミュレーション表示と共有)。
MIN_SEGMENT_TIME = execution_timing.MIN_SEGMENT_TIME
# 待機点へ走っている台車のゴールを差し替えたとき、送らなかった先頭の区間
# (動く前の姿勢 -> 今の姿勢) を記録の上で残す長さ [秒] (添字をずらさないため)。
SPLICE_BOOKKEEPING_TIME = 1e-3
BASE_MAX_VEL = execution_timing.BASE_MAX_VEL
VEL_LIMIT_RATIO = execution_timing.VEL_LIMIT_RATIO

# 干渉 NG の waypoint が全て接近区間のこの割合より後ろなら手の出し方が原因とみなす。
FAILURE_NEAR_HAND_FRACTION = 0.7

# 失敗して ARMED へ戻った後、掌が失敗した計画の掌からこれだけ動く/傾く (連続
# RETRY_MIN_CHANGED_FRAMES フレーム) か見えなくなるまで同じ手の差し出しを受け付けない。
# 失敗の発話中の変化も覚えておき、発話の完了から RETRY_COOLDOWN_AFTER_SPEECH 秒後に受け付ける。
RETRY_MIN_DISPLACEMENT = 0.05
RETRY_MIN_ROTATION_DEG = 20.0
RETRY_MIN_CHANGED_FRAMES = 3
RETRY_LOST_TIME = 0.5
RETRY_COOLDOWN_AFTER_SPEECH = 1.0  # [s]
# 発話の完了待ち。action サーバが無ければ topic で送り、BASE + PER_CHAR × 文字数 [秒]
# 待ったことにする。
SPEECH_SERVER_TIMEOUT = 1.0  # [s]
SPEECH_RESULT_TIMEOUT = 60.0  # [s]
SPEECH_FALLBACK_BASE = 3.0
SPEECH_FALLBACK_PER_CHAR = 0.2
# 実機の sound_play (robotsound_jp) が音声合成に使う VOICEVOX エンジン。実機側の
# 環境変数 VOICEVOX_TEXTTOSPEECH_URL/PORT と同じ (エンジンはこの PC で動かす。
# ロボットからは tailscale で届くので、PC の tailscale の番地)。
VOICEVOX_ENGINE_URL = 'http://100.122.226.14:50021'
VOICEVOX_CHECK_TIMEOUT = 2.0  # [s]
# 声で ARM する (ARM ボタンと同じ)。ros_speech_recognition の認識結果で、IDLE の
# ときに「(エアロ、) 手を繋いで」を聞いたら ARMED にして返事をする。空白・句読点を
# 除いてから「手を繋」か「繋いで」を含むかで判定する (表記の揺れを許す)。名前は
# 問わない (Google の認識では「エアロ」が「エラー」になるか落ち、「手を」も
# 「を」「と」になることがある)。
VOICE_ARM_TOPIC = '/speech_to_text'
VOICE_ARM_REQUEST = re.compile('手を?(繋|つな)|(繋|つな)いで')
VOICE_ARM_IGNORE = re.compile(r'[\s、。,.!！?？]')
VOICE_ARM_REPLY = 'いいよ、手を出してね'
# 音声認識 (ロボットの ros_speech_recognition、常時聞き取り) は声で ARM する IDLE
# のときだけ動かす。動いている間は音が大きくなるたびに音声を Google へ送る
# (ロボットの回線の上りを使い、ロボット自身の発話も拾う)。start を続けて 2 回
# 呼ぶと聞き取りが二重になるので、必ず stop してから呼ぶ。start は周りの音の
# 大きさを測るので約 1 秒かかる。
SPEECH_RECOGNITION_START = '/speech_recognition/start'
SPEECH_RECOGNITION_STOP = '/speech_recognition/stop'
SPEECH_RECOGNITION_WAIT = 5.0  # [s] 起動時にサービスを待つ・終了時に動かし直すのを待つ上限
# 横並びの後、手をつないだまま台車を前へ進める距離と、それにかける最短時間
# (人が付いて歩ける速さにするため)、進む前の発話。
WALK_FORWARD_DISTANCE = 1.5  # [m]
WALK_FORWARD_MIN_TIME = 2.0  # [s]
# 前進前のその場回転 (実行開始時の向きの逆向きへ揃える)。手をつないだ人が
# 付いて回れるよう WALK_TURN_RATE で、WALK_TURN_MIN_TIME〜WALK_TURN_MAX_TIME
# かける。
WALK_TURN_MIN_TIME = 1.0  # [s]
WALK_TURN_MAX_TIME = 3.0  # [s]
WALK_TURN_RATE = math.radians(20.0)  # [rad/s]
WALK_TURN_TOLERANCE = math.radians(1.0)
# 回した後に測り直して回し直す回数の上限 (1 回目を含む)。
WALK_TURN_ATTEMPTS = 2
# 横並び移動が解けなくても押し込んで握れていれば、押し込みの姿勢のまま前進の
# 向きへ回って前進する。腕を前へ出したまま回るので、回す角度がこれ [rad] を
# 超えるときは前進せず手を離して終える (人の腕を大きく振り回さないため)。
WALK_WITHOUT_TRANSITION_MAX_TURN = math.radians(45.0)
SPEECH_WALK_FORWARD_TEXT = '一緒に前に進みましょう'
# 前進の後、手を離して RELEASE_WAIT_TIME 待ち、初期姿勢へ戻しながら
# RELEASE_BACK_DISTANCE 下がる (腕と台車の所要時間は RELEASE_BACK_MIN_TIME 以上)。
RELEASE_WAIT_TIME = 1.0  # [s]
RELEASE_BACK_DISTANCE = 0.5  # [m]
RELEASE_BACK_MIN_TIME = 3.0  # [s]
# 下がった後のお辞儀: waist_p を BOW_WAIST_DEG (正が前屈み) まで傾けて
# BOW_HOLD_TIME 止め、初期姿勢へ戻す。傾ける・戻すはそれぞれ BOW_MOVE_TIME 以上。
BOW_WAIST_DEG = 15.0
BOW_MOVE_TIME = 1.0  # [s]
BOW_HOLD_TIME = 0.5  # [s]
SPEECH_VOICE = '四国めたん-ノーマル'  # sound_play の voice
SPEECH_START_TEXT = '今から行きますね'
SPEECH_DONE_TEXT = 'どうぞ、手を握ってください'
SPEECH_TRANSITION_TEXT = '一緒に横に並びますね'
SPEECH_FAIL_TEXT = 'ごめんなさい、うまく手を出せませんでした'
# 助言が見つからないときに SPEECH_FAIL_TEXT に続ける。
SPEECH_RETRY_TEXT = '手の位置を少し変えて、もう一度差し出してください'
SPEECH_APPROACH_FAIL_TEXT = ('ごめんなさい、近づく道が見つかりませんでした。'
                             'もう一度手を出してください')
SPEECH_TRANSITION_FAIL_TEXT = ('ごめんなさい、横に並ぶ道が見つかりませんでした。'
                               'もう一度手を出してください')
PARTIAL_PRESS_SPEECH = '手を合わせてください'  # 押し込みを途中で止めて手を待つとき
# 発話の言語 (--speech-lang) ごとの sound_play の action/topic・voice・文。
# fail_join は SPEECH_FAIL_TEXT と後に続ける文 (助言など) のつなぎ。
# per_char は action サーバが無いときの待ち時間の見積り (SPEECH_FALLBACK_PER_CHAR)。
# 英語も VOICEVOX (robotsound_jp) で話す。VOICEVOX は辞書に無い英単語を
# アルファベット読みする (hold, walk, together, me, are, mine, let's, i'm, sure,
# couldn't, move, offer、文頭の Sorry など)。1 文の全単語が英語表記のまま読める
# 文は英語表記で書き (末尾のピリオドは付けない)、読めない単語を含む文はすべて
# カタカナで書く (手の出し方の助言も hand_offer_advice でカタカナ)。英語表記は
# 単語ごとに間が空くので、カタカナの文は区切らずにつなげて書き、文の間だけ「。」で
# 区切る。長い続きの中では「ファ」が「フア」、「トゥ」が「トオ」と割れて読まれる
# ことがあるので、割れない言い方・書き方 (to は「トゥー」) を選んだ。どの文も
# VOICEVOX の audio_query の読み・モーラで確認済み。
SPEECH_LANGS = {
    'ja': dict(
        sound_action='robotsound_jp', voice=SPEECH_VOICE,
        per_char=SPEECH_FALLBACK_PER_CHAR, fail_join='。',
        start=SPEECH_START_TEXT, done=SPEECH_DONE_TEXT,
        transition=SPEECH_TRANSITION_TEXT, fail=SPEECH_FAIL_TEXT,
        retry=SPEECH_RETRY_TEXT, approach_fail=SPEECH_APPROACH_FAIL_TEXT,
        transition_fail=SPEECH_TRANSITION_FAIL_TEXT,
        timeout_fail=SPEECH_TIMEOUT_FAIL_TEXT,
        walk_forward=SPEECH_WALK_FORWARD_TEXT, voice_arm_reply=VOICE_ARM_REPLY,
        partial_press=PARTIAL_PRESS_SPEECH),
    'en': dict(
        sound_action='robotsound_jp', voice=SPEECH_VOICE,
        per_char=SPEECH_FALLBACK_PER_CHAR, fail_join='。',
        start='I am coming now',
        # Here you are. Please hold my hand.
        done='ヒアユーアー。プリーズホールドマイハンド',
        transition='レッツスタンドサイドバイサイド',  # Let's stand side by side.
        # 文頭を大文字の Sorry にするとアルファベット読みになる。
        fail='sorry, I can not reach your hand',
        # Please move your hand a little and offer it again.
        retry='プリーズムーブユアハンドアリトルアンドオファーイットアゲイン',
        # Sorry, I couldn't get close. (close は「クローズ」と読まれる)
        approach_fail=('ソーリーアイクドゥントゲットクロース。'
                       'Please give your hand again'),
        transition_fail=('sorry, I can not stand by your side。'
                         'Please give your hand again'),
        # Sorry, it took me too long to think.
        timeout_fail=('ソーリーイットトゥックミートゥーロングトゥーシンク。'
                      'Please give your hand again'),
        # Let's walk forward together.
        walk_forward='レッツウォークフォワードトゥゲザー',
        voice_arm_reply='シュアギブミーユアハンド',  # Sure, give me your hand.
        partial_press='Please put your hand on my hand'),
}
VIEWER_CAMERA_FPS = 5.0  # [Hz] viser の状態パネルに出すカメラ画像の更新頻度
# 差し出した手の掌の法線の、体の内側 (反対の肩の方向、水平) 成分がこれ未満なら掌と甲を
# 取り違えているとみなして裏返す。正しい掌は -0.25 以上、-0.8 未満は裏返った推定。
OUTWARD_PALM_MAX_MEDIAL = -0.5

# 台車をずらした hover の人体距離の検証で試すずらしの縮め方 (_clearance_scale)。
CLEARANCE_SCALES = (1.0, 0.5, 0.25)

# 接近中の再照準 (_retarget_approach)。到着 RETARGET_LEAD_MAX 秒前 (螺旋に入る前なら
# 螺旋の開始) から RETARGET_LEAD_MIN 秒前まで RETARGET_PERIOD 秒ごとに、直近
# RETARGET_WINDOW 秒の掌の検出 (スキャンを順につないだ照合で区間先頭の台車系に置く。
# odom は回転中に実機より 10〜20 度先行する) の中央値が今の目標から
# RETARGET_MIN_SHIFT 以上ずれていれば、残りの台車軌道をその分平行移動する
# (到着の直前まで追うと近距離の誤検出で悪化する)。
RETARGET_PERIOD = 0.5  # [s]
RETARGET_WINDOW = 0.6  # [s]
RETARGET_LEAD_MIN = 1.5  # [s]
# 到着のこの秒数より前には始めない (早い検出はぶれが大きく、行って戻る差し替えが
# 増える)。
RETARGET_LEAD_MAX = 5.0  # [s]
RETARGET_MIN_DETECTIONS = 4
RETARGET_MIN_SHIFT = 0.03  # [m]
RETARGET_MAX_SHIFT = in_motion_correction.MAX_PALM_ERROR  # [m] 計画の掌から
RETARGET_MAX_COUNT = 4  # 1 回の接近で台車ゴールを差し替える回数の上限
# 最新の検出をこの秒数より前に受け取っていたら使わない (壁時計)。
RETARGET_DETECTION_MAX_AGE = 0.5  # [s]
# 検出の撮影時刻と、照合したスキャンの時刻の差の上限。
RETARGET_SCAN_MAX_GAP = 0.2  # [s]
# スキャンを順につなぐ照合 (scan_matching.ScanOdometry) の処理間隔。
SCAN_ODOMETRY_PERIOD = 0.05  # [s]
# スキャンの時刻の odom の TF が届くまで待つ上限。
SCAN_ODOMETRY_TF_WAIT = 0.1  # [s]
# 押し込み前の補正で、順につないだ照合と一度に合わせる照合がこれより食い違えば
# ログに残す (使うのは順につないだ照合)。
SCAN_CHAIN_DISAGREE_DISTANCE = 0.05  # [m]
SCAN_CHAIN_DISAGREE_ANGLE = math.radians(2.0)
# 順につないだ照合が odom の予測で埋めたスキャンがこの数以上続いていたら
# (40 Hz で約 0.25 秒)、押し込み前の補正は一度に合わせる照合 (通れば) を使う。
SCAN_CHAIN_MAX_FALLBACK_RUN = 10

# 押し込み直前の台車の位置補正 (_correct_base_residual)。yaw は補正で収束しない
# ので許容 5° 以内は補正しない (指令 0)。
BASE_CORRECTION_MAX_ATTEMPTS = 2
BASE_CORRECTION_POSITION_TOLERANCE = 0.025  # [m]
BASE_CORRECTION_ANGLE_TOLERANCE = math.radians(5.0)  # [rad]
# /scan 照合による移動量推定 (--base-correction scan)。
SCAN_CAPTURE_TIMEOUT = 0.5  # [s] 呼び出し後に新しいスキャンが届くまで待つ上限
# [s] 基準スキャンを待つ上限。スキャンは差し出しの確定で購読を始めるので、
# 回線越しの購読の立ち上がりを含めて長めに待つ (台車を動かすのは取れてから)。
REF_SCAN_CAPTURE_TIMEOUT = 2.0
SCAN_MAX_RANGE = 10.0  # [m] これより遠い点は使わない
SCAN_HUMAN_EXCLUDE_RADIUS = 0.5  # [m] 人の関節 (xy) 近傍の点は使わない
# 照合結果を採用する品質の下限/上限 (満たさなければ odom で代用)。
SCAN_MIN_INLIER_RATIO = 0.3
SCAN_MIN_INLIERS = 100
SCAN_MAX_RMS = 0.03  # [m]
# odom の停止判定 (_wait_odom_settle)。
ODOM_SETTLE_WINDOW = 0.05  # [s]
ODOM_SETTLE_POSITION = 0.001  # [m]
ODOM_SETTLE_ANGLE = math.radians(0.1)  # [rad]
ODOM_SETTLE_TIMEOUT = 1.0  # [s]
# 押し込み前の補正 1 回の時間 (odom は微動が続くので待ちは短く切る)。
BASE_CORRECTION_MIN_TIME = 0.4  # [s] 補正の移動の下限 (上限速度で延びる)
BASE_CORRECTION_SETTLE_TIMEOUT = 0.25  # [s]
GOAL_STATUS_NAMES = {
    0: 'PENDING', 1: 'ACTIVE', 2: 'PREEMPTED', 3: 'SUCCEEDED', 4: 'ABORTED',
    5: 'REJECTED', 6: 'PREEMPTING', 7: 'RECALLING', 8: 'RECALLED', 9: 'LOST'}
# 腕が指令に追いつくのを待つ (_wait_joint_settle)。
JOINT_SETTLE_HAND_TOLERANCE = 0.01  # [m]
JOINT_SETTLE_TIMEOUT = 1.5  # [s]
JOINT_SETTLE_POLL_PERIOD = 0.05  # [s]

# hover 後の押し込み姿勢の補正 (_refine_press_in)。MediaPipe Hands で手だけ検出し、
# 複数フレームの中央値を使う。差し出し判定時、直近 OFFER_HANDS_WINDOW 秒の Hands の
# 左右判定が過半数食い違えば Holistic も掌甲を取り違えているとみなし掌を裏返す。
OFFER_HANDS_WINDOW = 1.0  # [s]
OFFER_HANDS_MIN_FRAMES = 5
OFFER_HANDS_MAX_DISTANCE = 0.15  # [m] Holistic の掌からの距離

# 差し出された掌に対する計画 (IK -> 軌道計画 -> 横並び移動) 全体の時間の上限
# [s]。超えたら残りの探索をやめ、それまでに解けていなければ失敗としてすぐ
# やり直せるようにする (処理の途中では止めないので少し超えることがある)。
# 合成 (solve_palm_ik.py・plan_handshake_motion.py) と同じ値。
PLAN_TIME_LIMIT = spik.PLAN_TIME_LIMIT
# 計画の時間の上限で切れたことは専用の失敗の原因 (``_failure_cause`` の 'timeout') にし、
# 専用の発話 (SPEECH_TIMEOUT_FAIL_TEXT) をする。

PRESS_IN_REFINE_FRAMES = 3
# hover で押し込みを解き直した後、その区間の自己干渉・人体距離・前腕の距離を計画時と
# 同じ基準で測り、ログに出す (動きは止めない)。
PRESS_IN_REFINE_TIMEOUT = 1.5  # [s]
PRESS_IN_REFINE_MAX_HAND_DISTANCE = 0.25  # [m] 計画時の掌からの距離
# Hands は掌甲を取り違えて法線が反転することがあるので score と法線角の両方で弾く。
PRESS_IN_REFINE_MIN_HAND_SCORE = 0.8
PRESS_IN_REFINE_MAX_NORMAL_ANGLE_DEG = 70.0
# 押し込み直前の補正で、検出し直した掌が計画から水平にこれ以上ずれていたら、
# 腕だけで吸収せず先にその分だけ台車を寄せる。
PRESS_IN_BASE_SHIFT_MIN = nsp.PALM_SHIFT_MIN  # [m]
# hover で止まって台車を直さず、残差を測るだけにして押し込みに織り込む。残差が
# これを超えたら止まって直す (通常の流れ)。
PRESS_IN_FOLD_MAX_POSITION = nsp.FOLD_MAX_POSITION  # [m]
PRESS_IN_FOLD_MAX_ANGLE = nsp.FOLD_MAX_ANGLE  # [rad]
# 止まらない押し込みで台車のずれが織り込める上限を超えたとき、腕を hover で
# 止めずにこの時間 [秒] かけてゆっくり hover へ向かわせ、その間に台車の補正と
# 手の検出し直しを済ませて押し込みへ続ける。
SLOW_HOVER_TIME = 3.0
# 台車の補正が終わった後、手の検出し直し・押し込みの解き直し (実機で 0.5〜1.0
# 秒) の間に腕が hover に着かないよう残す時間 [秒] と、腕がもう hover に着いた
# とみなす残り [秒]。
SLOW_HOVER_REFINE_TIME = 1.2
SLOW_HOVER_MIN_LEFT = 0.05
# 検出した掌に台車を寄せるとき (_shift_base_to_palm)、寄せる移動の後に odom が
# 止まるまでの見込み [秒] (腕が hover に着くのを、移動 + これ +
# SLOW_HOVER_REFINE_TIME まで遅らせる)。
SLOW_HOVER_SHIFT_SETTLE = 0.3
# 押し込みが用意できたとき hover の到着の予定がこれ [秒] より先なら、行き過ぎ
# ない範囲でこの時間で hover へ寄せる (ゆっくり向かい続けて待たない)。
SLOW_HOVER_CATCHUP = 0.8
# 押し込み後の姿勢から解き直した横並び移動の寄せ後の
# 横の距離が、予備 (裏の計画・確保済みの解) よりこれ [m] を超えて遠ければ
# 予備を使う。
RESOLVE_MAX_LATERAL_LOSS = 0.05
# ノードの準備の終わりで、別プロセス (裏の計画) の準備を待つ上限 [秒]。
WORKER_WARMUP_TIMEOUT = 60.0
# 別プロセス (裏の計画) が立ち上げ直後に横並び移動のバッチ IK を準備する腕の順。
WORKER_WARMUP_ARMS = ('l', 'r')
# 接近の軌道の最適化を解く常駐の別プロセスを 1 つずつ立ち上げる腕。
OPTIMIZER_WARMUP_ARMS = ('l', 'r')

# 最後まで押し込める候補が無いとき、押し込みを行けるところまで進めて人の手を
# 待つ (最終目標までの残りが spik.PARTIAL_PRESS_MAX_REMAINING 以内の候補、待つ
# ときは PARTIAL_PRESS_SPEECH を発話)。人の掌がロボットの手先から
# PARTIAL_ARRIVAL_DISTANCE 以内の検出が PARTIAL_ARRIVAL_COUNT 回続いたら手が
# 来たとみなす。狙った掌から PARTIAL_REAIM_MIN_SHIFT 以上離れた検出が
# PARTIAL_REAIM_COUNT 回続いたら、出し直したとみなして今の姿勢から手先を合わせ
# 直す (押し込みの残りの上限 PARTIAL_PRESS_MAX_REMAINING より大きくして、
# ロボットの手へ寄せる動きと区別する)。PARTIAL_PRESS_SPEECH は発話の文と一緒に上で
# 定義する。
PARTIAL_ARRIVAL_DISTANCE = 0.04  # [m]
PARTIAL_ARRIVAL_COUNT = 2
PARTIAL_REAIM_MIN_SHIFT = 0.10  # [m]
PARTIAL_REAIM_COUNT = 2
# 接近の螺旋〜押し込み直前、首は差し出し手の掌を向く。候補は直前位置からこの距離
# 以内・score 以上のみ。
HAND_FOLLOW_MAX_JUMP = 0.25  # [m]
HAND_FOLLOW_MIN_SCORE = PRESS_IN_REFINE_MIN_HAND_SCORE

# 骨格が未検出になってもこの秒数は直前の骨格を表示し続ける (ちらつき防止)。
SKELETON_HOLD_TIMEOUT = 1.0
# 骨格の再描画周期 [秒] (状態変化は即座に反映)。
SKELETON_REDRAW_INTERVAL = 0.5

# 状態パネルのカメラ画像の幅 [px] (初期値・スライダーの範囲) と JPEG 品質。
VIEWER_CAMERA_WIDTH = 400
VIEWER_CAMERA_WIDTH_RANGE = (240, 1280)
VIEWER_CAMERA_JPEG_QUALITY = 70
# 状態パネルの幅のうち画像以外 (余白) [px]。
VIEWER_PANEL_MARGIN = 40


def pre_move_target(palm_xy, human_xy, standoff,
                    max_distance=PRE_MOVE_MAX_DISTANCE):
    """台車を先に動かす待機点 ``[x, y, yaw]`` (今の base_link 系、yaw は 0)。

    掌 ``palm_xy`` へ向かって直進し、掌と人の立ち位置 ``human_xy`` (None なら
    掌だけ) のどちらにも ``standoff`` より近づかない範囲で、最大
    ``max_distance`` 進んだ点 (``PRE_MOVE_SEARCH_STEP`` 刻み)。既に近ければ
    原点 (動かない)。
    """
    step = PRE_MOVE_SEARCH_STEP
    palm_xy = np.asarray(palm_xy[:2], dtype=np.float64)
    norm = float(np.linalg.norm(palm_xy))
    if norm < 1e-6:
        return np.zeros(3)
    direction = palm_xy / norm
    points = [palm_xy]
    if human_xy is not None:
        points.append(np.asarray(human_xy[:2], dtype=np.float64))
    travel = 0.0
    for t in np.arange(step, max_distance + 1e-9, step):
        xy = direction * t
        if any(float(np.linalg.norm(xy - p)) < standoff for p in points):
            break
        travel = float(t)
    xy = direction * travel
    return np.array([xy[0], xy[1], 0.0])


def pre_move_distance_for_time(max_time):
    """1 区間の直進 (``_send_pre_move_after_nod`` と同じ送り方) で ``max_time`` 秒以内に
    動ける距離 [m] (``PRE_MOVE_SEARCH_STEP`` 刻み)。"""
    step = PRE_MOVE_SEARCH_STEP
    distance = 0.0
    while True:
        candidate = distance + step
        sec = sum(execution_timing.limited_time_list(
            None, None, [[candidate, 0.0, 0.0]], [MIN_SEGMENT_TIME]))
        if sec > max_time:
            return distance
        distance = candidate


def pre_move_goal(palm_position, human_xy):
    """差し出しを確定したときに台車を先に動かす待機点 (``pre_move_target``、
    移動量は ``PRE_MOVE_MAX_DISTANCE`` と ``PRE_MOVE_MAX_TIME`` で動ける距離の
    小さい方まで)。"""
    max_distance = min(PRE_MOVE_MAX_DISTANCE,
                       pre_move_distance_for_time(PRE_MOVE_MAX_TIME))
    return pre_move_target(palm_position, human_xy, PRE_MOVE_STANDOFF,
                           max_distance=max_distance)



def collision_pairs_text(colliding):
    """指先まで含めた事後検証であることを示す見出しを付けた干渉ペア表示。"""
    return common_collision_pairs_text(
        colliding, label='表示中の waypoint の事後検証 (指先まで含む)')


def to_json(data):
    # _json_default (下で定義) で numpy の値を素の値にする。
    return json.dumps(data, default=_json_default)


def face_point(joint_positions):
    """骨格の顔の位置 (鼻、なければ両耳の中点、どちらも無ければ None)。"""
    nose = joint_positions.get('Nose')
    if nose is not None:
        return np.asarray(nose, dtype=np.float64)[:3]
    ears = [joint_positions.get(name) for name in ('LEar', 'REar')]
    if all(ear is not None for ear in ears):
        return (np.asarray(ears[0], dtype=np.float64)[:3]
                + np.asarray(ears[1], dtype=np.float64)[:3]) / 2.0
    return None


def project_base_point(frame, point):
    """base_link 系の点をフレームの画像へ投影し ``((u, v), 奥行き[m])`` を
    返す (カメラの後ろなら ``(None, None)``)。"""
    intr = frame['intrinsics']
    p = np.linalg.inv(frame['camera_to_base']) @ np.append(point, 1.0)
    if p[2] <= 0:
        return None, None
    return ((int(intr.fx * p[0] / p[2] + intr.cx),
             int(intr.fy * p[1] / p[2] + intr.cy)), p[2])


def hand_frame_record(frame):
    """``_collect_hand_frames`` の 1 フレームから画像を除いた ``record.json``
    用の内訳 (Hands の検出結果は ``pixels`` も含めて全部残す)。"""
    intr = frame['intrinsics']
    return dict(
        stamp=frame['stamp'],
        camera_to_base=np.asarray(frame['camera_to_base']).tolist(),
        intrinsics=dict(fx=intr.fx, fy=intr.fy, cx=intr.cx, cy=intr.cy),
        hands=frame['hands'])


# 重要なログは print で画面とファイルへ、詳細は log_debug でファイルだけへ。
# 起動ごとに LOG_ROOT/<起動時刻> を作り、LOG_ROOT/latest をそこへ向ける。
LOG_ROOT = '/tmp/run_camera_pipeline_test_logs'
LOG_DIR = LOG_ROOT  # setup_log_dir() で起動ごとのディレクトリに置き換わる
LOG_STARTUP_NAME = 'startup.log'
LOG_PERSON_TEMPLATE = 'person_{:02d}.log'


class _TeeStream(object):
    """標準出力とログファイルの両方に書く (ファイルは行頭に時刻付き)。"""

    def __init__(self, stream, log_file):
        self._stream = stream
        self._log_file = log_file
        self._lock = threading.Lock()
        self._at_line_start = True

    def set_log_file(self, log_file):
        """書き込み先を ``log_file`` に切り替え、前のファイルを閉じる。"""
        with self._lock:
            old = self._log_file
            if not self._at_line_start:
                old.write('\n')
            old.close()
            self._log_file = log_file
            self._at_line_start = True

    def write(self, text):
        with self._lock:
            self._stream.write(text)
            self._write_file(text)
        return len(text)

    def write_file_only(self, text):
        with self._lock:
            self._write_file(text)

    def _write_file(self, text):
        for line in text.splitlines(True):
            if self._at_line_start:
                now = time.time()
                self._log_file.write('{}.{:03d} '.format(
                    time.strftime('%H:%M:%S', time.localtime(now)),
                    int(now * 1000) % 1000))
            self._log_file.write(line)
            self._at_line_start = line.endswith('\n')
        self._log_file.flush()

    def flush(self):
        with self._lock:
            self._stream.flush()
            self._log_file.flush()

    def __getattr__(self, name):
        return getattr(self._stream, name)


class _StderrTee(object):
    """標準エラー (rospy.logwarn・警告・トレースバック) を画面に出しつつ、
    標準出力と同じログファイルへも書く。"""

    def __init__(self, stream, tee_stream):
        self._stream = stream
        self._tee_stream = tee_stream

    def write(self, text):
        self._stream.write(text)
        self._tee_stream.write_file_only(text)
        return len(text)

    def flush(self):
        self._stream.flush()

    def __getattr__(self, name):
        return getattr(self._stream, name)


_tee_stream = None


def setup_log_dir():
    """起動ごとのログディレクトリ (``LOG_ROOT/<起動時刻>``、既存のものは消さない)
    を作り、標準出力をファイルへも書くようにする。ログファイルのパスを返す。"""
    global _tee_stream, LOG_DIR
    LOG_DIR = os.path.join(LOG_ROOT, time.strftime('%Y%m%d_%H%M%S'))
    os.makedirs(LOG_DIR, exist_ok=True)
    latest = os.path.join(LOG_ROOT, 'latest')
    try:
        if os.path.lexists(latest):
            os.remove(latest)
        os.symlink(LOG_DIR, latest)
    except OSError:
        pass
    path = os.path.join(LOG_DIR, LOG_STARTUP_NAME)
    _tee_stream = _TeeStream(sys.stdout, open(path, 'w', encoding='utf-8'))
    sys.stdout = _tee_stream
    # init_node より前に差し替える (rospy は init_node 時の sys.stderr を掴む)。
    sys.stderr = _StderrTee(sys.stderr, _tee_stream)
    return path


def switch_log_file(person):
    """ログの書き込み先を試行 ``person`` のファイルに切り替えてパスを返す。"""
    if _tee_stream is None:
        return None
    path = os.path.join(LOG_DIR, LOG_PERSON_TEMPLATE.format(person))
    _tee_stream.set_log_file(open(path, 'w', encoding='utf-8'))
    return path


def log_debug(text):
    """ログファイルにだけ 1 行書く。"""
    if _tee_stream is not None:
        _tee_stream.write_file_only(text + '\n')



def _json_default(value):
    """numpy の値 (np.bool_ など) を JSON に書ける形にする (ログの 1 行で実行の
    スレッドが落ちないように)。"""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return repr(value)


def log_debug_event(record):
    """デバッグ用 ``{"event": ...}`` を JSON 1 行でログファイルにだけ書く。"""
    log_debug('[debug] ' + json.dumps(record, ensure_ascii=False,
                                      default=_json_default))


def motion_verified(motion):
    """経路計画の区間と lead-in の両方が干渉検証に通っているか。"""
    return bool(motion['verified']) and bool(motion['lead_in_verified'])


def untranslate_result(result, offset):
    """人物を平行移動した仮想座標系の ``result`` を実際の base_link 系へ戻す (破壊的)。"""
    dx, dy = offset
    for key in ('target_position', 'hand_position', 'base_position',
                'palm_position'):
        if key in result and result[key] is not None:
            result[key][0] -= dx
            result[key][1] -= dy
    region = result.get('base_movable_region')
    if region:
        region['x_range'] = [v - dx for v in region['x_range']]
        region['y_range'] = [v - dy for v in region['y_range']]
    post_process = result.get('post_process')
    if post_process:
        for key in ('target_position', 'hand_position', 'base_position',
                    'press_target_position'):
            if key in post_process and post_process[key] is not None:
                post_process[key][0] -= dx
                post_process[key][1] -= dy
        # 押し込み中の台車 [x, y, yaw]。
        for base in post_process.get('press_in_base_path') or []:
            base[0] -= dx
            base[1] -= dy


def untranslate_motion(motion, offset):
    """``motion`` の各 waypoint の台車位置 (横並び移動は人の腕も) を実際の
    base_link 系へ戻す (破壊的)。"""
    dx, dy = offset
    transition = motion.get('transition') or {}
    for wp in (motion['waypoints'] + motion.get('lead_in_waypoints', [])
               + transition.get('waypoints', [])):
        wp['base_position'][0] -= dx
        wp['base_position'][1] -= dy
    arms = [wp.get('human_arm') for wp in transition.get('waypoints', [])]
    for arm in [transition.get('press_arm')] + arms:
        if not arm:
            continue
        for key in ('elbow', 'wrist', 'palm_position'):
            if arm.get(key) is not None:
                arm[key][0] -= dx
                arm[key][1] -= dy


def log_transition_event(attempt, transition):
    """横並び移動 (寄せなし) の計画の結果を画面とログに出す。"""
    print('[transition] 試行{}: 横並び移動 {}'.format(
        attempt, sbs.transition_summary(transition)))
    log_debug_event(dict(
        event='transition', person=attempt,
        verified=transition['verified'],
        fraction=transition['fraction'],
        x_margin=transition['x_margin'],
        placement_before=transition['placement_before'],
        placement_after=transition['placement_after'],
        reason=transition['reason'],
        compute_time=transition['compute_time']))


class _DeferredSolver(object):
    """軌道最適化のソルバーを包み、裏の準備が終わるまで ``solve`` だけを待たせる
    (準備していなければ待たない)。"""

    def __init__(self, solver):
        self._solver = solver
        self._ready = threading.Event()
        self._ready.set()
        self._remote = None

    def set_pending(self):
        self._ready.clear()

    def set_ready(self):
        self._ready.set()

    def set_remote(self, remote):
        """接近の軌道の最適化を ``remote`` (``RemoteOptimizer``) で解く。"""
        self._remote = remote

    def _wait(self):
        if not self._ready.is_set():
            t0 = time.time()
            print('[motion] 軌道最適化の準備が終わるのを待っています...')
            self._ready.wait()
            print('[motion] 軌道最適化の準備を {:.1f} 秒待ちました。'.format(
                time.time() - t0))

    def solve(self, *args, **kwargs):
        self._wait()
        return self._solver.solve(*args, **kwargs)

    def optimize_approach(self, robot, robot_arm, joint_positions,
                          offered_hand, initial_traj):
        """接近の軌道の最適化 (``phm.optimize_approach``)。別プロセス
        (``set_remote``) があればそこで解き、無い・落ちた・失敗したらこの
        プロセスで解く。"""
        if self._remote is not None:
            out = self._remote.optimize_approach(
                robot, robot_arm, joint_positions, offered_hand, initial_traj)
            if out is not None:
                return out
        self._wait()
        return phm.optimize_approach(
            robot, robot_arm, joint_positions, offered_hand, initial_traj,
            self._solver)

    def __getattr__(self, name):
        return getattr(self._solver, name)


def _palm_seed(palm):
    """掌 (位置・軸) から決める numpy の乱数の種 (0.1 mm・1e-4 に丸めた値の crc32)。"""
    values = [v for name in ('position', 'x_axis', 'y_axis')
              for v in (palm.get(name) or [])]
    # + 0.0 で丸めた -0.0 を 0.0 にそろえる。
    return zlib.crc32((np.round(np.asarray(values, dtype=np.float64), 4) + 0.0).tobytes())


def _optimizer_worker_main(robot_arm, conn):
    """腕 ``robot_arm`` の接近の軌道の最適化 (jaxls) を解く常駐の別プロセスの本体
    (spawn)。本体で準備すると jaxls のトレースが GIL を握ってノードが止まり、
    別プロセスで準備しても本体ではトレース (1 腕約 18 秒) が要るので、準備した
    このプロセスで解く。

    立ち上げたらその腕を準備して ('ready', 秒) を返す。その後に受けるもの
    (``conn``): ('solve', job_id, 関節角, 人の骨格, 差し出した手, 初期軌道)、
    ('quit',)。返すもの: ('done', job_id, 軌道, コスト)、('error', job_id, 説明)。
    """
    import qprof
    qprof.install()  # MFIX_QPROF のときだけ (無ければ何もしない)
    t0 = time.time()
    planner = HandshakePlanner(child=True)
    robot = planner.robot
    phm.arms_down_angles(robot, robot.joint_list)
    planner.warmup(arms=(robot_arm,))
    conn.send(('ready', time.time() - t0))
    while True:
        try:
            message = conn.recv()
        except (EOFError, OSError):
            break
        if message[0] == 'quit':
            break
        _, job_id, angle_vector, joint_positions, offered_hand, initial_traj = \
            message
        try:
            robot.newcoords(Coordinates())
            robot.base_link.newcoords(Coordinates())
            robot.angle_vector(angle_vector)
            trajectory, cost = phm.optimize_approach(
                robot, robot_arm, joint_positions, offered_hand, initial_traj,
                planner._real_solver)
            conn.send(('done', job_id, np.asarray(trajectory), float(cost)))
        except Exception as e:  # noqa: BLE001 (本体が自分で解き直す)
            conn.send(('error', job_id, '{}: {}'.format(type(e).__name__, e)))
    qprof.dump()  # multiprocessing の子は atexit を通らない


class OptimizerWorker(object):
    """``_optimizer_worker_main`` の別プロセス (腕 1 つ) を持ち、最適化を頼んで
    待つ。``on_ready(worker, ok)`` は準備が終わった (ok) か、準備の前に落ちた
    ときに読み取りのスレッドから呼ぶ。"""

    def __init__(self, robot_arm, on_ready=None):
        context = multiprocessing.get_context('spawn')
        self._conn, child = context.Pipe()
        self.robot_arm = robot_arm
        self._process = context.Process(
            target=_optimizer_worker_main, args=(robot_arm, child),
            name='optimizer-{}'.format(robot_arm), daemon=True)
        self.start_time = time.time()
        self._process.start()
        child.close()
        self._on_ready = on_ready
        self.ready = False
        self._cond = threading.Condition()
        self._results = {}   # job_id -> message
        self._next_id = 0
        self._dead = False
        self._solve_lock = threading.Lock()
        threading.Thread(target=self._read,
                         name='optimizer-{}-read'.format(robot_arm),
                         daemon=True).start()

    def alive(self):
        return self._process.is_alive() and not self._dead

    def _read(self):
        while True:
            try:
                message = self._conn.recv()
            except (EOFError, OSError):
                with self._cond:
                    self._dead = True
                    self._cond.notify_all()
                if not self.ready and self._on_ready is not None:
                    self._on_ready(self, False)
                return
            if message[0] == 'ready':
                self.ready = True
                if self._on_ready is not None:
                    self._on_ready(self, True)
                continue
            with self._cond:
                self._results[message[1]] = message
                self._cond.notify_all()

    def solve(self, angle_vector, joint_positions, offered_hand, initial_traj):
        """最適化を頼んで待ち、``(trajectory, cost)`` を返す (準備中なら準備の後に
        解かれる)。別プロセスが落ちた・失敗したら None。"""
        with self._solve_lock:
            with self._cond:
                if self._dead:
                    return None
                self._next_id += 1
                job_id = self._next_id
            try:
                self._conn.send((
                    'solve', job_id, np.asarray(angle_vector, dtype=np.float64),
                    joint_positions, offered_hand, np.asarray(initial_traj)))
            except (OSError, ValueError):
                return None
            with self._cond:
                while job_id not in self._results and not self._dead:
                    self._cond.wait(0.1)
                message = self._results.pop(job_id, None)
        if message is None:
            return None
        if message[0] == 'error':
            print('[motion] 軌道最適化の別プロセス ({}腕) が失敗しました ({})。'
                  'このプロセスで解きます。'.format(self.robot_arm, message[2]))
            return None
        return message[2], message[3]


class RemoteOptimizer(object):
    """腕ごとの ``OptimizerWorker`` で接近の軌道の最適化を解く
    (``_DeferredSolver.set_remote`` に渡す)。腕ごとに並べて準備するので、
    両腕の準備は 1 腕分の時間で済む。"""

    def __init__(self, arms=None):
        self._t0 = time.time()
        arms = tuple(arms or OPTIMIZER_WARMUP_ARMS)
        self._lock = threading.Lock()
        self._pending = set(arms)
        self._failed = []
        self.workers = {arm: OptimizerWorker(arm, self._on_ready)
                        for arm in arms}

    def _on_ready(self, worker, ok):
        with self._lock:
            self._pending.discard(worker.robot_arm)
            if not ok:
                self._failed.append(worker.robot_arm)
            done = not self._pending
        if ok:
            log_debug('[warmup] 軌道最適化の別プロセス ({}腕) の準備が立ち上げから '
                      '{:.1f} 秒で済みました。'.format(
                          worker.robot_arm, time.time() - worker.start_time))
        if not done:
            return
        if self._failed:
            print('[warmup] 軌道最適化の別プロセス ({}腕) が準備の前に終了しました。'
                  'その腕はこのプロセスで解きます。'.format(
                      '・'.join(self._failed)))
        else:
            print('[warmup] 軌道最適化の準備が別プロセスで完了しました '
                  '({:.1f} 秒)。'.format(time.time() - self._t0))

    def optimize_approach(self, robot, robot_arm, joint_positions,
                          offered_hand, initial_traj):
        """``robot`` の今の関節角 (台車は原点) で ``robot_arm`` の別プロセスに
        解かせ、``(trajectory, cost)`` を返す (使えなければ None)。"""
        worker = self.workers.get(robot_arm)
        if worker is None or not worker.alive():
            return None
        t0 = time.time()
        waiting = not worker.ready
        if waiting:
            print('[motion] 軌道最適化の別プロセス ({}腕) の準備が終わるのを'
                  '待っています...'.format(robot_arm))
        out = worker.solve(robot.angle_vector(), joint_positions, offered_hand,
                           initial_traj)
        log_debug('[motion] 軌道最適化を別プロセス ({}腕) で {:.1f} 秒で'
                  '解きました{}。'.format(robot_arm, time.time() - t0,
                                       ' (準備の待ちを含む)' if waiting else ''))
        return out


# 軌道最適化の準備の子プロセスは hover の IK を解かず、前の起動で同じ子が解いた押し込み
# 姿勢 (handshake) をファイルから読む。軌道最適化の形は姿勢に依らないので、姿勢は
# 永続キャッシュを温めるための入力にすぎない。鍵 (scripts と src/aero_demo のコード・
# 干渉ペア・jax/jaxlib/skrobot の版と skrobot のコード・装置) が変わったら
# 解き直して保存する。
def _warmup_pose_path(robot_arm):
    """子プロセスの warmup の押し込み姿勢のファイル (鍵が名前)。永続キャッシュの
    場所が決まっていなければ None。"""
    cache_dir = os.environ.get('JAX_COMPILATION_CACHE_DIR')
    if not cache_dir:
        return None
    import jax
    import jaxlib
    import skrobot
    skrobot_dir = os.path.dirname(os.path.abspath(skrobot.__file__))
    files = sorted(
        glob.glob(os.path.join(_SCRIPTS_DIR, '*.py'))
        + glob.glob(os.path.join(_PKG_SRC_DIR, 'aero_demo', '*.py'))
        + [os.path.abspath(__file__)])
    skrobot_files = sorted(glob.glob(
        os.path.join(skrobot_dir, '**', '*.py'), recursive=True))
    digest = hashlib.sha256()
    for root, paths in ((_SCRIPTS_DIR, files), (skrobot_dir, skrobot_files)):
        for path in paths:
            digest.update(os.path.relpath(path, root).encode())
            with open(path, 'rb') as f:
                digest.update(hashlib.sha256(f.read()).digest())
    if os.path.exists(phm.DEFAULT_COLLISION_PAIRS_PATH):
        with open(phm.DEFAULT_COLLISION_PAIRS_PATH, 'rb') as f:
            digest.update(hashlib.sha256(f.read()).digest())
    digest.update(json.dumps(dict(
        arm=robot_arm,
        versions=dict(jax=jax.__version__, jaxlib=jaxlib.__version__,
                      skrobot=getattr(skrobot, '__version__', None)),
        platform=jax.default_backend()),
        sort_keys=True, default=str).encode())
    base = os.path.abspath(cache_dir).rstrip(os.sep)
    return os.path.join(base + '_warmup_pose', digest.hexdigest() + '.pkl')


def _load_warmup_pose(path):
    try:
        with open(path, 'rb') as f:
            return pickle.load(f)
    except (OSError, pickle.UnpicklingError, EOFError):
        return None


def _save_warmup_pose(path, handshake):
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = '{}.{}.tmp'.format(path, os.getpid())
        with open(tmp, 'wb') as f:
            pickle.dump(handshake, f)
        os.replace(tmp, path)
    except OSError as e:
        print('[warmup] 押し込み姿勢を保存できませんでした: {!r}'.format(e))


def _final_lateral(transition):
    """横並び移動の計画の終点 (寄せの後) の人との横の距離 [m] (無ければ None)。"""
    laterals = (transition or {}).get('laterals') or []
    if laterals:
        return float(laterals[-1])
    approach = (transition or {}).get('approach') or {}
    value = approach.get('lateral_after')
    return None if value is None else float(value)


def _resolve_transition(robot, planner, job, stop):
    """押し込みを解き直した後の姿勢から、横並び移動 (寄せまで、掌の向きは
    全部) を解き直す。

    ``job`` は裏の計画の job (人の骨格などは平行移動した系) に、押し込みの
    終点の関節角 ``press_joints`` ({関節名: 角度})・台車 ``press_base``
    (計画の系の ``[x, y]``)・``press_yaw``・探索の上限 ``time_limit`` [秒] を
    足したもの。押し込み姿勢 ``post`` の関節角・台車を置き換え、押し込み目標
    (人の掌を逆算する元) をその姿勢の手先にする。"""
    post = copy.deepcopy(job['post'])
    offset = job['offset']
    joints = job['press_joints']
    post['joint_angle_vector'] = [
        float(joints.get(name, angle))
        for name, angle in zip(post['joint_names'],
                               post['joint_angle_vector'])]
    post['base_position'] = [float(job['press_base'][0]) + offset[0],
                             float(job['press_base'][1]) + offset[1], 0.0]
    post['base_yaw'] = float(job['press_yaw'])
    sbs._place(robot, post['joint_angle_vector'],
               [post['base_position'][0], post['base_position'][1],
                post['base_yaw']])
    end = getattr(robot, '{}arm_end_coords'.format(job['robot_arm']))
    post['target_position'] = post['hand_position'] = [
        float(v) for v in end.worldpos()]
    post['target_rot'] = post['hand_rot'] = end.worldrot().tolist()
    sbs._STOP.event = stop
    try:
        return sbs.plan_transition(
            robot, job['robot_arm'], job['hand'], post, job['turn_deg'],
            job['translated_joints'], job['collision_joints'],
            planner.verification_pairs, planner.collision_pairs,
            planner.base_limits, approach=True, alt_arms=False,
            time_limit=job['time_limit'], hint=job.get('hint'))
    finally:
        sbs._STOP.event = None


def _transition_worker_main(conn, stop):
    """裏の計画 (横並び移動の寄せ ``refine_transition``) を解く別プロセスの
    本体 (spawn)。実機ノードのスレッドで解くと GIL の取り合いで 2〜3 倍
    遅くなるため。

    立ち上げたらすぐ左右の腕の横並び移動のバッチ IK を準備し (本体を待たない)、
    腕ごとに ('warmed', 秒) を返す。その後に受けるもの (``conn``):
    ('job', job_id, job)、('quit',)。``job['kind']`` が 'resolve' なら
    押し込み後の姿勢からの解き直し (``_resolve_transition``)、それ以外は
    裏の計画 (寄せ)。返すもの: ('refine', job_id, transition)、
    ('stopped', job_id)、('error', job_id, 説明)。``stop``
    (multiprocessing.Event) が立つと今の計算を打ち切る (次の job で下ろす)。
    """
    # 寄せ用の別モデルは作らず robot を使う。
    planner = HandshakePlanner(child=True)
    robot = planner.robot
    spik.attach_camera_optical_coords(robot)
    phm.arms_down_angles(robot, robot.joint_list)
    # このプロセスの準備の後の状態を取り、計画ごとの始めに戻す (結果が前の
    # 計画の角度・リンクの座標の丸めの履歴によらないように)。
    initial_state = spik.robot_state(robot)
    # 種は初期姿勢でよい (warmup_batch_ik は種の手先を目標にするので必ず解ける)。
    seed_av = robot.angle_vector().copy()
    robot_arm_to_hand = {arm: hand
                         for hand, arm in spik.DEFAULT_ROBOT_ARM.items()}
    for robot_arm in WORKER_WARMUP_ARMS:
        t0 = time.time()
        state = np.random.get_state()
        np.random.seed(HandshakePlanner._WARMUP_SEED)
        try:
            sbs.warmup_batch_ik(robot, robot_arm, robot_arm_to_hand[robot_arm],
                                seed_av, planner.collision_pairs,
                                planner.base_limits)
        finally:
            np.random.set_state(state)
        spik.restore_robot_state(robot, initial_state)
        conn.send(('warmed', time.time() - t0))
    initial_state = spik.robot_state(robot)
    while True:
        try:
            message = conn.recv()
        except (EOFError, OSError):
            return
        kind = message[0]
        if kind == 'quit':
            return
        _, job_id, job = message
        stop.clear()
        spik.restore_robot_state(robot, initial_state)
        try:
            if job.get('kind') == 'early':
                # 接近中に解く横並び移動 (寄せなし)。平行移動した系の
                # まま返す (親が裏の計画の job に使ってから戻す)。
                sbs._STOP.event = stop
                try:
                    transition = sbs.plan_transition(
                        robot, job['robot_arm'], job['hand'], job['post'],
                        job['turn_deg'], job['translated_joints'],
                        job['collision_joints'], planner.verification_pairs,
                        planner.collision_pairs, planner.base_limits,
                        approach=False, time_limit=job['time_limit'])
                finally:
                    sbs._STOP.event = None
                conn.send(('refine', job_id, transition))
                continue
            if job.get('kind') == 'resolve':
                transition = _resolve_transition(robot, planner, job, stop)
            else:
                transition = sbs.refine_transition(
                    robot, job['robot_arm'], job['hand'], job['post'],
                    job['turn_deg'], job['translated_joints'],
                    job['collision_joints'], planner.verification_pairs,
                    planner.collision_pairs, planner.base_limits,
                    job['secured'], stop=stop)
            untranslate_motion(dict(waypoints=[], transition=transition),
                               job['offset'])
            conn.send(('refine', job_id, transition))
        except sbs.TransitionStopped:
            conn.send(('stopped', job_id))
        except Exception as e:  # noqa: BLE001 (親は確保済みの解で動ける)
            conn.send(('error', job_id,
                       '{}: {}'.format(type(e).__name__, e)))


class TransitionWorker(object):
    """``_transition_worker_main`` の別プロセスを持ち、計画を頼んで待つ。
    1 度に動く計算は 1 つ (後から頼んだものは前のものが終わるまで待つ)。"""

    def __init__(self):
        context = multiprocessing.get_context('spawn')
        self._conn, child = context.Pipe()
        self._stop = context.Event()
        self._process = context.Process(
            target=_transition_worker_main, args=(child, self._stop),
            name='transition-worker', daemon=True)
        self._start_time = time.time()
        self._process.start()
        child.close()
        self._cond = threading.Condition()
        self._results = {}   # job_id -> message
        self._next_id = 0
        self._running = None
        self._send_lock = threading.Lock()
        self.warmup_time = 0.0
        self.warmed = 0          # 終わった準備 (腕ごとの 'warmed') の数
        threading.Thread(target=self._read, name='transition-worker-read',
                         daemon=True).start()

    def alive(self):
        return self._process.is_alive()

    def _read(self):
        while True:
            try:
                message = self._conn.recv()
            except (EOFError, OSError):
                with self._cond:
                    self._results[None] = ('dead',)
                    self._cond.notify_all()
                return
            with self._cond:
                if message[0] == 'warmed':
                    self.warmup_time += message[1]
                    self.warmed += 1
                    log_debug('[warmup] 別プロセス: 横並び移動のバッチ IK '
                              '{:.1f} 秒 (立ち上げから {:.1f} 秒)'.format(
                                  message[1], time.time() - self._start_time))
                else:
                    # refine・stopped・error はどれも job の最後。
                    self._results[message[1]] = message
                    if self._running == message[1]:
                        self._running = None
                self._cond.notify_all()

    def _send(self, message):
        with self._send_lock:
            self._conn.send(message)

    def wait_warmup(self, timeout):
        """立ち上げ直後の準備 (``WORKER_WARMUP_ARMS``) が全部終わるまで待つ
        (終わっていれば True)。最初の人の計画と CPU を取り合わないように、
        ノードの準備の終わりで待つ。"""
        deadline = time.time() + timeout
        with self._cond:
            while self.warmed < len(WORKER_WARMUP_ARMS):
                if None in self._results or time.time() >= deadline:
                    return False
                self._cond.wait(0.1)
        return True

    def submit(self, job):
        """``job`` (横並び移動の寄せ・接近中の計画・解き直しの仕事) を頼み、
        番号を返す。前に頼んだ計算が動いていれば止める。"""
        with self._cond:
            self._next_id += 1
            job_id = self._next_id
            if self._running is not None:
                self._stop.set()
            self._running = job_id
        self._send(('job', job_id, job))
        return job_id

    def cancel(self, job_id):
        """``job_id`` がまだ動いていれば止める。"""
        with self._cond:
            if self._running == job_id:
                self._stop.set()

    def wait(self, job_id, stop=None, timeout=None):
        """``job_id`` の知らせ ('refine'・'stopped'・'error') を待って返し、
        控えから消す。``stop`` (threading.Event) が立つか ``timeout`` 秒
        過ぎたら None。"""
        deadline = None if timeout is None else time.time() + timeout
        with self._cond:
            while True:
                message = self._results.pop(job_id, None)
                if message is not None:
                    return message
                if None in self._results:
                    return ('error', job_id, '別プロセスが終了した')
                if stop is not None and stop.is_set():
                    return None
                remaining = (0.05 if deadline is None
                             else min(0.05, deadline - time.time()))
                if remaining <= 0:
                    return None
                self._cond.wait(remaining)


class HandshakePlanner(object):
    """差し出された掌に対する IK -> 軌道計画 -> 横並び移動の計画。

    カメラ・画面・実機に依存せず、実機ノードと ``resolve_saved_trials.py`` が
    共有する。IK で ``self.robot`` の姿勢が書き換わる。
    """

    _WARMUP_PALM = dict(
        position=[0.5, 0.0, 1.0],
        x_axis=[1.0, 0.0, 0.0],
        y_axis=[0.0, 1.0, 0.0],
    )

    # ウォームアップ中だけ固定する numpy の乱数シード。
    _WARMUP_SEED = 0

    def __init__(self, child=False):
        # 別プロセスの子 (裏の計画・軌道最適化の準備) 用: 寄せ用の別モデルを
        # 作らず (plan は使えない)、warmup は軌道最適化だけを準備する。
        self.child = child
        # plan の各計算の開始時に説明文で呼ぶ (画面の状態表示用) or None。
        self.on_stage = None
        self.robot, self.verification_pairs = self._build_robot_and_pairs()
        self.motion_verification_pairs = self.verification_pairs
        self._fk_robot()  # 計画の途中で作ると時間の上限に響くので先に作る
        # JIT キャッシュのためノードの寿命で使い回す。
        self._real_solver = create_solver(
            'jaxls', max_iterations=phm.DEFAULT_MAX_ITERATIONS, verbose=False)
        self.solver = _DeferredSolver(self._real_solver)
        pairs_path = phm.DEFAULT_COLLISION_PAIRS_PATH
        self.collision_pairs = None
        if os.path.exists(pairs_path):
            self.collision_pairs = spik.load_collision_pairs(
                pairs_path, self.robot)
            log_debug('[collision-pairs] {} 組を読み込みました。'.format(
                len(self.collision_pairs)))
        else:
            print('[collision-pairs] {} が見つからないため、干渉回避なしで '
                  '解きます。'.format(pairs_path))
        self.base_limits = [tuple(spik.DEFAULT_BASE_X_RANGE),
                            tuple(spik.DEFAULT_BASE_Y_RANGE),
                            tuple(spik.DEFAULT_BASE_YAW_RANGE)]
        # 裏の計画を解く別プロセス (start_worker で始める、None ならスレッド)。
        self.worker = None
        # 寄せ用の別モデル (IK で姿勢を書き換えるので共有できない)。別プロセス
        # が終了したときの代わりにも使う。
        self.refine_robot = None
        if not child:
            self.refine_robot, self.refine_verification_pairs = \
                self._build_robot_and_pairs()
            self.refine_collision_pairs = (
                None if self.collision_pairs is None
                else spik.load_collision_pairs(pairs_path, self.refine_robot))

    @staticmethod
    def start_background(background_optimizer):
        """別プロセス (裏の計画の ``TransitionWorker`` と、
        ``background_optimizer`` なら腕ごとの軌道最適化の ``RemoteOptimizer``)
        を立ち上げて dict(worker=, optimizer=) を返す。どれも立ち上げに約 7 秒
        かかるので、ノードは骨格推定・計画用のモデルを作る前に呼び、戻り値を
        ``start_worker``・``warmup`` に渡す。"""
        return dict(
            worker=TransitionWorker(),
            optimizer=RemoteOptimizer() if background_optimizer else None)

    def start_worker(self, worker=None):
        """裏の計画 (寄せ) を解く別プロセスを使う。``worker`` は
        ``start_background`` で立ち上げたもの (None ならここで立ち上げる)。
        ``warmup`` より前に呼ぶ (別プロセスがあれば本体は横並び移動の
        バッチ IK を準備しない)。"""
        self.worker = worker if worker is not None else TransitionWorker()
        print('[transition] 裏の計画 (寄せ) を別プロセスで解きます。')

    def _worker_ok(self):
        return self.worker is not None and self.worker.alive()

    def _fk_robot(self):
        """手先の位置を求めるだけの指なしロボット (計画用の ``self.robot`` の
        状態を変えないため。初めて使うときに作る)。"""
        robot = getattr(self, '_fk_robot_model', None)
        if robot is None:
            robot = Aero(use_hand=False)
            spik.lock_fixed_joints(robot)
            self._fk_robot_model = robot
        return robot

    def _build_robot_and_pairs(self):
        """IK・軌道計画用の指なしロボットと、事後検証用の総当たりペアを作る。"""
        robot = Aero(use_hand=False)
        spik.restrict_elbow_range(robot)
        spik.restrict_leg_range(robot)
        spik.restrict_waist_range(robot)
        spik.restrict_neck_range(robot)
        spik.lock_fixed_joints(robot)
        spik.apply_collision_model(robot)
        spik.apply_hand_box(robot)
        spik.other_hand_points('r')
        pairs = spik.build_verification_pairs_for_model(robot)
        return robot, pairs

    def warmup(self, background_optimizer=False, optimizer=None,
               arms=('l', 'r')):
        """腕 ``arms`` (既定は左右) で IK と軌道最適化をダミー目標で解き、JAX の
        トレース・コンパイルを済ませる。

        ``plan`` と引数を完全に一致させること (違うとキャッシュミス)。
        ``background_optimizer`` なら軌道最適化は腕ごとの常駐の別プロセス
        (``RemoteOptimizer``) が準備して解き、本体では準備しない。
        ``optimizer`` は ``start_background`` で立ち上げ済みのそれ (None なら
        ここで立ち上げる)。
        裏の計画の別プロセスがあれば、本体のモデルでは横並び移動を解かないので
        横並び移動のバッチ IK は本体では準備せず、別プロセス (立ち上げ直後に
        自分で準備する) を待つだけにする。
        子 (``child``) は横並び移動のバッチ IK を準備せず、軌道最適化の入力の
        押し込み姿勢を保存したファイルから読み (あれば hover の IK を解かない)、
        完了の行を本体の「[warmup] 完了しました」と別の文言にする (再生・起動の
        道具はその行で本体の完了を待つ)。
        """
        random_state = np.random.get_state()
        np.random.seed(self._WARMUP_SEED)
        try:
            self._warmup_body(background_optimizer, optimizer, arms)
        finally:
            np.random.set_state(random_state)

    def _pin_warmup_fixed_joints(self, robot_arm, handshake):
        """軌道で動かさない関節 (差し出さない腕・頭など) の角度を IK の結果に
        依らない固定値にする (FK 定数として焼き込まれ、変わるとキャッシュが外れる)。
        """
        chain = {link.joint.name for link in getattr(
            self.robot, '{}arm_whole_body'.format(robot_arm)).link_list}
        other = 'l' if robot_arm == 'r' else 'r'
        shoulder_p, elbow = spik.OTHER_ARM_POSTURES_DEG[0]
        posture = {'{}_shoulder_p_joint'.format(other): np.radians(shoulder_p),
                   '{}_elbow_joint'.format(other): np.radians(elbow)}
        joints = {j.name: j for j in self.robot.joint_list}
        names = handshake['joint_names']
        angles = list(handshake['joint_angle_vector'])
        for i, name in enumerate(names):
            if name in chain:
                continue
            joint = joints[name]
            angle = posture.get(name, 0.0)
            angles[i] = float(np.clip(angle, joint.min_angle, joint.max_angle))
        handshake['joint_angle_vector'] = angles

    def _optimizer_warmup_job(self, robot, pairs, robot_arm, label, handshake,
                              human_xy, solver):
        """軌道最適化の準備 1 件 (``plan`` と同じ引数で ``plan_person_motion``
        を、線形補間が通っても最適化まで解く)。"""
        t0 = time.time()
        phm.plan_person_motion(
            robot, robot_arm, handshake, {}, human_xy, pairs, solver,
            force_optimize=True)
        log_debug('[warmup] {}腕: 軌道最適化 {:.1f} 秒'.format(
            label, time.time() - t0))

    def _start_optimizer_warmup_process(self, optimizer=None):
        """接近の軌道の最適化を腕ごとの常駐の別プロセス (``optimizer`` =
        立ち上げ済みの ``RemoteOptimizer``、None ならここで立ち上げる) で解く。
        準備中に来た最適化はその別プロセスで準備の後に解かれる。"""
        remote = optimizer if optimizer is not None else RemoteOptimizer()
        self.solver.set_remote(remote)
        self._optimizer_process = remote

    def _warmup_body(self, background_optimizer=False, optimizer=None,
                     arms=('l', 'r')):
        """``warmup`` の本体 (乱数固定は呼び出し側が行う)。"""
        child = self.child
        # 裏の計画の別プロセスがあれば、横並び移動はそこでだけ解く (本体の
        # self.robot では解かず、別プロセスが落ちたときの代わりの
        # refine_robot はもともと準備しない) ので、本体では準備しない。
        wait_worker = not child and self._worker_ok()
        own_batch_ik = not child and not wait_worker
        print('[warmup] 左右の腕の IK・軌道最適化トレースを事前に実行して '
              'います (数秒~数十秒かかります)...')
        warmup_t0 = time.time()
        self._optimizer_process = None
        if background_optimizer:
            self._start_optimizer_warmup_process(optimizer)
        collision_obstacles = (
            [] if self.collision_pairs is None
            else spik.human_body_obstacles({}))
        warmup_human_xy = np.array([spik.HUMAN_FRONT_DISTANCE, 0.0])
        robot_arm_to_hand = {arm: hand
                             for hand, arm in spik.DEFAULT_ROBOT_ARM.items()}
        for robot_arm, label in (('l', '左'), ('r', '右')):
            if robot_arm not in arms:
                continue
            hand = robot_arm_to_hand[robot_arm]
            t0 = time.time()
            pose_path = _warmup_pose_path(robot_arm) if child else None
            handshake = _load_warmup_pose(pose_path) if pose_path else None
            if handshake is not None:
                # IK (skrobot の JaxBackend) がプロセスを倍精度にするのを
                # 省くので、本体と同じ倍精度でコンパイルされるよう先に切り替える。
                import jax
                jax.config.update('jax_enable_x64', True)
                print('[warmup] {}腕: 保存した押し込み姿勢を使い、hover の IK を'
                      '省きます。'.format(label))
            else:
                picked, _, _ = spik.solve_person_ik(
                    self.robot, self._WARMUP_PALM, hand, robot_arm,
                    collision_obstacles,
                    attempts_per_pose=spik.DEFAULT_ATTEMPTS_PER_POSE,
                    base_limits=self.base_limits,
                    self_collision=self.collision_pairs is not None,
                    collision_pairs=self.collision_pairs,
                    joint_positions={},
                    verification_pairs=self.verification_pairs)
                log_debug('[warmup] {}腕: IK {:.1f} 秒'.format(
                    label, time.time() - t0))
                if picked is None:
                    print('[warmup] {}腕: ダミー目標の IK が解けなかったため '
                          '軌道最適化のトレースはスキップします。'.format(label))
                    continue
                turn_index, angle_vector, base_pose, post_process_result = \
                    picked
                rots = spik.palm_to_target_rots(
                    self._WARMUP_PALM, hand, robot_arm)
                handshake = spik.solved_result(
                    self.robot, robot_arm, rots[turn_index],
                    turn_index, angle_vector, base_pose, self.base_limits,
                    post_process_result, 0.0, 0.0, hand, self._WARMUP_PALM)
                self._pin_warmup_fixed_joints(robot_arm, handshake)
                if pose_path:
                    _save_warmup_pose(pose_path, handshake)
            if not background_optimizer:
                self._optimizer_warmup_job(
                    self.robot, self.motion_verification_pairs, robot_arm,
                    label, handshake, warmup_human_xy, self.solver)
            if own_batch_ik:
                # 横並び移動のバッチ IK (回転の拘束が違い別にコンパイルされる)。
                t0 = time.time()
                sbs.warmup_batch_ik(
                    self.robot, robot_arm, hand, angle_vector,
                    self.collision_pairs, self.base_limits)
                sbs.warmup_batch_ik(
                    self.refine_robot, robot_arm, hand, angle_vector,
                    self.refine_collision_pairs, self.base_limits)
                log_debug('[warmup] {}腕: 横並び移動のバッチ IK {:.1f} 秒'
                          .format(label, time.time() - t0))
        # 計画ごとにこの状態へ戻す (結果が前の試行の角度・リンクの座標の丸めの
        # 履歴によらないように)。
        self._initial_state = spik.robot_state(self.robot)
        self._refine_initial_state = (None if self.refine_robot is None
                                      else spik.robot_state(self.refine_robot))
        if child:
            print('[warmup] (子プロセス {}) 軌道最適化のトレース・コンパイルが'
                  '済みました ({:.1f} 秒)。'.format(
                      ''.join(arms), time.time() - warmup_t0))
            return
        if wait_worker:
            t0 = time.time()
            ok = self.worker.wait_warmup(WORKER_WARMUP_TIMEOUT)
            log_debug('[warmup] 別プロセスの準備を {:.1f} 秒待ちました ({}、'
                      'バッチ IK 計 {:.1f} 秒)。'.format(
                          time.time() - t0, '完了' if ok else '未完了',
                          self.worker.warmup_time))
        print('[warmup] 完了しました ({:.1f} 秒)。{}'.format(
            time.time() - warmup_t0,
            '軌道最適化の準備は別プロセスで続けています。'
            if self._optimizer_process is not None else ''))

    def _restore_refine_robot(self):
        """裏の計画のロボットを warmup の後の状態に戻す (裏スレッドから呼ぶ)。"""
        if getattr(self, '_refine_initial_state', None) is not None:
            spik.restore_robot_state(self.refine_robot, self._refine_initial_state)

    def _stage(self, text):
        if self.on_stage is not None:
            self.on_stage(text)

    def plan(self, joint_positions, palms, offered_hand, attempt,
             start_base_pose=None):
        """差し出された掌 ``palms[offered_hand]`` に対して IK -> 軌道計画 ->
        横並び移動を計画する (``attempt`` はログ用)。``start_base_pose``
        (``[x, y, yaw]``、base_link 系) を与えると、接近はその台車姿勢から始める
        (台車を先に動かした待機点。None なら原点)。

        戻り値は dict(``result`` (base_link 系の IK 結果)、``motion`` (軌道。
        押し込み姿勢が解けなければ None)、``robot_arm``)。
        """
        robot_arm = spik.DEFAULT_ROBOT_ARM[offered_hand]
        palm = palms[offered_hand]
        plan_t0 = time.time()
        if getattr(self, '_initial_state', None) is not None:
            # 前の試行の角度・リンクの座標の丸めの履歴を持ち越さない。
            spik.restore_robot_state(self.robot, self._initial_state)
        time_limit = PLAN_TIME_LIMIT
        deadline = plan_t0 + time_limit

        def out_of_time(stage):
            if time.time() < deadline:
                return False
            print('[plan] 試行{}: 計画の時間の上限 ({:.1f} 秒) を過ぎたため、'
                  '{}をしません。'.format(attempt, time_limit, stage))
            return True

        def mark_timed_out(result, stage):
            # 時間切れを専用の原因 (``_failure_cause`` の 'timeout') にする。
            # ``stage`` は切れた段。
            result['plan_timed_out'] = True
            result.setdefault('plan_timeout_stage', stage)
            print('[plan] 試行{}: 計画の時間の上限 ({:.1f} 秒) で {} が切れました '
                  '(時間切れ)。'.format(attempt, time_limit, stage))

        offset = spik.human_translation_offset(
            joint_positions, front_distance=spik.HUMAN_FRONT_DISTANCE)
        translated_joints = spik.translate_joint_positions(
            joint_positions, offset)
        translated_palm = spik.translate_palm(palm, offset)
        # 干渉判定だけは体幹を奥へずらした骨格を使う (関節は体表面の点)。
        collision_joints = spik.shift_torso_joints_from_surface(
            translated_joints, offset, spik.DEFAULT_TORSO_SURFACE_OFFSET)
        collision_obstacles = (
            [] if self.collision_pairs is None
            else spik.human_body_obstacles(collision_joints))
        # 横並び移動 (寄せなし) は待たずに返し、接近の実行中に別プロセス
        # (落ちていれば裏のロボット refine_robot) で解く。
        early_job = None

        # 差し出し手の側・人の正面方向に合わせた台車の可動域。
        person_base_limits = self.base_limits
        side_sign = spik.offered_hand_side_sign(
            offered_hand, translated_joints, translated_palm)
        if side_sign is not None:
            person_base_limits = [
                person_base_limits[0],
                spik.restrict_base_y_range_to_hand_side(
                    person_base_limits[1], side_sign),
                person_base_limits[2]]
        human_yaw = spik.human_facing_yaw(translated_joints)
        if human_yaw is not None:
            person_base_limits = [
                person_base_limits[0],
                person_base_limits[1],
                spik.restrict_base_yaw_range_to_human_facing(
                    person_base_limits[2], human_yaw,
                    margin=math.radians(
                        spik.DEFAULT_BASE_YAW_FACING_MARGIN_DEG))]
        # 台車の前後位置を人の立ち位置付近に絞る (解けなければ窓を広げる)。
        standing_xy = spik.human_standing_xy(translated_joints)
        standing_x = None if standing_xy is None else float(standing_xy[0])

        rots = spik.palm_to_target_rots(translated_palm, offered_hand, robot_arm)
        base_limits_in = person_base_limits
        human_xy = spik.human_standing_xy(translated_joints)
        if human_xy is None:
            human_xy = np.array([spik.HUMAN_FRONT_DISTANCE, 0.0])
        turn_degs = spik.turn_candidates_deg(offered_hand, translated_palm)

        def ik_and_motion(excluded_turns=()):
            """IK と接近の軌道計画 (``excluded_turns`` の向きは使わない)。
            Returns: ``(result, motion, 台車の可動域, x の窓)``。"""
            self._stage(STAGE_PLAN_IK)
            (picked, collision_ik_time, candidate_selection_time,
             limits, x_margin) = \
                spik.solve_person_ik_side_by_side(
                    self.robot, translated_palm, offered_hand, robot_arm,
                    collision_obstacles, base_limits_in, standing_x,
                    x_margins=spik.DEFAULT_BASE_X_STANDING_MARGINS,
                    front_offset_weight=spik.DEFAULT_FRONT_OFFSET_WEIGHT,
                    facing_yaw_weight=spik.DEFAULT_FACING_YAW_WEIGHT,
                    attempts_per_pose=spik.DEFAULT_ATTEMPTS_PER_POSE,
                    self_collision=self.collision_pairs is not None,
                    collision_pairs=self.collision_pairs,
                    joint_positions=collision_joints,
                    placement_joint_positions=translated_joints,
                    verification_pairs=self.verification_pairs,
                    deadline=deadline, excluded_turns=excluded_turns,
                    partial_press_max_remaining=(
                        spik.PARTIAL_PRESS_MAX_REMAINING))
            if picked is not None and picked[3] is not None \
                    and picked[3].get('partial'):
                print('[plan] 試行{}: 最後まで押し込める候補が無いため、押し込み'
                      'を {:.0f}% まで進めて人の手を待ちます (最終目標まで '
                      '{:.0f}mm)。'.format(
                          attempt, picked[3]['press_reached'] * 100,
                          picked[3]['press_remaining'] * 1e3))
            if picked is None:
                result = spik.unsolved_result(
                    self.robot, robot_arm, rots[-1],
                    limits, collision_ik_time,
                    candidate_selection_time, offered_hand, translated_palm)
            else:
                turn_index, angle_vector, base_pose, post_process_result = \
                    picked
                result = spik.solved_result(
                    self.robot, robot_arm, rots[turn_index],
                    turn_index, angle_vector, base_pose, limits,
                    post_process_result, collision_ik_time,
                    candidate_selection_time, offered_hand, translated_palm)
            result['offered_hand'] = offered_hand
            result['robot_arm'] = robot_arm
            result['base_x_standing_margin'] = x_margin

            # 押し込み姿勢まで解けたら軌道計画する (untranslate の前に行う)。
            motion = None
            if result['solved'] and result.get('post_process') is None:
                # 落ちた段 (押し込み区間の IK・脚の整え・押し付け/視線 IK など) を、
                # 最後の候補選びの数で出す。
                print('[motion] 試行{}: 押し込み姿勢が解けなかったため ({})、'
                      '軌道計画をしません。'.format(
                          attempt, spik.press_fail_summary()
                          or '落ちた段は不明'))
            elif result['solved'] and out_of_time('軌道計画'):
                # 軌道なし (motion=None) は押し込み姿勢が解けないときと同じく
                # 実行しない。
                mark_timed_out(result, '軌道計画の前')
            elif result['solved']:
                initial_base_pose = np.array([offset[0], offset[1], 0.0])
                if start_base_pose is not None:
                    initial_base_pose = initial_base_pose + np.asarray(
                        start_base_pose, dtype=np.float64)
                self._stage(STAGE_PLAN_APPROACH)
                motion = phm.plan_person_motion(
                    self.robot, robot_arm, result, collision_joints, human_xy,
                    self.motion_verification_pairs, self.solver,
                    initial_base_pose=initial_base_pose, deadline=deadline)
                log_debug_event(dict(
                    event='motion', person=attempt,
                    verified=motion['verified'],
                    lead_in_verified=motion['lead_in_verified'],
                    min_dist=float(min(motion['waypoint_min_distances'])),
                    waypoint_min_distances=[
                        float(d) for d in motion['waypoint_min_distances']],
                    kind=phm.KIND_LABELS.get(motion['kind'], motion['kind']),
                    compute_time=motion['compute_time']))
                if (not motion_verified(motion) and deadline is not None
                        and time.time() >= deadline):
                    # 接近の軌道が通らないまま締め切りを過ぎた (残りの候補を
                    # 試していない)。
                    mark_timed_out(result, '接近の軌道')
            return result, motion, limits, x_margin

        def early_transition_job(result, motion):
            """押し込み後に手を下ろしながら横並びになる区間を接近の実行中に
            解く仕事 (接近の軌道が通ったときだけ、無ければ None)。平行移動後の
            座標系のまま渡す (result は untranslate で書き換わるので複製する)。"""
            if (motion is None or result.get('post_process') is None
                    or not motion_verified(motion)):
                return None
            print('[transition] 試行{}: 横並び移動は接近の実行中に解き'
                  'ます。'.format(attempt))
            return dict(
                attempt=attempt, robot_arm=robot_arm, hand=offered_hand,
                post=copy.deepcopy(result['post_process']),
                turn_deg=result['turn_deg'],
                translated_joints=copy.deepcopy(translated_joints),
                collision_joints=copy.deepcopy(collision_joints),
                offset=offset)

        def approach_cos(result, motion):
            """接近とすべらせる向きの cos。計画用のロボット (``self.robot``) は
            触らず、手先を求める専用のロボットで計算する (IK の後は脚の連動
            関節のリンクが関節角とずれたままで、姿勢を入れ直すと横並び移動の
            計画の結果が変わるため)。"""
            if motion is None or not motion_verified(motion):
                return None
            return nsp.approach_slide_cos(
                self._fk_robot(), motion['joint_names'], motion['waypoints'],
                result, translated_palm)

        def complete(motion):
            # 横並び移動は接近の実行中に解くので、接近まで通れば揃う。
            return motion is not None and motion_verified(motion)

        result, motion, person_base_limits, x_margin = ik_and_motion()
        early_job = early_transition_job(result, motion)
        cos = approach_cos(result, motion)
        if cos is not None:
            log_debug('[plan] 試行{}: 接近とすべらせる向きの cos {:+.2f} (向き '
                      '{:+.0f}deg)'.format(attempt, cos, result['turn_deg']))
        if (cos is not None and cos < nsp.REVERSE_APPROACH_COS
                and not out_of_time('逆向きの接近を避ける計画し直し')):
            # 手先が人の指先の側から来て、掌を越えた手首の側の hover から折り
            # 返してすべらせる向き。ほかの向き (turn) で横並び移動まで計画し
            # 直し、向きがそろって最初の計画と同じ段階まで通れば採用する。
            retry = ik_and_motion(excluded_turns={
                int(np.argmin([abs(d - result['turn_deg'])
                               for d in turn_degs]))})
            retry_cos = approach_cos(retry[0], retry[1])
            retry_job = None
            if retry_cos is not None and retry_cos >= nsp.REVERSE_APPROACH_COS:
                retry_job = early_transition_job(retry[0], retry[1])
            adopted = (retry_cos is not None
                       and retry_cos >= nsp.REVERSE_APPROACH_COS
                       and (complete(retry[1]) or not complete(motion)))
            print('[plan] 試行{}: 接近がすべらせる向きと逆 (cos {:+.2f}) のため'
                  '向き {:+.0f}deg を除いて計画し直しました: {}。'.format(
                      attempt, cos, result['turn_deg'],
                      '採用 (cos {:+.2f}、向き {:+.0f}deg)'.format(
                          retry_cos, retry[0]['turn_deg']) if adopted
                      else '採用しない ({})'.format(
                          '軌道計画まで通らない' if retry_cos is None
                          else 'cos {:+.2f}'.format(retry_cos)
                          if retry_cos < nsp.REVERSE_APPROACH_COS
                          else '横並び移動まで通らない')))
            log_debug_event(dict(
                event='reverse_approach', person=attempt, cos=cos,
                turn_deg=result['turn_deg'], retry_cos=retry_cos,
                retry_turn_deg=retry[0].get('turn_deg'), adopted=adopted))
            if adopted:
                result, motion, person_base_limits, x_margin = retry
                early_job = retry_job

        placement = (spik.base_placement_metrics(
            translated_joints, result['base_position'], result['base_yaw'])
            if result['solved'] else None)

        untranslate_result(result, offset)
        if motion is not None:
            untranslate_motion(motion, offset)

        collision_ik_time = result['collision_ik_time']
        candidate_selection_time = result['candidate_selection_time']
        log_debug_event(dict(
            event='result', person=attempt, offered_hand=offered_hand,
            robot_arm=robot_arm, solved=result['solved'],
            base_position=[result['base_position'][0],
                          result['base_position'][1]],
            base_x_standing_margin=x_margin,
            placement=placement,
            collision_ik_time=collision_ik_time,
            candidate_selection_time=candidate_selection_time,
            plan_timed_out=bool(result.get('plan_timed_out')),
            plan_timeout_stage=result.get('plan_timeout_stage')))
        if not result['solved']:
            print('[result] 試行{} ({}手/{}腕): IK 失敗 ({:.1f} 秒)。'.format(
                attempt, offered_hand, robot_arm,
                collision_ik_time + candidate_selection_time))
        elif motion is None:
            print('[result] 試行{} ({}手/{}腕): IK 成功、軌道計画なし{}。'.format(
                attempt, offered_hand, robot_arm,
                ' (押し込み姿勢が解けない)'
                if result.get('post_process') is None
                else ' (計画の時間の上限)' if result.get('plan_timed_out')
                else ''))
        else:
            print('[result] 試行{} ({}手/{}腕): IK 成功、軌道計画{} '
                  '({}、IK {:.1f} 秒 + 軌道 {:.1f} 秒)。'.format(
                      attempt, offered_hand, robot_arm,
                      '成功' if motion_verified(motion)
                      else '失敗 (干渉検証 NG)',
                      phm.KIND_LABELS.get(motion['kind'], motion['kind']),
                      collision_ik_time + candidate_selection_time,
                      motion['compute_time']))
        print('[plan] 試行{}: 計画全体 {:.1f} 秒。'.format(
            attempt, time.time() - plan_t0))
        return dict(result=result, motion=motion, robot_arm=robot_arm,
                    transition_early=early_job)

    def plan_transition_early(self, job):
        """``plan`` が返した ``transition_early`` の横並び移動 (寄せなし) を裏の
        ロボット (``self.refine_robot``) で解き、``(base_link 系の transition,
        寄せの裏の計画の job or None)`` を返す (裏スレッド用)。

        別プロセス (``start_worker``) があればそこで解く (実行中のスレッドとの
        GIL の取り合いを避け、バッチ IK の準備も別プロセスで済んでいるため。
        別プロセスがあると本体の refine_robot のバッチ IK は準備しない)。"""
        transition = None
        if self._worker_ok():
            job_id = self.worker.submit(dict(
                job, kind='early',
                time_limit=EARLY_APPROACH_TRANSITION_TIME))
            message = self.worker.wait(job_id)
            if message is not None and message[0] == 'refine':
                transition = message[2]
            else:
                print('[transition] 別プロセスで横並び移動を解けなかったため'
                      '、このスレッドで解きます ({})。'.format(
                          None if message is None else message[1:]))
        if transition is None:
            # refine_robot を使う処理の始めに、同じスレッドで戻す
            # (呼び出し元が _refine_lock で 1 つずつにしている)。
            self._restore_refine_robot()
            transition = sbs.plan_transition(
                self.refine_robot, job['robot_arm'], job['hand'], job['post'],
                job['turn_deg'], job['translated_joints'],
                job['collision_joints'], self.refine_verification_pairs,
                self.refine_collision_pairs, self.base_limits, approach=False,
                time_limit=EARLY_APPROACH_TRANSITION_TIME)
        refine_job = None
        if transition['verified']:
            refine_job = dict(job, secured=copy.deepcopy(transition))
        log_transition_event(job['attempt'], transition)
        untranslate_motion(dict(waypoints=[], transition=transition),
                           job['offset'])
        return transition, refine_job

    def refine_transition(self, job, stop=None):
        """``plan_transition_early`` が返した job の横並び移動を、寄せ (段階 2) と
        掌の向きで良くして解き、base_link 系に戻す (裏スレッド用。
        ``self.refine_robot`` のみ使う)。``stop`` (``threading.Event``) が立つと
        ``sbs.TransitionStopped`` を投げて打ち切る。

        別プロセス (``start_worker``) があればそこで解く。"""
        if self._worker_ok():
            job_id = self.worker.submit(job)
            message = self.worker.wait(job_id, stop=stop)
            if message is None:
                self.worker.cancel(job_id)
                raise sbs.TransitionStopped()
            if message[0] == 'refine':
                return message[2]
            if message[0] == 'stopped':
                raise sbs.TransitionStopped()
            raise RuntimeError('別プロセス: {}'.format(message[2]))
        self._restore_refine_robot()
        transition = sbs.refine_transition(
            self.refine_robot, job['robot_arm'], job['hand'], job['post'],
            job['turn_deg'], job['translated_joints'],
            job['collision_joints'], self.refine_verification_pairs,
            self.refine_collision_pairs, self.base_limits, job['secured'],
            stop=stop)
        untranslate_motion(dict(waypoints=[], transition=transition),
                           job['offset'])
        return transition


# --remote-perception で受けた 2D 関節を並べ直す順 (PeoplePoseEstimator と同じ)。
# [s] --remote-perception で計画中でないのにロボットの結果がこれだけ届かなければ警告。
REMOTE_FRAME_TIMEOUT = 3.0
# --remote-perception のとき受けないコントローラの状態 (remote_perception_remaps)。
REMOTE_UNUSED_CONTROLLER_STATE_TOPICS = tuple(
    '/{}_controller/state'.format(c)
    for c in ('larm', 'rarm', 'head', 'waist', 'lifter'))
REMOTE_LIMB_NAMES = (list(INDEX2LIMBNAME)
                     + ['{}Hand{}'.format(side, i)
                        for side in 'RL' for i in range(21)])


class RemotePoseEstimator(object):
    """``--remote-perception`` のときの ``pose_estimator`` の代わり.

    骨格・手の検出はロボット (robot_perception_node.py) が行うので、ここでは
    追跡のやり直し (``reset_tracking``) の回数を数えるだけ (指示でロボットへ送る)。
    """

    def __init__(self):
        self.reset_count = 0

    def reset_tracking(self):
        self.reset_count += 1

    def keep_spare(self, enabled=True):
        pass

    def close(self):
        pass


class HandshakePipelineNode(object):
    """カメラ入力 -> 骨格推定 -> (ARM ボタン押下時) 掌推定・IK を行うノード."""

    def __init__(self, args):
        self.args = args
        # 別プロセス (裏の計画・軌道最適化の準備) は立ち上げに約 7 秒かかるので、
        # 骨格推定・計画用のモデルを作る前に始める (スレッドで解くと GIL の
        # 取り合いで 2〜3 倍遅い。別プロセスが落ちたらスレッドで解く)。
        background = HandshakePlanner.start_background(
            args.background_optimizer_warmup)
        # --no-save-images (知らない人の試行) と、カメラ画像が PC に届かない
        # --remote-perception のときは画像を保存しない (検出結果は ~detections と
        # record.json に残す)。--remote-perception のときは /scan もロボットが
        # 絞って出し直したものを受ける。
        self._save_images = args.save_images and not args.remote_perception
        self._scan_topic = (args.remote_perception.rstrip('/') + '/scan'
                            if args.remote_perception else SCAN_TOPIC)
        self.tf_buffer = tf2_ros.Buffer(
            cache_time=rospy.Duration(TF_CACHE_TIME))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)

        if args.remote_perception:
            # 骨格・手の検出はロボット (robot_perception_node.py) で行う。
            self.pose_estimator = RemotePoseEstimator()
        else:
            self.pose_estimator = PeoplePoseEstimator(use_hand=True)
            self.pose_estimator.estimate_hands_3d(
                np.zeros((240, 320, 3), dtype=np.uint8),
                np.zeros((240, 320), dtype=np.float32),
                CameraIntrinsics(fx=300.0, fy=300.0, cx=160.0, cy=120.0))

        # IK・軌道計画 (IK は指なし、画面は指ありの display_robot)。
        self.planner = HandshakePlanner()
        self.robot = self.planner.robot
        # 計画用ロボットの可動域 (IK が一時的に狭める前の値、実行時に使う)。
        self._planning_limits = {
            joint.name: (float(joint.min_angle), float(joint.max_angle))
            for joint in self.robot.joint_list}
        self.verification_pairs = self.planner.verification_pairs
        self.motion_verification_pairs = \
            self.planner.motion_verification_pairs
        self.solver = self.planner.solver
        self.collision_pairs = self.planner.collision_pairs
        self.base_limits = self.planner.base_limits
        self._attach_camera_optical_coords()
        # 初期姿勢の関節角 (self.robot は IK で上書きされる)。
        self._initial_joint_names = [j.name for j in self.robot.joint_list]
        self._initial_joint_angle_vector = [
            float(v) for v in
            phm.arms_down_angles(self.robot, self.robot.joint_list)]
        self.display_robot = load_aero(use_hand=True)
        phm.arms_down_angles(self.display_robot, self.display_robot.joint_list)
        self._initial_base_coords = self.display_robot.base_link.copy_worldcoords()
        self._robot_hand_position_fallback = \
            self._compute_robot_hand_position_fallback()
        self.robot_position = self._resolve_robot_position()
        log_debug('[robot-hand-position] {} (base_link)'.format(
            self.robot_position.tolist()))

        self.offered_hand_selector = epp.OfferedHandSelector(
            robot_position=self.robot_position,
            score_min=OFFER_SCORE_MIN,
            max_distance=MAX_PERSON_DISTANCE,
            fast_stillness_window=OFFER_FAST_STILLNESS_WINDOW,
            fast_stillness_score=OFFER_FAST_STILLNESS_SCORE)
        self.palm_estimator = epp.PalmPoseEstimator(self.offered_hand_selector)

        self._joint_smoother = skeleton_filters.OneEuroFilter()

        self._lock = threading.Lock()
        self._far_mask_warned = False
        self._start_multi_person_watcher()
        # viewer の add/delete/redraw は直列化する (別スレッド同時呼びで落ちる。
        # self._lock 保持中にも呼ぶので別 lock)。
        self._viewer_lock = threading.Lock()
        self._latest_joint_positions = None  # 最新フレームの joint_positions (dict) or None
        self._latest_is_base_frame = False   # 上記が base_link 座標系か (TF 解決済みか)
        self._hand_frames_requested = False
        self._hand_frames = []
        self._hand_tracking = False
        # ARMED 中の Hands の結果 [(stamp, hands, カメラ位置)] (直近だけ)。
        self._offer_hands = collections.deque()
        self._current_palm = None         # 直近の IK に使った掌 (base_link、平行移動前) or None
        self._current_offered_hand = None  # 直近の IK に使った差し出し手 ('left'/'right') or None
        self._latest_offer_selection = None  # ARMED 中の直近の差し出し手判定の内訳 or None
        # 'idle' -> 'armed' -> 'solving' -> 'result' (RESET で 'idle')。
        # --auto-execute で失敗したら 'armed' に戻る。
        self.state = 'idle'
        # 失敗後の再試行の基準 (_offer_changed)。None ならすぐ受け付ける。
        self._retry_reference = None
        self._busy = False                # IK 計算中は次フレームの処理を止める
        # 直前の失敗の (差し出し手, 計画に使った掌, 発話完了の Event)。
        self._last_failure = None
        self._nod_done = threading.Event()
        self._nod_done.set()
        # うなずきで首を戻し始めた (台車を待機点へ動かし始めてよい)。
        self._nod_returning = threading.Event()
        self._nod_returning.set()
        # 台車を先に動かす待機点の dict(end=待機点 [x, y, yaw]
        # (差し出し時の base_link 系)、state、plan_failed、sent_time、
        # start_odom・ref_scan (うなずき前の odom・基準スキャン)、lead_end)。
        # state は 'pending' (首を戻し始める前、まだ送っていない)・
        # 'sent' (待機点へ送った)・'merged' (送る前に実行が始まり、動く前の
        # 位置から接近の先頭へつないだ)。
        # 動かさなければ None。self._pre_move_lock で state を排他にする。
        self._pre_move = None
        self._pre_move_lock = threading.Lock()
        self._initial_pose_done = threading.Event()
        self._initial_pose_done.set()
        # 首の追従の指令とうなずきの開始を排他にする (_head_tracking_loop)。
        self._head_lock = threading.Lock()
        # 直近に人が見えた (time.time(), 体幹の base_link 座標, 顔の座標 or None,
        #  odom <- base_link の 4x4 or None) or None
        self._head_person_seen = None
        self._head_person_ref = None  # 実行開始時の顔・体幹 (odom 系)。実行中だけ入る
        # set の間は状態によらず首で人の顔を追う (実機の実行中)。
        self._head_face_tracking = threading.Event()
        # set の間は首で差し出し手の掌を追う (顔の追従より優先)。_head_hand_seen は
        # (time.time(), 掌の base_link 座標, odom <- base_link)、検出まで計画時の掌。
        # _hand_follow は dict(side, normal_odom) or None。
        self._head_hand_following = threading.Event()
        self._head_hand_seen = None
        self._hand_follow = None
        # 手の追従中の掌検出履歴 (撮影時刻 [s], 受け取った time.time(), 掌の
        # base_link 座標, 撮影時の odom <- base_link)。接近中の再照準
        # (_retarget_approach) 用。
        self._hand_palms_base = collections.deque(maxlen=120)
        # 実行中の区間のスキャンを順につないだ照合 (scan_matching.ScanOdometry)
        # と、その基準スキャンの時刻の odom の姿勢 [x, y, yaw]。
        self._scan_odometry = None
        self._scan_odometry_start = None
        self._scan_odometry_updates = 0
        self._scan_odometry_skips = 0  # odom・点群が引けず飛ばしたスキャン
        self._scan_odometry_lock = threading.Lock()
        # 直近に送った台車ゴールの計画 (_execute_waypoint_segment): 区間先頭基準の
        # 累積 [dx, dy, dyaw]・time_list・送信時の odom・送信時刻。
        self._segment_base_plan = None
        self._tail_correction = None
        self._segment_time_list = None
        # 直近に人へ向けた首ヨー指令 [rad] (見渡し中・停止中は None)。
        self._head_tracking_yaw = None
        # 条件付きの見渡しの途中なら dict (_glance_step)、でなければ None。
        self._glance = None
        self._frozen_joint_positions = None  # 差し出し手が決まった瞬間の骨格 (固定表示) or None
        self._current_result = None       # 直近の IK 結果 dict or None
        self._current_motion = None       # 直近の軌道計画結果 dict or None
        self._handshake_total_time = None  # 掌推定開始〜軌道計画完了の時間 [秒] or None
        self._display_waypoints = None    # 表示用 waypoint リスト or None
        self._display_n_prepend = 0        # 先頭の初期位置->経路開始点の表示専用フレーム数
        self._display_n_approach = 0      # 経路計画済みのフレーム数
        self._display_n_transition = 0    # 末尾の押し込み後の横並び移動のフレーム数
        self._refine_lock = threading.Lock()  # 寄せの裏の計画を 1 つずつ
        # 動いている裏の計画を止める合図 (id(motion) -> threading.Event)。
        self._refine_stops = {}
        # 押し込み後の姿勢からの解き直し用:
        # id(motion) -> 裏の計画の job、id(motion) -> (別プロセスの番号, 頼んだ時刻)。
        self._transition_jobs = {}
        self._resolve_jobs = {}
        # 接近の実行中に解いている横並び移動: id(motion) ->
        # 解き終わったら set する Event。
        self._early_transitions = {}
        # 保存した軌道の JSON のパス (id(motion) -> パス、_resave_motion 用)。
        self._motion_paths = {}
        self._collision_pairs_text = ''   # 指ありでの事後検証結果
        self._last_detected_joint_positions = None
        self._last_detected_time = None
        self._displayed_joint_positions = None
        self._last_skeleton_redraw_time = 0.0
        self._attempt_count = 0  # 試行番号 (ログ用)
        # 状態パネルの今の動作 ((見出し, 補足), 開始時刻)・裏の計算の説明 or None。
        self._activity = (STAGE_STARTING, time.time())
        self._background_activity = None
        self.planner.on_stage = self._set_activity
        # 状態パネル用の最新のカメラ画像 (BGR): 生画像と骨格を重ねた画像 (無ければ None)。
        self._viewer_camera_raw = None
        self._viewer_camera_overlay = None
        self._viewer_camera_image = None  # 画面の画像 (_setup_activity_panel で作る)
        # 画面のロボットを実機の姿勢で出す用: 最新の /joint_states ({関節名: 角度})
        # と、画面の原点にする odom <- base_link (差し出し手が決まった時点。
        # それまでは None で、今の台車を原点にする)。
        self._real_joint_angles = None
        self._real_joint_time = None  # 最後に /joint_states が届いた時刻 (PC の時計)
        self._real_pose_ref = None
        self._viewer_camera_sent = None   # 最後に送った画像 (同じなら送らない)
        self._viewer_camera_time = 0.0
        self._activity_panel_content = None

        self.planner.start_worker(background['worker'])
        self.planner.warmup(
            background_optimizer=args.background_optimizer_warmup,
            optimizer=background['optimizer'])

        # 実機接続は --auto-execute によらず試みる (失敗しても viewer として続行)。
        # 表示スレッドとの競合を避け、実機専用の robot_model を持つ。
        self.real_robot = None
        self.ri = None
        if args.no_robot_interface:
            print('[execute] --no-robot-interface が指定されたため、実機 '
                  '(AeroROSRobotInterface) への接続を試みません。')
        else:
            try:
                self.real_robot = load_aero(use_hand=True)
                print('[execute] 実機 (AeroROSRobotInterface) に接続しています...')
                # skrobot 既定の /base_odometry/odom は本機に無く odom 待ちで固まる。
                self.ri = AeroROSRobotInterface(self.real_robot, odom_topic='/odom')
                print('[execute] 実機への接続が完了しました (--auto-execute={})。'
                      .format(args.auto_execute))
                if not getattr(self.ri, 'controller_param_table', None):
                    print('\033[31m[execute][WARN] 腕・首などの action が応答せず、'
                          '実機の腕・首は動かせません (ロボットの制御が動いているか'
                          '確かめてください)。\033[0m')
                if args.remote_perception:
                    print('[remote-perception] 軌道の action のフィードバック {} 個の'
                          '購読をやめました。'.format(drop_action_feedback(self.ri)))
            except Exception as exc:  # noqa: BLE001  (実機/ROS 環境が無くても viewer 単体としては動作を継続したい)
                self.real_robot = None
                self.ri = None
                print('[execute] 実機 (AeroROSRobotInterface) への接続に失敗した '
                      'ため、ARM 時の初期姿勢への復帰・うなずき/--auto-execute '
                      'による実機操作は無効の '
                      'ままになります ({})。'.format(exc))

        # ARMED 中の首の動き用に、視線 IK で首だけ動かすモデルを別に持つ。
        self._gaze_robot = None
        if self.ri is not None:
            self._gaze_robot = Aero(use_hand=False)
            spik.restrict_neck_range(self._gaze_robot)
            name_to_initial_angle = dict(zip(
                self._initial_joint_names, self._initial_joint_angle_vector))
            for joint in self._gaze_robot.joint_list:
                if joint.name in name_to_initial_angle:
                    joint.joint_angle(name_to_initial_angle[joint.name])
            spik.attach_camera_optical_coords(
                self._gaze_robot, *self._camera_optical_pos_rot)
            threading.Thread(
                target=self._head_tracking_loop, daemon=True).start()

        self.speech_lang = args.speech_lang
        self.speech = dict(SPEECH_LANGS[args.speech_lang])
        if args.speech_voice is not None:
            self.speech['voice'] = args.speech_voice
        if args.speech_sound_action is not None:
            self.speech['sound_action'] = args.speech_sound_action
        self.sound_client = None
        if args.auto_execute and self.ri is not None:
            try:
                from sound_play.libsoundplay import SoundClient
                self.sound_client = SoundClient(
                    sound_action=self.speech['sound_action'],
                    sound_topic=self.speech['sound_action'])
                print('[speech] 発話: 言語 {} / {} / voice {}'.format(
                    args.speech_lang, self.speech['sound_action'],
                    self.speech['voice'] or '(既定)'))
            except Exception as exc:  # noqa: BLE001
                print('[speech] SoundClient の初期化に失敗したため発話し '
                      'ません ({})。'.format(exc))
            # VOICEVOX を使うのは robotsound_jp だけ。
            if (self.sound_client is not None
                    and self.speech['sound_action'] == 'robotsound_jp'):
                _check_voicevox_engine(args.voicevox_url)
        self.offer_advisor = None
        try:
            self.offer_advisor = hand_offer_advice.OfferAdvisor(
                hand_offer_advice.DEFAULT_TABLE_PATH, lang=args.speech_lang)
        except Exception as exc:  # noqa: BLE001
            print('[advice] 手の出し方の表 ({}) を読めないため、IK 失敗時'
                  'に出し方を助言しません ({})。'.format(
                      hand_offer_advice.DEFAULT_TABLE_PATH, exc))

        self.skeleton_image_pub = rospy.Publisher(
            '~skeleton_image', Image, queue_size=1)
        # 表示ツール (scripts/handshake_viewer.py) 向けの状態・計画・骨格 (JSON 文字列)
        # と ARM/RESET のサービス。
        self.status_pub = rospy.Publisher(
            '~status', String, queue_size=1, latch=True)
        self.plan_pub = rospy.Publisher(
            '~plan', String, queue_size=1, latch=True)
        self.skeleton_pub = rospy.Publisher('~skeleton', String, queue_size=1)
        # 画像を残さない試行 (知らない人) でも後から解析できるよう、処理した
        # フレームごとの検出結果 (骨格・手・掌・差し出し判定) を JSON で出す
        # (購読者がいるときだけ。record_camera_pipeline.launch が録る)。
        self.detections_pub = rospy.Publisher(
            '~detections', String, queue_size=10)
        self._last_status = None
        self._last_status_time = 0.0
        self._last_skeleton_publish_time = 0.0
        self.arm_service = rospy.Service(
            '~arm', Trigger, self._on_arm_service)
        self.reset_service = rospy.Service(
            '~reset', Trigger, self._on_reset_service)
        self.voice_sub = rospy.Subscriber(
            VOICE_ARM_TOPIC, SpeechRecognitionCandidates, self._on_voice,
            queue_size=1)
        # 音声認識は IDLE のときだけ動かす (_voice_recognition_loop)。
        self._voice_state_changed = threading.Event()
        self._voice_applied = None  # 最後に入れた状態 (True: 動かした) or None
        if not args.bag:
            threading.Thread(target=self._voice_recognition_loop,
                             daemon=True).start()

        if args.remote_perception:
            self._setup_remote_perception(args.remote_perception)
        else:
            # camera_info は同期に含めず最新 1 つだけ持つ (画像が遅れると組が
            # できない)。
            self._latest_camera_info = None
            self.info_sub = rospy.Subscriber(
                CAMERA_INFO_TOPIC, CameraInfo, self._on_camera_info,
                queue_size=1)
            # 既定の購読は待ち行列が無制限で、処理が追いつかないと古い画像を
            # 順に処理する (撮影から判定まで 0.5 秒前後遅れる) ので、待ち行列を
            # 1 にして古い画像を捨てる。
            sub_kwargs = dict(queue_size=1, buff_size=2 ** 26)
            color_sub = message_filters.Subscriber(COLOR_TOPIC, Image,
                                                   **sub_kwargs)
            depth_sub = message_filters.Subscriber(DEPTH_TOPIC, Image,
                                                   **sub_kwargs)
            self.sync = message_filters.ApproximateTimeSynchronizer(
                [color_sub, depth_sub], queue_size=5, slop=0.1)
            self.sync.registerCallback(self._on_frame)
        self.joint_states_sub = rospy.Subscriber(
            JOINT_STATES_TOPIC, JointState, self._on_joint_states,
            queue_size=1)
        self._latest_scan = None
        # スキャンは差し出しの確定〜前進前の向き直しだけ購読する (_set_scan_wanted)。
        self.scan_sub = None
        self._scan_sub_lock = threading.Lock()
        self._scan_wanted = False
        self._executing = False

        # 画面 (viser) は --no-viewer なら作らない (表示は scripts/handshake_viewer.py
        # --ros が ~status・~plan から行う)。
        self.viewer = None
        self._skeleton_links = []
        self._current_obstacle_links = []
        if args.no_viewer:
            print('[viewer] --no-viewer のため画面を作りません。表示は '
                  'scripts/handshake_viewer.py --ros で行ってください。')
        else:
            self._setup_viewer(args)

        self._set_activity(STAGE_IDLE)
        if args.auto_arm:
            self._arm('--auto-arm', move_to_initial_pose=False)

    def _setup_viewer(self, args):
        """viser ビューアに ARM/RESET ボタン・状態表示・waypoint スライダー・
        ロボットモデルを準備する。"""
        self.viewer = ViserViewer(draw_grid=True)
        # 干渉 overlay は指ありで作る (GUI コールバックから参照されるので登録前に)。
        self.robot_collision_overlay = build_robot_collision_overlay(
            self.display_robot)
        sync_robot_collision_overlay(
            self.robot_collision_overlay, self.display_robot)
        self.hand_verification_pairs = spik.build_collision_verification_pairs(
            self.robot_collision_overlay)
        self._current_obstacle_links = []  # 人体側の干渉回避ジオメトリの overlay
        self._refresh_collision_pairs_text()
        self.arm_button = self.viewer._server.gui.add_button(
            'ARM (差し出し手を待つ)')
        self.reset_button = self.viewer._server.gui.add_button(
            'RESET (最初からやり直す)')
        self.reset_button.visible = False

        @self.arm_button.on_click
        def _on_arm(_):  # noqa: ANN001  (viser の GuiEvent は型を問わない)
            self._arm('ARM ボタン')

        @self.reset_button.on_click
        def _on_reset(_):  # noqa: ANN001
            self._reset('RESET ボタン')

        self._status_text = self.viewer._server.gui.add_markdown('')
        self._setup_activity_panel()
        self.waypoint_slider = self.viewer._server.gui.add_slider(
            'waypoint', min=0, max=0, step=1, initial_value=0)
        self.play_checkbox = self.viewer._server.gui.add_checkbox(
            'Play', initial_value=False)

        @self.waypoint_slider.on_update
        def _on_waypoint(_):  # noqa: ANN001
            self._apply_current_waypoint()

        @self.play_checkbox.on_update
        def _on_play_toggle(_):  # noqa: ANN001
            if (self.play_checkbox.value
                    and int(self.waypoint_slider.value)
                    >= self.waypoint_slider.max):
                self.waypoint_slider.value = 0

        threading.Thread(target=self._play_loop, daemon=True).start()

        self.show_real_pose_checkbox = self.viewer._server.gui.add_checkbox(
            '実機の姿勢を表示 (オフで計画の waypoint)', initial_value=True)

        @self.show_real_pose_checkbox.on_update
        def _on_toggle_real_pose(_):  # noqa: ANN001
            if not self.show_real_pose_checkbox.value:
                self._apply_current_waypoint()

        self.show_collision_models_checkbox = (
            self.viewer._server.gui.add_checkbox(
                '干渉回避用モデルの表示', initial_value=True))

        @self.show_collision_models_checkbox.on_update
        def _on_toggle_collision_models(_):  # noqa: ANN001
            visible = self.show_collision_models_checkbox.value
            with self._viewer_lock:
                for link in self.robot_collision_overlay.link_list:
                    self._set_link_visible(link, visible)
                for obstacle_link in self._current_obstacle_links:
                    self._set_link_visible(obstacle_link, visible)
                self.viewer.redraw()

        self._skeleton_links = []
        initial_pose_axis = Axis(axis_length=INITIAL_POSE_AXIS_LENGTH,
                                 axis_radius=INITIAL_POSE_AXIS_RADIUS)
        initial_pose_axis.newcoords(self._initial_base_coords.copy_worldcoords())
        self.viewer.add(initial_pose_axis)
        # add で関節スライダーが自動追加されるので GUI の後に行う。
        self.viewer.add(self.display_robot)
        self.viewer.add(self.robot_collision_overlay)
        remove_joint_angle_gui(self.viewer)
        remove_obstacles_gui(self.viewer)
        self.viewer.show(open_browser=True)
        if not args.no_wait_for_client:
            viewer_nav.wait_for_client(self.viewer)

    def _setup_activity_panel(self):
        """3D の画角によらない状態パネル (今の動作とロボットのカメラ画像) を
        左上に浮かせて作る。"""
        gui = self.viewer._server.gui
        self._activity_panel = gui.add_panel()
        self._viewer_camera_width = VIEWER_CAMERA_WIDTH
        with self._activity_panel.add_tab('ロボットの状態'):
            self._activity_text = gui.add_markdown('')
            # 骨格を重ねた画像 (計算中は骨格を推定しないので生画像)。
            self._viewer_camera_image = gui.add_image(
                np.zeros((VIEWER_CAMERA_WIDTH * 3 // 4,
                          VIEWER_CAMERA_WIDTH, 3), dtype=np.uint8),
                format='jpeg', jpeg_quality=VIEWER_CAMERA_JPEG_QUALITY)
            width_slider = gui.add_slider(
                '画像の幅 [px]', min=VIEWER_CAMERA_WIDTH_RANGE[0],
                max=VIEWER_CAMERA_WIDTH_RANGE[1], step=40,
                initial_value=VIEWER_CAMERA_WIDTH)

            @width_slider.on_update
            def _on_width(_):  # noqa: ANN001
                self._viewer_camera_width = int(width_slider.value)
                self._viewer_camera_sent = None  # 新しい幅ですぐ送り直す
                self._activity_panel.set_width(
                    self._viewer_camera_width + VIEWER_PANEL_MARGIN)
        self._activity_panel.float(
            x=15, y=15, width=VIEWER_CAMERA_WIDTH + VIEWER_PANEL_MARGIN)

    def _set_activity(self, stage):
        """状態パネルの今の動作を ``stage`` ((見出し, 補足)) にし、``~status`` も
        すぐ出す (短い段階を取りこぼさないため)。"""
        with self._lock:
            self._activity = (stage, time.time())
        if getattr(self, 'status_pub', None) is not None:
            self._publish_status(force=True)

    def _set_background_activity(self, text):
        with self._lock:
            self._background_activity = text

    def _update_activity_panel(self):
        """状態パネルの文字とカメラ画像を更新する (変化したときだけ送る)。"""
        now = time.time()
        with self._lock:
            (title, detail), started = self._activity
            background = self._background_activity
            raw = self._viewer_camera_raw
            overlay = self._viewer_camera_overlay
        content = '### {}\n\n'.format(numbered_title(title))
        if detail:
            content += '{}\n\n'.format(detail)
        content += '経過 {:.0f} 秒'.format(now - started)
        if background:
            content += '\n\n({})'.format(background)
        if content != self._activity_panel_content:
            self._activity_text.content = content
            self._activity_panel_content = content

        if self._viewer_camera_image is None or (
                now - self._viewer_camera_time
                < 1.0 / VIEWER_CAMERA_FPS):
            return
        # 計算中は骨格を推定しないので、重ねた画像が無ければ生画像を出す。
        image = overlay if overlay is not None else raw
        if image is None or image is self._viewer_camera_sent:
            return
        # 元の解像度より大きくはしない (ブラウザが拡大する)。
        width = self._viewer_camera_width
        if width < image.shape[1]:
            height = int(round(image.shape[0] * width / float(image.shape[1])))
            image_to_send = cv2.resize(image, (width, height),
                                       interpolation=cv2.INTER_AREA)
        else:
            image_to_send = image
        self._viewer_camera_image.image = image_to_send[:, :, ::-1]
        self._viewer_camera_sent = image
        self._viewer_camera_time = now

    def _set_link_visible(self, link, visible):
        common_set_link_visible(self.viewer, link, visible)

    def _attach_camera_optical_coords(self):
        """視線 IK のカメラ光軸を TF (head_link -> optical frame) から
        ``self.robot`` に取り付ける (3 秒で引けなければ既定値)。head_link 系の位置・
        回転は ``self._camera_optical_pos_rot`` (既定値なら ``(None, None)``) に控える。"""
        timeout = 3.0
        head_frame = self.robot.head_link.name
        optical_frame = CAMERA_OPTICAL_FRAME
        self._camera_optical_pos_rot = (None, None)
        try:
            transform = self.tf_buffer.lookup_transform(
                head_frame, optical_frame, rospy.Time(0),
                rospy.Duration(timeout))
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException) as e:
            spik.attach_camera_optical_coords(self.robot)
            print('[camera-optical][WARN] TF ({} -> {}) が {:.1f} 秒以内に '
                  '引けなかったため、視線 IK のカメラ光軸は既定値 '
                  '(launch/decompress.launch の head_to_camera_link) を '
                  '使います: {}'.format(head_frame, optical_frame, timeout, e))
            return
        default_coords = spik.attach_camera_optical_coords(self.robot)
        default_axis = self.robot.head_link.worldrot().T.dot(
            default_coords.worldrot()[:, 2])
        matrix = transform_to_matrix(transform.transform)
        self._camera_optical_pos_rot = (matrix[:3, 3], matrix[:3, :3])
        spik.attach_camera_optical_coords(
            self.robot, *self._camera_optical_pos_rot)
        diff_deg = math.degrees(math.acos(float(np.clip(
            np.dot(default_axis, matrix[:3, 2]), -1.0, 1.0))))
        log_debug('[camera-optical] 視線 IK のカメラ光軸を TF ({} -> {}) から '
              '設定しました (pos=[{:.4f}, {:.4f}, {:.4f}]、既定値との光軸の '
              'ずれ {:.2f} 度)。'.format(head_frame, optical_frame,
                                     *(list(matrix[:3, 3]) + [diff_deg])))

    def _resolve_robot_position(self):
        """差し出し手判定の基準にするロボット手先の base_link 座標を返す
        (TF が引けなければ右腕の種の姿勢の手先位置)。"""
        return lookup_frame_position(
            self.tf_buffer, BASE_FRAME, ROBOT_HAND_FRAME,
            self._robot_hand_position_fallback,
            warn_label='[run-camera-pipeline-test] ')

    def _compute_robot_hand_position_fallback(self):
        """TF 未解決時のフォールバック (右腕の種の姿勢の手先位置) を計算する。
        ``self.robot`` の姿勢を書き換える。"""
        spik.seed_arm_pose(self.robot, 'r')
        return np.asarray(self.robot.rarm_end_coords.worldpos(),
                          dtype=np.float64)

    def _lookup_camera_to_base(self, header):
        """画像の ``header`` から base_link への TF を引く。"""
        return lookup_camera_to_base(
            self.tf_buffer, BASE_FRAME, header)

    def _lookup_odom_from_base(self, stamp=None):
        """``stamp`` (None なら最新) の odom <- base_link の 4x4 を返す
        (引けなければ None)。stamp で引けなければ最新で引き直す。"""
        for when in ([stamp] if stamp is not None else []) + [rospy.Time(0)]:
            try:
                transform = self.tf_buffer.lookup_transform(
                    ODOM_FRAME, BASE_FRAME, when)
                return transform_to_matrix(transform.transform)
            except (tf2_ros.LookupException, tf2_ros.ConnectivityException,
                    tf2_ros.ExtrapolationException):
                continue
        return None

    def _on_camera_info(self, msg):
        self._latest_camera_info = msg

    def _on_joint_states(self, msg):
        angles = dict(zip(msg.name, msg.position))
        with self._lock:
            if self._real_joint_angles is None:
                self._real_joint_angles = angles
            else:
                # 一部の関節だけのメッセージでも他の関節を消さない。
                self._real_joint_angles.update(angles)
            self._real_joint_time = time.time()

    def _latest_real_angle_vector(self, base_av):
        """最後に届いた /joint_states の関節角を ``self.real_robot.joint_list`` の
        順に並べる (載っていない関節は ``base_av`` の値)。届いてから
        ``HEAD_JOINT_STATES_MAX_AGE`` 秒より古ければ None。``ri.angle_vector()`` と
        違い新しい値を待たない。"""
        with self._lock:
            angles = (None if self._real_joint_angles is None
                      else dict(self._real_joint_angles))
            received = self._real_joint_time
        if angles is None or time.time() - received > HEAD_JOINT_STATES_MAX_AGE:
            return None
        av = np.array(base_av, dtype=np.float64)
        for i, joint in enumerate(self.real_robot.joint_list):
            if joint.name in angles:
                av[i] = angles[joint.name]
        return av

    def _on_frame(self, color_msg, depth_msg):
        if self._busy:
            # 計算中も画像は流す (骨格は推定しないので生画像)。
            if self.skeleton_image_pub.get_num_connections() > 0:
                self.skeleton_image_pub.publish(color_msg)
            if self._viewer_camera_image is not None:
                color = imgmsg_to_ndarray(color_msg, desired_encoding='bgr8')
                with self._lock:
                    self._viewer_camera_raw = color
                    self._viewer_camera_overlay = None
            return
        info_msg = self._latest_camera_info
        if info_msg is None:
            rospy.logwarn_throttle(
                5.0, '{} をまだ受信していないため、画像を処理しません。'.format(
                    CAMERA_INFO_TOPIC))
            return
        # TF が引けなければカメラ座標系のままプレビューする (IK は base_link のみ)。
        transform = self._lookup_camera_to_base(color_msg.header)
        camera_to_base = (None if transform is None
                          else transform_to_matrix(transform.transform))

        color = imgmsg_to_ndarray(color_msg, desired_encoding='bgr8')
        depth_raw = imgmsg_to_ndarray(depth_msg)
        depth_m = PeoplePoseEstimator.depth_to_meters(
            depth_raw, encoding=depth_msg.encoding)
        intrinsics = CameraIntrinsics.from_matrix(info_msg.K)
        # 見張り・骨格・手の検出には遠く (後ろの人だかり) を塗った画像を渡す。
        # 表示・保存は元の画像のまま。
        far_masked = self._far_masked(color, depth_m)

        # 複数人のときはほかの人を塗った画像で見る (1 人なら view の boxes は空)。
        view = self._multi_person_view(far_masked, depth_m, intrinsics,
                                       camera_to_base, color_msg.header.stamp)
        # 見張りが選んだ人の枠の中は塗らない (遠くに立つ人を選んだとき、体が
        # 塗られて手と頭しか残らなくなるため)。
        detect_color = self._unmask_target(far_masked, color, view)
        people, joints_2d = self.pose_estimator.estimate_3d(
            detect_color, depth_m, intrinsics, output_transform=camera_to_base,
            mask=view)

        publish_overlay = self.skeleton_image_pub.get_num_connections() > 0
        if publish_overlay or self._viewer_camera_image is not None:
            overlay = (skeleton_drawing.draw_skeleton_overlay(color, joints_2d[0])
                      if joints_2d else color)
            if self.multi_watcher is not None or detect_color is not color:
                overlay = self._draw_crowd_overlay(
                    overlay.copy() if overlay is color else overlay, color,
                    detect_color)
            if publish_overlay:
                self.skeleton_image_pub.publish(
                    ndarray_to_imgmsg(overlay, 'bgr8', color_msg.header))
            with self._lock:
                self._viewer_camera_raw = color
                self._viewer_camera_overlay = overlay

        def estimate_hands():
            return self.pose_estimator.estimate_hands_3d(
                detect_color, depth_m, intrinsics,
                output_transform=camera_to_base, mask=view)
        self._process_detections(
            color_msg.header.stamp, camera_to_base, intrinsics,
            (color.shape[1], color.shape[0]), people, joints_2d,
            estimate_hands, color=color, depth_m=depth_m)

    def _process_detections(self, stamp, camera_to_base, intrinsics,
                            image_size, people, joints_2d, estimate_hands,
                            color=None, depth_m=None, odom_from_base=None):
        """1 組の検出結果から先 (平滑化・首の追従・差し出しの判定・手の検出の
        受け渡し) を行う。画像を PC で処理するとき (``_on_frame``) とロボットの
        結果を受けたとき (``_on_remote_frame``) で共通。

        ``estimate_hands`` は Hands の結果を返す関数 (要るときだけ呼ぶ。ロボットが
        回していなければ None)。``color``・``depth_m`` は手のフレームの保存用
        (ロボットで処理したときは None)。``odom_from_base`` は撮影時刻の
        odom <- base_link (None なら TF で引く)。
        """
        def odom_at_stamp():
            if odom_from_base is not None:
                return odom_from_base
            return self._lookup_odom_from_base(stamp)

        width, height = image_size
        is_base_frame = camera_to_base is not None
        raw_joint_positions = people[0] if people else None
        if (self.multi_watcher is not None and is_base_frame and joints_2d
                and self.state in ('idle', 'armed')):
            if self.multi_watcher.check_focus(
                    raw_joint_positions, self._joints_box(joints_2d[0]),
                    stamp.to_sec(), width, height):
                # 椅子などに張り付いた Holistic を、その範囲を塗って作り直す。
                print('[multi-person] 人でないもの (鼻・肩が床から {:.1f} m '
                      '未満) を見ていたので、そこを塗って探し直します。'.format(
                          self.multi_watcher.min_body_height))
                self._reset_person_tracking()
            if not self.multi_watcher.looks_like_person(raw_joint_positions):
                # 首の追従・差し出しの判定に使わない (人が見えないのと同じ)。
                raw_joint_positions = None
        preview_joint_positions = (
            None if raw_joint_positions is None
            else self._joint_smoother.update(
                raw_joint_positions, t=stamp.to_sec(),
                frame_key=is_base_frame))
        armed_joint_positions = (
            preview_joint_positions if is_base_frame else None)
        self._publish_skeleton(preview_joint_positions, is_base_frame)
        torso_points = [
            armed_joint_positions[name] for name in HEAD_TRACK_TARGET_JOINTS
            if armed_joint_positions and name in armed_joint_positions]
        person_seen = None
        if torso_points:
            person_seen = (
                time.time(), np.mean(np.asarray(torso_points), axis=0),
                face_point(armed_joint_positions), odom_at_stamp())

        with self._lock:
            self._latest_joint_positions = preview_joint_positions
            self._latest_is_base_frame = is_base_frame
            if person_seen is not None and self._head_person_plausible(
                    person_seen):
                self._head_person_seen = person_seen
            hand_frames_requested = self._hand_frames_requested
            hand_tracking = self._hand_tracking
            hand_follow = self._hand_follow
        armed = self.state == 'armed'
        detection = None
        if self.detections_pub.get_num_connections() > 0:
            detection = dict(
                stamp=stamp.to_sec(), state=self.state,
                frame=('base_link' if is_base_frame else 'camera'),
                camera_to_base=camera_to_base,
                intrinsics=dict(fx=intrinsics.fx, fy=intrinsics.fy,
                                cx=intrinsics.cx, cy=intrinsics.cy,
                                width=width, height=height),
                n_people=len(people),
                # 2D は [u, v, visibility] (手は [u, v, MediaPipe の推定深度, 1])。
                joints_2d=({j['limb']: [j['x'], j['y']] + (
                    [j['z']] if 'z' in j else []) + [j['score']]
                    for j in joints_2d[0] if j['score'] > 0}
                    if joints_2d else None),
                raw_joint_positions=raw_joint_positions,
                joint_positions=preview_joint_positions,
                hands=None,
                multi_person=(None if self.multi_watcher is None
                              else self.multi_watcher.summary()))
        hands = None
        if ((hand_frames_requested or hand_tracking or armed
             or hand_follow is not None) and is_base_frame):
            hands = estimate_hands()
        if hands is not None:
            if detection is not None:
                detection['hands'] = hands
            t = stamp.to_sec()
            if hand_follow is not None:
                self._update_hand_follow(
                    hands, hand_follow, camera_to_base, odom_at_stamp(), stamp)
            with self._lock:
                if armed:
                    self._offer_hands.append(
                        (t, hands, np.asarray(camera_to_base)[:3, 3]))
                    while (self._offer_hands and self._offer_hands[0][0]
                           < t - OFFER_HANDS_WINDOW):
                        self._offer_hands.popleft()
                if self._hand_frames_requested:
                    self._hand_frames.append(dict(
                        hands=hands, color=color, depth=depth_m,
                        camera_to_base=camera_to_base, intrinsics=intrinsics,
                        stamp=t))

        if self.state == 'armed' and armed_joint_positions is not None:
            self.offered_hand_selector.robot_position = \
                self._resolve_robot_position()
            # 差し出し判定の内訳を足してから出す (計画は同じスレッドで長くかかる)。
            self._try_handshake(armed_joint_positions, stamp.to_sec(),
                                detection=detection)
        else:
            self._publish_detection(detection)

    # ------------------------------------------------------------------
    # ロボットで画像を処理する形 (--remote-perception)
    # ------------------------------------------------------------------
    def _setup_remote_perception(self, prefix):
        """ロボットの robot_perception_node.py の結果を画像の代わりに受ける.

        ロボットからは 1 組ごとの検出結果 (``<prefix>/frames``) と表示用の小さな
        画像 (``<prefix>/overlay/compressed``) を受け、ロボットへは指示
        (``<prefix>/control``: Hands を回すか・追跡のやり直し・ほかの人を塗る
        範囲・計画中か) を送る。
        """
        prefix = prefix.rstrip('/')
        self._remote_stats = collections.deque()
        self._remote_last_frame = time.time()
        # ロボットのコード (deploy.sh で写したもの) と比べる、この木の同じファイルの
        # 中身のハッシュ。
        here = os.path.dirname(os.path.abspath(__file__))
        self._remote_code = dict(
            hash=remote_perception.code_hash(
                os.path.join(here, 'robot_perception_node.py'),
                os.path.dirname(os.path.abspath(remote_perception.__file__))),
            commit=remote_perception.git_commit(__file__))
        self._remote_code_seen = None
        self._remote_code_missing = 0  # ハッシュの付いていない結果の数
        self._remote_control_pub = rospy.Publisher(
            prefix + '/control', String, queue_size=1, latch=True)
        self.remote_frames_sub = rospy.Subscriber(
            prefix + '/frames', UInt8MultiArray, self._on_remote_frame,
            queue_size=1, buff_size=2 ** 22)
        self.remote_overlay_sub = rospy.Subscriber(
            prefix + '/overlay/compressed', CompressedImage,
            self._on_remote_overlay, queue_size=1, buff_size=2 ** 22)
        threading.Thread(target=self._remote_control_loop, daemon=True).start()
        print('[remote-perception] 人・手の検出はロボット ({}) で行い、結果だけを'
              '受け取ります。'.format(prefix))

    def _remote_control(self):
        """今の状態からロボットへの指示 (``remote_perception.control_payload``)."""
        with self._lock:
            hands = (self._hand_frames_requested or self._hand_tracking
                     or self._hand_follow is not None)
        hands = hands or self.state == 'armed'
        robot = self.offered_hand_selector.robot_position
        if robot is None:
            robot = self.robot_position
        return remote_perception.control_payload(
            hands, self.pose_estimator.reset_count,
            None if self.multi_watcher is None else self.multi_watcher.view,
            self._busy,
            # _multi_person_view の lock と同じ: 確定した後は見る人を変えない。
            watch_locked=self.state not in ('idle', 'armed'),
            robot_position=robot)

    def _remote_control_loop(self):
        """指示が変わったらすぐ (変わらなくても 1 秒ごとに) ロボットへ送る.

        計画中でないのにロボットの結果が ``REMOTE_FRAME_TIMEOUT`` 秒届かなければ
        10 秒ごとに警告する (ロボットのノードが止まった・つながらない)。
        """
        last_key, last_time, last_warn = None, 0.0, 0.0
        while not rospy.is_shutdown():
            try:
                control = self._remote_control()
            except AttributeError:  # 初期化の途中
                time.sleep(0.05)
                continue
            # 手先の位置は揺れるので、変わったかの判定には入れない。
            key = json.dumps(dict(control, robot_position=None),
                             sort_keys=True)
            now = time.time()
            if key != last_key or now - last_time > 1.0:
                self._remote_control_pub.publish(String(data=json.dumps(control)))
                last_key, last_time = key, now
            silent = now - self._remote_last_frame
            if (not self._busy and silent > REMOTE_FRAME_TIMEOUT
                    and now - last_warn > 10.0):
                print('[remote-perception][WARN] ロボットの結果が {:.0f} 秒届いて'
                      'いません (robot_perception_node.py が動いているか、'
                      'ROS でつながっているかを確かめてください)。'.format(silent))
                last_warn = now
            time.sleep(0.02)

    def _on_remote_frame(self, msg):
        self._remote_last_frame = time.time()
        try:
            payload = remote_perception.decode(msg.data)
        except Exception as exc:  # noqa: BLE001
            rospy.logwarn_throttle(5.0, '[remote-perception] 結果を読めません '
                                   '({!r})'.format(exc))
            return
        self._log_remote_stats(payload, len(msg.data))
        self._check_remote_code(payload.get('code'))
        if self._busy:
            return
        stamp = rospy.Time(*payload['stamp'])
        camera_to_base = remote_perception.matrix_from_rows(payload['c2b'])
        odom_from_base = remote_perception.matrix_from_rows(payload['odom'])
        intrinsics = CameraIntrinsics(*payload['K'])
        watch = payload.get('watch')
        if (self.multi_watcher is not None and watch is not None
                and camera_to_base is not None):
            # 見張りの重い方 (PoseLandmarker) はロボット、軽い方 (番号付け・
            # 見る人の選択・見渡し) はここ (_multi_person_view と同じ)。
            self.multi_watcher.lock(self.state not in ('idle', 'armed'))
            self.multi_watcher.glance_enabled = self.state == 'armed'
            _view, switched = self.multi_watcher.apply(
                remote_perception.unpack_watch_people(watch['people']),
                watch['t'], watch['w'], watch['h'])
            if switched:
                self._on_multi_person_switch()
        hands = payload.get('hands')
        self._process_detections(
            stamp, camera_to_base, intrinsics, (payload['w'], payload['h']),
            payload['people'],
            remote_perception.unpack_joints_2d(payload['j2d'],
                                               REMOTE_LIMB_NAMES),
            lambda: hands, odom_from_base=odom_from_base)

    def _check_remote_code(self, code):
        """ロボットのコードのハッシュ ``code`` がこの木と違えば知らせる (ロボットの
        ハッシュが変わったときだけ表示する)。ハッシュを送らないノード (配った版が
        古い) は、付いていない結果が ``3 * CODE_EVERY`` 組続いたら知らせる。"""
        if not code:
            self._remote_code_missing += 1
            if (self._remote_code_seen is None and self._remote_code_missing
                    == 3 * remote_perception.CODE_EVERY):
                print('\033[31m[remote-perception][WARN] ロボットのノードがコードの'
                      'ハッシュを送ってきません (照合を入れる前の古い版)。bash '
                      'tools/robot_perception/deploy.sh で配り、ロボットの run.sh を'
                      '立ち上げ直してください。\033[0m')
            return
        if code.get('hash') == self._remote_code_seen:
            return
        self._remote_code_seen = code.get('hash')
        mine = self._remote_code
        if code.get('hash') == mine['hash']:
            print('[remote-perception] ロボットのコードはこの木と同じです '
                  '({}、ロボットの版 {})。'.format(mine['hash'], code.get('commit')))
            return
        print('\033[31m[remote-perception][WARN] ロボットのコード ({}、版 {}) が'
              'この木 ({}、版 {}) と違います。bash tools/robot_perception/'
              'deploy.sh で配り、ロボットの run.sh を立ち上げ直してください。'
              '\033[0m'.format(code.get('hash'), code.get('commit'),
                               mine['hash'], mine['commit']))

    def _log_remote_stats(self, payload, nbytes):
        """10 秒ごとに受けた組の数・大きさ・ロボットの処理時間・遅れを出す."""
        now = time.time()
        stats = self._remote_stats
        if stats and now - stats[-1][0] > 1.0:
            stats.clear()  # 計画中などで届かなかった間は数えない
        age = (rospy.Time.now() - rospy.Time(*payload['stamp'])).to_sec()
        stats.append((now, nbytes, payload.get('proc_ms') or 0.0, age,
                      payload.get('pair_dt') or 0.0))
        if now - stats[0][0] < 10.0:
            return
        n, span = len(stats), now - stats[0][0]

        def median(i):
            return sorted(s[i] for s in stats)[n // 2]
        print('[remote-perception] {:.1f} 組/秒、{:.1f} kB/組 ({:.3f} Mbit/s)、'
              'ロボットの処理 {:.0f} ms・届いた時点の古さ {:.2f} 秒・カラーと深度の'
              '時刻差 {:.0f} ms (中央)'.format(
                  (n - 1) / span, sum(s[1] for s in stats) / n / 1e3,
                  sum(s[1] for s in stats) * 8 / span / 1e6, median(2),
                  median(3), 1e3 * median(4)))
        stats.clear()

    def _on_remote_overlay(self, msg):
        """ロボットが骨格の点を描いた小さな画像を、画面と ``~skeleton_image`` へ."""
        image = cv2.imdecode(np.frombuffer(msg.data, np.uint8),
                             cv2.IMREAD_COLOR)
        if image is None:
            return
        if self.skeleton_image_pub.get_num_connections() > 0:
            self.skeleton_image_pub.publish(
                ndarray_to_imgmsg(image, 'bgr8', msg.header))
        if self._viewer_camera_image is not None:
            with self._lock:
                self._viewer_camera_raw = image
                self._viewer_camera_overlay = None

    # ------------------------------------------------------------------
    # 複数人の見張り (MULTI_PERSON_MODEL)
    # ------------------------------------------------------------------
    def _start_multi_person_watcher(self):
        """見張り (``MultiPersonWatcher``) を別スレッドで動かす.

        PoseLandmarker は 1 回 70〜110 ms かかるので、画像の処理 (_on_frame) は
        待たせず、最新のフレームだけを渡して結果は次のフレームから使う。
        """
        self.multi_watcher = None
        print('[far-mask] 深度 {:.1f} m より遠い画素を塗ってから人・手を'
              '検出します。'.format(FAR_MASK_DEPTH))
        model_path = os.path.expanduser(MULTI_PERSON_MODEL)
        if not os.path.exists(model_path):
            print('[multi-person][WARN] 見張りのモデル {} が無いため、見張りなし '
                  '(1 人前提) で動かします。'.format(model_path))
            return
        from aero_demo.multi_person_watcher import (
            MultiPersonWatcher, TargetChooser, joints_box)
        self._joints_box = joints_box
        self.multi_watcher = MultiPersonWatcher(
            model_path,
            chooser=TargetChooser(
                switch_score=MULTI_PERSON_SWITCH_SCORE,
                switch_margin=MULTI_PERSON_SWITCH_MARGIN,
                switch_hold=MULTI_PERSON_SWITCH_HOLD))
        if self.args.remote_perception:
            # PoseLandmarker はロボットで回し、結果を _on_remote_frame で受ける。
            print('[multi-person] 見張りを有効にしました (PoseLandmarker は'
                  'ロボット)。')
            return
        self._watch_lock = threading.Lock()
        self._watch_event = threading.Event()
        self._watch_input = None
        self._watch_result = None
        # 最初の推論は初期化 (EGL など) を含んで遅いので、最初の人が来る前に
        # 起動時に空の画像で 1 回済ませておく。
        self.multi_watcher.watcher.detect(np.zeros((480, 640, 3), np.uint8))
        # 切り替えで Holistic を作り直す時間 (約 80 ms) を待たないよう予備を持つ。
        self.pose_estimator.keep_spare()
        threading.Thread(target=self._multi_person_loop, daemon=True).start()
        print('[multi-person] 見張りを有効にしました ({})。'.format(model_path))

    def _multi_person_loop(self):
        while not rospy.is_shutdown():
            self._watch_event.wait(0.5)
            self._watch_event.clear()
            with self._watch_lock:
                job, self._watch_input = self._watch_input, None
            if job is None:
                continue
            stamp, color, depth_m, intrinsics, camera_to_base, odom, robot = job
            try:
                people = self.multi_watcher.detect(
                    color, depth_m, intrinsics, camera_to_base, odom, robot)
            except Exception as exc:  # noqa: BLE001  (見張りが落ちても判定は続ける)
                rospy.logwarn_throttle(
                    5.0, '[multi-person] 見張りで例外 ({!r})'.format(exc))
                continue
            with self._watch_lock:
                # MultiPersonWatcher.apply(people, t, w, h) の引数の順。
                self._watch_result = (people, stamp, color.shape[1],
                                      color.shape[0])

    def _multi_person_view(self, color, depth_m, intrinsics, camera_to_base,
                           stamp):
        """見張りに最新のフレームを渡し、届いた結果で塗る範囲を更新して返す."""
        if self.multi_watcher is None or camera_to_base is None:
            return None
        robot = self.offered_hand_selector.robot_position
        if robot is None:
            robot = self.robot_position
        with self._watch_lock:
            self._watch_input = (
                stamp.to_sec(), color, depth_m, intrinsics, camera_to_base,
                self._lookup_odom_from_base(stamp), np.asarray(robot))
            result, self._watch_result = self._watch_result, None
        self._watch_event.set()
        if result is not None:
            # 差し出しを確定した後は見る人を変えない。
            self.multi_watcher.lock(self.state not in ('idle', 'armed'))
            self.multi_watcher.glance_enabled = self.state == 'armed'
            _view, switched = self.multi_watcher.apply(*result)
            if switched:
                self._on_multi_person_switch()
        return self.multi_watcher.view

    def _draw_crowd_overlay(self, overlay, color, detect_color):
        """表示用の画像に、遠くを塗って検出に使っていない所 (暗く) と、見張りが
        見つけた人の枠 (選んだ人は緑の太枠、ほかは灰) と番号・差し出しスコア・
        ``idle_cost`` を描く。見渡しの最中はその旨も描く。"""
        if detect_color is not color:
            ignored = (detect_color.max(axis=2) == 0) & (color.max(axis=2) > 0)
            overlay[ignored] //= 3
        watcher = self.multi_watcher
        if watcher is None:
            return overlay
        scale = max(1.0, overlay.shape[1] / 960.0)
        thin, thick = int(round(2 * scale)), int(round(5 * scale))
        for person in watcher.summary():
            x0, y0, x1, y1 = [int(round(v)) for v in person['box']]
            target = person['target']
            box_color = (0, 220, 0) if target else (180, 180, 180)
            cv2.rectangle(overlay, (x0, y0), (x1, y1), box_color,
                          thick if target else thin)
            cost = person.get('idle_cost')
            label = '#{} offer {:.2f}{}'.format(
                person['track_id'], person['score_ema'] or 0.0,
                '' if cost is None else ' near {:.2f}'.format(cost))
            cv2.putText(overlay, label, (x0, max(0, y0 - int(8 * scale))),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, box_color,
                        thin)
        if self._glance is not None:
            cv2.putText(overlay, 'GLANCE', (int(20 * scale), int(50 * scale)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2 * scale, (0, 200, 255),
                        thick)
        return overlay

    @staticmethod
    def _unmask_target(far_masked, color, view):
        """遠くを塗った画像の、見張りが選んだ人の枠 (``view['keep']``) の中を
        元の画像に戻す (塗っていない・選んだ人がいなければそのまま)。"""
        if far_masked is color or not view or view.get('keep') is None:
            return far_masked
        h, w = color.shape[:2]
        x0, y0, x1, y1 = view['keep']
        x0, x1 = int(max(0, math.floor(x0))), int(min(w, math.ceil(x1)))
        y0, y1 = int(max(0, math.floor(y0))), int(min(h, math.ceil(y1)))
        if x1 <= x0 or y1 <= y0:
            return far_masked
        image = far_masked.copy()
        image[y0:y1, x0:x1] = color[y0:y1, x0:x1]
        return image

    def _far_masked(self, color, depth_m):
        """``FAR_MASK_DEPTH`` より遠い画素を塗った検出用の画像."""
        if (depth_m.shape[:2] != color.shape[:2]
                and not self._far_mask_warned):
            self._far_mask_warned = True
            print('[far-mask] 深度 {} とカラー {} の大きさが違うため、遠くを塗らずに'
                  '検出します。'.format(depth_m.shape[:2], color.shape[:2]))
        return PeoplePoseEstimator.mask_far_pixels(
            color, depth_m, FAR_MASK_DEPTH)

    def _reset_person_tracking(self):
        """前の人の追跡・平滑化・静止判定の履歴を捨てる."""
        self.pose_estimator.reset_tracking()
        self._joint_smoother.reset()
        self.offered_hand_selector.reset_stillness()
        with self._lock:
            self._offer_hands.clear()

    def _on_multi_person_switch(self):
        """見る人が変わった."""
        self._reset_person_tracking()
        log_debug('[multi-person] 見る人を {} 番に切り替えました ({})'.format(
            self.multi_watcher.target_id,
            [(p['track_id'], round(p['score_ema'] or 0.0, 2))
             for p in self.multi_watcher.summary()]))

    def _publish_detection(self, detection):
        """``_on_frame`` の 1 フレームの検出結果を ``~detections`` に出す。"""
        if detection is None:
            return
        try:
            text = to_json(detection)
        except (TypeError, ValueError) as e:
            rospy.logwarn_throttle(
                10.0, '検出結果を JSON にできませんでした: {!r}'.format(e))
            return
        self.detections_pub.publish(String(data=text))

    def _publish_skeleton(self, joint_positions, is_base_frame):
        """表示ツール向けに今の骨格 (検出なしは None) を ``~skeleton`` に出す
        (最大 10Hz、購読者がいるときだけ)。"""
        now = time.time()
        if (self.skeleton_pub.get_num_connections() == 0
                or now - self._last_skeleton_publish_time < 0.1):
            return
        self._last_skeleton_publish_time = now
        self.skeleton_pub.publish(String(data=to_json(dict(
            joint_positions=(None if joint_positions is None else {
                k: list(v) for k, v in joint_positions.items()}),
            frame=('base_link' if is_base_frame else 'camera')))))

    def _arm(self, reason, move_to_initial_pose=True, wait_offer_change=False):
        """ARMED にする (差し出し手を時間制限なく待つ)。

        ``move_to_initial_pose``: 実機があれば別スレッドで初期姿勢へ戻す。
        ``wait_offer_change``: 手を動かすまで次の差し出しを受け付けない。
        """
        self._latest_offer_selection = None
        self._retry_reference = None
        if wait_offer_change:
            side, palm, speech_done = self._last_failure or (None, None, None)
            if speech_done is None:
                speech_done = threading.Event()
                speech_done.set()
            # 差し出し手は失敗した計画の掌を基準にする (反対の手は最初に見えた掌)。
            self._retry_reference = dict(
                palms={side: palm} if palm is not None else {},
                lost_since={}, changed_frames={}, changed=None,
                speech_done=speech_done, until=None)
        self._last_failure = None
        with self._lock:
            self._handshake_total_time = None
        self._show_arm_button(False)
        if move_to_initial_pose and self.ri is not None:
            # 首の追従は初期姿勢に戻ってから始める (全身のゴールを打ち切らない)。
            self._initial_pose_done.clear()
            self._head_tracking_yaw = None
        self.state = 'armed'
        self._voice_state_changed.set()
        if not self._executing:
            self._set_scan_wanted(False)
        if move_to_initial_pose and self.ri is not None:
            self._set_activity(STAGE_INITIAL_POSE)
        else:
            self._set_armed_activity()
        if move_to_initial_pose and self.ri is not None:
            threading.Thread(
                target=self._move_to_initial_pose, daemon=True).start()
        print('[ARM] ARMED になりました ({})。手を差し出してください{}。'.format(
            reason, ' (今の手を動かすか向きを変えてから)'
            if wait_offer_change else ''))

    def _reset(self, reason):
        """IDLE に戻す (計画の表示も消す)。"""
        self._reset_view()
        self.state = 'idle'
        self._voice_state_changed.set()
        if not self._executing:
            self._set_scan_wanted(False)
        self._set_activity(STAGE_IDLE)
        self._retry_reference = None
        self._latest_offer_selection = None
        print('[RESET] 骨格表示とロボットの姿勢を初期状態に戻しました ({})。'
              .format(reason))

    def _on_arm_service(self, _req):
        if self.state in ('solving',):
            return TriggerResponse(success=False,
                                   message='IK・軌道計画の計算中です')
        self._arm('ARM サービス')
        return TriggerResponse(success=True, message='ARMED')

    def _on_voice(self, msg):
        """IDLE で「(エアロ、) 手を繋いで」を聞いたら ARMED にして返事をする。"""
        for transcript in msg.transcript:
            if VOICE_ARM_REQUEST.search(VOICE_ARM_IGNORE.sub('', transcript)):
                break
        else:
            return
        if self.state != 'idle':
            print('[voice] 「{}」を聞きましたが {} なので ARM しません。'.format(
                transcript, self.state))
            return
        self._arm('声「{}」'.format(transcript))
        self._say(self.speech['voice_arm_reply'])

    def _voice_recognition_loop(self):
        """ロボットの音声認識を IDLE のときだけ動かし、ほかでは止める.

        声で ARM するのは IDLE のときだけなので、ARMED・計画・実行・結果の間は
        止めて、音声を Google へ送る分の回線とロボット自身の発話の誤認識を
        なくす。サービスが無ければ何もしない (動いていれば常に聞き取る)。
        起動時も stop してから start する (前の実行で止めたままでも戻る)。
        """
        try:
            rospy.wait_for_service(SPEECH_RECOGNITION_STOP,
                                   timeout=SPEECH_RECOGNITION_WAIT)
        except rospy.ROSException:
            print('[voice][WARN] {} が無いため、音声認識の入り切りはしません '
                  '(動いていれば常に聞き取ります)。'.format(
                      SPEECH_RECOGNITION_STOP))
            return
        start = rospy.ServiceProxy(SPEECH_RECOGNITION_START, Empty)
        stop = rospy.ServiceProxy(SPEECH_RECOGNITION_STOP, Empty)
        rospy.on_shutdown(self._restore_voice_recognition)
        while not rospy.is_shutdown():
            wanted = self.state == 'idle'
            if wanted != self._voice_applied:
                try:
                    stop()
                    self._voice_applied = False
                    if wanted:
                        start()
                        self._voice_applied = True
                    print('[voice] 音声認識を{}。'.format(
                        '動かしました (IDLE)' if wanted
                        else '止めました ({})'.format(self.state)))
                except (rospy.ServiceException, rospy.ROSException) as exc:
                    rospy.logwarn_throttle(
                        10.0, '[voice] 音声認識の入り切りに失敗しました '
                        '({})。'.format(exc))
                    time.sleep(1.0)
                continue  # 呼んでいる間に状態が変わっていれば続けて直す
            self._voice_state_changed.wait(0.5)
            self._voice_state_changed.clear()

    def _restore_voice_recognition(self):
        """終わるときは音声認識を動かした状態に戻す (止めたままにしない)."""
        if self._voice_applied is True:
            return

        def call():
            try:
                rospy.ServiceProxy(SPEECH_RECOGNITION_STOP, Empty)()
                rospy.ServiceProxy(SPEECH_RECOGNITION_START, Empty)()
                print('[voice] 終了するので音声認識を動かし直しました。')
            except Exception as exc:  # noqa: BLE001
                print('[voice][WARN] 終了時に音声認識を動かし直せませんでした '
                      '({!r})。'.format(exc))
        thread = threading.Thread(target=call, daemon=True)
        thread.start()
        thread.join(SPEECH_RECOGNITION_WAIT)

    def _on_reset_service(self, _req):
        if self.state in ('solving',):
            return TriggerResponse(success=False,
                                   message='IK・軌道計画の計算中です')
        self._reset('RESET サービス')
        return TriggerResponse(success=True, message='IDLE')

    def _reset_view(self):
        """IK・軌道の結果表示を消して画面を初期位置に戻す (状態は変えない)。"""
        with self._lock:
            self._frozen_joint_positions = None
            self._real_pose_ref = None
            self._current_result = None
            self._current_motion = None
            self._display_waypoints = None
            self._display_n_prepend = 0
            self._display_n_approach = 0
            self._display_n_transition = 0
            self._handshake_total_time = None
        self._publish_plan()
        if self.viewer is None:
            return
        self.play_checkbox.value = False
        self._set_waypoint_slider_range(0)
        self._show_arm_button(True)
        with self._viewer_lock:
            for obstacle_link in self._current_obstacle_links:
                self.viewer.delete(obstacle_link)
            self._current_obstacle_links = []
            self.viewer.redraw()

    def _show_arm_button(self, show):
        """画面の ARM ボタンを出す (RESET ボタンは隠す)。``show`` が False なら逆。"""
        if self.viewer is None:
            return
        self.arm_button.visible = show
        self.reset_button.visible = not show

    def _publish_plan(self):
        """表示ツール向けに今の計画 (無ければ ``attempt`` が None) を ``~plan`` に出す。

        座標はすべて差し出し手が決まった時点の base_link 系。``real_pose_ref`` は
        その時点の odom <- base_link (実機の姿勢を同じ系に置くため)。
        """
        with self._lock:
            frozen = self._frozen_joint_positions
            waypoints = self._display_waypoints
            n_transition = self._display_n_transition
            motion = self._current_motion
            if waypoints is not None and motion is not None:
                # 横並び移動は計画の後に解ける・差し替わる (
                # 裏の計画・押し込み後の解き直し) ので、出すたびに表示する
                # 横並び移動 (人の腕付き) に付け替える。実行に使う
                # ``self._display_waypoints`` は変えない。
                tail = transition_waypoints(dict(
                    transition=display_transition(motion),
                    joint_names=motion['joint_names']))
                waypoints = waypoints[:len(waypoints) - n_transition] + tail
                n_transition = len(tail)
            payload = dict(
                attempt=(self._attempt_count if frozen is not None else None),
                skeleton=(None if frozen is None
                          else {k: list(v) for k, v in frozen.items()}),
                palm=self._current_palm,
                result=self._current_result,
                motion=self._current_motion,
                display_waypoints=waypoints,
                n_prepend=self._display_n_prepend,
                n_approach=self._display_n_approach,
                n_transition=n_transition,
                real_pose_ref=self._real_pose_ref,
                torso_surface_offset=spik.DEFAULT_TORSO_SURFACE_OFFSET)
            try:
                text = to_json(payload)
            except (TypeError, ValueError) as e:
                print('[plan-topic] 計画を JSON にできませんでした: {!r}'.format(e))
                return
        self.plan_pub.publish(String(data=text))

    def _publish_status(self, force=False):
        """表示ツール向けに今の状態を ``~status`` に出す (変化したときと 1 秒ごと)。"""
        now = time.time()
        with self._lock:
            (title, detail), started = self._activity
            background = self._background_activity
            selection = self._latest_offer_selection
            total_time = self._handshake_total_time
        status = dict(
            state=self.state, stage=title, detail=detail,
            background=background, attempt=self._attempt_count,
            retry=self._retry_reference is not None,
            offer_scores=(epp.format_offer_scores(
                selection, self.offered_hand_selector.score_min)
                if self.state == 'armed' and selection is not None else None),
            plan_time=total_time)
        if (not force and status == self._last_status
                and now - self._last_status_time < 1.0):
            return
        self._last_status = status
        self._last_status_time = now
        # 経過時間はノードの時計で測って入れる (表示側と時計がずれていてもよい)。
        self.status_pub.publish(String(data=to_json(
            dict(status, elapsed=now - started))))

    def _offer_changed(self, palms, stamp):
        """失敗した計画の掌 (反対の手は最初に見えた掌) を基準に、どちらかの手が
        動いた/傾いた/一定時間見えなくなったら、失敗の発話の完了から
        ``RETRY_COOLDOWN_AFTER_SPEECH`` 秒後に True。発話中の変化も覚えておく。"""
        reference = self._retry_reference
        if reference['changed'] is None:
            reference['changed'] = self._detect_offer_change(
                reference, palms, stamp)
        if not reference['speech_done'].is_set():
            return False
        if reference['until'] is None:
            reference['until'] = time.time() + RETRY_COOLDOWN_AFTER_SPEECH
        if time.time() < reference['until'] or reference['changed'] is None:
            return False
        print('[ARM] {}、次の差し出しを受け付けます。'.format(
            reference['changed']))
        return True

    @staticmethod
    def _detect_offer_change(reference, palms, stamp):
        """``reference`` の掌からの変化を 1 フレーム分調べ、変化と判定したら
        その説明文、まだなら None を返す。"""
        for side in ('R', 'L'):
            palm = palms.get(side)
            ref = reference['palms'].get(side)
            if palm is None:
                reference['changed_frames'][side] = 0
                if ref is None:
                    continue
                since = reference['lost_since'].setdefault(side, stamp)
                if stamp - since >= RETRY_LOST_TIME:
                    return '{}手が見えなくなったので'.format(side)
                continue
            reference['lost_since'].pop(side, None)
            if ref is None:
                reference['palms'][side] = palm
                continue
            displacement = float(np.linalg.norm(
                np.asarray(palm['position']) - np.asarray(ref['position'])))
            cos = float(np.dot(
                hand_offer_advice._unit(palm['y_axis']),
                hand_offer_advice._unit(ref['y_axis'])))
            rotation = math.degrees(math.acos(max(-1.0, min(1.0, cos))))
            if (displacement < RETRY_MIN_DISPLACEMENT
                    and rotation < RETRY_MIN_ROTATION_DEG):
                reference['changed_frames'][side] = 0
                continue
            n = reference['changed_frames'].get(side, 0) + 1
            reference['changed_frames'][side] = n
            if n >= RETRY_MIN_CHANGED_FRAMES:
                return ('{}手が動いたので (位置 {:.0f} mm、向き {:.0f} 度)'
                        .format(side, displacement * 1e3, rotation))
        return None

    def _try_handshake(self, joint_positions, stamp, detection=None):
        handshake_t0 = time.time()
        # stamp は静止判定に使う。
        palms = self.palm_estimator.estimate(joint_positions, t=stamp)
        selection = self.offered_hand_selector.select(
            joint_positions, palms, t=stamp)
        with self._lock:
            self._latest_offer_selection = selection

        # 再試行の基準 (計画に使った掌) と同じく裏返しを直してから比べる。
        palms = self._correct_outward_palms(palms, joint_positions)
        if detection is not None:
            detection.update(
                palms=palms, offer_selection=selection,
                offer_score_min=self.offered_hand_selector.score_min,
                robot_position=self.offered_hand_selector.robot_position,
                waiting_retry=self._retry_reference is not None)
            self._publish_detection(detection)
        if self._retry_reference is not None:
            if not self._offer_changed(palms, stamp):
                return
            self._retry_reference = None
            self._set_armed_activity()
        offered_hand = palms['offered_hand']
        if offered_hand is None:
            return
        palms, offer_check = self._correct_mirrored_offer(
            palms, offered_hand, stamp)
        # Hands の照合で外向きに裏返した場合は戻す。
        palms = self._correct_outward_palms(palms, joint_positions)
        # 首の追従の指令送信中でないときに止める (うなずきが打ち切られないよう)。
        with self._head_lock:
            self._busy = True
            if self.ri is not None:
                self._nod_done.clear()
                self._nod_returning.clear()
        self._pre_move = None
        # 台車を先に動かすのは実機を動かすとき (--auto-execute) だけ。
        if self.ri is not None and self.args.auto_execute:
            try:
                self._prepare_pre_move(joint_positions, palms[offered_hand],
                                       handshake_t0)
            except Exception as exc:  # noqa: BLE001  (先に動かせなくても計画は続ける)
                self._pre_move = None
                print('[pre-move][WARN] 待機点を決める処理で例外が起きました '
                      '({!r})。台車は動かさずに計画します。'.format(exc))
        # 台車が動く前の基準スキャン・実行中の照合のためにスキャンを購読する。
        self._set_scan_wanted(True)
        if self.ri is not None:
            # 基準スキャンを取りながら、差し出した手を見て顔へ戻す。
            look_at = palms[offered_hand]['position']
            threading.Thread(target=self._capture_ref_then_nod,
                             args=(self._pre_move, look_at),
                             daemon=True).start()
        # 以降は骨格・計画とも今の base_link 系なので、実機の姿勢もここを原点に出す。
        real_pose_ref = self._lookup_odom_from_base(rospy.Time.from_sec(stamp))
        with self._lock:
            self._frozen_joint_positions = joint_positions
            self._real_pose_ref = real_pose_ref
        self.state = 'solving'
        self._show_arm_button(False)
        outcome = None
        try:
            outcome = self._solve_handshake(joint_positions, palms,
                                            offered_hand, offer_check)
        finally:
            self._busy = False
            # 実行するなら state を変える前に印を付け、購読を切らない。
            self._executing = outcome == 'execute'
            self.state = 'result'
            if not self._executing:
                self._set_scan_wanted(False)
            with self._lock:
                self._handshake_total_time = time.time() - handshake_t0
        if outcome == 'execute':
            threading.Thread(
                target=self._execute_on_robot, daemon=True).start()
        elif outcome != 'failed':
            self._set_activity(STAGE_RESULT)
        if outcome == 'failed':
            self._reset_view()
            self._arm('失敗', move_to_initial_pose=False,
                      wait_offer_change=True)

    @staticmethod
    def _correct_outward_palms(palms, joint_positions):
        """掌の法線が体の外側を大きく向いている (``OUTWARD_PALM_MAX_MEDIAL``
        未満) 手を、掌と甲の取り違えとみなして裏返した ``palms`` を返す。

        手を上げた直後などに手の点がつぶれると法線だけ反転することがある。
        """
        corrected = dict(palms)
        for side in ('R', 'L'):
            palm = palms.get(side)
            medial = epp.palm_medial_component(joint_positions, palm, side)
            if medial is not None and medial < OUTWARD_PALM_MAX_MEDIAL:
                corrected[side] = dict(
                    epp.flip_palm(palm), flipped_by_anatomy=True,
                    medial_before_flip=medial)
        return corrected

    def _correct_mirrored_offer(self, palms, side, stamp):
        """差し出し手 ``side`` の掌を Hands の左右判定と照合し、取り違え (鏡像) なら
        裏返した ``palms`` を返す (``(palms, ログ用の内訳)``)。

        右手の甲側は左手の掌側と同じ形なので、Hands が逆の手と判定し続けるときは
        Holistic の掌も裏返っている。Hands が手を捉えていなければ何もしない。
        """
        palm = palms[side]
        with self._lock:
            recent = [(hands, camera) for t, hands, camera in self._offer_hands
                      if stamp - OFFER_HANDS_WINDOW <= t <= stamp]
        labels = []
        for hands, camera in recent:
            best = None
            for hand in hands:
                if hand['score'] < PRESS_IN_REFINE_MIN_HAND_SCORE:
                    continue
                hand_palm = self.palm_estimator.estimate_palm(
                    epp.hand_joint_positions(hand, side), side, camera,
                    palm['y_axis'])
                if hand_palm is None:
                    continue
                dist = float(np.linalg.norm(np.asarray(hand_palm['position'])
                                            - np.asarray(palm['position'])))
                if dist <= OFFER_HANDS_MAX_DISTANCE and (
                        best is None or dist < best[0]):
                    best = (dist, hand['side'])
            if best is not None:
                labels.append(best[1])
        mismatched = sum(label != side for label in labels)
        record = dict(
            event='offer_hands_check', side=side, n_frames=len(recent),
            n_hands=len(labels), n_mismatched=mismatched,
            mirrored=(len(labels) >= OFFER_HANDS_MIN_FRAMES
                      and mismatched * 2 > len(labels)))
        if record['mirrored']:
            palms = dict(palms)
            palms[side] = dict(epp.flip_palm(palm), flipped_by_hands=True)
        return palms, record

    def _log_debug(self, record):
        """デバッグ用 ``{"event": ...}`` を JSON 1 行でログファイルにだけ書く。"""
        log_debug_event(record)

    def _solve_handshake(self, joint_positions, palms, offered_hand,
                         offer_check=None):
        args = self.args
        self._attempt_count += 1
        attempt = self._attempt_count
        log_path = switch_log_file(attempt)
        print('[ARMED] 試行{}: {}手を差し出しました。IK・軌道計画を始めます '
              '(ログ: {})。'.format(attempt, offered_hand, log_path))
        self._log_debug(dict(event='armed', person=attempt,
                             offered_hand=offered_hand))
        if offer_check is not None:
            self._log_debug(offer_check)
            if offer_check['mirrored']:
                print('[ARMED][WARN] Hands が {} フレーム中 {} フレームで逆の手'
                      'と判定したため、掌と甲を取り違えているとみなして{}手の'
                      '掌を裏返します。'.format(
                          offer_check['n_hands'],
                          offer_check['n_mismatched'], offered_hand))
        if palms[offered_hand].get('flipped_by_anatomy'):
            medial = palms[offered_hand]['medial_before_flip']
            print('[ARMED][WARN] {}手の掌の法線が体の外側を向いていた (内側成分 '
                  '{:+.2f}) ため、掌と甲を取り違えているとみなして裏返します。'
                  .format(offered_hand, medial))
            self._log_debug(dict(event='outward_palm_flip', side=offered_hand,
                                 medial_before_flip=medial))
        # 試行ごとに乱数の種を差し出した掌から決める (同じ掌なら同じ計画)。
        np.random.seed(_palm_seed(palms[offered_hand]))
        pre_move = self._pre_move
        start_base_pose = None if pre_move is None else pre_move['end']
        planned = self.planner.plan(
            joint_positions, palms, offered_hand, attempt,
            start_base_pose=start_base_pose)
        if pre_move is not None and not (
                planned['result'].get('solved')
                and planned['motion'] is not None):
            # 解けなければ (首を戻し始める前なら) 台車は動かさない。
            with self._pre_move_lock:
                pre_move['plan_failed'] = True
        result, motion = planned['result'], planned['motion']
        palm = palms[offered_hand]
        if motion is not None and planned.get('transition_early'):
            self._start_early_transition(planned['transition_early'], motion)

        if motion is not None:
            display_waypoints, n_approach = build_display_waypoints(
                motion, result)
            initial_pos = self._initial_base_coords.worldpos()
            lead_in_start = [initial_pos[0], initial_pos[1], 0.0]
            if start_base_pose is not None:
                # 先に動かした台車の待機点から (表示の系は差し出し時の base_link
                # 系と同じ向き)。
                lead_in_start = [
                    lead_in_start[i] + float(start_base_pose[i])
                    for i in range(3)]
            prepend_waypoints = phm.build_lead_in_waypoints(
                lead_in_start,
                motion['waypoints'][0], motion['joint_names'],
                start_joint_angles=dict(zip(
                    self._initial_joint_names,
                    self._initial_joint_angle_vector)))
            n_prepend = len(prepend_waypoints)
            display_waypoints = prepend_waypoints + display_waypoints
            n_transition = len(transition_waypoints(motion))
        else:
            display_waypoints, n_prepend, n_approach = None, 0, 0
            n_transition = 0
        with self._lock:
            self._current_result = result
            self._current_motion = motion
            self._current_palm = palm
            self._current_offered_hand = offered_hand
            self._display_waypoints = display_waypoints
            self._display_n_prepend = n_prepend
            self._display_n_approach = n_approach
            self._display_n_transition = n_transition
        self._publish_plan()
        has_post_process = result.get('post_process') is not None
        executable = (
            args.auto_execute and self.ri is not None and result['solved']
            and has_post_process
            and motion is not None and display_waypoints is not None
            and self._execution_verified(motion))
        if pre_move is not None and not executable:
            with self._pre_move_lock:
                pre_move['plan_failed'] = True
        if motion is not None and not self._motion_verified(motion):
            print('[execute] 軌道の干渉検証に通らなかったため (verified={}, '
                  'lead_in_verified={})、--auto-execute でも実機を動かし'
                  'ません。'.format(
                      motion['verified'], motion['lead_in_verified']))
        elif motion is not None and not self._execution_verified(motion):
            print('[execute] 横並び移動が解けなかったため ({})、'
                  '--auto-execute でも実機を動かしません。'.format(
                      (motion.get('transition') or {}).get('reason')))
        if result['solved'] and not has_post_process:
            print('[execute] 押し込み姿勢が解けず ({}) 押し込み区間が'
                  'ないため、--auto-execute でも実機を動かしません。'.format(
                      spik.press_fail_summary() or '落ちた段は不明'))
        if display_waypoints is not None:
            self._set_waypoint_slider_range(len(display_waypoints) - 1)
        else:
            self._set_waypoint_slider_range(0)

        self._save_attempt(joint_positions, palms, result, motion)

        # 戻り値: 'execute' (実機で実行) / 'failed' (--auto-execute で失敗、
        # ARMED に戻る) / 'solved' (それ以外、RESET 待ち)。
        if executable:
            print('[auto-execute] IK・軌道計画が成功したため実機を動かします '
                  '(--auto-execute)。')
            return 'execute'
        if not (result['solved'] and has_post_process
                and motion is not None
                and self._execution_verified(motion)):
            speech = self._failure_speech(
                attempt, result, motion, joint_positions, palm, offered_hand)
            if args.auto_execute:
                # 台車を先に動かしていれば、出し直しの判定の基準の掌を待機点の
                # 系へ移す (そのままだと台車が動いた分を手が動いたとみなす)。
                self._last_failure = (
                    offered_hand, self._palm_in_pre_move_frame(palm),
                    self._say(speech, wait=True))
                # 次の差し出しは台車が止まってから受け付ける (骨格の系がずれない
                # よう)。
                self._wait_pre_move()
                return 'failed'
        return 'solved'

    def _failure_speech(self, attempt, result, motion, joint_positions, palm,
                        offered_hand):
        """実機を動かせなかったときの発話文を返す。

        手の出し方が原因なら reachability map で近い解ける出し方との差を助言し、
        接近途中の干渉・横並び移動の失敗なら対応する ``SPEECH_*_FAIL_TEXT`` を返す。
        """
        cause = self._failure_cause(result, motion)
        if cause == 'timeout':
            print('[advice] 試行{}: 計画の時間の上限で切れたため ({})、手の出し方は'
                  '助言しません。'.format(attempt, result.get('plan_timeout_stage')))
            self._log_debug(dict(event='advice', person=attempt, cause=cause,
                                 stage=result.get('plan_timeout_stage')))
            return self.speech['timeout_fail']
        if cause == 'approach':
            print('[advice] 試行{}: 接近の途中で干渉したため、手の出し方は'
                  '助言しません。'.format(attempt))
            self._log_debug(dict(event='advice', person=attempt, cause=cause))
            return self.speech['approach_fail']
        if cause == 'transition':
            print('[advice] 試行{}: 横並び移動が解けなかったため、手の出し方は'
                  '助言しません。'.format(attempt))
            self._log_debug(dict(event='advice', person=attempt, cause=cause))
            return self.speech['transition_fail']
        measure = hand_offer_advice.measure_offer(
            joint_positions, palm, offered_hand)
        advice, target = [], None
        if self.offer_advisor is not None and measure is not None:
            advice, target = self.offer_advisor.advise(measure, offered_hand)
        text = hand_offer_advice.advice_speech(advice, lang=self.speech_lang)
        if measure is not None:
            print('[advice] 試行{} ({}): 今の出し方 前{forward:.2f} 外{lateral:.2f} '
                  '高さ{height:.2f} m、指先 yaw{yaw:.0f} pitch{pitch:.0f}、'
                  'ひねり{roll:.0f} 度 -> {}'.format(
                      attempt, cause, text or '(助言なし)', **measure))
        self._log_debug(dict(
            event='advice', person=attempt, cause=cause, measure=measure,
            target=target, advice=[[k, d] for k, d, _ in advice], text=text))
        tail = text or self.speech['retry']
        return self.speech['fail_join'].join(
            t for t in (self.speech['fail'], tail) if t)

    @staticmethod
    def _failure_cause(result, motion):
        """実機を動かせなかった原因を ``timeout`` (計画の時間の上限で切れた。
        ``plan_timeout_stage`` に段)/``ik``/``no_press``/``near_hand``
        (干渉 NG が押し込み付近だけ)/``approach``/``transition`` に分類する。"""
        if result.get('plan_timed_out'):
            return 'timeout'
        if not result['solved']:
            return 'ik'
        if result.get('post_process') is None:
            return 'no_press'
        if motion is None or not motion['lead_in_verified']:
            return 'approach'
        if motion_verified(motion):
            return 'transition'
        distances = motion['waypoint_min_distances']
        margins = motion.get('waypoint_human_clearance_margins') or \
            [None] * len(distances)
        failed = [i for i, (d, c) in enumerate(zip(distances, margins))
                  if not phm.motion_passes([d], [c])]
        start = FAILURE_NEAR_HAND_FRACTION * (len(distances) - 1)
        if failed and min(failed) >= start:
            return 'near_hand'
        return 'approach'

    _motion_verified = staticmethod(motion_verified)

    def _start_transition_refine(self, job, motion):
        """寄せ (横並び移動の段階 2) と掌の向きを裏スレッドで解き、終わったら
        ``motion['transition_refined']`` に入れる (``_refined_transition_waypoints``
        が使う)。裏の計画は 1 つずつ行う。横並び移動を始める時点で終わって
        いなければ (``_refined_transition_waypoints``)、または次の裏の計画を
        始めるときは、止める合図で打ち切る (結果を使わないため)。"""
        stop = threading.Event()
        with self._lock:
            for previous in self._refine_stops.values():
                previous.set()
            self._refine_stops[id(motion)] = stop
            # 押し込み後の解き直し (_start_transition_resolve) が使う (最新の人だけ)。
            self._transition_jobs = {id(motion): job}
            self._resolve_jobs = {}

        def run():
            try:
                with self._refine_lock:
                    if stop.is_set():
                        print('[transition] 試行{}: 裏の計画 (寄せ) は始める前に'
                              '打ち切りました。'.format(job['attempt']))
                        return
                    t0 = time.time()
                    self._set_background_activity(
                        BACKGROUND_TRANSITION_REFINE)
                    try:
                        transition = self.planner.refine_transition(
                            job, stop=stop)
                    except sbs.TransitionStopped:
                        print('[transition] 試行{}: 裏の計画 (寄せ) を {:.1f} 秒で'
                              '打ち切りました (確保済みの横並び移動で進めるため)。'
                              .format(job['attempt'], time.time() - t0))
                        return
                    except Exception as e:  # noqa: BLE001 (確保済みの解で動ける)
                        print('[transition] 試行{}: 裏の計画 (寄せ) が失敗しま'
                              'した ({}: {})。確保済みの横並び移動を使います。'
                              .format(job['attempt'], type(e).__name__, e))
                        return
                    finally:
                        self._set_background_activity(None)
            finally:
                with self._lock:
                    if self._refine_stops.get(id(motion)) is stop:
                        del self._refine_stops[id(motion)]
            with self._lock:
                motion['transition_refined'] = transition
            # 計画の直後に保存した JSON に、裏の計画も書き足す。
            self._resave_motion(motion)
            approach = transition.get('approach') or {}
            print('[transition] 試行{}: 裏の計画 ({:.1f} 秒) 横並び移動 {}'
                  .format(job['attempt'], time.time() - t0,
                          sbs.transition_summary(transition)))
            log_debug_event(dict(
                event='transition_refine', person=job['attempt'],
                verified=transition['verified'],
                fraction=transition['fraction'],
                partial_fraction=transition.get('partial_fraction'),
                palm_facing=transition.get('palm_facing'),
                approach_lateral=approach.get('lateral_after'),
                approach_waypoints=approach.get('n_waypoints'),
                compute_time=time.time() - t0))

        threading.Thread(target=run, name='transition-refine',
                         daemon=True).start()

    def _refined_transition_waypoints(self, motion, secured_waypoints):
        """押し込みの後に実行する横並び移動の waypoint。裏の計画
        (``_start_transition_refine``) が終わり確保済みの解以上に進めていればそれ、
        でなければ ``secured_waypoints``。"""
        with self._lock:
            refined = motion.get('transition_refined')
            stop = self._refine_stops.get(id(motion))
        secured = motion.get('transition') or {}
        if refined is None:
            if stop is not None:
                # 間に合わなかった裏の計画は使わないので止める。
                stop.set()
            print('[execute] 裏の計画 (寄せ) が間に合わなかったため、確保'
                  '済みの横並び移動で進めます。')
            self._record_executed_transition(motion, 'secured')
            return secured_waypoints
        if (not refined.get('verified')
                or refined['fraction'] < secured.get('fraction', 0.0)):
            print('[execute] 裏の計画が確保済みの横並び移動より進めなかった'
                  'ため、確保済みの方で進めます。')
            self._record_executed_transition(motion, 'secured')
            return secured_waypoints
        self._record_executed_transition(motion, 'refined')
        approach = refined.get('approach') or {}
        print('[execute] 裏の計画の横並び移動を使います (掌は {}、寄せ '
              '{})。'.format(
                  refined.get('palm_facing'),
                  '横 {:.2f} -> {:.2f} m'.format(
                      approach['lateral_before'], approach['lateral_after'])
                  if approach.get('n_waypoints') else 'なし'))
        return transition_waypoints(dict(
            transition=refined, joint_names=motion['joint_names']))

    def _record_executed_transition(self, motion, which):
        """実行した横並び移動 (``which``: 'secured' = ``transition``、
        'refined' = ``transition_refined``、'resolved' =
        ``transition_resolved``) を ``motion`` と保存した JSON に残す。"""
        with self._lock:
            motion['transition_executed'] = which
        self._resave_motion(motion)

    def _start_transition_resolve(self, motion, press_wp, joint_names):
        """押し込みを解き直した姿勢 ``press_wp`` が
        決まったら、そこから横並び移動 (寄せまで、掌の向きは全部) を別プロセス
        で解き直し始める (結果は ``_resolved_transition_waypoints``)。

        計画の押し込み姿勢から解いた横並び移動に解き直しの関節角の差を足すと
        (``_execute_transition``)、途中の姿勢は干渉・人の腕の楽さを確かめて
        いないため。裏の計画 (寄せ) がまだ動いていれば、その結果を予備に残す
        ため解き直さない。接近中の横並び移動が解けなかったときも解き直す
        (job は ``_start_early_transition`` が残す。予備が無いので、
        呼び出し元は ``TRANSITION_RESOLVE_FALLBACK_WAIT`` まで結果を待つ)。"""
        worker = self.planner.worker
        if worker is None or not worker.alive():
            return
        with self._lock:
            job = self._transition_jobs.get(id(motion))
            running = id(motion) in self._refine_stops
        if job is None:
            return
        if running:
            print('[transition] 裏の計画 (寄せ) がまだ終わっていないため、押し込み'
                  '後の姿勢からの横並び移動の解き直しはしません。')
            return
        # 予備の解の掌の向き・下ろし方から試す (速く解け、寄せ後も近くなる)。
        backup = self._backup_transition(motion)
        hint = None
        if (backup.get('verified') and backup.get('fraction', 0.0) >= 1.0
                and backup.get('arm_deg') is not None):
            hint = dict(palm_facing=backup.get('palm_facing'),
                        arm_deg=float(backup['arm_deg']),
                        abduction_deg=float(backup['abduction_deg']))
        payload = dict(
            job, kind='resolve',
            press_joints={name: float(angle) for name, angle in zip(
                joint_names, press_wp['joint_angle_vector'])},
            press_base=[float(v) for v in press_wp['base_position'][:2]],
            press_yaw=float(press_wp['base_yaw']),
            time_limit=TRANSITION_RESOLVE_TIME_LIMIT, hint=hint)
        with self._lock:
            previous = self._resolve_jobs.get(id(motion))
        if previous is not None:
            worker.cancel(previous[0])
        job_id = worker.submit(payload)
        with self._lock:
            self._resolve_jobs[id(motion)] = (
                job_id, time.time(),
                np.asarray(press_wp['joint_angle_vector'], dtype=np.float64))
        print('[transition] 押し込み後の姿勢から横並び移動を別プロセスで解き直し'
              'ます。')

    def _backup_transition(self, motion):
        """押し込み後の解き直しが使えないときの予備の横並び移動: 裏の計画
        (``transition_refined``) が確保済みの解以上に進めていればそれ、でなければ
        確保済みの解 (無ければ空の dict)。"""
        with self._lock:
            refined = motion.get('transition_refined')
            secured = motion.get('transition') or {}
        return (refined if refined is not None and refined.get('verified')
                and refined['fraction'] >= secured.get('fraction', 0.0)
                else secured)

    def _early_transition_failed(self, motion):
        """接近の実行中に解いた横並び移動が、解けずに終わっているか (解いて
        いない・まだ解いている・解けたなら False)。"""
        with self._lock:
            pending = self._early_transitions.get(id(motion))
            transition = motion.get('transition') or {}
        return (pending is not None and pending.is_set()
                and not transition.get('verified'))

    def _should_resolve(self, motion, refined):
        """押し込みの姿勢から横並び移動を解き直すか: 押し込みを解き直せた
        (``refined``) か、接近中の横並び移動が解けなかったとき (押し込み姿勢を
        解き直せなくても、寄せまで解く探索は接近中の探索と違う解を見つける
        ことがある)。"""
        return bool(refined) or self._early_transition_failed(motion)

    def _has_pending_resolve(self, motion):
        """``motion`` の押し込み後の解き直し (``_start_transition_resolve``) を
        頼んでいて、まだ結果を受け取っていないか。"""
        with self._lock:
            return id(motion) in self._resolve_jobs

    def _resolved_transition_waypoints(self, motion, press_wp, timeout=0.0):
        """``_start_transition_resolve`` の解き直しが横並びまで解けていればその
        waypoint、でなければ None (呼び出し元は裏の計画・確保済みの解に差を
        足して使う)。解き直しを始めた押し込みの姿勢が実行した ``press_wp``
        と違えば (行けるところまで押し込んで待つ間の合わせ直しなど) 使わない。
        ``timeout`` [秒] まで解き直しの終わりを待つ (既定は待たない)。"""
        with self._lock:
            entry = self._resolve_jobs.pop(id(motion), None)
        if entry is None:
            return None
        job_id, t0, start_av = entry
        worker = self.planner.worker
        if start_av.shape != np.shape(press_wp['joint_angle_vector']) or \
                np.max(np.abs(start_av - np.asarray(
                    press_wp['joint_angle_vector']))) > 1e-6:
            worker.cancel(job_id)
            print('[execute] 押し込みの姿勢が解き直しを始めた後に変わったため、'
                  '解き直した横並び移動は使いません。')
            self._log_debug(dict(event='transition_resolve', used=False,
                                 reason='press_changed',
                                 elapsed=time.time() - t0))
            return None
        # 終わっていなければ timeout まで待つ (既定は待たず、予備に差を足す方で
        # 動く)。
        message = worker.wait(job_id, timeout=timeout)
        record = dict(event='transition_resolve', elapsed=time.time() - t0)
        if message is None or message[0] != 'refine':
            worker.cancel(job_id)
            reason = ('間に合わない' if message is None
                      else '打ち切り' if message[0] == 'stopped'
                      else message[2])
            print('[execute] 押し込み後の姿勢からの横並び移動の解き直しは使い'
                  'ません ({}、{:.1f} 秒)。'.format(reason, record['elapsed']))
            record.update(used=False, reason=reason)
            self._log_debug(record)
            return None
        transition = message[2]
        with self._lock:
            motion['transition_resolved'] = transition
        approach = transition.get('approach') or {}
        ok = bool(transition.get('verified')
                  and transition.get('fraction', 0.0) >= 1.0)
        record.update(
            used=ok, verified=bool(transition.get('verified')),
            fraction=transition.get('fraction'),
            palm_facing=transition.get('palm_facing'),
            approach_lateral=approach.get('lateral_after'),
            compute_time=transition.get('compute_time'),
            reason=None if ok else transition.get('reason'))
        if not ok:
            self._log_debug(record)
            print('[execute] 押し込み後の姿勢から横並びまで解けませんでした '
                  '({})。'.format(str(transition.get('reason'))[:200]))
            self._resave_motion(motion)
            return None
        # 予備 (裏の計画、使えなければ確保済みの解) より寄せ後が
        # RESOLVE_MAX_LATERAL_LOSS を超えて遠ければ予備を使う (近さを優先する。
        # 予備は差を終点で 0 へ戻して足す)。
        backup = self._backup_transition(motion)
        lateral = _final_lateral(transition)
        backup_lateral = _final_lateral(backup)
        record.update(lateral=lateral, backup_lateral=backup_lateral)
        if (lateral is not None and backup_lateral is not None
                and backup.get('verified')
                and lateral > backup_lateral + RESOLVE_MAX_LATERAL_LOSS):
            print('[execute] 押し込み後の姿勢から解き直した横並び移動は寄せ後が'
                  '{:.2f}m で、予備の {:.2f}m より遠いため予備を使います。'.format(
                      lateral, backup_lateral))
            record['used'] = False
            record['reason'] = 'farther'
            self._log_debug(record)
            self._resave_motion(motion)
            return None
        self._log_debug(record)
        self._record_executed_transition(motion, 'resolved')
        print('[execute] 押し込み後の姿勢から解き直した横並び移動を使います '
              '(掌は {}、寄せ {}、{:.1f} 秒)。'.format(
                  transition.get('palm_facing'),
                  '横 {:.2f} -> {:.2f} m'.format(
                      approach['lateral_before'], approach['lateral_after'])
                  if approach.get('n_waypoints') else 'なし',
                  record['elapsed']))
        return transition_waypoints(dict(
            transition=transition, joint_names=motion['joint_names']))

    def _resave_motion(self, motion):
        """``_save_attempt`` で保存した ``motion`` の JSON を、今の内容で
        書き直す (保存していなければ何もしない)。失敗しても試行は続ける。
        表示ツール向けの ``~plan`` も出し直す。"""
        with self._lock:
            current = motion is self._current_motion
        if current:
            self._publish_plan()
        path = self._motion_paths.get(id(motion))
        if path is None:
            return
        try:
            with self._lock:
                json_io.save_json(path, motion)
        except Exception as e:  # noqa: BLE001 (保存の失敗で実機を止めない)
            print('[save] 軌道の JSON を書き直せませんでした: {!r}'.format(e))

    def _execution_verified(self, motion):
        """実機で実行してよい軌道か。接近・押し込みが検証に通り、横並び
        移動も解けていること (接近の実行中に解いている間は、
        接近・押し込みだけで実行してよい)。"""
        if not motion_verified(motion):
            return False
        with self._lock:
            pending = self._early_transitions.get(id(motion))
            transition = motion.get('transition')
        if pending is not None and not pending.is_set():
            return True
        return bool(transition and transition.get('verified'))

    def _start_early_transition(self, job, motion):
        """接近の実行中に、横並び移動 (寄せなし) を裏スレッドで解き、
        ``motion['transition']`` に入れる。解けたら寄せの裏の計画も続けて
        始める。寄せの裏の計画と同じ ``_refine_lock`` で 1 つずつ行う。"""
        done = threading.Event()
        with self._lock:
            self._early_transitions[id(motion)] = done
            # 前の人の寄せの裏の計画が残っていれば止める (同じロックを待つため)。
            for previous in self._refine_stops.values():
                previous.set()

        def run():
            transition = refine_job = None
            try:
                with self._refine_lock:
                    t0 = time.time()
                    self._set_background_activity(
                        BACKGROUND_TRANSITION_EARLY)
                    try:
                        transition, refine_job = \
                            self.planner.plan_transition_early(job)
                    finally:
                        self._set_background_activity(None)
                print('[transition] 試行{}: 実行中に横並び移動を {:.1f} 秒で'
                      '解きました ({})。'.format(
                          job['attempt'], time.time() - t0,
                          '検証 OK' if transition['verified'] else '解けず'))
            except Exception as e:  # noqa: BLE001 (押し込みまでは続ける)
                print('[transition] 試行{}: 実行中の横並び移動の計画が失敗しま'
                      'した ({}: {})。'.format(
                          job['attempt'], type(e).__name__, e))
            finally:
                with self._lock:
                    if transition is not None:
                        motion['transition'] = transition
                        if not transition['verified']:
                            # 解けなくても、押し込みを解き直せたらその姿勢から
                            # 解き直す (_start_transition_resolve) ために job を
                            # 残す (解けたときは裏の計画の始めで残す)。
                            self._transition_jobs = {id(motion): job}
                            self._resolve_jobs = {}
                done.set()
            self._resave_motion(motion)
            if refine_job is not None:
                self._start_transition_refine(refine_job, motion)

        threading.Thread(target=run, name='transition-early',
                         daemon=True).start()

    def _wait_early_transition(self, motion):
        """接近の実行中に解いている横並び移動を待ち、実行する
        waypoint (解けなければ空) を返す。実行中に解いていなければ None。"""
        with self._lock:
            pending = self._early_transitions.get(id(motion))
        if pending is None:
            return None
        if not pending.is_set():
            self._set_activity(STAGE_TRANSITION_WAIT)
            t0 = time.time()
            pending.wait()
            print('[execute] 横並び移動の計画を {:.1f} 秒待ちました。'.format(
                time.time() - t0))
        with self._lock:
            waypoints = transition_waypoints(motion)
            # id は使い回されうるので、待ち終えたら外す。
            self._early_transitions.pop(id(motion), None)
        return waypoints

    def _save_attempt(self, joint_positions, palms, result, motion):
        """試行の骨格/掌/IK 結果/軌道を JSON で保存する (``--save-dir``、無ければ
        ``LOG_DIR``)。失敗しても試行は続ける。"""
        try:
            self._save_attempt_files(joint_positions, palms, result, motion)
        except Exception as e:  # noqa: BLE001 (保存の失敗で実機を止めない)
            print('[save] 試行の JSON を保存できませんでした: {!r}'.format(e))

    def _save_attempt_files(self, joint_positions, palms, result, motion):
        root = self.args.save_dir or LOG_DIR
        stamp = time.strftime('%Y%m%d_%H%M%S')
        name = '{}.json'.format(stamp)
        skeleton_dir = os.path.join(root, 'skeletons')
        palm_dir = os.path.join(root, 'palms')
        handshake_dir = os.path.join(root, 'handshakes')
        motion_dir = os.path.join(root, 'motions')
        dirs = [skeleton_dir, palm_dir, handshake_dir]
        if motion is not None:
            dirs.append(motion_dir)
        for d in dirs:
            os.makedirs(d, exist_ok=True)
        json_io.save_json(
            os.path.join(skeleton_dir, name),
            dict(skeleton=dict(joint_positions={
                k: list(v) for k, v in joint_positions.items()}, height=0.0)))
        json_io.save_json(os.path.join(palm_dir, name), palms)
        json_io.save_json(os.path.join(handshake_dir, name), result)
        if motion is not None:
            path = os.path.join(motion_dir, name)
            with self._lock:
                json_io.save_json(path, motion)
                # 裏の計画が終わったら書き足す (_resave_motion)。
                self._motion_paths[id(motion)] = path
            subdirs = '{skeletons,palms,handshakes,motions}'
        else:
            subdirs = '{skeletons,palms,handshakes}'
        log_debug('[save] {} に保存しました (view_handshake_motion.py '
                  '--skeleton-dir <dir>/skeletons --handshake-dir '
                  '<dir>/handshakes --motion-dir <dir>/motions で後から '
                  '見返せる)。'.format(
                      os.path.join(root, subdirs, name)))

    def _set_waypoint_slider_range(self, max_index):
        """スライダーの範囲を ``[0, max_index]`` にし、waypoint 0 を表示する。"""
        if self.viewer is None:
            return
        self.waypoint_slider.max = max_index
        self.waypoint_slider.value = 0
        self._apply_current_waypoint()

    def _apply_current_waypoint(self):
        """スライダーの現在値の姿勢 (軌道が無ければ IK 結果か初期位置) を
        ``self.display_robot`` に反映する (実機の姿勢を表示中なら何もしない)。"""
        if self.viewer is None or self._real_pose_active():
            return
        with self._lock:
            result = self._current_result
            motion = self._current_motion
            display_waypoints = self._display_waypoints
        # 途中の不整合な姿勢が spin() の redraw に描かれないよう redraw まで lock 内で行う。
        with self._viewer_lock:
            if display_waypoints is not None:
                index = min(int(self.waypoint_slider.value),
                           len(display_waypoints) - 1)
                apply_waypoint_pose(
                    self.display_robot, motion['joint_names'],
                    display_waypoints, index)
            elif result is not None:
                apply_result_pose(self.display_robot, result,
                                  use_post_process=False)
            else:
                phm.arms_down_angles(self.display_robot,
                                     self.display_robot.joint_list)
                self.display_robot.base_link.newcoords(
                    self._initial_base_coords.copy_worldcoords())
            sync_robot_collision_overlay(
                self.robot_collision_overlay, self.display_robot)
            self.viewer.redraw()
        self._refresh_collision_pairs_text()

    def _real_pose_active(self):
        """画面のロボットを実機の姿勢 (/joint_states・odom) で出しているか。"""
        checkbox = getattr(self, 'show_real_pose_checkbox', None)
        with self._lock:
            received = self._real_joint_angles is not None
        return checkbox is not None and checkbox.value and received

    def _update_real_pose(self):
        """``self.display_robot`` を実機の関節角と台車位置にする。台車は差し出し手が
        決まった時点の台車 (それまでは今の台車) を原点にした位置に置く。"""
        if not self._real_pose_active():
            return
        with self._lock:
            angles = dict(self._real_joint_angles)
            ref = self._real_pose_ref
        world_from_base = self._initial_base_coords.T()
        if ref is not None:
            odom_from_base = self._lookup_odom_from_base()
            if odom_from_base is not None:
                world_from_base = (world_from_base @ np.linalg.inv(ref)
                                   @ odom_from_base)
        with self._viewer_lock:
            for joint in self.display_robot.joint_list:
                if joint.name in angles:
                    joint.joint_angle(angles[joint.name])
            self.display_robot.base_link.newcoords(Coordinates(
                pos=world_from_base[:3, 3], rot=world_from_base[:3, :3]))
            sync_robot_collision_overlay(
                self.robot_collision_overlay, self.display_robot)

    def _refresh_collision_pairs_text(self):
        """表示中の姿勢で指ありの事後検証をやり直し、表示用文字列を更新する
        (人体は画面の Cylinder を使う)。"""
        colliding = colliding_link_pairs(
            self.hand_verification_pairs,
            self._current_obstacle_links,
            tolerance=spik.DEFAULT_COLLISION_VERIFY_TOLERANCE)
        self._collision_pairs_text = collision_pairs_text(colliding)

    def _move_to_initial_pose(self):
        """実機の全身を初期姿勢へ動かす。

        初期姿勢に含まれない関節 (指など) は実機の現在値のまま (``self.real_robot``
        は未同期なので先に反映)。終わったら (失敗しても) ``self._initial_pose_done``
        を set する。
        """
        try:
            self._move_to_initial_pose_body()
        finally:
            self._initial_pose_done.set()
            if self.state == 'armed':
                self._set_armed_activity()

    def _set_armed_activity(self):
        self._set_activity(STAGE_ARMED if self._retry_reference is None
                           else STAGE_ARMED_RETRY)

    def _move_to_initial_pose_body(self):
        try:
            current_av = self.ri.angle_vector()
        except RuntimeError as exc:
            print('[ARM] 実機の関節角を取得できなかったため、姿勢を初期化 '
                  'する動作をスキップしました ({})。'.format(exc))
            return
        self.real_robot.angle_vector(current_av)
        name_to_initial_angle = dict(
            zip(self._initial_joint_names, self._initial_joint_angle_vector))
        for joint in self.real_robot.joint_list:
            if joint.name in name_to_initial_angle:
                joint.joint_angle(name_to_initial_angle[joint.name])
        target_av = self.real_robot.angle_vector()
        max_delta_deg = float(np.rad2deg(np.max(np.abs(
            self.ri.sub_angle_vector(target_av, current_av)))))
        if max_delta_deg < ARM_INITIAL_POSE_SKIP_DEG:
            print('[ARM] 腕・首はすでに初期姿勢です (最大 {:.1f}deg)。'.format(
                max_delta_deg))
            return
        move_time, = self._limited_time_list(
            [target_av], None,
            [float(np.clip(max_delta_deg / ARM_INITIAL_POSE_SPEED_DEG,
                           ARM_INITIAL_POSE_MIN_TIME,
                           ARM_INITIAL_POSE_MAX_TIME))],
            start_av=current_av)
        self.ri.angle_vector(target_av, move_time)
        self.ri.wait_interpolation()
        print('[ARM] 腕・首を初期姿勢に戻しました (最大 {:.0f}deg、{:.1f} 秒)。'.format(
            max_delta_deg, move_time))

    def _nod_head(self, look_at=None):
        """首を ``HEAD_NOD_PITCH_DEG`` まで下げて初期角度に戻す。終わったら (失敗しても)
        ``self._nod_done`` を set する。``head_controller`` のみに送り腕のゴールは
        打ち切らない。``look_at`` (base_link 系の点の掌) が
        あれば、下げるときはその点を見る (向けなければ通常のうなずき)。"""
        try:
            current_av = np.asarray(self.ri.angle_vector(), dtype=np.float64)
            joint_list = self.real_robot.joint_list
            look_av = None
            if look_at is not None:
                # 視線のロボットは首の追従と共有 (追従は止めてあるが念のため)。
                with self._head_lock:
                    look_av = self._neck_toward(current_av, look_at)
            neck_index = joint_list.index(self.real_robot.neck_p_joint)
            initial_angle = dict(zip(
                self._initial_joint_names,
                self._initial_joint_angle_vector))[
                    self.real_robot.neck_p_joint.name]
            tracking_yaw = self._head_tracking_yaw
            if tracking_yaw is not None:
                current_av[joint_list.index(
                    self.real_robot.neck_y_joint)] = tracking_yaw
            down_av = current_av.copy()
            down_av[neck_index] = np.deg2rad(HEAD_NOD_PITCH_DEG)
            if look_av is not None:
                down_av = look_av
            up_av = current_av.copy()
            up_av[neck_index] = initial_angle
            time_list = self._limited_time_list(
                [down_av, up_av], None,
                [HEAD_NOD_MOVE_TIME, HEAD_NOD_MOVE_TIME])
            self.ri.angle_vector_sequence(
                [down_av, up_av], time_list, controller_type='head_controller')
            returning = threading.Timer(float(time_list[0]),
                                        self._nod_returning.set)
            returning.daemon = True
            returning.start()
            self.ri.wait_interpolation(controller_type='head_controller')
            log_debug('[nod] 首を {} {:.0f} 度まで下げて {:.0f} 度に戻しました '
                  '({:.2f} 秒)。'.format(
                      '差し出した手へ向けて' if look_av is not None else '',
                      np.rad2deg(down_av[neck_index]),
                      np.rad2deg(initial_angle), sum(time_list)))
        except Exception as exc:  # noqa: BLE001  (うなずけなくても握手の実行は止めない)
            print('[nod] うなずきに失敗しました ({})。'.format(exc))
        finally:
            self._nod_returning.set()
            self._nod_done.set()

    def _capture_ref_then_nod(self, pre_move, look_at):
        """台車を待機点へ動かすなら、今 (台車が止まっている間) の odom を
        ``pre_move`` に取り、基準スキャンを別スレッドで取りながらうなずく.

        うなずきで動くのは首だけで LiDAR は台車にあるので、台車が動き出す前
        (``_send_pre_move_after_nod``・実行は ``ref_ready`` を待つ) に取れば
        同じ。スキャンは差し出しの確定で購読を始めるので、届くまで回線越しに
        少しかかる (うなずきは待たせない)。区間先頭 (補正の基準) はこの動く前の
        位置になる。"""
        if pre_move is not None:
            try:
                pre_move['start_odom'] = self.ri.odom
            except Exception as exc:  # noqa: BLE001  (取れなければ送る直前の odom)
                print('[pre-move][WARN] 動く前の odom を取れませんでした '
                      '({!r})。'.format(exc))
            if self.args.base_correction == 'scan':
                threading.Thread(target=self._capture_pre_move_ref,
                                 args=(pre_move,), daemon=True).start()
            else:
                pre_move['ref_ready'].set()
        self._nod_head(look_at)

    def _capture_pre_move_ref(self, pre_move):
        """動く前の基準スキャンを ``pre_move['ref_scan']`` に取り、``ref_ready`` を
        set する (取れなければ odom だけで補正)。"""
        try:
            t0 = time.time()
            pre_move['ref_scan'] = self._capture_scan_msg(
                timeout=REF_SCAN_CAPTURE_TIMEOUT)
            log_debug('[pre-move] 基準スキャンを {:.2f} 秒で取りました。'.format(
                time.time() - t0))
        except Exception as exc:  # noqa: BLE001
            print('[pre-move][WARN] 動く前の基準スキャンを取れませんでした '
                  '({!r})。'.format(exc))
        finally:
            pre_move['ref_ready'].set()

    def _neck_toward(self, current_av, target):
        """実機の関節角 ``current_av`` の首 (ヨー・ピッチ) だけを、カメラ光軸が
        ``target`` (base_link 系) を向くように変えた関節角。視線のロボットが無い・
        首ヨーの可動域の外なら None。"""
        gaze_robot = self._gaze_robot
        if gaze_robot is None:
            return None
        joint_list = self.real_robot.joint_list
        index = {joint.name: i for i, joint in enumerate(joint_list)}
        for joint in gaze_robot.joint_list:
            if joint.name in index:
                joint.joint_angle(current_av[index[joint.name]])
        target = np.asarray(target, dtype=np.float64)
        if not self._seed_neck_yaw(gaze_robot, target):
            return None
        spik._reaim_gaze(gaze_robot, spik.camera_optical_coords(gaze_robot),
                         target, HEAD_TRACK_IK_STOP, HEAD_TRACK_IK_RTHRE)
        av = np.asarray(current_av, dtype=np.float64).copy()
        av[index[self.real_robot.neck_y_joint.name]] = \
            gaze_robot.neck_y_joint.joint_angle()
        av[index[self.real_robot.neck_p_joint.name]] = \
            gaze_robot.neck_p_joint.joint_angle()
        av[index[self.real_robot.neck_r_joint.name]] = \
            spik.NECK_ROLL_FIXED_ANGLE
        return av

    def _prepare_pre_move(self, joint_positions, palm, handshake_t0):
        """差し出し手が決まったら待機点 (``pre_move_target``) を決め、計画は
        待機点から解く。台車はうなずきで首を戻し始めてから動かす
        (``_send_pre_move_after_nod``)。動かす量が ``PRE_MOVE_MIN_DISTANCE``
        未満なら動かさない (``self._pre_move`` は None)。"""
        end = pre_move_goal(palm['position'],
                            spik.human_standing_xy(joint_positions))
        distance = float(np.linalg.norm(end[:2]))
        if distance < PRE_MOVE_MIN_DISTANCE:
            print('[pre-move] 既に人の手に近い (待機点まで {:.2f} m) ため、'
                  '台車は先に動かしません。'.format(distance))
            return
        pre_move = dict(end=end, state='pending', plan_failed=False,
                        start_odom=None, ref_scan=None, sent_time=None,
                        duration=None, ref_ready=threading.Event())
        self._pre_move = pre_move
        threading.Thread(target=self._send_pre_move_after_nod,
                         args=(pre_move, handshake_t0), daemon=True).start()

    def _send_pre_move_after_nod(self, pre_move, handshake_t0):
        """うなずきで首を戻し始めたら、腕・首はそのままで台車だけ待機点へ
        動かし始める (計画の終わりは待たない)。実行は走っている台車の今の
        位置・速度から接近へつないで差し替える (``_execute_waypoint_segment``・
        ``_send_no_stop_approach`` の ``splice``)。計画が既に失敗していれば
        動かさない。"""
        self._nod_returning.wait(timeout=10.0)
        # 基準スキャンは台車が動き出す前に取る (_capture_ref_then_nod)。
        t0 = time.time()
        if not pre_move['ref_ready'].is_set():
            pre_move['ref_ready'].wait(timeout=REF_SCAN_CAPTURE_TIMEOUT + 1.0)
            print('[pre-move] 基準スキャンを {:.2f} 秒待ってから台車を動かします。'
                  .format(time.time() - t0))
        with self._pre_move_lock:
            if (pre_move is not self._pre_move
                    or pre_move['state'] != 'pending'
                    or pre_move['plan_failed']):
                return
            end = pre_move['end']
            points = [[float(end[0]), float(end[1]), 0.0]]
            time_list = self._limited_time_list(
                None, points, [MIN_SEGMENT_TIME])
            if pre_move['start_odom'] is None:
                pre_move['start_odom'] = self.ri.odom
            self._send_base_trajectory(points, time_list, wait=False)
            pre_move.update(state='sent', sent_time=time.time(),
                            duration=float(sum(time_list)))
        distance = float(np.linalg.norm(end[:2]))
        print('[pre-move] 首を戻し始めたので、差し出しから {:.2f} 秒で台車を'
              '待機点へ動かし始めました ({:.2f} m、{:.1f} 秒)。'.format(
                  time.time() - handshake_t0, distance, pre_move['duration']))
        log_debug_event(dict(
            event='pre_move', end=[float(v) for v in end], distance=distance,
            duration=pre_move['duration'],
            since_offer=time.time() - handshake_t0))

    def _pre_move_sent(self):
        """台車を待機点へ送ったか (骨格・掌の系を待機点の系へ移すかどうか)。"""
        pre_move = self._pre_move
        if pre_move is None:
            return False
        with self._pre_move_lock:
            return pre_move['state'] == 'sent'

    def _wait_pre_move(self):
        """待機点へ送った台車 (``self._pre_move``) が止まるまで待ち、待機点との
        ずれ (odom) をログに出す。送っていなければ何もしない。"""
        pre_move = self._pre_move
        if (pre_move is None or not self._pre_move_sent()
                or pre_move.get('done')):
            return
        t0 = time.time()
        self.ri.move_base_trajectory_action.wait_for_result()
        pre_move['done'] = True
        x0, y0, yaw0 = self._odom_pose(pre_move['start_odom'])
        x1, y1, yaw1 = self._odom_pose(self.ri.odom)
        c, s = math.cos(yaw0), math.sin(yaw0)
        dx, dy = x1 - x0, y1 - y0
        actual = np.array([c * dx + s * dy, -s * dx + c * dy])
        error = float(np.linalg.norm(actual - pre_move['end'][:2]))
        print('[pre-move] 待機点に着きました (止まるまで待った時間 {:.2f} 秒、'
              '待機点とのずれ {:.0f} mm、向き {:.1f} 度)。'.format(
                  time.time() - t0, error * 1e3,
                  math.degrees(math.atan2(math.sin(yaw1 - yaw0),
                                          math.cos(yaw1 - yaw0)))))

    def _palm_in_pre_move_frame(self, palm):
        """掌 ``palm`` (差し出し時の base_link 系) を待機点の台車の系へ移した
        コピー (待機点へ送っていなければそのまま)。"""
        if not self._pre_move_sent() or palm is None:
            return palm
        moved = dict(palm)
        position = np.asarray(palm['position'], dtype=np.float64).copy()
        position[:2] = self._to_pre_move_frame(position[:2])
        moved['position'] = position.tolist()
        yaw = float(self._pre_move['end'][2])
        c, s = math.cos(yaw), math.sin(yaw)
        for key in ('x_axis', 'y_axis', 'z_axis', 'normal'):
            if palm.get(key) is None:
                continue
            v = np.asarray(palm[key], dtype=np.float64).copy()
            v[:2] = [c * v[0] + s * v[1], -s * v[0] + c * v[1]]
            moved[key] = v.tolist()
        return moved

    def _to_pre_move_frame(self, xy):
        """差し出し時の base_link 系の水平位置 ``xy`` (n, 2) を、待機点の台車の系へ
        移す (待機点へ送っていなければそのまま。接近の先頭へつないだときの
        基準スキャンは動く前の位置で取る)。"""
        xy = np.asarray(xy, dtype=np.float64)
        if not self._pre_move_sent():
            return xy
        end = self._pre_move['end']
        c, s = math.cos(end[2]), math.sin(end[2])
        rel = xy - end[:2]
        return np.stack([c * rel[..., 0] + s * rel[..., 1],
                         -s * rel[..., 0] + c * rel[..., 1]], axis=-1)

    def _head_tracking_allowed(self):
        """首の追従・見渡しの指令を送ってよいか (ARMED で、復帰・うなずきが終わっている)。"""
        return (self.state == 'armed' and not self._busy
                and self._nod_done.is_set()
                and self._initial_pose_done.is_set())

    def _face_target(self, seen):
        """``self._head_person_seen`` の顔 (無ければ体幹) を、今の base_link 系に
        直した点 (見えていなければ None)。"""
        if seen is None:
            return None
        _, torso, face, odom_from_base_then = seen
        point = torso if face is None else face
        if odom_from_base_then is None:
            return point
        odom_from_base_now = self._lookup_odom_from_base()
        if odom_from_base_now is None:
            return point
        point_odom = odom_from_base_then @ np.append(point, 1.0)
        return np.linalg.solve(odom_from_base_now, point_odom)[:3]

    @staticmethod
    def _seen_target_odom(seen):
        """``seen`` の顔 (無ければ体幹) の odom 系の位置 (換算できなければ None)。"""
        _, torso, face, odom_from_base = seen
        if odom_from_base is None:
            return None
        point = torso if face is None else face
        return (odom_from_base @ np.append(point, 1.0))[:3]

    def _head_person_plausible(self, seen):
        """実行中 (``self._head_person_ref`` あり) の検出 ``seen`` が実行開始時の顔・体幹から
        ``HEAD_TRACK_MAX_DZ`` / ``HEAD_TRACK_MAX_DXY`` 以内か (実行中でなければ True)。"""
        ref = self._head_person_ref
        if ref is None:
            return True
        point = self._seen_target_odom(seen)
        if point is None:
            return False
        delta = point - ref
        return (abs(delta[2]) <= HEAD_TRACK_MAX_DZ
                and float(np.hypot(delta[0], delta[1])) <= HEAD_TRACK_MAX_DXY)

    @staticmethod
    def _seed_neck_yaw(gaze_robot, target):
        """視線 IK の前に、首ヨーの初期値を ``target`` (base_link 系) の方位に
        合わせる。``target`` の方位が首ヨーの可動域から ``HEAD_TRACK_YAW_OUT_MARGIN_DEG``
        を超えて外れていれば何もせず False。

        今の角度から解くだけだと、台車の回転で目標が背中側を通ったとき首ヨーが
        可動域の端に張り付き、目標が反対側へ出ても戻れない。今の角度と方位の差が
        ``HEAD_TRACK_RESEED_DEG`` を超えるときだけ方位から解き直す。"""
        joint = gaze_robot.neck_y_joint
        local = joint.parent_link.worldcoords().inverse_transform_vector(
            np.asarray(target, dtype=np.float64))
        yaw = math.atan2(float(local[1]), float(local[0]))
        margin = np.deg2rad(HEAD_TRACK_YAW_OUT_MARGIN_DEG)
        if yaw > joint.max_angle + margin or yaw < joint.min_angle - margin:
            return False
        if abs(yaw - joint.joint_angle()) > np.deg2rad(HEAD_TRACK_RESEED_DEG):
            joint.joint_angle(float(np.clip(yaw, joint.min_angle,
                                            joint.max_angle)))
        return True

    def _end_glance(self):
        """条件付きの見渡しを終える (やめる)。"""
        if self._glance is not None and self.multi_watcher is not None:
            self.multi_watcher.glance_done()
        self._glance = None

    def _glance_step(self, now, seen, current_yaw, pitch):
        """条件付きの見渡しで今向ける先。見渡していなければ None.

        見張り (``MultiPersonWatcher``) の依頼を受けたら、首ヨーを今の向きに
        近い側の端 (``HEAD_GLANCE_YAW_DEG``) → 反対の端の順に振って各端で
        ``HEAD_GLANCE_DWELL`` 秒見てから、見渡す前に見ていた人の顔 (体幹) へ
        ``HEAD_GLANCE_BACK_TIME`` 秒で戻る。人を追っている (``seen`` が新しい)
        ときだけ始める。見渡している間に手を出した人へ見る人が切り替わったら
        やめる。

        Returns
        -------
        ('angles', (首ヨー, 首ピッチ)) か ('point', base_link 系の点) か None。
        """
        glance = self._glance
        watcher = self.multi_watcher
        if glance is None:
            request = None if watcher is None else watcher.take_glance_request()
            if request is None:
                return None
            if seen is None or now - seen[0] >= HEAD_SCAN_START_DELAY:
                watcher.glance_done()
                return None
            speed = HEAD_GLANCE_SPEED_DEG
            yaw = np.deg2rad(HEAD_GLANCE_YAW_DEG)
            first = yaw if current_yaw >= 0 else -yaw
            end1 = (now + abs(np.rad2deg(first - current_yaw)) / speed
                    + HEAD_GLANCE_DWELL)
            end2 = end1 + 2.0 * HEAD_GLANCE_YAW_DEG / speed + HEAD_GLANCE_DWELL
            glance = self._glance = dict(
                steps=[(end1, (first, pitch)), (end2, (-first, pitch))],
                back=self._seen_target_odom(seen),
                back_end=end2 + HEAD_GLANCE_BACK_TIME,
                target_id=request['target_id'])
            # 見渡している間は今の人を見失っても選び直さない。
            watcher.hold_for(glance['back_end'] - now + 0.5)
            print('[head] 選んだ人が手を出さないので、左右を見渡してから戻ります。')
        elif watcher.target_id != glance['target_id']:
            # 見渡している間に手を出した人へ切り替わった: その人を追う。
            self._end_glance()
            return None
        for end, angles in glance['steps']:
            if now < end:
                return ('angles', angles)
        odom_from_base = self._lookup_odom_from_base()
        if (now >= glance['back_end'] or glance['back'] is None
                or odom_from_base is None):
            self._end_glance()
            return None
        return ('point', np.linalg.solve(
            odom_from_base, np.append(glance['back'], 1.0))[:3])

    def _head_tracking_loop(self):
        """ARMED 中、人が見えていればカメラ光軸を体幹へ向け、見えなくなって
        ``HEAD_SCAN_START_DELAY`` 秒たったら首ヨーを往復させて探す。

        ``head_controller`` のみに送る。差し出し手が決まると ``_try_handshake`` が
        ``self._head_lock`` の中で止める (うなずきのゴールを打ち切らないため)。
        ``self._head_face_tracking`` が set の間は状態によらず顔を追う (見失っても
        見渡さない)。
        """
        joint_list = self.real_robot.joint_list
        neck_y_index = joint_list.index(self.real_robot.neck_y_joint)
        neck_p_index = joint_list.index(self.real_robot.neck_p_joint)
        neck_r_index = joint_list.index(self.real_robot.neck_r_joint)
        gaze_robot = self._gaze_robot
        gaze_coords = spik.camera_optical_coords(gaze_robot)
        # 首以外 (腰・脚など) は毎回実機の角度に合わせる (実行中は動くため)。
        real_index = {joint.name: i for i, joint in enumerate(joint_list)}
        head_joint_names = {self.real_robot.neck_y_joint.name,
                            self.real_robot.neck_p_joint.name,
                            self.real_robot.neck_r_joint.name}
        body_joints = [
            (joint, real_index[joint.name]) for joint in gaze_robot.joint_list
            if joint.name in real_index and joint.name not in head_joint_names]
        initial_neck_p = gaze_robot.neck_p_joint.joint_angle()
        scan_yaw = np.deg2rad(HEAD_SCAN_YAW_DEG)
        # 視線のモデルの首の可動域 (restrict_neck_range で実機の届く範囲に狭めたもの) で切る。
        neck_p_joint = gaze_robot.neck_p_joint
        scan_pitches = [
            float(np.clip(initial_neck_p + np.deg2rad(offset),
                          neck_p_joint.min_angle, neck_p_joint.max_angle))
            for offset in HEAD_SCAN_PITCH_OFFSETS_DEG]
        mode = None  # 'face' / 'track' / 'scan' / None (止めている)
        # 見渡しの (首ヨー, 首ピッチ) の止まる向きの列と次の添字。
        scan_steps = []
        scan_index = 0
        scan_step_end_time = 0.0  # 今の向きで止まり終える時刻
        last_command = None  # 直近に送った追従の (首ヨー, 首ピッチ) [rad]
        base_av = None  # /joint_states に載らない関節の値 (最初に 1 回だけ待って取る)
        while not rospy.is_shutdown():
            time.sleep(HEAD_TRACK_PERIOD)
            try:
                with self._head_lock:
                    prev_mode = mode
                    hand = self._head_hand_following.is_set()
                    face = self._head_face_tracking.is_set() or hand
                    if not face and not self._head_tracking_allowed():
                        if mode is not None:
                            log_debug('[head] 首の追従・見渡しを止めました。')
                        # _head_tracking_yaw はうなずきが読むので残す。
                        mode = None
                        last_command = None
                        self._end_glance()
                        continue
                    with self._lock:
                        seen = self._head_person_seen
                        hand_seen = self._head_hand_seen
                    now = time.time()
                    if base_av is None:
                        base_av = np.asarray(self.ri.angle_vector(),
                                             dtype=np.float64)
                    current_av = self._latest_real_angle_vector(base_av)
                    if current_av is None:
                        rospy.logwarn_throttle(
                            5.0, '[head] /joint_states が {:.0f} 秒以上届いて'
                            'いないので首を動かしません。'.format(
                                HEAD_JOINT_STATES_MAX_AGE))
                        continue
                    for joint, index in body_joints:
                        joint.joint_angle(current_av[index])
                    target_av = current_av.copy()
                    target_av[neck_r_index] = spik.NECK_ROLL_FIXED_ANGLE
                    glance = (None if face else self._glance_step(
                        now, seen, current_av[neck_y_index], scan_pitches[0]))
                    if glance is not None:
                        # 条件付きの見渡し: 左右の端を見て、元の人へ戻る。
                        kind, value = glance
                        if kind == 'angles':
                            target_av[neck_y_index], target_av[neck_p_index] = \
                                value
                        else:
                            gaze_robot.neck_y_joint.joint_angle(
                                current_av[neck_y_index])
                            gaze_robot.neck_p_joint.joint_angle(
                                current_av[neck_p_index])
                            if not self._seed_neck_yaw(gaze_robot, value):
                                self._end_glance()
                                continue
                            spik._reaim_gaze(
                                gaze_robot, gaze_coords, value,
                                HEAD_TRACK_IK_STOP, HEAD_TRACK_IK_RTHRE)
                            target_av[neck_y_index] = \
                                gaze_robot.neck_y_joint.joint_angle()
                            target_av[neck_p_index] = \
                                gaze_robot.neck_p_joint.joint_angle()
                        speed = np.deg2rad(HEAD_GLANCE_SPEED_DEG)
                        mode = 'glance'
                        self._head_tracking_yaw = None
                    elif face:
                        # 実行中は人の顔 (螺旋以降は差し出し手の掌) を追う。見えなければ待つ。
                        track_mode = 'hand' if hand else 'face'
                        target = self._face_target(
                            hand_seen if hand else seen)
                        if target is None:
                            continue
                        # 掌は hover の視線の基準 (カメラより少し顔寄り) で追う。
                        track_coords = (
                            spik.gaze_coords(gaze_robot, spik.GAZE_HOVER_RATIO)
                            if hand else gaze_coords)
                        if mode != track_mode:
                            gaze_robot.neck_y_joint.joint_angle(
                                current_av[neck_y_index])
                            gaze_robot.neck_p_joint.joint_angle(
                                current_av[neck_p_index])
                        elif (spik._gaze_error(track_coords, target)
                              < np.deg2rad(HEAD_FACE_TRACK_DEADBAND_DEG)):
                            continue
                        if not self._seed_neck_yaw(gaze_robot, target):
                            # 首ヨーの可動域の外 (台車の背中側) は追わず今の向きで待つ。
                            continue
                        spik._reaim_gaze(
                            gaze_robot, track_coords, target,
                            HEAD_TRACK_IK_STOP, HEAD_TRACK_IK_RTHRE)
                        target_av[neck_y_index] = \
                            gaze_robot.neck_y_joint.joint_angle()
                        target_av[neck_p_index] = \
                            gaze_robot.neck_p_joint.joint_angle()
                        speed = np.deg2rad(HEAD_FACE_TRACK_SPEED_DEG)
                        if mode != track_mode:
                            log_debug('[head] {}を追います。'.format(
                                '差し出し手の掌' if hand else '人の顔'))
                        mode = track_mode
                    elif (seen is not None
                            and now - seen[0] < HEAD_SCAN_START_DELAY):
                        # 人の方を向く。追従中は前回の指令から解く。
                        if mode != 'track':
                            gaze_robot.neck_y_joint.joint_angle(
                                current_av[neck_y_index])
                            gaze_robot.neck_p_joint.joint_angle(
                                current_av[neck_p_index])
                        elif (spik._gaze_error(gaze_coords, seen[1])
                              < np.deg2rad(HEAD_TRACK_DEADBAND_DEG)):
                            continue
                        spik._reaim_gaze(
                            gaze_robot, gaze_coords, seen[1],
                            HEAD_TRACK_IK_STOP, HEAD_TRACK_IK_RTHRE)
                        target_av[neck_y_index] = \
                            gaze_robot.neck_y_joint.joint_angle()
                        target_av[neck_p_index] = \
                            gaze_robot.neck_p_joint.joint_angle()
                        speed = np.deg2rad(HEAD_TRACK_SPEED_DEG)
                        if mode != 'track':
                            log_debug('[head] 人の方を向きます。')
                        mode = 'track'
                        self._head_tracking_yaw = target_av[neck_y_index]
                    else:
                        # 見渡す。端・中央の各向きで止まって下も見る (最初は今向いている側の端へ)。
                        if mode == 'scan' and now < scan_step_end_time:
                            continue
                        if mode != 'scan':
                            sign = (1.0 if current_av[neck_y_index] >= 0
                                    else -1.0)
                            scan_steps = [
                                (yaw, pitch)
                                for yaw in (sign * scan_yaw, 0.0,
                                            -sign * scan_yaw, 0.0)
                                for pitch in scan_pitches]
                            scan_index = 0
                            log_debug('[head] 人が見えないので見渡します。')
                        yaw, pitch = scan_steps[scan_index]
                        scan_index = (scan_index + 1) % len(scan_steps)
                        target_av[neck_y_index] = yaw
                        target_av[neck_p_index] = pitch
                        speed = np.deg2rad(HEAD_SCAN_SPEED_DEG)
                        mode = 'scan'
                        self._head_tracking_yaw = None
                    command = target_av[[neck_y_index, neck_p_index]]
                    if (mode in ('face', 'hand', 'track', 'glance')
                            and prev_mode == mode and last_command is not None
                            and float(np.max(np.abs(command - last_command)))
                            < np.deg2rad(HEAD_TRACK_RESEND_DEG)):
                        continue
                    last_command = command.copy()
                    delta = float(np.max(np.abs(
                        target_av[[neck_y_index, neck_p_index]]
                        - current_av[[neck_y_index, neck_p_index]])))
                    time_list = self._limited_time_list(
                        [target_av], None,
                        [max(HEAD_TRACK_MIN_MOVE_TIME, delta / speed)],
                        start_av=current_av)
                    self.ri.angle_vector_sequence(
                        [target_av], time_list,
                        controller_type='head_controller')
                    scan_step_end_time = now + sum(time_list) + HEAD_SCAN_DWELL
            except Exception as exc:  # noqa: BLE001  (首が動かせなくても差し出しの検出は続ける)
                rospy.logwarn_throttle(
                    5.0, '[head] 首の追従・見渡しに失敗しました ({})。'.format(
                        exc))

    def _set_face_tracking(self, enabled):
        """実行中の首の顔追従を始める/止める (追従が無効なら何もしない)。
        止めるときは ``self._head_lock`` の中で行う。"""
        if self._gaze_robot is None:
            return
        with self._head_lock:
            if enabled:
                self._head_face_tracking.set()
            else:
                self._head_face_tracking.clear()

    def _begin_hand_follow(self, side, palm_base, normal_base):
        """首で差し出し手 ``side`` の掌を追い始める。``palm_base`` / ``normal_base``
        は今の base_link 系での計画時の掌の位置と法線 (検出までこの点を向く)。
        odom が引けなければ False。"""
        odom_from_base = self._lookup_odom_from_base()
        if odom_from_base is None:
            return False
        normal_odom = odom_from_base[:3, :3] @ np.asarray(normal_base)
        with self._lock:
            self._head_hand_seen = (
                time.time(), np.asarray(palm_base, dtype=np.float64), None,
                odom_from_base)
            self._hand_follow = dict(side=side, normal_odom=normal_odom)
            self._hand_palms_base.clear()
        with self._head_lock:
            self._head_hand_following.set()
        return True

    def _end_hand_follow(self):
        """差し出し手の掌の追従を止める (``_head_lock`` の中で止める)。"""
        with self._head_lock:
            self._head_hand_following.clear()
        with self._lock:
            self._hand_follow = None
            self._head_hand_seen = None

    def _update_hand_follow(self, hands, follow, camera_to_base,
                            odom_from_base_then, stamp):
        """このフレームの ``hands`` から、直前に追った掌に最も近い差し出し手の掌を
        ``self._head_hand_seen`` に反映する (無ければ変えない)。``stamp`` は
        撮影時刻 (rospy.Time)。"""
        if odom_from_base_then is None:
            return
        with self._lock:
            seen = self._head_hand_seen
        if seen is None:
            return
        point_odom = seen[3] @ np.append(seen[1], 1.0)
        expected = np.linalg.solve(odom_from_base_then, point_odom)[:3]
        expected_normal = odom_from_base_then[:3, :3].T @ follow['normal_odom']
        camera_position = np.asarray(camera_to_base)[:3, 3]
        best = None
        for hand in hands:
            if hand['score'] < HAND_FOLLOW_MIN_SCORE:
                continue
            joints = epp.hand_joint_positions(hand, follow['side'])
            palm = self.palm_estimator.estimate_palm(
                joints, follow['side'], camera_position, expected_normal)
            if palm is None:
                continue
            dist = float(np.linalg.norm(
                np.asarray(palm['position']) - expected))
            if dist <= HAND_FOLLOW_MAX_JUMP and (
                    best is None or dist < best[0]):
                best = (dist, np.asarray(palm['position'], dtype=np.float64))
        if best is not None:
            with self._lock:
                # 止められた後に書き戻さない。
                if self._hand_follow is follow:
                    self._head_hand_seen = (
                        time.time(), best[1], None, odom_from_base_then)
                    self._hand_palms_base.append((
                        stamp.to_sec(), time.time(), best[1],
                        odom_from_base_then))

    def _set_hand_tracking(self, enabled):
        """手の追跡 (毎フレームの Hands 検出) を始める/止める。"""
        with self._lock:
            self._hand_tracking = bool(enabled)

    def _send_head_to_waypoint(self, waypoint, joint_names):
        """首だけを ``waypoint`` の角度へ向かわせる (待たない)。"""
        name_to_angle = dict(zip(joint_names, waypoint['joint_angle_vector']))
        joint_list = self.real_robot.joint_list
        current_av = np.asarray(self.ri.angle_vector(), dtype=np.float64)
        target_av = current_av.copy()
        for joint in (self.real_robot.neck_y_joint,
                      self.real_robot.neck_p_joint,
                      self.real_robot.neck_r_joint):
            if joint.name in name_to_angle:
                target_av[joint_list.index(joint)] = name_to_angle[joint.name]
        delta = float(np.max(np.abs(target_av - current_av)))
        time_list = self._limited_time_list(
            [target_av], None,
            [max(HEAD_TRACK_MIN_MOVE_TIME,
                 delta / np.deg2rad(HEAD_FACE_TRACK_SPEED_DEG))])
        self.ri.angle_vector_sequence(
            [target_av], time_list, controller_type='head_controller')

    def _send_head_forward(self):
        """首を正面 (neck の y・p・r を 0) へ向かわせる (待たない)。"""
        joint_list = self.real_robot.joint_list
        current_av = np.asarray(self.ri.angle_vector(), dtype=np.float64)
        target_av = current_av.copy()
        for joint in (self.real_robot.neck_y_joint,
                      self.real_robot.neck_p_joint,
                      self.real_robot.neck_r_joint):
            target_av[joint_list.index(joint)] = 0.0
        delta = float(np.max(np.abs(target_av - current_av)))
        time_list = self._limited_time_list(
            [target_av], None,
            [max(HEAD_TRACK_MIN_MOVE_TIME,
                 delta / np.deg2rad(HEAD_FACE_TRACK_SPEED_DEG))])
        self.ri.angle_vector_sequence(
            [target_av], time_list, controller_type='head_controller')

    def _execute_on_robot(self):
        """計画済みの waypoint 列を実機に送る (``_execute_on_robot_body``)。
        途中で例外になっても顔追従・手の追跡は止める。"""
        self._hand_grasped = False
        self._initial_base_pose = None
        with self._lock:
            seen = self._head_person_seen
            self._head_person_ref = (
                None if seen is None else self._seen_target_odom(seen))
        done = False
        try:
            if self._execute_on_robot_body() != 'failed':
                self._set_activity(STAGE_DONE)
                done = True
        except Exception:
            # エラーは RESET するまで画面に残す。
            self._set_activity(STAGE_ERROR)
            raise
        finally:
            self._head_person_ref = None
            # 握った場合は試行終了時 (失敗時も) に開く。
            if self._hand_grasped:
                self._set_hand_grasp(False)
            self._set_face_tracking(False)
            self._end_hand_follow()
            self._set_hand_tracking(False)
            self._executing = False
            self._set_scan_wanted(False)
        if done and self.state == 'result':
            # 終わったら IDLE に戻し、RESET を押さなくても次の ARM (ボタン・声)
            # を受け付ける。実行中に ARM されていれば (armed) そのまま。
            self._reset('実行の終了')

    def _fail_before_execution(self):
        """計画は通ったが実行の直前に横並び移動が解けていないと分かったとき
        (接近の実行中に解く横並び移動が、実行より先に解けずに終わった場合)、
        計画の失敗 (``_solve_handshake`` の 'failed') と同じく理由を話して
        ARMED に戻る。"""
        pre_move = self._pre_move
        if pre_move is not None:
            with self._pre_move_lock:
                pre_move['plan_failed'] = True
        with self._lock:
            palm = self._current_palm
            offered_hand = self._current_offered_hand
        print('[advice] 横並び移動が解けなかったため、手の出し方は助言しません。')
        self._last_failure = (
            offered_hand, self._palm_in_pre_move_frame(palm),
            self._say(self.speech['transition_fail'], wait=True))
        self._wait_pre_move()
        self._reset_view()
        self._arm('失敗', move_to_initial_pose=False, wait_offer_change=True)

    def _hand_follow_target(self, waypoint, joint_names):
        """``waypoint`` に台車がいる前提での、計画時の掌の位置と法線
        (base_link 系)。計画の掌が無ければ None。"""
        with self._lock:
            planned_palm = self._current_palm
        if planned_palm is None:
            return None
        self._place_robot_at_waypoint(joint_names, waypoint)
        base = self.robot.base_link
        base_rot = base.worldrot().copy()
        base_pos = base.worldpos().copy()
        return (base_rot.T @ (np.asarray(planned_palm['position']) - base_pos),
                base_rot.T @ np.asarray(planned_palm['y_axis']))

    def _planning_joint_limits(self, joint_names):
        """``joint_names`` 順の計画用ロボット (``restrict_waist_range``・
        ``restrict_neck_range``・``restrict_leg_range`` などを掛けたもの) の
        下限・上限 [rad]。実機用の ``real_robot`` は URDF のままの可動域
        (waist_p 34.95° など、実機では届かない) なので使わない。"""
        unlimited = (-np.inf, np.inf)
        lower, upper = zip(*[self._planning_limits.get(name, unlimited)
                             for name in joint_names])
        return np.array(lower), np.array(upper)

    def _neck_indices(self, joint_names):
        """``joint_names`` の中の首 (ヨー・ピッチ・ロール) の添字。"""
        neck_names = {self.real_robot.neck_y_joint.name,
                      self.real_robot.neck_p_joint.name,
                      self.real_robot.neck_r_joint.name}
        return [i for i, name in enumerate(joint_names) if name in neck_names]

    def _hold_neck(self, waypoints, joint_names):
        """``waypoints`` の首の角度を今の実測値で固定したコピーを返す (手の追従で
        向いた首を押し込みの最初に戻さないため)。"""
        indices = self._neck_indices(joint_names)
        current = dict(zip(
            (joint.name for joint in self.real_robot.joint_list),
            np.asarray(self.ri.angle_vector(), dtype=np.float64)))
        held = []
        for wp in waypoints:
            vector = [float(v) for v in wp['joint_angle_vector']]
            for i in indices:
                vector[i] = float(current[joint_names[i]])
            held.append(dict(wp, joint_angle_vector=vector))
        return held

    def _execute_on_robot_body(self):
        """計画済みの waypoint 列を実機に送る。

        接近区間を 1 ゴールで送り、台車の位置ずれを補正してから押し込み区間、
        必要なら横並び移動を実行する。台車は costmap を使わず
        ``move_trajectory_sequence`` で直接送る。

        首は接近の直線 (lead-in) と横並び移動中は顔を追い (``_head_tracking_loop``)、
        螺旋〜押し込み直前は検出した差し出し手の掌を追う (見つかるまでは計画の掌)。
        押し込み区間は最後に向いていた首の角度のまま実行する。
        """
        with self._lock:
            result = self._current_result
            motion = self._current_motion
            display_waypoints = self._display_waypoints
            n_prepend = self._display_n_prepend
            n_approach = self._display_n_approach
            n_transition = self._display_n_transition
        if not self.args.auto_execute:
            print('[execute] --auto-execute が指定されていないため実機を '
                  '動かせません。')
            return
        if self.ri is None:
            print('[execute] 実機 (AeroROSRobotInterface) への接続に失敗 '
                  'しているため実機を動かせません。')
            return
        if result is None or not result.get('solved') or motion is None \
               or display_waypoints is None:
            print('[execute] IK・軌道計画が完了していないため実機を動かせ '
                  'ません。')
            return
        if not self._motion_verified(motion):
            print('[execute] 軌道の干渉検証に通っていないため実機を動かせ '
                  'ません (verified={}, lead_in_verified={})。'.format(
                      motion['verified'], motion['lead_in_verified']))
            return
        if not self._execution_verified(motion):
            print('[execute] 横並び移動が解けていないため実機を動かせ '
                  'ません。')
            self._fail_before_execution()
            return 'failed'

        self._set_activity(STAGE_NOD_WAIT)
        if not self._nod_done.wait(timeout=10.0):
            print('[execute] うなずきが 10 秒以内に終わらなかったため、'
                  '待たずに実行します。')
        # 動く前の位置 -> 待機点の直進 (腕はそのまま) を接近の先頭に足す
        # (区間先頭 = 動く前の位置 = 基準スキャンの位置)。待機点へ既に送って
        # いれば、走っている台車の今の位置・速度から残りへつないで差し替え、
        # 待機点で減速しない (splice)。
        pre_move = self._pre_move
        splice = None
        if pre_move is not None:
            with self._pre_move_lock:
                if pre_move['state'] == 'pending':
                    pre_move['state'] = 'merged'
                elif pre_move['state'] == 'sent':
                    splice = pre_move
            display_waypoints = execution_timing.prepend_base_move(
                display_waypoints, pre_move['end'])
            n_prepend += 1
            # 添字 n_prepend が接近の始点 (lead-in の終わり)。差し替えでは
            # ここより先の点は飛ばさない。
            pre_move['lead_end'] = n_prepend
            print('[pre-move] 待機点 ({:.2f} m 先) で止まらずに接近へ'
                  'つなぎます ({})。'.format(
                      float(np.linalg.norm(pre_move['end'][:2])),
                      '走っている台車の軌道を差し替え' if splice is not None
                      else 'まだ動いていない'))
            log_debug_event(dict(
                event='pre_move_merged', spliced=splice is not None,
                end=[float(v) for v in pre_move['end']],
                since_sent=(time.time() - pre_move['sent_time']
                            if splice is not None else None)))

        joint_names = motion['joint_names']
        # [:reach_boundary] が接近区間 (末尾が hover 目標)、[reach_boundary-1:]
        # が押し込み区間。末尾の n_transition 個は横並び移動。
        transition_waypoints_ = display_waypoints[
            len(display_waypoints) - n_transition:]
        display_waypoints = display_waypoints[
            :len(display_waypoints) - n_transition]
        reach_boundary = min(max(n_prepend + n_approach, 1),
                             len(display_waypoints))
        print('[execute] 実機で waypoint を {} 個実行します '
              '(接近={}個+押し込み={}個+横並び移動={}個)。'.format(
                  len(display_waypoints) + n_transition, reach_boundary,
                  len(display_waypoints) - reach_boundary, n_transition))

        self._say(self.speech['start'])
        # 動き出す前の台車の odom の姿勢 (前進は人と同じ向き = これの逆向きへ
        # 進む)。待機点へ動き出していれば (pre-move) その前の姿勢を使う (今の
        # odom は回り始めた後のことがある)。基準スキャンも同じ位置で取っている。
        start_odom = (pre_move.get('start_odom')
                      if pre_move is not None else None)
        self._initial_base_pose = self._odom_pose(
            start_odom if start_odom is not None else self.ri.odom)

        ref_scan = None
        exclude_centers = None
        scan_odometry_stop = None
        if self.args.base_correction == 'scan':
            if pre_move is not None:
                # 動く前の位置で取ったもの (取り終わるまで待つ)。骨格と同じ系。
                pre_move['ref_ready'].wait(
                    timeout=REF_SCAN_CAPTURE_TIMEOUT + 1.0)
                ref_scan, ref_msg = pre_move.get('ref_scan') or (None, None)
            else:
                ref_scan, ref_msg = self._capture_scan_msg(
                    timeout=REF_SCAN_CAPTURE_TIMEOUT)
            with self._lock:
                frozen = self._frozen_joint_positions
            if frozen:
                exclude_centers = np.array(
                    [p[:2] for p in frozen.values()], dtype=np.float64)
            if ref_scan is not None:
                scan_odometry_stop = self._start_scan_odometry(
                    ref_scan, ref_msg, exclude_centers)
        try:
            self._execute_with_scan(
                result, motion, display_waypoints, joint_names,
                reach_boundary, n_prepend, transition_waypoints_,
                ref_scan, exclude_centers, splice=splice)
        finally:
            self._stop_scan_odometry(scan_odometry_stop)

    def _execute_with_scan(self, result, motion, display_waypoints,
                           joint_names, reach_boundary, n_prepend,
                           transition_waypoints_, ref_scan, exclude_centers,
                           splice=None):
        """``_execute`` の基準スキャンを取った後の実行 (接近 -> 押し込み -> 横並び)。
        ``splice`` は待機点へ走っている台車の ``self._pre_move`` (接近を今の
        位置・速度からつないで送る)。"""

        # 接近の直線は首で顔を追い、螺旋に入ったら差し出し手の掌を追う (全身ゴール
        # 送信後に開始。螺旋の開始は time_list の累積時間)。押し込み直前の補正まで
        # 手の追跡も続ける。
        self._set_hand_tracking(True)
        offered_hand = result['offered_hand']
        follow_target = None
        if self._gaze_robot is not None:
            follow_target = self._hand_follow_target(
                display_waypoints[min(n_prepend, reach_boundary - 1)],
                joint_names)
        follow_timers = []
        with self._scan_odometry_lock:
            retarget = self._scan_odometry is not None

        def on_approach_sent():
            self._set_face_tracking(True)
            # 状態パネルを螺旋の開始で切り替える。
            timer = threading.Timer(
                float(sum(self._segment_time_list[:n_prepend + 1])),
                self._set_activity, args=(STAGE_SPIRAL,))
            timer.daemon = True
            follow_timers.append(timer)
            timer.start()
            if follow_target is None:
                return
            delay = float(sum(self._segment_time_list[:n_prepend + 1]))
            timer = threading.Timer(
                delay, self._begin_hand_follow,
                args=(offered_hand,) + tuple(follow_target))
            timer.daemon = True
            follow_timers.append(timer)
            timer.start()
            if retarget:
                # 螺旋に入ってから到着少し前まで、検出した掌に合わせて残りの台車
                # 軌道をずらす。
                total = float(sum(self._segment_time_list))
                deadline = time.time() + max(0.0, total - RETARGET_LEAD_MIN)
                timer = threading.Timer(
                    max(delay, total - RETARGET_LEAD_MAX),
                    self._retarget_approach,
                    args=(tail_stop, deadline, display_waypoints[0],
                          display_waypoints[reach_boundary - 1], joint_names,
                          result))
                timer.daemon = True
                follow_timers.append(timer)
                timer.start()

        self._tail_correction = None
        tail_stop = threading.Event()
        no_stop = None
        # 止まらない押し込み: 台車は手前の hover で先に着き、腕は hover へ伸び
        # 続ける間に手を検出し直して押し込みを解き直し、軌道を差し替える。
        # 途中までの押し込み (partial) は人の手を待つので、止まらない押し込み
        # にはしない (通常の流れで _wait_partial_press を通す)。
        if (reach_boundary < len(display_waypoints)
                and self.args.base_correction != 'none'
                and not (result.get('post_process') or {}).get('partial')):
            no_stop = self._plan_no_stop(display_waypoints, reach_boundary,
                                         joint_names, result)
        self._set_activity(STAGE_LEAD_IN)
        if no_stop is not None:
            # 止まらない押し込みの接近は首も計画の角度で送る。
            start_odom_coords, final_traj_point = self._send_no_stop_approach(
                no_stop, joint_names, on_sent=on_approach_sent,
                splice=splice)
        else:
            start_odom_coords, final_traj_point = \
                self._execute_waypoint_segment(
                    display_waypoints[:reach_boundary], joint_names,
                    on_sent=on_approach_sent, splice=splice,
                    # 送信直後から首は顔 (螺旋以降は掌) を追う。
                    # 接近のゴールの首は今の角度のまま (首を計画の角度へ戻す
                    # のを待たずに動き出す)。
                    neck_from_current=self._gaze_robot is not None)
        tail_stop.set()
        for timer in follow_timers:
            timer.cancel()
            timer.join()
        self._set_face_tracking(False)
        tail = self._tail_correction or {}
        # 止まってからの補正で合わせる掌: 終盤に検出した掌があればそれ、無ければ計画の掌。
        if tail.get('palm_world') is not None:
            palm_anchor = (np.asarray(tail['palm_world']),
                           np.asarray(tail['palm_in_base']))
        else:
            palm_anchor = self._planned_palm_anchor(
                display_waypoints[0], display_waypoints[reach_boundary - 1])
        hand_followed = follow_target is not None
        if hand_followed and not self._head_hand_following.is_set():
            self._begin_hand_follow(offered_hand, *follow_target)
        # 手を追わないときは hover 到着で首を計画の角度へ戻す (台車補正と並行、
        # 再検出前に待つ)。
        head_to_hover = self._gaze_robot is not None and not hand_followed
        if head_to_hover:
            self._send_head_to_waypoint(
                display_waypoints[reach_boundary - 1], joint_names)

        robot_arm = result['robot_arm']
        hover_wp = display_waypoints[reach_boundary - 1]
        fold = None
        press_done = None
        self._press_motion_end = None
        self._slow_hover = None
        if no_stop is not None:
            press_done = self._run_no_stop_press(
                no_stop, start_odom_coords, final_traj_point, ref_scan,
                exclude_centers, palm_anchor, joint_names, result,
                hand_followed,
                resolve_motion=motion)
            if press_done is None:
                # 腕はゆっくり hover へ向かっている (経路が作れなければ hover で
                # 止めた)。止まって台車を直す (通常の流れ)。
                self._set_activity(STAGE_BASE_CORRECTION)
                self._correct_base_residual(
                    start_odom_coords, final_traj_point, ref_scan=ref_scan,
                    exclude_centers=exclude_centers, palm_anchor=palm_anchor)
                # 手の検出し直し・解き直しの間も腕が hover に着かないように。
                self._extend_slow_hover(SLOW_HOVER_REFINE_TIME)
        elif (reach_boundary < len(display_waypoints)
                and self.args.base_correction != 'none'
                and start_odom_coords is not None
                and final_traj_point is not None):
            fold = self._prepare_folded_press(
                start_odom_coords, final_traj_point, ref_scan,
                exclude_centers, palm_anchor, hover_wp, joint_names,
                robot_arm, wait_head=head_to_hover or hand_followed)
            if fold is not None and not fold['ok']:
                # ずれが大きいときは止まって直す (通常の流れ、手は検出し直す)。
                fold = None
                self._set_activity(STAGE_BASE_CORRECTION)
                self._correct_base_residual(
                    start_odom_coords, final_traj_point, ref_scan=ref_scan,
                    exclude_centers=exclude_centers, palm_anchor=palm_anchor)
        elif self.args.base_correction != 'none':
            # 再照準の後に残ったスリップを直す (目標は掌を計画どおり見る位置
            # なので再照準のずらしは戻さない)。
            self._set_activity(STAGE_BASE_CORRECTION)
            self._correct_base_residual(
                start_odom_coords, final_traj_point, ref_scan=ref_scan,
                exclude_centers=exclude_centers, palm_anchor=palm_anchor)

        if fold is None and press_done is None:
            self._set_activity(STAGE_HOVER_SETTLE)
            if self._slow_hover is None:
                self._wait_joint_settle('hover', hover_wp, joint_names,
                                        robot_arm)
            self._end_hand_follow()
            if head_to_hover or hand_followed:
                self.ri.wait_interpolation(controller_type='head_controller')

        if press_done is not None:
            press_waypoints = press_done
        elif reach_boundary < len(display_waypoints):
            press_waypoints = display_waypoints[reach_boundary - 1:]
            self._refined_post = None
            self._set_activity(STAGE_PRESS_REFINE)
            base_error = None
            if fold is None:
                base_error = self._hover_base_error(
                    start_odom_coords, final_traj_point, ref_scan,
                    exclude_centers)
            refined = self._refine_press_in(
                press_waypoints[0], joint_names, result,
                base_error=base_error, fold=fold)
            if refined is not None:
                press_waypoints = [press_waypoints[0]] + refined
            if fold is not None:
                press_waypoints = self._fold_base_move(
                    press_waypoints, fold['base_move'])
                self._log_debug(dict(
                    event='press_in_fold',
                    base_move=[float(v) for v in fold['base_move']],
                    residual=[float(v) for v in fold['residual']],
                    stop_time=time.time() - fold['start_time']))
            if hand_followed:
                press_waypoints = self._hold_neck(
                    press_waypoints, joint_names)
            # 横並び移動は接近中に解くのでまだ解いていないことがある
            # (裏の計画の job が無ければ _start_transition_resolve は何もしない)。
            if self._should_resolve(
                    motion, refined is not None):
                self._start_transition_resolve(
                    motion, press_waypoints[-1], joint_names)
            self._set_hand_tracking(False)
            self._set_activity(STAGE_PRESS_IN)
            if not self._splice_press_after_slow_hover(press_waypoints,
                                                       joint_names):
                self._execute_waypoint_segment(press_waypoints, joint_names)
            self._press_motion_end = time.time()
            self._wait_joint_settle(
                '押し込み終了', press_waypoints[-1], joint_names,
                robot_arm)
            press_post = result.get('post_process')
            if refined is not None and self._refined_post is not None:
                press_post = self._refined_post
            if press_post is not None and press_post.get('partial'):
                # 途中まで押し込んだ: 人の手が来るまで待つ (待ちの打ち切り・
                # 腕を下ろす動作は入れない)。
                started = press_waypoints[-1]
                press_waypoints = self._wait_partial_press(
                    press_waypoints, joint_names, result, press_post)
                if press_waypoints is None:
                    return
                # 握って待つ時間は、人の手が来て握ったところから数える。
                self._press_motion_end = None
                if press_waypoints[-1] is not started:
                    # 合わせ直した姿勢から解き直す (間に合わなければ差を足す)。
                    self._start_transition_resolve(
                        motion, press_waypoints[-1], joint_names)

        if reach_boundary < len(display_waypoints):
            self._set_activity(STAGE_GRASP)
            self._set_hand_grasp(True)
        self._say(self.speech['done'])
        # 握って待つ時間 (SIDE_BY_SIDE_DELAY) は押し込みの指令が終わった時刻
        # から数える (腕の追いつき待ちもこの中に入れる)。
        press_end_time = (self._press_motion_end
                          if self._press_motion_end is not None
                          else time.time())
        early_waypoints = self._wait_early_transition(motion)
        if early_waypoints is not None:
            transition_waypoints_ = early_waypoints
        pressed = reach_boundary < len(display_waypoints)
        resolved = None
        if (pressed and not transition_waypoints_
                and self._has_pending_resolve(motion)):
            # 接近中の横並び移動は解けなかったが、押し込みを解き直した姿勢から
            # 解き直している: 予備が無いので終わるまで待つ (握って待つ時間と
            # 重なる)。
            self._set_activity(STAGE_TRANSITION_WAIT)
            t_wait = time.time()
            resolved = self._resolved_transition_waypoints(
                motion, press_waypoints[-1],
                timeout=TRANSITION_RESOLVE_FALLBACK_WAIT)
            print('[execute] 接近中に解けなかった横並び移動を、押し込み後の姿勢'
                  'から{} (待ち {:.1f} 秒)。'.format(
                      '解き直せました' if resolved else '解き直せませんでした',
                      time.time() - t_wait))
            if resolved:
                transition_waypoints_ = resolved
        do_transition = transition_waypoints_ and pressed
        # 横並び移動が解けなくても押し込めていれば、押し込みの姿勢のまま前進する。
        walk_without_transition = (pressed and not do_transition
                                   and early_waypoints is not None)
        if walk_without_transition:
            print('[execute] 横並び移動が解けなかったため、押し込みの姿勢のまま'
                  '向きを直して前進します。')

        if (GRASP_CAPTURE_DURATION > 0
                and reach_boundary < len(display_waypoints)):
            duration = GRASP_CAPTURE_DURATION
            if do_transition or walk_without_transition:
                # 握って待つ残りの時間の中で撮る。
                duration = min(duration, press_end_time
                               + SIDE_BY_SIDE_DELAY - time.time())
            if duration > 0:
                self._capture_grasp_images(
                    press_waypoints[-1], joint_names, result, duration)

        if do_transition:
            self._set_activity(STAGE_TRANSITION_WAIT)
            wait = press_end_time + SIDE_BY_SIDE_DELAY - time.time()
            if wait > 0:
                rospy.sleep(wait)
            # 押し込み後の姿勢から解き直せていればそれ (差は足さない)、
            # でなければ裏の計画・確保済みの解に押し込みの解き直しの差を足す。
            planned_press_wp = display_waypoints[-1]
            if resolved is None:
                resolved = self._resolved_transition_waypoints(
                    motion, press_waypoints[-1])
            if resolved is not None:
                with self._lock:
                    stop = self._refine_stops.get(id(motion))
                if stop is not None:
                    stop.set()
                transition_waypoints_ = resolved
                planned_press_wp = press_waypoints[-1]
            else:
                transition_waypoints_ = self._refined_transition_waypoints(
                    motion, transition_waypoints_)
            self._execute_transition(
                press_waypoints[-1], planned_press_wp,
                transition_waypoints_, joint_names, robot_arm,
                hold_neck=hand_followed)
            self._walk_forward(WALK_FORWARD_DISTANCE)
            self._release_and_back_off(RELEASE_BACK_DISTANCE)
        elif walk_without_transition:
            self._set_activity(STAGE_TRANSITION_WAIT)
            wait = press_end_time + SIDE_BY_SIDE_DELAY - time.time()
            if wait > 0:
                rospy.sleep(wait)
            dyaw, source = self._walk_heading_error()
            if (dyaw is not None
                    and abs(dyaw) > WALK_WITHOUT_TRANSITION_MAX_TURN):
                self._set_scan_wanted(False)
                print('[execute] 前進の向きまで {:+.1f}deg 回る必要があり、押し'
                      '込みの姿勢のまま回るには大きい (上限 {:.0f}deg、{}) ため、'
                      '前進せずに手を離します。'.format(
                          math.degrees(dyaw),
                          math.degrees(WALK_WITHOUT_TRANSITION_MAX_TURN),
                          source))
                self._release_and_back_off(RELEASE_BACK_DISTANCE)
            else:
                self._walk_forward(WALK_FORWARD_DISTANCE)
                self._release_and_back_off(RELEASE_BACK_DISTANCE)

        print('[execute] 実行を終了しました。')

    def _release_and_back_off(self, distance):
        """前進の後、ハンドを開いて ``RELEASE_WAIT_TIME`` 秒待ち、腕・首を初期
        姿勢へ戻しながら台車を ``distance`` [m] 後ろ (台車の -x) へ下げる。
        腕と台車は同じ所要時間で同時に動かす。"""
        self._end_hand_follow()
        self._set_face_tracking(False)
        self._set_hand_grasp(False)
        self._hand_grasped = False
        rospy.sleep(RELEASE_WAIT_TIME)
        current_av = self.ri.angle_vector()
        self.real_robot.angle_vector(current_av)
        name_to_initial_angle = dict(
            zip(self._initial_joint_names, self._initial_joint_angle_vector))
        for joint in self.real_robot.joint_list:
            if joint.name in name_to_initial_angle:
                joint.joint_angle(name_to_initial_angle[joint.name])
        target_av = self.real_robot.angle_vector()
        point = [-float(distance), 0.0, 0.0]
        sec, = self._limited_time_list(
            [target_av], [point], [RELEASE_BACK_MIN_TIME])
        print('[execute] 手を離し、初期姿勢に戻しながら {:.2f}m 下がります '
              '({:.1f} 秒)。'.format(distance, sec))
        self._set_activity(STAGE_RELEASE_BACK)
        self.ri.angle_vector(target_av, sec)
        self._send_base_trajectory([point], [sec], wait=False)
        self.ri.wait_interpolation()
        self.ri.move_base_trajectory_action.wait_for_result()
        settle_time, _ = self._wait_odom_settle()
        log_debug('[execute][release] 後退後、止まるまで {:.2f}s'.format(
            settle_time))
        self._bow(target_av)

    def _bow(self, upright_av):
        """``upright_av`` (初期姿勢) から ``waist_p_joint`` だけを
        ``BOW_WAIST_DEG`` 前へ傾け、``BOW_HOLD_TIME`` 止めて ``upright_av`` へ
        戻す (軽いお辞儀)。"""
        upright_av = np.asarray(upright_av, dtype=np.float64)
        index = self.real_robot.joint_list.index(self.real_robot.waist_p_joint)
        bow_av = upright_av.copy()
        bow_av[index] += math.radians(BOW_WAIST_DEG)
        down, up = self._limited_time_list(
            [bow_av, upright_av], None, [BOW_MOVE_TIME, BOW_MOVE_TIME],
            start_av=upright_av)
        print('[execute] お辞儀をします (腰 {:.0f}deg、{:.1f}+{:.1f}+{:.1f} 秒)。'
              .format(BOW_WAIST_DEG, down, BOW_HOLD_TIME, up))
        self.ri.angle_vector_sequence(
            [bow_av, bow_av, upright_av], [down, BOW_HOLD_TIME, up])
        self.ri.wait_interpolation()

    def _walk_forward(self, distance):
        """横並びの後 (横並び移動が解けなければ押し込みの後)、手をつないだまま
        台車だけを ``distance`` [m] 前 (台車の
        +x) へ進める。腕・脚には指令を送らず今の姿勢のまま、前進の向きへ
        回りながら ``SPEECH_WALK_FORWARD_TEXT`` を発話し、発話し終わってから
        進む。首は顔を追わず正面 (首の関節を全て 0) へ向ける。"""
        self._set_activity(STAGE_WALK_FORWARD)
        spoken = self._say(self.speech['walk_forward'], wait=True)
        self._turn_to_walk_heading()
        # スキャンを使うのは向き直しまで (前進・手を離す・下がる・お辞儀は使わない)。
        self._set_scan_wanted(False)
        spoken.wait(SPEECH_RESULT_TIMEOUT)
        point = [float(distance), 0.0, 0.0]
        sec, = self._limited_time_list(
            None, [point], [WALK_FORWARD_MIN_TIME])
        print('[execute] 手をつないだまま {:.2f}m 前進します ({:.1f} 秒)。'
              .format(distance, sec))
        self._send_head_forward()
        before = self._odom_pose(self.ri.odom)
        self._send_base_trajectory([point], [sec], wait=True)
        settle_time, _ = self._wait_odom_settle()
        self.ri.wait_interpolation(controller_type='head_controller')
        moved = scan_matching.relative(before, self._odom_pose(self.ri.odom))
        log_debug('[execute][walk] 前進後の odom の移動 ({:+.3f}m, {:+.3f}m, '
                  '{:+.1f}deg)、止まるまで {:.2f}s'.format(
                      moved[0], moved[1], math.degrees(moved[2]),
                      settle_time))

    def _walk_heading_error(self):
        """前進の向き (実行開始時の向きの逆向き) から今の台車の向きを引いた角度
        [rad] と、その出どころ ('scan_chain' / 'odom') を返す (開始時の姿勢が
        無ければ ``(None, None)``)。

        aero の /odom は指令の積分で、接近・補正中のスリップ (20〜40deg に
        なる) が入らないので、スキャンを順につないだ照合で測った開始時からの
        実際の回転を優先し、取れなければ odom を使う。"""
        start = self._initial_base_pose
        if start is None:
            return None, None
        actual = self._chained_scan_delta(start)
        if actual is not None:
            rotated, source = float(actual[2]), 'scan_chain'
        else:
            rotated = float(scan_matching.relative(
                start, self._odom_pose(self.ri.odom))[2])
            source = 'odom'
        return (math.pi - rotated + math.pi) % (2 * math.pi) - math.pi, source

    def _turn_to_walk_heading(self):
        """前進の前に、台車をその場で回して実行開始時の向きの逆向き (開始時に
        ロボットが -x を向いていたとすると +x) へ向ける。腕・脚には指令を
        送らない。差が ``WALK_TURN_TOLERANCE`` 未満なら回さない。回した後に
        測り直し、残りがあれば ``WALK_TURN_ATTEMPTS`` 回まで回し直す。"""
        for attempt in range(WALK_TURN_ATTEMPTS):
            dyaw, source = self._walk_heading_error()
            if dyaw is None:
                return
            odom_dyaw = float((self._initial_base_pose[2] + math.pi
                               - self._odom_pose(self.ri.odom)[2] + math.pi)
                              % (2 * math.pi) - math.pi)
            log_debug('[execute][walk] 前進の向きとの差 {:+.1f}deg [{}] '
                      '(odom では {:+.1f}deg)'.format(
                          math.degrees(dyaw), source, math.degrees(odom_dyaw)))
            if abs(dyaw) < WALK_TURN_TOLERANCE:
                return
            point = [0.0, 0.0, dyaw]
            sec, = self._limited_time_list(
                None, [point], [min(WALK_TURN_MAX_TIME,
                                    max(WALK_TURN_MIN_TIME,
                                        abs(dyaw) / WALK_TURN_RATE))])
            print('[execute] 前進の向きへその場で {:+.1f}deg 回転します '
                  '({:.1f} 秒、{})。'.format(math.degrees(dyaw), sec, source))
            self._send_base_trajectory([point], [sec], wait=True)
            settle_time, _ = self._wait_odom_settle()
            log_debug('[execute][walk] 回転 {}/{} の後、止まるまで {:.2f}s'
                      .format(attempt + 1, WALK_TURN_ATTEMPTS, settle_time))
        dyaw, source = self._walk_heading_error()
        if dyaw is not None:
            log_debug('[execute][walk] 回転後の向きの残り {:+.1f}deg [{}]'
                      .format(math.degrees(dyaw), source))

    def _execute_transition(self, press_wp, planned_press_wp, waypoints,
                            joint_names, robot_arm, hold_neck=False):
        """押し込み後の横並び移動を実行する。

        押し込みを解き直した関節角の差 (``press_wp`` - ``planned_press_wp``) を
        (1 - k/N) 倍して各 waypoint に足し、終点で 0 (計画どおり) にする。
        解き直しの IK は手先が 10cm 程度しか違わなくても肘・腰を数十度変える
        ので、腕を下ろした姿勢に同じ差を足すと終点の手先が計画から大きくずれる
        ため。各区間は ``TRANSITION_MIN_SEGMENT_TIME`` 秒以上かける。差を足した
        角度は計画用ロボットの可動域 (``restrict_waist_range`` など実機で届く
        範囲) に収める。
        """
        delta = (np.asarray(press_wp['joint_angle_vector'])
                 - np.asarray(planned_press_wp['joint_angle_vector']))
        if hold_neck:
            # 押し込みの首の差 (手の追従による) は横並びの首に足さない。
            delta[self._neck_indices(joint_names)] = 0.0
        lower, upper = self._planning_joint_limits(joint_names)
        segment = [press_wp]
        clipped = {}
        n = len(waypoints)
        for k, wp in enumerate(waypoints, 1):
            scale = 1.0 - float(k) / n
            shifted = np.asarray(wp['joint_angle_vector']) + scale * delta
            limited = np.clip(shifted, lower, upper)
            for i in np.flatnonzero(np.abs(limited - shifted) > 1e-9):
                name = joint_names[i]
                excess = math.degrees(shifted[i] - limited[i])
                if abs(excess) > abs(clipped.get(name, 0.0)):
                    clipped[name] = excess
            segment.append(dict(wp, joint_angle_vector=[
                float(v) for v in limited]))
        if clipped:
            log_debug('[execute][transition] 押し込みの解き直しの差を足すと可動域'
                      'を超えるため収めました: {}'.format(', '.join(
                          '{} {:+.1f}deg'.format(name, excess)
                          for name, excess in sorted(clipped.items()))))
        largest = sorted(
            ((abs(math.degrees(v)), name) for name, v in zip(joint_names, delta)
             if abs(v) > math.radians(1.0)), reverse=True)[:4]
        log_debug('[execute][transition] 押し込みの解き直しの差 (終点で 0 へ'
                  '戻す): {}'.format(
                      ', '.join('{} {:.0f}deg'.format(name, v)
                                for v, name in largest) or '1deg 以下'))
        self._say(self.speech['transition'])
        self._set_activity(STAGE_TRANSITION)
        print('[execute] 手を下ろしながら横並びの位置へ移動します '
              '(waypoint {} 個)。'.format(len(waypoints)))
        self._execute_waypoint_segment(
            segment, joint_names,
            min_segment_time=TRANSITION_MIN_SEGMENT_TIME,
            on_sent=lambda: self._set_face_tracking(True))
        self._wait_joint_settle(
            '横並び移動終了', segment[-1], joint_names, robot_arm)
        self._set_face_tracking(False)

    def _collect_hand_frames(self, n_frames, timeout):
        """以降のフレームで手だけ検出し、``n_frames`` 枚 (None なら ``timeout`` 秒
        の間の全て) のフレーム情報のリストを返す。"""
        with self._lock:
            self._hand_frames = []
            self._hand_frames_requested = True
        deadline = time.time() + timeout
        try:
            while not rospy.is_shutdown() and time.time() < deadline:
                with self._lock:
                    if (n_frames is not None
                            and len(self._hand_frames) >= n_frames):
                        break
                rospy.sleep(0.01)
        finally:
            with self._lock:
                self._hand_frames_requested = False
                frames = self._hand_frames
                self._hand_frames = []
        return frames

    def _select_offered_hand(self, hand_frames, side, expected_position,
                             expected_normal):
        """各フレームで掌が ``expected_position`` (今の base_link 系) に最も近い手を
        選び、ランドマークのフレーム間中央値を ``{side}Hand*`` の名前で返す。
        Hands の左右判定は誤りうるので位置で選び、score の低い手・法線が
        ``expected_normal`` から大きく傾いた手は除く。

        Returns: ``(joint_positions or None, distances [m], candidates,
        camera_position)``。``candidates`` はフレームごとの全候補の内訳 (ログ・
        保存用)、``camera_position`` は選んだフレームのカメラ位置の中央値。
        """
        chosen = []
        cameras = []
        distances = []
        candidates = []
        for frame in hand_frames:
            best = None
            frame_candidates = []
            camera_position = np.asarray(frame['camera_to_base'])[:3, 3]
            for hand in frame['hands']:
                joints = epp.hand_joint_positions(hand, side)
                palm = self.palm_estimator.estimate_palm(
                    joints, side, camera_position, expected_normal)
                dist = normal_angle = rejected = None
                if palm is not None:
                    dist = float(np.linalg.norm(
                        np.asarray(palm['position']) - expected_position))
                    normal_angle = math.degrees(math.acos(np.clip(np.dot(
                        palm['y_axis'], expected_normal), -1.0, 1.0)))
                    if hand['score'] < PRESS_IN_REFINE_MIN_HAND_SCORE:
                        rejected = 'low_score'
                    elif normal_angle > PRESS_IN_REFINE_MAX_NORMAL_ANGLE_DEG:
                        rejected = 'normal'
                frame_candidates.append(dict(
                    side=hand['side'], score=hand['score'],
                    n_points=len(hand['positions']),
                    palm_position=(None if palm is None
                                   else [float(v) for v in palm['position']]),
                    distance=dist, normal_angle_deg=normal_angle,
                    edge_on=palm is not None and palm['edge_on'],
                    rejected=rejected))
                if (dist is not None and rejected is None
                        and (best is None or dist < best[0])):
                    best = (dist, joints)
            candidates.append(frame_candidates)
            if best is not None and best[0] <= PRESS_IN_REFINE_MAX_HAND_DISTANCE:
                distances.append(best[0])
                chosen.append(best[1])
                cameras.append(camera_position)
        if not chosen:
            return None, distances, candidates, None
        names = [name for name in chosen[0]
                 if sum(name in joints for joints in chosen) * 2
                 >= len(chosen)]
        return ({name: np.median([joints[name] for joints in chosen
                                  if name in joints], axis=0).tolist()
                 for name in names}, distances, candidates,
                np.median(cameras, axis=0))

    def _save_refine_failure(self, hand_frames, expected_position, candidates,
                             record):
        """押し込み直前の手の再検出に失敗したときの画像と ``record.json`` を保存する
        (``--no-save-images``・``--remote-perception`` なら画像は保存せず、各フレームの
        検出結果を ``record.json`` に入れる)。"""
        root = (os.path.join(self.args.save_dir, 'refine_failures')
                if self.args.save_dir else '/tmp/aero_demo_refine_failures')
        out_dir = os.path.join(root, time.strftime('%Y%m%d_%H%M%S'))
        try:
            os.makedirs(out_dir, exist_ok=True)
            for i, (frame, frame_candidates) in enumerate(
                    zip(hand_frames, candidates)):
                if not self._save_images:
                    continue
                color = frame['color']
                cv2.imwrite(os.path.join(out_dir, 'frame{}_raw.png'.format(i)),
                            color)
                image = color.copy()
                uv, depth = project_base_point(frame, expected_position)
                if uv is not None:
                    radius = int(frame['intrinsics'].fx
                                 * PRESS_IN_REFINE_MAX_HAND_DISTANCE / depth)
                    cv2.drawMarker(image, uv, (0, 0, 255), cv2.MARKER_CROSS,
                                   30, 3)
                    cv2.circle(image, uv, radius, (0, 0, 255), 2)
                    cv2.putText(image, 'expected palm', (uv[0] + 10, uv[1] - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                for hand, cand in zip(frame['hands'], frame_candidates):
                    pixels = list(hand['pixels'].values())
                    for u, v in pixels:
                        cv2.circle(image, (int(u), int(v)), 3, (0, 255, 0), -1)
                    if cand['palm_position'] is not None:
                        palm_uv, _ = project_base_point(
                            frame, np.asarray(cand['palm_position']))
                        if palm_uv is not None:
                            cv2.drawMarker(image, palm_uv, (255, 0, 0),
                                           cv2.MARKER_SQUARE, 16, 2)
                    label = '{} {:.2f} {}'.format(
                        cand['side'], cand['score'],
                        'no palm' if cand['distance'] is None
                        else '{:.0f}mm {:.0f}deg'.format(
                            cand['distance'] * 1e3, cand['normal_angle_deg']))
                    if cand.get('rejected'):
                        label += ' x' + cand['rejected']
                    u0, v0 = pixels[0]
                    cv2.putText(image, label, (int(u0), int(v0) + 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.imwrite(os.path.join(out_dir, 'frame{}.png'.format(i)),
                            image)
            # numpy の値が混ざるので to_json を通す。
            json_io.save_json(os.path.join(out_dir, 'record.json'), json.loads(
                to_json(dict(
                    record, stamps=[frame['stamp'] for frame in hand_frames],
                    frames=[dict(hand_frame_record(frame), candidates=cands)
                            for frame, cands in zip(hand_frames,
                                                    candidates)]))))
            log_debug('[execute][refine] 手の再検出に失敗したときの{}を {} に '
                  '保存しました。'.format(
                      '画像' if self._save_images else '検出結果',
                      out_dir))
        except Exception as exc:  # noqa: BLE001  (保存失敗で実機動作を止めない)
            print('[execute][refine][WARN] 画像の保存に失敗しました ({})。'
                  .format(exc))

    def _capture_grasp_images(self, press_wp, joint_names, result, duration):
        """押し込み終了後 ``duration`` 秒のカメラフレームを、握ったかの判定の資料
        として別スレッドで保存する。

        掌・手先の位置は ``press_wp`` の台車位置から見た base_link 系
        (追従遅れ・スリップは含まない)。
        """
        with self._lock:
            planned_palm = self._current_palm
        robot_arm = result['robot_arm']
        self._place_robot_at_waypoint(joint_names, press_wp)
        base = self.robot.base_link
        base_rot = base.worldrot().copy()
        base_pos = base.worldpos().copy()
        end_coords = (self.robot.rarm_end_coords if robot_arm == 'r'
                      else self.robot.larm_end_coords)
        record = dict(
            event='grasp_capture', robot_arm=robot_arm,
            offered_hand=result['offered_hand'],
            robot_hand_position=[float(v) for v in base_rot.T @ (
                end_coords.worldpos() - base_pos)])
        if planned_palm is not None:
            record['expected_palm_position'] = [float(v) for v in base_rot.T @ (
                np.asarray(planned_palm['position']) - base_pos)]
            record['expected_palm_normal'] = [float(v) for v in base_rot.T @
                                              np.asarray(planned_palm['y_axis'])]
        t0 = time.time()
        hand_frames = self._collect_hand_frames(None, duration)
        log_debug('[execute][grasp] 押し込み後の画像を {} フレーム取得しました '
                  '({:.2f}s)。'.format(len(hand_frames), time.time() - t0))
        if hand_frames:
            threading.Thread(
                target=self._save_grasp_capture, args=(hand_frames, record),
                daemon=True).start()

    def _save_grasp_capture(self, hand_frames, record):
        """集めたフレームの元画像・深度 (16bit mm、欠損 0)・注釈画像と
        ``record.json`` を保存する (``--no-save-images``・``--remote-perception`` なら
        ``record.json`` だけ)。"""
        root = (os.path.join(self.args.save_dir, 'grasp_captures')
                if self.args.save_dir else '/tmp/aero_demo_grasp_captures')
        out_dir = os.path.join(root, time.strftime('%Y%m%d_%H%M%S'))
        markers = [('expected palm', record.get('expected_palm_position'),
                    (0, 0, 255)),
                   ('robot hand', record['robot_hand_position'],
                    (255, 255, 0))]
        frames = []
        try:
            os.makedirs(out_dir, exist_ok=True)
            for i, frame in enumerate(hand_frames):
                frames.append(hand_frame_record(frame))
                if not self._save_images:
                    continue
                prefix = os.path.join(out_dir, 'frame{:03d}'.format(i))
                cv2.imwrite(prefix + '_raw.png', frame['color'])
                depth_mm = np.nan_to_num(frame['depth'] * 1e3, nan=0.0,
                                         posinf=0.0, neginf=0.0)
                cv2.imwrite(prefix + '_depth.png',
                            np.clip(depth_mm, 0, 65535).astype(np.uint16))
                image = frame['color'].copy()
                for label, point, color in markers:
                    if point is None:
                        continue
                    uv, _ = project_base_point(frame, np.asarray(point))
                    if uv is not None:
                        cv2.drawMarker(image, uv, color, cv2.MARKER_CROSS,
                                       30, 3)
                        cv2.putText(image, label, (uv[0] + 10, uv[1] - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                for hand in frame['hands']:
                    pixels = list(hand['pixels'].values())
                    for u, v in pixels:
                        cv2.circle(image, (int(u), int(v)), 3, (0, 255, 0), -1)
                    if pixels:
                        u0, v0 = pixels[0]
                        cv2.putText(image, '{} {:.2f}'.format(
                            hand['side'], hand['score']),
                            (int(u0), int(v0) + 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.imwrite(prefix + '.png', image)
            json_io.save_json(os.path.join(out_dir, 'record.json'), json.loads(
                to_json(dict(record, frames=frames))))
            print('[execute][grasp] 押し込み後の{} {} フレームを {} に保存しました。'
                  .format('画像' if self._save_images else '検出結果',
                          len(hand_frames), out_dir))
        except Exception as exc:  # noqa: BLE001  (保存失敗で実機動作を止めない)
            print('[execute][grasp][WARN] 画像の保存に失敗しました ({})。'
                  .format(exc))

    def _place_robot_at_waypoint(self, joint_names, waypoint):
        """``self.robot`` を ``waypoint`` の姿勢にする (IK で動いた本体を先に原点へ戻す)。"""
        self.robot.newcoords(Coordinates())
        apply_waypoint_pose(self.robot, joint_names, [waypoint], 0)

    def _detect_offered_palm(self, offered_hand, expected_position,
                             expected_normal, hand_frames=None):
        """``PRESS_IN_REFINE_FRAMES`` 枚で差し出し手を検出し直し、
        ``(palm (今の base_link 系) or None, hand_frames, distances, candidates)``
        を返す。``hand_frames`` を渡せばそれを使う (集め直さない)。"""
        if hand_frames is None:
            hand_frames = self._collect_hand_frames(
                PRESS_IN_REFINE_FRAMES, PRESS_IN_REFINE_TIMEOUT)
        joint_positions, distances, candidates, camera_position = \
            self._select_offered_hand(hand_frames, offered_hand,
                                      expected_position, expected_normal)
        palm = None
        if joint_positions is not None:
            palm = self.palm_estimator.estimate_palm(
                joint_positions, offered_hand, camera_position,
                expected_normal)
        return palm, hand_frames, distances, candidates

    def _shift_base_to_palm(self, palm, offered_hand, expected_position,
                            expected_normal, hover_wp=None, joint_names=None,
                            base_error=None, planned_palm=None):
        """検出した掌 ``palm`` (今の base_link 系) が計画時の位置から水平に
        ``PRESS_IN_BASE_SHIFT_MIN`` 以上ずれていれば、そのずれだけ台車を平行移動して
        掌を検出し直し、移動後の掌を返す (検出できなければ移動量を引いた掌)。

        腕だけで大きなずれを吸収すると押し込みの途中点が届かずに飛ばされ、hover から
        最終目標へ直行して手の甲側を通ることがあるため (台車で寄せると補正が
        解ける割合も上がる)。

        ``hover_wp`` があれば、寄せた hover が人体との距離の検証に通る (差し出した
        手もずれの分だけ動かした骨格で見る) まで寄せる量を縮める。``base_error``
        (台車の hover 目標から見た実際の姿勢) と ``planned_palm`` (計画の系) が
        あれば、台車は実際の姿勢に置き、手は台車のずれを除いた分だけ動かす
        (無ければ台車は hover 目標どおりとみなし、ずれは全部手の移動とみなす)。
        """
        shift, record = self._plan_palm_base_shift(
            palm, offered_hand, expected_position, hover_wp=hover_wp,
            joint_names=joint_names, base_error=base_error,
            planned_palm=planned_palm)
        if shift is None:
            return palm
        distance = record['distance']
        sec, = self._limited_time_list(
            None, [[shift[0], shift[1], 0.0]], [BASE_CORRECTION_MIN_TIME])
        # ゆっくり hover へ向かっている腕が、台車を寄せて掌を検出し直す間に
        # hover に着かないように (寄せと検出し直しに 1.7 秒かかることがある)。
        self._extend_slow_hover(sec + SLOW_HOVER_SHIFT_SETTLE
                                + SLOW_HOVER_REFINE_TIME)
        before = self._odom_pose(self.ri.odom)
        self._send_base_trajectory([[shift[0], shift[1], 0.0]], [sec],
                                   wait=True)
        settle_time, _ = self._wait_odom_settle(BASE_CORRECTION_SETTLE_TIMEOUT)
        moved = scan_matching.relative(before, self._odom_pose(self.ri.odom))
        detected, _, _, _ = self._detect_offered_palm(
            offered_hand, expected_position, expected_normal)
        redetected = detected is not None
        if not redetected:
            detected = dict(palm, position=[
                float(v) for v in np.asarray(palm['position']) - shift])
        residual = np.asarray(detected['position']) - expected_position
        record.update(applied=True, time=sec, settle_time=settle_time,
                      odom_moved=[float(v) for v in moved],
                      redetected=redetected,
                      residual=[float(v) for v in residual])
        self._log_debug(record)
        print('[execute][refine] 検出した掌が計画から水平に {:.0f}mm ずれていた'
              'ため、台車を ({:+.3f}m, {:+.3f}m) 寄せてから押し込み姿勢を補正'
              'します (odom 上の移動 {:+.3f}m, {:+.3f}m、寄せた後の掌のずれ '
              '{:.0f}mm)。'.format(
                  distance * 1e3, shift[0], shift[1], moved[0], moved[1],
                  float(np.linalg.norm(residual[:2])) * 1e3))
        return detected

    def _plan_palm_base_shift(self, palm, offered_hand, expected_position,
                              hover_wp=None, joint_names=None,
                              base_error=None, planned_palm=None):
        """``_shift_base_to_palm`` の台車を寄せる量 (今の台車の系の xy、z=0) を
        決める (動かさない)。寄せないときは ``(None, None)`` (記録はここで
        ログに出す)、寄せるときは ``(shift, record)`` (``record`` の
        ``distance`` は掌の水平のずれ [m]。ログは呼び出し側で出す)。"""
        def margin_fn(waypoint, hand_shift):
            if hover_wp is None:
                return float('inf')
            return self._hover_clearance_margin(
                waypoint, joint_names, offered_hand, hand_shift=hand_shift)

        shift, record = nsp.plan_palm_base_shift(
            palm, expected_position,
            hover_wp if hover_wp is not None else dict(
                base_position=[0.0, 0.0, 0.0], base_yaw=0.0),
            base_error, planned_palm, margin_fn)
        if shift is None:
            self._log_debug(record)
            if record['reason'] == 'clearance':
                print('[execute][refine] 検出した掌が計画から水平に {:.0f}mm '
                      'ずれていたが、台車を寄せると人に近づきすぎるため腕だけで'
                      '補正します。'.format(record['distance'] * 1e3))
            return None, None
        return shift, record

    def _partial_press_reference(self, waypoint, joint_names, robot_arm,
                                 palm):
        """``waypoint`` の姿勢に台車がいるとみなした今の base_link 系での、
        ロボットの手先位置と、狙った掌 ``palm`` (計画の系) の位置・法線。"""
        self._place_robot_at_waypoint(joint_names, waypoint)
        base = self.robot.base_link
        rot = base.worldrot().copy()
        pos = base.worldpos().copy()
        hand = np.asarray(getattr(
            self.robot, '{}arm_end_coords'.format(robot_arm)).worldpos())
        return (rot.T @ (hand - pos),
                rot.T @ (np.asarray(palm['position'], dtype=np.float64) - pos),
                rot.T @ np.asarray(palm['y_axis'], dtype=np.float64))

    def _wait_partial_press(self, press_waypoints, joint_names, result, post):
        """行けるところまで押し込んだ姿勢 (``press_waypoints[-1]``) で人の手を
        待ち、手が来たら (人の掌がロボットの手先から
        ``PARTIAL_ARRIVAL_DISTANCE`` 以内) 実行した押し込みの waypoint 列を返す。

        待ちの打ち切りや腕を下ろす動作は入れない (RESET か終了で抜ける)。人が手を
        別の場所へ出し直したら (狙った掌から ``PARTIAL_REAIM_MIN_SHIFT`` 以上)、
        腕を上げたまま今の姿勢から手先を合わせ直す (``_refine_press_in``)。
        合わせ直しで最後まで押し込めたら、そこで返す。
        """
        robot_arm = result['robot_arm']
        offered_hand = result['offered_hand']
        with self._lock:
            target_palm = self._current_palm
        if self._refined_palm is not None:
            target_palm = self._refined_palm
        current = list(press_waypoints)
        self._set_activity(STAGE_PARTIAL_WAIT)
        print('[execute][partial] 押し込みを {:.0f}% まで進めました (最終目標まで'
              ' {:.0f}mm)。人の手が来るのを待ちます。'.format(
                  post.get('press_reached', 0.0) * 100,
                  post.get('press_remaining', 0.0) * 1e3))
        self._log_debug(dict(event='partial_press_wait',
                             reached=post.get('press_reached'),
                             remaining=post.get('press_remaining')))
        self._say(self.speech['partial_press'])
        t0 = time.time()
        arrived = moved = 0
        n_reaim = 0
        while not rospy.is_shutdown() and self.state != 'idle':
            hand_pos, expected_pos, expected_normal = \
                self._partial_press_reference(current[-1], joint_names,
                                              robot_arm, target_palm)
            frames = self._collect_hand_frames(PRESS_IN_REFINE_FRAMES,
                                               PRESS_IN_REFINE_TIMEOUT)
            joints, _, _, camera = self._select_offered_hand(
                frames, offered_hand, expected_pos, expected_normal)
            palm = None
            if joints is not None:
                palm = self.palm_estimator.estimate_palm(
                    joints, offered_hand, camera, expected_normal)
            if palm is None:
                arrived = moved = 0
                continue
            position = np.asarray(palm['position'], dtype=np.float64)
            gap = float(np.linalg.norm(position - hand_pos))
            shift = float(np.linalg.norm(position - expected_pos))
            if gap <= PARTIAL_ARRIVAL_DISTANCE:
                arrived += 1
                moved = 0
                if arrived >= PARTIAL_ARRIVAL_COUNT:
                    print('[execute][partial] 人の手が来ました (ロボットの手先'
                          'から {:.0f}mm、待った時間 {:.1f} 秒、合わせ直し {} '
                          '回)。'.format(gap * 1e3, time.time() - t0, n_reaim))
                    self._log_debug(dict(
                        event='partial_press_arrived', gap=gap,
                        wait_time=time.time() - t0, n_reaim=n_reaim))
                    return current
                continue
            arrived = 0
            if shift < PARTIAL_REAIM_MIN_SHIFT:
                moved = 0
                continue
            moved += 1
            if moved < PARTIAL_REAIM_COUNT:
                continue
            moved = 0
            print('[execute][partial] 人の手が狙った掌から {:.0f}mm 離れたので、'
                  '今の姿勢から手先を合わせ直します。'.format(shift * 1e3))
            self._set_activity(STAGE_PRESS_REFINE)
            refined = self._refine_press_in(
                current[-1], joint_names, dict(result, post_process=post),
                planned_palm=target_palm)
            if refined is None or self._refined_post is None:
                print('[execute][partial] 合わせ直せなかったため、今の姿勢の'
                      'まま待ちます。')
                self._set_activity(STAGE_PARTIAL_WAIT)
                continue
            n_reaim += 1
            segment = self._hold_neck([current[-1]] + refined, joint_names)
            self._set_activity(STAGE_PRESS_IN)
            self._execute_waypoint_segment(segment, joint_names)
            self._wait_joint_settle('合わせ直し', segment[-1], joint_names,
                                    robot_arm)
            current = segment
            post = self._refined_post
            target_palm = self._refined_palm
            self._log_debug(dict(
                event='partial_press_reaim', shift=shift,
                partial=bool(post.get('partial')),
                reached=post.get('press_reached'),
                remaining=post.get('press_remaining')))
            if not post.get('partial'):
                print('[execute][partial] 合わせ直しで最後まで押し込めました。')
                return current
            self._set_activity(STAGE_PARTIAL_WAIT)
        print('[execute][partial] 人の手を待つのを止めました (RESET か終了)。')
        return None

    def _refine_press_in(self, hover_wp, joint_names, result, base_error=None,
                         fold=None, planned_palm=None):
        """hover 到達後に手を検出し直して押し込み姿勢を解き直し、押し込み区間の
        waypoint (``hover_wp`` の次以降) を返す (失敗なら None)。

        検出した掌を「台車が hover 目標にいる」前提で計画時の座標系に移すので、
        台車のスリップと手の動きの両方を腕で吸収する。``base_error``
        (``_hover_base_error``) は台車を寄せるときの人体との距離の検証に使う。

        ``fold`` (``_execute_with_scan`` の押し込みに台車の補正を織り込む流れ):
        ``dict(base_move=[dx, dy, dyaw], hand_frames=..., base_error=...)``。
        台車はまだ ``base_move`` (今の台車の系) だけ動いていない前提で、動いた
        後の台車から見た掌で解く。手の水平のずれを台車で寄せる分
        (``_plan_palm_base_shift``) も動かさずに ``base_move`` に足し、
        ``fold['base_move']`` を書き換える (解けなければ元のまま)。``hand_frames``
        があればそのフレームで検出する。

        ``planned_palm`` (計画の系) を与えると、計画の掌の代わりにそれを基準に
        する (行けるところまで押し込んで待つ間の合わせ直し)。解き直した押し込み
        姿勢と掌 (計画の系) は ``self._refined_post``・``self._refined_palm``。
        行けるところまで押し込むのは ``fold`` が無いときだけ (織り込む流れの
        ``nsp.refine_folded`` は最後まで押し込む)。
        """
        t0 = time.time()
        self._refined_post = None
        self._refined_palm = None
        if planned_palm is None:
            with self._lock:
                planned_palm = self._current_palm
        offered_hand = result['offered_hand']
        planned_post = result.get('post_process')
        if planned_post is None or planned_palm is None:
            return None
        self._place_robot_at_waypoint(joint_names, hover_wp)
        base = self.robot.base_link
        base_rot = base.worldrot().copy()
        base_pos = base.worldpos().copy()
        expected_position = base_rot.T @ (
            np.asarray(planned_palm['position']) - base_pos)
        expected_normal = base_rot.T @ np.asarray(planned_palm['y_axis'])
        if fold is None:
            detect_position, detect_normal = expected_position, expected_normal
        else:
            # 台車はまだ base_move だけ動いていないので、今の台車の系で探す。
            move = np.asarray(fold['base_move'], dtype=np.float64)
            c, s = math.cos(move[2]), math.sin(move[2])
            move_rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            detect_position = (move_rot @ expected_position
                               + np.array([move[0], move[1], 0.0]))
            detect_normal = move_rot @ expected_normal
        palm, hand_frames, distances, candidates = self._detect_offered_palm(
            offered_hand, detect_position, detect_normal,
            hand_frames=None if fold is None else fold.get('hand_frames'))
        if palm is not None and fold is None:
            palm = self._shift_base_to_palm(
                palm, offered_hand, expected_position, expected_normal,
                hover_wp=hover_wp, joint_names=joint_names,
                base_error=base_error, planned_palm=planned_palm)
        wait_time = time.time() - t0
        if palm is None:
            nearest = [c['distance'] for frame in candidates for c in frame
                       if c['distance'] is not None and c['rejected'] is None]
            n_rejected = {reason: sum(
                1 for frame in candidates for c in frame
                if c['rejected'] == reason)
                for reason in ('low_score', 'normal')}
            print('[execute][refine] hover 到達後に {}手を検出できなかった '
                  'ため、計画どおりに押し込みます ({:.2f}s 待機、{} フレーム'
                  '中 手を検出 {} フレーム、計画時の掌から {:.0f}mm 以内 {} '
                  'フレーム、最も近い手 {}、除外した手 score<{:.2f}: {} / '
                  '法線>{:.0f}deg: {})。'.format(
                      offered_hand, wait_time, len(hand_frames),
                      sum(1 for frame in hand_frames if frame['hands']),
                      PRESS_IN_REFINE_MAX_HAND_DISTANCE * 1e3,
                      len(distances),
                      '{:.0f}mm'.format(min(nearest) * 1e3) if nearest
                      else 'なし', PRESS_IN_REFINE_MIN_HAND_SCORE,
                      n_rejected['low_score'],
                      PRESS_IN_REFINE_MAX_NORMAL_ANGLE_DEG,
                      n_rejected['normal']))
            record = dict(
                event='press_in_refine', reason='no_hand',
                wait_time=wait_time, n_frames=len(hand_frames),
                expected_position=[float(v) for v in expected_position],
                expected_normal=[float(v) for v in expected_normal],
                candidates=candidates)
            self._log_debug(record)
            self._save_refine_failure(hand_frames, expected_position,
                                      candidates, record)
            return None

        t1 = time.time()
        folded = None
        if fold is None:
            self._place_robot_at_waypoint(joint_names, hover_wp)
            observed = spik.transform_palm(palm, base_rot, base_pos)
            info = spik.refine_post_process(
                self.robot, result['robot_arm'], observed, result['turn_deg'],
                planned_post,
                planned_palm=(planned_palm if 'x_axis' in planned_palm
                              else None),
                partial_press_max_remaining=spik.PARTIAL_PRESS_MAX_REMAINING)
        else:
            def clearance_margin(waypoint, hand_shift):
                return self._hover_clearance_margin(
                    waypoint, joint_names, offered_hand,
                    hand_shift=hand_shift)

            folded = nsp.refine_folded(
                self.robot, joint_names, hover_wp, result, planned_palm,
                palm, fold['base_move'], base_error=fold.get('base_error'),
                margin_fn=clearance_margin)
            info, observed = folded['info'], folded['observed']
            shift_record = folded['shift_record']
            if shift_record is not None:
                if shift_record['reason'] == 'shift':
                    shift_record.update(
                        applied='folded',
                        base_move=[float(v) for v in folded['base_move']])
                    print('[execute][refine] 検出した掌が計画から水平に {:.0f}mm '
                          'ずれていたため、台車を寄せる分も押し込みに織り込み'
                          'ます (合計 {:+.3f}m, {:+.3f}m, {:+.1f}deg)。'.format(
                              shift_record['distance'] * 1e3,
                              folded['base_move'][0], folded['base_move'][1],
                              math.degrees(folded['base_move'][2])))
                elif shift_record['reason'] == 'clearance':
                    print('[execute][refine] 検出した掌が計画から水平に {:.0f}mm '
                          'ずれていたが、台車を寄せると人に近づきすぎるため腕'
                          'だけで補正します。'.format(
                              shift_record['distance'] * 1e3))
                self._log_debug(shift_record)
        self._refined_post = info['post_process']
        self._refined_palm = observed
        ik_time = time.time() - t1
        palm_shift = np.asarray(observed['position']) - np.asarray(
            planned_palm['position'])
        self._log_debug(dict(
            event='press_in_refine', reason=info['reason'],
            legs=info.get('legs'), blend=info.get('blend'),
            wait_time=wait_time, ik_time=ik_time,
            n_frames=len(hand_frames), hand_distances=distances,
            expected_position=[float(v) for v in expected_position],
            candidates=candidates, edge_on=palm['edge_on'],
            palm_shift=[float(v) for v in palm_shift],
            position_change=info['position_change'],
            rotation_change_deg=math.degrees(info['rotation_change'])))
        if info['post_process'] is None:
            print('[execute][refine] 押し込み姿勢を解き直せなかったため '
                  '({}、目標の変化 {:.1f}mm/{:.1f}deg)、計画どおりに押し込み '
                  'ます。'.format(info['reason'],
                                 info['position_change'] * 1e3,
                                 math.degrees(info['rotation_change'])))
            return None
        blend = info.get('blend')
        print('[execute][refine] 検出し直した手{}に合わせて押し込み姿勢を '
              '補正しました ({}、脚 {}{}、目標の変化 {:.1f}mm/{:.1f}deg、'
              '待機 {:.2f}s + IK {:.3f}s)。'.format(
                  ' (真横から見た掌)' if palm['edge_on'] else '',
                  info['reason'], info.get('legs'),
                  '、掌の向きを計画の向きへ {:.0f}% 寄せた'.format(blend * 100)
                  if blend else '',
                  info['position_change'] * 1e3,
                  math.degrees(info['rotation_change']), wait_time, ik_time))
        if folded is not None:
            fold['base_move'] = folded['base_move']
            fold['ik_time'] = ik_time
            fold['target_position'] = info['post_process']['target_position']
            refined = folded['press_waypoints']
        else:
            refined = build_press_in_waypoints(
                hover_wp, joint_names, info['post_process'])
        try:
            self._log_refined_press_in_check(
                refined, joint_names, offered_hand,
                result['robot_arm'], observed)
        except Exception as e:  # noqa: BLE001 (数えるだけ、実行は止めない)
            log_debug('[execute][refine-check] 失敗: {!r}'.format(e))
        return refined

    def _log_refined_press_in_check(self, waypoints, joint_names, offered_hand,
                                    robot_arm, palm):
        """解き直した押し込みの区間 ``waypoints`` (hover の次から押し込み後まで、
        計画の base_link 系) の自己干渉・人体距離・前腕の距離を、計画時の候補選び
        (``spik.pick_verified_candidate`` の押し込み区間の確かめ) と同じ基準で測り、
        ログに 1 行 (``[execute][refine-check]``、決まった書式) と JSON
        (``press_in_refine_check``) で出す。動きは止めない (数えるだけ)。

        人体は差し出し時の骨格 (``_frozen_joint_positions``) を体表面からずらした
        もの、前腕・手の甲は検出し直した掌 ``palm`` で作る。ロボットの姿勢は
        測った後に戻す。"""
        t0 = time.time()
        with self._lock:
            frozen = self._frozen_joint_positions
        collision_joints = (spik.shift_torso_joints_from_surface(
            frozen, (0.0, 0.0), spik.DEFAULT_TORSO_SURFACE_OFFSET)
            if frozen else None)
        obstacle_links, obstacle_samples = phm.build_obstacle_cache(
            collision_joints)
        source = self.verification_pairs

        def subset(keep, pairs):
            if pairs is None:
                return None
            kept = [pair for pair in pairs if keep(pair)]
            if isinstance(pairs, spik.VerificationPairs):
                return pairs.with_pairs(kept)
            return kept

        self_pairs = subset(lambda pair: not isinstance(pair[1], int), source)
        clearance_source = (None if source is None
                            else spik.human_clearance_pairs(source))
        press_groups = spik.offered_hand_clearance_groups(
            clearance_source, offered_hand, robot_arm,
            spik.PRESS_IN_HUMAN_CLEARANCE, hand_clearance=None)
        forearm_clearance = spik.PRESS_IN_FOREARM_CLEARANCE
        forearm_pairs = forearm_obs = None
        elbow = (collision_joints or {}).get('{}Elbow'.format(offered_hand))
        wrist = (collision_joints or {}).get('{}Wrist'.format(offered_hand))
        if (forearm_clearance is not None and clearance_source is not None
                and elbow is not None and wrist is not None
                and 'x_axis' in palm):
            forearm_pairs = spik.forearm_clearance_pairs(
                clearance_source, robot_arm)
            forearm_obs = spik.forearm_obstacles(
                elbow, wrist, palm['position'], spik.palm_rotation(palm))
        tolerance = spik.DEFAULT_COLLISION_VERIFY_TOLERANCE
        saved_av = self.robot.angle_vector().copy()
        saved_coords = self.robot.copy_worldcoords()
        # 各項目の最悪の値と、その点 (1 始まり)。
        worst = dict(self_=(float('inf'), None), human=(float('inf'), None),
                     forearm=(float('inf'), None))
        human_part = None
        try:
            for k, wp in enumerate(waypoints):
                phm._apply_waypoint(self.robot, joint_names, wp)
                if self_pairs is not None:
                    dist = spik.collision_pairs_min_distance(
                        self.robot, self_pairs, collision_joints,
                        obstacle_links=obstacle_links,
                        obstacle_samples=obstacle_samples)
                    dist = min(dist, spik.other_hand_base_clearance(
                        self.robot, robot_arm))
                    if dist < worst['self_'][0]:
                        worst['self_'] = (float(dist), k + 1)
                if press_groups and obstacle_links:
                    index, margin, _, _ = spik.grouped_clearance_shortfall(
                        self.robot, press_groups, obstacle_links)
                    if index is not None and margin < worst['human'][0]:
                        worst['human'] = (float(margin), k + 1)
                        human_part = spik.human_obstacle_names()[index]
                if forearm_pairs:
                    clearances = spik.human_obstacle_clearances(
                        self.robot, forearm_pairs, forearm_obs,
                        cull_distance=forearm_clearance)
                    margin = min(clearances.get(i, float('inf'))
                                 for i in (0, 1)) - forearm_clearance
                    if margin < worst['forearm'][0]:
                        worst['forearm'] = (float(margin), k + 1)
        finally:
            self.robot.angle_vector(saved_av)
            self.robot.newcoords(saved_coords)
        failed = []
        if worst['self_'][0] < -tolerance:
            failed.append('self')
        if worst['human'][0] < 0.0:
            failed.append('human')
        if worst['forearm'][0] < 0.0:
            failed.append('forearm')
        check_time = time.time() - t0

        def fmt(item):
            value, k = worst[item]
            return ('na' if k is None
                    else '{:+.4f}@{}'.format(value, k))

        # 数える用の決まった書式 (key=value、値は m、@ の後は点の番号 1 始まり)。
        print('[execute][refine-check] ok={} failed={} self={} human={} '
              'human_part={} forearm={} n={} time={:.3f}s'.format(
                  int(not failed), ','.join(failed) or '-', fmt('self_'),
                  fmt('human'), human_part or '-', fmt('forearm'),
                  len(waypoints), check_time))
        self._log_debug(dict(
            event='press_in_refine_check', ok=not failed, failed=failed,
            self_min=(None if worst['self_'][1] is None
                      else worst['self_'][0]),
            self_index=worst['self_'][1],
            human_margin=(None if worst['human'][1] is None
                          else worst['human'][0]),
            human_index=worst['human'][1], human_part=human_part,
            forearm_margin=(None if worst['forearm'][1] is None
                            else worst['forearm'][0]),
            forearm_index=worst['forearm'][1],
            n_waypoints=len(waypoints), time=check_time,
            has_skeleton=bool(frozen)))

    @staticmethod
    def _planar_matrix(x, y, yaw):
        c, s = math.cos(yaw), math.sin(yaw)
        return np.array([[c, -s, x], [s, c, y], [0.0, 0.0, 1.0]])

    def _planned_base_in_odom(self, plan):
        """送った台車のゴール (``_segment_base_plan``) の各点を odom 系で返す:
        ``(時刻 [s], 位置 (n, 2), 速度 (n, 2), yaw (n,), yaw の速度 (n,))``
        (先頭が送信時の位置)。"""
        points = np.vstack([np.zeros(3), plan['points']])
        times = np.asarray(plan['times'], dtype=np.float64)
        velocities = plan.get('velocities')
        if velocities is None:
            velocities = self._point_velocities(np.diff(points, axis=0), times)
        x0, y0, yaw0 = self._odom_pose(plan['start_odom'])
        rot = self._planar_matrix(0.0, 0.0, yaw0)[:2, :2]
        return (np.concatenate([[0.0], np.cumsum(times)]),
                np.array([x0, y0]) + points[:, :2] @ rot.T,
                velocities[:, :2] @ rot.T, yaw0 + points[:, 2],
                velocities[:, 2])

    def _clearance_scale(self, shift_at, hover_wp, joint_names, offered_hand,
                         hand_shift):
        """台車のずらしを縮める割合を、人体との距離の検証で決める。

        ``shift_at(scale)`` はその割合のときの hover の台車のずらし (計画の系の
        xy)。差し出した手は ``hand_shift`` だけ動かした骨格で見る。
        CLEARANCE_SCALES の順に通る (余裕 >= 0) 最初の割合を返す。
        どれも通らなくても、ずらさない (割合 0) より余裕が増える割合があれば
        その最良を返す (手が先に動いていると、ずらさなくても動いた手に近づき
        すぎるため)。``(割合 or None, 余裕 [m])``。
        """
        def margin_at(scale):
            shift_plan = shift_at(scale)
            moved = dict(hover_wp, base_position=[
                hover_wp['base_position'][0] + float(shift_plan[0]),
                hover_wp['base_position'][1] + float(shift_plan[1]), 0.0])
            return self._hover_clearance_margin(
                moved, joint_names, offered_hand, hand_shift=hand_shift)

        margins = []
        for scale in CLEARANCE_SCALES:
            margin = margin_at(scale)
            if margin >= 0.0:
                return scale, margin
            margins.append((margin, scale))
        best_margin, best_scale = max(margins)
        if best_margin > margin_at(0.0):
            return best_scale, best_margin
        return None, best_margin

    def _hover_clearance_margin(self, waypoint, joint_names, offered_hand,
                                hand_shift=None):
        """``waypoint`` (hover) の、差し出し時の骨格に対する人体との距離の余裕 [m]
        (0 以上なら通過、骨格が無ければ inf)。``hand_shift`` (計画の系の xy) が
        あれば、差し出した手 (手首と手の点) だけその分動かした骨格で見る。"""
        with self._lock:
            frozen = self._frozen_joint_positions
        if not frozen:
            return float('inf')
        if hand_shift is not None:
            moved = np.array([hand_shift[0], hand_shift[1], 0.0])
            frozen = {
                name: ((np.asarray(p, dtype=np.float64) + moved).tolist()
                       if name.startswith((offered_hand + 'Hand',
                                           offered_hand + 'PalmModel'))
                       or name == offered_hand + 'Wrist' else p)
                for name, p in frozen.items()}
        collision_joints = spik.shift_torso_joints_from_surface(
            frozen, (0.0, 0.0), spik.DEFAULT_TORSO_SURFACE_OFFSET)
        return float(phm.verify_human_clearance(
            self.robot, joint_names, [waypoint],
            self.motion_verification_pairs,
            phm.build_obstacle_cache(collision_joints),
            hand=offered_hand,
            robot_arm=spik.DEFAULT_ROBOT_ARM[offered_hand])[0])

    def _send_tail_goal(self, points):
        """``in_motion_correction.build_retarget_points`` の形の点列を台車の新しいゴールとして
        送る (動作中のゴールは取り消さず置き換える。時刻 0 は受信時点)。"""
        goal = control_msgs.msg.FollowJointTrajectoryGoal()
        goal.trajectory.joint_names = list(
            self.ri.move_base_trajectory_joint_names)
        for t, position, velocity, yaw, yaw_rate in points:
            goal.trajectory.points.append(
                trajectory_msgs.msg.JointTrajectoryPoint(
                    positions=[float(position[0]), float(position[1]),
                               float(yaw)],
                    velocities=[float(velocity[0]), float(velocity[1]),
                                float(yaw_rate)],
                    time_from_start=rospy.Duration(t)))
        self.ri.move_base_trajectory_action.send_goal(goal)

    def _planned_palm_anchor(self, origin_wp, hover_wp):
        """計画の掌の、区間先頭 (``origin_wp`` の台車) を原点とする系の xy と、
        hover の台車から見た xy の組 (計画の掌が無ければ None)。"""
        with self._lock:
            planned_palm = self._current_palm
        if planned_palm is None:
            return None
        palm = np.asarray(planned_palm['position'], dtype=np.float64)[:2]
        origin = [origin_wp['base_position'][0], origin_wp['base_position'][1],
                  origin_wp['base_yaw']]
        hover = [hover_wp['base_position'][0], hover_wp['base_position'][1],
                 hover_wp['base_yaw']]
        return (in_motion_correction.inverse_transform_point(origin, palm),
                in_motion_correction.inverse_transform_point(hover, palm))

    def _retarget_approach(self, stop, deadline, origin_wp, hover_wp,
                           joint_names, result):
        """接近中、``stop`` が立つか ``deadline`` (time.time()) まで
        RETARGET_PERIOD 秒ごとに ``_retarget_approach_once`` を行う。ずらした
        ときは止まってからの補正もその掌に合わせるよう ``self._tail_correction``
        に残す。"""
        state = dict(shifts=[], total=np.zeros(2), count=0, last_reason=None)
        while not stop.is_set() and not rospy.is_shutdown():
            if time.time() >= deadline or state['count'] >= RETARGET_MAX_COUNT:
                break
            try:
                self._retarget_approach_once(
                    state, origin_wp, hover_wp, joint_names, result)
            except Exception as exc:  # noqa: BLE001  (失敗しても計画どおり進む)
                state['last_reason'] = 'exception: {!r}'.format(exc)
                rospy.logwarn_throttle(
                    5.0, '[execute][retarget] 再照準に失敗しました ({!r})。'
                    .format(exc))
            stop.wait(RETARGET_PERIOD)
        anchor = self._planned_palm_anchor(origin_wp, hover_wp)
        record = dict(event='approach_retarget_summary',
                      applied=state['count'] > 0, count=state['count'],
                      total=[float(v) for v in state['total']],
                      last_reason=state['last_reason'])
        if state['count'] > 0 and anchor is not None:
            # 止まってからの補正の目標は「ずらした掌を計画どおりに見る位置」。
            record.update(
                palm_world=[float(v) for v in anchor[0] + state['total']],
                palm_in_base=[float(v) for v in anchor[1]])
        self._tail_correction = record
        self._log_debug(record)
        if state['count'] > 0:
            print('[execute] 接近中に台車の軌道を掌に合わせて {} 回ずらしました '
                  '(合計 {:+.0f}mm, {:+.0f}mm、区間先頭の台車系)。'.format(
                      state['count'], state['total'][0] * 1e3,
                      state['total'][1] * 1e3))
        else:
            log_debug('[execute] 接近中の再照準は行いませんでした ({})。'.format(
                state['last_reason']))

    def _retarget_palm_estimate(self):
        """直近 RETARGET_WINDOW 秒の掌の検出を、スキャンを順につないだ照合で
        区間先頭の台車系 (xy) に置いた中央値と件数 (足りなければ ``(None, 理由)``)。"""
        with self._lock:
            detections = list(self._hand_palms_base)
        if not detections:
            return None, 'no_detection'
        if time.time() - detections[-1][1] > RETARGET_DETECTION_MAX_AGE:
            return None, 'stale'
        newest = detections[-1][0]
        palms = []
        with self._scan_odometry_lock:
            odometry = self._scan_odometry
            origin = self._scan_odometry_start
            if odometry is None:
                return None, 'no_scan_odometry'
            for stamp, _, palm_base, odom_from_base in detections:
                if stamp < newest - RETARGET_WINDOW or odom_from_base is None:
                    continue
                odom_delta = scan_matching.relative(
                    origin, self._planar_pose(odom_from_base))
                pose, gap = odometry.pose_at(stamp, odom_delta)
                if abs(gap) > RETARGET_SCAN_MAX_GAP:
                    continue
                palms.append(in_motion_correction.transform_point(
                    pose, palm_base[:2]))
        if len(palms) < RETARGET_MIN_DETECTIONS:
            return None, 'few_detections({})'.format(len(palms))
        return np.median(np.asarray(palms), axis=0), len(palms)

    def _retarget_approach_once(self, state, origin_wp, hover_wp, joint_names,
                                result):
        """掌の検出が今の目標からずれていれば、残りの台車軌道を平行移動した
        ゴールに差し替える。``state`` (``shifts``: 送ったずらし (odom 系, 効かせ
        始めた計画の時刻) の列、``total``: 区間先頭の台車系の合計) を更新する。"""
        plan = self._segment_base_plan
        anchor = self._planned_palm_anchor(origin_wp, hover_wp)
        if plan is None or plan['sent_time'] is None or anchor is None:
            state['last_reason'] = 'no_plan'
            return
        planned_palm = anchor[0]
        estimate, info = self._retarget_palm_estimate()
        if estimate is None:
            state['last_reason'] = info
            return
        record = dict(event='approach_retarget', applied=False,
                      n_detections=info,
                      estimate=[float(v) for v in estimate],
                      planned_palm=[float(v) for v in planned_palm],
                      previous_total=[float(v) for v in state['total']])
        wanted = estimate - planned_palm
        if np.linalg.norm(wanted) > RETARGET_MAX_SHIFT:
            record['reason'] = state['last_reason'] = 'too_large'
            self._log_debug(record)
            return
        if np.linalg.norm(wanted - state['total']) < RETARGET_MIN_SHIFT:
            state['last_reason'] = 'small'
            return

        # 人体との距離は hover を合計のずらし分だけ動かし、差し出した手も同じだけ
        # 動かした骨格で見る (計画の系は区間先頭の系を先頭の向きだけ回したもの)。
        start_to_plan = self._planar_matrix(
            0.0, 0.0, origin_wp['base_yaw'])[:2, :2]
        scale, margin = self._clearance_scale(
            lambda s: start_to_plan @ (
                state['total'] + (wanted - state['total']) * s),
            hover_wp, joint_names, result['offered_hand'],
            start_to_plan @ wanted)
        if scale is None:
            record.update(reason='clearance', clearance_margin=margin)
            state['last_reason'] = 'clearance'
            self._log_debug(record)
            return
        delta = (wanted - state['total']) * scale

        # 区間先頭の (実際の) 系のずらしを odom 系へ: 実際の台車は odom から
        # yaw だけ回っている (回転中は odom が先行する) ので、その分戻して送る。
        with self._scan_odometry_lock:
            odometry = self._scan_odometry
            if odometry is None:
                state['last_reason'] = 'no_scan_odometry'
                return
            _, actual_pose, _, odom_delta = odometry.latest()
        odom_to_actual_yaw = scan_matching.wrap_angle(
            actual_pose[2] - odom_delta[2])
        start_yaw = self._odom_pose(plan['start_odom'])[2]
        delta_odom = self._planar_matrix(
            0.0, 0.0, start_yaw - odom_to_actual_yaw)[:2, :2] @ delta

        cum_times, positions, velocities, yaws, yaw_rates = \
            self._planned_base_in_odom(plan)
        elapsed = time.time() - plan['sent_time']
        x, y, yaw = self._odom_pose(self.ri.odom)
        twist = self.ri.odom_msg.twist.twist
        c, s = math.cos(yaw), math.sin(yaw)
        current_velocity = np.array(
            [c * twist.linear.x - s * twist.linear.y,
             s * twist.linear.x + c * twist.linear.y])

        def build(shift):
            return in_motion_correction.build_retarget_points(
                cum_times, positions, velocities, yaws, yaw_rates, elapsed,
                np.array([x, y]), current_velocity, yaw, twist.angular.z,
                state['shifts'] + [(shift, elapsed)])

        # 後退は許す (進行方向の速度の下限は見ない) が、速さと車輪の速度の
        # 上限は守る。
        points, scale = in_motion_correction.monotone_tail(
            build, delta_odom, np.zeros(2),
            max_speed=BASE_MAX_VEL * VEL_LIMIT_RATIO,
            max_wheel_speed=execution_timing.BASE_MAX_WHEEL_SPEED)
        if points is None:
            record['reason'] = state['last_reason'] = 'late_or_fast'
            self._log_debug(record)
            return
        self._send_tail_goal(points)
        state['shifts'].append((delta_odom * scale, elapsed))
        state['total'] = state['total'] + delta * scale
        state['count'] += 1
        state['last_reason'] = 'applied'
        record.update(
            applied=True, reason='applied', elapsed=elapsed,
            delta=[float(v) for v in delta * scale],
            total=[float(v) for v in state['total']],
            speed_scale=float(scale), clearance_margin=margin,
            odom_to_actual_yaw_deg=math.degrees(odom_to_actual_yaw))
        self._log_debug(record)
        log_debug('[execute][retarget] 掌が目標から {:.0f}mm ずれていたので、'
                  '残りの台車軌道を ({:+.0f}mm, {:+.0f}mm) ずらしました '
                  '(検出 {} 件、合計 {:.0f}mm、残り {:.1f}s)。'.format(
                      np.linalg.norm(wanted - (state['total'] - delta * scale))
                      * 1e3, delta[0] * scale * 1e3, delta[1] * scale * 1e3,
                      info, np.linalg.norm(state['total']) * 1e3,
                      float(cum_times[-1]) - elapsed))

    def _wait_joint_settle(self, label, waypoint, joint_names, robot_arm):
        """実機の腕が ``waypoint`` に追いつく (関節角由来の手先のずれ <=
        ``JOINT_SETTLE_HAND_TOLERANCE``) まで最大 ``JOINT_SETTLE_TIMEOUT`` 秒待つ
        (時間切れでも止めない)。"""
        tolerance = JOINT_SETTLE_HAND_TOLERANCE
        timeout = JOINT_SETTLE_TIMEOUT
        start = time.time()
        hand_err, over = self._joint_tracking_error(
            waypoint, joint_names, robot_arm)
        self._print_joint_tracking(
            '{} 到達直後'.format(label), hand_err, over)
        if np.linalg.norm(hand_err) <= tolerance:
            return
        while not rospy.is_shutdown():
            if time.time() - start >= timeout:
                print('[execute][WARN] {}: {:.1f} 秒待っても腕が指令に'
                      '追いつきませんでした (手先のずれ {:.1f}mm > {:.1f}mm)。'
                      'このまま進みます。'.format(
                          label, timeout, np.linalg.norm(hand_err) * 1e3,
                          tolerance * 1e3))
                break
            rospy.sleep(JOINT_SETTLE_POLL_PERIOD)
            hand_err, over = self._joint_tracking_error(
                waypoint, joint_names, robot_arm)
            if np.linalg.norm(hand_err) <= tolerance:
                break
        self._print_joint_tracking(
            '{} 待機後 ({:.2f}s)'.format(label, time.time() - start),
            hand_err, over)

    @staticmethod
    def _print_joint_tracking(label, hand_err, over):
        """``_joint_tracking_error`` の結果を ``[debug][joint]`` ログに出す。"""
        log_debug('[debug][joint] {}: 手先のずれ(関節角のみ由来)={:.1f}mm '
              '(dx={:+.1f} dy={:+.1f} dz={:+.1f}mm, world系), '
              '1deg/5mm超の関節 {}個: {}'.format(
                  label, np.linalg.norm(hand_err) * 1e3,
                  hand_err[0] * 1e3, hand_err[1] * 1e3, hand_err[2] * 1e3,
                  len(over), ', '.join(over) if over else 'なし'))

    def _joint_tracking_error(self, waypoint, joint_names, robot_arm):
        """``waypoint`` の指令関節角と実機の関節角の差を求める。

        Returns: ``(hand_err, over)``。``hand_err`` は関節角だけから求めた
        手先のずれ (指令 - 実機、world 系 [m])、``over`` は 1deg (直動は
        5mm) を超えた関節の表示文字列。``self.real_robot`` の姿勢は戻す。
        """
        saved_av = self.real_robot.angle_vector().copy()
        try:
            actual_av = self.ri.angle_vector().copy()
            name_to_angle = dict(zip(joint_names,
                                     waypoint['joint_angle_vector']))
            for joint in self.real_robot.joint_list:
                if joint.name in name_to_angle:
                    joint.joint_angle(name_to_angle[joint.name])
            target_av = self.real_robot.angle_vector().copy()
            end_coords = getattr(self.real_robot,
                                 '{}arm_end_coords'.format(robot_arm))
            target_hand = end_coords.worldpos().copy()
            self.real_robot.angle_vector(actual_av)
            actual_hand = end_coords.worldpos().copy()
        finally:
            self.real_robot.angle_vector(saved_av)

        controller_joint_names = {
            name for param in self.ri.controller_param_table[
                self.ri.controller_type]
            for name in param['joint_names']}
        diffs = self.ri.sub_angle_vector(target_av, actual_av)
        entries = []  # (閾値で正規化した大きさ, 表示文字列)
        for joint, diff, target, actual in zip(
                self.real_robot.joint_list, diffs, target_av, actual_av):
            if joint.name not in controller_joint_names:
                continue
            if isinstance(joint, LinearJoint):
                entries.append((abs(diff) / 0.005,
                                '{}={:+.1f}mm (指令{:.1f}/実測{:.1f})'.format(
                                    joint.name, diff * 1e3, target * 1e3,
                                    actual * 1e3)))
            else:
                entries.append((abs(diff) / math.radians(1.0),
                                '{}={:+.1f}deg (指令{:.1f}/実測{:.1f})'.format(
                                    joint.name, math.degrees(diff),
                                    math.degrees(target),
                                    math.degrees(actual))))
        entries.sort(reverse=True)
        over = [text for score, text in entries if score > 1.0]
        return target_hand - actual_hand, over

    def _set_hand_grasp(self, grasp):
        """ハンドの握る (True) / 開く (False) を ``/aero_hand_grasp_service/grasp``
        (SetBool) で切り替える (失敗しても実機動作は止めない)。"""
        name = '/aero_hand_grasp_service/grasp'
        if not getattr(self, 'grasp_service_available', True):
            # 起動時に無かった場合は待たずに飛ばす (タイムアウト待ちを避ける)。
            print('[execute] {} が起動時に無かったためハンドの切り替えを'
                  '省略します ({})'.format(name, grasp))
            return
        try:
            response = rospy.ServiceProxy(name, SetBool)(bool(grasp))
            if grasp:
                self._hand_grasped = True
            print('[execute] ハンドを{} (success={}, {})'.format(
                '握ります' if grasp else '開きます',
                response.success, response.message))
        except Exception as e:  # noqa: BLE001
            print('[execute] ハンドの切り替えに失敗しました ({}): {}'.format(
                grasp, e))
            if grasp:
                self._hand_grasped = True

    def _say(self, text, wait=False):
        """``text`` を発話する (非ブロッキング、発話できなければ何もしない)。

        ``wait=True`` なら別スレッドで発話の完了を待ち、完了で set される
        ``threading.Event`` を返す (発話しないときは set 済み)。
        """
        done = threading.Event()
        if self.sound_client is None or not text:
            done.set()
            return done if wait else None
        if wait:
            threading.Thread(target=self._say_and_wait, args=(text, done),
                             daemon=True).start()
            return done
        try:
            self.sound_client.say(text, voice=self.speech['voice'])
        except Exception:  # noqa: BLE001  (発話失敗で実機動作を止めない)
            pass
        return None

    def _say_and_wait(self, text, done):
        """action で ``text`` を発話して完了を待ち、``done`` を set する。

        要求から再生開始 (最初の feedback) と完了までの時間をログに出す。action
        サーバが無ければ topic で送り、文字数から見積もった時間だけ待つ。
        """
        from actionlib_msgs.msg import GoalStatus
        from sound_play.msg import SoundRequest, SoundRequestGoal
        t_request = time.time()
        first_feedback = []
        try:
            client = self.sound_client.actionclient
            if not client.wait_for_server(
                    rospy.Duration(SPEECH_SERVER_TIMEOUT)):
                self.sound_client.say(text, voice=self.speech['voice'])
                estimate = (SPEECH_FALLBACK_BASE
                            + self.speech['per_char'] * len(text))
                print('[speech] 発話の action サーバが無いため、完了を待たずに '
                      '{:.1f} 秒待ちます。'.format(estimate))
                time.sleep(estimate)
                return
            goal = SoundRequestGoal()
            goal.sound_request.sound = SoundRequest.SAY
            goal.sound_request.command = SoundRequest.PLAY_ONCE
            goal.sound_request.arg = text
            goal.sound_request.arg2 = self.speech['voice']
            goal.sound_request.volume = 1.0
            client.send_goal(
                goal, feedback_cb=lambda _fb: first_feedback.append(
                    time.time()) if not first_feedback else None)
            finished = client.wait_for_result(
                rospy.Duration(SPEECH_RESULT_TIMEOUT))
            t_done = time.time()
            # wait_for_result は ABORTED でも True を返すので state で判定する
            # (音声合成に失敗すると sound_play は再生せず即 abort する)。
            state = client.get_state()
            started = ('{:.2f} 秒後に再生開始、'.format(
                first_feedback[0] - t_request) if first_feedback else '')
            if not finished:
                outcome = '打ち切り (時間切れ)'
            elif state == GoalStatus.SUCCEEDED:
                outcome = '完了'
            else:
                state_names = {v: k for k, v in vars(GoalStatus).items()
                               if k.isupper() and isinstance(v, int)}
                outcome = '失敗 ({}、再生されていません)'.format(
                    state_names.get(state, state))
            print('[speech] 発話 ({} 文字) は要求から {}{:.2f} 秒で{}。'.format(
                len(text), started, t_done - t_request, outcome))
            log_debug_event(dict(
                event='speech', n_chars=len(text), finished=bool(finished),
                state=int(state),
                start_delay=(first_feedback[0] - t_request
                             if first_feedback else None),
                total=t_done - t_request))
        except Exception as exc:  # noqa: BLE001  (発話失敗で実機動作を止めない)
            print('[speech] 発話の完了待ちに失敗しました ({})。'.format(exc))
        finally:
            done.set()

    def _execute_waypoint_segment(self, waypoints, joint_names,
                                  min_segment_time=MIN_SEGMENT_TIME,
                                  on_sent=None, neck_from_current=False,
                                  splice=None):
        """``waypoints`` (先頭が現在の姿勢) を 1 つの滑らかな軌道として台車・腕を
        並行に実行する。``on_sent`` はゴール送信直後 (完了待ちの前) に呼ぶ。
        ``neck_from_current`` なら首の角度は全点で今の実機の角度にする (首を
        追従に任せるとき、首を計画の角度へ動かす時間で区間を延ばさない)。
        ``splice`` (待機点へ走っている ``self._pre_move``) があれば、先頭は
        動く前の姿勢で、台車は今の位置・速度から残りへつないで送る
        (``_splice_send``)。

        Returns: ``(start_odom_coords, final_traj_point)`` (送信時の odom と
        最終 waypoint の先頭基準 ``[dx, dy, dyaw]``、台車移動なしなら None。
        ``splice`` なら動く前の odom とそこからの量)。
        """
        arm_angle_vectors = []
        for wp in waypoints:
            name_to_angle = dict(zip(joint_names, wp['joint_angle_vector']))
            for joint in self.real_robot.joint_list:
                if joint.name in name_to_angle:
                    joint.joint_angle(name_to_angle[joint.name])
            arm_angle_vectors.append(self.real_robot.angle_vector())
        if neck_from_current and arm_angle_vectors:
            current_av = np.asarray(self.ri.angle_vector(), dtype=np.float64)
            joint_list = self.real_robot.joint_list
            for joint in (self.real_robot.neck_y_joint,
                          self.real_robot.neck_p_joint,
                          self.real_robot.neck_r_joint):
                index = joint_list.index(joint)
                for av in arm_angle_vectors:
                    av[index] = current_av[index]
        # 先頭 waypoint からの累積移動量 (move_trajectory_sequence は各要素を
        # 開始時の odom から独立に適用する)。
        base_trajectory_points = execution_timing.base_trajectory_points(
            waypoints)

        if splice is not None:
            start_odom_coords, time_list = self._splice_send(
                splice, waypoints, arm_angle_vectors, min_segment_time)
            if on_sent is not None:
                on_sent()
            self._wait_body_interpolation()
            self._log_controller_states()
            self.ri.move_base_trajectory_action.wait_for_result()
            log_debug('[debug][segment] 差し替えた接近の台車のゴール終了 ({})'
                      .format(GOAL_STATUS_NAMES.get(
                          self.ri.move_base_trajectory_action.get_state())))
            return start_odom_coords, base_trajectory_points[-1]

        # それぞれ 1 ゴールで送る (非ブロッキング)。台車と腕に同じ time_list を渡して揃える。
        time_list = self._limited_time_list(
            arm_angle_vectors, base_trajectory_points,
            [min_segment_time] * len(waypoints))
        start_odom_coords = None
        self._segment_time_list = list(time_list)
        if arm_angle_vectors:
            self.ri.angle_vector_sequence(arm_angle_vectors, time_list)
        if base_trajectory_points:
            start_odom_coords = self.ri.odom
            log_debug('[debug][segment] waypoint数={} 計画上のdyaw={:.1f}deg '
                  '(=[{}]) 送信直前odom_yaw={:.1f}deg '
                  'time_list合計={:.3f}s (=[{}])'
                  .format(
                      len(base_trajectory_points),
                      math.degrees(base_trajectory_points[-1][2]),
                      ', '.join('{:.1f}'.format(math.degrees(p[2]))
                               for p in base_trajectory_points),
                      math.degrees(matrix2ypr(start_odom_coords.rotation)[0]),
                      sum(time_list),
                      ', '.join('{:.2f}'.format(t) for t in time_list)))
            plan = dict(
                points=np.asarray(base_trajectory_points, dtype=np.float64),
                times=[float(t) for t in time_list],
                start_odom=start_odom_coords, sent_time=None)
            self._segment_base_plan = plan
            self._send_base_trajectory(
                base_trajectory_points, time_list, wait=False)
            plan['sent_time'] = time.time()
        if on_sent is not None:
            on_sent()

        if arm_angle_vectors:
            self._wait_body_interpolation()
            self._log_controller_states()
        if base_trajectory_points:
            self.ri.move_base_trajectory_action.wait_for_result()
            odom_after = self.ri.odom
            expected_yaw = (matrix2ypr(start_odom_coords.rotation)[0]
                            + base_trajectory_points[-1][2])
            actual_yaw = matrix2ypr(odom_after.rotation)[0]
            state = self.ri.move_base_trajectory_action.get_state()
            log_debug('[debug][segment] wait_for_result 直後 (ゴール終了状態 {}) '
                  'odom_yaw={:.1f}deg (期待値={:.1f}deg, 差={:.1f}deg)'.format(
                      GOAL_STATUS_NAMES.get(state, state),
                      math.degrees(actual_yaw), math.degrees(expected_yaw),
                      math.degrees(
                          (expected_yaw - actual_yaw + math.pi)
                          % (2 * math.pi) - math.pi)))

        final_traj_point = (
            base_trajectory_points[-1] if base_trajectory_points else None)
        return start_odom_coords, final_traj_point

    @staticmethod
    def _action_name(action):
        return getattr(getattr(action, 'action_client', None), 'ns',
                       None) or getattr(action, 'name', '?')

    def _wait_body_interpolation(self):
        """腕・脚・腰などの各コントローラのゴールが終わるまで待つ
        (``ri.wait_interpolation`` 相当)。首は顔・掌の追従が指令を送り直し続けて
        ゴールが終わらないので追従中は待たない。待ち時間をログに出す。"""
        skip_head = (self._head_face_tracking.is_set()
                     or self._head_hand_following.is_set())
        waited = []
        for action in self.ri.controller_table[self.ri.controller_type]:
            name = self._action_name(action)
            if skip_head and name.startswith('head_controller'):
                waited.append('{}=待たない'.format(name))
                continue
            t0 = time.time()
            action.wait_for_result(timeout=rospy.Duration(0))
            waited.append('{}={:.1f}s'.format(name, time.time() - t0))
        log_debug('[debug][segment] ゴール完了待ち: ' + ', '.join(waited))

    def _log_controller_states(self):
        """腕・脚・腰などの各コントローラのゴール終了状態をログに出す
        (ABORTED の関節を見つけるため)。"""
        parts = []
        for action in self.ri.controller_table[self.ri.controller_type]:
            state = action.get_state()
            name = self._action_name(action)
            parts.append('{}={}'.format(
                name, GOAL_STATUS_NAMES.get(state, state)))
        log_debug('[debug][segment] 腕・脚コントローラのゴール終了状態: '
                  + ', '.join(parts))

    def _splice_send(self, splice, base_wps, arm_avs, min_segment_time,
                     arm_tail_avs=(), arm_tail_times=()):
        """待機点へ走っている台車 (``splice`` = ``self._pre_move``) の今の位置・
        速度から、``base_wps`` (先頭は動く前の姿勢、次が待機点) の残りへ
        つないで台車と腕に送る。``arm_avs`` は ``base_wps`` に対応する腕の
        関節角列、``arm_tail_avs``・``arm_tail_times`` はその後に腕だけ続ける点。

        先頭 (動く前の姿勢) を今の姿勢に替え、今の姿勢から待機点の先の点
        (``execution_timing.splice_target_index``、待機点と lead-in の始めは
        通らない) -> 残りを、今の速度を始点の速度として時間を決めて送る。
        ``self._segment_base_plan`` は動く前の odom を区間先頭として記録する
        (基準スキャンと同じ位置。補正・再照準はこれを使う)。

        Returns: ``(動く前の odom, 区間の時間のリスト)``。区間の時間は
        ``base_wps`` と同じ数 (先頭の区間と通らない点への区間は
        ``SPLICE_BOOKKEEPING_TIME``。記録用で添字を変えないため)。
        """
        origin = self._odom_pose(splice['start_odom'])
        offset, start_velocity = self._splice_state(origin)
        send_wps = execution_timing.spliced_start(base_wps, offset)
        target = execution_timing.splice_target_index(
            send_wps, splice.get('lead_end', len(send_wps) - 1))
        target = max(target, 1)
        base_points = execution_timing.base_trajectory_points(
            send_wps)[target:]
        avs = list(arm_avs[target:])
        times = self._limited_time_list(
            avs, base_points, [min_segment_time] * len(avs),
            base_start_velocity=start_velocity)
        full_times = [SPLICE_BOOKKEEPING_TIME] * target + list(times)
        self._segment_time_list = list(full_times)
        self.ri.angle_vector_sequence(
            avs + list(arm_tail_avs), list(times) + list(arm_tail_times))
        # 時間を決めている間も台車は走っているので、今の位置・速度は送る直前に
        # 測り直す。残りの点は動く前の位置を基準にした odom の絶対位置で送り、
        # 送るゴールと記録 (再照準・補正の基準) を同じ点にする。
        offset, start_velocity = self._splice_state(origin)
        rest = np.asarray(execution_timing.base_trajectory_points(
            base_wps)[target:], dtype=np.float64)
        plan = self._spliced_plan(splice, offset, start_velocity, rest,
                                  times)
        self._segment_base_plan = plan
        cum_times, positions, velocities, yaws, yaw_rates = \
            self._planned_base_in_odom(plan)
        start = 1  # 先頭 (動く前の位置) は送らない。時刻 0 は今の位置。
        t0 = cum_times[start]
        self._send_tail_goal([
            (float(cum_times[i] - t0), positions[i], velocities[i], yaws[i],
             yaw_rates[i]) for i in range(start, len(cum_times))])
        plan['sent_time'] = time.time() - plan['times'][0]
        log_debug('[debug][segment] 待機点へ走っている台車を差し替えました '
                  '(動く前から {:+.3f} m, {:+.3f} m、速さ {:.2f} m/s、{} 点目へ '
                  '{:.2f}s でつなぐ、台車 {} 点 {:.2f}s)'.format(
                      offset[0], offset[1],
                      float(np.linalg.norm(start_velocity[:2])), target,
                      times[0], len(times), sum(times)))
        self._log_debug(dict(
            event='pre_move_splice', offset=[float(v) for v in offset],
            start_velocity=[float(v) for v in start_velocity],
            since_sent=float(plan['times'][0]), target=int(target),
            first_segment=float(times[0]), total=float(sum(times))))
        return splice['start_odom'], full_times

    def _splice_state(self, origin):
        """今の台車の、動く前の姿勢 ``origin`` (odom の ``[x, y, yaw]``) から
        見た姿勢 ``[dx, dy, dyaw]`` と、台車の系の速度 ``[vx, vy, vyaw]``。"""
        offset = scan_matching.relative(origin, self._odom_pose(self.ri.odom))
        twist = self.ri.odom_msg.twist.twist
        return offset, np.array(
            [twist.linear.x, twist.linear.y, twist.angular.z])

    def _spliced_plan(self, splice, offset, start_velocity, rest_points,
                      times):
        """``_splice_send`` で送るゴールを、動く前の姿勢を区間先頭とする
        ``_segment_base_plan`` の形にする。点は ``[今の位置 offset] +
        rest_points`` (どちらも動く前の系)、先頭の区間 (動く前 -> 今の位置)
        は待機点へ送ってからの時間。点の速度は今の速度を始点にして付ける
        (``_planned_base_in_odom`` で送るゴールを作るので、送るものと同じ)。"""
        rest_points = np.asarray(rest_points, dtype=np.float64)
        points = np.vstack([np.asarray(offset, dtype=np.float64)[None],
                            rest_points])
        deltas = np.diff(points, axis=0)
        # 区間の差は今の位置の系で付ける (時間を決めたときと同じ軸)。
        rot = self._planar_matrix(0.0, 0.0, offset[2])[:2, :2]
        deltas_now = deltas.copy()
        deltas_now[:, :2] = deltas[:, :2] @ rot
        velocities = self._point_velocities(
            deltas_now, np.asarray(times, dtype=np.float64))
        velocities[0] = start_velocity
        velocities[:, :2] = velocities[:, :2] @ rot.T
        elapsed = max(time.time() - splice['sent_time'],
                      SPLICE_BOOKKEEPING_TIME)
        return dict(points=points, times=[float(elapsed)] + [
                        float(t) for t in times],
                    velocities=np.vstack([np.zeros(3), velocities]),
                    start_odom=splice['start_odom'], sent_time=None)

    def _send_base_trajectory(self, base_trajectory_points, time_list,
                              wait):
        """区間先頭基準の累積 ``[dx, dy, dyaw]`` 列を ``time_list`` で台車に送る。

        各点の速度は ``_point_velocities`` で付け直す (skrobot のままだと静止から
        区間の平均速度へ跳ぶため)。
        """
        goal = self.ri.move_trajectory_sequence(
            base_trajectory_points, time_list, stop=True, send_action=False)
        points = goal.goal.trajectory.points
        deltas = np.diff(np.vstack([
            np.zeros(3),
            np.asarray(base_trajectory_points, dtype=np.float64)]), axis=0)
        point_vel = self._point_velocities(
            deltas, np.asarray(time_list, dtype=np.float64))
        yaw0 = points[0].positions[2]
        cos_yaw, sin_yaw = math.cos(yaw0), math.sin(yaw0)
        for point, (vx, vy, vyaw) in zip(points, point_vel):
            point.velocities = [cos_yaw * vx - sin_yaw * vy,
                                sin_yaw * vx + cos_yaw * vy,
                                vyaw]
        self.ri.move_base_trajectory_action.send_goal(goal.goal)
        if wait:
            self.ri.move_base_trajectory_action.wait_for_result()

    def _limited_time_list(self, arm_angle_vectors, base_trajectory_points,
                           time_list, start_av=None, base_start_velocity=None):
        """区間ごとの所要時間を、律速する軸の指令の速度・加速度の最大値がちょうど
        上限 (× ``VEL_LIMIT_RATIO``、加速度は ``ACCEL_TIME``) になるよう決めて返す。
        ``time_list`` は区間ごとの下限。

        ``arm_angle_vectors``: 送る関節角列 (始点は ``start_av``、None なら
        実機の現在角)。
        ``base_trajectory_points``: 区間先頭からの累積 ``[dx, dy, dyaw]`` 列。
        None/空なら判定から外す。コントローラが 3 次エルミートで補間するので、
        その最大値で判定する。
        """
        arm_deltas = arm_max_vel = None
        if arm_angle_vectors:
            ri = self.ri
            controller_joint_names = {
                name for param in ri.controller_param_table[ri.controller_type]
                for name in param['joint_names']}
            # コントローラで動かさない関節は判定から外す (inf)。
            arm_max_vel = execution_timing.joint_max_velocities(
                self.real_robot.joint_list, controller_joint_names)
            avs = [ri.angle_vector() if start_av is None
                   else np.asarray(start_av)] + list(arm_angle_vectors)
            arm_deltas = np.array([ri.sub_angle_vector(avs[i + 1], avs[i])
                                   for i in range(len(arm_angle_vectors))])
        return execution_timing.limited_time_list(
            arm_deltas, arm_max_vel, base_trajectory_points, time_list,
            log=log_debug, base_start_velocity=base_start_velocity)

    # 台車の点の速度 (送るゴール・送ったゴールの再現の両方。止まっている区間の
    # 両端は 0)。
    _point_velocities = staticmethod(execution_timing.base_point_velocities)

    def _wait_odom_settle(self, timeout=ODOM_SETTLE_TIMEOUT):
        """odom が止まるまで最大 ``timeout`` 秒待つ。
        ``(待った時間 [s], (その間の移動距離 [m], 回転 [rad]))`` を返す。"""
        start = time.time()
        first = self._odom_pose(self.ri.odom)
        prev = first
        while not rospy.is_shutdown() and time.time() - start < timeout:
            rospy.sleep(ODOM_SETTLE_WINDOW)
            cur = self._odom_pose(self.ri.odom)
            step = scan_matching.relative(prev, cur)
            prev = cur
            if (math.hypot(step[0], step[1]) < ODOM_SETTLE_POSITION
                    and abs(step[2]) < ODOM_SETTLE_ANGLE):
                break
        total = scan_matching.relative(first, prev)
        return time.time() - start, (math.hypot(total[0], total[1]),
                                     abs(total[2]))

    @staticmethod
    def _odom_pose(coords):
        """odom の ``Coordinates`` を ``[x, y, yaw]`` にする。"""
        return np.array([coords.translation[0], coords.translation[1],
                         matrix2ypr(coords.rotation)[0]])

    def _set_scan_wanted(self, wanted):
        """スキャンを使うあいだ (差し出しの確定〜前進前の向き直し) だけ購読する.

        スキャンは、台車が動く前の基準スキャン、接近〜横並び移動の間の順に
        つなぐ照合 (押し込み前の補正と前進の向きの測定) にしか使わない。
        --remote-perception ではロボットのノードが購読者のいるときだけ
        ``~scan`` (10 Hz、約 0.3 Mbit/s) を送るので、人を待つ間 (IDLE・ARMED) と
        前進前の向き直しの後は購読をやめて回線を空ける。購読を始めてから
        届くまでの間は、基準スキャンを ``REF_SCAN_CAPTURE_TIMEOUT`` まで待つ。
        """
        self._scan_wanted = wanted
        need = (self.args.base_correction == 'scan' and self.ri is not None
                and self._scan_wanted)
        with self._scan_sub_lock:
            if need and self.scan_sub is None:
                self.scan_sub = rospy.Subscriber(
                    self._scan_topic, LaserScan, self._on_scan, queue_size=1)
                log_debug('[scan] {} の購読を始めました ({})。'.format(
                    self._scan_topic, self.state))
            elif not need and self.scan_sub is not None:
                self.scan_sub.unregister()
                self.scan_sub = None
                log_debug('[scan] {} の購読をやめました ({})。'.format(
                    self._scan_topic, self.state))

    def _on_scan(self, msg):
        # 受信時刻は PC の時計で持つ (ロボットとの時計ずれの影響を受けない)。
        with self._lock:
            self._latest_scan = (time.time(), msg)

    def _capture_scan(self):
        """呼び出し以降の /scan を 1 つ待ち、台車座標系の点群 ``(N, 2)`` で
        返す (取れなければ None)。"""
        points, _ = self._capture_scan_msg()
        return points

    def _capture_scan_msg(self, timeout=SCAN_CAPTURE_TIMEOUT):
        """``_capture_scan`` の点群と元のメッセージの組 (取れなければ
        ``(None, None)``)。"""
        after = time.time()
        deadline = after + timeout
        msg = None
        while not rospy.is_shutdown() and time.time() < deadline:
            with self._lock:
                latest = self._latest_scan
            if latest is not None and latest[0] > after:
                msg = latest[1]
                break
            rospy.sleep(0.005)
        if msg is None:
            print('[execute][scan][WARN] {} 秒以内に {} が届きませんでした。'
                  .format(timeout, self._scan_topic))
            return None, None
        points = self._scan_points(msg)
        return points, (None if points is None else msg)

    def _scan_points(self, msg):
        """LaserScan ``msg`` を台車座標系の点群 ``(N, 2)`` にする (TF が引けなければ
        None)。"""
        transform = lookup_camera_to_base(
            self.tf_buffer, BASE_FRAME, msg.header)
        if transform is None:
            return None
        matrix = transform_to_matrix(transform.transform)
        sensor_pose = (matrix[0, 3], matrix[1, 3],
                       math.atan2(matrix[1, 0], matrix[0, 0]))
        return scan_matching.scan_to_points(
            msg.ranges, msg.angle_min, msg.angle_increment, msg.range_min,
            msg.range_max, sensor_pose=sensor_pose, max_range=SCAN_MAX_RANGE)

    @staticmethod
    def _planar_pose(matrix):
        """4x4 の同次変換を ``[x, y, yaw]`` にする。"""
        return np.array([matrix[0, 3], matrix[1, 3],
                         math.atan2(matrix[1, 0], matrix[0, 0])])

    def _start_scan_odometry(self, ref_points, ref_msg, exclude_centers):
        """基準スキャン ``ref_points`` (``ref_msg`` の時刻) から、スキャンを順に
        つなぐ照合を別スレッドで始め、止める Event を返す (odom が引けなければ
        None)。"""
        odom = self._lookup_odom_from_base(ref_msg.header.stamp)
        if odom is None:
            return None
        odometry = scan_matching.ScanOdometry(
            ref_points, ref_msg.header.stamp.to_sec(),
            exclude_centers=exclude_centers,
            exclude_radius=SCAN_HUMAN_EXCLUDE_RADIUS,
            min_inlier_ratio=SCAN_MIN_INLIER_RATIO,
            min_inliers=SCAN_MIN_INLIERS, max_rms=SCAN_MAX_RMS)
        with self._scan_odometry_lock:
            self._scan_odometry = odometry
            self._scan_odometry_start = self._planar_pose(odom)
            self._scan_odometry_updates = 0
            self._scan_odometry_skips = 0
        stop = threading.Event()
        thread = threading.Thread(
            target=self._scan_odometry_loop, args=(odometry, stop, ref_msg),
            daemon=True)
        thread.start()
        return stop

    def _scan_odometry_loop(self, odometry, stop, last_msg):
        """新しい /scan が届くたびに ``odometry`` を進める (``stop`` まで)。"""
        while not stop.is_set() and not rospy.is_shutdown():
            with self._lock:
                latest = self._latest_scan
            if latest is None or latest[1] is last_msg:
                stop.wait(0.01)
                continue
            msg = latest[1]
            last_msg = msg
            try:
                points = self._scan_points(msg)
                # スキャンの時刻は届いた時点で odom の TF より先にある (実機で
                # 1〜22 ms) ので、すぐに引くと毎回外挿で失敗する。届く
                # まで少し待つ。
                odom = self._strict_odom_pose(
                    msg.header.stamp, timeout=SCAN_ODOMETRY_TF_WAIT)
                if points is None or odom is None:
                    with self._scan_odometry_lock:
                        self._scan_odometry_skips += 1
                    continue
                with self._scan_odometry_lock:
                    if self._scan_odometry is not odometry:
                        return
                    odometry.update(points, msg.header.stamp.to_sec(),
                                    scan_matching.relative(
                                        self._scan_odometry_start, odom))
                    self._scan_odometry_updates += 1
            except Exception as exc:  # noqa: BLE001  (照合に失敗しても実行は続ける)
                rospy.logwarn_throttle(
                    5.0, '[scan] スキャンを順につなぐ照合に失敗しました ({})。'
                    .format(exc))
            stop.wait(SCAN_ODOMETRY_PERIOD)

    def _strict_odom_pose(self, stamp, timeout=0.0):
        """時刻 ``stamp`` の odom <- base_link の ``[x, y, yaw]`` (``timeout`` 秒
        待っても引けなければ None。``_lookup_odom_from_base`` と違い最新で代用
        しない)。"""
        try:
            transform = self.tf_buffer.lookup_transform(
                ODOM_FRAME, BASE_FRAME, stamp,
                rospy.Duration(timeout))
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException):
            return None
        return self._planar_pose(transform_to_matrix(transform.transform))

    def _stop_scan_odometry(self, stop):
        if stop is not None:
            stop.set()
        with self._scan_odometry_lock:
            odometry = self._scan_odometry
            self._scan_odometry = None
            updates = self._scan_odometry_updates
            skips = self._scan_odometry_skips
        if odometry is not None:
            log_debug('[execute][scan] スキャンを順につなぐ照合を終了しました '
                      '(処理したスキャン {} 件、TF が引けず飛ばした {} 件、照合の'
                      '品質不足で odom の予測を使った {} 件)。'
                      .format(updates, skips, odometry.n_fallback))

    def _hover_base_error(self, start_odom_coords, final_traj_point, ref_scan,
                          exclude_centers):
        """hover で止まった台車の実際の姿勢を、接近区間の台車の目標
        (``final_traj_point``) から見た ``[x, y, yaw]`` で返す (測れなければ None)。

        押し込み前の補正は許容内 (2.5cm/5deg) で止め、2 回目の移動の後は測り
        直さないので、人体との距離の検証で台車のずれを手の移動と取り違えない
        ように、手を検出し直す直前に測る。順につないだ照合 (止まっている間の
        最新) を優先し、無ければ基準スキャンとの直接照合。
        """
        if start_odom_coords is None or final_traj_point is None:
            return None
        start_odom = self._odom_pose(start_odom_coords)
        plan = np.asarray(final_traj_point, dtype=np.float64)
        actual, source = self._chained_scan_delta(start_odom, min_new=1), \
            'scan_chain'
        if actual is None and ref_scan is not None:
            odom_delta = scan_matching.relative(
                start_odom, self._odom_pose(self.ri.odom))
            actual, source = self._match_scan(
                ref_scan, odom_delta, exclude_centers, 'hover', plan), 'scan'
        if actual is None:
            self._log_debug(dict(event='hover_base_error', ok=False))
            return None
        error = scan_matching.relative(plan, actual)
        self._log_debug(dict(event='hover_base_error', ok=True, source=source,
                             error=[float(v) for v in error]))
        log_debug('[execute][refine] 手を検出し直す前の台車の目標からのずれ '
                  '({:+.3f}m, {:+.3f}m, {:+.1f}deg) [{}]'.format(
                      error[0], error[1], math.degrees(error[2]), source))
        return error

    def _chained_scan_delta(self, start_odom, min_new=2):
        """スキャンを順につないだ照合で求めた今の台車の姿勢を、``start_odom``
        (odom の姿勢) を原点とする系で返す (照合が無い・新しいスキャンが
        0.3 秒以内に処理されなければ None)。呼び出し後に処理した
        ``min_new`` 個目のスキャンを使う (止まった後の姿勢を取るため)。"""
        wait = 0.3
        with self._scan_odometry_lock:
            if self._scan_odometry is None:
                return None
            count = self._scan_odometry_updates
            skips = self._scan_odometry_skips
        deadline = time.time() + wait
        while time.time() < deadline and not rospy.is_shutdown():
            with self._scan_odometry_lock:
                odometry = self._scan_odometry
                if odometry is None:
                    return None
                if self._scan_odometry_updates >= count + min_new:
                    _, pose, ok, _ = odometry.latest()
                    origin = self._scan_odometry_start
                    break
            rospy.sleep(0.01)
        else:
            with self._scan_odometry_lock:
                new = self._scan_odometry_updates - count
                new_skips = self._scan_odometry_skips - skips
            log_debug('[execute][scan] 順につないだ照合が {:.1f} 秒以内に {} 件'
                      '進まなかった (進んだ {} 件、TF が引けず飛ばした {} 件)。'
                      .format(wait, min_new, new, new_skips))
            return None
        if not ok:
            log_debug('[execute][scan] 順につないだ照合の最新のスキャンは品質不足 '
                      '(odom の予測で埋めた)。')
            return None
        # 照合の原点 (基準スキャンの時刻の odom) と start_odom の差を odom で埋める
        # (どちらも台車が止まっている間なので差はほぼ 0)。
        return scan_matching.compose(
            scan_matching.relative(start_odom, origin), pose)

    def _match_scan(self, ref_scan, odom_delta, exclude_centers, attempt,
                    plan):
        """今のスキャンを ``ref_scan`` と照合し、区間先頭から実際に動いた量
        ``[x, y, yaw]`` を返す (照合の品質が悪ければ None)。"""
        cur_scan = self._capture_scan()
        if cur_scan is None:
            return None
        t0 = time.time()
        match = scan_matching.icp_2d(
            ref_scan, cur_scan, odom_delta, exclude_centers=exclude_centers,
            exclude_radius=SCAN_HUMAN_EXCLUDE_RADIUS)
        match_time = time.time() - t0
        scan_delta = np.asarray(match['pose'])
        ok = (match['inlier_ratio'] >= SCAN_MIN_INLIER_RATIO
              and match['n_inliers'] >= SCAN_MIN_INLIERS
              and match['rms'] <= SCAN_MAX_RMS)
        slip = scan_matching.relative(odom_delta, scan_delta)
        self._log_debug(dict(
            event='scan_correction', attempt=attempt, ok=bool(ok),
            plan=[float(v) for v in plan],
            odom_delta=[float(v) for v in odom_delta],
            scan_delta=[float(v) for v in scan_delta],
            slip=[float(v) for v in slip],
            rms=match['rms'], inlier_ratio=match['inlier_ratio'],
            n_inliers=match['n_inliers'], iterations=match['iterations'],
            n_points=[len(ref_scan), len(cur_scan)], match_time=match_time))
        log_debug('[execute][scan] attempt={} スキャン照合{}: 実際の移動 '
              '({:+.3f}m, {:+.3f}m, {:+.1f}deg) / odom ({:+.3f}m, {:+.3f}m, '
              '{:+.1f}deg) -> スリップ ({:+.3f}m, {:+.3f}m, {:+.1f}deg) '
              '[rms={:.1f}mm, 対応率={:.2f}, {:.3f}s]'.format(
                  attempt, '' if ok else ' (品質不足のため odom を使用)',
                  scan_delta[0], scan_delta[1], math.degrees(scan_delta[2]),
                  odom_delta[0], odom_delta[1], math.degrees(odom_delta[2]),
                  slip[0], slip[1], math.degrees(slip[2]),
                  match['rms'] * 1e3, match['inlier_ratio'], match_time))
        return scan_delta if ok else None

    def _waypoint_angle_vector(self, waypoint, joint_names):
        """``waypoint`` の関節角を ``self.real_robot`` の angle_vector の形で
        (``_execute_waypoint_segment`` と同じ。real_robot の姿勢は書き換わる)。"""
        name_to_angle = dict(zip(joint_names, waypoint['joint_angle_vector']))
        for joint in self.real_robot.joint_list:
            if joint.name in name_to_angle:
                joint.joint_angle(name_to_angle[joint.name])
        return self.real_robot.angle_vector().copy()

    def _plan_no_stop(self, display_waypoints, reach_boundary, joint_names,
                      result):
        """止まらない押し込みの準備: 手前の hover を解き、人体との距離を確かめ、
        台車と腕に送る waypoint 列を作る (できなければ None で hover で止まる
        流れ)。"""
        hover_wp = display_waypoints[reach_boundary - 1]
        offered_hand = result['offered_hand']

        def margin_fn(waypoint, hand_shift):
            return self._hover_clearance_margin(
                waypoint, joint_names, offered_hand, hand_shift=hand_shift)

        approach, info = nsp.retime_approach_arm(
            self.robot, joint_names, display_waypoints[:reach_boundary],
            result, margin_fn=margin_fn)
        if approach is None:
            print('[execute][no-stop] 接近の終わりの腕を割り振り直すと人に近づき'
                  'すぎる ({}) ため、hover で止まる流れで実行します。'.format(
                      info))
            self._log_debug(dict(event='no_stop_plan', ok=False, **info))
            return None
        press_wps = display_waypoints[reach_boundary - 1:]
        base_wps, arm_wps = nsp.no_stop_waypoints(approach, press_wps)
        self._log_debug(dict(event='no_stop_plan', ok=True, **info))
        return dict(hover_wp=hover_wp, pre_hover=approach[-1],
                    press_wps=press_wps, base_wps=base_wps, arm_wps=arm_wps)

    def _send_no_stop_approach(self, no_stop, joint_names, on_sent=None,
                               splice=None):
        """腕に [接近 (末尾が手前の hover), hover, 計画の押し込み] を 1 本で、
        台車に接近を送り、台車のゴールが終わるまで待つ (腕は待たない)。

        ``no_stop`` に ``arm_avs``・``arm_times``・``n_base``・``dwell``・
        ``send_ros_time`` (ゴールの開始の ROS 時刻)・``t_hover``/``t_hover_ros``
        (腕が hover を通る壁時計・ROS 時刻) を足す。
        Returns: ``(start_odom_coords, final_traj_point)``。
        """
        base_wps, arm_wps = no_stop['base_wps'], no_stop['arm_wps']
        n_base = len(base_wps)
        arm_avs = [self._waypoint_angle_vector(wp, joint_names)
                   for wp in arm_wps]
        base_points = execution_timing.base_trajectory_points(base_wps)
        dwell, = self._limited_time_list(
            [arm_avs[n_base]], None, [nsp.HOVER_DWELL],
            start_av=arm_avs[n_base - 1])
        press_base = execution_timing.base_trajectory_points(
            no_stop['press_wps'])
        press_times = self._limited_time_list(
            arm_avs[n_base + 1:], press_base[1:],
            [MIN_SEGMENT_TIME] * (len(arm_avs) - n_base - 1),
            start_av=arm_avs[n_base])
        start_av = self.ri.angle_vector().copy()
        send_ros_time = rospy.Time.now()
        send_time = time.time()
        if splice is not None:
            # 送らない区間は記録の上で長さ SPLICE_BOOKKEEPING_TIME の区間と
            # して残る (添字を変えない)。
            start_odom_coords, base_times = self._splice_send(
                splice, base_wps, arm_avs[:n_base], MIN_SEGMENT_TIME,
                arm_tail_avs=arm_avs[n_base:],
                arm_tail_times=[dwell] + list(press_times))
            arm_times = list(base_times) + [dwell] + list(press_times)
        else:
            base_times = self._limited_time_list(
                arm_avs[:n_base], base_points, [MIN_SEGMENT_TIME] * n_base)
            arm_times = list(base_times) + [dwell] + list(press_times)
            self._segment_time_list = list(base_times)
            self.ri.angle_vector_sequence(arm_avs, arm_times)
            start_odom_coords = self.ri.odom
            plan = dict(points=np.asarray(base_points, dtype=np.float64),
                        times=[float(t) for t in base_times],
                        start_odom=start_odom_coords, sent_time=None)
            self._segment_base_plan = plan
            self._send_base_trajectory(base_points, base_times, wait=False)
            plan['sent_time'] = time.time()
        t_rel = float(sum(base_times)) + dwell
        no_stop.update(
            arm_avs=arm_avs, arm_times=arm_times, start_av=start_av,
            n_base=n_base, dwell=dwell, send_ros_time=send_ros_time,
            t_hover=send_time + t_rel,
            t_hover_ros=send_ros_time + rospy.Duration(t_rel),
            press_times=list(press_times))
        log_debug('[debug][segment] 止まらない押し込み: 台車 {} 点 {:.2f}s、'
                  '腕は台車の到着から {:.2f}s で hover、続けて押し込み {:.2f}s'
                  .format(n_base, sum(base_times), dwell, sum(press_times)))
        if on_sent is not None:
            on_sent()
        self.ri.move_base_trajectory_action.wait_for_result()
        state = self.ri.move_base_trajectory_action.get_state()
        log_debug('[debug][segment] 接近の台車のゴール終了 ({})、腕が hover を'
                  '通るまで {:.2f}s'.format(GOAL_STATUS_NAMES.get(state, state),
                                          no_stop['t_hover'] - time.time()))
        return start_odom_coords, base_points[-1]

    def _send_arm_splice(self, start_ros_time, avs, velocities, times,
                         skip_head=False):
        """腕のゴールを差し替える: ``start_ros_time`` までは今のゴールを続け、
        そこからの点 ``avs`` (real_robot の angle_vector の形) を、点の速度
        ``velocities`` と区間の時間 ``times`` (最初は差し替えの時刻から) で
        送る。コントローラが差し替えの時刻の古い軌道の状態から最初の点までを
        つなぐ。``skip_head`` なら首のコントローラには送らない。"""
        joint_list = self.real_robot.joint_list
        ri = self.ri
        cumulative = np.cumsum(times)
        for action, param in zip(ri.controller_table[ri.controller_type],
                                 ri.controller_param_table[ri.controller_type]):
            if skip_head and self._action_name(action).lstrip('/').startswith(
                    'head_controller'):
                continue
            names = param['joint_names']
            indices = [joint_list.index(getattr(self.real_robot, name))
                       for name in names]
            goal = control_msgs.msg.FollowJointTrajectoryGoal()
            goal.trajectory.header.stamp = start_ros_time
            goal.trajectory.joint_names = list(names)
            for av, vel, t in zip(avs, velocities, cumulative):
                goal.trajectory.points.append(
                    trajectory_msgs.msg.JointTrajectoryPoint(
                        positions=[float(av[i]) for i in indices],
                        velocities=[float(vel[i]) for i in indices],
                        time_from_start=rospy.Duration(float(t))))
            action.send_goal(goal)

    def _extend_slow_hover(self, min_remaining):
        """台車を止まって直す間にゆっくり hover へ向かっている腕が、今から
        ``min_remaining`` 秒より前に hover に着くなら、着く時刻をそこまで遅らせる
        (もう着いていれば何もしない)。"""
        slow = getattr(self, '_slow_hover', None)
        if slow is None:
            return
        t_s = time.time() + nsp.SPLICE_LEAD - slow['send_time']
        remaining = slow['t_arrive'] - t_s
        if remaining >= min_remaining:
            return
        if remaining <= SLOW_HOVER_MIN_LEFT:
            log_debug('[execute][slow-hover] 台車の補正が終わる前に腕が hover に'
                      '着きました ({:.2f}s 前)。'.format(-remaining))
            return
        reference = nsp.excursion(
            slow['track'], t_s, slow['track'].end + 0.1,
            slow['track'].state(t_s)[0], slow['hover_av'])
        approach = nsp.slow_approach(slow['track'], t_s, slow['hover_av'],
                                     min_remaining, slow['max_vel'],
                                     reference=reference)
        if approach is None:
            log_debug('[execute][slow-hover] 腕が hover に着くのを行き過ぎずに'
                      '遅らせる経路が作れないため、遅らせません。')
            return
        angles, vels, all_times = approach
        self._send_arm_splice(slow['send_ros_time'] + rospy.Duration(t_s),
                              angles, vels, all_times, skip_head=True)
        slow.update(track=slow['track'].spliced(t_s, angles, vels, all_times),
                    t_arrive=float(t_s + sum(all_times)),
                    extended=slow['extended'] + 1)
        log_debug('[execute][slow-hover] 腕が hover に着くのを {:.2f}s 遅らせ'
                  'ました (残り {:.2f}s -> {:.2f}s)。'.format(
                      float(t_s + sum(all_times)) - t_s - remaining,
                      remaining, float(sum(all_times))))

    def _splice_press_after_slow_hover(self, press_waypoints, joint_names):
        """台車を止まって直す間にゆっくり hover へ向かっている腕のゴールを、
        hover に着く時刻から押し込み ``press_waypoints`` (先頭が hover) へ続ける
        ゴールに差し替え、台車の押し込みもその時刻から送って終わりまで待つ。
        腕がもう hover に着いていれば何もせず False (通常どおり送る)。"""
        slow = getattr(self, '_slow_hover', None)
        self._slow_hover = None
        if slow is None or len(press_waypoints) < 2:
            return False
        send_time = slow['send_time']
        t_s = time.time() + nsp.SPLICE_LEAD - send_time
        record = dict(event='slow_hover_press',
                      since_hold=float(time.time() - slow['start']),
                      extended=slow['extended'])
        if slow['t_arrive'] - t_s <= SLOW_HOVER_MIN_LEFT:
            record.update(spliced=False,
                          stopped=float(t_s - slow['t_arrive']))
            self._log_debug(record)
            print('[execute][slow-hover] 腕は {:.2f}s 前に hover に着いていた'
                  'ため、hover から押し込みます。'.format(
                      max(0.0, t_s - slow['t_arrive'])))
            return False
        avs = [self._waypoint_angle_vector(wp, joint_names)
               for wp in press_waypoints]
        base_points = execution_timing.base_trajectory_points(press_waypoints)
        press_times = self._limited_time_list(
            avs[1:], base_points[1:], [MIN_SEGMENT_TIME] * (len(avs) - 1),
            start_av=avs[0])
        plan = nsp.slow_hover_press_splice(
            slow['track'], t_s, slow['t_arrive'], avs, press_times,
            slow['max_vel'], catchup=SLOW_HOVER_CATCHUP)
        angles, vels, all_times, ratio, via_hover = plan
        self._send_arm_splice(slow['send_ros_time'] + rospy.Duration(t_s),
                              angles, vels, all_times)
        if via_hover:
            press_start = send_time + t_s + all_times[0]
            base_points = base_points[1:]
            base_times = list(all_times[1:])
        else:
            # hover を飛ばして押し込みの次の点へ直接つないだ: 台車は今から。
            press_start = send_time + t_s
            base_points = base_points[1:]
            base_times = list(all_times)
        record.update(spliced=True, via_hover=via_hover,
                      hover_in=float(press_start - time.time()),
                      bridge_ratio=float(ratio))
        self._log_debug(record)
        print('[execute][slow-hover] 腕を止めずに、{:.2f}s 後から押し込みへ'
              '続けます ({}、止まって直すと決めてから {:.2f}s)。'.format(
                  press_start - time.time(),
                  'hover を通る' if via_hover
                  else 'hover を通らず押し込みの次の点へ直接つなぐ',
                  record['since_hold']))
        wait = press_start - time.time()
        if wait > 0:
            rospy.sleep(wait)
        self._send_base_trajectory(base_points, base_times, wait=False)
        self._wait_body_interpolation()
        self._log_controller_states()
        self.ri.move_base_trajectory_action.wait_for_result()
        return True

    def _run_no_stop_press(self, no_stop, start_odom_coords, final_traj_point,
                           ref_scan, exclude_centers, palm_anchor,
                           joint_names, result, hand_followed,
                           resolve_motion=None):
        """台車が着いた後、腕が hover を通るまでに手を検出し直して押し込みを
        解き直し、腕のゴールを hover を通る時刻で差し替え、台車の押し込み
        (ずれの補正を含む) をその時刻から送って押し込みの終わりまで待つ。
        解き直した押し込みを使うときは、``resolve_motion`` の横並び移動の
        解き直し (``_start_transition_resolve``) も始める。

        Returns: 実行した押し込みの waypoint 列 (先頭が hover)。残差が大きく
        織り込めないときは腕を hover で止めて None (止まって直す通常の流れで
        続ける)。
        """
        robot_arm = result['robot_arm']
        hover_wp = no_stop['hover_wp']
        deadline = no_stop['t_hover'] - nsp.SPLICE_LEAD
        # IK に残す時間 (解き直しは 0.02〜0.7 秒かかる)。
        frame_timeout = max(0.2, min(PRESS_IN_REFINE_TIMEOUT,
                                     deadline - time.time() - 0.6))
        fold = self._prepare_folded_press(
            start_odom_coords, final_traj_point, ref_scan, exclude_centers,
            palm_anchor, hover_wp, joint_names, robot_arm, wait_head=False,
            wait_arm=False, frame_timeout=frame_timeout)
        n_base = no_stop['n_base']
        hover_av = no_stop['arm_avs'][n_base]
        max_vel = execution_timing.joint_max_velocities(
            self.real_robot.joint_list, {
                name for param in self.ri.controller_param_table[
                    self.ri.controller_type]
                for name in param['joint_names']})
        # 送った腕の軌道 (時刻は送信からの秒数)。
        points = [no_stop['start_av']] + list(no_stop['arm_avs'])
        old_track = nsp.HermiteTrack(
            points, nsp.point_velocities(points, no_stop['arm_times']),
            no_stop['arm_times'])
        send_time = no_stop['t_hover'] - (
            float(sum(no_stop['arm_times'][:n_base])) + no_stop['dwell'])

        names = [joint.name for joint in self.real_robot.joint_list]

        def splice(press_wps, now_wp, target):
            """今から SPLICE_LEAD 後に押し込み ``press_wps`` (先頭が hover) へ
            差し替える。今の手先より後ろの点 (hover など) は飛ばす
            (``nsp.press_entry``)。Returns: ``(台車の押し込みを始める壁時計の
            時刻, 台車の点列, 区間の時間, 上限比, 入る点)``、間に合わなければ
            None。

            計算の後に開始時刻までの余裕が ``nsp.SPLICE_MIN_MARGIN`` を切ったら、
            かかった時間だけ開始時刻を遅らせて計算し直す。"""
            t_hover = no_stop['t_hover'] - send_time
            lead = nsp.SPLICE_LEAD
            for attempt in range(nsp.SPLICE_ATTEMPTS):
                compute_start = time.time()
                t_s = compute_start + lead - send_time
                if t_s > t_hover - 0.05:
                    return None
                plan = plan_splice(press_wps, now_wp, target, t_s, t_hover)
                margin = send_time + t_s - time.time()
                if margin >= nsp.SPLICE_MIN_MARGIN:
                    break
                lead = time.time() - compute_start + nsp.SPLICE_LEAD
            angles, vels, all_times, ratio, entry, base_points = plan
            self._send_arm_splice(
                no_stop['send_ros_time'] + rospy.Duration(t_s), angles, vels,
                all_times)
            splice_info.update(attempts=attempt + 1, margin=float(margin),
                               lead=float(lead),
                               sent_margin=float(send_time + t_s
                                                 - time.time()))
            return send_time + t_s, base_points, list(all_times), ratio, entry

        def plan_splice(press_wps, now_wp, target, t_s, t_hover):
            q_s, _ = old_track.state(t_s)
            by_name = dict(zip(names, q_s))
            current_wp = dict(now_wp, joint_angle_vector=[
                float(by_name.get(name, angle)) for name, angle in zip(
                    joint_names, now_wp['joint_angle_vector'])])
            current_hand = nsp.hand_position(self.robot, joint_names,
                                             current_wp, robot_arm)
            keep = nsp.monotone_press(self.robot, joint_names, robot_arm,
                                      press_wps, current_hand, target)
            entry = keep[0]
            # 押し込む向きに単調に進む点 (今の手先より後ろの hover や、後ろへ
            # 戻る点は飛ばす) へ、腕と台車 (ずれの補正を含む) を差し替えの時刻
            # から一緒に動かす。台車の補正を hover の後にまとめて行うと、ずれた
            # 台車のまま hover へ伸びた手先が補正で戻される。
            entry_wps = [press_wps[k] for k in keep]
            base_points = execution_timing.base_trajectory_points(
                [now_wp] + entry_wps)[1:]
            avs = [self._waypoint_angle_vector(wp, joint_names)
                   for wp in entry_wps]
            times = self._limited_time_list(
                avs, base_points, [MIN_SEGMENT_TIME] * len(avs),
                start_av=q_s)
            if entry == 0:
                # hover には予定の時刻に着く (早めない)。
                times[0] = max(times[0], t_hover - t_s)
            angles, vels, all_times, ratio = nsp.splice_at_entry(
                old_track, t_s, avs, times, max_vel)
            return angles, vels, all_times, ratio, entry, base_points

        splice_info = {}

        if not fold['ok']:
            # 織り込めない大きなずれ: 台車を止まって直す (通常の流れ)。腕は
            # 止めずに SLOW_HOVER_TIME 秒かけてゆっくり hover へ向かわせ、
            # 押し込みへ続ける (_splice_press_after_slow_hover)。そうする経路が
            # 作れなければ hover で止める。
            t_s = time.time() + nsp.SPLICE_LEAD - send_time
            t_arrive = no_stop['t_hover'] - send_time
            angles, vels, all_times, _ = nsp.splice_in_dwell(
                old_track, t_s, t_arrive, hover_av, [], [], max_vel)
            vels = np.zeros_like(np.asarray(vels))
            slow = None
            if t_s + SLOW_HOVER_TIME > t_arrive:
                # hover で止める動きより行き過ぎ・後戻りが大きくならないこと。
                hold_track = old_track.spliced(t_s, angles, vels, all_times)
                reference = nsp.excursion(
                    hold_track, t_s, hold_track.end + 0.1,
                    old_track.state(t_s)[0], hover_av)
                slow = nsp.slow_approach(old_track, t_s, hover_av,
                                         SLOW_HOVER_TIME, max_vel,
                                         reference=reference)
                if slow is None:
                    log_debug('[execute][slow-hover] 腕を行き過ぎずにゆっくり '
                              'hover へ向かわせる経路が作れないため、hover で'
                              '止めます。')
            if slow is not None:
                angles, vels, all_times = slow
            self._send_arm_splice(
                no_stop['send_ros_time'] + rospy.Duration(t_s), angles, vels,
                all_times, skip_head=slow is not None)
            if slow is not None:
                # ゆっくりにするのは腕・腰・脚だけ。首はふだんの速さで hover の
                # 向きへ (首の到着を待ってから手を検出し直すので、首までゆっくり
                # にすると検出が遅れ、その間に腕が hover に着いてしまう)。
                self._send_head_to_waypoint(hover_wp, joint_names)
                self._slow_hover = dict(
                    track=old_track.spliced(t_s, angles, vels, all_times),
                    send_time=send_time,
                    send_ros_time=no_stop['send_ros_time'],
                    t_arrive=float(t_s + sum(all_times)), max_vel=max_vel,
                    hover_av=hover_av, start=time.time(), extended=0)
            self._log_debug(dict(
                event='no_stop_press',
                spliced='slow' if slow is not None else 'hold',
                residual=[float(v) for v in fold['residual']],
                hover_in=float(t_s + sum(all_times) + send_time
                               - time.time())))
            return None

        refined = None
        if time.time() < deadline:
            refined = self._refine_press_in(hover_wp, joint_names, result,
                                            fold=fold)
        in_time = time.time() < deadline
        use_refined = refined is not None and in_time
        press_wps = (([hover_wp] + refined) if use_refined
                     else no_stop['press_wps'])
        if hand_followed:
            press_wps = self._hold_neck(press_wps, joint_names)
        now_wp = execution_timing.prepend_base_move(
            press_wps, fold['base_move'])[0]
        target = (fold.get('target_position') if use_refined
                  else result['post_process']['target_position'])
        decided_at = time.time()
        spliced = None
        if use_refined or hand_followed:
            spliced = splice(press_wps, now_wp, target)
        if spliced is not None:
            press_start, base_points, times, ratio, entry = spliced
        else:
            base_points = execution_timing.base_trajectory_points(
                [now_wp] + list(press_wps[1:]))[1:]
            press_start, times, ratio, entry = (
                no_stop['t_hover'], no_stop['press_times'], None, 0)
        # 腕が hover を通る時刻の予定からの遅れ (差し替えたときは、差し替えの
        # 時刻から hover までの区間の後)。
        hover_delay = float(
            (press_start + (times[0] if spliced is not None else 0.0))
            - no_stop['t_hover']) if entry == 0 else None
        # 台車の押し込み (ずれの補正を含む) を、腕が hover を通る時刻 (hover を
        # 飛ばすときは差し替えの時刻) から。
        wait = press_start - time.time()
        if wait > 0:
            rospy.sleep(wait)
        self._set_hand_tracking(False)
        self._set_activity(STAGE_PRESS_IN)
        self._send_base_trajectory(base_points, list(times), wait=False)
        if (resolve_motion is not None
                and self._should_resolve(resolve_motion, use_refined)):
            self._start_transition_resolve(resolve_motion, press_wps[-1],
                                           joint_names)
        record = dict(
            event='no_stop_press', spliced=spliced is not None, entry=entry,
            refined=refined is not None, in_time=in_time,
            hover_delay=hover_delay,
            bridge_ratio=ratio, splice=splice_info or None,
            base_move=[float(v) for v in fold['base_move']],
            residual=[float(v) for v in fold['residual']],
            decision_before_hover=float(no_stop['t_hover'] - decided_at),
            base_stop_to_decision=float(decided_at - fold['start_time']),
            ik_time=fold.get('ik_time'))
        self._log_debug(record)
        print('[execute][no-stop] 押し込み{} (台車の補正 {:+.3f}m, {:+.3f}m, '
              '{:+.1f}deg、{})。'.format(
                  'を差し替えました' if use_refined and spliced is not None
                  else 'は計画どおり' + ('' if in_time else ' (間に合わず)'),
                  fold['base_move'][0], fold['base_move'][1],
                  math.degrees(fold['base_move'][2]),
                  'hover の遅れ {:.2f}s'.format(hover_delay) if entry == 0
                  else '手先が hover より前にいたので押し込みの {} 点目へ直接'
                       '入った'.format(entry)))
        self._wait_body_interpolation()
        self._log_controller_states()
        self.ri.move_base_trajectory_action.wait_for_result()
        self._press_motion_end = time.time()
        self._wait_joint_settle('押し込み終了', press_wps[-1], joint_names,
                                robot_arm)
        return press_wps

    def _prepare_folded_press(self, start_odom_coords, final_traj_point,
                              ref_scan, exclude_centers, palm_anchor,
                              hover_wp, joint_names, robot_arm, wait_head,
                              wait_arm=True,
                              frame_timeout=PRESS_IN_REFINE_TIMEOUT):
        """押し込みに台車の補正を織り込む流れの、hover 到着後の準備。

        手の検出 (``PRESS_IN_REFINE_FRAMES`` 枚) を裏で始め、その間に odom の
        停止・補正の目標までの残差の計測 (台車は動かさない)・腕と首の到着を
        待つ。残差が許容内なら移動 0、``PRESS_IN_FOLD_MAX_*`` 以内ならその
        残差を押し込み区間で動かす量 (``base_move``) にする。

        Returns: ``dict(ok, base_move, residual, hand_frames, base_error,
        start_time)``。``ok`` が False (残差が大きすぎる) なら止まって直す
        (通常の流れ)。
        """
        start_time = time.time()
        self._set_activity(STAGE_PRESS_REFINE)
        self._end_hand_follow()
        frames = {}

        def collect():
            frames['frames'] = self._collect_hand_frames(
                PRESS_IN_REFINE_FRAMES, frame_timeout)

        collector = threading.Thread(target=collect, name='press-in-frames')
        collector.daemon = True
        collector.start()

        start_odom = self._odom_pose(start_odom_coords)
        plan = np.asarray(final_traj_point, dtype=np.float64)
        settle_time, drift = self._wait_odom_settle()
        log_debug('[execute][correct] 接近区間の終了後に odom が止まるまで {:.2f}s '
                  '(その間の移動 {:.1f}mm/{:.2f}deg)'.format(
                      settle_time, drift[0] * 1e3, math.degrees(drift[1])))
        residual = self._measure_base_residual(
            start_odom, plan, ref_scan, exclude_centers, palm_anchor, 0)
        if wait_arm:
            self._wait_joint_settle('hover', hover_wp, joint_names, robot_arm)
        if wait_head:
            self.ri.wait_interpolation(controller_type='head_controller')
        collector.join()

        error = residual['error']
        distance = math.hypot(error[0], error[1])
        base_move, ok = nsp.fold_move(error)
        within = not np.any(base_move)
        # 寄せる量の人体距離の検証に使う、補正後の台車の hover 目標からのずれ。
        base_error = scan_matching.relative(plan, residual['target'])
        record = dict(event='press_in_fold_prepare', ok=ok, within=within,
                      residual=[float(v) for v in error],
                      source=residual['source'],
                      n_frames=len(frames.get('frames') or []),
                      time=time.time() - start_time)
        self._log_debug(record)
        if not ok:
            print('[execute][correct] 台車の残差 {:.3f}m / {:.1f}deg が押し込みに'
                  '織り込める上限 ({:.2f}m / {:.0f}deg) を超えたため、止まって'
                  '補正します。'.format(
                      distance, math.degrees(abs(error[2])),
                      PRESS_IN_FOLD_MAX_POSITION,
                      math.degrees(PRESS_IN_FOLD_MAX_ANGLE)))
        elif not within:
            print('[execute][correct] 台車の残差 ({:+.3f}m, {:+.3f}m, {:+.1f}deg)'
                  ' は押し込みの前に止まらずに直します。'.format(
                      error[0], error[1], math.degrees(error[2])))
        return dict(ok=ok, base_move=base_move, residual=error,
                    hand_frames=frames.get('frames'), base_error=base_error,
                    start_time=start_time)

    @staticmethod
    def _fold_base_move(press_waypoints, base_move):
        return execution_timing.prepend_base_move(press_waypoints, base_move)

    def _measure_base_residual(self, start_odom, plan, ref_scan,
                               exclude_centers, palm_anchor, attempt,
                               angle_tolerance=BASE_CORRECTION_ANGLE_TOLERANCE):
        """台車を動かさずに、押し込み前の補正の目標までの残差を測る。

        ``start_odom`` は区間先頭の odom の姿勢、``plan`` は接近区間の台車の
        目標 (区間先頭基準 ``[dx, dy, dyaw]``)。実際の姿勢は順につないだ照合
        (途中を続けて odom で埋めていて ``ref_scan`` との照合が通ればそちら)、無ければ
        ``ref_scan`` との照合、どちらも無ければ odom。目標は
        ``plan`` (向きは許容内なら今の向き)、``palm_anchor`` があればその掌を
        計画どおりに見る位置。

        Returns: ``dict(actual, target, error, source, yaw_error)``。``error`` は
        今の台車の系の ``[dx, dy, dyaw]`` (この量だけ動けば目標に着く)。
        """
        odom_delta = scan_matching.relative(
            start_odom, self._odom_pose(self.ri.odom))
        actual, source = odom_delta, 'odom'
        # 順につないだ照合を優先する。基準スキャンと一度に合わせる照合は、
        # 大きく動いた後に人が多いと、odom のずれから間違った位置へ収束した
        # まま品質の判定を通ることがある。
        # ただし順につないだ照合が途中のスキャンを続けて odom の予測で埋めて
        # いれば (速く回っている間に照合が落ちたなど)、その間の odom のずれ
        # (回転中は実機より先行する) が残っているので、一度に合わせる照合が
        # 通ればそちらを使う。1 件だけ埋めた程度ではずれはほぼ残らず、人だかりで
        # 外れた一度の照合を選ぶほうが悪い (閉ループの合成で確認)。
        chained = self._chained_scan_delta(start_odom)
        with self._scan_odometry_lock:
            odometry = self._scan_odometry
            n_fallback = 0 if odometry is None else odometry.n_fallback
            fallback_run = (0 if odometry is None
                            else odometry.max_fallback_run)
        scan_delta = None
        if ref_scan is not None:
            scan_delta = self._match_scan(
                ref_scan, odom_delta, exclude_centers, attempt, plan)
        if (chained is not None and scan_delta is not None
                and fallback_run >= SCAN_CHAIN_MAX_FALLBACK_RUN):
            gap = scan_matching.relative(chained, scan_delta)
            self._log_debug(dict(
                event='scan_correction_chain_skipped', attempt=attempt,
                n_fallback=int(n_fallback), fallback_run=int(fallback_run),
                direct_gap=[float(v) for v in gap]))
            log_debug('[execute][scan] attempt={} 順につないだ照合は odom で'
                      '埋めたスキャンが最大 {} 件続いた (計 {} 件) ので、一度の'
                      '照合を使用 (差 ({:+.3f}m, {:+.3f}m, {:+.1f}deg))'.format(
                          attempt, fallback_run, n_fallback, gap[0], gap[1],
                          math.degrees(gap[2])))
            chained = None
        if chained is not None:
            actual, source = chained, 'scan_chain'
            slip = scan_matching.relative(odom_delta, chained)
            gap = (None if scan_delta is None
                   else scan_matching.relative(chained, scan_delta))
            disagree = gap is not None and (
                math.hypot(gap[0], gap[1]) > SCAN_CHAIN_DISAGREE_DISTANCE
                or abs(gap[2]) > SCAN_CHAIN_DISAGREE_ANGLE)
            self._log_debug(dict(
                event='scan_correction', attempt=attempt,
                ok=True, chained=True,
                plan=[float(v) for v in plan],
                odom_delta=[float(v) for v in odom_delta],
                scan_delta=[float(v) for v in chained],
                slip=[float(v) for v in slip],
                direct_gap=(None if gap is None
                            else [float(v) for v in gap]),
                disagree=bool(disagree)))
            log_debug('[execute][scan] attempt={} 順につないだ照合を使用: '
                      '実際の移動 ({:+.3f}m, {:+.3f}m, {:+.1f}deg) -> '
                      'スリップ ({:+.3f}m, {:+.3f}m, {:+.1f}deg){}'.format(
                          attempt, chained[0], chained[1],
                          math.degrees(chained[2]), slip[0], slip[1],
                          math.degrees(slip[2]),
                          '' if gap is None else
                          ' / 一度の照合との差 ({:+.3f}m, {:+.3f}m, '
                          '{:+.1f}deg){}'.format(
                              gap[0], gap[1], math.degrees(gap[2]),
                              ' (食い違い)' if disagree else '')))
        elif scan_delta is not None:
            actual, source = scan_delta, 'scan'
        # 向きは許容を超えたときだけ直す (yaw の補正はキックで打ち消される)。
        yaw_error = scan_matching.wrap_angle(plan[2] - actual[2])
        target = np.asarray(plan, dtype=np.float64).copy()
        if abs(yaw_error) <= angle_tolerance:
            target[2] = actual[2]
        if palm_anchor is not None:
            target[:2] = in_motion_correction.palm_anchored_position(
                palm_anchor[0], palm_anchor[1], target[2])
        error = scan_matching.relative(actual, target)
        log_debug('[execute][correct] attempt={} ({}基準{}) 目標までの残差 '
                  '{:+.3f}m {:+.3f}m {:+.1f}deg (計画の向きとの差 {:+.1f}deg)'
                  .format(attempt, source,
                          '、掌に合わせる' if palm_anchor is not None else '',
                          error[0], error[1], math.degrees(error[2]),
                          math.degrees(yaw_error)))
        return dict(actual=np.asarray(actual, dtype=np.float64),
                    target=target, error=np.asarray(error, dtype=np.float64),
                    source=source, yaw_error=yaw_error)

    def _correct_base_residual(
            self, start_odom_coords, final_traj_point, ref_scan=None,
            exclude_centers=None, palm_anchor=None):
        """押し込み前に台車の hover 目標からの位置ずれを検出し、収束するまで
        相対移動で補正する。

        引数は ``_execute_waypoint_segment`` の戻り値。実際の移動量は ``ref_scan``
        があればスキャン照合 (``exclude_centers`` 近傍の人の点は除く)、無ければ
        odom (スリップは検出できない) で求める。

        ``palm_anchor`` (区間先頭を原点とする系の掌の xy, hover の台車から見た
        掌の xy) があれば、位置の目標は掌を計画どおりに見る位置にする
        (終盤に掌に合わせてずらした位置も戻さない)。
        """
        if start_odom_coords is None or final_traj_point is None:
            return
        max_attempts = BASE_CORRECTION_MAX_ATTEMPTS
        position_tolerance = BASE_CORRECTION_POSITION_TOLERANCE
        angle_tolerance = BASE_CORRECTION_ANGLE_TOLERANCE
        plan = np.asarray(final_traj_point, dtype=np.float64)
        start_odom = self._odom_pose(start_odom_coords)

        settle_time, drift = self._wait_odom_settle()
        log_debug('[execute][correct] 接近区間の終了後に odom が止まるまで {:.2f}s '
              '(その間の移動 {:.1f}mm/{:.2f}deg)'.format(
                  settle_time, drift[0] * 1e3, math.degrees(drift[1])))
        err_norm = 0.0
        err_yaw = 0.0
        for attempt in range(max_attempts):
            residual = self._measure_base_residual(
                start_odom, plan, ref_scan, exclude_centers, palm_anchor,
                attempt, angle_tolerance)
            err_x, err_y, err_yaw = residual['error']
            err_norm = math.hypot(err_x, err_y)

            if err_norm <= position_tolerance and abs(err_yaw) <= angle_tolerance:
                if attempt > 0:
                    print('[execute] 押し込み前に台車の位置ずれを補正し '
                          'ました ({} 回、残差 {:.3f}m / {:.1f}deg)。'.format(
                              attempt, err_norm, math.degrees(abs(err_yaw))))
                return

            print('[execute] 押し込み前の hover 目標に対して台車の位置ずれ '
                  'を検出 (残差 {:.3f}m / {:.1f}deg)、補正します '
                  '({}/{})。'.format(
                      err_norm, math.degrees(abs(err_yaw)), attempt + 1,
                      max_attempts))
            sec, = self._limited_time_list(
                None, [[err_x, err_y, err_yaw]], [BASE_CORRECTION_MIN_TIME])
            before = self._odom_pose(self.ri.odom)
            self._send_base_trajectory(
                [[err_x, err_y, err_yaw]], [sec], wait=True)
            state = self.ri.move_base_trajectory_action.get_state()
            settle_time, drift = self._wait_odom_settle(
                BASE_CORRECTION_SETTLE_TIMEOUT)
            moved = scan_matching.relative(
                before, self._odom_pose(self.ri.odom))
            log_debug('[execute][correct] 補正の移動: 指令 ({:+.3f}m, {:+.3f}m, '
                  '{:+.1f}deg) {:.2f}s -> odom 上の移動 ({:+.3f}m, {:+.3f}m, '
                  '{:+.1f}deg)、ゴール終了状態 {}、終了後に odom が止まるまで '
                  '{:.2f}s (その間の移動 {:.1f}mm/{:.2f}deg)'.format(
                      err_x, err_y, math.degrees(err_yaw), sec,
                      moved[0], moved[1], math.degrees(moved[2]),
                      GOAL_STATUS_NAMES.get(state, state), settle_time,
                      drift[0] * 1e3, math.degrees(drift[1])))

        print('[execute][WARN] 押し込み前の台車の位置ずれ補正が {} 回で '
              '収束しませんでした (残差 {:.3f}m / {:.1f}deg)。このまま '
              '押し込み動作へ進みます。'.format(
                  max_attempts, err_norm, math.degrees(abs(err_yaw))))

    def _play_loop(self):
        """Play がオンの間 waypoint スライダーを進める (最後で自動停止)。"""
        while not rospy.is_shutdown():
            time.sleep(1.0 / DEFAULT_PLAYBACK_FPS)
            if not self.play_checkbox.value:
                continue
            index = int(self.waypoint_slider.value)
            if index >= self.waypoint_slider.max:
                self.play_checkbox.value = False
                continue
            self.waypoint_slider.value = index + 1

    def _update_skeleton_view(self, joint_positions):
        """骨格の線と人体の干渉回避ジオメトリ (IK と同じ Cylinder) を作り直す
        (``joint_positions`` が None なら消す)。"""
        if self.viewer is None:
            return
        with self._viewer_lock:
            for link in self._skeleton_links:
                self.viewer.delete(link)
            self._skeleton_links = (
                [] if joint_positions is None
                else skeleton_drawing.build_skeleton_links(joint_positions))
            for link in self._skeleton_links:
                self.viewer.add(link)

            for obstacle_link in self._current_obstacle_links:
                self.viewer.delete(obstacle_link)
            self._current_obstacle_links = (
                [] if joint_positions is None
                else spik.human_body_obstacles(
                    spik.shift_torso_joints_from_surface(
                        joint_positions, (0.0, 0.0),
                        spik.DEFAULT_TORSO_SURFACE_OFFSET)))
            for obstacle_link in self._current_obstacle_links:
                palm_plane_view.set_color(
                    obstacle_link, HUMAN_COLLISION_OBSTACLE_COLOR)
                self.viewer.add(obstacle_link)
                self._set_link_visible(
                    obstacle_link, self.show_collision_models_checkbox.value)

    def _update_status_text(self, joint_positions, is_base_frame, is_frozen):
        """viser 画面のテキストパネルに現在の状態を表示する。"""
        if self.state == 'armed':
            state_text = ('ARMED (手を差し出してください)'
                          if self._retry_reference is None else
                          'ARMED (今の手を動かすか向きを変えてから、'
                          'もう一度差し出してください)')
        elif self.state == 'solving':
            state_text = 'IK を計算中です...'
        elif self.state == 'result':
            state_text = ('結果を表示中です')
        else:
            state_text = 'IDLE (ARM ボタンを押すと手を差し出す人を待ちます)'
        if is_frozen:
            detected_text = '固定表示中'
        elif joint_positions is None:
            detected_text = '未検出'
        elif is_base_frame:
            detected_text = '検出中 (base_link 座標系。ARMED 動作可能)'
        else:
            detected_text = ('検出中 (TF 未解決のためカメラ座標系で表示中。'
                             'ARMED では使われません)')
        content = '**状態:** {}\n\n**骨格:** {}'.format(state_text, detected_text)
        if self.state == 'armed' and self._latest_offer_selection is not None:
            content += '\n\n' + epp.format_offer_scores(
                self._latest_offer_selection, self.offered_hand_selector.score_min)
        with self._lock:
            result = self._current_result
            motion = self._current_motion
            n_prepend = self._display_n_prepend
            n_approach = self._display_n_approach
            handshake_total_time = self._handshake_total_time
        if handshake_total_time is not None:
            content += ('\n\n**計算時間 (掌推定 ~ 軌道計画):** {:.2f} 秒'
                       .format(handshake_total_time))
        if result is not None:
            if motion is not None:
                kind = phm.KIND_LABELS.get(motion['kind'], motion['kind'])
                verified_text = ('OK (経路全体で干渉なし)' if motion['verified']
                                 else 'NG (経路上に干渉が残る waypoint あり)')
                lead_in_text = (
                    'OK' if motion.get('lead_in_verified', True)
                    else 'NG (人間の近くで干渉あり)')
                waypoint_index = int(self.waypoint_slider.value)
                model_label = (
                    '指あり' if getattr(
                        self.motion_verification_pairs, 'model', None)
                    is not None
                    else '箱+人体距離は指あり' if getattr(
                        self.motion_verification_pairs, 'clearance_pairs',
                        None)
                    else '指なし+手の箱')
                content += ('\n\n**軌道:** {} / 計画時 ({}) の検証: {} / '
                           '初期位置からの直進の検証: {}\n\n'
                           'waypoint {}/{}'.format(
                               kind, model_label, verified_text, lead_in_text,
                               waypoint_index, self.waypoint_slider.max))
                if waypoint_index < n_prepend:
                    lead_in_dists = motion.get('lead_in_min_distances', [])
                    dist = (lead_in_dists[waypoint_index]
                            if waypoint_index < len(lead_in_dists) else None)
                    content += (
                        ' (初期位置から接近開始位置への直進、人間から離れて'
                        'いるため干渉検証の対象外)' if dist is None
                        else ' (初期位置から接近開始位置への直進、計画時 '
                             '({}) の干渉余裕: {:+.4f} m)'.format(
                                 model_label, dist))
                elif waypoint_index < n_prepend + n_approach:
                    dist = motion['waypoint_min_distances'][
                        waypoint_index - n_prepend]
                    content += (' (この waypoint の計画時 ({}) の干渉'
                               '余裕: {:+.4f} m)'.format(model_label, dist))
                else:
                    content += (' (掌への押し込み、経路計画の干渉検証の対象外)')
            else:
                content += ('\n\n**軌道:** 計画なし ({})'.format(
                    'IK 失敗' if not result['solved']
                    else '押し込み姿勢が解けない'
                    if result.get('post_process') is None else '計算中'))
        content += '\n\n' + self._collision_pairs_text
        self._status_text.content = content

    def spin(self):
        """viser 画面の骨格・状態表示を更新するメインループ。"""
        if self.viewer is not None:
            print('viser のブラウザ画面で骨格の確認と ARM ボタンの操作を '
                  '行ってください (URL は起動時に表示されます)。')

        rate = rospy.Rate(10)
        while not rospy.is_shutdown():
            with self._lock:
                joint_positions = self._latest_joint_positions
                is_base_frame = self._latest_is_base_frame
                frozen_joint_positions = self._frozen_joint_positions

            now = time.time()
            is_frozen = frozen_joint_positions is not None
            if is_frozen:
                display_joint_positions = frozen_joint_positions
            elif joint_positions is not None:
                self._last_detected_joint_positions = joint_positions
                self._last_detected_time = now
                display_joint_positions = joint_positions
            elif (self._last_detected_time is not None
                  and now - self._last_detected_time < SKELETON_HOLD_TIMEOUT):
                display_joint_positions = self._last_detected_joint_positions
            else:
                display_joint_positions = None

            # ちらつき防止のため、変化があり間隔が空いたときだけ作り直す
            # (出現・消失・固定表示への切り替えは即座に)。
            changed = display_joint_positions is not self._displayed_joint_positions
            immediate = (is_frozen or display_joint_positions is None
                        or self._displayed_joint_positions is None)
            if changed and (immediate or now - self._last_skeleton_redraw_time
                           >= SKELETON_REDRAW_INTERVAL):
                self._update_skeleton_view(display_joint_positions)
                self._displayed_joint_positions = display_joint_positions
                self._last_skeleton_redraw_time = now
            self._publish_status()
            if self.viewer is not None:
                self._update_status_text(
                    joint_positions, is_base_frame, is_frozen)
                self._update_activity_panel()
                self._update_real_pose()
                with self._viewer_lock:
                    self.viewer.redraw()
            try:
                rate.sleep()
            except rospy.exceptions.ROSTimeMovedBackwardsException:
                pass
        self.pose_estimator.close()
        if self.viewer is not None:
            self.viewer.close()


def build_arg_parser():
    """ノードのオプション."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--remote-perception', type=str, default='', metavar='NODE',
        help='人・手の検出をロボットの robot_perception_node.py (ノード名、例 '
             '/robot_perception) で行い、画像の代わりに結果だけを受ける (細い'
             '回線用)。カメラ画像は届かないので保存もしない。/tf と /scan も '
             'そのノードが絞って出し直す NODE/tf・NODE/scan を受ける。')
    parser.add_argument(
        '--no-viewer', action='store_true',
        help='このノードの画面 (viser) を作らない。表示は '
             'scripts/handshake_viewer.py --ros で行う (ARM/RESET もそちらのボタン)。')
    parser.add_argument(
        '--no-wait-for-client', action='store_true',
        help='viser のクライアント接続を待たない (無人の bag テスト用)。')
    parser.add_argument(
        '--base-correction', choices=['scan', 'none'],
        default='scan',
        help='押し込み前の台車位置補正の方法 (scan: /scan 照合、none: 補正しない)。')
    parser.add_argument(
        '--save-dir', type=str, default=None,
        help='試行ごとの骨格/掌/IK 結果/軌道の JSON の保存先 (既定: {}/<起動時刻>)。'
             '押し込み解き直しの失敗・把持画像もここ。'.format(LOG_ROOT))
    parser.add_argument(
        '--no-save-images', dest='save_images', action='store_false',
        help='カメラ画像 (押し込み後・押し込み前の手の再検出失敗) をファイルに '
             '保存しない (知らない人の試行用)。代わりに各フレームの手の検出結果を '
             'record.json に残す。bag は record_camera_pipeline.launch '
             'save_images:=false で録る。')
    parser.add_argument(
        '--background-optimizer-warmup', dest='background_optimizer_warmup',
        action=argparse.BooleanOptionalAction, default=True,
        help='軌道最適化 (jaxls) の準備を別プロセスで行い、最適化が要る人の計画だけ'
             '完了を待つ (既定で有効、--no-background-optimizer-warmup で同一'
             'プロセスの同期実行)。')
    parser.add_argument(
        '--auto-execute', action='store_true',
        help='IK・軌道計画が成功したら実機 (台車・関節) を自動で動かす。')
    parser.add_argument(
        '--voicevox-url', type=str, default=VOICEVOX_ENGINE_URL,
        help='起動時に応答を確かめる VOICEVOX エンジンの URL (空で確かめない)。')
    parser.add_argument(
        '--speech-lang', choices=sorted(SPEECH_LANGS), default='ja',
        help='ロボットの発話の言語。en も VOICEVOX で話し、成功の流れの文は'
             'VOICEVOX が読めない単語を含む文はカタカナ英語 (手の出し方の'
             '助言も)。')
    parser.add_argument(
        '--speech-voice', type=str, default=None,
        help='sound_play の voice (既定は --speech-lang ごとの値)。')
    parser.add_argument(
        '--speech-sound-action', type=str, default=None,
        help='発話に使う sound_play の action/topic 名 (既定は --speech-lang '
             'ごとの値)。')
    parser.add_argument(
        '--bag', type=str, default=None,
        help='実カメラの代わりに再生する rosbag (内部で rosbag play を起動)。')
    parser.add_argument(
        '--auto-arm', action='store_true',
        help='起動直後から ARMED にする (実機の姿勢は動かさない)。')
    parser.add_argument(
        '--no-robot-interface', action='store_true',
        help='実機 (AeroROSRobotInterface) に接続しない。')
    parser.add_argument(
        '--no-clock-sync', dest='clock_sync', action='store_false',
        help='起動時にロボットとの時計ずれを見つけても Windows のタスク '
             '(tools/sync_robot_clock.ps1) で合わせず、警告だけして起動する。')
    return parser


CLOCK_OFFSET_WARN_SEC = 0.1  # [秒] ロボットとの時計ずれがこれを超えたら警告して合わせる
# [秒] 合わせても直らなかったとき、これを超えていたら起動を止める。問題が出たのは
# 1 秒以上のずれ (短い台車のゴール 1〜2 秒が過去扱い、TF 待ちで処理が 4.6 Hz) で、
# 0.1〜0.2 秒では出ていない。w32time は小さいずれを少しずつしか直さないので、
# 0.1 秒を少し超えただけで止めると起動できない。
CLOCK_OFFSET_STOP_SEC = 0.3
# カーネルの tick [us] の標準値と、これ以上外れていたら警告する幅。WSL では
# Windows との差が数秒を超えると時計を Windows へ合わせ直し、WSL が先行して
# いると tick を下げて追いつかせる (9167 前後、約 0.09 秒/秒)。普段の揺れは
# 9995〜10035 程度。
KERNEL_TICK_NOMINAL = 10000  # [us]
KERNEL_TICK_WARN = 100  # [us]
SYNC_CLOCK_ADVICE = (
    '  Windows の PowerShell で tools\\sync_robot_clock.ps1 を実行して、Windows を'
    '先に直してください (WSL の時計は Windows との差が数秒を超えると Windows へ'
    '引き戻されるので、Windows がずれたまま WSL だけ ntpdate すると実行中に'
    '元のずれへ戻っていきます)。')


def read_kernel_tick():
    """adjtimex で今のカーネルの tick [us] を読む (読むだけなので root 不要)。
    読めなければ None。"""
    import ctypes
    import ctypes.util

    class Timex(ctypes.Structure):
        _fields_ = [
            ('modes', ctypes.c_uint), ('offset', ctypes.c_long),
            ('freq', ctypes.c_long), ('maxerror', ctypes.c_long),
            ('esterror', ctypes.c_long), ('status', ctypes.c_int),
            ('constant', ctypes.c_long), ('precision', ctypes.c_long),
            ('tolerance', ctypes.c_long), ('time_sec', ctypes.c_long),
            ('time_usec', ctypes.c_long), ('tick', ctypes.c_long),
            ('rest', ctypes.c_byte * 256)]  # 以降の欄は使わない (余裕を持たせる)

    try:
        libc = ctypes.CDLL(ctypes.util.find_library('c'), use_errno=True)
        tx = Timex()
        if libc.adjtimex(ctypes.byref(tx)) < 0:
            return None
        return int(tx.tick)
    except (OSError, AttributeError):
        return None


def measure_robot_clock(host, limit=CLOCK_OFFSET_WARN_SEC):
    """ロボット (``host``) との時計ずれを ntpdate -q で測り、tick と合わせて
    表示する。ずれが ``limit`` [秒] を超える・引き戻し中なら True、無ければ False、
    測れなければ None。"""
    bad = False
    tick = read_kernel_tick()
    if tick is not None and abs(tick - KERNEL_TICK_NOMINAL) > KERNEL_TICK_WARN:
        print('\033[1;31m[clock][WARN] カーネルの時計の進みが {:+.1f}% 変えられて'
              'います (tick={})。WSL と Windows の時計が食い違っていて、WSL が'
              'Windows の時計へ引き戻されている最中です。ロボットとの今のずれが'
              '小さくても、実行中に 1 秒あたり約 {:.2f} 秒ずつ変わっていきます。'
              '\033[0m'.format(
                  (tick - KERNEL_TICK_NOMINAL) / KERNEL_TICK_NOMINAL * 100.0,
                  tick, abs(tick - KERNEL_TICK_NOMINAL) / float(tick)))
        bad = True
    ntpdate = shutil.which('ntpdate') or '/usr/sbin/ntpdate'
    try:
        out = subprocess.run(
            [ntpdate, '-q', host], stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, universal_newlines=True,
            timeout=10).stdout
        offset = float(re.findall(r'offset\s+(-?\d+\.\d+)', out)[-1])
    except (OSError, subprocess.SubprocessError, IndexError, ValueError):
        print('[clock][WARN] {} との時計ずれを測れませんでした '
              '(ntpdate -q {})。'.format(host, host))
        return True if bad else None
    if abs(offset) <= limit:
        print('[clock] {} との時計ずれ {:+.3f} 秒 (OK{})。'.format(
            host, offset, '' if limit == CLOCK_OFFSET_WARN_SEC
            else '、{:.1f} 秒以下なので起動する'.format(limit)))
        return bad
    print('\033[1;31m[clock][WARN] PC の時計が {} より {:.3f} 秒{}います。'
          'このままだと ARM で腕が動かない・台車が暴れる等が起きます。'
          '\033[0m'.format(host, abs(offset),
                           '遅れて' if offset > 0 else '進んで'))
    return True


SYNC_CLOCK_TASK = 'SyncRobotClock'  # sync_robot_clock.ps1 -Install で登録するタスク
SYNC_CLOCK_TIMEOUT_SEC = 480  # ps1 は WSL の引き戻しが終わるまで最大 300 秒待つ
# sync_robot_clock.ps1 は -Robot が無いとここに書いたホストを使う (タスクの引数は
# 登録時に決まるので、WiFi を切り替えてロボットの番地が変わっても追従させるため)
ROBOT_HOST_FILE = os.path.expanduser('~/.ros/aero_demo/robot_host')


def save_robot_host(host):
    """時計合わせのタスクが使うロボットのホストを ``ROBOT_HOST_FILE`` に残す。"""
    try:
        os.makedirs(os.path.dirname(ROBOT_HOST_FILE), exist_ok=True)
        with open(ROBOT_HOST_FILE, 'w') as f:
            f.write(host + '\n')
    except OSError as e:
        print('[clock][WARN] {} に書けませんでした: {}'.format(ROBOT_HOST_FILE, e))


def run_sync_clock_task():
    """Windows のタスク ``SYNC_CLOCK_TASK`` (sync_robot_clock.ps1、最上位の特権で
    登録済みなので UAC なしで Windows の時計も直せる) を起動し、終わるまで待つ。
    タスクの終了コード (0 = OK) を返す。起動できなければ None。"""
    powershell = shutil.which('powershell.exe')
    if powershell is None:
        default = '/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe'
        powershell = default if os.path.exists(default) else None
    if powershell is None:
        print('[clock][WARN] powershell.exe が見つからないので {} を起動できません '
              '(WSL 以外で動かしている?)。'.format(SYNC_CLOCK_TASK))
        return None
    script = '\n'.join([
        # 出力をパイプにすると進捗が CLIXML (スクリプトの本文を含む) で混ざるので止める
        "$ProgressPreference = 'SilentlyContinue'",
        "$t = '{}'".format(SYNC_CLOCK_TASK),
        'if (-not (Get-ScheduledTask -TaskName $t -ErrorAction SilentlyContinue))'
        " { 'NOTASK'; exit }",
        # 定期実行で既に動いていれば、Start は何もせず終わるのを待つだけになる
        'Start-ScheduledTask -TaskName $t',
        'Start-Sleep -Seconds 2',
        '$deadline = (Get-Date).AddSeconds({})'.format(SYNC_CLOCK_TIMEOUT_SEC),
        "while ((Get-ScheduledTask -TaskName $t).State -eq 'Running' -and"
        ' (Get-Date) -lt $deadline) { Start-Sleep -Seconds 2 }',
        "'RESULT ' + (Get-ScheduledTaskInfo -TaskName $t).LastTaskResult",
    ])
    # 引用符をネイティブ exe の引数に通すと壊れるので -EncodedCommand で渡す
    encoded = base64.b64encode(script.encode('utf-16-le')).decode('ascii')
    print('[clock] Windows のタスク {} (tools/sync_robot_clock.ps1) で時計を合わせ'
          'ます (WSL の引き戻しが終わるまで待つので最大数分)...'.format(
              SYNC_CLOCK_TASK))
    try:
        out = subprocess.run(
            [powershell, '-NoProfile', '-NonInteractive', '-EncodedCommand',
             encoded], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            timeout=SYNC_CLOCK_TIMEOUT_SEC + 30).stdout.decode('utf-8', 'replace')
    except (OSError, subprocess.SubprocessError) as e:
        print('[clock][WARN] {} を起動できませんでした: {}'.format(
            SYNC_CLOCK_TASK, e))
        return None
    if re.search(r'^NOTASK\s*$', out, re.MULTILINE):
        print('[clock][WARN] タスク {} が登録されていません (Windows の PowerShell'
              'で tools\\sync_robot_clock.ps1 -Install で登録できます)。'.format(
                  SYNC_CLOCK_TASK))
        return None
    m = re.search(r'^RESULT (-?\d+)\s*$', out, re.MULTILINE)
    if m is None:
        print('[clock][WARN] {} の結果を読めませんでした: {}'.format(
            SYNC_CLOCK_TASK, out.strip()[-300:]))
        return None
    # 詳細は Windows 側の %LOCALAPPDATA%\sync_robot_clock.log に残る
    print('[clock] {} の終了コード {} (0=OK, 1=直らなかった, 2=ロボットに'
          '届かない)。'.format(SYNC_CLOCK_TASK, m.group(1)))
    return int(m.group(1))


def check_robot_clock_offset(auto_sync=True):
    """ROS master (ロボット) との時計ずれを測り、ずれていれば合わせる。

    PC が遅れているとゴールの開始時刻が過去扱いになり、ARM で腕が下がらない・
    短い台車ゴールが暴れる等が起きる。WSL の時計が Windows の時計へ引き戻されて
    いる最中 (tick が標準から外れている) なら、今のずれが小さくても実行中に
    ずれていくので同じく扱う。``auto_sync`` なら Windows のタスク
    (sync_robot_clock.ps1) で合わせて測り直し、それでも直らなければ起動を止める。
    測れないだけのときは起動は止めない。
    """
    host = urlparse(os.environ.get('ROS_MASTER_URI', '')).hostname
    if host in (None, 'localhost', '127.0.0.1'):
        return
    save_robot_host(host)
    if not measure_robot_clock(host):
        return
    if not auto_sync:
        print('\033[1;31m{}\033[0m'.format(SYNC_CLOCK_ADVICE))
        return
    run_sync_clock_task()
    # 合わせても 0.1 秒を少し超えるだけなら起動する (止めるのは CLOCK_OFFSET_STOP_SEC 超か
    # 引き戻し中)。
    if measure_robot_clock(host, limit=CLOCK_OFFSET_STOP_SEC):
        sys.exit('ロボットとの時計ずれを直せなかったので起動を止めます。\n{}\n'
                 '(承知の上で起動するには --no-clock-sync)'.format(
                     SYNC_CLOCK_ADVICE))


def _check_voicevox_engine(url):
    """VOICEVOX エンジンが応答しなければ警告する (起動は止めない)。

    エンジンが無いと実機の sound_play は音声合成に失敗して即 abort し、何も
    言わずに次の動作へ進んでしまう。
    """
    if not url:
        return
    import urllib.request
    try:
        with urllib.request.urlopen(url.rstrip('/') + '/version',
                                    timeout=VOICEVOX_CHECK_TIMEOUT) as res:
            print('[speech] VOICEVOX エンジン {} (version {})'.format(
                url, res.read().decode().strip('"')))
    except Exception as exc:  # noqa: BLE001
        print('\033[1;31m[speech] VOICEVOX エンジン {} が応答しません ({})。'
              'エンジンを起動しないと発話されません:\n'
              '  roslaunch voicevox voicevox_texttospeech.launch '
              'docker_only:=true\033[0m'.format(url, exc))


def remote_perception_remaps(node):
    """``--remote-perception`` (ロボットのノード名 ``node``) のときに細い回線を
    埋めないよう付け替えるトピック (``rospy.init_node`` に渡す ``from:=to`` の
    並び)。/scan はノードが ``NODE/scan`` を購読する.

    /tf (0.7 Mbit/s)・/scan (40 Hz、2.4 Mbit/s)・/odom (50 Hz、0.3 Mbit/s) をそのまま
    受けると回線が埋まり、検出結果も /joint_states も数秒遅れる。ロボットの
    robot_perception_node.py が絞って出し直したものを受ける。実機の接続
    (AeroROSRobotInterface) が購読するコントローラの状態 (0.3 Mbit/s) は
    scikit-robot が保存するだけなので、誰も出さないトピックへ付け替えて受けない
    (軌道のフィードバックは ``drop_action_feedback``)。
    """
    prefix = node.rstrip('/')
    remaps = {'/tf': prefix + '/tf', '/odom': prefix + '/odom'}
    for name in REMOTE_UNUSED_CONTROLLER_STATE_TOPICS:
        remaps[name] = prefix + '/unused' + name
    print('[remote-perception] /tf・/odom・{}/scan はロボットが絞ったものを受け、'
          'コントローラの状態・軌道のフィードバックは受けません。'.format(prefix))
    return ['{}:={}'.format(k, v) for k, v in remaps.items()]


def drop_action_feedback(ri):
    """実機の接続 ``ri`` の軌道の action のフィードバックの購読をやめる (やめた数).

    動いている間 6 つで 0.5 Mbit/s あり細い回線を埋めるが、scikit-robot も
    このノードも使わない。actionlib はフィードバックの送り手が status の送り手と
    同じノードかを wait_for_server で確かめる (付け替えや中継ではサーバ無しと
    みなされ実機の操作が無効になる) ので、接続が済んでから外す
    (wait_for_server は接続のときだけ)。
    """
    clients = list(getattr(ri, 'controller_actions', []))
    base = getattr(ri, 'move_base_trajectory_action', None)
    if base is not None:
        clients.append(base)
    dropped = 0
    for client in clients:
        subscriber = getattr(getattr(client, 'action_client', None),
                             'feedback_sub', None)
        if subscriber is not None:
            subscriber.unregister()
            dropped += 1
    return dropped


def main():
    parser = build_arg_parser()
    args, _ = parser.parse_known_args(rospy.myargv()[1:])

    log_path = setup_log_dir()
    print('[log] 詳細なログ ([debug] など) は画面に出さず {} 以下に試行 (人) '
          'ごとのファイルで保存します (起動時: {})。'.format(LOG_DIR, log_path))
    if args.remote_perception:
        print('[log] --remote-perception: カメラ画像は PC に届かないので保存'
              'しません (検出結果は ~detections と record.json に残します)。')
    elif not args.save_images:
        print('[log] --no-save-images: カメラ画像はファイルに保存しません '
              '(検出結果は ~detections と record.json に残します)。')

    bag_process = None
    if args.bag:
        if shutil.which('rosbag') is None:
            sys.exit(
                'rosbag が見つかりません。source /opt/ros/noetic/setup.bash '
                '等で ROS の setup.bash を読み込んでから実行してください。')
        if not os.path.exists(args.bag):
            sys.exit('--bag で指定したファイルが見つかりません: {}'.format(
                args.bag))
        rospy.set_param('/use_sim_time', True)
    elif not rospy.get_param('/use_sim_time', False):
        # rosbag を別に再生しているとき (use_sim_time) は測らない
        check_robot_clock_offset(auto_sync=args.clock_sync)

    init_argv = sys.argv
    if args.remote_perception:
        init_argv = sys.argv + remote_perception_remaps(args.remote_perception)
    rospy.init_node('run_camera_pipeline_test', argv=init_argv)
    import qprof
    qprof.install()  # MFIX_QPROF のときだけ時間の内訳を測る (無ければ何もしない)
    node = HandshakePipelineNode(args)

    # ハンドの握るサービスが起動時にあるか確認 (無ければ以後は待たない)。
    node.grasp_service_available = False
    if not args.bag:
        try:
            rospy.wait_for_service('/aero_hand_grasp_service/grasp',
                                   timeout=2.0)
            node.grasp_service_available = True
            print('[init] /aero_hand_grasp_service/grasp を確認しました。')
        except Exception:  # noqa: BLE001
            print('[init][WARN] /aero_hand_grasp_service/grasp がありません。'
                  '握る・開くは省略します。')

    if args.bag:
        cmd = ['rosbag', 'play', args.bag, '--clock']
        print('[bag] 再生します: {}'.format(' '.join(cmd)))
        bag_process = subprocess.Popen(cmd)

    try:
        node.spin()
    finally:
        if bag_process is not None:
            bag_process.terminate()
            bag_process.wait()


if __name__ == '__main__':
    main()
