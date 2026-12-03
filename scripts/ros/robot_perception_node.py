#!/usr/bin/env python3
# -*- coding:utf-8 -*-

"""ロボットで人・手を検出し、結果だけを PC へ送るノード (細い回線用).

run_camera_pipeline_test.py の画像の処理 (遠くを塗る・Holistic・Hands・深度での
3D 化・複数人の見張りの PoseLandmarker) をロボットの上で行い、1 組ごとの結果を
``~frames`` (``std_msgs/UInt8MultiArray``、zlib で縮めた JSON、1〜3 kB) に出す。
PC では ``run_camera_pipeline_test.py --remote-perception <このノード名>`` が
画像の代わりにこれを受ける。形は ``aero_demo.remote_perception``。

PC からの指示 (``~control``、``std_msgs/String`` の JSON) で、Hands を回すか・
Holistic の追跡のやり直し・ほかの人を塗る範囲・計画中 (検出を休む) を切り替える。
表示用に骨格の点を描いた小さな JPEG を ``~overlay/compressed`` に出す
(購読者がいるときだけ、``OVERLAY_RATE`` Hz)。

PC のノードが受ける /tf・/scan・/odom も、絞って ``~tf``・``~scan``・``~odom`` に
出し直す (PC は ``--remote-perception`` のときこちらを受ける)。そのままでは /scan
(40 Hz) が 2.4 Mbit/s、/tf が 0.7 Mbit/s、/odom (50 Hz) が 0.3 Mbit/s あり、sanshiro
の回線 (DERP の中継で 1〜2 Mbit/s) を埋めて検出結果も /joint_states も数秒遅れた
(12/03 実機)。/tf は odom -> base_link と map -> odom だけ毎回、地図の場所の印・
地図の階層は出さず、残り (腕・首のリンク) は ``RELAY_TF_RATE`` Hz に間引く
(PC は関節角を /joint_states から得る)。/scan は ``RELAY_SCAN_RATE`` Hz に間引き、
強度を落とす (scan から base_link までは /tf_static)。/odom は ``RELAY_ODOM_RATE``
Hz に間引く。

ロボット (aerov、Python 3.8) では mediapipe 0.10.9 を入れた venv
(``--system-site-packages`` で rospy を使う) から起動する。
tools/robot_perception/ の deploy.sh・run.sh を参照。
"""

import argparse
import collections
import copy
import json
import os
import re
import sys
import threading
import time

import cv2
import numpy as np
import rospy
import tf2_ros
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, LaserScan
from std_msgs.msg import String, UInt8MultiArray
from tf2_msgs.msg import TFMessage

_HERE = os.path.dirname(os.path.abspath(__file__))
for _path in (os.path.join(_HERE, '..', '..', 'src'), os.path.join(_HERE, 'src')):
    if os.path.isdir(os.path.join(_path, 'aero_demo')):
        sys.path.insert(0, os.path.abspath(_path))
        break

from aero_demo import remote_perception as rp  # noqa: E402
from aero_demo.people_pose_estimator import PeoplePoseEstimator  # noqa: E402
from aero_demo.people_pose_types import CameraIntrinsics  # noqa: E402
from aero_demo.ros_camera_utils import (  # noqa: E402
    imgmsg_to_ndarray, transform_to_matrix)

ODOM_FRAME = 'odom'
PAIR_BUFFER = 8        # 持っておくカラー・深度の枚数 (カラー 30 Hz で 0.27 秒)
PAIR_SLOP = 0.1        # [s] これよりずれた組は作らない (PC の同期と同じ)
PAIR_TOLERANCE = 0.02  # [s] これ以内のずれは同じとみなし、新しい組を優先する
WATCH_RATE_LOCKED = 2.0  # [Hz] 差し出しを確定した後の見張りの回数
# ~tf へ毎回出す変換 (親, 子)。PC は台車位置の補正で scan の時刻の odom を引く。
RELAY_TF_EVERY = {('odom', 'base_link'), ('map', 'odom')}
# ~tf へ出さない変換 ('親>子'、先頭の / は除く): 地図の場所の印 (map>closet など)
# と地図の階層 (eng8/6f>map など、名前に / を含む)。PC は使わない。
RELAY_TF_DROP = re.compile(r'^map>(?!odom$)|>map$|/')
# ~tf に出す腕・首などのリンクの変換の回数 [Hz] (PC は手先の位置の目安に最新を
# 引くだけ)、~scan・~odom に出す回数 [Hz] (元は 40 Hz・50 Hz)。
RELAY_TF_RATE = 2.0
RELAY_SCAN_RATE = 10.0
RELAY_ODOM_RATE = 20.0
# 表示用の画像 (~overlay/compressed)。400 px・2 Hz・画質 70 では 0.4 Mbit/s あった
# ので小さくした (0.06 Mbit/s)。
OVERLAY_RATE = 0.5  # [Hz]
OVERLAY_WIDTH = 320  # [px]
OVERLAY_QUALITY = 50


def unmask_target(far_masked, color, view):
    """遠くを塗った画像の、選んだ人の枠 (``view['keep']``) の中を元に戻す
    (run_camera_pipeline_test.py の ``_unmask_target`` と同じ)."""
    if far_masked is color or not view or view.get('keep') is None:
        return far_masked
    h, w = color.shape[:2]
    x0, y0, x1, y1 = view['keep']
    x0, x1 = int(max(0, np.floor(x0))), int(min(w, np.ceil(x1)))
    y0, y1 = int(max(0, np.floor(y0))), int(min(h, np.ceil(y1)))
    if x1 <= x0 or y1 <= y0:
        return far_masked
    image = far_masked.copy()
    image[y0:y1, x0:x1] = color[y0:y1, x0:x1]
    return image


class RobotPerceptionNode(object):

    def __init__(self, args):
        self.args = args
        # PC が自分の木と比べる、このノードが使うコードの中身のハッシュと版
        # (deploy.sh が書く VERSION、無ければ git の木の HEAD)。
        version_path = os.path.join(_HERE, 'VERSION')
        if os.path.exists(version_path):
            with open(version_path) as f:
                commit = f.read().strip()
        else:
            commit = rp.git_commit(__file__)
        self._code = dict(
            hash=rp.code_hash(os.path.abspath(__file__),
                              os.path.dirname(os.path.abspath(rp.__file__))),
            commit=commit)
        rospy.loginfo('[robot-perception] コード %s (版 %s)。', self._code['hash'],
                      commit)
        self.tf_buffer = tf2_ros.Buffer(cache_time=rospy.Duration(10.0))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)
        self._ensure_head_to_camera(args)
        self.estimator = PeoplePoseEstimator(
            use_hand=True,
            min_detection_confidence=args.min_detection_confidence,
            min_tracking_confidence=args.min_tracking_confidence,
            min_visibility=args.min_visibility,
            min_joints=args.min_joints,
            max_z_diff=args.max_z_diff,
            min_body_size=args.min_body_size,
            max_body_size=args.max_body_size,
            max_limb_length=args.max_limb_length,
            max_hand_segment_length=args.max_hand_segment_length,
            max_hand_reach=args.max_hand_reach,
            depth_patch_size=args.depth_patch_size)
        self.estimator.estimate_hands_3d(
            np.zeros((240, 320, 3), dtype=np.uint8),
            np.zeros((240, 320), dtype=np.float32),
            CameraIntrinsics(fx=300.0, fy=300.0, cx=160.0, cy=120.0))

        self._lock = threading.Lock()
        self._control = rp.control_payload(False, 0, None, False)
        self._reset_seen = None
        self._last_color_stamp = None
        self._pair_event = threading.Event()
        self._latest_info = None
        self._seq = 0
        self._last_overlay = 0.0
        self._rate_log = []

        self.watcher = None
        self._last_watch_submit = 0.0
        self._watch_input = None
        self._watch_result = None
        self._watch_event = threading.Event()
        self._start_watcher(args)

        self.frames_pub = rospy.Publisher('~frames', UInt8MultiArray,
                                          queue_size=2)
        self.overlay_pub = rospy.Publisher('~overlay/compressed',
                                           CompressedImage, queue_size=1)
        rospy.Subscriber('~control', String, self._on_control, queue_size=1)
        rospy.Subscriber(args.camera_info_topic, CameraInfo,
                         self._on_info, queue_size=1)
        # 'decompressed' (PC で展開した bag のトピック) は生の Image。
        color_type = (CompressedImage
                      if args.color_topic.rstrip('/').endswith('/compressed')
                      else Image)
        # 組は処理するときに選ぶ: 直近のカラーと深度を数枚ずつ持ち、時刻の
        # 差が最も小さい組 (同じなら新しい方) を使う。ApproximateTimeSynchronizer
        # の最新の組は 0.1 秒までずれた深度と組むことがあり、動いている人の
        # 関節の深度が背景に抜けて骨格が棄却される (12/02 の再生で確認)。
        self._colors = collections.deque(maxlen=PAIR_BUFFER)
        self._depths = collections.deque(maxlen=PAIR_BUFFER)
        rospy.Subscriber(args.color_topic, color_type, self._on_color,
                         queue_size=1, buff_size=2 ** 26)
        rospy.Subscriber(args.depth_topic, Image, self._on_depth,
                         queue_size=1, buff_size=2 ** 26)
        threading.Thread(target=self._worker, daemon=True).start()
        rospy.loginfo('[robot-perception] %s + %s を処理します (上限 %.1f Hz、'
                      '見張り%s)。', args.color_topic, args.depth_topic,
                      args.max_rate, 'なし' if self.watcher is None else 'あり')

        # PC 向けに /tf・/scan・/odom を絞って出し直す。
        self._relay_tf_last = {}
        self._relay_last = {'scan': 0.0, 'odom': 0.0}
        self.relay_tf_pub = rospy.Publisher('~tf', TFMessage, queue_size=10)
        self.relay_scan_pub = rospy.Publisher('~scan', LaserScan, queue_size=1)
        self.relay_odom_pub = rospy.Publisher('~odom', Odometry, queue_size=1)
        rospy.Subscriber('/tf', TFMessage, self._on_tf_relay, queue_size=100)
        rospy.Subscriber('/scan', LaserScan, self._on_scan_relay, queue_size=1)
        rospy.Subscriber('/odom', Odometry, self._on_odom_relay, queue_size=1)
        rospy.loginfo('[robot-perception] PC 向けに /tf (リンクは %.1f Hz)・'
                      '/scan (%.1f Hz・強度なし)・/odom (%.1f Hz) を ~tf・~scan・'
                      '~odom に出し直します。', RELAY_TF_RATE,
                      RELAY_SCAN_RATE, RELAY_ODOM_RATE)

    # ------------------------------------------------------------------
    def _ensure_head_to_camera(self, args, timeout=3.0):
        """頭とカメラの間の TF が無ければ、このノードのバッファにだけ入れる.

        head_link -> camera_link は PC の launch/decompress.launch が出している
        (画像を PC で処理するとき)。ロボットで処理するときは decompress.launch を
        立てない (画像が回線を流れる) ので、同じ値をここで補う (TF としては
        流さない)。
        """
        parent, child = args.head_frame, args.camera_frame
        try:
            self.tf_buffer.lookup_transform(parent, child, rospy.Time(0),
                                            rospy.Duration(timeout))
            return
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException):
            pass
        from geometry_msgs.msg import TransformStamped
        x, y, z, qx, qy, qz, qw = args.head_to_camera
        t = TransformStamped()
        t.header.frame_id, t.child_frame_id = parent, child
        t.transform.translation.x = x
        t.transform.translation.y = y
        t.transform.translation.z = z
        t.transform.rotation.x = qx
        t.transform.rotation.y = qy
        t.transform.rotation.z = qz
        t.transform.rotation.w = qw
        self.tf_buffer.set_transform_static(t, 'robot_perception')
        rospy.loginfo('[robot-perception] TF (%s -> %s) が無いので、'
                      'decompress.launch と同じ値をこのノードの中だけで使います。',
                      parent, child)

    def _start_watcher(self, args):
        model = os.path.expanduser(args.multi_person_model or '')
        if not model or args.multi_person_model == 'none':
            return
        if not os.path.exists(model):
            rospy.logwarn('[robot-perception] 見張りのモデル %s が無いため、見張り'
                          'なしで動かします。', model)
            return
        from aero_demo.multi_person_watcher import MultiPersonWatcher
        self.watcher = MultiPersonWatcher(model)
        self.watcher.watcher.detect(np.zeros((480, 640, 3), np.uint8))
        self.estimator.keep_spare()
        threading.Thread(target=self._watch_loop, daemon=True).start()

    def _watch_loop(self):
        while not rospy.is_shutdown():
            self._watch_event.wait(0.5)
            self._watch_event.clear()
            with self._lock:
                job, self._watch_input = self._watch_input, None
            if job is None:
                continue
            stamp, color, depth_m, intrinsics, c2b, odom, robot = job
            try:
                people = self.watcher.detect(color, depth_m, intrinsics, c2b,
                                             odom, robot)
            except Exception as exc:  # noqa: BLE001
                rospy.logwarn_throttle(5.0, '[robot-perception] 見張りで例外 '
                                       '(%r)', exc)
                continue
            with self._lock:
                self._watch_result = (people, stamp, color.shape[1],
                                      color.shape[0])

    # ------------------------------------------------------------------
    def _on_control(self, msg):
        try:
            control = json.loads(msg.data)
        except ValueError:
            return
        with self._lock:
            self._control = control

    def _on_info(self, msg):
        self._latest_info = msg

    def _on_color(self, msg):
        with self._lock:
            self._colors.append(msg)
        self._pair_event.set()

    def _on_depth(self, msg):
        with self._lock:
            self._depths.append(msg)
        self._pair_event.set()

    def _take_pair(self):
        """まだ使っていないカラーと深度の組のうち、時刻の差が最も小さいもの
        (差が ``PAIR_TOLERANCE`` 以内なら新しい方を優先) を取り出す."""
        with self._lock:
            best = None
            for color in self._colors:
                tc = color.header.stamp.to_sec()
                if self._last_color_stamp is not None and \
                        tc <= self._last_color_stamp:
                    continue
                for depth in self._depths:
                    dt = abs(depth.header.stamp.to_sec() - tc)
                    if dt > PAIR_SLOP:
                        continue
                    key = (dt > PAIR_TOLERANCE, dt if dt > PAIR_TOLERANCE
                           else 0.0, -tc)
                    if best is None or key < best[0]:
                        best = (key, color, depth, dt)
            if best is None:
                return None
            self._last_color_stamp = best[1].header.stamp.to_sec()
            return best[1], best[2], best[3]

    def _lookup(self, target, source, stamp):
        """``stamp`` で (少しだけ待って) 引き、だめなら待たずに最新で引く."""
        for when, wait in ((stamp, 0.05), (rospy.Time(0), 0.0)):
            try:
                return transform_to_matrix(self.tf_buffer.lookup_transform(
                    target, source, when, rospy.Duration(wait)).transform)
            except (tf2_ros.LookupException, tf2_ros.ConnectivityException,
                    tf2_ros.ExtrapolationException):
                continue
        return None

    def _robot_position(self, control):
        m = self._lookup(self.args.base_frame, self.args.robot_hand_frame,
                         rospy.Time(0))
        if m is not None:
            return m[:3, 3]
        fallback = control.get('robot_position')
        return (None if fallback is None
                else np.asarray(fallback, dtype=np.float64))

    def _worker(self):
        period = 1.0 / self.args.max_rate if self.args.max_rate > 0 else 0.0
        last_start = 0.0
        while not rospy.is_shutdown():
            self._pair_event.wait(0.5)
            self._pair_event.clear()
            wait = last_start + period - time.time()
            if wait > 0:
                time.sleep(wait)
            pair = self._take_pair()
            if pair is None:
                continue
            with self._lock:
                control = self._control
            last_start = time.time()
            try:
                self._process(pair[0], pair[1], control, pair[2])
            except Exception as exc:  # noqa: BLE001  (1 組の失敗で止めない)
                rospy.logwarn_throttle(5.0, '[robot-perception] 処理で例外 (%r)',
                                       exc)

    def _decode_color(self, msg):
        if isinstance(msg, CompressedImage):
            return cv2.imdecode(np.frombuffer(msg.data, np.uint8),
                                cv2.IMREAD_COLOR)
        return imgmsg_to_ndarray(msg, desired_encoding='bgr8')

    def _process(self, color_msg, depth_msg, control, pair_dt):
        t0 = time.time()
        header = color_msg.header
        color = self._decode_color(color_msg)
        if control.get('busy'):
            # PC が計画中は検出を休む (表示用の画像だけ出す)。
            self._publish_overlay(header, color, None, None)
            return
        info = self._latest_info
        if info is None:
            rospy.logwarn_throttle(5.0, '[robot-perception] %s をまだ受信して'
                                   'いません。', self.args.camera_info_topic)
            return
        reset = control.get('reset', 0)
        if self._reset_seen is not None and reset != self._reset_seen:
            self.estimator.reset_tracking()
        self._reset_seen = reset

        depth_m = PeoplePoseEstimator.depth_to_meters(
            imgmsg_to_ndarray(depth_msg), encoding=depth_msg.encoding)
        intrinsics = CameraIntrinsics.from_matrix(info.K)
        # lookup_camera_to_base (PC 用) は 0.2 秒ずつ 2 回待つので、TF が無いと
        # 1 組に 0.4 秒かかる。ここでは短く待ち、だめなら最新の値を使う。
        c2b = self._lookup(self.args.base_frame, header.frame_id,
                           header.stamp)
        if c2b is None:
            rospy.logwarn_throttle(
                5.0, '[robot-perception] TF (%s -> %s) が引けないため、手・見張り'
                'を回さず骨格はカメラ座標で送ります。', header.frame_id,
                self.args.base_frame)
        odom = self._lookup(ODOM_FRAME, self.args.base_frame, header.stamp)
        far_masked = PeoplePoseEstimator.mask_far_pixels(
            color, depth_m, self.args.far_mask_depth)

        view = control.get('view')
        if view is not None:
            view = dict(keep=view.get('keep'),
                        boxes=[tuple(b) for b in view.get('boxes') or []])
        watch = None
        if self.watcher is not None and c2b is not None:
            # 差し出しを確定した後 (見る人を変えない) は、見張りは塗る範囲の
            # 更新だけなので WATCH_RATE_LOCKED Hz に間引き、CPU を Holistic・
            # Hands (手の追従) に回す。確定するまでは毎組回す (間引くと見渡しで
            # 横の人を見つけるのが遅れる: 合成の scene1 で 3 Hz・5 Hz とも悪化)。
            now = time.time()
            submit = (not control.get('watch_locked')
                      or now - self._last_watch_submit >= 1.0 / WATCH_RATE_LOCKED)
            robot = self._robot_position(control) if submit else None
            with self._lock:
                if submit:
                    self._watch_input = (header.stamp.to_sec(), far_masked,
                                         depth_m, intrinsics, c2b, odom,
                                         robot)
                    self._last_watch_submit = now
                watch, self._watch_result = self._watch_result, None
            if submit:
                self._watch_event.set()

        detect_color = unmask_target(far_masked, color, view)
        people, joints_2d = self.estimator.estimate_3d(
            detect_color, depth_m, intrinsics, output_transform=c2b,
            mask=view)
        hands = None
        if control.get('hands') and c2b is not None:
            hands = self.estimator.estimate_hands_3d(
                detect_color, depth_m, intrinsics, output_transform=c2b,
                mask=view)
        proc_ms = 1e3 * (time.time() - t0)
        self._seq += 1
        payload = rp.frame_payload(
            (header.stamp.secs, header.stamp.nsecs), header.frame_id,
            color.shape[1], color.shape[0], intrinsics, c2b, odom, people,
            joints_2d, hands, watch=watch, proc_ms=proc_ms, seq=self._seq,
            code=self._code if self._seq % rp.CODE_EVERY == 1 else None)
        payload['pair_dt'] = round(pair_dt, 4)
        data = rp.encode(payload)
        self.frames_pub.publish(UInt8MultiArray(data=data))
        self._publish_overlay(header, color, joints_2d, view)
        self._log_rate(len(data), proc_ms, header.stamp)

    def _log_rate(self, nbytes, proc_ms, stamp):
        now = time.time()
        if self._rate_log and now - self._rate_log[-1][0] > 1.0:
            self._rate_log = []  # 計画中で休んだ間は数えない
        self._rate_log.append((now, nbytes, proc_ms))
        if now - self._rate_log[0][0] < 10.0:
            return
        n = len(self._rate_log)
        span = now - self._rate_log[0][0]
        age = (rospy.Time.now() - stamp).to_sec()
        rospy.loginfo('[robot-perception] %.1f 組/秒、処理 %.0f ms (中央)、'
                      '%.1f kB/組 (%.3f Mbit/s)、送った時点の画像の古さ %.2f 秒',
                      (n - 1) / span,
                      sorted(p for _, _, p in self._rate_log)[n // 2],
                      sum(b for _, b, _ in self._rate_log) / n / 1e3,
                      sum(b for _, b, _ in self._rate_log) * 8 / span / 1e6,
                      age)
        self._rate_log = []

    def _publish_overlay(self, header, color, joints_2d, view):
        """表示用の小さな JPEG (骨格の点・塗る範囲の枠)."""
        rate = OVERLAY_RATE
        now = time.time()
        if (rate <= 0 or now - self._last_overlay < 1.0 / rate
                or self.overlay_pub.get_num_connections() == 0):
            return
        self._last_overlay = now
        h, w = color.shape[:2]
        scale = float(OVERLAY_WIDTH) / w
        image = cv2.resize(color, (OVERLAY_WIDTH,
                                   int(round(h * scale))),
                           interpolation=cv2.INTER_AREA)
        if view:
            boxes = [(b, (160, 160, 160)) for b in view.get('boxes') or []]
            if view.get('keep') is not None:
                boxes.append((view['keep'], (0, 220, 0)))
            for box, bgr in boxes:
                x0, y0, x1, y1 = [int(round(v * scale)) for v in box]
                cv2.rectangle(image, (x0, y0), (x1, y1), bgr, 1)
        for person in joints_2d or []:
            for j in person:
                if j['score'] < 0:
                    continue
                hand = 'Hand' in j['limb']
                cv2.circle(image, (int(j['x'] * scale), int(j['y'] * scale)),
                           1 if hand else 2,
                           (0, 220, 255) if hand else (0, 255, 0), -1)
        ok, buf = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY,
                                               OVERLAY_QUALITY])
        if ok:
            msg = CompressedImage(format='jpeg', data=buf.tobytes())
            msg.header = header
            self.overlay_pub.publish(msg)

    # ------------------------------------------------------------------
    # PC 向けの /tf・/scan

    def _on_tf_relay(self, msg):
        if self.relay_tf_pub.get_num_connections() == 0:
            return
        now = time.time()
        period = 1.0 / RELAY_TF_RATE
        out = []
        for transform in msg.transforms:
            parent = transform.header.frame_id.lstrip('/')
            child = transform.child_frame_id.lstrip('/')
            if (parent, child) in RELAY_TF_EVERY:
                out.append(transform)
                continue
            key = parent + '>' + child
            if RELAY_TF_DROP.search(key):
                continue
            if now - self._relay_tf_last.get(key, 0.0) >= period:
                self._relay_tf_last[key] = now
                out.append(transform)
        if out:
            self.relay_tf_pub.publish(TFMessage(transforms=out))

    def _relay_due(self, name, rate, pub):
        """``name`` の出し直しを今行うか (``rate`` Hz に間引く、購読者がいるときだけ)。"""
        now = time.time()
        if (now - self._relay_last[name] < 1.0 / rate
                or pub.get_num_connections() == 0):
            return False
        self._relay_last[name] = now
        return True

    def _on_scan_relay(self, msg):
        if self._relay_due('scan', RELAY_SCAN_RATE,
                           self.relay_scan_pub):
            msg = copy.copy(msg)
            msg.intensities = []
            self.relay_scan_pub.publish(msg)

    def _on_odom_relay(self, msg):
        if self._relay_due('odom', RELAY_ODOM_RATE,
                           self.relay_odom_pub):
            self.relay_odom_pub.publish(msg)


def build_arg_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--color-topic', default='/camera/color/image_raw/compressed',
                   help='CompressedImage (…/compressed) か Image。ロボット内で生の'
                        '画像を購読すると 1 コアの約 4 割を使うので JPEG を既定に。')
    p.add_argument('--depth-topic', default='/camera/depth/image_raw')
    p.add_argument('--camera-info-topic', default='/camera/color/camera_info')
    p.add_argument('--base-frame', default='base_link')
    p.add_argument('--head-frame', default='head_link')
    p.add_argument('--camera-frame', default='camera_link')
    p.add_argument('--head-to-camera', type=float, nargs=7,
                   metavar=('X', 'Y', 'Z', 'QX', 'QY', 'QZ', 'QW'),
                   default=[0.02918, 0.00703, 0.19434,
                            -0.004963, -0.024023, 0.012764, 0.999618],
                   help='TF (head_link -> camera_link) が無いときに使う値 '
                        '(launch/decompress.launch の head_to_camera_link と同じ)。')
    p.add_argument('--robot-hand-frame', default='r_eef_grasp_link')
    p.add_argument('--max-rate', type=float, default=10.0,
                   help='処理する組の数の上限 [Hz] (CPU の使いすぎを抑える)。')
    p.add_argument('--multi-person-model',
                   default='~/.mediapipe/models/pose_landmarker_lite.task',
                   help='見張りの PoseLandmarker のモデル (none で見張りなし)。')
    p.add_argument('--far-mask-depth', type=float, default=2.5)
    # PeoplePoseEstimator (run_camera_pipeline_test.py と同じ既定値)
    p.add_argument('--min-detection-confidence', type=float, default=0.5)
    p.add_argument('--min-tracking-confidence', type=float, default=0.5)
    p.add_argument('--min-visibility', type=float, default=0.5)
    p.add_argument('--min-joints', type=int, default=6)
    p.add_argument('--max-z-diff', type=float, default=1.0)
    p.add_argument('--min-body-size', type=float, default=0.3)
    p.add_argument('--max-body-size', type=float, default=2.5)
    p.add_argument('--max-limb-length', type=float, default=0.7)
    p.add_argument('--max-hand-segment-length', type=float, default=0.12)
    p.add_argument('--max-hand-reach', type=float, default=0.22)
    p.add_argument('--depth-patch-size', type=int, default=3)
    return p


def main():
    args = build_arg_parser().parse_args(rospy.myargv()[1:])
    rospy.init_node('robot_perception')
    RobotPerceptionNode(args)
    rospy.spin()


if __name__ == '__main__':
    main()
