#!/usr/bin/env python3
# -*- coding:utf-8 -*-

"""ROS non-dependent people pose estimation with MediaPipe.

BGR 画像 (と深度) から人物の 2D/3D 関節位置を求める。
"""

import logging
import math
import threading
import time

import cv2
import numpy as np
import mediapipe as mp

from aero_demo.palm_plane import PLANE_LANDMARKS as PALM_LANDMARKS
from aero_demo.palm_plane import THUMB_LANDMARKS
from aero_demo.people_pose_types import CameraIntrinsics
from aero_demo.people_pose_types import HAND_SEQUENCE, INDEX2LIMBNAME

__all__ = ['CameraIntrinsics', 'FAR_MASK_DEPTH', 'PeoplePoseEstimator']

logger = logging.getLogger(__name__)

# estimate_hands_3d で検出する手の最大数。
MAX_NUM_HANDS = 2
# 実機ではこれ [m] より遠い画素を塗ってから見張り・骨格・手を検出する
# (``mask_far_pixels``、後ろの人だかりを見ない)。実機の差し出し 40 回では、
# 体幹はどれもロボットから 2.2 m 以内だった。
FAR_MASK_DEPTH = 2.5


class PeoplePoseEstimator(object):
    """MediaPipe による人物姿勢推定 (ROS 非依存).

    既定値は run_camera_pipeline_test.py の既定と同じ。

    Examples
    --------
    >>> estimator = PeoplePoseEstimator()
    >>> joints = estimator.estimate(bgr_img)                  # 2D
    >>> people, joints = estimator.estimate_3d(bgr_img, depth_m, intr)  # 3D
    >>> people[0]  # {'Neck': [x, y, z], 'RShoulder': [x, y, z], ...}
    >>> estimator.close()
    """

    index2limbname = INDEX2LIMBNAME
    hand_sequence = HAND_SEQUENCE

    # 腕・脚の (近位, 遠位) 関節ペア。長すぎる区間は遠位側を落とす。
    _LIMB_CHAINS = [
        ('RShoulder', 'RElbow'), ('RElbow', 'RWrist'),
        ('LShoulder', 'LElbow'), ('LElbow', 'LWrist'),
        ('RHip', 'RKnee'), ('RKnee', 'RAnkle'),
        ('LHip', 'LKnee'), ('LKnee', 'LAnkle'),
    ]

    # 手・前腕に隠れて深度が手前に飛びやすい体幹の関節と、
    # 深度を補う相手 (反対側の同じ関節, 同じ側のもう一方の体幹関節)。
    _TORSO_JOINT_PARTNERS = {
        'RHip': ('LHip', 'RShoulder'),
        'LHip': ('RHip', 'LShoulder'),
        'RShoulder': ('LShoulder', 'RHip'),
        'LShoulder': ('RShoulder', 'LHip'),
    }

    mp_indices = {
        "Nose": 0,
        "RShoulder": 12,
        "RElbow": 14,
        "RWrist": 16,
        "LShoulder": 11,
        "LElbow": 13,
        "LWrist": 15,
        "RHip": 24,
        "RKnee": 26,
        "RAnkle": 28,
        "LHip": 23,
        "LKnee": 25,
        "LAnkle": 27,
        "REye": 5,
        "LEye": 2,
        "REar": 8,
        "LEar": 7,
    }

    def __init__(self,
                 use_hand=True,
                 min_detection_confidence=0.5,
                 min_tracking_confidence=0.5,
                 min_visibility=0.5,
                 min_joints=6,
                 max_z_diff=1.0,
                 min_body_size=0.3,
                 max_body_size=2.5,
                 max_limb_length=0.7,
                 max_hand_segment_length=0.12,
                 max_hand_reach=0.22,
                 max_hand_wrist_offset=0.08,
                 depth_patch_size=3,
                 occlusion_radius=0.06,
                 occlusion_depth_tolerance=0.10,
                 history_duration=1.0,
                 history_distance=1.0):
        """
        Parameters
        ----------
        use_hand : bool
            True なら Holistic を使い手のランドマークも推定する。
        min_visibility : float
            この値以下の visibility の関節は無効 (score=-1)。
        max_z_diff, min_body_size, max_body_size : float
            人物判定に使う奥行きのばらつき・関節 bbox 対角線長の範囲 [m]。
        max_limb_length, max_hand_segment_length, max_hand_reach : float
            これより長い四肢/指の区間・手首からの距離は遠位側を捨てる [m]。
        max_hand_wrist_offset : float
            Pose の手首と Hand の手首 (Hand0) がこれ以上ずれたら手全体を捨てる [m]。
        depth_patch_size : int
            深度を取る近傍の一辺 [px] (有効画素の中央値)。
        occlusion_radius, occlusion_depth_tolerance : float
            体幹の関節 (肩・腰) が画像上で手・前腕からこの距離 [m] (その深度
            での画素数に換算) 以内にあり、深度も手・前腕と
            ``occlusion_depth_tolerance`` [m] 以内なら、手の深度を拾ったと
            みなして他の体幹の関節から深度を補う。``occlusion_radius`` が
            0 以下なら補正しない。
        history_duration, history_distance : float
            直近の検出位置付近 [m] を一定時間 [s] 人物として信頼する。
        """
        self.use_hand = use_hand
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self.min_visibility = min_visibility
        self.min_joints = min_joints
        self.max_z_diff = max_z_diff
        self.min_body_size = min_body_size
        self.max_body_size = max_body_size
        self.max_limb_length = max_limb_length
        self.max_hand_segment_length = max_hand_segment_length
        self.max_hand_reach = max_hand_reach
        self.max_hand_wrist_offset = max_hand_wrist_offset
        self.depth_patch_size = max(1, int(depth_patch_size))
        self.occlusion_radius = occlusion_radius
        self.occlusion_depth_tolerance = occlusion_depth_tolerance
        self.history_duration = history_duration
        self.history_distance = history_distance
        self.recent_human_positions = []

        # Initialize MediaPipe Solutions
        if self.use_hand:
            self.holistic = mp.solutions.holistic.Holistic(
                min_detection_confidence=self.min_detection_confidence,
                min_tracking_confidence=self.min_tracking_confidence
            )
            self.pose = None
        else:
            self.holistic = None
            self.pose = mp.solutions.pose.Pose(
                model_complexity=0,
                min_detection_confidence=self.min_detection_confidence,
                min_tracking_confidence=self.min_tracking_confidence
            )
        # 手だけの検出 (estimate_hands_3d) は必要になったときに作る。
        self.hands = None
        # reset_tracking で差し替える予備 (keep_spare で有効)。
        self._spare = None
        self._spare_thread = None
        self._keep_spare = False

    def keep_spare(self, enabled=True):
        """``reset_tracking`` 用の予備を常に 1 つ持つ (複数人の見張りで使う)."""
        self._keep_spare = bool(enabled)
        if self._keep_spare:
            self.prepare_spare()

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------
    def close(self):
        if self.use_hand:
            if self.holistic is not None:
                self.holistic.close()
                self.holistic = None
        else:
            if self.pose is not None:
                self.pose.close()
                self.pose = None
        if self.hands is not None:
            self.hands.close()
            self.hands = None
        self._keep_spare = False
        if self._spare_thread is not None:
            self._spare_thread.join()
        if self._spare is not None:
            self._spare.close()
            self._spare = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    # ------------------------------------------------------------------
    # 2D estimation
    # ------------------------------------------------------------------
    def _new_tracker(self):
        if self.use_hand:
            return mp.solutions.holistic.Holistic(
                min_detection_confidence=self.min_detection_confidence,
                min_tracking_confidence=self.min_tracking_confidence)
        return mp.solutions.pose.Pose(
            model_complexity=0,
            min_detection_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence)

    def prepare_spare(self):
        """``reset_tracking`` で差し替える予備を裏で作り始める.

        作るのに約 80 ms かかるので、切り替えのフレームで待たないようにする。
        """
        if self._spare_thread is not None or self._spare is not None:
            return

        def build():
            self._spare = self._new_tracker()
            self._spare_thread = None
        self._spare_thread = threading.Thread(target=build, daemon=True)
        self._spare_thread.start()

    def reset_tracking(self):
        """Holistic の追跡状態を捨てる (見る人を切り替えたとき).

        MediaPipe の追跡モードは前のフレームの骨格の周りだけを探すので、
        見る人を変える前に作り直す。``prepare_spare`` で予備ができていれば
        差し替えるだけ (古い方は裏で閉じ、次の予備を作る)。Hands
        (``estimate_hands_3d``) は作り直さない (ほかの人は塗るので追わない)。
        """
        spare, self._spare = self._spare, None
        if spare is None:
            spare = self._new_tracker()
        old = self.holistic if self.use_hand else self.pose
        if self.use_hand:
            self.holistic = spare
        else:
            self.pose = spare
        if old is not None:
            threading.Thread(target=old.close, daemon=True).start()
        self.recent_human_positions = []
        if self._keep_spare:
            self.prepare_spare()

    @staticmethod
    def _crop(bgr_img, roi):
        """``roi`` = (x0, y0, x1, y1) [px] で切り出した画像と左上の座標を返す."""
        if roi is None:
            return bgr_img, 0, 0
        h, w = bgr_img.shape[:2]
        x0 = int(max(0, min(w - 1, math.floor(roi[0]))))
        y0 = int(max(0, min(h - 1, math.floor(roi[1]))))
        x1 = int(max(x0 + 1, min(w, math.ceil(roi[2]))))
        y1 = int(max(y0 + 1, min(h, math.ceil(roi[3]))))
        return bgr_img[y0:y1, x0:x1], x0, y0

    @staticmethod
    def _masked(bgr_img, mask):
        """``mask`` = dict(keep=bbox, boxes=[bbox, ...]) の ``boxes`` を黒く塗る.

        ``keep`` の中は塗らない (人が重なっても見る人は隠さない)。``boxes`` が
        空なら元の画像をそのまま返す (1 人のときは今までと同じ入力)。
        """
        if not mask or not mask.get('boxes'):
            return bgr_img
        h, w = bgr_img.shape[:2]

        def clip(box):
            x0, y0, x1, y1 = box
            return (int(max(0, math.floor(y0))), int(min(h, math.ceil(y1))),
                    int(max(0, math.floor(x0))), int(min(w, math.ceil(x1))))
        img = bgr_img.copy()
        for box in mask['boxes']:
            y0, y1, x0, x1 = clip(box)
            img[y0:y1, x0:x1] = 0
        if mask.get('keep') is not None:
            y0, y1, x0, x1 = clip(mask['keep'])
            img[y0:y1, x0:x1] = bgr_img[y0:y1, x0:x1]
        return img

    def estimate(self, bgr_img, roi=None, mask=None):
        """BGR 画像から画像座標の関節位置を推定する.

        ``roi`` (x0, y0, x1, y1) [px] を渡すとその範囲だけを推定に使う
        (返す座標は元の画像のまま)。``mask`` (``_masked``) を渡すとほかの人を
        塗ってから推定する。複数人のときに見る人を決めるのに使う。

        Returns
        -------
        list of list of dict
            人物ごとに dict(limb=str, x=float, y=float, score=float) のリスト。
            score が負の関節は未検出。
        """
        crop, ox, oy = self._crop(self._masked(bgr_img, mask), roi)
        joints = self._estimate_full(crop)
        if ox or oy:
            for person in joints:
                for joint in person:
                    if joint['score'] >= 0:
                        joint['x'] += ox
                        joint['y'] += oy
        return joints

    def _estimate_full(self, bgr_img):
        h, w, _ = bgr_img.shape
        rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)

        if self.use_hand:
            results = self.holistic.process(rgb_img)
            pose_landmarks = results.pose_landmarks
            left_hand_landmarks = results.left_hand_landmarks
            right_hand_landmarks = results.right_hand_landmarks
        else:
            results = self.pose.process(rgb_img)
            pose_landmarks = results.pose_landmarks
            left_hand_landmarks = None
            right_hand_landmarks = None

        if not pose_landmarks:
            return []

        people_joint_positions = []
        person_joint_positions = []
        landmarks = pose_landmarks.landmark

        for limb_name in self.index2limbname:
            if limb_name == "Bkg":
                person_joint_positions.append(
                    dict(limb=limb_name, x=0, y=0, score=-1))
            elif limb_name == "Neck":
                l_sh = landmarks[11]
                r_sh = landmarks[12]
                score = min(l_sh.visibility, r_sh.visibility)
                if score > self.min_visibility:
                    person_joint_positions.append(dict(
                        limb=limb_name,
                        x=(l_sh.x + r_sh.x) / 2.0 * w,
                        y=(l_sh.y + r_sh.y) / 2.0 * h,
                        score=score
                    ))
                else:
                    person_joint_positions.append(
                        dict(limb=limb_name, x=0, y=0, score=-1))
            else:
                idx = self.mp_indices[limb_name]
                lm = landmarks[idx]
                if lm.visibility > self.min_visibility:
                    person_joint_positions.append(dict(
                        limb=limb_name,
                        x=lm.x * w,
                        y=lm.y * h,
                        score=lm.visibility
                    ))
                else:
                    person_joint_positions.append(
                        dict(limb=limb_name, x=0, y=0, score=-1))

        if self.use_hand:
            person_joint_positions.extend(
                self._hand_joint_positions("RHand", right_hand_landmarks, w, h))
            person_joint_positions.extend(
                self._hand_joint_positions("LHand", left_hand_landmarks, w, h))

        people_joint_positions.append(person_joint_positions)
        return people_joint_positions

    def _hand_joint_positions(self, prefix, hand_landmarks, w, h):
        joint_positions = []
        if hand_landmarks:
            for idx, lm in enumerate(hand_landmarks.landmark):
                # z は手首を原点とする MediaPipe の推定深度 (x と同じ縮尺)。
                joint_positions.append(dict(
                    limb="{}{}".format(prefix, idx),
                    x=lm.x * w,
                    y=lm.y * h,
                    z=lm.z * w,
                    score=1.0
                ))
        else:
            for idx in range(21):
                joint_positions.append(
                    dict(limb="{}{}".format(prefix, idx), x=0, y=0, score=-1))
        return joint_positions

    # ------------------------------------------------------------------
    # 3D estimation
    # ------------------------------------------------------------------
    @staticmethod
    def depth_to_meters(depth_img, encoding='32FC1'):
        """深度画像をメートル単位の float32 画像へ変換するユーティリティ."""
        if encoding == '16UC1':
            return np.asarray(depth_img, dtype=np.float32) / 1000.0
        elif encoding == '32FC1':
            return np.asarray(depth_img, dtype=np.float32)
        raise ValueError('Unsupported depth encoding: {}'.format(encoding))

    @staticmethod
    def mask_far_pixels(bgr_img, depth_m, max_depth, keep_margin=0.03,
                        step=4):
        """深度が ``max_depth`` [m] より遠い画素を黒く塗った画像を返す.

        後ろの人だかりを骨格・手の検出に見せないため。深度の無い画素 (0・NaN)
        は人の縁や髪で抜けやすいので塗らない。近い画素から画像の幅の
        ``keep_margin`` 倍以内も塗らない: 指などの細い所は深度が背景の値に
        なりやすく、そのまま塗ると手が欠けて MediaPipe Hands が手を見つけ
        なくなる (10/15 試行1 の bag で 27/54 → 0/54 フレーム。幅 3% の余白で
        38/54)。速さのため ``step`` 画素おきの粗い格子で求めて広げる。
        ``max_depth`` が None か 0 以下、または深度とカラーの大きさが違えば
        元の画像をそのまま返す。
        """
        if (max_depth is None or max_depth <= 0 or depth_m is None
                or depth_m.shape[:2] != bgr_img.shape[:2]):
            return bgr_img
        h, w = depth_m.shape[:2]
        coarse = depth_m[::step, ::step]
        valid = np.isfinite(coarse) & (coarse > 0)
        far = valid & (coarse > max_depth)
        if not far.any():
            return bgr_img
        radius = int(round(keep_margin * w / step))
        if radius > 0:
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
            near = cv2.dilate((valid & ~far).astype(np.uint8),
                              kernel).astype(bool)
            far &= ~near
            if not far.any():
                return bgr_img
        keep = cv2.resize((~far).astype(np.uint8), (w, h),
                          interpolation=cv2.INTER_NEAREST)
        return cv2.bitwise_and(bgr_img, bgr_img, mask=keep)

    def estimate_3d(self, bgr_img, depth_img, intrinsics,
                    output_transform=None, roi=None, mask=None):
        """深度画像 [m] とカメラ内部パラメータから 3 次元姿勢を求める.

        output_transform (4x4 行列か callable) を渡すと返す点をその座標系へ
        変換する。フィルタはカメラ座標系のまま行う。``roi``・``mask`` は
        ``estimate`` と同じ。

        Returns
        -------
        (list of dict, list of list of dict)
            人物ごとの {関節名: [x, y, z]} (検出できた関節のみ) と 2D 関節位置。
        """
        people_joint_positions = self.estimate(bgr_img, roi=roi, mask=mask)

        people = []
        current_time = time.time()
        self.recent_human_positions = [
            (t, p) for t, p in self.recent_human_positions
            if current_time - t < self.history_duration]

        for person_joint_positions in people_joint_positions:
            positions = self._to_joint_positions(
                person_joint_positions, depth_img, intrinsics)

            neck_pos = positions.get("Neck", positions.get("Nose"))
            if neck_pos is None:
                continue

            if not self._is_valid_person(positions, neck_pos):
                continue

            # 履歴はカメラ座標系のまま保持する (フィルタと同じ座標系)
            self.recent_human_positions.append((current_time, neck_pos))
            if output_transform is not None:
                positions = self._apply_transform(positions, output_transform)
            people.append({name: [float(v) for v in p]
                           for name, p in positions.items()})

        return people, people_joint_positions

    def estimate_hands_3d(self, bgr_img, depth_img, intrinsics,
                          output_transform=None, roi=None, mask=None):
        """体を使わず MediaPipe Hands で手だけを検出する (体が画角外でも使える).

        ``roi`` (x0, y0, x1, y1) [px] を渡すとその範囲の手だけを探す (座標は
        元の画像のまま)。``mask`` は ``estimate`` と同じ (ほかの人の手を拾わない)。

        Returns
        -------
        list of dict
            手ごとに ``side`` ('R'/'L'、人物自身の左右)、``score``、
            ``positions`` ({side}Hand0..20 -> [x, y, z]、深度が取れた点のみ)、
            ``pixels`` (同じ名前 -> [u, v]、全 21 点)、``model_positions``
            (MediaPipe の推定深度で作った掌の点 ``{side}PalmModel{i}``、
            ``_model_palm_points`` を参照)。
        """
        if self.hands is None:
            self.hands = mp.solutions.hands.Hands(
                max_num_hands=MAX_NUM_HANDS,
                min_detection_confidence=self.min_detection_confidence,
                min_tracking_confidence=self.min_tracking_confidence)
        crop, ox, oy = self._crop(self._masked(bgr_img, mask), roi)
        h, w, _ = crop.shape
        results = self.hands.process(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        if not results.multi_hand_landmarks:
            return []
        hands = []
        for landmarks, handedness in zip(results.multi_hand_landmarks,
                                         results.multi_handedness):
            classification = handedness.classification[0]
            # handedness は自撮り (左右反転) 前提なので逆にする。
            side = 'R' if classification.label == 'Left' else 'L'
            joints_2d = self._hand_joint_positions(
                '{}Hand'.format(side), landmarks, w, h)
            for joint_pos in joints_2d:
                joint_pos['x'] += ox
                joint_pos['y'] += oy
            positions = {}
            for joint_pos in joints_2d:
                if not (0 <= joint_pos['y'] < depth_img.shape[0]
                        and 0 <= joint_pos['x'] < depth_img.shape[1]):
                    continue
                z = self._sample_depth(
                    depth_img, int(joint_pos['x']), int(joint_pos['y']))
                if z is None:
                    continue
                x = (joint_pos['x'] - intrinsics.cx) * z / intrinsics.fx
                y = (joint_pos['y'] - intrinsics.cy) * z / intrinsics.fy
                positions[joint_pos['limb']] = np.array([x, y, z])
            positions = self._prune_implausible_hand_landmarks(positions)
            # 手を真横から見ると深度の掌の点が一直線に並び平面が作れない。
            model_positions = self._model_palm_points(
                positions,
                {j['limb']: (j['x'], j['y']) for j in joints_2d},
                {j['limb']: j['z'] for j in joints_2d}, intrinsics)
            if output_transform is not None:
                positions = self._apply_transform(positions, output_transform)
                model_positions = self._apply_transform(
                    model_positions, output_transform)
            hands.append(dict(
                side=side, score=float(classification.score),
                positions={name: [float(v) for v in p]
                           for name, p in positions.items()},
                model_positions={name: [float(v) for v in p]
                                 for name, p in model_positions.items()},
                pixels={joint_pos['limb']: [float(joint_pos['x']),
                                            float(joint_pos['y'])]
                        for joint_pos in joints_2d}))
        return hands

    def _sample_depth(self, depth_img, u, v):
        """(u, v) 近傍の有効な深度の中央値を返す (無ければ None)."""
        half = self.depth_patch_size // 2
        top = max(0, v - half)
        bottom = min(depth_img.shape[0], v + half + 1)
        left = max(0, u - half)
        right = min(depth_img.shape[1], u + half + 1)
        patch = depth_img[top:bottom, left:right]
        valid = patch[np.isfinite(patch) & (patch > 0)]
        if valid.size == 0:
            return None
        return float(np.median(valid))

    def _to_joint_positions(self, person_joint_positions, depth_img, intrinsics):
        """検出できた関節だけを持つ ``{limb_name: (3,) ndarray}`` を作る."""
        positions = {}
        pixels = {}
        model_depths = {}
        no_depth = []  # 画素は取れたが周りに有効な深度が無い関節
        for joint_pos in person_joint_positions:
            if joint_pos['score'] < 0:
                continue
            if not (0 <= joint_pos['y'] < depth_img.shape[0]
                    and 0 <= joint_pos['x'] < depth_img.shape[1]):
                continue
            pixels[joint_pos['limb']] = np.array(
                [joint_pos['x'], joint_pos['y']], dtype=np.float64)
            if 'z' in joint_pos:
                model_depths[joint_pos['limb']] = joint_pos['z']
            z = self._sample_depth(
                depth_img, int(joint_pos['x']), int(joint_pos['y']))
            if z is None:
                no_depth.append(joint_pos['limb'])
                continue
            x = (joint_pos['x'] - intrinsics.cx) * z / intrinsics.fx
            y = (joint_pos['y'] - intrinsics.cy) * z / intrinsics.fy
            positions[joint_pos['limb']] = np.array([x, y, z], dtype=np.float64)
        # 腰→膝の長さで膝を落とす前に、手の深度を拾った体幹の関節を直し、
        # 深度が抜けた体幹の関節を補う。
        positions = self._repair_occluded_torso_joints(
            positions, pixels, intrinsics)
        positions = self._fill_missing_torso_depths(
            positions, pixels, intrinsics, no_depth)
        positions = self._prune_implausible_limbs(positions)
        positions = self._prune_implausible_hand_landmarks(positions)
        positions = self._prune_implausible_hand_wrist_offset(positions)
        positions.update(self._model_palm_points(
            positions, pixels, model_depths, intrinsics))
        return positions

    def _model_palm_points(self, positions, pixels, model_depths, intrinsics):
        """MediaPipe の推定深度で作った掌の点 ``{side}PalmModel{i}`` を返す.

        手を縦にして指を斜め下に出すと、カメラの深度では掌の点 (手首と
        指の付け根) がほぼ一直線になり掌の平面が作れない。MediaPipe が
        ランドマークごとに推定する手首からの相対深度 (画素単位) を、
        カメラで測れた掌の点の深度に合わせて [m] に直して使う
        (掌の向きの代わりに使うだけで、深度の点は置き換えない)。
        親指 (``THUMB_LANDMARKS``) の点も同じ縮尺で作る (真横から見た掌の
        表裏を決めるのに使う)。
        """
        if not self.use_hand:
            return {}
        model_points = {}
        for side in ('R', 'L'):
            names = ['{}Hand{}'.format(side, i) for i in PALM_LANDMARKS]
            if not all(name in pixels and name in model_depths
                       for name in names):
                continue
            # 実測の深度 = 基準の深度 * (1 + 相対深度 / fx) から基準を推定する。
            anchors = [positions[name][2]
                       / (1.0 + model_depths[name] / intrinsics.fx)
                       for name in names if name in positions]
            if not anchors:
                continue
            anchor = float(np.median(anchors))
            for i in PALM_LANDMARKS + THUMB_LANDMARKS:
                name = '{}Hand{}'.format(side, i)
                if name not in pixels or name not in model_depths:
                    continue
                z = anchor * (1.0 + model_depths[name] / intrinsics.fx)
                u, v = pixels[name]
                model_points['{}PalmModel{}'.format(side, i)] = np.array([
                    (u - intrinsics.cx) * z / intrinsics.fx,
                    (v - intrinsics.cy) * z / intrinsics.fy, z],
                    dtype=np.float64)
        return model_points

    def _occluder_segments(self, positions, pixels):
        """手・前腕の 2D 線分と深度 ``(p0, p1, z)`` のリスト (カメラ座標系)."""
        bones = [('RElbow', 'RWrist'), ('LElbow', 'LWrist')]
        if self.use_hand:
            for prefix in ('RHand', 'LHand'):
                bones.extend(('{}{}'.format(prefix, a), '{}{}'.format(prefix, b))
                             for a, b in self.hand_sequence)
        segments = []
        for name_a, name_b in bones:
            if name_a not in positions or name_b not in positions:
                continue
            segments.append((pixels[name_a], pixels[name_b],
                             min(positions[name_a][2], positions[name_b][2])))
        return segments

    @staticmethod
    def _pixel_distance_to_segment(point, end_a, end_b):
        along = end_b - end_a
        length_sq = float(np.dot(along, along))
        t = 0.0 if length_sq < 1e-9 else min(1.0, max(
            0.0, float(np.dot(point - end_a, along)) / length_sq))
        return float(np.linalg.norm(point - (end_a + t * along)))

    def _is_occluded_by_hand(self, name, positions, pixels, segments,
                             intrinsics):
        """``name`` の深度が手・前腕の深度を拾っているか."""
        z = positions[name][2]
        for end_a, end_b, segment_z in segments:
            if abs(z - segment_z) > self.occlusion_depth_tolerance:
                continue
            radius_px = intrinsics.fx * self.occlusion_radius / segment_z
            if self._pixel_distance_to_segment(
                    pixels[name], end_a, end_b) <= radius_px:
                return True
        return False

    def _repair_occluded_torso_joints(self, positions, pixels, intrinsics):
        """手・前腕に隠れて深度が手前に飛んだ肩・腰の深度を補う.

        腰の前に手を差し出すと、腰の画素の深度が手の深度になり、腰が
        手の位置 (数十 cm 手前) に出てしまう。その関節は画素の位置は
        そのままに、深度を「同じ側のもう一方の体幹関節 + 反対側の
        同じ組の深度差」(体の左右の線が平行とみなす)、それが無ければ
        反対側の同じ関節の深度で置き換える。どちらも無ければ落とす。
        """
        if self.occlusion_radius <= 0.0:
            return positions
        segments = self._occluder_segments(positions, pixels)
        if not segments:
            return positions
        occluded = [name for name in self._TORSO_JOINT_PARTNERS
                    if name in positions and self._is_occluded_by_hand(
                        name, positions, pixels, segments, intrinsics)]
        if not occluded:
            return positions
        positions = dict(positions)
        for name in occluded:
            z = self._torso_partner_depth(name, positions, occluded)
            if z is None:
                logger.debug("Joint %s dropped: occluded by a hand", name)
                del positions[name]
                continue
            logger.debug("Joint %s depth repaired: %.2fm -> %.2fm "
                         "(occluded by a hand)", name, positions[name][2], z)
            positions[name] = self._back_project(pixels[name], z, intrinsics)
        return positions

    def _fill_missing_torso_depths(self, positions, pixels, intrinsics,
                                   no_depth):
        """画素は取れたが深度が抜けた肩・腰を、ほかの体幹の関節の深度で補う.

        肩・腰の点は体の輪郭の近くにあり、深度カメラの影や縁で周りの深度が
        すべて抜けることがある (保存した骨格の約 5% で片方の肩が抜けていた)。
        深度は手に隠れたときと同じく ``_torso_partner_depth`` で決める。
        相手も無ければ補わない (落ちたまま)。
        """
        missing = [name for name in self._TORSO_JOINT_PARTNERS
                   if name in no_depth and name in pixels
                   and name not in positions]
        if not missing:
            return positions
        positions = dict(positions)
        for name in missing:
            z = self._torso_partner_depth(name, positions, missing)
            if z is None:
                continue
            logger.debug("Joint %s depth filled: %.2fm (no valid depth)",
                         name, z)
            positions[name] = self._back_project(pixels[name], z, intrinsics)
        return positions

    def _torso_partner_depth(self, name, positions, unreliable):
        """体幹の関節 ``name`` の深度を相手の関節から決める (決まらなければ None).

        「同じ側のもう一方の体幹関節 + 反対側の同じ組の深度差」(体の左右の線が
        平行とみなす)、それが無ければ反対側の同じ関節の深度。``unreliable`` に
        ある関節は相手に使わない。
        """
        opposite, same_side = self._TORSO_JOINT_PARTNERS[name]
        opposite_other = self._TORSO_JOINT_PARTNERS[opposite][1]
        reliable = [n for n in (opposite, same_side, opposite_other)
                    if n in positions and n not in unreliable]
        if len(reliable) == 3:
            return float(positions[same_side][2] + positions[opposite][2]
                         - positions[opposite_other][2])
        if opposite in reliable:
            return float(positions[opposite][2])
        return None

    @staticmethod
    def _back_project(pixel, z, intrinsics):
        u, v = pixel
        return np.array([
            (u - intrinsics.cx) * z / intrinsics.fx,
            (v - intrinsics.cy) * z / intrinsics.fy, z], dtype=np.float64)

    def _prune_implausible_limbs(self, positions):
        """``max_limb_length`` を超える区間の遠位側の関節を落とす."""
        positions = dict(positions)
        for parent_name, child_name in self._LIMB_CHAINS:
            if parent_name not in positions or child_name not in positions:
                continue
            length = np.linalg.norm(
                positions[child_name] - positions[parent_name])
            if length > self.max_limb_length:
                logger.warning(
                    "Joint %s dropped: distance from %s is %.2fm "
                    "(limit: %sm)", child_name, parent_name, length,
                    self.max_limb_length)
                del positions[child_name]
        return positions

    def _prune_implausible_hand_landmarks(self, positions):
        """指の区間長・手首からの距離が閾値を超えたランドマークを落とす.

        指は根元ごと浮くことがあるので、落とした関節の先は距離を見ずに
        連鎖的に落とす。
        """
        if not self.use_hand:
            return positions
        positions = dict(positions)
        removed = set()
        for prefix in ("RHand", "LHand"):
            wrist_name = "{}0".format(prefix)
            for parent_idx, child_idx in self.hand_sequence:
                parent_name = "{}{}".format(prefix, parent_idx)
                child_name = "{}{}".format(prefix, child_idx)
                if child_name not in positions:
                    continue
                if parent_name in removed:
                    logger.warning(
                        "Joint %s dropped: parent %s was already dropped "
                        "(cascaded)", child_name, parent_name)
                    del positions[child_name]
                    removed.add(child_name)
                    continue
                if parent_name not in positions:
                    continue
                length = np.linalg.norm(
                    positions[child_name] - positions[parent_name])
                reach = (
                    np.linalg.norm(positions[child_name] - positions[wrist_name])
                    if wrist_name in positions else 0.0)
                if length > self.max_hand_segment_length:
                    logger.warning(
                        "Joint %s dropped: distance from %s is %.2fm "
                        "(limit: %sm)", child_name, parent_name, length,
                        self.max_hand_segment_length)
                    del positions[child_name]
                    removed.add(child_name)
                elif reach > self.max_hand_reach:
                    logger.warning(
                        "Joint %s dropped: reach from %s is %.2fm "
                        "(limit: %sm)", child_name, wrist_name, reach,
                        self.max_hand_reach)
                    del positions[child_name]
                    removed.add(child_name)
        return positions

    def _prune_implausible_hand_wrist_offset(self, positions):
        """Pose の手首と Hand0 が ``max_hand_wrist_offset`` 以上ずれた手を丸ごと捨てる."""
        if not self.use_hand:
            return positions
        positions = dict(positions)
        for pose_wrist, hand_prefix in (("RWrist", "RHand"), ("LWrist", "LHand")):
            wrist0 = "{}0".format(hand_prefix)
            if pose_wrist not in positions or wrist0 not in positions:
                continue
            offset = np.linalg.norm(positions[wrist0] - positions[pose_wrist])
            if offset > self.max_hand_wrist_offset:
                logger.warning(
                    "Hand %s dropped: wrist offset from %s is %.2fm "
                    "(limit: %sm)", hand_prefix, pose_wrist, offset,
                    self.max_hand_wrist_offset)
                for name in list(positions.keys()):
                    if name.startswith(hand_prefix):
                        del positions[name]
        return positions

    def _is_valid_person(self, positions, neck_pos):
        """椅子などの誤検出を弾く."""
        is_valid_by_history = False
        for _, p in self.recent_human_positions:
            dist = math.sqrt((neck_pos[0] - p[0]) ** 2
                             + (neck_pos[1] - p[1]) ** 2
                             + (neck_pos[2] - p[2]) ** 2)
            if dist < self.history_distance:
                is_valid_by_history = True
                break

        if not is_valid_by_history:
            # 推定深度の掌の点は実測の関節ではないので数えない。
            positions = {name: p for name, p in positions.items()
                         if 'PalmModel' not in name}
            if len(positions) < self.min_joints:
                return False
            z_values = [p[2] for p in positions.values()]
            if z_values and (max(z_values) - min(z_values)) > self.max_z_diff:
                return False
            body_size = self._compute_body_size(positions)
            if body_size is not None and not (
                    self.min_body_size <= body_size <= self.max_body_size):
                logger.warning(
                    "Pose rejected by body size filter: size=%.2fm "
                    "(limits: %sm - %sm)",
                    body_size, self.min_body_size, self.max_body_size)
                return False
        return True

    @staticmethod
    def _compute_body_size(positions):
        """関節のバウンディングボックスの対角線長 [m] (2 点未満なら None)."""
        if len(positions) < 2:
            return None
        pts = np.array(list(positions.values()), dtype=np.float64)
        extent = pts.max(axis=0) - pts.min(axis=0)
        return float(np.linalg.norm(extent))

    @staticmethod
    def _apply_transform(positions, transform):
        """全関節点を transform の座標系へ移した新しい dict を返す."""
        if not positions:
            return positions
        names = list(positions.keys())
        if callable(transform):
            return {name: np.asarray(transform(positions[name]),
                                     dtype=np.float64)[:3]
                   for name in names}
        matrix = np.asarray(transform, dtype=np.float64).reshape(4, 4)
        points = np.array([positions[name] for name in names],
                          dtype=np.float64)   # (N, 3)
        homogeneous = np.hstack([points, np.ones((len(points), 1))])
        transformed = homogeneous.dot(matrix.T)[:, :3]
        return {name: transformed[i] for i, name in enumerate(names)}
