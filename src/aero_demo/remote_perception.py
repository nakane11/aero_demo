#!/usr/bin/env python3
# -*- coding:utf-8 -*-

"""ロボットで画像を処理し、結果だけを PC へ送るときのメッセージの形.

細い回線 (sanshiro + tailscale の中継、約 2.5 Mbit/s) では画像を PC へ送れない
ので、ロボット (scripts/ros/robot_perception_node.py) で遠くを塗る・Holistic・
Hands・3D 化・見張りの PoseLandmarker までを行い、1 組ごとの結果を
``std_msgs/UInt8MultiArray`` (zlib で縮めた JSON) で送る。PC
(run_camera_pipeline_test.py --remote-perception) は画像の代わりにこれを受け、
平滑化・差し出しの判定・IK・計画を今までどおり行う。

PC からロボットへは ``std_msgs/String`` (JSON) で、Hands を回すか・Holistic の
追跡のやり直し・ほかの人を塗る範囲・計画中か を送る。

ロボットのコードは tools/robot_perception/deploy.sh で写したもので、配り忘れると
PC と食い違う。ロボットは写したコードの中身のハッシュ (``code_hash``) を結果に
付けて送り、PC は自分の木の同じファイルのハッシュと比べて違えば知らせる。

ロボットの Python 3.8 でも動くよう、rospy にも新しい構文にも依存しない。
"""

import hashlib
import json
import os
import subprocess
import zlib

import numpy as np

FORMAT_VERSION = 1
# 小数の桁 (m は 0.1 mm、画素は 0.1 px まで残す)。
METER_DIGITS = 4
PIXEL_DIGITS = 1
# robot_perception_node.py が使い、deploy.sh でロボットへ写す src/aero_demo の
# モジュール (deploy.sh はこの並びを読む)。
DEPLOY_MODULES = ('__init__', 'people_pose_estimator', 'people_pose_types',
                  'palm_plane', 'vector_utils', 'multi_person_watcher',
                  'remote_perception', 'ros_camera_utils')
# ロボットが code_hash を結果に付ける間隔 (組)。
CODE_EVERY = 10


def code_hash(node_path, module_dir):
    """ロボットへ写すコード (``node_path`` のノードと ``module_dir`` の
    ``DEPLOY_MODULES``) の中身の SHA-1 の先頭 12 桁 (無いファイルも区別する)。"""
    digest = hashlib.sha1()
    paths = [node_path] + [os.path.join(module_dir, name + '.py')
                           for name in DEPLOY_MODULES]
    for path in paths:
        digest.update(os.path.basename(path).encode('utf-8'))
        try:
            with open(path, 'rb') as f:
                digest.update(f.read())
        except (IOError, OSError):
            digest.update(b'<missing>')
    return digest.hexdigest()[:12]


def git_commit(path):
    """``path`` を含む git の木の HEAD の短い ID (未コミットの変更があれば
    ``-dirty`` を付ける)。git の木でなければ None。"""
    where = os.path.dirname(os.path.abspath(path))
    try:
        commit = subprocess.check_output(
            ['git', '-C', where, 'rev-parse', '--short', 'HEAD'],
            stderr=subprocess.DEVNULL).decode('utf-8').strip()
        dirty = subprocess.call(
            ['git', '-C', where, 'diff', '--quiet', 'HEAD'],
            stderr=subprocess.DEVNULL) != 0
    except (OSError, subprocess.CalledProcessError):
        return None
    return commit + ('-dirty' if dirty else '')


def plain(value, digits=METER_DIGITS):
    """numpy の値を含む入れ子を JSON にできる素の値にする (小数は丸める)."""
    if isinstance(value, dict):
        return {str(k): plain(v, digits) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v, digits) for v in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist(), digits)
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        v = float(value)
        if v != v or v in (float('inf'), float('-inf')):
            return None
        return round(v, digits)
    return value


def encode(payload):
    """dict -> zlib で縮めた JSON の bytes."""
    text = json.dumps(payload, separators=(',', ':'), ensure_ascii=False)
    return zlib.compress(text.encode('utf-8'), 6)


def decode(data):
    """``encode`` の逆 (``data`` は bytes か uint8 の列)."""
    if not isinstance(data, (bytes, bytearray)):
        data = bytes(bytearray(data))
    return json.loads(zlib.decompress(data).decode('utf-8'))


def pack_joints_2d(joints_2d):
    """``PeoplePoseEstimator.estimate`` の 2D 関節 (人ごとの dict の列) を
    ``[limb, x, y, score(, z)]`` の列にする (未検出の関節は落とす)."""
    people = []
    for person in joints_2d or []:
        rows = []
        for j in person:
            if j['score'] < 0:
                continue
            row = [j['limb'], round(float(j['x']), PIXEL_DIGITS),
                   round(float(j['y']), PIXEL_DIGITS),
                   round(float(j['score']), 3)]
            if 'z' in j:
                row.append(round(float(j['z']), PIXEL_DIGITS))
            rows.append(row)
        people.append(rows)
    return people


def unpack_joints_2d(packed, limb_names):
    """``pack_joints_2d`` の逆。``limb_names`` の順に並べ、無い関節は score=-1."""
    people = []
    for rows in packed or []:
        by_name = {row[0]: row for row in rows}
        person = []
        for name in limb_names:
            row = by_name.get(name)
            if row is None:
                person.append(dict(limb=name, x=0, y=0, score=-1))
                continue
            joint = dict(limb=name, x=row[1], y=row[2], score=row[3])
            if len(row) > 4:
                joint['z'] = row[4]
            person.append(joint)
        people.append(person)
    return people


def pack_hands(hands):
    """``estimate_hands_3d`` の結果 (None は「回していない」)."""
    if hands is None:
        return None
    out = []
    for hand in hands:
        out.append(dict(
            side=hand['side'], score=round(float(hand['score']), 3),
            positions=plain(hand['positions']),
            model_positions=plain(hand['model_positions']),
            pixels=plain(hand['pixels'], PIXEL_DIGITS)))
    return out


def pack_watch_people(people):
    """``MultiPersonWatcher.detect`` の結果 (人ごとの dict) を送れる形にする."""
    out = []
    for person in people:
        p = dict(person)
        p['box'] = plain(p['box'], PIXEL_DIGITS)
        p['pixels'] = plain(p['pixels'], 3)
        out.append(plain(p))
    return out


def unpack_watch_people(people):
    """``pack_watch_people`` の逆 (点は numpy に戻す)."""
    out = []
    for person in people or []:
        p = dict(person)
        p['points'] = {k: np.asarray(v, dtype=np.float64)
                       for k, v in (p.get('points') or {}).items()}
        if p.get('center') is not None:
            p['center'] = np.asarray(p['center'], dtype=np.float64)
        out.append(p)
    return out


def frame_payload(stamp, frame_id, width, height, intrinsics, camera_to_base,
                  odom_from_base, people, joints_2d, hands, watch=None,
                  proc_ms=None, seq=None, code=None):
    """ロボット -> PC の 1 組分.

    ``stamp`` は (secs, nsecs)、``intrinsics`` は fx/fy/cx/cy を持つもの、
    ``camera_to_base``・``odom_from_base`` は 4x4 (無ければ None)、``people`` は
    ``estimate_3d`` の 3 次元の関節 (``camera_to_base`` の座標系)、``hands`` は
    ``estimate_hands_3d`` の結果 (回していなければ None)、``watch`` は見張りの
    新しい結果 ``(people, stamp_sec, width, height)`` (無ければ None)、``code`` は
    ロボットのコードの ``dict(hash=code_hash, commit=...)`` (``CODE_EVERY`` 組
    ごとに付ける、それ以外は None)。
    """
    payload = dict(
        v=FORMAT_VERSION, stamp=[int(stamp[0]), int(stamp[1])],
        frame_id=frame_id, w=int(width), h=int(height),
        K=[float(intrinsics.fx), float(intrinsics.fy),
           float(intrinsics.cx), float(intrinsics.cy)],
        c2b=None if camera_to_base is None else plain(
            np.asarray(camera_to_base)[:3].tolist(), 6),
        odom=None if odom_from_base is None else plain(
            np.asarray(odom_from_base)[:3].tolist(), 6),
        people=plain(people),
        j2d=pack_joints_2d(joints_2d),
        hands=pack_hands(hands),
        watch=None if watch is None else dict(
            people=pack_watch_people(watch[0]), t=float(watch[1]),
            w=int(watch[2]), h=int(watch[3])),
        proc_ms=None if proc_ms is None else round(float(proc_ms), 1),
        seq=seq)
    if code is not None:
        payload['code'] = code
    return payload


def matrix_from_rows(rows):
    """3x4 の行 (``frame_payload`` の ``c2b``・``odom``) -> 4x4 (None はそのまま)."""
    if rows is None:
        return None
    matrix = np.eye(4)
    matrix[:3] = np.asarray(rows, dtype=np.float64)
    return matrix


def control_payload(hands, reset, view, busy, watch_locked=False,
                    robot_position=None):
    """PC -> ロボットの指示.

    ``hands``: Hands を回すか。``reset``: Holistic の追跡をやり直した回数
    (増えたらロボットが ``reset_tracking`` する)。``view``: ほかの人を塗る範囲
    (``MultiPersonWatcher.view``)。``busy``: PC が計画中 (ロボットは検出を
    休む)。``watch_locked``: 差し出しを確定した後で見る人を変えない (見張りは
    塗る範囲の更新だけなので間引いてよい)。``robot_position``: 見張りの候補
    スコアに使うロボット手先 (base_link 系、ロボットが TF で引けないときの代わり)。
    """
    return dict(
        hands=bool(hands), reset=int(reset), busy=bool(busy),
        watch_locked=bool(watch_locked),
        view=None if view is None else dict(
            keep=None if view.get('keep') is None
            else plain(view['keep'], PIXEL_DIGITS),
            boxes=[plain(b, PIXEL_DIGITS) for b in view.get('boxes') or []]),
        robot_position=(None if robot_position is None
                        else plain(robot_position, 3)))
