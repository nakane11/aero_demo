#!/usr/bin/env python3
"""PC で実行: run_camera_pipeline_test のトピックごとの送受信バイト数を 1 秒ごとに記録する.

細い回線の通信量の計測 (ロボットの netlog.sh と合わせて summarize_net.py で
まとめる)。ノード自身が数えている値 (ROS の getBusStats・getBusInfo) を XML-RPC
で読むだけなので、回線には何も足さない (同じトピックを別に購読すると、その分
ロボットから余計に流れる)。数えるのはロボット (マスターのホスト) とのつながり
だけ。状態 (idle・armed・solving・result と実行中の段階) は PC の中の ``~status``
から取る。

    rossetmaster 100.90.41.113; rossetip   # ノードと同じ設定にする
    python3 tools/robot_perception/busstats.py [--out data/net_usage/bus_<時刻>.csv]

ノードより先に立ち上げてよい (立ち上がるまで待ち、立ち上がった時刻から記録する)。
Ctrl-C で終える。行は time, state, stage, dir (in/out), topic, bytes (累積)。
"""
import argparse
import csv
import json
import os
import signal
import socket
import threading
import time
import xmlrpc.client
from urllib.parse import urlparse

import rospy
import rosgraph
from std_msgs.msg import String

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--node', default='/run_camera_pipeline_test')
    p.add_argument('--out', default=None,
                   help='既定: data/net_usage/bus_<時刻>.csv')
    p.add_argument('--period', type=float, default=1.0)
    args = p.parse_args()

    # 裏で立てられると SIGINT が無視の設定で引き継がれる (bash の & の決まり) ので、
    # SIGINT・SIGTERM で止まるようにはっきり置く。
    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    out = args.out or os.path.join(
        ROOT, 'data', 'net_usage', time.strftime('bus_%Y%m%d-%H%M%S.csv'))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)

    rospy.init_node('busstats', anonymous=True, disable_signals=True)
    status = dict(state='', stage='')
    lock = threading.Lock()

    def on_status(msg):
        try:
            data = json.loads(msg.data)
        except ValueError:
            return
        with lock:
            status.update(state=data.get('state', ''),
                          stage=data.get('stage', ''))
    rospy.Subscriber(args.node + '/status', String, on_status, queue_size=1)

    master = rosgraph.Master('/busstats')
    robot_host = socket.gethostbyname(
        urlparse(rosgraph.get_master_uri()).hostname)
    hosts = {}  # 相手 (ノード名か URI) -> ホストの番地

    def peer_host(dest):
        if dest not in hosts:
            try:
                peer_uri = (dest if dest.startswith('http')
                            else master.lookupNode(dest))
                hosts[dest] = socket.gethostbyname(urlparse(peer_uri).hostname)
            except Exception:  # noqa: BLE001
                return None
        return hosts[dest]

    uri, waiting = None, False
    print('[busstats] {} を {} に記録します (Ctrl-C で終了)。'.format(
        args.node, out))
    with open(out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['time', 'state', 'stage', 'dir', 'topic', 'bytes'])
        try:
            while True:
                t0 = time.time()
                try:
                    if uri is None:
                        uri = master.lookupNode(args.node)
                    proxy = xmlrpc.client.ServerProxy(uri)
                    _, _, stats = proxy.getBusStats('/busstats')
                    _, _, info = proxy.getBusInfo('/busstats')
                except Exception as exc:  # noqa: BLE001  (ノードがまだ・もう無い)
                    if uri is not None or not waiting:
                        print('[busstats] {} を待っています ({})'.format(
                            args.node, exc))
                    uri, waiting = None, True
                    time.sleep(0.2)  # 立ち上がりを 0.2 秒刻みで捉える
                    continue
                if waiting:
                    print('[busstats] {} が立ち上がりました。'.format(args.node))
                    waiting = False
                # ロボット (マスターのホスト) とのつながりだけ数える (PC の中の
                # 表示ツールなどへの配信は回線を通らない)。
                remote = {c[0] for c in info if peer_host(c[1]) == robot_host}
                pub_stats, sub_stats = stats[0], stats[1]
                with lock:
                    state, stage = status['state'], status['stage']
                for topic, conns in sub_stats:
                    total = sum(c[1] for c in conns if c[0] in remote)
                    w.writerow(['%.2f' % t0, state, stage, 'in', topic, total])
                for topic, _, conns in pub_stats:
                    total = sum(c[1] for c in conns if c[0] in remote)
                    w.writerow(['%.2f' % t0, state, stage, 'out', topic, total])
                f.flush()
                time.sleep(max(0.0, args.period - (time.time() - t0)))
        except KeyboardInterrupt:
            pass
    print('[busstats] 終了しました: {}'.format(out))


if __name__ == '__main__':
    main()
