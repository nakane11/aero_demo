#!/bin/bash
# ロボットで実行: robot_perception_node.py を起動する (引数はそのままノードへ)。
#
#   ssh leus@100.90.41.113 'bash ~/aero_perception/run.sh [--max-rate 8]'
#
# PC では run_camera_pipeline_test.py --remote-perception /robot_perception で受ける。
# MediaPipe が CPU を 3 コア近く使うので、制御 (aero_ros_controller など) を邪魔
# しないよう nice で優先度を下げる (NICE で変えられる)。
DIR=$(cd "$(dirname "$0")" && pwd)
VENV=${VENV:-$HOME/venv/aero_perception}
source /opt/ros/noetic/setup.bash
export ROS_MASTER_URI=${ROS_MASTER_URI:-http://100.90.41.113:11311}
export ROS_IP=${ROS_IP:-100.90.41.113}
export MPLBACKEND=Agg  # apt の matplotlib が GTK を探して警告を出さないように
# MediaPipe は CPU で推論しても起動時に EGL を初期化する。ZBOX の GPU (GTX 1070) を
# 動かすと、USB 3.0 のポートにつないだ機器 (aero_upper/lower のシリアル・ハブ・
# 8BitDo) が切れ、aero_ros_controller が止まる (12/02 に再現)。GPU で速くなるのは
# 見張りだけ (6.9 -> 7.4 組/秒) なので使わず、EGL を mesa (ソフトウェア描画) に
# 向けて GPU に触らない (mesa でも処理は遅くならない)。
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
echo "[run] $(cat "$DIR/VERSION" 2>/dev/null) master=$ROS_MASTER_URI ip=$ROS_IP"
exec nice -n "${NICE:-5}" "$VENV/bin/python" -u "$DIR/robot_perception_node.py" \
  --multi-person-model "$DIR/models/pose_landmarker_lite.task" "$@"
