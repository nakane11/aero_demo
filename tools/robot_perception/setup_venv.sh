#!/bin/bash
# ロボットで実行: robot_perception_node.py 用の venv を作る (あれば何もしない)。
# --system-site-packages で /opt/ros の rospy・tf2 と apt の Python パッケージを
# 使い、mediapipe とそれが要る numpy・opencv だけを venv に入れる。
set -e
VENV=${VENV:-$HOME/venv/aero_perception}
# apt の numpy (1.17) では測っていないので、測ったときと同じ 1.24.4 を venv に入れる
# (システムの numpy は venv の方が先に読まれて隠れるだけで、消さない)。
PKGS="mediapipe==0.10.9 numpy==1.24.4"
# apt の matplotlib (mediapipe が読む) が GTK を探して警告を出さないように。
export MPLBACKEND=Agg
if [ -x "$VENV/bin/python" ] && "$VENV/bin/python" -c \
    'import mediapipe, numpy; assert numpy.__version__ == "1.24.4"' 2>/dev/null; then
  exit 0
fi
[ -x "$VENV/bin/python" ] || python3 -m venv --system-site-packages "$VENV"
"$VENV/bin/pip" install -q --upgrade pip
# 先に落としたホイールがあれば使う (sanshiro では PyPI から 10 分ほどかかる)。
WHEELS=${WHEELS:-$HOME/mp_bench/wheels}
if [ -d "$WHEELS" ] && ls "$WHEELS"/mediapipe-0.10.9-*.whl >/dev/null 2>&1; then
  "$VENV/bin/pip" install -q --no-index --find-links "$WHEELS" $PKGS
else
  "$VENV/bin/pip" install -q $PKGS
fi
"$VENV/bin/python" -c 'import mediapipe, numpy, cv2; print("[setup_venv]", "mediapipe", mediapipe.__version__, "numpy", numpy.__version__, "cv2", cv2.__version__)'
