#!/bin/bash
# robot_perception_node.py と使うモジュール・見張りのモデルをロボットへ送り、
# 初回は mediapipe の venv を作る (PC の WSL で実行)。
#
#   bash tools/robot_perception/deploy.sh [leus@100.90.41.113]
#
# ロボットの ~/aero_perception/ に置く (aero_demo の clone は要らない)。venv は
# ~/venv/aero_perception (--system-site-packages で rospy・tf2 を使う、mediapipe
# 0.10.9 は PC と同じ版)。システムの Python には何も入れない。
set -e
HOST=${1:-leus@100.90.41.113}
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
MODEL=${MODEL:-$HOME/.mediapipe/models/pose_landmarker_lite.task}
STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT

mkdir -p "$STAGE/src/aero_demo" "$STAGE/models"
cp "$ROOT/scripts/ros/robot_perception_node.py" "$HERE/run.sh" \
   "$HERE/record.sh" "$HERE/netlog.sh" "$HERE/setup_venv.sh" "$STAGE/"
# 写すモジュールは remote_perception.DEPLOY_MODULES (PC がロボットのコードと比べる
# ハッシュも同じ並びで作る)。
MODULES=$(sed -n "/^DEPLOY_MODULES = (/,/)/p" "$ROOT/src/aero_demo/remote_perception.py" \
  | grep -oE "'[a-z_]+'" | tr -d "'")
[ -n "$MODULES" ] || { echo "[deploy] DEPLOY_MODULES を読めません" >&2; exit 1; }
for m in $MODULES; do
  cp "$ROOT/src/aero_demo/$m.py" "$STAGE/src/aero_demo/"
done
cp "$MODEL" "$STAGE/models/"
# 版 (未コミットの変更があれば -dirty。中身が同じかは PC がハッシュで比べる)。
(cd "$ROOT" && echo "$(git rev-parse --short HEAD)$(git diff --quiet HEAD || echo -dirty)") \
  > "$STAGE/VERSION"

tar -C "$STAGE" -czf "$STAGE.tgz" .
scp -q "$STAGE.tgz" "$HOST:/tmp/aero_perception.tgz"
rm -f "$STAGE.tgz"
ssh "$HOST" 'mkdir -p ~/aero_perception && tar -C ~/aero_perception -xzf /tmp/aero_perception.tgz && rm /tmp/aero_perception.tgz && bash ~/aero_perception/setup_venv.sh'
echo "[deploy] $HOST:~/aero_perception ($(cat "$STAGE/VERSION" 2>/dev/null || true))"
