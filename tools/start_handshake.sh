#!/bin/bash
# 実機の手つなぎを 1 つのコマンドで立ち上げる (PC の WSL、ロボットの ROS マスターに
# つないだ端末で。後ろの引数は run_camera_pipeline_test.py にそのまま渡す)。
#
#   bash tools/start_handshake.sh --auto-execute                  # ふだん (PC で検出)
#   REMOTE=1 bash tools/start_handshake.sh --auto-execute         # 細い回線 (ロボットで検出)
#   REMOTE=1 RECORD=1 bash tools/start_handshake.sh --auto-execute
#
# ふだん: decompress.launch を裏で立て、ノードを前で動かす。
# REMOTE=1: ロボットで robot_perception_node (~/aero_perception/run.sh) を ssh で
#   立て、PC では頭 -> カメラの TF だけを出し、ノードに --remote-perception を付ける。
#   通信量も測る (ロボットの netlog.sh と PC の busstats.py、記録のために回線は
#   使わない)。終わったら記録をロボットから取り、summarize_net.py で区間ごとに出す。
# RECORD=1: 録画も立てる (REMOTE=1 なら PC は remote:=true、ロボットは record.sh。
#   IMAGES=1 でロボットでカメラ画像も録る)。
#
# Ctrl-C でノードを止めると、裏で立てたもの (ロボットの上のものも) を止めて片付ける。
# 裏のものの出力は /tmp/start_handshake/<時刻>/ に残す。ロボットは ROBOT
# (既定 leus@<ROS_MASTER_URI のホスト>)。
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
REMOTE=${REMOTE:-0}
RECORD=${RECORD:-0}
IMAGES=${IMAGES:-}
STAMP=$(date +%Y%m%d-%H%M%S)
LOGDIR=/tmp/start_handshake/$STAMP
mkdir -p "$LOGDIR"
MASTER_HOST=$(echo "${ROS_MASTER_URI:-}" | sed -E 's#^[a-z]+://([^:/]+).*#\1#')
case "$MASTER_HOST" in
  ''|localhost|127.*)
    echo "[start] ROS_MASTER_URI がロボットではありません (${ROS_MASTER_URI:-未設定})。" \
         "rossetmaster 100.90.41.113; rossetip してから実行してください。" >&2
    exit 1 ;;
esac
ROBOT=${ROBOT:-leus@$MASTER_HOST}
# ノードは aero-uv の venv (Python 3.11) で動かす (システムの python3 は 3.8 で、
# argparse.BooleanOptionalAction などが無く起動しない)。venv を有効にしていない
# 端末からでも動くよう、既定でその python を使う (PYTHON で変えられる)。
PYTHON=${PYTHON:-$HOME/venv/aero-uv/bin/python}
if [ ! -x "$PYTHON" ]; then
  echo "[start] $PYTHON がありません。PYTHON=<python のパス> で指定してください。" >&2
  exit 1
fi

PIDS=()        # PC の裏のもの (setsid で別のグループ、Ctrl-C は届かない)
ROBOT_SSH=()   # ロボットで立てたものの ssh
NETLOG=0
BUS_CSV=data/net_usage/bus_$STAMP.csv

start_bg() {  # start_bg <名前> <コマンド...>: PC で裏に立てる
  local name=$1; shift
  setsid "$@" > "$LOGDIR/$name.log" 2>&1 < /dev/null &
  PIDS+=("$!:$name")
  echo "[start] $name (pid $!、出力は $LOGDIR/$name.log)"
}

start_robot() {  # start_robot <名前> <ロボットでのコマンド>: ssh で裏に立てる
  local name=$1 cmd=$2
  setsid ssh -tt -o BatchMode=yes "$ROBOT" "$cmd" > "$LOGDIR/$name.log" 2>&1 < /dev/null &
  ROBOT_SSH+=("$!:$name")
  echo "[start] ロボットで $name (出力は $LOGDIR/$name.log)"
}

stop_pid() {  # stop_pid <pid> <名前>: SIGINT で止め、5 秒で止まらなければ強く止める
  local pid=$1 name=$2
  kill -0 "$pid" 2>/dev/null || return 0
  kill -INT -- "-$pid" 2>/dev/null || kill -INT "$pid" 2>/dev/null
  for _ in $(seq 50); do kill -0 "$pid" 2>/dev/null || { echo "[stop] $name"; return 0; }; sleep 0.1; done
  kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null
  sleep 1
  kill -KILL -- "-$pid" 2>/dev/null
  echo "[stop] $name (強く止めた)"
}

cleanup() {
  trap - EXIT
  trap '' INT
  echo "[stop] 片付けます..."
  if [ ${#ROBOT_SSH[@]} -gt 0 ]; then
    # ロボットの rosbag は SIGINT で閉じる (SIGHUP だと .active のまま残る)。
    # 型の先頭を [x] にして、この ssh のシェル自身 (同じ文字列を含む) に当てない。
    ssh -o BatchMode=yes "$ROBOT" \
      'pkill -INT -f "[r]osbag record -o .*aero_perception/bags/robot"; pkill -INT -f "[r]obot_perception_node.py"; sleep 3;
       pkill -KILL -f "[r]obot_perception_node.py"; true' 2>/dev/null
    for entry in "${ROBOT_SSH[@]}"; do stop_pid "${entry%%:*}" "ロボットの ${entry#*:}"; done
  fi
  # 裏のものは立てた逆順に止める。
  for ((i=${#PIDS[@]}-1; i>=0; i--)); do
    stop_pid "${PIDS[$i]%%:*}" "${PIDS[$i]#*:}"
  done
  if [ "$NETLOG" = 1 ]; then
    local remote_csv
    remote_csv=$(ssh -o BatchMode=yes "$ROBOT" 'bash ~/aero_perception/netlog.sh stop' | grep '\.csv$' | tail -1)
    if [ -n "$remote_csv" ] && scp -q "$ROBOT:$remote_csv" data/net_usage/; then
      local net_csv=data/net_usage/$(basename "$remote_csv")
      echo "[netlog] $net_csv と $BUS_CSV"
      python3 tools/robot_perception/summarize_net.py "$net_csv" "$BUS_CSV" \
        | tee "data/net_usage/summary_$STAMP.txt" | grep -E '^==|送信|受信|合計'
      echo "[netlog] トピックごとの量も含めた全体は data/net_usage/summary_$STAMP.txt"
    else
      echo "[netlog][WARN] ロボットの通信量の記録を取ってこられませんでした。" >&2
    fi
  fi
  echo "[stop] 終わりました (裏のものの出力は $LOGDIR)。"
}
trap cleanup EXIT
# Ctrl-C は前のノードが受けて止まる。このスクリプトは止まらずに片付けへ進む
# (無視 '' にするとノードまで Ctrl-C を受けなくなるので、何もしない処理を置く)。
trap 'true' INT

NODE_ARGS=("$@")
if [ "$REMOTE" = 1 ]; then
  mkdir -p data/net_usage
  if ssh -o BatchMode=yes "$ROBOT" 'test -f ~/aero_perception/netlog.sh' 2>/dev/null; then
    ssh -o BatchMode=yes "$ROBOT" 'bash ~/aero_perception/netlog.sh start' && NETLOG=1
  else
    echo "[start][WARN] ロボットに netlog.sh がありません (bash tools/robot_perception/deploy.sh で配る)。通信量は測りません。" >&2
  fi
  start_robot robot_perception 'bash ~/aero_perception/run.sh'
  [ "$RECORD" = 1 ] && start_robot robot_record "IMAGES=$IMAGES bash ~/aero_perception/record.sh"
  # 頭 -> カメラの TF (decompress.launch の head_to_camera_link と同じ値)。
  start_bg head_to_camera rosrun tf2_ros static_transform_publisher \
    0.02918 0.00703 0.19434 -0.004963 -0.024023 0.012764 0.999618 head_link camera_link
  [ "$RECORD" = 1 ] && start_bg record roslaunch launch/record_camera_pipeline.launch remote:=true
  [ "$NETLOG" = 1 ] && start_bg busstats python3 tools/robot_perception/busstats.py --out "$BUS_CSV"
  NODE_ARGS+=(--remote-perception /robot_perception)
else
  start_bg decompress roslaunch launch/decompress.launch
  [ "$RECORD" = 1 ] && start_bg record roslaunch launch/record_camera_pipeline.launch
fi

echo "[start] $PYTHON scripts/ros/run_camera_pipeline_test.py ${NODE_ARGS[*]}"
"$PYTHON" scripts/ros/run_camera_pipeline_test.py "${NODE_ARGS[@]}"
