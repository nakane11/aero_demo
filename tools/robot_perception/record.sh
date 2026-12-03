#!/bin/bash
# ロボットで実行: ロボットのトピックをロボットの上で録る (細い回線用)。
#
#   ssh -t leus@100.90.41.113 'bash ~/aero_perception/record.sh'           # Ctrl-C で終了
#   ssh -t leus@100.90.41.113 'IMAGES=1 bash ~/aero_perception/record.sh'  # カメラ画像も
#
# 細い回線 (sanshiro) では PC で /scan・/tf などを録ると、rosbag が別に購読する分
# (約 3.8 Mbit/s) で回線が埋まり、/joint_states が数秒遅れて実機の動作が止まる
# (12/03)。PC では record_camera_pipeline.launch remote:=true で PC のノードの
# 出力だけを録り、ロボットのトピックはここで録る。トピックは
# launch/record_camera_pipeline.launch の camera_topics・robot_topics・exec_topics
# と同じ (画像は IMAGES=1 のときだけ、カラー JPEG 30 Hz で約 6 MB/秒)。
# 保存先は ~/aero_perception/bags/ (OUT で変える)。PC へは scp で取ってくる。
OUT=${OUT:-$HOME/aero_perception/bags}
mkdir -p "$OUT"
source /opt/ros/noetic/setup.bash
export ROS_MASTER_URI=${ROS_MASTER_URI:-http://100.90.41.113:11311}
export ROS_IP=${ROS_IP:-100.90.41.113}

TOPICS="/camera/color/camera_info /tf /tf_static
/scan /joint_states /odom
/robot_perception/frames /robot_perception/control
/cmd_vel /amcl_pose /estop /aero_hand/command /aero_hand/is_grasped"
for c in base larm rarm head waist lifter lhand rhand; do
  TOPICS="$TOPICS /${c}_controller/follow_joint_trajectory/goal
/${c}_controller/follow_joint_trajectory/result"
  case $c in
    lhand|rhand) ;;
    *) TOPICS="$TOPICS /${c}_controller/follow_joint_trajectory/feedback" ;;
  esac
  case $c in
    larm|rarm|head|waist|lifter) TOPICS="$TOPICS /${c}_controller/state" ;;
  esac
done
if [ -n "$IMAGES" ]; then
  TOPICS="$TOPICS /camera/color/image_raw/compressed /camera/depth/image_raw/compressedDepth"
fi

FREE_GB=$(df -BG --output=avail "$OUT" | tail -1 | tr -dc 0-9)
echo "[record] $OUT (空き ${FREE_GB} GB)、画像 $([ -n "$IMAGES" ] && echo あり || echo なし)"
if [ "${FREE_GB:-0}" -lt 5 ]; then
  echo "[record] 空きが 5 GB を切っているので録りません。" >&2
  exit 1
fi
exec rosbag record -o "$OUT/robot" --buffsize=1024 $TOPICS "$@"
