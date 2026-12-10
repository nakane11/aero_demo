#!/bin/bash
# ロボットで実行: 外への口 (既定経路の口、SIM なら USB テザリング) と tailscale0 の
# 送受信バイトを 1 秒ごとに記録する (細い回線の通信量の計測)。
#
#   ssh leus@100.90.41.113 'bash ~/aero_perception/netlog.sh start'   # 裏で記録を始める
#   ssh leus@100.90.41.113 'bash ~/aero_perception/netlog.sh stop'    # 止める (記録のパスを出す)
#
# 記録は ~/aero_perception/netlog/net_<時刻>.csv (time, sim_rx, sim_tx, ts_rx, ts_tx、
# 累積バイト)。ロボットの中で書くだけなので記録のために回線は使わない。sim は口に
# 出た全部 (tailscale の中継・暗号化の上乗せ、Google の音声認識、時計合わせなどを
# 含む)、ts は tailscale の中 (ROS・VOICEVOX・ssh)。PC の busstats.py と合わせて
# summarize_net.py で区間 (起動・待機・試行) ごと・トピックごとにまとめる。
DIR=$(cd "$(dirname "$0")" && pwd)
OUTDIR=$DIR/netlog
PIDFILE=$OUTDIR/netlog.pid
mkdir -p "$OUTDIR"
case "$1" in
  start)
    if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
      echo "[netlog] すでに記録中です (pid $(cat "$PIDFILE"))"; exit 0
    fi
    NET=$(ip route show default | awk '{for (i=1;i<NF;i++) if ($i=="dev") print $(i+1)}' | head -1)
    OUT=$OUTDIR/net_$(date +%Y%m%d-%H%M%S).csv
    nohup bash "$0" loop "$NET" "$OUT" > /dev/null 2>&1 < /dev/null &
    echo $! > "$PIDFILE"
    echo "[netlog] $NET と tailscale0 を $OUT に記録します (pid $!)"
    ;;
  stop)
    [ -f "$PIDFILE" ] && kill "$(cat "$PIDFILE")" 2>/dev/null && echo "[netlog] 止めました"
    rm -f "$PIDFILE"
    ls -t "$OUTDIR"/net_*.csv 2>/dev/null | head -1
    ;;
  loop)
    NET=$2; OUT=$3
    echo "# sim=$NET" > "$OUT"
    echo "time,sim_rx,sim_tx,ts_rx,ts_tx" >> "$OUT"
    S=/sys/class/net
    while true; do
      echo "$(date +%s.%N | cut -c1-14),$(cat $S/$NET/statistics/rx_bytes),$(cat $S/$NET/statistics/tx_bytes),$(cat $S/tailscale0/statistics/rx_bytes),$(cat $S/tailscale0/statistics/tx_bytes)" >> "$OUT"
      sleep 1
    done
    ;;
  *)
    echo "使い方: $0 start|stop"; exit 1 ;;
esac
