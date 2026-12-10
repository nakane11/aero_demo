# aero_demo

MediaPipe 形式の骨格・掌の
位置姿勢を推定して、viser ビューアで可視化するためのツール群。

## 実機の手つなぎを立ち上げる

PC (WSL) の、ロボットの ROS マスターにつないだ端末 (`rossetmaster 100.90.41.113; rossetip`)
で 1 つのコマンドで立ち上げる。後ろの引数は `scripts/ros/run_camera_pipeline_test.py`
にそのまま渡す。Ctrl-C でノードを止めると、裏で立てたもの (ロボットの上のものも)
を止めて片付ける。VOICEVOX のエンジン (`roslaunch voicevox voicevox_texttospeech.launch
docker_only:=true use_gpu:=true`) は別に立てる。

```bash
# ふだん (PC で検出): decompress.launch を裏で立ててノードを動かす
bash tools/start_handshake.sh --auto-execute
# 細い回線 (SIM・sanshiro、ロボットで検出): ロボットの run.sh・頭 -> カメラの TF・
# 通信量の計測も立て、ノードに --remote-perception を付ける。終わると通信量を区間
# (起動・待機・ARM から実行の終わりまで) ごとに表示し、data/net_usage/ に残す
REMOTE=1 bash tools/start_handshake.sh --auto-execute
# 録画も (REMOTE=1 なら PC は remote:=true、ロボットは record.sh。IMAGES=1 で
# ロボットでカメラ画像も録る)
REMOTE=1 RECORD=1 bash tools/start_handshake.sh --auto-execute
```

裏で立てたものの出力は `/tmp/start_handshake/<時刻>/` に残る。ロボットのコードを
変えたら先に `bash tools/robot_perception/deploy.sh` で配る。個々の手順は
「実カメラ入力」「細い回線 (sanshiro など) ではロボットで検出する」の節。

## パイプライン

1. **`scripts/generate_random_human_poses.py`**
   SMPL（https://smpl.is.tue.mpg.de/）の体型・姿勢をランダムに生成し、
   MediaPipe と同じ関節名の骨格を組み立てる。SMPLの人モデルと骨格 
   を 1 人分 1 ファイルの JSON として保存する。

2. **`scripts/estimate_palm_poses.py`**
   手順 1 の JSONを入力とし、手のランドマークから左右それぞれの掌の位置
   姿勢を推定してJSON として保存する。
   あわせて、人がどちらの手を差し出しているかを `OfferedHandSelector`
   が判定し、`offered_hand` (`"R"` / `"L"` / `null`) として同じ JSON
   に入れる。

3. (開発用、本番パイプラインの一部ではない) 手順 1・2 の JSON を目視確認
   したい場合は `tools/draw_random_human_poses.py` が使える。詳細は
   [`docs/dev_tools.md`](docs/dev_tools.md) 参照。

4. **`scripts/solve_palm_ik.py`**
   手順 2 の JSONを入力とし、人間の手にロボットが触れる干渉回避付き全身 
   IK (台車移動を含む) を解いて、結果を JSON として保存する。
   IK に使う腕は人間の手の反対側。
   干渉回避付きバッチ IK → 干渉の事後検証 → 掌へ押し込む後処理 IK の
   二段階で、制約・重み・解の優先順位・棄却条件は
   [`docs/ik_and_motion_constraints.md`](docs/ik_and_motion_constraints.md)
   にまとめてある。

4.5. **`scripts/plan_handshake_motion.py`**
   手順 4 の握手姿勢 (hover) を目標として、そこへ至る接近の軌道 (waypoints) を
   干渉回避付きで生成し JSON として保存する。台車は人の手を中心に公転+自転して
   人の横に並び、腕は関節の線形補間で hover 姿勢へ上げる。幾何的に作った軌道で干渉が
   残ったときだけ jaxls で最適化し、全 waypoint を事後検証して `verified` に入れる
   (初期位置から接近開始位置までの直進は `lead_in_verified`)。
   ロボットの初期位置は原点 (定数 `INITIAL_BASE_POSE`) で、人はその前方 3.0 m に
   平行移動して解く。
   `--side-by-side-transition` を付けると、押し込み (掌を合わせた姿勢) の後に、
   つないだ手を人が肩から体の横へ下ろすのに合わせてロボットも人と横並びになる
   区間も計画し、軌道 JSON の `transition` に保存する
   (`scripts/side_by_side_transition.py`)。
   `--force-optimize` は jaxls の軌道最適化の計算時間を単独で計測するための
   ベンチマーク用オプションで、通常は付けない
   ([`docs/jax_compilation_cache.md`](docs/jax_compilation_cache.md) 11 節)。
   接近開始位置の候補・優先順位・最適化の重み・棄却条件・横並び移動の決め方は
   [`docs/ik_and_motion_constraints.md`](docs/ik_and_motion_constraints.md)、
   段階ごとの図と数値は
   [`docs/handshake_pipeline_stages.md`](docs/handshake_pipeline_stages.md) 参照。

5. **`scripts/view_handshake_poses.py`**
   手順 1 の骨格 JSONと、手順 4 の IK 結果 JSONを読み込み、SMPL の人体メッシュと
   ロボットモデルの 2 つを viser ビューアで表示する。IK の結果はテキストパネルに出す。
   干渉回避に使ったのと同じ近似ジオメトリを半透明で
   重ねて表示でき、テキストパネルの事後検証 (指先まで含めた貫通の再チェック)
   もこの表示中のメッシュをそのまま使って判定する。
   軌道 (手順 4.5) を再生するときは `scripts/view_handshake_motion.py` を使う。

```
generate_random_human_poses.py  (既定の出力先: data/synthetic/random_human_poses/)
        │  (skeleton.joint_positions + smpl.pose/betas/root_pos/gender)
        ▼
estimate_palm_poses.py  (既定の入力先: random_human_poses/, 出力先: random_palm_poses/)
        │  (左右の掌の position/rot (または None) + offered_hand)
        ├──▶ (開発用) tools/draw_random_human_poses.py で viser 表示して確認できる
        ▼
solve_palm_ik.py  (既定の入力先: random_palm_poses/, skeleton: random_human_poses/, 出力先: random_handshake_poses/)
        │  (IK 後の台車位置/全関節角/手先姿勢)
        ├──▶ plan_handshake_motion.py  (既定の入力先: random_handshake_poses/, skeleton: random_human_poses/, 出力先: random_motion_poses/)
        │        (接近開始姿勢 -> 握手姿勢 の waypoint 列 + verified)
        ▼
view_handshake_poses.py  (骨格: random_human_poses/, IK 結果: random_handshake_poses/)
         (SMPL メッシュ + ロボットモデルを viserで表示)
```

`generate_random_human_poses.py`/`estimate_palm_poses.py`/
`solve_palm_ik.py`/`plan_handshake_motion.py`/`view_handshake_poses.py`
の `--input-dir`/`--output-dir`/`--skeleton-dir`/`--handshake-dir` は、
いずれも `data/synthetic/` 直下の
`random_human_poses/`/`random_palm_poses/`/`random_handshake_poses/`/
`random_motion_poses/` が既定値になっているため、指定を省略すれば 1〜5
はそのままつながる ([`docs/dev_tools.md`](docs/dev_tools.md) の開発用
ツール群も、既定ではこれらと同じディレクトリを読み書きする)。
`data/` は git 管理外で、実機の bag などテストデータの置き場所と一覧は
[`docs/test_data.md`](docs/test_data.md) にまとめてある。

## 環境構築

動作確認環境は Ubuntu 20.04 + Python 3.11。SMPL 経由の合成データパイプライン
(1〜5) とカメラ入力パイプライン (`scripts/ros/run_camera_pipeline_test.py`) の
依存関係はすべて [`pyproject.toml`](pyproject.toml) にまとまっており、
`uv sync` 一回で揃う (venv 内で個別に `pip install` する必要はない)。
バッチIKのバックエンドには jax を使う (コンパイル・永続キャッシュの仕様は
[`docs/jax_compilation_cache.md`](docs/jax_compilation_cache.md) 参照)。

### 0. scikit-robot (fork の `base_limit` ブランチ) を隣に clone する

IK は skrobot の以下の機能に依存しており、これらは上流には入っていないため 
fork を使う:

* `skrobot.models.Aero` (`use_hand` 引数付き) と
  `skrobot.data.aero_urdfpath`
* `batch_inverse_kinematics` の `use_base='planar'` +
  `base_limits` (台車の平面移動を含む全身バッチ IK と、その移動範囲の
  指定)
* `batch_inverse_kinematics` の `collision_link_list`/
  `collision_obstacles` (干渉回避付きバッチ IK。
  `backend='jax'` の勾配降下法でしか使えない)

`pyproject.toml` が `../scikit-robot` を editable install するので、
`aero_demo` と同じワークスペースの `src/` 直下に clone しておく:

```bash
cd ~/ros/hand/src
git clone -b base_limit git@github.com:nakane11/scikit-robot.git
```

### 1. venv を作って依存関係を sync する

```bash
uv venv --python 3.11 ~/venv/aero-uv
cd ~/ros/hand/src/aero_demo
UV_PROJECT_ENVIRONMENT=~/venv/aero-uv uv sync
source ~/venv/aero-uv/bin/activate
```

GPU が無い環境では `pyproject.toml` の `dependencies` にある
`"jax[cuda12]==0.10.2; ..."`/`"jax[cuda12]==0.11.1; ..."` の 2 行の
`jax[cuda12]` を `jax` に変更してから sync し直す。

`plan_handshake_motion.py` の軌道最適化バックエンド (`jaxls`) は PyPI に
無いため既定では入らない。使う場合は `--extra motion` を付けて sync する:

```bash
UV_PROJECT_ENVIRONMENT=~/venv/aero-uv uv sync --extra motion
```

依存関係を追加・変更したくなったら `pyproject.toml` の `dependencies`
(または `optional-dependencies`) を編集して同じ `uv sync` を再実行すればよい。
venv ごと作り直したい場合も、上の2ステップ (`uv venv` → `uv sync`) を
やり直すだけで復元できる。

GPU 版 jax は起動時にデバイスメモリの確保を試み、大きいサイズから
確保に失敗するたびに `RESOURCE_EXHAUSTED: CUDA_ERROR_OUT_OF_MEMORY` の
警告を出しながら要求サイズを段階的に縮小していくことがある。気になる場合は
`XLA_PYTHON_CLIENT_PREALLOCATE=false` や `XLA_PYTHON_CLIENT_MEM_FRACTION` で
確保量を抑えられる。

### 2. Aero の URDF

`view_handshake_poses.py` が既定で使う`aero_with_feetech_hand.urdf` 
は`feetech_hand` パッケージから持ってくる必要がある。`aero_demo.
aero_urdf_setup.load_aero` (`view_handshake_poses.py`/`tools/view_aero_
collision_model.py` が `Aero(...)` の代わりに使う) が初回呼び出し時に
自動で URDF・メッシュを `~/.skrobot/` 以下に配置するので、**catkin
ワークスペースの source や `ROS_PACKAGE_PATH` は不要**。`feetech_hand`
パッケージが `aero_demo` と同じワークスペースの `src/` 直下にない場合は、
`FEETECH_HAND_DIR` 環境変数でそのディレクトリを指定する。


## 使い方

SMPL のモデルファイル (`.pkl`) はライセンス上リポジトリに同梱されていない
ため、各スクリプトの `--model-path` / `--female-model-path` で指定する
(既定値は `~/SMPL_python_v.1.0.0/smpl/models/` 以下)。女性モデルが無ければ
男性モデルのみで続行する。

```bash
cd scripts

# 1. ランダムな人物姿勢を 100 体生成 (既定の保存先 data/synthetic/random_human_poses/ に保存)
python3 generate_random_human_poses.py --num-samples 100

# 2. 骨格から左右の掌の位置姿勢を推定 (既定で 1. の出力を読み、data/synthetic/random_palm_poses/ に保存)
python3 estimate_palm_poses.py

# 3. (開発用) viser で表示して 1./2. の結果を目視確認したい場合
python3 ../tools/draw_random_human_poses.py

# 4. 人が差し出していると判定された手 (2. の offered_hand) に、その反対側の
#    ロボットの腕で触れる全身 IK を解く (offered_hand が null の人物は対象外)
python3 solve_palm_ik.py

# 4.5. 握手姿勢へ至る「最後の接近」の軌道を干渉回避付きで生成 (4. の結果を目標にする)
#      押し込み後の横並び移動も計画するなら --side-by-side-transition を付ける
python3 plan_handshake_motion.py

# 5. SMPL メッシュ + ロボットモデルを viser で表示 (4. の結果と、1. の骨格を対応づける)
python3 view_handshake_poses.py
```

`scripts/run_pipeline_test.py <人数>` は 1/2/4 (と `--viewer` 指定時は 5) を
順に実行する回帰テストで、毎回 `/tmp/aero_demo_pipeline_*` に作業ディレクトリを
作る (`--seed` で再現できる)。`--plan-motion` を付けると 4.5 も実行して
「経路上の干渉も含めて検証できた人数 (verified)」を集計に加え、
`--side-by-side-transition` を併せて付けると横並び移動も計画する。
`--plan-motion --viewer` なら、5 は `view_handshake_poses.py` の代わりに
軌道を再生できる `view_handshake_motion.py` を開く (横並び移動は押し込みに続けて
再生され、人の腕もロボットの手に追従する)。
`--input-set <ディレクトリ>` を付けると 1/2 を省き、保存した骨格・掌のセット
(例: [`docs/test_data.md`](docs/test_data.md) の `seed0_ik_targets/`) を使う。
各段階の図と数値は
[`docs/handshake_pipeline_stages.md`](docs/handshake_pipeline_stages.md)。

保存先を変えたい場合は、各スクリプトの `--input-dir`/`--output-dir`/
`--skeleton-dir`/`--handshake-dir` で明示的に指定できる
(例: `--output-dir /tmp/random_human_poses`)。`solve_palm_ik.py` が対象に
する人間の手は掌 JSON の `offered_hand` で決まる。
使うロボットの腕は人間の手の反対側。

上記の 3. を含め、データ作成・可視化・較正など本番パイプライン
に必須ではない開発・デバッグ用のプログラムは `tools/` (ROS 依存のものは
`tools/ros/`) にまとめてある。一覧・使い方は
[`docs/dev_tools.md`](docs/dev_tools.md) を参照。

## 実カメラ入力

実カメラ・実ロボットで動かすのは `scripts/ros/run_camera_pipeline_test.py`。
カメラ画像から骨格・掌を推定し、ARM を押す (または `--auto-arm`) と差し出し手の
判定 → IK → 軌道計画 → 横並び移動の計画までを行い、`--auto-execute` を付けたときだけ
実機 (台車・腕・首) を動かす (付けなければ viewer で確認するだけ)。
横並び移動が解けていない試行は実機を動かさない。

ふだんの実機での起動 (PC、ロボットの ROS マスターにつないだ端末で):

```bash
# 1. ロボットの圧縮画像を戻し、頭 -> カメラの TF を出す
roslaunch aero_demo decompress.launch
# 2. 録画 (任意、data/bags/camera_pipeline_<日時>.bag)
roslaunch aero_demo record_camera_pipeline.launch
# 3. ノード。viser の画面がブラウザで開くので、ARM を押す
python3 scripts/ros/run_camera_pipeline_test.py --auto-execute
```

知らない人の試行ではカメラ画像を残さない: 録画を `save_images:=false`、ノードを
`--no-save-images` 付きで起動する (検出結果は `~detections` と `record.json` に残る)。

発話には VOICEVOX エンジンが要る (`--voicevox-url`、起動時に応答を確かめ、
応答しなければ赤字で警告する)。起動時にロボットとの時計ずれを見つけると
`tools/sync_robot_clock.ps1` のタスクで合わせる (`--no-clock-sync` で警告だけ)。
トピック名・判定のしきい値・横並び移動の待ち時間などは引数ではなく
`run_camera_pipeline_test.py` 冒頭の定数 (`COLOR_TOPIC`・`OFFER_SCORE_MIN`・
`SIDE_BY_SIDE_DELAY` など)、実行速度の上限は `src/aero_demo/execution_timing.py` の
定数で決まる。

詳細ログ (`[debug]` など) は画面には出さず、
`/tmp/run_camera_pipeline_test_logs/<起動時刻>/` に起動時 (`startup.log`) と
試行 (人) ごと (`person_01.log`, ...) のファイルで保存する
(起動ごとに別のディレクトリで、最新は `latest` からたどれる)。

rosbag を再生すれば実カメラ・実ロボットなしで同じパイプラインを試せる。
切り出した試行の bag には再生手順をまとめた `replay.sh` がある
([`docs/test_data.md`](docs/test_data.md)):

```bash
bash data/real/2026-10-15/trial1_side_by_side/replay.sh
```

`--bag` で直接渡すこともできるが、初期化中に `/clock` が来ず止まることがある
(既知の問題。回避策は [`docs/jax_compilation_cache.md`](docs/jax_compilation_cache.md) 6 節
と各試行の `replay.sh`)。

### 細い回線 (sanshiro など) ではロボットで検出する

WiFi「sanshiro」では、ロボットから PC へ流せるのが tailscale の中継 (DERP) 越しに
1〜2.5 Mbit/s (場所で大きく変わる) で、画像を PC へ送ると数秒遅れる。そのときは、
人・手の検出 (遠くを塗る・Holistic・Hands・深度での 3D 化・見張りの
PoseLandmarker) をロボットの `scripts/ros/robot_perception_node.py` で行い、PC は
結果だけ (1 組 1〜3 kB) を受けて判定・IK・計画を行う。ロボット
(aerov、i5-7500T) で 6〜9 組/秒、撮影から PC の判定まで中央 0.3 秒 (PC で検出する
ときより約 0.1 秒長い)。

ロボットには aero_demo を置かない (ロボットからは GitHub に入れず、Python も 3.8)。
`tools/robot_perception/deploy.sh` が使うファイルだけをロボットの `~/aero_perception/`
へ scp で写す: `robot_perception_node.py`・`tools/robot_perception/` の `run.sh`・
`record.sh`・`netlog.sh`・`setup_venv.sh`・`src/aero_demo/` のうち
`remote_perception.DEPLOY_MODULES` のモジュール・見張りのモデル
(`~/.mediapipe/models/pose_landmarker_lite.task`)・版 (`VERSION`)。初回は venv
`~/venv/aero_perception` (mediapipe 0.10.9) も作る。直すのは aero_demo の方で、
ロボットの上で直しても次に配ると上書きされる。ロボットのノードは写したコードの
中身のハッシュを結果に付けて送り、PC のノードは自分の木の同じファイルと違えば
起動直後に赤字で知らせる (配り忘れ・立ち上げ直し忘れ)。

```bash
# 1. PC (WSL) から配る (コードを変えたら毎回)
bash tools/robot_perception/deploy.sh
# 2. ロボットで起動 (Ctrl-C で止まる。ZBOX の GPU は使わない: 動かすと USB 3.0 の
#    ポートの機器が切れ aero_ros_controller が止まるので、EGL を mesa に向けている)
ssh -t leus@100.90.41.113 'bash ~/aero_perception/run.sh'
# 3. PC では decompress.launch を立てず (画像が回線を流れる)、頭 -> カメラの TF だけ出す
rosrun tf2_ros static_transform_publisher 0.02918 0.00703 0.19434 -0.004963 -0.024023 0.012764 0.999618 head_link camera_link
# 4. PC のノード (上のふだんの起動に --remote-perception <ロボットのノード名> を足す)
python3 scripts/ros/run_camera_pipeline_test.py --auto-execute --remote-perception /robot_perception
```

PC のノードの起動時に「ロボットのコードはこの木と同じです」と出れば配った版で
動いている。「実機への接続が完了しました」の後に赤字の警告 (action が応答しない)
が出たら実機の腕・首は動かせない。実行中に「ロボットの結果が 3 秒届いていません」
が出るのは、ロボットのノードが止まったか回線が途切れたとき (WiFi のアクセス
ポイントの切り替えでも数秒止まる)。

PC がロボットのトピックをそのまま受けると、/scan (40 Hz) だけで 2.4 Mbit/s、
/tf 0.7、/odom 0.3、コントローラの状態 0.3、動いている間の軌道のフィードバック
0.5 Mbit/s あり、回線 (DERP の中継で 1〜2 Mbit/s) が埋まって検出結果も
/joint_states も数秒遅れる。`--remote-perception` のときは、ロボットのノードが
絞って出し直す `/robot_perception/tf` (odom -> base_link は 25 Hz、腕・首のリンクは
2 Hz、map -> odom などの地図の変換は出さない)・`/robot_perception/scan`
(10 Hz・強度なし、差し出しの確定から前進前の向き直しまでだけ)・
`/robot_perception/odom` (10 Hz) を受け、使っていないコントローラの状態と軌道の
フィードバックは受けない。細い回線ではメッセージ 1 つごとに中継の上乗せが付くので、
量より数を減らすのが効く。
PC で /tf や画像を購読するほかのもの (rviz・`rostopic hz`・
`handshake_viewer.py --ros` など) は立てない。

録画も分ける。rosbag は PC のノードとは別に購読するので、ふだんの
`record_camera_pipeline.launch` を PC で立てると /scan・/tf などが絞る前の量で
回線に乗り、/joint_states が数秒遅れて実機の動作が止まる。

```bash
# PC: PC のノードの出力 (~detections・~status・~plan) とロボットへの指示だけ
# (検出結果 /robot_perception/frames はロボットで録る。PC で録ると 2 本目が流れる)
roslaunch aero_demo record_camera_pipeline.launch remote:=true
# ロボット: /scan・/tf・/joint_states・検出結果・コントローラなど (IMAGES=1 でカメラ
# 画像も、画像なしで 1 分約 30 MB、空きが 5 GB 未満なら録らない)
ssh -t leus@100.90.41.113 'bash ~/aero_perception/record.sh'
# 終わったらロボットの ~/aero_perception/bags/ から PC へ取ってくる (試行中は回線を使うのでしない)
scp leus@100.90.41.113:aero_perception/bags/robot_<日時>.bag data/bags/
```

通信量 (SIM の量など) を測るときは、ロボットで外への口と tailscale0 の量を、PC で
ノードのトピックごとの量を 1 秒ごとに記録し、区間 (起動・待機・ARM から実行の
終わりまで) ごと・トピックごとにまとめる。どちらも記録のために回線は使わない
(PC はノード自身が数えている値を読む)。

```bash
# 試行の前に
ssh leus@100.90.41.113 'bash ~/aero_perception/netlog.sh start'
python3 tools/robot_perception/busstats.py   # ノードと同じ rossetmaster/rossetip で、ノードより先に
# 試行の後に (busstats は Ctrl-C)
ssh leus@100.90.41.113 'bash ~/aero_perception/netlog.sh stop'
scp leus@100.90.41.113:aero_perception/netlog/net_<時刻>.csv data/net_usage/
python3 tools/robot_perception/summarize_net.py data/net_usage/net_<時刻>.csv data/net_usage/bus_<時刻>.csv
```

12/10 に SIM (USB テザリング、tailscale は中継のみ) で測ると、待機中の上りが
0.77 Mbit/s (1 時間あたり約 440 MB)、そのうち約 3 割は tailscale の外 (パケットごとの
中継の上乗せ) だった。片道の遅れは約 40 ms で、ばらつきは 99% が +0.17 秒以内。

カメラ画像は PC に届かないので、押し込み後などの画像は保存しない
(検出結果は `~detections`・`record.json` に残る)。画面の画像はロボットが骨格の
点を描いた 320 px の JPEG (0.5 Hz)。

次の詳細は [`docs/dev_tools.md`](docs/dev_tools.md) にまとめてある。

- bag 再生テストでの `--bag`/`--auto-arm`/`--no-wait-for-client`/`--no-robot-interface` の使い方
- `--auto-execute` で実機を動かすときの再生速度の決め方 (`BASE_MAX_VEL` など)・
  横並び移動の実行・ログの読み方
- 表示ツール `scripts/handshake_viewer.py` と `--no-viewer`

テストに使う実機データの一覧は [`docs/test_data.md`](docs/test_data.md)。

## 座標系

各 JSON の座標はロボット座標系 (x=前, y=左, z=上) で、両足が地面
(z=0) についた状態で保存される。掌のローカル座標系は
+x = 指先方向 (手首→指先)、+y = 手の甲→掌の方向 (掌の法線)、
+z = x × y。
