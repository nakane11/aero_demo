# テストデータの置き場所と一覧

テストデータ (実機の rosbag・抽出フレーム・実機ログ・合成データ) はすべて
リポジトリ直下の `data/` に置く。`data/` は `.gitignore` 済みで git には
入らない (bag は 1 本 10〜20 GB あるため)。このファイルが唯一の一覧なので、
データを足したり消したりしたらここも直す。

```
data/
  bags/                 録画した全体 bag の一時置き場 (record_camera_pipeline.launch の既定)。
                        頭カメラ較正用の head_calib_*.bag もここ (dev_tools.md)
  real/                 実機・実カメラのデータ (日付ごと)
    <YYYY-MM-DD>_<名前>/  連続録画のセッション (bag + 抽出フレーム)
    <YYYY-MM-DD>/         実機デモの日 (logs/、試行の切り出し bag、画像)
  synthetic/            合成データ (generate_random_human_poses.py 以降の既定の入出力先)
  palm_offer_clips/     record_palm_offer_clips.py の既定の保存先 (現在は空)
  base_slip/            台車スリップ計測の結果 (CSV)
  palm_detector_compare/ compare_hand_detectors.py の結果
```

## run_camera_pipeline_test.py のテストにどれを使うか

| 確かめたいこと | 使うデータ | やり方 |
|---|---|---|
| 変更後も骨格検出から横並び移動の計画まで通るか (動作確認) | `real/2026-10-15/trial1_side_by_side/` | `bash replay.sh`。まずこれを回す (しゃがまないと届かない掌なので、成否は `LEG_LOW_SIDE_MARGIN_RATIO` で揺れる。下の注) |
| 左右どちらの腕でも通るか | 上に加えて `real/2026-10-13/trial22_side_by_side/` | trial1 は R手/l腕、trial22 は L手/r腕。trial22 は 0.5 倍速 (既定) で回す |
| 境界の試行で改善・悪化したか | `real/2026-10-15/trial2_side_by_side/` | 成功しない回が多い境界のケース。何回か回して成功率で比べ、1 回の失敗を回帰とみなさない |
| IK・軌道計画・横並びの成功率を実機の人で前後比較 | `real/2026-10-13/logs/` の 22 試行 (+ `real/2026-10-15/logs/` の 2 試行、`real/2026-10-22/logs/*` の 13 試行) | `tools/ros/resolve_saved_trials.py` で保存した skeletons/palms の JSON を解き直す (下記) |
| 差し出し判定 (どちらの手か・見逃し・誤トリガー) | `real/2026-09-30_session1/` (ラベル 167 件)、`real/2026-09-30_session3/` (差し出し無し) | `tools/tune_offer_selector.py` などで抽出フレームを評価する ([dev_tools.md](dev_tools.md)) |
| 複数人のときに差し出した人を見つけるか (見張り・見渡し・遠くを塗る) | `synthetic/multi_person_offer_20261127/` | `closed_loop/run_scene.sh` で閉ループの合成を流す (下の「合成データ」) |
| 人だかりで押し込み前の台車の補正 (スキャン照合) が正しいか | `synthetic/scan_correction_20261130/` | `run_scan_scene.sh` で実行まで流し、`tools/eval_scan_sim_truth.py` で本当の移動量と比べる (下の「合成データ」) |

- 切り出し bag の再生では、骨格検出が毎回少しずつ違うフレームで差し出しを判定するので、掌の向きが実機と数度〜数十度ずれる。結果は実機との一致ではなく、ARMED になった手と IK・軌道計画の成否で見る。
- 再生は `--no-robot-interface` で回すので、scan による台車位置の補正、押し込み直前の解き直し、実機での実行は試されない。これらを確かめるには実機が要る。
- 保存した JSON からの解き直しは、検出の揺れが入らないので、変更前後の比較に向いている (ただし解は回ごとに少しずれることがある。下の `seed0_ik_targets/` の注)。`tools/ros/resolve_saved_trials.py` はノードと同じ `HandshakePlanner` で解き、試行ごとの到達段階 (ik_fail / no_press / motion_ng / motion_ok / transition_ok) と、保存時の段階から変わった試行を出す。ノードのオプション (`--torso-surface-offset` など) はそのまま渡せる。roscore は不要。

  ```bash
  python3 tools/ros/resolve_saved_trials.py \
      data/real/2026-10-13/logs data/real/2026-10-15/logs --out /tmp/resolve.json
  ```
- 連続録画のセッション bag (`real/2026-09-*`) には /odom・/scan・/joint_states が入っていない。差し出し判定や起動・warmup の確認には使えるが、試行の通し確認には使わない。
- 合成データでの回帰テストは `scripts/run_pipeline_test.py` で行う (`run_camera_pipeline_test.py` は使わない)。`--plan-motion` のときは `plan_handshake_motion.py` を常に `solve_palm_ik.py` と並行して先に起動し、入力に依存しない warmup (約 40 秒) を IK と重ねる (順に実行した場合と結果は変わらない)。並行実行のため子プロセスには `XLA_PYTHON_CLIENT_PREALLOCATE=false` を渡している (GPU メモリを 75% ずつ確保すると後から起動した方が失敗するため)。

## 置き方の決まり

- `record_camera_pipeline.launch` は、再生に使う入力に加えて、実機の動作の事後解析用に各コントローラの goal/feedback/result・state、`/cmd_vel`、`/amcl_pose`、`/estop`、`/aero_hand/command`・`is_grasped` も録る (再生テストでは使わない)。2026-10-21 より前の bag と、`2026-10-21/` の切り出し 4 本にはこれらは入っていない。
- 実機の全体 bag は `data/bags/` に録る。テストに使う区間は
  `tools/ros/clip_bag.py` で切り出して `data/real/<日付>/<名前>/` に置き、
  元の全体 bag は消してよい。
- 切り出した試行には、同じディレクトリに `replay.sh` (再生手順と期待結果)、
  実機の `person_NN.log`、その試行の handshakes/motions/palms/skeletons の
  JSON を一緒に置く。
- `run_camera_pipeline_test.py` のログは起動ごとに
  `/tmp/run_camera_pipeline_test_logs/<起動時刻>/` に残る (消えないが、/tmp なので
  再起動で失われる)。試行ごとの skeletons/palms/handshakes/motions の JSON も、
  `--save-dir` を指定しなければ同じディレクトリに保存される。押し込み後の画像
  (`/tmp/aero_demo_grasp_captures`) と手の再検出に失敗したときの画像
  (`/tmp/aero_demo_refine_failures`) は `--save-dir` を指定しないと別に /tmp に出る。
  実機デモの後に `data/real/<日付>/` の `logs/`・`grasp_captures/`・
  `refine_failures/` へ移す。
- 知らない人の試行はカメラ画像を残さない: `record_camera_pipeline.launch save_images:=false`
  (カラー・深度・圧縮画像を録らない) と `run_camera_pipeline_test.py --no-save-images`
  (押し込み後・再検出失敗の PNG を書かず、各フレームの Hands の検出結果を `record.json` に残す)
  を併用する。この bag は画像が無いので bag 再生テストには使えないが、ノードの
  `~detections` (処理したフレームごとの 2D/3D 骨格・Hands の手・掌・差し出し判定の内訳、
  JSON の `std_msgs/String`、約 12KB/フレーム) と `~status`・`~plan` を録るので、
  検出・判定・計画は画像なしで追える (画像ありの bag にも入る。2026-10-23 より前の bag には無い)。
  試行ごとの skeletons/palms/handshakes/motions の JSON とログは画像なしでも残るので、
  IK・軌道の解き直し (`tools/ros/resolve_saved_trials.py`) はそのまま使える。

## 実機・実カメラ (`data/real/`)

### 連続録画のセッション (差し出し判定の評価用)

骨格・掌・骨格重畳画像は `tools/ros/extract_skeletons_from_bag.py` で抽出
したもの。`palms/*.json` の `human_label` は `tools/label_offer_images.py`
で人が付けた正解ラベル。どの bag にも /camera の画像・camera_info と /tf
(/tf_static) だけが入っている (/odom・/scan・/joint_states は無い)。

| ディレクトリ | bag | フレーム (ラベル) | 用途 |
|---|---|---|---|
| `2026-09-17_session1/` | session1.bag (53 秒・13 GB) | 19 (R 7 / L 4 / null 8) | jax キャッシュの実ノード検証 ([jax_compilation_cache.md](jax_compilation_cache.md)) |
| `2026-09-30_session1/` | session1.bag (95 秒・24 GB) | 167 (R 62 / L 62 / null 43) | 差し出し見逃しの解析、人体の胴体の大きさの検証 ([ik_and_motion_constraints.md](ik_and_motion_constraints.md)) |
| `2026-09-30_session3/` | session3.bag (49 秒・12 GB) | 79 (全部 null) | 差し出していない場面 (誤トリガーの評価) |

### 実機デモの日

| ディレクトリ | 中身 |
|---|---|
| `2026-09-11/` | `toggle_grasp_*.jsonl` (グリッパの把持状態・温度・電流のログ) |
| `2026-10-02/`, `2026-10-05/` | `grasp_captures/` (押し込み後の画像)、`refine_failures/` (手の再検出に失敗したときの画像) |
| `2026-10-13/` | `logs/` (試行 1〜22 の実機ログと JSON。実機 22 人の IK・横並びの再現ベンチに使う)、`grasp_captures/`、`refine_failures/`、`trial22_side_by_side/` |
| `2026-10-15/` | `logs/` (試行 1・2)、`grasp_captures/`、`refine_failures/`、`trial1_side_by_side/`、`trial2_side_by_side/` |
| `2026-10-16/` | `trial3_side_by_side/`、`trial6_side_by_side/` (試行 3・6 の person_NN.log・JSON と、その試行の `grasp_captures/`・`refine_failures/` を中に置いた) |
| `2026-10-21/` | `trial1_side_by_side/`、`trial2_ik_fail/`、`trial3_side_by_side/`、`trial4_side_by_side/` (切り出し bag・person_NN.log・JSON・`replay.sh`、成功した試行には押し込み後の `grasp_captures/`) |
| `2026-10-22/` | `logs/<起動時刻>/` (起動 5 回・計 13 試行。下の表)、`grasp_captures/` (押し込み後の画像 7 個)、`refine_failures/` (`20261022_181435`、record.json のみ) |

10/22 の `logs/` は起動が 5 回あり `person_NN.log` の名前が重なるので、10/13 のように
`logs/` 直下へまとめず、起動ごとのサブディレクトリ (`/tmp/run_camera_pipeline_test_logs/<起動時刻>/`
をそのまま。skeletons/ palms/ handshakes/ motions/ person_NN.log startup.log) にした。
試行はすべて L手/r腕。

| 起動 | 試行 | 内容 | 全体 bag |
|---|---|---|---|
| `20261022_154229` | 3 | 試行1 IK 失敗、試行2・3 横並びまで実行 | 15-52-08、15-53-29 |
| `20261022_155643` | 1 | 試行1 横並びまで実行 | 15-57-54 |
| `20261022_160029` | 4 | 試行1 IK 失敗、試行2 軌道 NG (干渉検証)、試行3・4 横並びまで実行 | 16-01-13、16-05-25 |
| `20261022_161835` | 2 | 試行1 軌道 NG (干渉検証)、試行2 横並びまで実行 (「離れてから近づく・手が下がらない」と報告した試行。16:20:35〜16:21:11 付近) | 16-19-15 |
| `20261022_170254` | 3 | 試行1 IK 失敗、試行2・3 横並びまで実行 (試行3 は hover で手を再検出できず no_hand、押し込み後の画像 0 フレーム) | 17-03-43、18-13-47 |

- 横並びまで実行した 8 試行は、どれも裏の計画を実行している (ログの「裏の計画の
  横並び移動を使います」)。ただし motions の JSON には裏の計画 (`transition_refined`)
  が入っていない (当時のコードは保存していなかった)。
- 全体 bag 8 本 (計 約 205 GB) は `data/bags/camera_pipeline_2026-10-22-*.bag` に残っている:
  15-52-08、15-53-29、15-57-54、16-01-13 (62 GB)、16-05-25、16-19-15、17-03-43、18-13-47。
  まだ切り出していない (候補は 16-19-15 の試行2)。

### 試行の切り出し bag (再生テスト用)

`run_camera_pipeline_test.py` に入力される /camera の画像・camera_info、
/tf・/tf_static に加えて、実機の /odom・/scan・/joint_states も入っている。
それぞれの `replay.sh` を実行すると、専用の roscore で bag を再生して、
差し出し判定から横並び移動の計画までを実機なし (`--no-robot-interface`) で
確認できる。結果は `/tmp/run_camera_pipeline_test_logs/latest/person_01.log` に出る。
各ディレクトリの `replay_results/` には、過去に再生したときの JSON を置いてある。

`replay.sh` は最初の `[result]` (成功・失敗とも) が出た 3 秒後に残りの再生を打ち切る。
`--no-robot-interface` では ARMED 後の区間は使われないので、bag を最後まで再生して
待つ約 1 分を省ける。
bag の最後まで再生したいときは `EARLY_STOP=0 bash replay.sh`。warmup は jax の
キャッシュが温まっていれば約 45 秒だが、solve_palm_ik.py などを変更した直後の
初回はキャッシュミスで約 100 秒かかる。何回も回して成功率を見るときは、初回を
捨ててから測る。

| ディレクトリ | 区間 (元 bag) | 実機の試行 | 再生の結果 |
|---|---|---|---|
| `2026-10-13/trial22_side_by_side/` | 22:08:46.0〜22:09:20.0 (34 秒) | L手/r腕、横並びまで成功 | 0.5 倍速 2/2、等速 4/5 成功 (等速は掌の向きが 6〜20° ずれる) |
| `2026-10-15/trial1_side_by_side/` | 17:12:08.5〜17:12:46.0 (37.5 秒) | R手/l腕、横並びまで成功 | 0.5 倍速で 1/3〜3/3 と揺れる (`LEG_LOW_SIDE_MARGIN_RATIO` の境界のクリップ。下の注) |
| `2026-10-15/trial2_side_by_side/` | 17:13:50.2〜17:14:25.5 (35.3 秒) | R手/l腕、横並びまで成功 (scan 補正 16 cm、押し込みの解き直しは too_large) | 0/5〜1/4 (掌の向き次第の境界のケースで、`LEG_LOW_SIDE_MARGIN_RATIO` にも効かれる。下の注) |

**trial1・trial2 の結果について**: 足首・膝の低い側の制限 `LEG_LOW_SIDE_MARGIN_RATIO` (`solve_palm_ik.py`、0.3) は、しゃがみすぎを抑えるための値である。この 2 つのクリップはしゃがまないと届かない掌なので、解けない回が多い (各再生で検出された掌・骨格を `resolve_saved_trials.py` で解き直すと、0.3 では 0/48、0.1 にすると 39/48)。これらのクリップを回帰テストに使うときは、この値による差であることに注意する。
| `2026-10-16/trial3_side_by_side/` | 20:07:01.1〜20:07:35.8 (34.7 秒、元は 20-06-35.bag) | R手/l腕、横並びまで成功 (hover で手を再検出できず no_hand 2 回、scan 補正は 1 回目だけ採用) | 未確認 |
| `2026-10-16/trial6_side_by_side/` | 20:11:14.7〜20:11:52.3 (37.6 秒) | R手/l腕、横並びまで成功 (hover で手を再検出できず no_hand 2 回、scan 補正 2 回) | 未確認 |
| `2026-10-21/trial1_side_by_side/` | 13:55:32.5〜13:56:11.0 (38.5 秒、元は 13-55-12.bag) | R手/l腕、横並びまで成功 (IK 0.5 秒) | 未確認 |
| `2026-10-21/trial2_ik_fail/` | 14:09:57.5〜14:10:08.0 (10.5 秒、元は 14-09-23.bag) | L手/r腕、**IK 失敗** (2.2 秒)。失敗の再現・手の出し方の発話の確認用 | 未確認 (期待結果が IK 失敗) |
| `2026-10-21/trial3_side_by_side/` | 14:10:13.0〜14:10:49.0 (36 秒、同上) | L手/r腕、横並びまで成功 (直前の IK 失敗の次の試行) | 未確認 |
| `2026-10-21/trial4_side_by_side/` | 14:13:47.0〜14:14:23.0 (36 秒、元は 14-13-29.bag) | L手/r腕、横並びまで成功 (後処理で 7 候補が落ちて 8 番目) | 未確認 |

10/21 の 4 本は `/tmp/run_camera_pipeline_test_logs/20261021_135339` (trial1) と `20261021_140832` (trial2〜4) の `person_NN.log`・JSON を各ディレクトリに置いた (person_01/01/02/03)。ディレクトリ名の trialN は切り出しの通し番号で、ログの試行番号とは違う。10/21 の元 bag 3 本 (計 54 GB) は `data/bags/` に残っている。

再生でつまずく点 (詳しくは各 `replay.sh` の冒頭):

- WSL のループバックでは roscore がハングするので、eth0 のアドレスで専用の
  マスター (ポート 11411) を立てる。
- `run_camera_pipeline_test.py --bag` は、/clock が来ないまま初期化の TF 待ちで
  止まる。初期化中は TF だけを先頭 1 秒ぶんループ再生し、warmup が終わってから
  全体を再生する。
- 骨格検出は起動直後の約 1.5 秒は人を出さないので、区間は ARMED の約 3 秒前
  から始める。

切り出しの例:

```bash
python3 tools/ros/clip_bag.py \
    data/bags/camera_pipeline_2026-10-15-17-11-48.bag \
    data/real/2026-10-15/trial1_side_by_side/camera_pipeline_2026-10-15_trial1_side_by_side.bag \
    --start '2026-10-15 17:12:08.5' --end '2026-10-15 17:12:46.0'
```

区間は `person_NN.log` の `[ARMED]` の約 3 秒前から、`実行を終了しました`
の 2〜3 秒後 (台車が止まるまで) にする。bag の時刻は録画した PC の時刻で、
ログの時刻と同じ時計なので、そのまま使える。

## 合成データ (`data/synthetic/`)

| ディレクトリ | 中身 |
|---|---|
| `random_human_poses/` ほか 3 つ | 40 人ぶん。IK 結果は古いコードのもの。今のコードで評価するときは `scripts/run_pipeline_test.py` で作り直す (seed を指定すれば再現できる) |
| `label_backup_20260902/` | 2026-09-02 時点の掌 JSON (100 人) のバックアップ |
| `seed0_ik_targets/` | **IK・軌道計画・横並び移動のパラメータを変えたときの前後比較用 (日常はこれを使う)**。下記 |
| `multi_person_offer_20261127/` | 複数人の差し出しの閉ループ合成 (8.6 GB)。下記 |
| `scan_correction_20261130/` | 人だかりでの押し込み前の補正 (スキャン照合) の閉ループ合成 (0.8 GB)。下記 |

### 閉ループの合成 (`multi_person_offer_20261127/`・`scan_correction_20261130/`)

`tools/ros/crowd_sim_camera.py` が、偽のコントローラ (`tools/ros/fake_aero_controllers.py`) の
首・台車の姿勢から、部屋 (7 x 6 m、床・壁・箱) と実機の bag から切り抜いた人の点群を描いて
カラー・深度を出す。首を振れば画像も変わるので、録画の再生では試せない見張り・見渡しを確かめられる。
専用の roscore で動かし、実機にはつながない。各ディレクトリの `README.md` に場面と結果がある。

- `multi_person_offer_20261127/`: ほかの人を選んでいる間に見渡しで差し出した人を見つける場面
  (`closed_loop/scene1_side_glance` など 4 つ)、計画まで。`VIEW=1` でノードの画面 (ポート 8090) で見られる。
  `crowd_bag_v2/` は人だかりを重ねた bag (再生用)。この場面の人は差し出しの確定までは通るが、
  IK は解けないことが多い (実行までは流せない)。
- `scan_correction_20261130/`: `crowd_sim_camera.py --scan` で実機と同じ形の /scan を出し、
  odom の増分に係数を掛けたスリップで本当の台車の姿勢を積む。スキャンにだけ出る歩く人も足せる。
  `--auto-execute` で補正・押し込みまで流し、ノードが測った移動量を本当の移動量と比べる。
  差し出す人は計画が通った 11/30 の実機の試行2 が素材。合成では hover での手の検出し直しは
  毎回失敗する (近距離の人の描き方のため)。部屋は実際より手がかりが少ないので、歩く人 30 人以上は
  実機より厳しい条件になる。
- 人の切り抜きのキャッシュは `~/work/crowd_data/cache` (`tools/crowd_sim_prepare.py` が使う)。
  場面の JSON から pkl を作り直すときに要る (消えたら bag から切り抜き直す)。

### `seed0_ik_targets/` (固定の比較セット)

`run_pipeline_test.py 400 --seed 0` が作る 400 人のうち、掌を差し出していて IK の
対象になる 67 人 (R 36 / L 31) の `skeletons/` と `palms/` を保存したもの。
残りの 333 人は掌を差し出していないので IK 以降を素通りし、成功数にも時間にも効かない。
そのため 400 人で回した結果と同じ数字が約 1/6 の人数で得られる (骨格生成の約 15 秒も省ける)。

```bash
cd scripts
python3 run_pipeline_test.py --input-set ../data/synthetic/seed0_ik_targets \
    --plan-motion --side-by-side-transition [--solve-args "..."] [--motion-args "..."]
```

- `--input-set` を付けると骨格生成・掌推定を省き、このセットを読み取り専用で使う (`num_people` は不要)。
  結果は `/tmp/aero_demo_pipeline_*` に出る。
- **ファイル名 (`human_NNN.json`) を変えたり、番号を詰め直したりしない。** `solve_palm_ik.py` は
  人ごとの乱数シードをファイル名の crc32 で決めるので、名前が変わると IK の結果が変わる。
- 集計は回をまたいで一致する: solved 56/67、後処理 44/67、軌道 verified 43/67。所要時間の大半は IK と
  横並び移動で、IK だけの変更なら `--plan-motion` を外すと solve のみで済む。
- **同じコード・同じ入力でも、人ごとの解は回ごとに少しずれる。** 67 人中 25 人程度で関節角などが
  1e-7 程度ずれ、human_096・270 は台車位置まで入れ替わる (集計の 56・44・43 は変わらない)。
  横並び移動の成否はこのずれで揺れ、verified 43 人のうち 34〜35 人。横並び移動の 1 人程度の差は
  変更の効果とみなさず、複数回回して比べること。人ごとの解を比べるときは、ずれが 1e-7 程度か
  台車位置の入れ替わりかを見て、変更による差と分ける。
- seed 0 は調整に何度も使っているため、採用を決める前に別の seed (`run_pipeline_test.py 400 --seed 1` など)
  でも同じ向きに動くことを確認する。
- 作り直すとき: `run_pipeline_test.py 400 --seed 0 --plan-motion` を回し、`handshakes/` の JSON で
  `target` が true の人だけ、`skeletons/` と `palms/` の同名ファイルを新しい `skeletons/`・`palms/` へコピーする
  (名前はそのまま)。`data/` は git に入らないので、消えたらこの手順で復元する。

`scripts/run_pipeline_test.py` は毎回 `/tmp/aero_demo_pipeline_*` に生成するので
(消されずに溜まる)、ここのデータは使わない。`--seed 0` の 400 人や 42 人のベンチマークは、
保存したデータではなくこのスクリプトで毎回作り直している。
