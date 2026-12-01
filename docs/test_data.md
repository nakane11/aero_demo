# テストデータの置き場所と一覧

テストデータ (実機の rosbag・抽出フレーム・実機ログ・合成データ) はすべて
リポジトリ直下の `data/` に置く。`data/` は `.gitignore` 済みで git には
入らない (bag は 1 本 10〜20 GB あるため)。このファイルが唯一の一覧なので、
データを足したり消したりしたらここも直す。

```
data/
  bags/                 録画した全体 bag の置き場 (record_camera_pipeline.launch の既定)。
                        今は 11/25〜12/01 の実機の bag を lz4 で残している (下の「全体 bag」)。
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
| 変更後も骨格検出から横並び移動の計画まで通るか (動作確認) | `real/2026-10-15/trial1_side_by_side/` | `bash replay.sh`。まずこれを回す (しゃがまないと届かない掌なので、成否は `LEG_LOW_SIDE_MARGIN_RATIO` で揺れる。下の注)。実機の前は trial22・trial1・trial2 の 3 本を 1 回ずつ流す |
| 今の実装で録った通しの試行 (うなずき・螺旋・押し込み直前の補正・横並び・前進・後退) | `bags/camera_pipeline_2026-11-30-17-39-38.bag` (A)、`bags/camera_pipeline_2026-11-30-15-00-36.bag` (A、押し込みの解き直しで掌を押し引きした試行) | 全体 bag なので `run_camera_pipeline_test.py --bag` で流す (下の「全体 bag」)。10 月の切り出しより新しい実装の動き (ボタンで ARM、首の見張りなど) で録ってある |
| B (横に立った人の下ろした手へ差し入れる、feature/b-lowered-hand) | `bags/camera_pipeline_2026-12-01-15-36-35.bag` (差し入れ 2 回成功、計画 11.6・14.2 秒)、`bags/camera_pipeline_2026-11-30-21-56-10.bag` (差し入れ 2 回)、`bags/camera_pipeline_2026-11-30-21-30-59.bag` (計画が通らない 2 回) | B のブランチで「B を始める」を押した時刻から再生する (下の「全体 bag」) |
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
- bag はすべて lz4 で圧縮してある (2026-12-01、容量を半分にするため)。`rosbag play`・Python の `rosbag.Bag` はそのまま読めるので、`replay.sh` や道具は変えなくてよい。圧縮を外したいときは `rosbag decompress <bag>`。新しく録った bag も、残すと決めたら `rosbag compress --lz4 <bag>` で縮める。
- 名前が `*_noimg.bag` の bag はカメラ画像 (カラー・深度) を落としたもの。ほかのトピック (`~status`・`~plan`・`~detections`、/odom・/scan・/joint_states、各コントローラの goal/feedback/result など) は全区間残っているので、試行の流れや実機の動きは追えるが、再生テストには使えない。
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
  `refine_failures/` へ移す。**その日のうちに移すこと。** 11/20〜12/01 のログと JSON は
  /tmp に置いたまま WSL を再起動して失われた (12/01)。この期間の試行は全体 bag の
  `~status`・`~plan`・`~detections` からしか追えない。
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
| `2026-09-17_session1/` | (消した。抽出したフレームとラベルだけ残す) | 19 (R 7 / L 4 / null 8) | jax キャッシュの実ノード検証 ([jax_compilation_cache.md](jax_compilation_cache.md))、済み |
| `2026-09-30_session1/` | session1.bag (95 秒) | 167 (R 62 / L 62 / null 43) | 差し出し見逃しの解析、人体の胴体の大きさの検証 ([ik_and_motion_constraints.md](ik_and_motion_constraints.md)) |
| `2026-09-30_session3/` | session3.bag (49 秒) | 79 (全部 null) | 差し出していない場面 (誤トリガーの評価) |

### 実機デモの日

| ディレクトリ | 中身 |
|---|---|
| `2026-09-11/` | `toggle_grasp_*.jsonl` (グリッパの把持状態・温度・電流のログ) |
| `2026-10-02/`, `2026-10-05/` | `grasp_captures/` (押し込み後の画像)、`refine_failures/` (手の再検出に失敗したときの画像) |
| `2026-10-13/` | `logs/` (試行 1〜22 の実機ログと JSON。実機 22 人の IK・横並びの再現ベンチに使う)、`grasp_captures/`、`refine_failures/`、`trial22_side_by_side/` |
| `2026-10-15/` | `logs/` (試行 1・2)、`grasp_captures/`、`refine_failures/`、`trial1_side_by_side/`、`trial2_side_by_side/` |
| `2026-10-16/` | `trial3_side_by_side/`、`trial6_side_by_side/` (試行 3・6 の person_NN.log・JSON と、その試行の `grasp_captures/`・`refine_failures/` を中に置いた。trial3 の bag は画像を落とした `*_noimg.bag`) |
| `2026-10-21/` | `trial1_side_by_side/`、`trial2_ik_fail/`、`trial3_side_by_side/`、`trial4_side_by_side/` (person_NN.log・JSON・`replay.sh`、成功した試行には押し込み後の `grasp_captures/`。bag は画像を落とした `*_noimg.bag` なので `replay.sh` は動かない) |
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
- 全体 bag 8 本は切り出さずに消した (12/01 の時点で既に無かった)。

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
| `2026-10-16/trial3_side_by_side/` | 20:07:01.1〜20:07:35.8 (34.7 秒、元は 20-06-35.bag) | R手/l腕、横並びまで成功 (hover で手を再検出できず no_hand 2 回、scan 補正は 1 回目だけ採用) | 画像を落とした (再生できない) |
| `2026-10-16/trial6_side_by_side/` | 20:11:14.7〜20:11:52.3 (37.6 秒) | R手/l腕、横並びまで成功 (hover で手を再検出できず no_hand 2 回、scan 補正 2 回) | 未確認 (`tools/ros/replay_press_in_refine.py` の例に使う) |
| `2026-10-21/trial1_side_by_side/` | 13:55:32.5〜13:56:11.0 (38.5 秒、元は 13-55-12.bag) | R手/l腕、横並びまで成功 (IK 0.5 秒) | 画像を落とした (再生できない) |
| `2026-10-21/trial2_ik_fail/` | 14:09:57.5〜14:10:08.0 (10.5 秒、元は 14-09-23.bag) | L手/r腕、**IK 失敗** (2.2 秒) | 画像を落とした (再生できない) |
| `2026-10-21/trial3_side_by_side/` | 14:10:13.0〜14:10:49.0 (36 秒、同上) | L手/r腕、横並びまで成功 (直前の IK 失敗の次の試行) | 画像を落とした (再生できない) |
| `2026-10-21/trial4_side_by_side/` | 14:13:47.0〜14:14:23.0 (36 秒、元は 14-13-29.bag) | L手/r腕、横並びまで成功 (後処理で 7 候補が落ちて 8 番目) | 画像を落とした (再生できない) |

10/21 の 4 本は `/tmp/run_camera_pipeline_test_logs/20261021_135339` (trial1) と `20261021_140832` (trial2〜4) の `person_NN.log`・JSON を各ディレクトリに置いた (person_01/01/02/03)。ディレクトリ名の trialN は切り出しの通し番号で、ログの試行番号とは違う。10/21 の元 bag は消した。10/16 trial3 と 10/21 の 4 本は、一度も再生で確かめておらず、実機前の 3 本と役目が重なるので、2026-12-01 に画像を落とした (JSON からの解き直しには使える)。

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

### 全体 bag (`data/bags/`、2026-11-25〜12-01)

録画した全体 bag を切り出さずに名前のまま残したもの (`camera_pipeline_<日時>.bag`、すべて lz4)。
対応する `person_NN.log`・JSON は失われたので (上の「置き方の決まり」)、試行の流れは
bag の `/run_camera_pipeline_test/status` (状態・段階・計画時間、約 1 Hz) で見る。
A は前へ差し出した手を取る通常の流れ (master)、B は横に立った人の下ろした手へ差し入れる流れ
(feature/b-lowered-hand、「B を始める」ボタン)。

「画像」の列: **全区間** は元のまま、時刻はその区間だけカメラ画像を残したもの (ほかのトピックは全区間)、
**noimg** は画像を落とした `*_noimg.bag`。区間を絞ったものも bag の時刻 (絶対時刻) は変えていないので、
時刻で区間を指定する道具はそのまま使える。bag の先頭からの秒で指定する道具が使う bag は全区間のまま残した。

| bag (日時) | 画像 | 中身 (status から) | 使っている道具・用途 |
|---|---|---|---|
| 11-25-21-28-57 | 全区間 | B の初期 (声で開始)。目のカメラ /openni_camera も録った版。横 0.56〜0.70 m の人 | B の計画・偽コントローラの実行の再生 (近い距離は 8〜11 秒・14〜19 秒) |
| 11-25-21-30-17 | noimg | 同上の 2 本目 | 目のカメラの確認 (済み) |
| 11-26-19-16-12 | 全区間 | B: 試行1 差し入れ | 人の立ち方の判定の確認 (19:16:23.5) |
| 11-26-19-18-13 | 全区間 | B: 試行2 計画だけ、試行3 差し入れ | 同上 (19:18:18.5、19:18:27.66) |
| 11-26-20-19-27 | 全区間 | B: 試行2・3 計画だけ、試行4 差し入れ | 同上 (20:19:34〜53) |
| 11-27-16-23-47 | noimg | A: 試行1 横並び・前進まで | |
| 11-27-17-12-34 | 全区間 | A: 試行1 IK が通らず差し出し直し、試行2 横並び・前進・後退 | 人だかりの合成の素材、`tools/eval_scan_crowd.py`・`eval_scan_chain_crowd.py` (先頭から 24〜34 秒) |
| 11-27-21-57-29 | 21:57:58〜 | B: 試行1 計画だけ、試行2 差し入れ (「体に寄りすぎ」) | 深度の肩の較正 (21:58:10〜24) |
| 11-30-14-34-55 | noimg | B: 計画だけ | |
| 11-30-14-35-47 | 全区間 | B: 試行2・3 差し入れ (手が人の胴体に当たった) | 検出率の集計 |
| 11-30-15-00-36 | 15:01:12〜 | A: 試行1 押し込み直前の解き直しで掌を押し引きした試行 (腰・膝の往復、master 455e5fe で直した)、横並び・前進・後退 | 押し込みの解き直しの確認 |
| 11-30-15-02-38 | 全区間 | A: 試行2 横並び・前進・後退 | スキャン補正の合成の差し出す人の素材 (先頭から 4.0〜8.6 秒、左手) |
| 11-30-16-28-48 | 16:29:35〜 | B: 待機点で止める試し 2 回 (首を掌へ向ける) | 深度の腕の面のずれ (16:29:52.8、16:30:30.4) |
| 11-30-17-09-16 | 17:09:28〜 | B: 待機点で深度の腕の面の補正 2 回 | 同上・前後のずれ (17:09:49〜17:10:30) |
| 11-30-17-21-32、17-23-06 | noimg | A: `--slow-hover-time 3` の 2 試行 (横並び・後退まで) | |
| 11-30-17-30-24 | 17:31:10〜 | B: 試行2・3 差し入れ (手が人の手より約 5 cm 後ろ)。試行1 (計画だけ) の画像は落とした | 前後のずれ (17:31:30.8、17:31:58.8) |
| 11-30-17-35-37、17-38-34 | noimg | A: 1 試行ずつ横並び・後退 | |
| 11-30-17-39-38 | 全区間 | A: 押し込み直前の補正 2 回とスキャン補正のある通しの試行 (横並び・前進・後退) | A の今の実装での通しの再生 |
| 11-30-18-55-50 | 18:55:55〜18:56:15、18:57:30〜 | B: 横に立つ人が映っているのに検出 0 人の区間 (status は待機のまま) | 人の検出・姿勢の棄却の確認 (18:56:02〜09、18:57:35〜44) |
| 11-30-20-36-42 | 全区間 | B: 人が見えない・動いたでやめ 3 回の後、差し入れ 2 回 (待機点で腕の面を測る) | 深度の肩の較正・手の検出 (20:36:56〜20:38:55) |
| 11-30-21-21-29 | noimg | B: 人が見えない・動いたでやめ 2 回 | |
| 11-30-21-30-59 | 21:31:43〜 | B: 計画が通らずやめ 2 回 | B の計画の失敗の再現 |
| 11-30-21-56-10 | 21:56:55〜 | B: 差し入れ 2 回 (計画 4.7・11.4 秒)。前半の「人が見えない」2 回の画像は落とした | B の通しの再生 |
| 12-01-15-36-35 | 全区間 | B: 差し入れ 2 回成功 (計画 11.6・14.2 秒、「見つけてから手を繋ぐまでが長すぎ」) | B の計画時間の短縮の比較 |

11/24 以前の全体 bag (11-18〜11-24) はもう無い。`docs/dev_tools.md` の例 (11-19-14-49-51、11-23-16-46-33) と
`tools/sbs_comfort_eval.py` の既定 (11-18・11-19 の bag) は、そのままでは動かない。

## 合成データ (`data/synthetic/`)

| ディレクトリ | 中身 |
|---|---|
| `random_human_poses/` ほか 3 つ | 40 人ぶん。IK 結果は古いコードのもの。今のコードで評価するときは `scripts/run_pipeline_test.py` で作り直す (seed を指定すれば再現できる) |
| `label_backup_20260902/` | 2026-09-02 時点の掌 JSON (100 人) のバックアップ |
| `seed0_ik_targets/` | **IK・軌道計画・横並び移動のパラメータを変えたときの前後比較用 (日常はこれを使う)**。下記 |
| `multi_person_offer_20261127/` | 複数人の差し出しの閉ループ合成 (4.3 GB)。下記 |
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
