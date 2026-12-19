# 学習済み DRL モデルの学習条件

いま評価に使っている DRL モデルを，どの条件で・どの順にエピソードを進めて学習したかの記録。
別の PC で同じ手順で学習し直すために書いた。

- 記録のもと: 学習済みモデルのフォルダ（`data/drl/simulator_1/config_*/`）の `config.yaml` と `session/*.csv`，当時の `config/config.yaml` の git 履歴，コード
- `data/drl/` は git 管理外なので，各エピソードの記録（`session.csv`）とモデルの設定（`config.yaml`）を [drl-training/](drl-training/) に写した

## 対象のモデル

`data/drl/simulator_1/` の下にある config のうち，評価（`config/analysis/reports/*.yaml` の `drl_*`）で使っているのは次の 2 つ。

| フォルダ | 分析での手法名 | 状態量 | エピソード数 |
| --- | --- | --- | --- |
| `config_4` | `drl_proposed`（17 フェーズで評価），`drl_4phase`（同じモデルを 4 フェーズで評価） | 車両ごとの位置・速度・進路を含む（全部） | 135 |
| `config_5` | `drl_macro` | 車両ごとの位置・速度・進路を除く（マクロな状態量だけ） | 135 |

- `drl_4phase` は別に学習したモデルではない。`config_4` を test のときに `phases: 4` にして動かしたもの。学習し直すモデルは `config_4` と `config_5` の 2 つ。
- `config_4` と `config_5` の違いは `observation.vehicle` の `position` / `speed` / `route` だけ。エピソードの進め方は同じ。
- そのほかの config（参考）:
  - `config_1`, `config_2`, `config_6`: γ = 0.95 などで試したもの（40 / 10 / 0 エピソード）
  - `config_3`: `config_4` の movement ボーナスを 0.3 にしたもの（120 エピソード）。スモークテスト（`tests/vissim/test_smoke.py`）で使っている

## 学習の設定（config_4 / config_5 で共通）

いまの `config/config.yaml` の書き方で示す。いまの `config.yaml` の既定値と違う項目に **太字** で印を付けた。

| 項目（`controller.drl.` 以下） | 値 | 備考 |
| --- | --- | --- |
| `mode` | `train` | |
| `learning.learning_rate` | 1e-5 | |
| `learning.threshold` | 50 | |
| `learning.batch.number` / `size` | 20 / 128 | |
| `learning.epoch` | 1 | |
| `learning.weight_decay` / `norm_clip` | 0.0 / 1.0 | |
| `algorithm.apex.td_steps` | 1 | |
| `algorithm.apex.local_agent.update_interval` | 10 | |
| `algorithm.apex.target_network.update_interval` | 1000 | |
| `algorithm.apex.buffer.size` / `file_capacity` | 200000 / 10000 | |
| `algorithm.apex.buffer.priority.initial_value` | 500 | |
| `algorithm.apex.buffer.priority.reset.type` | `target` | |
| `decision_duration_steps` | 5 | |
| `observation.vehicle.number` | 10 | |
| `observation.vehicle.position` / `speed` / `route` | config_4: `true`，**config_5: `false`** | |
| `observation.lane.*`, `observation.road.*`, `observation.intersection.phase` | すべて `true` | |
| `exploration.random.type` | `top_k` | |
| `exploration.random.top_k.num_actions` | **4（当時の値は不明。下の「わかっていないこと」）** | 既定値は 8 |
| `reward.type` | `waiting_vehicles` | |
| `reward.common.gamma` | **0.8** | 既定値は 0.95 |
| `reward.waiting_vehicles.bonus` | pass 1.0，movement 0.1，spillback 0.0 | |
| `reward.waiting_vehicles.weight.type` | **`queue_exponential`** | 既定値は `queue_all_exponential` |
| `reward.waiting_vehicles.weight.exponential.half` | 50 | |
| `reward.waiting_vehicles.scaler` | `tanh_linear`，alpha 3 | |
| `network` | `proto`（いまの既定値のまま） | 層の数・圧縮率は [drl-training/config_4_config.yaml](drl-training/config_4_config.yaml) を参照 |
| `augmentation.enabled` | `true` | |

シミュレーションの設定:

| 項目 | 値 |
| --- | --- |
| `simulation.duration_seconds` | 500（エピソード 131〜135 だけ 1000） |
| `simulation.time_step_seconds` | 2 |
| `simulation.red_steps` | 1 |
| `simulation.max_workers` | 7 |
| `simulation.runtime.config_reload_enabled` | `false` |
| `experiment.seed` | 学習（train）では使われない。エピソードごとに 101〜10000 の乱数で決まる（`objects/simulation.py`）。使った seed は `session.csv` の `seed` 列に残っている |

### ε（ランダム行動の確率）

ε は `config.yaml` ではなく，レイアウトの `epsilons.csv` で交差点ごとに決まる。

- 7 交差点（`7-4-1`, `7-4-1-sb`）: 交差点 1〜7 に 0.3, 0.3, 0.2, 0.2, 0.1, 0.1, 0.1
- 9 交差点（`9-4-1-c-5`）: 交差点 1〜9 に 0.3, 0.3, 0.3, 0.2, 0.2, 0.2, 0.1, 0.1, 0.1

1 回の実行（`uv run main.py`）の中で，エピソードごとにこの割り当てを 1 つずつずらす（`objects/local_agents.py`）。ずらす量は「その実行の何エピソード目か」で決まり，実行し直すと 0 に戻る。エピソードを通して ε を小さくしていく仕組みはない。

## エピソードの進め方

エピソード 1 回 = 1 回のシミュレーション（500 秒）。(レイアウト, 流入) を固定して **10 エピソードを 1 回の実行で回し**，終わったら `config.yaml` のレイアウト・流入を書き換えて次の 10 エピソードを実行した。レイアウトは起動時に読み込むので，切り替えるときは実行し直す必要がある。

前回までのモデル・リプレイバッファ・エピソード数は `data/drl/simulator_1/config_*/` から読み込まれ，続きから学習する。

| エピソード | レイアウト | 流入 | 時間 [s] |
| --- | --- | --- | --- |
| 1–10 | `7-4-1` | `balanced_700` | 500 |
| 11–20 | `7-4-1` | `main-minor` | 500 |
| 21–30 | `7-4-1` | `unbalanced` | 500 |
| 31–40 | `7-4-1` | `balanced_800` | 500 |
| 41–50 | `7-4-1` | `balanced_600` | 500 |
| 51–60 | `7-4-1` | `balanced_500` | 500 |
| 61–70 | `7-4-1-sb` | `balanced_700` | 500 |
| 71–80 | `7-4-1-sb` | `main-minor` | 500 |
| 81–90 | `7-4-1-sb` | `unbalanced` | 500 |
| 91–100 | `7-4-1-sb` | `balanced_800` | 500 |
| 101–110 | `7-4-1-sb` | `balanced_600` | 500 |
| 111–120 | `7-4-1-sb` | `balanced_500` | 500 |
| 121–130 | `9-4-1-c-5` | `balanced_800` | 500 |
| 131–135 | `9-4-1-c-5` | `balanced_800` | **1000** |

- 7 交差点で 120 エピソード（2026-05-16〜05-23 ごろ），そのあと 9 交差点で 15 エピソード追加した（最後の保存は 2026-07-29）。
- 131–135 だけは 5 エピソードの実行で，シミュレーション時間が 1000 秒。
- 7 交差点・9 交差点とも，交差点はすべて十字路で各道路 2 車線（`shape: [2, 2, 2, 2]`）なので，全交差点が 1 つのモデルを共有する。
- エピソードごとの報酬・待ち行列長・seed は [drl-training/config_4_session.csv](drl-training/config_4_session.csv)，[drl-training/config_5_session.csv](drl-training/config_5_session.csv) にある。学習し直したときに学習曲線を比べるのに使える。

## 別の PC で学習し直す手順

1〜120 エピソードを学習し直す計画を `config/training/retrain_config_4.yaml` / `retrain_config_5.yaml` に書いた。
`uv run python -m training run retrain_config_4 retrain_config_5` で，下の 3〜5 を自動で行う（Claude Code では `/drl-train start`）。
保存先の番号は設定ごとの連番なので，新しい PC では `config_1`（config_4 の学習し直し），`config_2`（config_5）のようになり，元の番号とは一致しない。
以下は手で行うときの手順。

1. リポジトリを clone し，`uv sync` する。PTV Vissim 2021 を入れておく（CLAUDE.md の「実行環境」）。
2. `data/drl/` を空の状態で始める（新しい PC なら何もしなくてよい）。最初の実行で `data/drl/simulator_1/config_1/` ができ，以後同じ設定ならそこに続きが書き込まれる。
   - モデルのフォルダは，設定（`config.yaml` のうちネットワーク・報酬・状態量など）が一致するもので決まる。途中で設定を変えると別の `config_*` に分かれて最初からの学習になるので，ブロックの間で書き換えるのはレイアウト・流入・時間・エピソード数だけにする。
3. `config/config.yaml` を上の「学習の設定」に合わせる。`config_5` を作るときは `observation.vehicle` の `position` / `speed` / `route` を `false` にする。
4. 止めるタイミングは次のどちらかで指定する。
   - 当時のやり方: `stopping.type: episode` にして，`stopping.episodes` を 10, 20, 30, … と実行のたびに書き換える（`episodes` より先のエピソードから始めるとエラーになる）。
   - 書き換えを減らすなら: `stopping.type: interval`，`stopping.interval: 10` にすると，エピソード数が 10 の倍数になったところで止まる。最後の 131–135 は 5 エピソードなので `type: episode`，`episodes: 135` にする。
5. 表の順に `experiment.layout` / `experiment.inflow`（131–135 は `simulation.duration_seconds: 1000` も）を書き換えて `uv run main.py` を実行する。これを 14 回繰り返す。
   - 111–120 の実行が終わったら，9 交差点に進む前に `data/drl/simulator_1/config_*/` をフォルダごと別の場所にコピーしておく（120 エピソード目のモデルを残すため。理由は「わかっていないこと」）。
6. `config_4` と `config_5` は別々に学習する（`max_workers` の並列は 1 回の実行の中の交差点の並列で，2 つのモデルを同時に学習するものではない）。Vissim のライセンスが足りれば，別の worktree で同時に回してもよい。

ディスクは 1 モデルあたりリプレイバッファで最大 1 GB 程度（10000 件の `data_*.h5` が約 50 MB，最大 20 個），モデルとオプティマイザで 75 MB 程度（`config_5` は小さい）使う。

## 当時と違う点

- **コードの版**: 学習したときのコードは 2026-05 ごろ（コミット `58bf60ac4`〜`2a5bbe7e7`）と 2026-07 ごろ。その後，設定ファイルの書き方の変更（`be7d0d1c2`），レイアウトのフォルダ分け，エラー処理の整理などが入っている。いまの `develop` で学習し直すことを想定している（挙動が変わっていないことはテストとスモークテストで確かめている範囲で確認）。
- **seed**: 学習では毎エピソード乱数で seed が決まり，Python の `random` も固定していないので，同じ手順でも結果は完全には一致しない。比べるときは学習曲線（`session.csv` の `total_reward`, `avg_queue_length`）や評価結果で比べる。
- **途中の中断**: 元の `config_4` / `config_5` は表のとおり 10 エピソードずつ切れ目なく実行されている（ε の記録から確認）。学習し直す途中で止まった場合は，同じ設定で実行し直せば続きから始まる（ε の割り当てのずれ方だけ変わる）。

## わかっていないこと

次の 2 つは記録が残っておらず，学習した本人も覚えていない（2026-12-19 時点）。わかったらこの節を直す。

### ランダム行動の top_k の候補数（`exploration.random.top_k.num_actions`）

**状況**: 元の `config_4` / `config_5` を学習したときの値がわからない。学習中に値を変えた可能性が高い。

**わかっていること**:

- この項目はモデルのフォルダの `config.yaml` に保存されない（`objects/master_agents.py` で `action` を除いてから保存している）。`session.csv` などにも残らない。実行ログ（`logs/`）も残っていない。
- `config/config.yaml` の git 履歴では，学習期間中に次のように変わっている。コミットした時点の値しかわからないので，その間にコミットせずに変えた可能性もある。

  | コミットの日付 | 値 | そのころの学習 |
  | --- | --- | --- |
  | 2026-05-14 | 8 | 学習を始める前 |
  | 2026-05-16（`58bf60ac4`） | 17 | `config_4` の学習開始（エピソード 1–10。17 は全フェーズから一様に選ぶのと同じ） |
  | 2026-05-19〜05-23 | 4 | 7 交差点での学習（〜エピソード 120） |
  | 2026-05-24〜06-08 | 8 または 4 | 別の config（`config_3` など）の学習 |
  | 2026-07 | 4 | 9 交差点での追加学習（エピソード 121–135） |

- top_k は ε でランダム行動を選ぶときに，Q 値の上位いくつのフェーズから選ぶかを決める。ネットワークや報酬には関係しないが，集まる経験が変わるので学習の結果は変わりうる。

**学習し直すときの扱い**: 最初から最後まで **4** で学習する（5/19 以降のコミットがすべて 4 なので，当時の大部分に近いと考えられる）。元のモデルと条件が完全には同じでないことは，学習し直したモデルの記録にも書いておく。

### 評価結果を作ったときのモデルが何エピソード目までのものか

**状況**: いまある評価結果（`data/performance_metrics/` の `drl`）が，135 エピソード目のモデルで作られたものか，それより前の時点のモデルで作られたものかわからない。

**わかっていること**:

- モデルのファイルは学習のたびに上書きされ，途中の時点のモデルは残っていない。いまある `q_net.pth` は 135 エピソード目のもの（最後の保存は 2026-07-29）。
- `config.yaml` の git 履歴では，7 交差点の学習が終わる前（2026-05-19，`config_5` の学習は 05-23 まで続いた）にも `mode: test` で動かしたコミットがある。9 交差点の test も 2026-06 に行っている（このころのモデルは 120 エピソード目まで）。これらの結果が残っているのか，07-29 より後に作り直したのかは確かめていない。
- 評価結果のフォルダの設定（`config.yaml`）には，モデルのエピソード数は記録されない。

**確かめ方**: 評価結果のフォルダ（`data/performance_metrics/<レイアウト>/<流入>/simulator_*/drl/config_*/`）の中のファイルの更新日時を見て，2026-07-29 より前か後かで分ける。ファイルが多いので，対象のフォルダを絞って調べる。

**学習し直すときの扱い**: 120 エピソード目（7 交差点の学習が終わったところ）で `data/drl/simulator_1/config_*/` をフォルダごと別の場所にコピーしておく。こうすると，120 エピソード目と 135 エピソード目の両方のモデルで評価でき，元の評価結果がどちらの時点に近いかも比べられる。
