# simulator_drl

PTV Vissim を COM API 経由で動かし，信号機の制御手法を切り替えて比較評価するシミュレーターです。

| 制御手法 | `control_method` | 概要 |
| --- | --- | --- |
| 深層強化学習 | `drl` | Ape-X ベースの DQN（PyTorch）。交差点ごとにエージェントが現示を選ぶ |
| モデル予測制御 | `mpc` | 待ち車両数を目的関数として，予測ホライズン内の現示列を最適化する |
| SCOOT | `scoot` | 公開文献に沿って再現した SCOOT。上流の感知器の台数から周期流入パターンを作り，スプリット・オフセット・サイクル長を少しずつ調整する |
| 旧 SCOOT | `scoot_legacy` | 以前の実装。飽和度・待ち行列長に応じてスプリットとサイクル長を調整する（過去の結果と比べるために残している） |

## 目次

- [動作環境](#動作環境)
- [セットアップ](#セットアップ)
- [実行方法](#実行方法)
- [設定ファイル（config.yaml）](#設定ファイルconfigyaml)
- [DRL の学習とテスト](#drl-の学習とテスト)
- [出力データ](#出力データ)
- [レイアウト（道路網）](#レイアウト道路網)
- [結果の集計・可視化](#結果の集計可視化)
- [ディレクトリ構成](#ディレクトリ構成)

## 動作環境

- **Windows**（Vissim と `pywin32` の COM 呼び出しを使うため，Linux / Mac では動きません）
- **PTV Vissim**（COM サーバ `Vissim.Vissim` として登録されていること）
- **Python 3.11**（`.python-version` で指定。uv が自動で取得します）
- **GPU（任意）**: CUDA が使えれば自動で使います。torch は CUDA 12.6 版（cu126）を PyTorch の index から取得します

## セットアップ

パッケージ管理には [uv](https://docs.astral.sh/uv/) を使います。uv が入っていなければ PowerShell でインストールします。

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

リポジトリのルートで依存パッケージを入れます。`.venv/` が作られ，`pyproject.toml` と `uv.lock` の内容がインストールされます。

```powershell
uv sync
```

パッケージを追加・削除するときは `pip install` ではなく次のコマンドを使い，更新された `pyproject.toml` と `uv.lock` を一緒にコミットします。

```powershell
uv add <パッケージ名>
uv remove <パッケージ名>
```

## 実行方法

1. [config/config.yaml](config/config.yaml) で制御手法・レイアウト・流入パターンなどを設定する
2. ルートで実行する（仮想環境の有効化は不要）

```powershell
uv run main.py
```

実行すると Vissim が起動してレイアウトを読み込み，`simulator.time_step` 秒ずつシミュレーションを進めながら信号を制御します。

- Vissim の COM に接続できないときは，60 秒おきに再接続を試みます。
- 開始直後に 1 秒だけ進めて全信号を赤にし，信号の操作権を Python 側に移してから制御を始めます。
- 1 回の実行で回すシミュレーションの数は制御手法によって違います。

| 制御手法 | 1 回の実行で回すシミュレーション |
| --- | --- |
| `mpc` / `scoot` / `scoot_legacy` | 1 回（`simulation_time` 秒）で終了 |
| `drl`（`test`） | 1 回で終了 |
| `drl`（`train`） | 1 エピソードごとに Vissim を開き直し，`drl.stop` の条件を満たすまで繰り返す |

## 設定ファイル（config.yaml）

設定はすべて [config/config.yaml](config/config.yaml) で行います。`control_method` で選んだ手法のセクションだけが読まれます。

### `simulator`（共通）

| キー | 説明 |
| --- | --- |
| `control_method` | `drl` / `mpc` / `scoot` / `scoot_legacy` / `max_pressure` |
| `seed` | Vissim の乱数シード。`mpc`・`scoot`・DRL の `test` で使う（DRL の `train` では毎回 101〜10000 からランダムに選ぶ） |
| `layout_name` | `layout/` 以下のディレクトリ名（例: `7-4-1`） |
| `inflow_name` | 流入パターン名。`layout/<layout_name>/link_input_tags/<inflow_name>.csv` を使う（例: `balanced_800`） |
| `simulation_time` | 1 回のシミュレーションの長さ [s] |
| `time_step` | 制御の時間刻み [s]。1 ステップごとに現示を決めて Vissim を進める |
| `num_red_steps` | 現示を切り替えるときに挟む全赤のステップ数 |
| `max_workers` | 交差点ごとの処理を並列に回すスレッド数（シミュレーションを同時に複数回すわけではない） |
| `debug.flg` | true にすると，制御を始める前に 30 秒だけ Vissim を進める |
| `config_change.flg` | true にすると，実行中に書き換えた `config.yaml` を次のエピソードから反映する（DRL の長い学習向け） |

### `drl`

| キー | 説明 |
| --- | --- |
| `simulation_type` | `train`（学習）/ `test`（評価） |
| `num_phases` | 選べる現示の数（4 / 8 / 17）。現示の定義は [config/meta/phases/](config/meta/phases/) |
| `stop` | 学習の終了条件。`type: episode` なら累計 `episode` エピソードで終了，`type: interval` なら `interval` エピソードごとに終了 |
| `training` | 学習率，更新までに貯めるデータ数（`threshold`），バッチ，勾配クリッピングなど |
| `framework.apex` | TD ステップ数，ローカルエージェント・ターゲットネットワークの更新間隔，リプレイバッファ（サイズ・優先度） |
| `duration_steps` | 1 回選んだ現示を続けるステップ数 |
| `state` | 状態量のオン・オフ（車両・車線・道路・交差点の各スケール） |
| `action.random` | 探索時の行動の選び方。`normal`（一様）/ `top_k`（Q 値の上位 k 個から選ぶ）/ `num_vehs`（車両数に基づく） |
| `reward` | 報酬の種類（`waiting_vehicles` / `speedy_vehicles` / `throughput`）と，割引率などのパラメータ |
| `architecture` | Q ネットワーク（`proto`）の層数・圧縮率・初期化・活性化関数 |
| `data_augmentation.flg` | 交差点の対称性を使って学習データを増やすか |

### `mpc`

| キー | 説明 |
| --- | --- |
| `horizon` | 予測ホライズン（ステップ数） |
| `utilize_steps` / `remained_steps` | 最適化結果のうち実際に使うステップ数と，再最適化を始めるときに残っているステップ数 |
| `min_successive_steps` | 同じ現示を続ける最小ステップ数 |
| `num_max_changes` | 1 回の最適化で許す現示の切り替え回数 |
| `phases` | 交差点の形（3 / 4 / 5 差路）ごとの現示数 |
| `objective_function` | 目的関数の定義。`waiting_vehicles.definition` が 4 か 5 のときは新しい実装（`NewMpcController`）を使う |
| `bc_buffer.flg` | 行動クローン用のデータを保存するか |

### `scoot`

公開文献（Hunt et al. 1981, TRRL LR 1014; Robertson & Bretherton 1991, IEEE Trans. Vehicular Technology 40(1)）に沿って再現した SCOOT です。SCOOT は商用の製品で細部は公開されていないので，論文などでは「SCOOT-like」として扱ってください。計算は [objects/scoot.py](objects/scoot.py)，ステップごとの処理は [objects/scoot_controllers.py](objects/scoot_controllers.py) にあります。

- 使う情報は，流入道路の上流端の感知器（`input` 型の計測点）の台数だけです。サイクル内の位置ごとに指数平滑して周期流入パターンを作り，走行時間と Robertson の分散モデルで停止線への到着を予測します。
- **Split**: ステージが切り替わる前に，切り替えを `split.change_steps` だけ早める・そのまま・遅らせるのうち，切り替えで青の長さが変わる移動の飽和度の最大値が最も小さいものを選びます。保存している計画には `split.permanent_change_steps` だけ反映します。
- **Offset**: サイクルの最後のステージで 1 回，次のサイクルの始まりを `offset.change_steps` だけ早める・そのまま・遅らせるのうち，自分の流入リンクと下流の交差点の流入リンクの PI（遅れ + `offset.stop_weight` × 停止回数）が最も小さいものを選びます。
- **Cycle**: `cycle.interval` 秒ごとに，地域の中で最も混んでいる交差点の飽和度が `cycle.target_saturation` 以下になる最も短いサイクル長を選びます。
- 交差点のつながりは `road.upstream_road`（Vissim のコネクタから記録した道路のつながり）から求めます。つながった交差点のまとまりが 1 つの地域になり，地域の中は同じサイクル長で動きます（初期のサイクル長もそろえる必要があります）。隣とつながっていない交差点は Offset 最適化をしません。
- 飽和交通流率は `saturation_flow.per_lane` と，交差点の形・道路 type ごとの停止線の車線のまとまり（`saturation_flow.lane_groups`）から求めます。同じ車線を使う進路は右左折率で分け合います。

### `scoot_legacy`

以前の SCOOT 風の実装です（[objects/scoot_legacy_controllers.py](objects/scoot_legacy_controllers.py)）。スプリットの初期値（`initial.split`），サイクル長とスプリットの上下限（`limits`），飽和度・待ち行列長などに応じた調整の閾値（`adjustment`）を設定します。

### `save`

`performance_metrics` で保存する評価指標（待ち行列長・遅れ・速度・計算時間・流出台数・現示・報酬）を選びます。`road_scale_flg` を true にすると，流入道路ごとの結果も保存します。`drl` ではモデルとリプレイバッファを保存するかを選びます。

## DRL の学習とテスト

### 学習（`simulation_type: train`）

- 交差点の形（道路数と車線数）ごとに 1 つの Q ネットワーク（マスターエージェント）を持ち，同じ形の交差点のエージェントがそれを共有して学習します。
- 学習データは `data/drl/simulator_<N>/config_<N>/` に保存されます。`simulator_<N>` と `config_<N>` は，その中の `config.yaml` に書かれた設定ごとに作られます。
- **同じ設定で実行すると，前回の続きから学習を再開します**（モデル・オプティマイザ・エピソード数を読み込む）。最初から学習し直したいときは，対応する `config_<N>` を消すか，設定を変えてください。
- `stop.episode` は**これまでの累計**のエピソード数です。保存済みのエピソード数がこれを超えていると `ValueError` で止まります。続けて学習するときは `stop.episode` を増やします。
- フォルダを選ぶときの照合には `layout_name` と `inflow_name` を使いません。そのため，**別のレイアウトでも交差点の形が同じなら同じモデルを使い回します**。
- 探索率 ε は交差点ごとに `layout/<layout_name>/epsilons.csv` で指定します（1 行目が交差点 1）。エピソードごとに 1 行ずつずらして割り当てるので，各交差点がいろいろな ε で学習します。
- 学習中は評価指標（`data/performance_metrics`）を保存しません。

### テスト（`simulation_type: test`）

- `train` と同じ `drl` の設定のまま `simulation_type` だけを `test` にして実行すると，学習済みのモデルを読み込んで 1 回だけシミュレーションします。
- ε は 0（常に Q 値が最大の現示を選ぶ）で，シードは `simulator.seed` を使います。
- 結果は `data/performance_metrics` に保存されます。

## 出力データ

`data/drl` と `data/performance_metrics` は git の管理対象外です。

### 評価指標（`mpc` / `scoot` / DRL の `test`）

```
data/performance_metrics/<layout_name>/<inflow_name>/
└── simulator_<N>/                 # num_red_steps, simulation_time, time_step, seed ごと
    ├── config.yaml
    └── <control_method>/
        └── config_<N>/            # 制御手法の設定ごと
            ├── config.yaml
            └── intersection_<id>/
                ├── performance_metrics.csv   # time, queue_avg, queue_max, delay_*, speed_avg, outflow, phase, (reward)
                ├── calc_time.csv             # mpc / drl のみ
                └── road_<order_id>/          # road_scale_flg が true のとき
```

設定が同じ既存のフォルダがあればそこに上書きし，なければ番号を 1 つ増やして新しく作ります。

### DRL の学習データ（`train`）

```
data/drl/simulator_<N>/
├── config.yaml                    # time_step, num_red_steps
└── config_<N>/                    # DRL の設定と交差点の形ごと
    ├── config.yaml
    ├── model/       # q_net.pth, target_q_net.pth
    ├── optimizer/   # optimizer.pth
    ├── buffer/      # リプレイバッファ
    └── session/     # session.csv（エピソードごとの記録）, session.json, active_phases.csv, epsilon_record.csv
```

## レイアウト（道路網）

### 命名規則

```
<交差点数>-<1 交差点あたりの道路数>-<道路 type>[-c-<右左折率 ID>][-sb | -nb]
```

| 部分 | 意味 |
| --- | --- |
| 交差点数 | 道路網に含まれる交差点の数（1, 4, 7, 9, 16, 20） |
| 道路数 | 3: 三差路，4: 十字路，5: 五差路 |
| 道路 type | `roads.csv` の `type`（下の表） |
| `c-<ID>` | 全交差点で使う右左折率のテンプレート ID（[turn_ratio_4.csv](config/meta/turn_ratio/turn_ratio_4.csv)。1: 均等，2: 左折が多い，3: 直進が多い，4: 右折が多い，…） |
| `-sb` | short branch。右折分岐を短くした版（分岐長 30 m。通常は 50 m） |
| `-nb` | no branch。右折分岐がない版 |

道路 type は車線の構成と進路の割り当てを表します（SCOOT では十字路のみに対応）。

| type | 分岐前 | 分岐後 | 進路 |
| --- | --- | --- | --- |
| 1 | 1 車線 | 2 車線 | 左車線: 左折・直進，右車線: 右折 |
| 2 | 2 車線 | 3 車線 | 左車線: 左折・直進，中央車線: 直進，右車線: 右折 |
| 3 | 分岐なし | - | - |

### すぐに使えるレイアウト

今のコードは流入パターンを `link_input_tags/` フォルダから読むため，このフォルダがあるレイアウトだけが動きます。DRL ではさらに `epsilons.csv` が必要です。

| レイアウト | mpc / scoot | drl | 流入パターン |
| --- | --- | --- | --- |
| `1-4-1` | ○ | × | `balanced_500`〜`balanced_800` |
| `7-4-1`, `7-4-1-sb`, `7-4-1-nb` | ○ | ○ | `balanced_500`〜`balanced_800`, `main-minor`, `unbalanced`（`-nb` は `balanced_400` もある） |
| `9-4-1-c-1`〜`9-4-1-c-7`（`-sb` 付きも） | ○ | ○ | `balanced_500`〜`balanced_800`, `main-minor`, `unbalanced_1`〜`unbalanced_5` |

`1-4-2`, `4-4-*`, `9-3-1`, `9-4-1`, `9-4-2`, `9-5-1`, `16-4-*`, `20-4-*` は旧形式（`link_input_tags.csv` が 1 ファイルだけ）なので，そのまま指定すると `FileNotFoundError` になります。使うときは `link_input_tags/<流入名>.csv` の形に直してください。

### レイアウトのファイル

`layout/<layout_name>/` に次のファイルを置きます。

| ファイル | 内容 |
| --- | --- |
| `network.inpx`, `network.layx` | Vissim のネットワークとレイアウト。Vissim で編集し，手で書き換えない |
| `roads.csv` | 道路（`id`, `max_speed`, `type`） |
| `road_link_tags.csv` | 道路と Vissim のリンクの対応（`road_id`, `link_id`, `type`: `main` / `right` など） |
| `intersections.csv` | 交差点（`id`, `num_roads` など） |
| `intersection_road_tags.csv` | 交差点と道路の対応（`type`: `input` / `output`，`order_id`: 交差点内での道路の順番） |
| `intersection_turn_ratio_tags.csv` | 交差点の流入道路ごとの右左折率テンプレート ID |
| `link_input_tags/<流入名>.csv` | 流入リンクごとの交通量（`link_id`, `input_volume` [veh/h]） |
| `epsilons.csv` | DRL の交差点ごとの探索率 ε（DRL のみ必要） |

交差点の形ごとの現示の定義は [config/meta/phases/](config/meta/phases/) に，右左折率のテンプレートは [config/meta/turn_ratio/](config/meta/turn_ratio/) にあります。

## 結果の集計・可視化

[misc/analysis/](misc/analysis/) に集計・可視化のスクリプトがあります。各ディレクトリの `config.yaml` で対象（レイアウト・制御手法・指標など）を指定してから，スクリプトを実行します。

```powershell
uv run misc/analysis/performance_metric_box_plots/single/plot.py
```

- `data/performance_metrics`（DRL の学習経過は `data/drl`）を読み込み，結果を `data/analysis/<スクリプト名>/` に出力します。
- 図の体裁（サイズ・フォント・線幅など）は [config/figure_config.yaml](config/figure_config.yaml) で共通に設定します。

| スクリプト | 内容 |
| --- | --- |
| `performance_metric_box_plots` / `_bar_plots` | 制御手法ごとの評価指標の箱ひげ図・棒グラフ |
| `performance_metric_stats` / `_ranking` | 評価指標の統計量・順位の CSV |
| `performance_metric_time_series_plots` | 評価指標の時系列（交差点・道路・車線単位） |
| `performance_trajectory_plots` | 複数交差点での評価指標の推移 |
| `reward_transition`, `reward_transition2`, `reward_stats` | DRL の学習中の報酬の推移と統計量 |
| `phase_distribution`, `phase_outflow` | 選ばれた現示の分布と，現示ごとの流出台数 |
| `calc_time_cdf_plots` | 計算時間の累積分布 |
| `num_best_plots` | 各手法が最良だった回数 |
| `calc_inflows`, `multi_intersection_input_calculation` | 流入交通量の計算 |

## ディレクトリ構成

| パス | 内容 |
| --- | --- |
| `main.py` | エントリポイント。`objects.vissim.Vissim` を作って `run()` する |
| `config/` | `config.yaml`（実験設定），`config.py`（設定の読み込みと保存先の決定），`figure_config.yaml`（図の体裁），`meta/`（現示・右左折率の定義） |
| `libs/` | 共通基盤（`Common`, `Object`, `Container`, `Executor`, `SharedResources` など） |
| `objects/` | シミュレーションの要素（交差点・道路・リンク・信号など）と制御器（DRL エージェント，MPC，SCOOT） |
| `objects/neural_networks/apex/` | DRL の Q ネットワーク |
| `objects/buffers/` | Ape-X のリプレイバッファ |
| `layout/` | 道路網ごとの Vissim ファイルと CSV |
| `misc/analysis/` | 結果の集計・可視化スクリプト |
| `data/` | 実験結果・学習データ |
| `results/plots/` | 出力図 |
| `docs/` | 開発メモ |

開発の進め方（ブランチ運用・コミット規約など）は [CLAUDE.md](CLAUDE.md) を参照してください。
