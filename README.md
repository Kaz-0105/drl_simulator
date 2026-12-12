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

設定はすべて [config/config.yaml](config/config.yaml) で行います。**各項目の意味・選べる値・コードでの使われ方・保存先フォルダとの関係は [config/README.md](config/README.md) にまとめています。**

`config.yaml` は次のセクションに分かれていて，`simulator.control_method` で選んだ手法のセクションだけが読まれます。

| セクション | 内容 |
| --- | --- |
| `simulator` | 制御手法・レイアウト・流入パターン・シード・シミュレーション時間・時間刻みなど，全手法に共通の設定 |
| `drl` | 学習とテストの切り替え，終了条件，学習のハイパーパラメータ，Ape-X，状態量，探索，報酬，Q ネットワークの構造 |
| `mpc` | 予測ホライズン，最適化結果の使い方，現示の数，目的関数 |
| `scoot` | ステージの並びと初期の長さ，サイクル長の範囲，車群分散モデル，飽和交通流率，Split・Offset・Cycle の最適化 |
| `scoot_legacy` | 旧 SCOOT のスプリット・サイクル長の初期値と上下限，調整の閾値 |
| `max_pressure` | 現示を選び直す間隔，数える車両，現示の数 |
| `save` | 保存する評価指標の選択 |

実験ごとによく変えるのは次の項目です。

| キー | 説明 |
| --- | --- |
| `simulator.control_method` | `drl` / `mpc` / `scoot` / `scoot_legacy` / `max_pressure` |
| `simulator.layout_name` | レイアウトのディレクトリ名（例: `7-4-1`）。`layout/` 以下から名前で探すので，グループのディレクトリは書かない |
| `simulator.inflow_name` | 流入パターン名（例: `balanced_800`） |
| `simulator.seed` | Vissim の乱数シード（DRL の `train` では使わない） |
| `simulator.simulation_time` | 1 回のシミュレーションの長さ [s]。動作確認では 200 秒程度に短くする |
| `drl.simulation_type` | `train`（学習）/ `test`（評価） |
| `drl.stop.episode` | 学習を終える累計エピソード数。続けて学習するときは増やす |

`simulator.num_red_steps` や `drl.num_phases`（`train` のとき）など，書き換えても今のコードでは効かない項目があります。一覧は [config/README.md の注意](config/README.md#注意-値を変えても効かない項目) を参照してください。

## DRL の学習とテスト

### 学習（`simulation_type: train`）

- 交差点の形（道路数と車線数）ごとに 1 つの Q ネットワーク（マスターエージェント）を持ち，同じ形の交差点のエージェントがそれを共有して学習します。
- 学習データは `data/drl/simulator_<N>/config_<N>/` に保存されます。`simulator_<N>` と `config_<N>` は，その中の `config.yaml` に書かれた設定ごとに作られます。
- **同じ設定で実行すると，前回の続きから学習を再開します**（モデル・オプティマイザ・エピソード数を読み込む）。最初から学習し直したいときは，対応する `config_<N>` を消すか，設定を変えてください。
- `stop.episode` は**これまでの累計**のエピソード数です。保存済みのエピソード数がこれを超えていると `ValueError` で止まります。続けて学習するときは `stop.episode` を増やします。
- フォルダを選ぶときの照合には `layout_name` と `inflow_name` を使いません。そのため，**別のレイアウトでも交差点の形が同じなら同じモデルを使い回します**。
- 探索率 ε は交差点ごとに `layout/<グループ>/<layout_name>/epsilons.csv` で指定します（1 行目が交差点 1）。エピソードごとに 1 行ずつずらして割り当てるので，各交差点がいろいろな ε で学習します。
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

道路網は `layout/<グループ>/<layout_name>/` に置き，`config.yaml` には `layout_name`（例: `9-4-1-c-3-sb`）だけを書きます。命名規則・各レイアウトの中身（交差点数・右左折率・右折分岐・流入パターン・使える制御手法）・ファイルの役割は [layout/README.md](layout/README.md) にまとめています。

| グループ | レイアウト | mpc / scoot / max_pressure | drl |
| --- | --- | --- | --- |
| `1-intersection/` | `1-4-1` | ○ | × |
| `7-intersections/` | `7-4-1`, `7-4-1-sb`, `7-4-1-nb` | ○ | ○ |
| `9-intersections/` | `9-4-1-c-1`〜`9-4-1-c-7`（`-sb` 付きも） | ○ | ○ |
| `legacy/` | 旧形式（`1-4-2`, `4-4-*`, `9-3-1`, `9-4-1`, `9-4-2`, `9-5-1`, `16-4-*`, `20-4-*`）。今のコードでは読めない | × | × |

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
| `config/` | `config.yaml`（実験設定。説明は [config/README.md](config/README.md)），`config.py`（設定の読み込みと保存先の決定），`figure_config.yaml`（図の体裁），`meta/`（現示・右左折率の定義） |
| `libs/` | 共通基盤（`Common`, `Object`, `Container`, `Executor`, `SharedResources` など） |
| `objects/` | シミュレーションの要素（交差点・道路・リンク・信号など）と制御器（DRL エージェント，MPC，SCOOT） |
| `objects/neural_networks/apex/` | DRL の Q ネットワーク |
| `objects/buffers/` | Ape-X のリプレイバッファ |
| `layout/` | 道路網ごとの Vissim ファイルと CSV（[layout/README.md](layout/README.md)） |
| `misc/analysis/` | 結果の集計・可視化スクリプト |
| `data/` | 実験結果・学習データ |
| `results/plots/` | 出力図 |
| `docs/` | 開発メモ |

開発の進め方（ブランチ運用・コミット規約など）は [CLAUDE.md](CLAUDE.md) を参照してください。
