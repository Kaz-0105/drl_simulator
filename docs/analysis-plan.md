# 分析・図の作成の再設計（ドラフト）

`misc/analysis/` の集計・描画スクリプトを整理し，足りない図を補い，まとめて作り直せるようにするための設計案。

- 作成日: 2026-12-12
- 状態: 段階 3 の途中（図・表のコードとレポートは作成済みで `develop` に入っている。残りは「段階 3 の引き継ぎ」の 3 の見比べ）。未決事項は末尾の「決めること」
- 対象: `develop`（6c9540718）時点の `misc/analysis/`，`libs/figure_config.py`，`config/figure_config.yaml`
- 関連: [testing-plan.md](testing-plan.md)，[refactoring-plan.md](refactoring-plan.md)

## 目的

1. **整理する。** 読み込み・集計・描画・保存を分け，各スクリプトに重複して書かれている処理を 1 か所にまとめる。
2. **漏れをなくす。** 「何を知りたいか」で図を分類し，分類ごとに足りない図を作る。
3. **まとめて作れるようにする。** 1 回のコマンドで，論文や報告に必要な図と表をすべて作り直せるようにする。
4. **Claude にも任せやすくする。** 図を作る手順と図を追加する手順を skill にまとめる。

## 現状

### スクリプトの一覧

| 分類 | スクリプト | 出力 | 対応している手法 |
| --- | --- | --- | --- |
| 手法の比較 | `performance_metric_box_plots/{single,multiple}` | 箱ひげ図＋点 | mpc, scoot, drl |
| 手法の比較 | `performance_metric_bar_plots` | 棒グラフ | mpc, scoot, drl |
| 手法の比較 | `num_best_plots/{single,multiple}` | 1 位になった回数の棒グラフ | mpc, scoot, drl |
| 時系列 | `performance_metric_time_series_plots/single_intersection/road_level` | 道路ごとの折れ線 | mpc, scoot, drl（描画は drl の 2 手法に固定） |
| 時系列 | `performance_metric_time_series_plots/single_intersection/lane_level` | 車線の種類ごとの折れ線 | mpc, scoot |
| 時系列 | `performance_metric_time_series_plots/multiple_intersection` | 道路網全体の折れ線 | mpc, scoot |
| 時系列 | `performance_trajectory_plots/multiple_intersection` | 2 指標の軌跡 | mpc, scoot |
| フェーズ | `phase_distribution` | フェーズの種類ごとの割合（積み上げ棒） | mpc, scoot, drl |
| フェーズ | `phase_outflow` | フェーズの種類ごとの時間・流出率・報酬 | drl（4-phase と proposed のみ） |
| 学習 | `reward_transition`，`reward_transition2` | 報酬の推移 | drl |
| 計算時間 | `calc_time_cdf_plots` | 計算時間の分布 | mpc |
| 表 | `performance_metric_stats/{single,multiple}`，`performance_metric_ranking`，`reward_stats` | CSV | — |
| 入力の作成 | `calc_inflows`，`multi_intersection_input_calculation` | 流入量の計算 | —（結果の分析ではない） |

### 問題点

- **読み込みの処理が重複している。** `data/performance_metrics/<layout>/<inflow>/simulator_*/<method>/config_*/intersection_*/` を走査し，`config.yaml` を分析用の設定と照らし合わせる処理が，ほぼすべてのスクリプトにそれぞれ書かれている（各 100 行前後）。
- **設定の照合が壊れやすい。** 「この結果はどの手法か」を，保存された `config.yaml` と分析用の `config.yaml` にコピーした設定の**完全一致**で判定している。設定項目が 1 つ増えるだけで，昔の結果を読めなくなる。分析用の `config.yaml` が数百行あるのもこのため。
- **手法の名前がスクリプトに埋め込まれている。** `macro` / `4-phase` / `proposed`（DRL），`4-phase` / `8-phase` / `17-phase`（MPC）が分岐として書かれている。`max_pressure` と `scoot_legacy` を読むスクリプトはない。
- **指標の定義が散らばっている。** 「小さいほうが良い指標」の一覧や `delay_type` の選び方が，スクリプトごとに書かれている。
- **single と multiple でほぼ同じコードがある。** 違いは道路ごとの値を集計するかどうかだけ。
- **書き方がそろっていない。** `main()` を持つスクリプトと，上から順に実行するスクリプトが混ざっている。
- **作り直せない図がある。** `results/plots/` の `green_rate_comparison`，`training_record`，`weight_comparison` を作ったスクリプトが残っていない。
- **まとめて実行する方法がない。** 図ごとに `config.yaml` を書き換えてスクリプトを 1 本ずつ実行している。

## 方針

1. **読み込み・集計・描画・保存を分ける。** 描画関数は「整然データ（tidy な `DataFrame`）と図の設定を受け取り，`Figure` を返す」だけにする。ファイルの走査と保存は描画関数の外で行う。
2. **実験結果は一覧表（カタログ）から選ぶ。** `data/` を 1 回走査して，結果 1 件を 1 行とする一覧表を作る。手法は「一覧表の絞り込み条件」として名前を付けて定義する（設定の完全一致はやめる）。
3. **手法・指標・図の種類を登録制にする。** 新しい手法や図を追加するときに，既存のコードを書き換えずに済むようにする。
4. **図の作成は宣言的に書く。** 「どの図を，どの条件で，どこに出すか」をレポートの YAML に並べ，1 回のコマンドで全部作る。
5. **今の図と同じものが出ることを確かめてから置き換える。** 移行が終わるまで，今のスクリプトは消さない。

## 図の分類（MECE）

図を「何を知りたいか」で 7 つに分ける。どの図も，このどれか 1 つだけに入るようにする。

| 問い | 分類 | 見る単位 |
| --- | --- | --- |
| どの手法が良いか | **A. 総合性能** | シナリオ（レイアウト × 流入 × 交差点）ごとの要約値 |
| 条件によってどう変わるか | **B. 条件への依存** | 流入量・レイアウト・パラメータを横軸にした要約値 |
| いつ差が出るか | **C. 時間変化** | 時系列 |
| どこで差が出るか | **D. 空間の違い** | 交差点・道路・車線ごと |
| なぜ差が出るか | **E. 制御の振る舞い** | フェーズの選択・切り替え・流出 |
| 学習はうまく進んだか（DRL） | **F. 学習過程** | エピソードごとの記録 |
| 実際に使えるか | **G. 計算コスト** | 制御 1 回あたりの計算時間 |

### 分類ごとの今ある図と足りない図

✅: 作成済み，⬜: 未作成（2026-12-19 時点）

| 分類 | 今ある図 | 足りない図（★: 優先して作りたいもの） |
| --- | --- | --- |
| A. 総合性能 | 箱ひげ図，棒グラフ，1 位の回数 | ✅ ★基準手法に対する改善率（`a_improvement`），✅ 同じシナリオの手法どうしの散布図（`a_scatter`） |
| B. 条件への依存 | なし（`weight_comparison` は作り方が残っていない） | ✅ ★流入量を横軸にした指標の折れ線（手法別，`b_sweep`），⬜ ★パラメータを変えたときの比較（`weight_comparison` の一般化），⬜ レイアウトの比較 |
| C. 時間変化 | 道路網・交差点・道路・車線の時系列，2 指標の軌跡 | ✅ 単位（道路網・交差点・道路・車線）を引数で選べる 1 つの時系列図にまとめる（`c_time_series`），⬜ 手法の差の時系列 |
| D. 空間の違い | なし（交差点ごとの値は箱ひげ図の点として出るだけ） | ✅ ★交差点 × 手法のヒートマップ（`d_heatmap`。値そのもの，または基準手法に対する変化率。`scale: network` ではシナリオ × 手法），⬜ 道路網の上に交差点の値を色で示す図（`intersections.csv` の `name` を格子の位置として使えるか要確認） |
| E. 制御の振る舞い | フェーズの割合，フェーズごとの流出率（`phase_outflow` は提案手法と `drl_4phase` の比較だけ） | ✅ ★`phase_outflow` を任意の 2 手法の比較にし，状態を減らした `drl_macro` とも比べられるようにする（`e_phase_outflow`），✅ ★フェーズの推移の帯グラフ（`e_phase_timeline`），✅ フェーズの切り替え回数・継続時間の分布（`e_phase_distribution`），⬜ 青時間の割合（`green_rate_comparison` を作り直す） |
| F. 学習過程 | 報酬の推移 | ⬜ ★学習の記録（`session.csv` の待ち行列長・更新間隔・エポック数，`epsilon_record.csv`。`training_record` を作り直す），⬜ `active_phases.csv` の推移 |
| G. 計算コスト | MPC の計算時間の分布 | ⬜ 手法ごとの計算時間の比較（DRL の推論時間は `calc_time.csv` に保存済み。SCOOT・Max-Pressure は保存していない） |
| 表 | 統計量，順位，外れ値，報酬の統計量 | ✅ 論文用の表（平均 ± 標準偏差，改善率）を LaTeX でも出せるようにする（`stats` の `tex`） |

## 構成

### ディレクトリ

分析は Vissim のシミュレーション（`objects/`）と独立しているので，トップレベルに `analysis/` パッケージとして置く。

```
analysis/
├── __main__.py           # コマンド（uv run python -m analysis ...）
├── catalog.py            # data/ を走査して実験結果の一覧表を作る
├── methods.py            # 手法の定義（名前 → 絞り込み条件）を読む
├── metrics.py            # 指標の定義（列名・単位・良い向き・ラベル）
├── loaders.py            # 一覧表の行から，時系列・要約値・学習記録を読み込む
├── summaries.py          # 時系列 → シナリオごとの要約値，改善率，順位
├── style.py              # 図の体裁（libs/figure_config.py を移したもの。段階 4 まで両方ある）
├── registry.py           # 図・表の種類の登録
├── report.py             # レポートの YAML を読み，図・表ごとの設定（FigureSpec）にする
├── runner.py             # レポートの図・表を作り，manifest.json と index.md を書く
├── plots/                # 1 図種 1 ファイル。分類の記号を接頭辞にする（common.py は共通の処理）
│   ├── a_box.py
│   ├── a_bar.py
│   ├── a_num_best.py
│   ├── a_improvement.py
│   ├── a_scatter.py
│   ├── b_sweep.py
│   ├── c_time_series.py
│   ├── c_trajectory.py
│   ├── d_heatmap.py
│   ├── e_phase_share.py
│   ├── e_phase_outflow.py
│   ├── e_phase_timeline.py
│   ├── e_phase_distribution.py
│   ├── phase_runs.py       # E の帯グラフと分布で共通の区間抽出
│   ├── f_reward.py
│   ├── f_training_record.py
│   └── g_calc_time.py
└── tables/
    ├── stats.py
    └── ranking.py

config/analysis/
├── methods.yaml          # 手法の定義
├── metrics.yaml          # 指標の表示名・単位（必要なら）
└── reports/
    ├── all.yaml          # 登録されている図をすべて作る
    └── <報告名>.yaml     # 論文・発表ごとの図の組み合わせ
```

- `misc/analysis/calc_inflows` と `multi_intersection_input_calculation` は結果の分析ではなく入力を作る道具なので，`misc/tools/` に移す。
- `config/figure_config.yaml` はそのまま使う。レポートごとに上書きできるようにする（論文用は大きな文字，スライド用は別の大きさ，など）。

### データの流れ

```
data/performance_metrics/...  ─┐
data/drl/.../session/...      ─┼─▶ catalog（一覧表） ─▶ methods で絞り込み ─▶ loaders（読み込み）
                               ┘                                                    │
                                                                                     ▼
                                     出力（PNG/PDF/CSV） ◀─ plots / tables ◀─ summaries（集計）
```

### 一覧表（カタログ）

`data/` を 1 回走査し，結果 1 件を 1 行とする `DataFrame` を作る。

| 列 | 例 | 出どころ |
| --- | --- | --- |
| `source` | `metrics` / `drl_session` | 走査したディレクトリ |
| `layout`，`inflow` | `7-4-1`，`balanced_500` | ディレクトリ名 |
| `simulator_id`，`control_method`，`config_id` | `1`，`drl`，`3` | ディレクトリ名 |
| `intersection` | `1` | ディレクトリ名 |
| `path` | 結果のディレクトリ | — |
| `sim.<キー>`，`cfg.<キー>` | `sim.time_step`，`cfg.reward.type` | `simulator_*/config.yaml` と `config_*/config.yaml` をそれぞれ平らにしたもの |

- 走査は数千ディレクトリになるので，結果を `data/analysis/.cache/catalog.pkl` に保存し，ディレクトリと `config.yaml` の更新時刻が変わったときだけ作り直す（parquet は依存が増えるので pickle にした）。
- 時系列の CSV はキャッシュしない。実データ（2026-12-12，6,202 交差点分）で，一覧表の作成は 5.1 秒（キャッシュがあれば 0.5 秒），3,210 交差点分の CSV の読み込みと要約は 6.4 秒だった。
- 今は `data/performance_metrics` だけを走査する（`source: metrics`）。学習の記録（`drl_session`）は F の図を移す段階 3 で足す。

### 手法の定義（`config/analysis/methods.yaml`）

手法に表示名を付け，一覧表の絞り込み条件で定義する。**指定したキーだけを比べる**ので，設定項目が増えても昔の結果を読める。

DRL の 3 手法は，提案手法から状態または行動を 1 つずつ減らした比較（アブレーション）になっている。

| 手法 | 状態 | 行動（フェーズ数） | 区別に使うキー（`drl/config_*/config.yaml`） |
| --- | --- | --- | --- |
| `drl_proposed`（提案手法） | マクロ＋ミクロ（車両ごとの位置・速度・経路） | 17 | `state.vehicle.{position,speed,route}` がすべて `true`，`num_phases: 17` |
| `drl_macro`（状態を減らした版） | マクロのみ | 17（提案手法と同じ） | `state.vehicle.{position,speed,route}` がすべて `false` |
| `drl_4phase`（行動を減らした版） | マクロ＋ミクロ（提案手法と同じ） | 4 | `state.vehicle.{position,speed,route}` がすべて `true`，`num_phases: 4` |

MPC は `mpc/config_*/config.yaml` の `phases.4-road`（4 / 8 / 17）でフェーズ数を区別する。

```yaml
methods:
  scoot:
    label: SCOOT
    where:
      control_method: scoot
      cfg.stages: {exists: true}
  mpc_4:
    label: MPC (4-phase)
    where:
      control_method: mpc
      cfg.phases.4-road: 4
      cfg.objective_function.signal_change.weight: 12
  drl_proposed:
    label: DRL (proposed)
    where:
      control_method: drl
      cfg.state.vehicle.position: true
      cfg.state.vehicle.speed: true
      cfg.state.vehicle.route: true
      cfg.num_phases: 17
  drl_macro:
    label: DRL (macro state)
    where:
      control_method: drl
      cfg.state.vehicle.position: false
      cfg.state.vehicle.speed: false
      cfg.state.vehicle.route: false
  drl_4phase:
    label: DRL (4-phase)
    where:
      control_method: drl
      cfg.state.vehicle.position: true
      cfg.state.vehicle.speed: true
      cfg.state.vehicle.route: true
      cfg.num_phases: 4
  max_pressure:
    label: Max-Pressure
    where:
      control_method: max_pressure
```

- `cfg.` の後は，その手法の `config_*/config.yaml` の中のキー。`simulator_*/config.yaml` のキーは `sim.` を付けて区別する（上の一覧表の `cfg.<キー>` もこれに合わせる）。
- シードやシミュレーション時間などの共通の設定は，レポートの `defaults` に `where` として書き，全手法に掛ける。報酬のように 1 つの手法の設定にしかないキーは `where_for: {drl: {...}}` に書き，その `control_method` の行にだけ掛ける（`where` に書くと，そのキーのない SCOOT などの行がすべて外れるため）。今の分析用 `config.yaml` に `drl` の設定を丸ごと書いている部分の代わり。
- レポートの `method_definitions` で，`methods.yaml` の手法の表示名・色・条件を上書きしたり，そのレポートだけで使う手法を足したりできる。
- 値の書き方は 3 通り: `キー: 値`（等しい。リストはそのまま比べる），`キー: {in: [...]}`（どれかに等しい），`キー: {exists: true | false}`（キーがある／ない）。一覧表にないキーを書くと警告を出す。
- 新しい `scoot` は `cfg.stages: {exists: true}` で区別する。今の `scoot/` の結果はすべて前の実装のものなので，[scoot-rerun-plan.md](scoot-rerun-plan.md) の移動が終わるまで `scoot` も `scoot_legacy` も 0 件になる。
- 条件だけで区別できないときは，`config_id` を直接指定してもよい。
- 1 つの手法に複数の `config_id` が当てはまるときは警告を出し，どれを使ったかを出力の記録（後述）に残す。
- 色と並び順も `methods.yaml` で決め，どの図でも同じ手法は同じ色にする。

### 指標の定義（`analysis/metrics.py`）

```python
METRICS = {
    'queue_avg': Metric(column='queue_avg', unit='m',    better='lower',  label='Average Queue Length'),
    'delay_avg': Metric(column='delay_avg_{delay_type}', unit='s', better='lower', label='Average Delay'),
    'speed_avg': Metric(column='speed_avg', unit='km/h', better='higher', label='Average Speed'),
    ...
}
```

- 「良い向き」をここだけで決め，1 位の判定・改善率・順位で共通に使う。
- `delay_type` はレポートの共通設定にする。

### 図の種類（`analysis/plots/`）

各ファイルに次のものを書き，`registry.py` に登録する。

```python
@registerPlot('a_box')
class BoxPlot(PlotBase):
    category = 'A'
    requires = 'summary'          # summary / time_series / session / calc_time（今は summary だけ）
    options = {'points': True, ...}   # この図だけの設定と既定値。レポートに知らない名前を書くとエラー

    def prepare(self, inputs, spec) -> pd.DataFrame:
        """読み込んだデータから，描画に使う整然データを作る（テストしやすい部分）"""

    def panels(self, df, spec) -> list[Panel]:
        """図 1 枚（ファイル 1 つ）ごとに整然データを分ける。既定は指標ごと"""

    def draw(self, panel, spec) -> Figure:
        """図 1 枚を描く。ファイルは書かない"""
```

- `prepare` は純粋な関数にし，pytest で値を確かめる（[testing-plan.md](testing-plan.md) と同じやり方）。
- `draw` は「例外なく描けて，軸の名前・目盛り・凡例が正しい」ことだけを確かめる（画像の比較はしない）。
- 単一交差点と複数交差点は `scale: intersection | network` の引数で切り替え，ファイルを分けない（`road | lane` は段階 3 で時系列を移すときに足す）。
- 表（`analysis/tables/`）は `@registerTable` で登録し，`make(inputs, spec)` で `DataFrame` を返す。`tex` を出す表は `toTex` も書く。

今ある図・表（段階 2）:

| 名前 | 分類 | 中身 | 置き換える今のスクリプト |
| --- | --- | --- | --- |
| `a_box` | A | 手法ごとの箱ひげ図＋点（点の色をレイアウトのグループで分けられる） | `performance_metric_box_plots/{single,multiple}` |
| `a_bar` | A | 交差点ごとの棒グラフ（レイアウト × 流入 × 指標ごとに 1 枚） | `performance_metric_bar_plots` |
| `a_num_best` | A | 1 位になった回数 | `num_best_plots/{single,multiple}` |
| `stats`（表） | — | 統計量・基準手法に対する変化率・1 位の回数（csv，tex） | `performance_metric_stats/{single,multiple}` |

### レポート（`config/analysis/reports/*.yaml`）

まとめて作る図を並べる。図ごとに必要な分だけ書き，残りは `defaults` を使う。

```yaml
name: paper_2026
output_dir: data/analysis/reports/paper_2026
defaults:
  layouts: [9-4-1-c-1, 9-4-1-c-2, 9-4-1-c-3, 9-4-1-c-4]
  inflows: [balanced_500, balanced_600, balanced_700, balanced_800]
  methods: [scoot, mpc_4, drl_macro, drl_4phase, drl_proposed, max_pressure]
  metrics: [queue_avg, delay_avg, speed_avg]
  delay_type: 1
  formats: [png, pdf]
figures:
  - plot: a_box
  - plot: a_improvement
    baseline: scoot
  - plot: b_sweep
    x: inflow
  - plot: c_time_series
    scale: network
    layouts: [9-4-1-c-3]
    inflows: [balanced_800]
  - plot: e_phase_share
  - plot: f_reward
    methods: [drl_4phase, drl_proposed]
tables:
  - table: stats
    formats: [csv, tex]
```

- `defaults` は全部の図・表に掛かり，図ごとに上書きできる。`name` は出力先のディレクトリ名（既定は図の種類の名前。同じ図を 2 回使うときは必須）。
- `defaults` の `formats` は図の形式（png / pdf）で，表には掛からない（表は項目ごとに書く。既定は csv）。
- `methods` を書いた順が図の並び順になる。結果が 0 件の手法は図から外す。
- `labels` に流入・レイアウトの表示名と，指標の表示名（`label`，凡例用の `short`，`unit`）を書ける。
- `method_definitions`・`where_for` は「手法の定義」を参照。書き方の全体は [analysis/report.py](../analysis/report.py) の先頭にある。

`reports/all.yaml` は「登録されているすべての図・表を既定の設定で作る」レポート（`figures: all`，`tables: all`）で，新しい結果が入ったときの確認に使う。

今の図を置き換えるレポート（段階 2）:

| レポート | 中身 |
| --- | --- |
| `single_7-4-1` | 7-4-1 系で SCOOT（前の実装）と DRL の 3 手法を交差点ごとに比べる（`a_box`，`a_bar`，`a_num_best`，`stats`） |
| `multiple_9-4-1` | 9-4-1 系で同じ 4 手法を道路網ごと（交差点の平均）に比べる（`a_box`，`a_num_best`，`stats`） |

前の SCOOT の結果はまだ `scoot/` にある（[scoot-rerun-plan.md](scoot-rerun-plan.md)）ので，2 つのレポートは `method_definitions` で `scoot_legacy` を「`control_method` が `scoot` か `scoot_legacy` で，`stages` がなく，前の実装の最終版の値」と定義し直している。`scoot_legacy/` に移した後もこのまま読める。

### コマンド

```bash
uv run python -m analysis list                       # 登録されている図・表と手法の一覧
uv run python -m analysis catalog                    # 一覧表を作り直して件数を表示
uv run python -m analysis run paper_2026             # レポートの図をすべて作る
uv run python -m analysis run paper_2026 --only a_box,b_sweep
uv run python -m analysis run all --dry-run          # 読み込む結果と出力先だけを表示
uv run python -m analysis run paper_2026 --jobs 6    # 図をプロセスで並列に描く
uv run python -m analysis --data-dir ../simulator_drl/data run paper_2026   # worktree から本体の data/ を使う
```

- `data/` の場所は `--data-dir` か環境変数 `ANALYSIS_DATA_DIR` で変えられる。一覧表のキャッシュは `<data>/analysis/.cache/catalog.pkl`。

- 出力先には図と一緒に `manifest.json` を書く。中身は，各図に使った `config_id`・件数・コミットのハッシュ・作成日時。どの結果から作った図かを後でたどれるようにする。
- 出力先に `index.md` も書き，作った図を一覧で見られるようにする。
- 出力先には図ごとに `data.csv`（`prepare` の出力）も書く。今のスクリプトの `performance_metric_df.csv` の代わり。
- 図どうしは独立しているので，`--jobs N` で並列に作れる（matplotlib はスレッドで安全に使えないため，プロセスで並列にする）。`prepare` は元のプロセスで行い，図 1 枚ずつの描画と保存をプロセスに分ける。読み込むデータが同じ図・表（同じ手法・条件・`delay_type` など）は，CSV を 1 回だけ読む。
- 同じ警告（1 つの手法に複数の結果が当てはまる，など）は，データを共有する図・表の分をまとめて 1 回だけ表示する。

## skill の導入

`.claude/skills/` に 2 つ置く。

| skill | 使う場面 | 中身 |
| --- | --- | --- |
| `make-figures` | 「この結果で図を作って」「論文用の図を作り直して」 | レポートの選び方と書き方，`analysis run` の実行，`manifest.json` と出力の確認，図を見て気づいたことの報告 |
| `add-plot` | 「〇〇の図を追加したい」 | 分類（A〜G）のどこに入るかの判断，`prepare` のテストを先に書く手順，登録，`all.yaml` への追加 |

- 実験を回すサブエージェント `experiment-runner` は，分析を `analysis run` で行うように書き換える（今は分析のやり方を毎回考えている）。
- skill は「手順」を書くもので，図の中身の仕様は `analysis/` のコードとこの文書に書く。

## テスト

- 小さな偽の `data/` ディレクトリ（2 レイアウト × 2 流入 × 4 手法 × 2 交差点，時系列は 10 行）を [tests/helpers/analysis_data.py](../tests/helpers/analysis_data.py) で `tmp_path` に作る（ファイルを置くより，値の決め方をコードで読めるようにするため）。
- `catalog.py`: 偽の `data/` から正しい一覧表ができること，`config.yaml` の入れ子が平らになること。
- `methods.py`: 絞り込みで正しい行が選ばれること，複数当てはまるときに警告が出ること。
- `summaries.py`: 要約値・改善率・1 位の回数が手で計算した値と一致すること。
- 移行のとき: 今のスクリプト（`performance_metric_stats/{single,multiple}`）の関数をその場で呼び，新しい集計と値が一致することを確かめる（[tests/integration/test_analysis_migration.py](../tests/integration/test_analysis_migration.py)）。実データを使うので `@pytest.mark.slow` にし，移行が終わったら消す。worktree からは `ANALYSIS_DATA_DIR` で本体の `data/` を指す。
  - わかったこと: 保存された DRL の設定にはすべて後から `reward.waiting_vehicles.bonus.spillback: 0.0` が増えていて，分析用の `config.yaml` にはこのキーがないため，**今のスクリプトは DRL の結果を 1 件も読めていない**（完全一致で判定しているため）。→ 2026-12-12 に `misc/analysis/` の分析用 `config.yaml`（14 ファイル）へこのキーを足して直した。
  - 意図した違い: 今のスクリプトは値のない組（報酬のない SCOOT の `reward`）にも欠損だけの行を出すが，新しい集計は出さない。
  - 段階 2: 2 つのレポート（`single_7-4-1`，`multiple_9-4-1`）の `a_num_best` の値が，今の `num_best_plots/{single,multiple}` の 1 位の回数と一致することも確かめている（レポートの手法の選び方まで含めた確認）。
- 図の種類・レポート・コマンド: `tests/unit/analysis/test_{plots,report,runner}.py`。偽の `data/` で，`prepare` の値，図の軸・凡例，出力ファイル・`manifest.json`，`--only`・`--dry-run`・並列での作成を確かめる。

## 進め方

| 済 | 段階 | 内容 | 終わりの条件 |
| --- | --- | --- | --- |
| 🔶 | 0 | この文書を決める | 「決めること」に答えが出る（5・8 が未決） |
| ✅ | 1 | `catalog`・`methods`・`metrics`・`loaders`・`summaries` を作る（TDD） | 今の `performance_metric_df.csv` と同じ値が出る（済: 2026-12-12） |
| ✅ | 2 | レポートとコマンドを作り，A（箱ひげ図・棒・1 位の回数）を移す | `analysis run` で今と同じ図が出る（済: 2026-12-12。下の「段階 2 の結果」） |
| 🔶 | 3 | C・E・F・G の今ある図を移す。時系列を 1 つにまとめる | 今のスクリプトの図をすべて新しい仕組みで作れる（図は作れる。旧スクリプトとの見比べが残り） |
| ⬜ | 4 | `misc/analysis/` の描画スクリプトを消す。入力の作成の道具を `misc/tools/` に移す | — |
| 🔶 | 5 | 足りない図（★）を作る。B・D を優先 | `all.yaml` で全分類の図が出る |
| ⬜ | 6 | skill を作り，`experiment-runner` を書き換える | Claude が skill を使って図を作れる |

✅: 済，🔶: 途中，⬜: 未着手（2026-12-19 時点）

### 段階 3 の結果（2026-12-12）

- C: 道路網・交差点・道路・車線の時系列を `c_time_series` にまとめ，2 指標の時間軌跡を `c_trajectory` に移した。
- E: フェーズ割合と，任意の 2 手法のフェーズ別流出・報酬比較を追加した。
- F: DRL の学習記録をカタログに加え，報酬推移と報酬統計表を追加した。
- G: 保存済みの `calc_time.csv` を読む計算時間分布を追加した。
- `all.yaml` の全図・表展開、実データの dry-run と C/E/F/G の描画を確認した。目視で軸・凡例を調整済み。旧スクリプトの図との直接比較は未実施。
- 確認: `pytest tests/unit/analysis -q` → 144 passed。

### 段階 3 の引き継ぎ（2026-12-19）

ブランチ `analysis-stage3`（origin に push 済み）。2026-12-19 に `origin/develop`（26bc85f22）の上に載せ直し，`uv run pytest` は 508 passed。

段階 3 の終わりの条件（今のスクリプトの図をすべて新しい仕組みで作れる）はまだ満たしていない。残りは次の順に進める。

1. [x] **段階 3 で足したコードの書き方を段階 2 にそろえる（挙動は変えない）。** → 済（2026-12-19）。偽のデータで 81 通りの設定の `prepare`・`panels`・`draw` の出力が変更前と同じことを確かめた。書き直しで見つけた，今の挙動の怪しいところはコードに `TODO` として残した（下の「段階 3 で見つけた怪しい挙動」）。
2. [x] **C・E・F・G の図を作るレポートを書く。** → 済（2026-12-19）。下の「C・E・F・G のレポート」。旧スクリプトとの対応は次のとおり。

   | 旧スクリプト | 新しい図・表 |
   | --- | --- |
   | `performance_metric_time_series_plots/*` | `c_time_series`（`scale` で道路網・交差点・道路・車線を選ぶ） |
   | `performance_trajectory_plots/multiple_intersection` | `c_trajectory` |
   | `phase_distribution` | `e_phase_share` |
   | `phase_outflow` | `e_phase_outflow` |
   | `reward_transition`，`reward_transition2`（macro と proposed の比較） | `f_reward` |
   | `calc_time_cdf_plots` | `g_calc_time` |
   | `performance_metric_ranking` | `ranking`（表） |
   | `reward_stats` | `reward_stats`（表） |

   C・E・F・G のレポート（2026-12-19）:

   | レポート | 図・表 | 旧スクリプト |
   | --- | --- | --- |
   | `single_7-4-1`（足した） | `c_time_series_road`，`e_phase_share`，`e_phase_outflow`，`ranking` | `road_level`，`phase_distribution`，`phase_outflow`，`performance_metric_ranking` |
   | `mpc_scoot_old`（新規） | `c_time_series_network`，`c_time_series_lane`，`c_trajectory`，`g_calc_time` | `multiple_intersection`，`lane_level`，`performance_trajectory_plots`，`calc_time_cdf_plots` |
   | `drl_training`（新規） | `f_reward_by_inflow`，`f_reward_comparison`，`reward_stats` | `reward_transition`，`reward_transition2`，`reward_stats` |

   - 実データで 3 つとも `run` が通り，1 つのシナリオに複数の結果が当てはまる警告は出ない。`drl_training` はこの PC に `data/drl` がないので，[drl-training/](drl-training/)（develop にある `config_4`・`config_5` の `session.csv` と `config.yaml`）から偽の `data/drl/simulator_1/` を作って確かめた。
   - 旧スクリプトのレイアウト名 `9-4-1-c-sh`・`9-4-1-c-uni` は今のデータにないので，右左折率テンプレートの説明から `9-4-1-c-3`（直進が多い）・`9-4-1-c-1`（全方向が同じ）に読み替えた。**要確認**。
   - `mpc_scoot_old` の SCOOT は，前の実装のさらに古い版（`initial_parameters`・`change_steps` の形）を `scoot_old` としてレポートで定義した。`lane_level` の旧設定（`min_split: 5`）に当たる結果は 7-4-1 にないので，車線の図に SCOOT は出ない。
   - MPC は同じフェーズ数・重みで `branch_gap` だけを変えた結果が複数あるので，`mpc_scoot_old` の `where_for.mpc` に旧スクリプトと同じ `cfg.branch_gap: -3` を足した。論文用のレポートでも要る可能性が高いので，`methods.yaml` の `mpc_*` に入れるかを決める。
   - `ranking` の旧設定は移動ボーナス 0.3 の DRL（`drl_micro`・`drl_macro`）を指しているので，`single_7-4-1` に `drl_micro_m03`・`drl_macro_m03` を定義した（`drl_macro_m03` は 1 シナリオ分しかない）。旧スクリプトは保存された設定にある `num_phases` が分析用の設定になく，DRL を 1 件も読めていないはず。
   - 学習のときの `config.yaml` には `num_phases` がない（`shape` で決まる）ので，`drl_training` では `drl_proposed` を状態だけで定義し直した。`drl_4phase` は `config_4` を 4 フェーズで動かしたもので，学習の記録は `drl_proposed` と同じ。
   - `phase_distribution` の旧設定にある 17 フェーズの MPC は 7-4-1 系に結果がないので，`e_phase_share` に出ない。
   - 図を見て気づいた，レポートでは直せない体裁の違い（3 の見比べで直す）: 凡例の題が列名のまま（`series`，`phase_type`，`inflow`，`method_label`），`f_reward` の `hue: inflow` で `labels.inflows` が効かない，`c_time_series` の `road`・`lane` で横軸が `time`・2 枚目以降の縦軸が `value`，`e_phase_outflow` の縦軸が `value` で `phase_type` の並び順が図ごとに違う。

   **偽のデータでレポートを確かめる仕組み（2026-12-19）。** 実データ（特に `data/drl`）がない PC でも図を見られるように，[analysis/mock.py](../analysis/mock.py) を足した。
   - 偽のデータの作り方: レポートの図・表ごとに，使う手法 × レイアウト × 流入の結果を作る。`config.yaml` は手法の `where`（共通の `where`・`where_for` を重ねたもの）から逆に作るので，レポートを書き換えても偽のデータは直さなくてよい。値は乱数で，手法ごとに差を付けてある。
   - `uv run python -m analysis mock [レポート ...]`: レポートごとに偽のデータを `data/analysis/mock/data/<レポート>/` に作り，図・表を `data/analysis/mock/reports/<レポート>/` に出す。すべての図を並べた `data/analysis/mock/reports/index.md` を VS Code のプレビューで見る。すべてのレポートで 2 分ほど。
   - [tests/integration/test_analysis_reports.py](../tests/integration/test_analysis_reports.py): すべてのレポートで，手法ごとに結果が選べること（条件が満たせる）と，1 つのシナリオに複数の結果が当てはまらないことを普段のテストで確かめる。図・表を最後まで作るのは `slow`（`uv run pytest -m slow tests/integration/test_analysis_reports.py`，30 秒ほど）。

3. [ ] **旧スクリプトの図と見比べる。** 段階 2 と同じく，実データで旧スクリプトと新しいレポートの両方を作り，値・軸・凡例を比べて，違いを「段階 3 の結果」に書く。`--data-dir ../simulator_drl/data` で本体の `data/` を使う。
4. [ ] 終わったら，この文書の「状態」と進め方の表の段階 3 を「済」にし，`develop` にマージする。
   - `develop` へのマージは 3 の前に済ませた（4ca81940d）。残りは 3 の後に「状態」と進め方の表を「済」にすること。

段階 3 とは別の内容で，このブランチに別のコミットとして入っているもの（develop に入れる前に扱いを決める）:

- [x] `config: 図の体裁を論文向けの大きさにする`（`config/figure_config.yaml`）: 16×9 インチ・文字 32 から 7.2×4.8 インチ・文字 9 などに変えた。旧スクリプトの図にも掛かるので，3 の見比べの前に `git revert` するか，見比べは図の大きさの違いを無視して行う。段階 3 から外して別のブランチに移すのがよい。
  - → 別のブランチに移さず，段階 3 と一緒に `develop` に入った（4ca81940d）。3 の見比べは図の大きさの違いを無視して行う。
- [x] `docs: Vissim から追加で取るデータの計画を追加`（`docs/vissim-additional-data-plan.md`）: 分析の段階 3 とは独立した計画。別のブランチに移してもよい。
  - → 段階 3 と一緒に `develop` に入った（4ca81940d）。

別の PC で続けるとき:

```bash
# メインの作業ディレクトリで
git fetch origin
git worktree add ../simulator_drl-worktrees/analysis-stage3 analysis-stage3
cd ../simulator_drl-worktrees/analysis-stage3
uv sync
uv run pytest
```

- 3 の見比べには，git 管理外の `data/performance_metrics` と `data/drl` が要る。別の PC になければコピーする。一覧表のキャッシュ（`data/analysis/.cache/catalog.pkl`）は自動で作り直されるので，コピーしなくてよい。

段階 5 の一部（B・D）は段階 2 の後なら先に作ってもよい。

- 2026-12-19: D の `d_heatmap` を作った。`single_7-4-1`（交差点 × 手法，レイアウト × 流入 × 指標ごと）と `multiple_9-4-1`（シナリオ × 手法，指標ごと）に，SCOOT に対する変化率で足した。`value: change` では，指標の良い向きによらず良くなったほうを青にする。9-4-1 系は 84 シナリオで縦に長い図になる（行が多いと図を縦に伸ばす）。

#### 段階 5 で追加した A・B・E の図（2026-12-19）

`single_7-4-1` と `multiple_9-4-1` に追加した。次のコマンドで新しい図だけを別の出力先に作れる。

```bash
uv run python -m analysis run single_7-4-1 --only a_improvement,a_scatter,b_sweep,e_phase_timeline,e_phase_distribution --output-dir data/analysis/reports/bae/single_7-4-1
uv run python -m analysis run multiple_9-4-1 --only a_improvement,a_scatter,b_sweep,e_phase_timeline,e_phase_distribution --output-dir data/analysis/reports/bae/multiple_9-4-1
```

- **A**　`baseline` は両レポートで `scoot_legacy`（省略時はデータのある先頭の手法）。手法・指標ごとに同じレイアウト・流入・交差点で両方に値がある組を使う。複数の設定が当てはまるときは先に平均し，`network` では共通の交差点を平均する。散布図の横軸が基準，破線が同値。改善率は平均値の差を基準平均の絶対値で割った百分率で，小さいほうが良い指標は符号を反転する。改善は常に正。基準平均が 0 の組は除く。`data.csv` に比較に使った件数と両方の平均を残す。
- **B**　`x: inflow` は `balanced_数字` だけを流入量の数値順に並べる。`layout_groups` は表示名とレイアウトのパターンの対応で，両レポートでは分岐長 50 m・30 m 別に平均を描く。省略すると全レイアウトをまとめる。
- **E**　`phase_series` は交差点の CSV の時刻とフェーズだけを読む。1 行を時刻から `sim.time_step` 秒間とし，同じ実験・交差点で連続する同一フェーズを 1 区間とする。欠測をまたいだ切り替えは数えない。帯グラフは交差点 5 を例に選び，色はフェーズ番号，黒は全赤（0）。分布は全交差点を対象に，実験・交差点ごとの切り替え回数（全赤への出入りを含む）と区間ごとの継続秒数（全赤を除く）を累積分布で示す。

#### 段階 3 で見つけた怪しい挙動（2026-12-19）

書き方をそろえたときに見つけたもの。挙動は変えずにコードに `TODO` を残した。直すときは，先にテストを書いてから別のコミットで直す。3 の見比べで旧スクリプトと違いが出たら，まずここを疑う。

すべて未修正（⬜，2026-12-19 時点）。

| 直した | 場所 | 内容 |
| --- | --- | --- |
| ⬜ | `e_phase_share` と `e_phase_outflow` の `phaseType` | フェーズの種類の境目が違う。`e_phase_share` は 1〜2 が Type 1，`e_phase_outflow` は 1 だけが Type 1（2〜4 が Type 2）。`config/meta/` のフェーズの定義と旧スクリプトで確かめる |
| ⬜ | `c_time_series` | 時系列に無い指標が `metrics` の途中にあると，列と指標の名前が 1 つずれて対応する（`zip` で先頭から組むため）。`lane` で `metrics: [speed_avg, queue_avg]` のときも，待ち行列長に `speed_avg` の名前が付く |
| ⬜ | `c_trajectory` | option の `window`（移動平均）を使っていない。`scale: intersection` では交差点を分けずに手法ごとに 1 本の線で結ぶ |
| ⬜ | `e_phase_share` | option の `max_phase` を使っていない |
| ⬜ | `e_phase_outflow` | `rows` に同じ `value` が 2 つ以上あると，`group` の違う値が同じ棒グラフで平均される（`draw` は `value` の種類ごとに 1 つの図しか作らない） |
| ⬜ | `ranking`（表） | `scale: intersection` でも出力に `intersection` の列がない |

### 段階 2 の結果（2026-12-12）

実データで 2 つのレポートを作り，今の図と見比べた。

- 箱ひげ図（single，multiple）と 1 位の回数（multiple）は，箱・平均・点の値と回数が今の図と同じ。違うのは手法の色（`methods.yaml` の色にそろえた），点の横のずれ（乱数を固定した），軸の名前の細かい言い回しだけ。
- **棒グラフの SCOOT だけは値が違う。** 今の `performance_metric_bar_plots/config.yaml` の `scoot` の設定は，前の実装のさらに古い版（`initial_parameters`・`change_steps` の形）のもので，箱ひげ図や 1 位の回数が使う最終版とは別の結果を読んでいた。新しいレポートは，どの図も最終版を使う。DRL の値は同じ。
- 7-4-1 系では，DRL の手法 1 つに 2 件の結果が当てはまった。違いは `state.road.inflow`（道路の流入量を状態に入れたか）だけで，今のスクリプトは入れた版を使っている。レポートでは `where_for.drl` に `cfg.state.road.inflow: true` を足して 1 件にした。
- `all.yaml` で全部の結果を見ると，MPC と DRL の多くのシナリオで複数の結果が当てはまる（警告が出る）。今は当てはまった結果をすべて使う。論文用のレポートでは条件を足して 1 件に絞る。
- 時間: `multiple_9-4-1`（3,024 交差点分）が 19 秒，`single_7-4-1`（336 交差点分，図 92 枚）が `--jobs 6` で 19 秒（一覧表のキャッシュがある場合）。

## 決めること

1. [x] **置き場所** → 決定（2026-12-12）: トップレベルの `analysis/`。
2. [x] **コード規約** → 決定（2026-12-12）: `Common` / `Container` を継承せず，関数と小さなクラス（dataclass）で書く。関数名は camelCase。
3. [x] **出力先** → 決定（2026-12-12）: `data/analysis/reports/<報告名>/`（git 管理外）に出し，論文に使う図だけを `results/plots/` にコピーしてコミットする。
4. [x] **手法の名前**: DRL の `macro` / `4-phase` / `proposed` は何の設定で区別しているか。 → 決定（2026-12-12）: 状態（マクロのみ／ミクロも含む）とフェーズ数で区別する。「手法の定義」の表を参照。
5. [ ] **作り直す図**: `green_rate_comparison`，`training_record`，`weight_comparison` の中身（何を比べた図か）を覚えていれば教えてほしい。
6. [x] **古い結果**: `scoot` を作り直す前の結果の扱いは [scoot-rerun-plan.md](scoot-rerun-plan.md) に分けて起票した。新旧は保存された `config.yaml` のキー（新しい `scoot` には `stages` がある）で区別できる。（この文書では決めることがない）
7. [x] **計算時間の保存** → 決定（2026-12-12）: 変えてよい。段階 5 で G の図を作るときに，別のブランチで [objects/network.py](../objects/network.py) を変える。
8. [ ] **棒グラフの SCOOT**: 今の `performance_metric_bar_plots` の図は前の実装の古い版の SCOOT を使っている（「段階 2 の結果」）。新しいレポートは最終版にそろえたが，古い版の図を残す必要があるか。
