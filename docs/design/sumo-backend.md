# SUMO バックエンドの設計方針

研究室外（Vissim のない PC）でも信号制御の実験ができるように，シミュレーターに Eclipse SUMO を第2のバックエンドとして加える。その設計方針と実装の段階をまとめる。

- 作成日: 2026-12-20
- 対象: `develop`（00e84c8a4）時点のコード
- 前提の調査: [研究室外で信号制御実験を行うためのオープンソース交通シミュレーター調査](../todo/open-source-traffic-simulators.md)（以下「調査」）
- 進捗: [マイルストーン](#7-マイルストーン) のチェックボックスで管理する。M0（設計方針の合意）を進めている

## 1. 目的と範囲

### 目的

1. 自宅の Windows PC（Vissim・COM なし）で，既存のレイアウトと流入パターンを使って `drl` / `mpc` / `scoot` / `scoot_legacy` / `max_pressure` を動かせるようにする。
2. 制御器のロジックと保存・分析の流れは Vissim のときと同じものを使う。SUMO 専用の制御器は作らない。
3. Vissim の結果と SUMO の結果を**混ぜずに**保存し，同じ条件での差を研究室で照合できるようにする。

### 範囲外

- Vissim の結果と数値が一致すること自体は目標にしない。差を測り，許容できるかを判断できる状態にするまでを範囲とする（[5 章](#5-指標の定義をそろえる方針)）。
- CityFlow・UXsim への対応。必要になったら，ここで作るポートに別のアダプタを足す。
- SUMO-RL（Gymnasium）への置き換え。既存の Ape-X と報酬をそのまま使う。
- `layout/legacy/` の旧形式のレイアウト。
- `7-4-1-nb` は，通行側と右折分岐の意図を研究室で確かめるまで比較対象から外す（調査 2 章）。

## 2. 現状の構造と，差し込む場所

[main.py](../../main.py) が [Vissim](../../objects/vissim.py) を作り，`run()` でエピソードを繰り返す。シミュレーターへの操作は [SimulatorPort](../../objects/simulator_port.py)（`VissimComAdapter`）にほぼ集まっている（[リファクタリング計画](../todo/refactoring-plan.md) の C）。ただし，ポートのメソッドは COM のオブジェクトと Vissim の属性名を引数に取る。

| 使う場所 | 呼び出し | 読み書きする値 |
| --- | --- | --- |
| [NetworkBuilder](../../objects/network_builder.py) | `get_child` / `read_attributes` / `get_all` | 初期化時の道路網（`TOPOLOGY_ATTRIBUTES`） |
| [Network](../../objects/network.py) `_setParametersToVissim` | `set_attribute` | 流入量 `Volume(1)`，右左折率 `RelFlow(1)` |
| [Link](../../objects/links.py) | `read_vehicle_attributes` | 車両の `No, Pos, Length, InQueue, Speed, Lane, VehRoutSta, NextLink` |
| [QueueCounters](../../objects/queue_counters.py) | `read_attributes` | `QLen(Current, Last)`（m） |
| [DelayMeasurements](../../objects/delay_measurements.py) | `read_attributes` | `VehDelay(Current, Last, All)` |
| [DataCollectionMeasurements](../../objects/data_collections.py) | `read_attributes` | `Vehs(Current, Last, All)` |
| [SignalGroup](../../objects/signal_controllers.py) | `set_signal_state` | 信号グループの色（赤 1 / 青 3） |
| [Simulation](../../objects/simulation.py) | `configure_run` / `configure_evaluation` / `run_until` / `get_simulation_time` | シード，実行時間，評価間隔，時刻の進行 |
| [Vissim](../../objects/vissim.py) | `win32com.client.Dispatch` / `load` / `stop` / `shutdown` | 起動・エピソード間の停止・終了 |

**毎ステップの読み書きは 6 か所しかない。** ここをバックエンドに依存しない操作に置き換えれば，制御器・`Network`・保存処理には手を入れずに済む。

## 3. 設計方針

### 3.1 全体像

```
                    ┌──────────── 変えない ────────────┐
config.yaml ─▶ Vissim(起動役) ─▶ Simulation / Network / 制御器 / 保存
                    │                    │
                    │ simulation.backend │ SimulatorPort（意味で呼ぶ操作）
                    ▼                    ▼
        ┌──────────────────┐   ┌───────────────────────────────┐
        │ VissimComAdapter │   │ SumoTraciAdapter              │
        │  COM をそのまま   │   │  TraCI / libsumo               │
        └──────────────────┘   │  ├ 対応表（Vissim 番号 ↔ SUMO ID）│
                               │  ├ 需要の生成                    │
                               │  └ 指標の集計（列長・遅れ・台数）   │
                               └───────────────────────────────┘
                                         ▲
             .inpx ─▶ 変換ツール（netconvert・対応表・道路網の記述）─ キャッシュ
```

### 3.2 決めたこと

| # | 方針 | 理由 | 退けた案 |
| --- | --- | --- | --- |
| D1 | **オブジェクトの ID は Vissim の番号のまま使う。** SUMO の ID への変換はアダプタの中の対応表だけで行う | `roads.csv`・`road_link_tags.csv` などの CSV，制御器，保存する CSV がすべて Vissim の番号で書かれている。SUMO 側で番号を振り直すと，全体に影響が広がる | SUMO の ID で道路網を組み直す（CSV と制御器の書き換えが必要） |
| D2 | **毎ステップの操作は「意味」で呼ぶメソッドにする**（例: `read_link_vehicles(link)`，`read_queue_lengths()`，`set_signal_group_state(group, color)`）。Vissim の属性名の文字列は `VissimComAdapter` の中に閉じ込める | 呼び出し元は 6 か所で小さく直せる。SUMO 側で `'Vehs(Current, Last, All)'` のような文字列を解釈すると，Vissim の語彙と評価の仕様をアダプタが真似ることになり，テストもしにくい | SUMO アダプタが COM のふりをして属性名の文字列を解釈する（呼び出し元は変えずに済むが，誤りが見つけにくい） |
| D3 | **道路網の初期化は，今の `NetworkBuilder` をそのまま使う。** SUMO のときは，`.inpx` から作った「道路網の記述」（`TOPOLOGY_ATTRIBUTES` と同じ形の JSON）を読む偽の `Net` を渡す | 構築・紐づけ・検証のロジックを二重に持たない。形式は [tests/helpers/record_vissim_net.py](../../tests/helpers/record_vissim_net.py) で記録した [tests/fixtures/vissim_net/](../../tests/fixtures/vissim_net/) と同じなので，`1-4-1`・`7-4-1`・`7-4-1-nb` で正解と突き合わせられる | Vissim で全レイアウトを記録する（研究室でしか作れない）／SUMO の道路網から組み立てる（番号が合わない） |
| D4 | **変換の成果物は生成物として扱い，git に入れない。** `.inpx` のハッシュ，SUMO の版，変換オプションで決まるキャッシュディレクトリに置き，起動時になければ作る | `layout/` の Vissim ファイルを正とする。SUMO の版を上げたときに作り直せる。対応表の検証は毎回行い，未対応・重複があれば開始前に止める | `layout/<name>/sumo/` に変換結果をコミットする（版の追従と二重管理が必要） |
| D5 | **信号は SUMO の信号プログラムを使わず，毎ステップ `setRedYellowGreenState` で全進路を一括で書く。** 黄・全赤は今の `SignalGroup` の遷移（`red_steps`）に任せる | 現示と遷移の規則は制御器側にあり，Vissim でも外から色を指定している。SUMO の `tlLogic` は変換時に `--tls.set` で器だけ作る | SUMO の現示プログラムに変換する（制御器と二重管理になる） |
| D6 | **SUMO の内部刻みは 1 秒，制御刻みは今の `time_step_seconds`（2 秒）。** `run_until` は内部刻みで繰り返し進める | 調査の確認と同じ条件。感知器の台数などは内部刻みで積算し，制御刻みの窓で返す | 内部刻みを 2 秒にする（車両挙動の解像度が落ちる） |
| D7 | **指標（列長・遅れ・感知器の台数・車両の待ち判定）は，SUMO の出力機能に頼らず，アダプタの中で Vissim の定義に寄せて集計する** | SUMO の E2・TripInfo は Vissim と定義が違う（調査 3 章）。どこが違うかをコードとテストで明示できる | E2 の `jamLengthInMeters` や TripInfo の `timeLoss` をそのまま使う |
| D8 | **バックエンドは `simulation.backend` で選ぶ。省略時は `vissim`。** `win32com` の import は Vissim の分岐の中だけで行う | 既存の設定・実験・スモークテストの挙動を変えない | `main_sumo.py` を別に作る（入口が分かれ，設定の扱いがずれる） |
| D9 | **SUMO の結果・学習データは Vissim と別の保存先に置く。** バックエンドが `vissim` のときは今のパスのまま | 過去の結果のパスを変えない。Vissim 用の重みを SUMO の学習で上書きしない | すべてのパスにバックエンド名を足す（過去の結果の読み替えが必要） |
| D10 | **SUMO と TraCI は任意の依存（`uv` の依存グループ `sumo`）にする** | 研究室の環境に不要なパッケージを入れない。普段の `uv run pytest` は SUMO なしで通す | 必須の依存にする |

### 3.3 未決事項

| # | 問い | 今の案 | いつ決めるか |
| --- | --- | --- | --- |
| Q1 | 待ち判定 `InQueue` と列長 `QLen` の定義をどこまで Vissim に寄せるか | Vissim の待ち行列の設定（開始 5 km/h・終了 10 km/h・最大車間 20 m・最大長 500 m・隣接車線考慮）を状態つきで再現する | M3 |
| Q2 | 多交差点で，経路決定点より前の車両の `VehRoutSta` をどう扱うか | 決定点を通るまでは `0`（未決定）を返し，SUMO が先に知っている経路は見せない（調査 3 章） | M3 |
| Q3 | 需要の到着列を両エンジンでそろえるか | まず SUMO の `flow`（ポアソン到着）で作る。照合の段階で，出発時刻と経路を固定したファイルを両方で使う案を検討する | M4 |
| Q4 | TraCI と libsumo のどちらを既定にするか | まず TraCI。M6 で同じ条件の処理時間を測り，速ければ libsumo を選べるようにする | M6 |
| Q5 | 並列実行（`max_workers`）と SUMO のプロセスの関係 | 1 回のシミュレーションに SUMO のプロセスを 1 つ。`Executor` の並列は今のまま交差点ごとの処理に使う | M3 |
| Q6 | 右側通行か左側通行か（`7-4-1-nb` の扱い） | 研究室で元の意図を確認するまで変換しない | M2 |

## 4. 構成要素

### 4.1 ディレクトリとファイル（案）

| パス | 内容 |
| --- | --- |
| [objects/simulator_port.py](../../objects/simulator_port.py) | `SimulatorPort` を意味で呼ぶ操作に整理する。`VissimComAdapter`・`FakeAdapter` もこれに合わせる |
| `objects/backends/__init__.py` | `simulation.backend` からアダプタを作る `createSimulatorPort` |
| `objects/backends/sumo/adapter.py` | `SumoTraciAdapter`。起動・終了，時刻，信号の一括反映，各種の読み出し |
| `objects/backends/sumo/conversion.py` | `.inpx` → SUMO の道路網（netconvert 2 回，`--tls.set`），キャッシュの管理 |
| `objects/backends/sumo/inpx_topology.py` | `.inpx` を読み，`TOPOLOGY_ATTRIBUTES` と同じ形の「道路網の記述」を作る |
| `objects/backends/sumo/mapping.py` | 対応表: リンク・車線 ↔ edge・lane（分割区間 `1[0]` などと区間内の位置のずれ），信号グループ ↔ `(tl, linkIndex)` の並び，計測点の位置 |
| `objects/backends/sumo/demand.py` | 流入 CSV と右左折率から `.rou.xml` を作る |
| `objects/backends/sumo/metrics.py` | 感知器の通過台数，列長，遅れ，車両の待ち判定の集計（TraCI に依存しない純粋な関数・クラス） |
| `tests/unit/backends/sumo/` | 対応表，道路網の記述，需要，指標の単体テスト（SUMO 不要） |
| `tests/sumo/` | SUMO を実際に動かすテスト（`@pytest.mark.sumo`，普段は実行しない） |

ポートとアダプタは今の `simulator_port.py` と同じく snake_case のメソッドにする。`Common` を継承する既存オブジェクトの規約（camelCase，`get` / `set`）は変えない。

### 4.2 ポートの操作（案）

初期化のための `get_network` / `get_child` / `read_attributes` / `get_all` は残す（D3 で SUMO 側も同じ形の偽の `Net` を返す）。毎ステップの操作を次のように置き換える。

| 操作 | 返す値・意味 | Vissim での実装 | SUMO での実装 |
| --- | --- | --- | --- |
| `start_episode(seed, duration, time_step)` | 実行条件の設定 | 今の `configure_run` + `configure_evaluation` | 需要ファイルを作り，`traci.start` または `traci.load` |
| `apply_demand(inputs, route_ratios)` | 流入量（台/時）と右左折率 | `Volume(1)` / `RelFlow(1)` の書き込み | `start_episode` で使う `.rou.xml` に反映 |
| `read_link_vehicles(link)` | 今の `VEHICLE_ATTRIBUTE_MAP` と同じ列（位置は元リンク上の m，速度は km/h，車線は `"<link>-<index>"`） | `Vehs.GetMultipleAttributes` | 対応表で edge・lane から集め，単位と位置を変換 |
| `read_queue_lengths()` | `{queue_counter_no: QLen(Current, Last)}` | `QueueCounters` の一括読み出し | `metrics` の列長 |
| `read_delays()` | `{delay_measurement_no: VehDelay(Current, Last, All)}` | `DelayMeasurements` の一括読み出し | `metrics` の区間遅れ |
| `read_detector_counts()` | `{measurement_no: Vehs(Current, Last, All)}` | `DataCollectionMeasurements` の一括読み出し | `metrics` の通過台数 |
| `set_signal_group_state(group, color)` | 色の予約 | `SigState` の書き込み | 制御器ごとの状態文字列に反映し，次の `run_until` の前に一括で書く |
| `run_until(time)` / `get_simulation_time()` | 時刻の進行 | 今のまま | 内部刻みで `simulationStep` を繰り返し，その都度 `metrics` を更新 |
| `stop()` / `shutdown()` | エピソード間の停止・終了 | 今のまま | 車両・信号履歴・集計を捨てる／`traci.close` |

`set_signal_group_state` などに渡す `group` は，今の `.com` の代わりにアダプタが初期化時に配る「ハンドル」とする。Vissim では COM オブジェクトそのもの，SUMO では Vissim の番号を持つ小さなオブジェクトになる。

### 4.3 変換の流れ

1. `.inpx` のハッシュ・SUMO の版・変換オプションからキャッシュの場所を決める。あれば使う。
2. netconvert の `--vissim-file` で 1 回目の変換をし，流入車線が 4 本以上の通常交差点を信号交差点の候補にする（調査 2 章の条件。三差路・五差路では見直す）。
3. 候補の ID を `--tls.set` に渡して 2 回目の変換をする。
4. `.inpx` の `signalHead` と SUMO の `connection` を照合し，信号グループ ↔ `(tl, linkIndex)` の対応を作る。全進路が一意に対応しなければ止める。
5. 同時に青になる進路同士を `request.foes` で検査し，競合があれば止める（`7-4-1-nb` はここで止まる）。
6. 道路網の記述（JSON）と対応表（JSON），変換の記録（SUMO の版，オプション，ハッシュ，検査の結果）を保存する。

変換ツールは `uv run python -m objects.backends.sumo.conversion <layout...>` のように単独でも動かせるようにし，全 18 レイアウトの検査をまとめて行えるようにする。

### 4.4 設定（案）

```yaml
simulation:
  backend: vissim # vissim or sumo
  sumo:
    step_length_seconds: 1
    gui: false
    interface: traci # traci or libsumo
    teleport_seconds: -1 # 強制移動をしない。詰まりは記録して判断する
    cache_dir: data/sumo_cache
```

`Config` の正規化（`simulator_info`）に `backend` と `sumo` を足す。結果の保存先を決める処理（`common_save_dir_path`）では，`backend` が `sumo` のときだけ一段足す。保存する `config.yaml` の写しには，SUMO の版と変換の記録も含める。

## 5. 指標の定義をそろえる方針

調査 3 章の差を，次の方針で埋める。いずれも `metrics.py` の純粋な関数・クラスにし，車両の列を入力にした単体テストで定義を固定する。

| 指標 | 方針 |
| --- | --- |
| 車両の位置・速度 | 位置は分割された edge の長さを足して元リンクの始点からの距離に戻す。速度は m/s × 3.6 |
| 希望速度 | 変換後の車線の制限速度（13.89 m/s）ではなく，`roads.csv` の `max_speed` と Vissim の希望速度分布から車種の `speedFactor` を決める（M4 で研究室のデータと照合） |
| 感知器の台数 | 計測点の位置を対応表で SUMO の lane 上の位置に直し，E1 検出器または車両 ID の通過記録で数える。内部刻み 2 回分を制御刻みの 1 窓として合計する。窓の始点と 60 秒の履歴を Vissim にそろえる |
| 待ち判定と列長 | Q1 のとおり，Vissim の待ち行列の設定を状態つきで再現する。停止台数をそのまま列長にしない |
| 遅れ | 遅れ計測に紐づく区間所要時間の始点・終点を通過した時刻から，自由走行時間との差を求める。通過車ゼロの窓と未到着の車両の扱いを明記する |
| 流出量 | 経路の終端への到着ではなく，交差点の流出点での通過で数える |

**Vissim と比べる条件**（M4）: 同じ固定信号計画で `1-4-1` の `balanced_500` と `balanced_800` を回し，速度分布，青開始後の発進間隔，実流入，進路別流出，列長，区間所要時間，終了時の残存台数（網に入れなかった車を含む）を両方で保存する。許容差は Vissim の複数シードのばらつきと，研究で区別したい効果の大きさから先に決める。

## 6. テストの方針

- ポートの整理（M1）は挙動を変えないリファクタリングとして行う。作業前に `uv run pytest -m vissim tests/vissim --smoke-save=<dir>` で結果を保存し，変更後に `--smoke-baseline=<dir>` で比べる（研究室で実施）。
- SUMO を使わずに確かめられること（道路網の記述，対応表，需要，指標の定義）は普段のテストに入れる。道路網の記述は [tests/fixtures/vissim_net/](../../tests/fixtures/vissim_net/) の記録と一致することを確かめる。
- SUMO を実際に動かすテストには `@pytest.mark.sumo` を付け，`uv run pytest -m sumo` で手動で実行する。SUMO が入っていなければ skip する。
- `FakeAdapter` は新しいポートに合わせて直し，既存のスナップショットが変わらないことを確かめる。

## 7. マイルストーン

各段階の作業が終わったら項目に印を付け，「完了の条件」をすべて満たしたら下の一覧にも印を付ける。研究室（Vissim）が必要な作業には **（研究室）** と書く。

| 段階 | 研究室が必要 | 依存 |
| --- | --- | --- |
| M0 | 不要 | - |
| M1 | 照合のみ | M0 |
| M2 | 不要 | M0 |
| M3 | 不要 | M1，M2 |
| M4 | 必要 | M3 |
| M5 | 不要 | M3（M4 の結果で解釈） |
| M6 | 不要 | M5 |
| M7 | 不要 | M6 |

進捗:

- [ ] M0. 設計方針の合意
- [ ] M1. ポートを意味で呼ぶ操作に整理する（Vissim のみ，挙動を変えない）
- [ ] M2. 変換ツールと対応表
- [ ] M3. 単独交差点で動かす（`1-4-1`）
- [ ] M4. 指標の定義をそろえ，Vissim と照合する
- [ ] M5. 多交差点と他の制御器
- [ ] M6. DRL の学習と再開
- [ ] M7. 運用への組み込み

### M0. 設計方針の合意

- [x] 調査結果をまとめる（[調査](../todo/open-source-traffic-simulators.md)）
- [x] 設計方針を書く（この文書）
- [ ] 3.2 の決定事項（D1〜D10）を確認する
- [ ] 3.3 の未決事項のうち，M1・M2 で必要なもの（Q6）を決める

完了の条件: D1〜D10 に異論がなく，M1 に着手できる。

### M1. ポートを意味で呼ぶ操作に整理する（Vissim のみ，挙動を変えない）

- [ ] （研究室）変更前のスモークテストの結果を保存する
- [ ] `SimulatorPort` に 4.2 の操作を足し，`VissimComAdapter` と `FakeAdapter` に実装する
- [ ] `Link`・`QueueCounters`・`DelayMeasurements`・`DataCollectionMeasurements`・`SignalGroup`・`Network._setParametersToVissim`・`Simulation` を新しい操作に切り替える
- [ ] `simulation.backend`（既定 `vissim`）を設定に足し，`win32com` の import を Vissim の分岐の中に移す
- [ ] 使わなくなったポートの操作（`read_vehicle_attributes`，毎ステップの `set_attribute` など）を消す
- [ ] （研究室）スモークテストで変更前と一致することを確かめる

完了の条件: `uv run pytest` が通り，スナップショットが変わらない。研究室のスモークテストで変更前と一致する。`win32com` のない環境でも `import objects.vissim` が失敗しない。

### M2. 変換ツールと対応表

- [ ] `.inpx` から道路網の記述（JSON）を作り，`1-4-1`・`7-4-1`・`7-4-1-nb` の記録と一致させる
- [ ] netconvert の 2 回変換（`--tls.set`）とキャッシュを作る
- [ ] リンク・車線 ↔ edge・lane の対応表（分割区間と位置のずれを含む）を作る
- [ ] 信号グループ ↔ `(tl, linkIndex)` の対応表を作り，全 18 レイアウトで調査と同じ数（148 交差点・1,776 進路）が対応することを確かめる
- [ ] `request.foes` による現示の競合検査を入れ，`7-4-1-nb` 以外の 17 レイアウトで競合がないことを確かめる
- [ ] 計測点（感知器・待ち行列・旅行時間）の位置を対応表に入れる
- [ ] `sumo` 依存グループを `uv` に足す

完了の条件: 変換ツール 1 回で全レイアウトの変換・対応・検査が終わり，結果が記録される。SUMO なしで対応表の単体テストが通る。

### M3. 単独交差点で動かす（`1-4-1`）

- [ ] `SumoTraciAdapter` の起動・終了・エピソード間の初期化
- [ ] 流入 CSV と右左折率（`1-4-1` は 3：1：1）から需要を作る
- [ ] 信号の一括反映と，要求した色・実際の色の記録
- [ ] `read_link_vehicles`（位置・速度・車線・経路・次リンク，Q2 の未決定経路の扱い）
- [ ] `read_detector_counts`・`read_queue_lengths`・`read_delays` の暫定版（Q1 を決める）
- [ ] `max_pressure`（`count_type: all`）を最後まで回し，`performance_metrics` を SUMO 用の保存先に書く
- [ ] 同じ進路別の台数を与えたとき，Max-Pressure が既存の関数と同じ現示を選ぶことを確かめる

完了の条件: `simulation.backend: sumo` で `uv run main.py` が `1-4-1` の `max_pressure` を最後まで回せる。12 進路の通過，信号の記録，出発・到着・残存台数の収支が合う。強制移動と衝突が 0。Vissim の結果のパスは変わらない。

### M4. 指標の定義をそろえ，Vissim と照合する

- [ ] 感知器の台数・列長・遅れ・待ち判定の定義を `metrics.py` に固め，単体テストで固定する
- [ ] 希望速度と車種の設定を決める
- [ ] （研究室）`1-4-1` の固定信号計画で `balanced_500` / `balanced_800` の比較用データを取る
- [ ] 同じ条件で SUMO のデータを取り，5 章の項目を比べる
- [ ] 許容差を決め，結果を `docs/todo/` に記録する（Q3 もここで決める）

完了の条件: 各指標の差と原因がわかり，SUMO の結果を何に使ってよいか（候補の絞り込みまで／比較にも使える）を文書で判断できる。

### M5. 多交差点と他の制御器

- [ ] `7-4-1` で右左折率を変えて回す（交差点ごとの流入・流出，下流の負荷を追える）
- [ ] 接続のある `9-4-1-c-3` で下流の混雑を再現する
- [ ] `scoot` に上流の感知器の台数を渡し，Split・Offset・Cycle の調整を追える
- [ ] `mpc` の車線・分岐・停止線の位置と，`scoot_legacy` の待ち行列・流率が Vissim と同じ形で入る

完了の条件: `7-4-1` と `9-4-1-c-3` で `mpc` / `scoot` / `scoot_legacy` / `max_pressure` が最後まで回り，同じ車両配置を入れたときの制御器の入力値が既存の形と一致する。

### M6. DRL の学習と再開

- [ ] 固定した観測例で，テンソルの形・単位・進路の順・報酬が Vissim のときと一致する
- [ ] エピソード間に車両・履歴が残らないことを確かめる
- [ ] SUMO 用の保存先で短い学習と再開ができる
- [ ] TraCI と libsumo の処理時間を同じ条件で測り，既定を決める（Q4）

完了の条件: `drl` の train と test が SUMO で回り，Vissim 用の重みに触れずに学習を再開できる。1 エピソードの所要時間が記録されている。

### M7. 運用への組み込み

- [ ] `docs/operations/` に自宅での実験手順（導入，変換，実行，結果の置き場所）を書く
- [ ] `CLAUDE.md`・`layout/README.md` に SUMO の扱いを足す
- [ ] [分析](../todo/analysis-plan.md) でバックエンドを区別して集計できるようにする
- [ ] 学習計画（`training/`）でバックエンドを指定できるようにする

完了の条件: Vissim のない PC で，文書だけを見て実験を回し，分析のレポートまで作れる。

## 8. リスク

| リスク | 影響 | 対策 |
| --- | --- | --- |
| SUMO の車両挙動（追従・車線変更・発進）が Vissim と大きく違う | DRL の学習結果や手法の順位が変わる | M4 で先に差を測る。差が大きければ SUMO は候補の絞り込みに使い，最終の比較は Vissim で行う |
| netconvert の Vissim 取込で，分岐や車線のつながりが崩れる | 対応表が作れない，経路が通らない | M2 の検査で止める。全レイアウトの検査を変換ツールで毎回行う |
| 指標の定義の再現に手間がかかる | M3・M4 が長引く | 未実装の指標は欠測として扱い，M3 は Max-Pressure（車両数だけで動く）から始める |
| M1 のリファクタリングで Vissim の挙動が変わる | 過去の結果と比べられなくなる | 研究室のスモークテストで変更前と照合してから develop に入れる |
| 研究室での作業（M1・M4）の時間が取れない | 自宅側の作業が止まる | M2・M3 は研究室なしで進められる。M1 は Vissim の照合だけを後回しにし，それまで develop に入れずブランチに置く |
