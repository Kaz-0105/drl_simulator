# リファクタリング・高速化の改善ポイント

初期化（オブジェクトの生成と紐づけ）と，制御器の外側にある毎ステップの処理を対象に，改善できる箇所をまとめる。
**制御器（MPC / SCOOT / LocalAgent）のロジックには手を入れない**ことを前提とする。

- 作成日: 2026-12-12
- 対象: `develop`（f0e996815）時点のコード
- 進捗: 「進め方」の 1（安全網），2（A-3, B-6 の一部），3（B-1 / B-2）を実施済み。次は 4（C）

## 方針

- 制御器は `road.queue_counters` や `intersection.signal_controller` などの属性をたどって状態を読んでいる。この**属性インタフェースを変えない**範囲で内部を直す。
- 返す値が変わらないことを，固定シードの実行結果の比較で確認しながら進める（[進め方](#進め方) を参照）。

---

## A. 高速化

### A-1. エピソードごとに Vissim を起動し直している（初期化で最も重い）

[objects/vissim.py](../objects/vissim.py) の `_activate` / `_deactivate` は，エピソードのたびに次の処理をしている。

- `win32com.client.Dispatch` で Vissim を起動 → `LoadNet` / `LoadLayout` → 終了時に `Exit`
- [objects/network.py](../objects/network.py) の `activate` で，全オブジェクト（Link / Lane / Road / 計測器 など）を作り直す

道路網の形（どのリンクがどの道路・交差点に属するか）はエピソード間で変わらない。

| 案 | 内容 | 備考 |
| --- | --- | --- |
| 案1 | 形の情報（ID の対応関係）だけを1回目に作ってキャッシュし，2回目以降は COM オブジェクトの取り直しと記録のリセットだけにする | 小さく始められる |
| 案2 | Vissim を終了せず，`Simulation.Stop()` と `RandSeed` の再設定だけで次のエピソードに入る | 効果は大きい |

> **要確認**: 毎回起動し直しているのが Vissim のメモリリークや不安定さを避けるためであれば，案2は採用せず案1のみとする。

### A-2. 初期化中の COM 呼び出しが細かい

- 要素ごとに `AttValue('No')` を呼んでいる。`com.Lane.Link.AttValue('No')` のような `.` の連鎖は，`.` ごとに COM の往復が発生する。
  - 例: [objects/signal_heads.py](../objects/signal_heads.py)（`SignalHead._connectObjects`），[objects/data_collections.py](../objects/data_collections.py)（`DataCollectionPoint._connectObjects`），[objects/queue_counters.py](../objects/queue_counters.py)
- [objects/links.py](../objects/links.py) の `Links._initElements` は，同じリンクの `AttValue('No')` を最大3回呼んでいる。
- **改善案**: コレクション単位の `GetMultiAttValues` / `GetMultipleAttributes` でまとめて取得し，辞書で引く。
  - `'Lane\\Link\\No'` のような関係パス指定が Vissim 2021 で使えるかは，実機での確認が必要。

### A-3. 毎ステップの処理（制御器の外なので安全に直せる）

初期化ではないが，実行時間への効果は最も大きいと考えられる。

| 場所 | 問題 | 改善案 |
| --- | --- | --- |
| [objects/links.py](../objects/links.py) `Link._getVehicleDataFromVissim` | 1リンクにつき COM 呼び出し8回 × 全リンク × 毎ステップ | `Vehs.GetMultipleAttributes((...))` で1回にまとめる。さらに `Net.Vehicles` から一括で取得し，`link_id` で振り分ける |
| [objects/data_collections.py](../objects/data_collections.py) `DataCollectionMeasurement.update` | `df.loc[len(df)] = ...` で毎ステップ1行ずつ追加しており O(n²) | 他のクラスと同じく list に追加し，必要なときに DataFrame にする |
| [objects/roads.py](../objects/roads.py) `Road.summarizeData` | `iterrows` で経路ごとの台数を数えている。`pd.concat` をループ内で呼んでいる | `value_counts()` を使う。list に集めて最後に1回だけ `concat` する |
| [objects/links.py](../objects/links.py) `Link._makeFormattedVehicleData` | 車両1台ごとに正規表現と経路の検索をしている | 文字列分割と，事前に作った辞書で引く |

> **注意**: `flow_rate` や `inflow_rate` などの値は制御器も読んでいる。中の持ち方だけを変え，返す値が完全に同じになるようにする。

#### 実施内容（A-3）

- 先に特性テストで今の出力を固定した（[tests/unit/network/](../tests/unit/network/)）。`vehicles_df` と `num_vehs_record` は，列・dtype・index の種類・同じ位置の車両の並び順まで比べる。
- `Link`: 車両の属性 8 つを `Vehs.GetMultipleAttributes` の 1 回で取る（Vissim 2021 で使えることを実機で確認）。車線番号は文字列の分割で取り，`route_id` はリンクごとにキャッシュする。
- `DataCollectionMeasurements.update`: `No` と台数を `GetMultipleAttributes` の 1 回で取る。
- `DataCollectionMeasurement`: 記録は list に足し，`num_vehs_record` を読んだときに DataFrame を作る（次の更新まで使い回す）。`np.array(rows)` で作り，今と同じ dtype（float64）と index（`Index`）にしている。
- `Road.summarizeData`: `concat` を最後に 1 回だけにし，経路ごとの台数は `value_counts` で数える。
- **未実施**: `Net.Vehicles` から全車両を一括で取ってリンクごとに振り分ける案。`sort_values` が安定ソートでないため，取得順が変わると同じ位置の車両の並びが変わるおそれがある。取得順が同じかを実機で確かめてから行う。
- 確認: 7-4-1 / balanced_800 / seed 1 / 200 秒で，mpc・scoot・drl（test）の CSV（各 35 ファイル）が変更前と完全一致した。実行時間（Vissim の起動を含む，1 回ずつ）は mpc 812 → 654 秒，scoot 314 → 180 秒，drl 477 → 196 秒。drl は `data/drl` を worktree にコピーして実行した。

---

## B. 構造・依存の問題

### B-1. `upper_object.__class__.__name__ == '...'` による分岐

約15ファイルで，親オブジェクトのクラス名を文字列で比べて処理を分けている。
例えば `Links` は，親が Network / Road / Intersection / Link / Lane / DelayMeasurement のどれかによって動きが変わる。

原因は，1つのクラスが次の2つの役割を兼ねていること。

- **台帳**: COM から全要素を作る（親が Network のとき）
- **関連集合**: Road に属するリンクの集まりなど

**改善案**

- 関連集合には，何もしない `Container` をそのまま使う。
- 台帳を作る処理は Builder（B-2）に移す。

クラス名を文字列で比べているため，クラス名を変えると気づかないうちに壊れる危険もある。

### B-2. 紐づけが各コンストラクタに散らばり，実行順に暗黙に依存している

```python
self.signal_head = None   # (SignalHead._connectObjects()) で後から埋まる
```

このように「別のクラスが後から埋める」前提の属性があちこちにある。
正しく動くかどうかは，[objects/network.py](../objects/network.py) の `_initVissimObjects` でオブジェクトを作る順番だけで決まっている。

**改善案**: `NetworkBuilder` を作り，次の段階を1か所に明示して並べる。

1. 作成: COM / CSV から各要素を作る
2. 紐づけ: 要素同士の参照を張る
3. 検証: 紐づけ漏れ（`None` のまま）や重複がないかを確認する

#### 実施内容（B-1 / B-2）

- **安全網**: Vissim から道路網の COM の値（初期化で読むものだけ）を JSON に記録し（[tests/helpers/record_vissim_net.py](../tests/helpers/record_vissim_net.py)，[tests/fixtures/vissim_net/](../tests/fixtures/vissim_net/)），偽の `Net` で `Network.buildTopology` を Vissim なしで動かせるようにした（[tests/fakes/vissim_net.py](../tests/fakes/vissim_net.py)）。できあがった全要素の「属性 → 参照先」を，Container の要素の順番まで含めてスナップショットで固定した（[test_network_topology.py](../tests/unit/network/test_network_topology.py)）。対象は今の形式（`link_input_tags/`）で動く 7-4-1 / 7-4-1-nb / 1-4-1。
  - `layout/legacy/` の 9-3-1，9-5-1，4-4-2 などは古い形式（`link_input_tags.csv`）のままで，今の `Config` では読めない。三差路・五差路の確認は，これらを今の形式に直してから行う。
- **NetworkBuilder**（[objects/network_builder.py](../objects/network_builder.py)）: 作成 → 紐づけ → 検証の 3 段階を 1 か所に並べた。紐づけの順番（Container に入れる順番）は今までと同じにしている。
  - 道路網の Container（`Roads`, `Links`, `Lanes` など 15 クラス）は `upper_object` から `config` と `executor` を受け取るだけにし，`__class__.__name__` による分岐をなくした。台帳の `network` / `com` や，リンクの車線の台帳の `link` などの持ち主は Builder が渡す。
  - 道路網の要素は，コンストラクタで自分の値（`_initProps`）と紐づけの置き場（`_initRelations`。`None` や空の Container）だけを用意する。
  - 検証: 交差点と信号制御器が 1 対 1 か，道路に main リンクがあるか，流入道路に右左折率と経路の分岐点があるか，connector がリンクにつながっているか。
- `MasterAgent` が受け持つ交差点（車線数が同じもの）を選ぶ処理は，`Intersections` から `MasterAgent._connectObjects` に移した。
- 使われていなかった `Link.from_lanes` / `to_lanes` を削除した。`Lanes(self)`（親が Link）で作っていたため，紐づけではなくそのリンクの車線を複製した別のオブジェクトになっていた。
- 確認: 7-4-1 / balanced_800 / seed 1 / 200 秒で，mpc・scoot・max_pressure・drl（test）の CSV（各 35 ファイル）が変更前（16c2bb58e）と完全一致した。
- **未実施**: 制御器側（`LocalAgents`，`MpcControllers`，`ProtoQNet`）のクラス名による分岐。制御器の作成を整理するときにあわせて行う。
- **気づいた点（未修正）**: `Road.inflow_volume` は，道路のリンクを順に見て `input_volume` で上書きしているため，右折リンクの `None` が最後に残る。どこからも読まれていないので，スナップショットでは今の値のまま固定している。

### B-3. 全オブジェクトが `config` / `executor` / `network` / `com` を持っている

どこからでも何にでも手が届く「サービスロケーター」の状態になっている。
依存が見えにくく，Vissim なしでのテストもできない。各オブジェクトには必要なものだけを渡す。

### B-4. `control_method` による分岐が各所に重複している

Intersection / SignalController / SignalGroup / Simulation / Network / Config に分岐がある。
特に `deque` の `maxlen` の計算は，[objects/signal_controllers.py](../objects/signal_controllers.py) の `SignalController._initProps` と `SignalGroup._initProps` にまったく同じものがある。

**改善案**: 制御手法ごとの設定を1か所にまとめる（`maxlen` を返す関数を1つだけにする，制御手法名 → クラスの対応表を作る，など）。

### B-5. 安全性の問題

- [libs/container.py](../libs/container.py) の `__getitem__` と `delete` が `KeyError` を握りつぶして `None` を返す（`print` するだけ）。そのため，エラーが離れた場所で `AttributeError` として出る。
- [libs/executor.py](../libs/executor.py)
  - `futures` リストを全体で共有していて，スレッドセーフではない。
  - `wait()` は他の呼び出し元が積んだ future まで待つ。worker の中から呼ぶとデッドロックする（現状は呼ばれていない）。
  - GIL があるので，小さい pandas 処理をスレッドに分けると逆に遅くなる可能性がある。計測してから判断する。

### B-6. バグらしきもの

| 場所 | 内容 |
| --- | --- |
| [objects/network.py](../objects/network.py) `simulation_count` | `vissim.get('simulation_count')` が参照している属性は存在しない（実際の名前は `simulation_id`）。現状は使われていない |
| [objects/vissim.py](../objects/vissim.py) `_deactivate` | `ConfigChangeHandler.stop()` を毎エピソード呼び，再開していない。そのため `phases4.csv` の変更監視は1エピソード目しか効かない |
| `control_method: bc` | [config/config.py](../config/config.py) の時点で例外になるため，各所の `bc` 用の分岐は実行されない |
| 設定ファイルの監視 | `Config`（`config/` を監視）と `ConfigChangeHandler`（`layout/` を監視）の2つの watchdog が別々にある。後者は相対パス `'layout'` を使っており，カレントディレクトリに依存する |

#### 実施内容（B-6）

- `simulation_count`: `simulation_id` を返すように修正した。
- `_deactivate`: `ConfigChangeHandler.stop()` を毎エピソード呼ぶのをやめ，全エピソードの後（`Vissim.run` の最後）に 1 回だけ呼ぶ。
- 監視先を `root_dir_path / 'layout'` にした。2 つの watchdog を 1 つにまとめるのは未実施。
- `control_method: bc`（MPC のデータから DNN を学習する行動クローン）: **復旧も削除もせず，コードを残す**（2026-12-12 決定）。Config で受け付けるようには直さないが，各所の分岐と `bc_agent.py` / `bc_buffers.py` は消さない。B-4 などで分岐をまとめるときも `bc` の分岐は移して残す。
- いずれも先に再現テストを書いた（[test_vissim_lifecycle.py](../tests/unit/network/test_vissim_lifecycle.py)）。

---

## C. ヘキサゴナルアーキテクチャの適用

全面的に適用するのではなく，**Vissim COM の境界にだけ**ポートとアダプタを置く。

```
            ┌──────────── ドメイン（Vissim を知らない） ────────────┐
 Builder ─▶ │ Network / Road / Link / Intersection / SignalGroup …  │ ◀─ 制御器（MPC / SCOOT / DRL）
            │ 記録（record_list），集計                             │     ※ 今の属性アクセスのまま
            └───────────────▲───────────────────────────────────────┘
                            │ SimulatorPort（インタフェース）
                            │  load_topology() / read_step() / set_signal() / step()
               ┌────────────┴────────────┐
        VissimComAdapter            FakeAdapter（記録データの再生・テスト用）
```

### 取り入れる部分

- **SimulatorPort / VissimComAdapter**: Vissim の COM 呼び出しをアダプタ1つに集める。一括取得（A-2, A-3）もここで実装するので，高速化と依存の低減を同時に進められる。
- **FakeAdapter**: Vissim がなくても，初期化と紐づけの単体テストを書けるようにする。リファクタで壊していないかを確かめる安全網になる。

### 取り入れない部分

- 設定や保存まですべてポート化し，domain / application / infrastructure の3層に分けるような教科書通りの構成。研究用シミュレーターでは手間に見合わない。

---

## 進め方

制御器を壊さない順に進める。

1. **安全網を作る**: 現状のコードで1エピソードを固定シードで走らせ，`performance_metrics.csv` と各ステップの状態量を保存する。以降の変更は，結果が一致するかで確認する。
   - 実施済み: [misc/baseline/run_baseline.sh](../misc/baseline/run_baseline.sh) で基準結果を取り，[misc/baseline/compare.py](../misc/baseline/compare.py) で比べる。各ステップの状態量は，Vissim を使わない特性テスト（`tests/unit/`）で固定している。
2. **A-3 の高速化と B-6 のバグ修正**: 小さくて効果が大きい。
3. **B-1 / B-2**: `NetworkBuilder` を導入し，`__class__.__name__` による分岐をなくす。
4. **C**: `SimulatorPort` を入れ，COM 呼び出しをアダプタに集める（A-2 もここで対応）。
5. **A-1**: エピソード間でのオブジェクトの使い回し。
