# リファクタリング・高速化の改善ポイント

初期化（オブジェクトの生成と紐づけ）と，制御器の外側にある毎ステップの処理を対象に，改善できる箇所をまとめる。
**制御器（MPC / SCOOT / LocalAgent）のロジックには手を入れない**ことを前提とする。

- 作成日: 2026-12-12
- 対象: `develop`（f0e996815）時点のコード
- 進捗: 「進め方」の 1（安全網），2（A-3, B-6），3（B-1 / B-2）は実施済み。C（COM 呼び出しのポート化と A-2 の初期化時の一括取得）も実施済み（2026-12-19，スモークテストで develop と照合）。A-1 も実施済み（2026-12-19）。B-4 は重複していた分岐を表にまとめた（2026-12-20）。

## 方針

- 制御器は `road.queue_counters` や `intersection.signal_controller` などの属性をたどって状態を読んでいる。この**属性インタフェースを変えない**範囲で内部を直す。
- 返す値が変わらないことを，固定シードの実行結果の比較で確認しながら進める（[進め方](#進め方) を参照）。

---

## A. 高速化

### A-1. エピソード間で Vissim と道路網を再利用する

- [x] 実施済み（2026-12-19）

[objects/vissim.py](../objects/vissim.py) で `Vissim.run()` ごとに一度だけ COM に接続し，ネットワークとレイアウトを読み込む。連続回数の上限は設けず，既存の学習終了条件に従う。通常終了時も例外時も最後に `Exit()` を呼ぶ。

- 次のエピソードがあるときだけ，保存後に [VissimComAdapter](../objects/simulator_port.py) で `Simulation.Stop()` を実行する。`KEEPALL` で評価 DB が増え続けないよう，実行前後の `SimulationRuns` の差分が 1 件のとき，その回だけを `RemoveSimulationRun` で取り除く。既存の履歴と最終回は削除しない。
- [Simulation](../objects/simulation.py) は次の開始時に時刻が 0 に戻ったことを確認し，シード・実行時間・評価条件を設定する。
- [Network](../objects/network.py) は道路網と COM 参照を保持し，記録・車両データ・信号予定・制御器への参照をリセットする。設定再読込時は道路網を再構築する。毎回，流入量と右左折率を適用し，制御器を作り直す。DRL のモデルやバッファは従来どおり `SharedResources` で引き継ぐ。交差点に前回の `master_agent` が残ると，次の回で学習器が作られず，学習と終了判定が動かなくなるので注意。

#### 確認結果（Vissim 2021.00-13）

- 変更前の `26775208b` と比較。7-4-1，balanced_800，DRL 新規学習（CPU，60 秒 × 3 回，乱数固定，1 worker）で，信号・待ち行列・遅延・通過台数の各ステップ，学習セッション，モデル・ターゲットモデル・optimizer の保存値が一致した。2・3 回目の準備時間は 53.68 / 43.72 秒から 7.48 / 7.58 秒になった（前回終了処理を含む，単発計測）。評価 DB は 3 個から 1 個になった。
- 7 worker の試行では 2 回目にランダム探索の行動が分かれた。並列実行時の乱数の割り当て順は固定していない。既存の DRL test 用モデル `simulator_1/config_3` はこの環境になく，学習済みモデルでの比較は未実施。
- [連続実行テスト](../tests/vissim/test_repeated_episodes.py) は `uv run pytest -m vissim tests/vissim/test_repeated_episodes.py` で実行する。1-4-1 の SCOOT で seed を 1 → 2 → 1 と変え，同じ seed の CSV が一致することを確認する。
- 7-4-1，balanced_800，100 秒の MPC と SCOOT で，各 35 ファイルの `performance_metrics.csv` が変更前と一致した。
- 1-4-1 で seed 1 と 2 を交互に使う SCOOT を 30 回連続で実行し，seed ごとに CSV が一致した。30 秒ずつの試行は他の検証が重なり後半が遅くなったため，A-1 の実機検証を直列にして 12 秒ずつ再計測した。再計測の 2〜11 回目と 21〜30 回目の中央値は，準備 1.35 → 1.40 秒，実行 3.70 → 3.45 秒，Vissim のワーキングセット 882.7 → 891.0 MiB，Python 608.5 → 608.8 MiB。各回の実行中に `SimulationRuns` が 1 件であることを確認した。長時間のメモリ使用量の推移は未確認。

### A-2. 初期化中の COM 呼び出しが細かい

- [x] 実施済み（2026-12-19。C の「進捗」を参照）

- 要素ごとに `AttValue('No')` を呼んでいる。`com.Lane.Link.AttValue('No')` のような `.` の連鎖は，`.` ごとに COM の往復が発生する。
  - 例: [objects/signal_heads.py](../objects/signal_heads.py)（`SignalHead._connectObjects`），[objects/data_collections.py](../objects/data_collections.py)（`DataCollectionPoint._connectObjects`），[objects/queue_counters.py](../objects/queue_counters.py)
- [objects/links.py](../objects/links.py) の `Links._initElements` は，同じリンクの `AttValue('No')` を最大3回呼んでいる。
- **改善案**: コレクション単位の `GetMultiAttValues` / `GetMultipleAttributes` でまとめて取得し，辞書で引く。
  - `'Lane\\Link\\No'` のような関係パス指定が Vissim 2021 で使えるかは，実機での確認が必要。→ 2026-12-19 に使えることを確かめた（C の「進捗」を参照）。

### A-3. 毎ステップの処理の残り

- [ ] `Link._getVehicleDataFromVissim` で，`Net.Vehicles` から全車両を一括で取ってリンクごとに振り分ける案（未実施）。`sort_values` が安定ソートでないため，取得順が変わると同じ位置の車両の並びが変わるおそれがある。取得順が同じかを実機で確かめてから行う。

---

## B. 構造・依存の問題

### B-1. 制御器側の `upper_object.__class__.__name__ == '...'` による分岐

- [x] 道路網の Container の分岐は `NetworkBuilder`（[objects/network_builder.py](../objects/network_builder.py)）でなくした。
- [ ] 制御器側（`LocalAgents`，`MpcControllers`，`ProtoQNet`）の分岐が残っている。制御器の作成を整理するときにあわせて行う。

気づいた点（未修正）:

- [ ] `Road.inflow_volume` は，道路のリンクを順に見て `input_volume` で上書きしているため，右折リンクの `None` が最後に残る。どこからも読まれていないので，スナップショットでは今の値のまま固定している。
- [ ] `layout/legacy/` の 9-3-1，9-5-1，4-4-2 などは古い形式（`link_input_tags.csv`）のままで，今の `Config` では読めない。三差路・五差路の道路網のテストは，これらを今の形式に直してから行う。

### B-3. 全オブジェクトが `config` / `executor` / `network` / `com` を持っている

どこからでも何にでも手が届く「サービスロケーター」の状態になっている。
依存が見えにくく，Vissim なしでのテストもできない。各オブジェクトには必要なものだけを渡す。

- [ ] 未実施（COM 呼び出しは C でアダプタに集めたが，`config` / `executor` / `network` などはまだ全オブジェクトが持っている）

### B-4. `control_method` による分岐が各所に重複している

Intersection / SignalController / SignalGroup / Simulation / Network / Config に分岐がある。
特に `deque` の `maxlen` の計算は，[objects/signal_controllers.py](../objects/signal_controllers.py) の `SignalController._initProps` と `SignalGroup._initProps` にまったく同じものがある。

**改善案**: 制御手法ごとの設定を1か所にまとめる（`maxlen` を返す関数を1つだけにする，制御手法名 → クラスの対応表を作る，など）。

- [x] 重複していた分岐を [objects/control_methods.py](../objects/control_methods.py) の表（`CONTROL_METHODS`）にまとめた（2026-12-20）。
  - 信号の予定（`future_phase_ids` / `future_signal_colors`）の長さ: `getFutureSteps`
  - エピソードごとに外す制御器の属性（`Intersection.resetEpisode`，`SignalController._resetController`）: `resetControllerAttrs`
  - 計算時間を記録するか（`Network` の `['scoot', 'scoot_legacy', 'max_pressure']` の 2 か所）: `records_calc_time`
  - `Simulation` の終了判定とシードは，`drl` とそれ以外の 2 通りにした（知らない手法は `_initProps` の `getControlMethod` で止める）。`bc` は以前ここで `NotImplementedError` を出していたが，時間で終わり固定シードを使うようになった。`Config` が `bc` を受け付けないので実行には影響しない。
  - 制御手法ごとのトポロジーのスナップショット（`maxlen` と制御器の属性を含む）が変わらないことを確かめた。Vissim のスモークテストは，このマシンで Vissim の COM に接続できず（REGDB_E_CLASSNOTREG）回していない。
- [ ] 残り: 次の分岐は 1 か所ずつにしかないので残した。B-1 で制御器の作成を整理するときにあわせて表へ移す。
  - `Network._initControllers`（制御器のクラスの生成），`Simulation.run` の実行関数の選択，`Network._makeCalcTimeRecordsMap` の取得元（`mpc_controller` / `local_agent`）
  - `drl` だけの処理（`drl_info` を読む，報酬・モデルの保存，`ConfigChangeHandler` のフェーズ表の更新）

### B-5. 安全性の問題

- [ ] [libs/container.py](../libs/container.py) の `__getitem__` と `delete` が `KeyError` を握りつぶして `None` を返す（`print` するだけ）。そのため，エラーが離れた場所で `AttributeError` として出る。
- [libs/executor.py](../libs/executor.py)
  - [ ] `futures` リストを全体で共有していて，スレッドセーフではない。
  - [ ] `wait()` は他の呼び出し元が積んだ future まで待つ。worker の中から呼ぶとデッドロックする（現状は呼ばれていない）。
  - [ ] GIL があるので，小さい pandas 処理をスレッドに分けると逆に遅くなる可能性がある。計測してから判断する。

### B-6. 残り

- [ ] 設定ファイルの監視: `Config`（`config/` を監視）と `ConfigChangeHandler`（`layout/` を監視）の 2 つの watchdog を 1 つにまとめる（未実施）。
- [x] `control_method: bc`（MPC のデータから DNN を学習する行動クローン）: **復旧も削除もせず，コードを残す**（2026-12-12 決定）。Config で受け付けるようには直さないが，各所の分岐と `bc_agent.py` / `bc_buffers.py` は消さない。B-4 などで分岐をまとめるときも `bc` の分岐は移して残す。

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

- [x] **SimulatorPort / VissimComAdapter**: Vissim の COM 呼び出しをアダプタ1つに集める。一括取得（A-2, A-3）もここで実装するので，高速化と依存の低減を同時に進められる。
- [x] **FakeAdapter**: Vissim がなくても，初期化と紐づけの単体テストを書けるようにする。リファクタで壊していないかを確かめる安全網になる。

### 進捗

- `SimulatorPort` / `VissimComAdapter` に，ネットワーク読込，QuickMode，シミュレーション・評価設定，信号状態設定，実行，終了を追加した。`FakeAdapter` もこれらの操作をメモリ上で受け付ける。
- ネットワーク構築時の列挙・関連付け，初期属性取得，毎ステップの一括取得，設定値の書き込みは `SimulatorPort` 経由になった。待ち行列と遅延値は複数属性を 1 回で取得する。`FakeAdapter` と記録 COM を使うトポロジー・単体テスト側もポートを通すようにした。
- 各ドメインオブジェクトは COM 呼び出しを直接行わなくなったが，構築時の COM オブジェクト参照を保持し，アダプタへ渡している。
- A-2（2026-12-19，ブランチ `refactoring-stage4`）: 初期化時の属性と関係（`Lane\Link\No` などの関係のパス）を，`NetworkBuilder` がコレクションごとに `GetMultipleAttributes` で一括取得するようにした。各要素のコンストラクタは取得済みの値を受け取る。7-4-1 で，要素ごとの読み込み約 12.4 秒が一括取得で約 2 ミリ秒になった。
  - 複数の値を持つ関係（`VehTravTmMeas`，`DataCollectionPoints`）は `'1,2'` のようなカンマ区切りの文字列で返るので，`parseNumbers` で分ける。
  - `SGs` からは `SigHeads` を一括取得できないので，`SignalHeads` の `SG\SC\No` と `SG\No` から信号群ごとの信号灯器を集める（`SG.SigHeads.GetAll()` と同じ順になることを 7-4-1・1-4-1 で確かめた）。
  - `tests/fixtures/vissim_net/` の記録を新しい形式で取り直した。道路網のスナップショットは変わっていない。
  - `SimulatorPort` から使われなくなった `get_attribute` / `get_count` を消した。
- 不具合の修正（2026-12-19）: 4736dcf03 で `VissimComAdapter` を LoadNet の前に作るようになり，LoadNet 前に取った `Simulation` を使い続けていた。そのため develop（26bc85f22）では，起動直後にシミュレーション時刻の読み込みで `[VIS-007] ... SIMSEC` が出て，どの制御手法も動かなかった。`Simulation` を使うたびに取り直すように直した（b76a60aee。develop にはまだ入れていない）。
- 基準結果を取るスクリプトが，4d2f6631a の config.yaml の新しいキー名に合っておらず，指定した手法でなく元の設定（drl）のまま回っていたので直した。

#### 照合（2026-12-19）

- スモークテスト（`tests/vissim/test_smoke.py`，7-4-1・balanced_800・100 秒）で，develop（eacf23c90）とこのブランチ（develop を取り込んだ d00ebf700）を比べ，scoot・mpc の `performance_metrics.csv` が 35/35 ファイルずつ一致した。A-2 で出力は変わっていない。
- mpc は，別に b76a60aee までの結果が基準（c9a52401f）と一致することも確かめている（200 秒，35/35 ファイル）。
- 確かめていないこと:
  - [ ] drl: 学習済みモデル（`data/drl/simulator_1/config_3`）がこのマシンになく，回していない。
  - [ ] scoot の 0d5e3d692（基準と一致を確かめた最後のコミット）から develop までの変更（bbf525217 の NetworkBuilder，d4b9a04ef の layout の構成変更，4d2f6631a の config の構造変更，4736dcf03 の SimulatorPort）。スモークテストは 0d5e3d692 では動かない。必要になったら，0d5e3d692 の `run_baseline.sh` を 100 秒にして基準を取り直して比べる。

### 取り入れない部分

- 設定や保存まですべてポート化し，domain / application / infrastructure の3層に分けるような教科書通りの構成。研究用シミュレーターでは手間に見合わない。

---

## 進め方

制御器を壊さない順に進める。

- [x] 安全網: 変更前後の結果は，Vissim のスモークテスト（`uv run pytest -m vissim tests/vissim --smoke-save=<dir>` / `--smoke-baseline=<dir>`）で比べる。以前は [misc/baseline/run_baseline.sh](../misc/baseline/run_baseline.sh) と [misc/baseline/compare.py](../misc/baseline/compare.py) を使っていた。各ステップの状態量は，Vissim を使わない特性テスト（`tests/unit/`）で固定している。

1. [x] **C**: `SimulatorPort` を入れ，COM 呼び出しをアダプタに集める（A-2 もここで対応）。実施済み（2026-12-19）
2. [x] **A-1**: エピソード間でのオブジェクトの使い回し。
