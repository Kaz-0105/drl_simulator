# テスト導入計画（テスト駆動開発の段階的導入）

テストを書く仕組みと，テストを先に書いてから実装する開発の進め方（TDD）を，段階的に入れるための設計案をまとめる。

- 作成日: 2026-12-12
- 対象: `develop`（cee165cea）時点のコード
- 関連: [refactoring-plan.md](refactoring-plan.md)（特に「C. ヘキサゴナルアーキテクチャの適用」と「進め方」）
- 進捗: Phase 0（土台づくり），Phase 1（依存の少ない部分の単体テスト），Phase 2（既存ロジックの特性テスト），Phase 3（報酬計算の切り出しと TDD）を実施済み。次は Phase 4（COM の境界と偽の COM）

## 目的

- 変更で既存の挙動を壊したときに，Vissim を回す前に気づけるようにする。
- 新しい報酬・状態量・制御ロジックを，テストで仕様を決めてから実装できるようにする。
- [refactoring-plan.md](refactoring-plan.md) のリファクタを，挙動を変えていないと確かめながら進められるようにする。

## 現状

- テストコード，pytest，テスト用の設定はない。動作確認は `uv run main.py` で Vissim を回して目で見ている。
- Vissim の COM を直接呼んでいるのは `objects/` の 11 ファイル（`links.py`, `signal_controllers.py`, `simulation.py`, `vissim.py`, 計測器まわりなど）。`self.com.AttValue(...)` の形で各クラスに散らばっている。
- 制御器（`local_agents.py`, `mpc_controllers.py`, `scoot_legacy_controllers.py`）や学習まわり（`apex_buffer.py`, `proto_q_net.py`）は COM を直接呼ばない。ただし `upper_object.config` や `self.roads` など，上位オブジェクトの属性をたどって値を読む。
- 乱数のシードは `config.yaml` の `simulator.seed` で Vissim に渡している（[objects/simulation.py](../objects/simulation.py)）。

## 方針

1. **Vissim が要らない部分から始める。** COM に触れる部分は後回しにし，境界を整理してからテストする。
2. **既存コードはまず「今の挙動」を記録する。** 正しい値がわからない既存ロジックは，今の出力をそのまま期待値にする（特性テスト）。仕様を決めるテストは新しいコードから書く。
3. **新しいコードは TDD で書く。** 計算部分を，入力（`DataFrame` / `ndarray` / dict）を受け取って値を返す関数に切り出し，先にテストを書く。
4. **テストは速く保つ。** 普段実行するテストは全体で数十秒以内にする。Vissim を使うテストは印を付けて分ける。
5. **テストのために既存の挙動を変えない。** 切り出しは「同じ値を返す」ことをテストで確認しながら行う。

## テストの種類

| 種類 | 対象 | Vissim | 実行のタイミング | 印（marker） |
| --- | --- | --- | --- | --- |
| 単体テスト | 純粋な計算，`libs/`，バッファ，ネットワーク | 不要 | 毎回（コミット前） | なし |
| 特性テスト | 既存の報酬・状態・MPC 行列などの今の出力 | 不要 | 毎回 | なし |
| 結合テスト（偽の COM） | `Network` の初期化と紐づけ | 不要 | 毎回 | なし |
| スモークテスト | 小さいレイアウトで短時間シミュレーション | 必要 | `develop` へのマージ前，手動 | `vissim` |
| 回帰テスト（ゴールデンマスタ） | 固定シードで 1 エピソード回した結果の比較 | 必要 | リファクタの前後，手動 | `vissim`, `slow` |

## 構成

### ディレクトリ

```
tests/
├── conftest.py              # 共通の fixture（乱数の固定，CPU，snapshot）と --update-snapshots
├── fixtures/                # 小さな入力データ（CSV, YAML）
│   └── snapshots/           # 特性テストの期待値（テストファイルのパスごと，.json / .npz）
├── fakes/                   # 偽の COM オブジェクト，上位オブジェクトのスタブ
│   ├── stubs.py             # StubObject, StubConfig など
│   ├── intersection.py      # 十字路 1 つ分の道路・リンク・車線，車両データ，フェーズ定義の読み込み
│   └── local_agent.py       # LocalAgent をコンストラクタなしで作る，計測器のスタブ
├── helpers/                 # snapshot.py（スナップショットの保存と比較）
├── unit/
│   ├── libs/                # test_common.py, test_container.py, test_executor.py
│   ├── buffers/             # test_sum_tree.py
│   ├── neural_networks/     # test_proto_q_net.py
│   ├── agents/              # test_reward.py（特性），test_reward_functions.py（仕様），test_rotate_state.py
│   ├── controllers/         # test_new_mpc_matrices.py, test_scoot_legacy.py, test_scoot.py, test_scoot_controller.py
│   └── helpers/             # test_snapshot.py
├── integration/             # 偽の COM を使った Network の組み立て
└── vissim/                  # Vissim が必要なテスト（スモーク・回帰）
```

### 依存と設定

- `uv add --dev pytest` で開発用の依存として入れる（`pyproject.toml` の `[dependency-groups] dev` に入る）。必要になったら `pytest-cov` も足す。
- `pyproject.toml` に設定を書く。

```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["."]
markers = [
    "vissim: Vissim（COM）が必要なテスト",
    "slow: 実行に数分以上かかるテスト",
]
addopts = "-m 'not vissim and not slow'"
```

- 実行方法:

```bash
uv run pytest                 # 普段のテスト（Vissim 不要）
uv run pytest -m vissim       # Vissim が必要なテスト
uv run pytest -m "vissim or not vissim"   # すべて
```

### 上位オブジェクトのスタブ

既存のクラスは，コンストラクタで上位オブジェクトを受け取り，`upper_object.config` などを読む。テストでは必要な属性だけを持つスタブを渡す。

```python
# tests/fakes/stubs.py のイメージ
class StubConfig(Common):
    def __init__(self, **info_map):
        super().__init__()
        for name, value in info_map.items():
            self.set(name, value)   # 例: drl_info={...}, simulator_info={...}

class StubBuffer(Common):
    def __init__(self, config, size, tmp_path):
        super().__init__()
        self.config = config
        self.size = size
        self.buffer_file_path_map = {'tree': tmp_path / 'tree.npy'}
        ...
```

- スタブに足りない属性があると `Common.get` が `AttributeError` を出すので，何に依存しているかがテストから見える。
- スタブが大きくなりすぎるクラスは，計算部分を切り出す候補とする（Phase 3）。

## 段階的な導入

### Phase 0: 土台づくり

- pytest を入れ，`tests/` と `conftest.py` を作る。
- 何もしないテストを 1 つ置き，`uv run pytest` が通ることを確認する。
- CLAUDE.md に「テストの実行方法」と「コミット前に `uv run pytest` を通す」ことを追記する。コミットの type に `test`（テストの追加・修正）を足す。

完了条件: `uv run pytest` が新しい worktree で `uv sync` 直後から通る。

### Phase 1: 依存の少ない部分の単体テスト

| 対象 | テストすること |
| --- | --- |
| [libs/common.py](../libs/common.py) | `get` / `set` / `has`，`type='copy'` が深いコピーを返すこと，存在しない属性で `AttributeError` |
| [libs/container.py](../libs/container.py) | `getKeys` の並び替え，`getAll(sorted_flg=True)`，存在しないキーの扱い（後述） |
| [libs/executor.py](../libs/executor.py) | `submit` したタスクが `wait` で完了すること，例外が `wait` で上がること |
| [objects/buffers/apex_buffer.py](../objects/buffers/apex_buffer.py) の `SumTree` | 根の値が葉の合計になること，`update` 後の伝播，優先度に比例したサンプリング（シード固定で多数回引いて頻度を見る），`size` が 2 のべきでないときの `num_leaves` |
| [objects/neural_networks/apex/proto_q_net.py](../objects/neural_networks/apex/proto_q_net.py) | ダミー入力での出力の shape，`requires_grad=False` で勾配が流れないこと，CPU で動くこと |

- [refactoring-plan.md](refactoring-plan.md) B-5 にある `Container.__getitem__` が `KeyError` を握りつぶす問題は，まず「今は `None` を返す」ことを特性テストとして書く。挙動を直すときに，テストを `KeyError` を期待する形に書き換える（ここで初めて TDD の形になる）。

完了条件: 上の表の対象にテストがあり，すべて Vissim なしで通る。

### Phase 2: 既存ロジックの特性テスト

正しい値がわからない既存ロジックについて，今の出力を保存して比較する。

| 対象 | 入力の作り方 | 比較するもの |
| --- | --- | --- |
| `LocalAgent._getWaitingVehiclesReward` ほか報酬 | 小さな `vehicles_df_map` と計測器のスタブを手で作る | 報酬の値 |
| `LocalAgent._rotateState` / `_runDataAugmentation` | ダミーの state | 回転後の state。4 回回すと元に戻る，などの性質も確認する |
| MPC の `_updateA` 〜 `_updateE` | 小さい交差点 1 つ分の道路パラメータ | 行列の shape と値（`tests/fixtures/` に `.npz` で保存） |
| SCOOT のスプリット・サイクル計算 | 計測値のスタブ | 更新後のスプリット・サイクル長 |

- 期待値の保存と比較は小さなヘルパー（`assert_matches_snapshot(name, value)`）にまとめる。期待値を作り直すときは `--update-snapshots` のようなオプションで明示的に行う。
- 期待値ファイルは小さく保ち（1 ファイル数十 KB まで），`tests/fixtures/` に入れて git 管理する。`data/` の実験結果は使わない。
- 乱数を使う処理は `random` / `numpy` / `torch` のシードを fixture で固定する。

完了条件: 報酬 4 種類，状態の回転，MPC の行列について，今の出力を固定したテストがある。

#### 実施内容

- スナップショット: `snapshot` fixture（[tests/helpers/snapshot.py](../tests/helpers/snapshot.py)）。`snapshot.assert_match('名前', value)` で，`ndarray`（の dict）は `.npz`，それ以外は `.json` に保存して比べる。浮動小数点数は相対誤差 1e-9 まで一致とみなす。期待値がないときは書き出してテストを失敗させ，`uv run pytest --update-snapshots` で作り直す。
- `LocalAgent` はコンストラクタが Network 全体を必要とするので，`__new__` で作り，計算が読む属性だけを入れる（[tests/fakes/local_agent.py](../tests/fakes/local_agent.py)）。
- `NewMpcController` と `ScootController` は，十字路 1 つ分のスタブ（[tests/fakes/intersection.py](../tests/fakes/intersection.py)）を渡して本物のコンストラクタで作る。フェーズ定義は `config/meta/phases/` の CSV を読む。
- MPC・SCOOT の設定値は `config.yaml` の値をテストに写して固定した（`config.yaml` を変えてもスナップショットが変わらないように）。

| 対象 | テスト | 内容 |
| --- | --- | --- |
| 報酬 | [test_reward.py](../tests/unit/agents/test_reward.py) | waiting_vehicles（重み 3 種，スケーラ 2 種，movement / spillback ボーナス），speedy_vehicles，space，throughput |
| 状態の回転 | [test_rotate_state.py](../tests/unit/agents/test_rotate_state.py) | 道路の付け替え，対称フェーズ，4 回で元に戻る，90° × 2 = 180°，データ拡張の件数，割引累積報酬 |
| MPC | [test_new_mpc_matrices.py](../tests/unit/controllers/test_new_mpc_matrices.py) | 道路パラメータ，交通流モデル（A〜E，pos_vehs），変数の並び，最適化問題（P, q, Peq, qeq, f, 上下限，整数性） |
| 旧 SCOOT | [test_scoot_legacy.py](../tests/unit/controllers/test_scoot_legacy.py) | 待ち行列・閉塞の判定，飽和度，サイクル長の調整 3 通り，スプリットの調整 3 通り，100 ステップの推移 |
| SCOOT（仕様） | [test_scoot.py](../tests/unit/controllers/test_scoot.py)，[test_scoot_controller.py](../tests/unit/controllers/test_scoot_controller.py) | 青の時間割（赤の挿入），周期流入パターン，分散モデル，飽和度，Split / Offset / Cycle の最適化器，地域の分け方，上流の交差点の探索，信号の進行 |

#### 特性テストで見つかった今の挙動（3〜5 は直すかどうか未定）

テストには今の挙動をそのまま書いてある。直すときは先にテストを「正しい挙動」に書き換えてから直す（TDD）。

1. ~~**`NewMpcController._updateD1` が別の車両の信号 ID を使う**~~ → 修正済み。単一車線の分岐のループが `for idx in range(...)` で `vehicle_row` を更新せず，直前に処理した組み合わせ（別の道路のこともある）の最後の車両の信号 ID が入っていた。4c5413ea6 で変数名を変えたときに `iterrows()` が消えたもので，`iterrows()` に戻した。`test_d1_of_single_lane_combination_uses_each_vehicle_signal`
2. ~~**右折分岐のない道路で `NewMpcController` が落ちる**~~ → 1 と同じ原因で，1 の修正で直った。`test_traffic_flow_model_of_road_without_branch`
3. **speedy_vehicles 報酬が各計測点の最後の計測器しか数えない**。`num_vehs_record` を読む行が計測器のループの外にあり，`'multiple'` の計測器も除外されない。`test_speedy_vehicles_reward_counts_only_last_measurement_of_each_point`（Phase 3 の後は `LocalAgent._collectSpeedyPassCounts` にこの挙動が残っている）
4. **回転後の state の `intersection` の形が違う**。元は `(1, 17)`，`_rotateState` の後は `(17,)`（`unsqueeze` していない）。`test_rotated_intersection_is_not_unsqueezed`
5. **space 報酬は使われていない**。`road_max_queue_map` を設定する場所がなく，`_initProps` も `reward_type: space` を受け付けない。

#### 未決事項の決定

- MPC の特性テストは，実験で使っている `NewMpcController`（`definition: 4`）だけに書いた。`MpcController`（definition 1〜3）は対象外。
- 本物の `Config` は使わず，スタブで必要な設定だけを渡す。

### Phase 3: 計算部分の切り出しと TDD

Phase 2 のテストを安全網にして，計算部分をクラスの外に出す。

```python
# 例: objects/rewards.py（新規）
def waiting_vehicles_reward(vehicles_df_map, pass_counts, bonus_route_list_map, params) -> float:
    ...

# LocalAgent 側は値を集めて渡すだけにする
def _getWaitingVehiclesReward(self):
    return waiting_vehicles_reward(self.vehicles_df_map, self._collectPassCounts(), ..., self.reward_params)
```

- 切り出した直後に Phase 2 の特性テストが通ることを確認する（挙動が変わっていないことの確認）。
- その後，切り出した関数に対して仕様を表すテスト（「全車両が待っていれば -1」「車両がいなければ 0」など）を足す。
- **ここから先の新機能は TDD で書く。** 例: 新しい報酬タイプを追加するときは，
  1. `tests/unit/agents/test_reward_functions.py` に期待する値のテストを書き，失敗することを確認する
  2. `objects/rewards.py` に関数を実装してテストを通す
  3. `LocalAgent._getReward` の分岐に追加する
  4. `config.yaml` に設定値を追加する（ハードコードしない）

完了条件: 報酬計算が関数として切り出され，新しい報酬タイプを Vissim なしで開発できる。

#### 実施内容

- [objects/rewards.py](../objects/rewards.py) に報酬 4 種類（waiting_vehicles, speedy_vehicles, space, throughput）と，waiting_vehicles のスケーラ（tanh, tanh_linear）を関数として切り出した。入力は `vehicles_df_map`，通過台数のリスト（`PassCount`），道路ごとの辞書（`spillback_flg_map`, `max_speed_map` など）。
- `LocalAgent` 側は値を集めて渡すだけにした。通過台数は `_collectPassCounts`（waiting_vehicles, throughput），`_collectSpeedyPassCounts`（speedy_vehicles。Phase 2 の 3 の挙動のまま）で集める。`WaitingVehiclesRewardScaler.forward` は関数を呼んで float を返す。
- 足し算の順序を変えず，Phase 2 のスナップショットは作り直さずに通った（挙動が変わっていないことの確認）。
- 削除した `_getWeightArray` / `_getMovementBonusArray` / `_getSpillbackBonusArray` のテストは関数のテストに移した。
- 仕様テスト [test_reward_functions.py](../tests/unit/agents/test_reward_functions.py): 進路の振り分け（十字路・三差路），重みの半減，「全車両が待てば -1・待たなければ 1」「車両も通過もなければ 0」，通過・movement・spillback ボーナスの掛かり方，報酬が -1〜1 に収まること（乱数の入力 50 通り），スケーラの中心と単調性，speedy のしきい値（ちょうどは遅い側），space・throughput の値。
- 特性テスト（[test_reward.py](../tests/unit/agents/test_reward.py)）は `LocalAgent` を通した値の固定として残す。新しい報酬は仕様テストに書く。

### Phase 4: COM の境界と偽の COM

[refactoring-plan.md](refactoring-plan.md) の C（`SimulatorPort` / `VissimComAdapter` / `FakeAdapter`）と一緒に進める。

- 最初は，COM オブジェクトのふりをする小さな偽物（`AttValue` / `SetAttValue` / `GetMultiAttValues` に辞書で答える）を `tests/fakes/` に作る。`layout/<name>/` の CSV と，テスト用に書き出した属性値から組み立てる。
- `Network` の初期化と紐づけ（リンク → 道路 → 交差点，信号の対応）を，偽の COM で組み立ててテストする。
- `SimulatorPort` を導入したら，偽の COM を `FakeAdapter` に置き換える。Vissim から取った 1 エピソード分の車両データを保存し，`FakeAdapter` で再生すれば，制御器の 1 ステップを Vissim なしで動かせる。

完了条件: 小さいレイアウト（例: `1-4-1`）の `Network` を Vissim なしで組み立てるテストがある。

### Phase 5: Vissim を使うテスト

- **スモークテスト**: 小さいレイアウトで，`drl`（`test` モード）/ `mpc` / `scoot` をそれぞれ数十秒（シミュレーション時間）だけ回し，例外なく終わることを確認する。結果は一時ディレクトリに出し，`data/` は汚さない。
- **回帰テスト（ゴールデンマスタ）**: [refactoring-plan.md](refactoring-plan.md) の「進め方」1 と同じもの。固定シードで 1 エピソード回し，`performance_metrics.csv` と各ステップの状態量が保存した値と一致するかを確認する。
- どちらも `@pytest.mark.vissim` を付け，普段は実行しない。`develop` へのマージ前とリファクタの前後に手動で実行する。

完了条件: 3 つの制御手法のスモークテストと，1 つのレイアウトの回帰テストがある。

## 運用ルール（Phase 0 で CLAUDE.md に追記する案）

- コミット前に `uv run pytest` を通す。
- バグを直すときは，先にそのバグを再現するテストを書く。
- 新しい報酬・状態量・制御ロジックは，計算部分を関数にしてテストから書く。
- 期待値（スナップショット）を作り直すコミットは，コードの変更と分け，理由を本文に書く。
- コミットの type に `test` を追加する（例: `test(#150): SumTreeのテストを追加`）。

## CI について

- GitHub Actions の Windows ランナーで `uv sync` → `uv run pytest` を回せば，Vissim 不要のテストは自動で確認できる。
- torch は CUDA 版を取得するので，CI ではダウンロードが重い。CPU 版に切り替える仕組み（`uv` の extra や環境変数）が必要になる。
- Vissim はライセンスが必要なので CI では回さない。Phase 2 まで進んでから導入を判断する。

## 注意点・未決事項

- **乱数**: 学習の結果そのものは比較しない。shape，値の範囲，対称性，シード固定での再現性などの性質をテストする。
- **GPU**: テストはすべて CPU で動くようにする（`device` を fixture で `cpu` に固定）。
- **スレッド**: `Executor` を使う処理はテストでは `max_workers=1` にして順序を固定する。
- **ファイル書き込み**: `ApexBuffer` などファイルに保存するクラスは，pytest の `tmp_path` に書き出すようにする。保存先をコンストラクタの外から渡せない場合は，Phase 2 で最小限の変更を入れる。
- **決定（Phase 2）**: `config.yaml` の読み込み（[config/config.py](../config/config.py)）は watchdog でファイルを監視するので，テストでは本物の `Config` を使わず，スタブだけで済ませる。
- **決定（Phase 2）**: MPC は目的関数の設定（`waiting_vehicles` の `definition` が 4・5 かどうか）で `MpcController` と `NewMpcController`（[new_mpc_controllers.py](../objects/new_mpc_controllers.py)）を使い分けている。特性テストは実験で使っている `NewMpcController` だけに書いた。`MpcController` を変更するときは，先に同じ形の特性テストを足す。
