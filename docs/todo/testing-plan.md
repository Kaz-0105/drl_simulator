# テスト導入計画（テスト駆動開発の段階的導入）

テストを書く仕組みと，テストを先に書いてから実装する開発の進め方（TDD）を，段階的に入れるための設計案をまとめる。

- 作成日: 2026-12-12
- 対象: `develop`（cee165cea）時点のコード
- 関連: [refactoring-plan.md](refactoring-plan.md)（特に「C. ヘキサゴナルアーキテクチャの適用」と「進め方」）
- 進捗: Phase 0〜3（土台づくり，単体テスト，特性テスト，報酬計算の切り出し）は実施済みのため，この文書から削除した。道路網を偽の `Net` で組み立てるテストは `NetworkBuilder` を作ったときに用意した。`FakeAdapter`（[objects/simulator_port.py](../objects/simulator_port.py)）は作成済みで，偽の `Net` を使うテストもこれを通すようになった。次は Phase 4 の残り（記録した車両データの再生）

## 目的

- 変更で既存の挙動を壊したときに，Vissim を回す前に気づけるようにする。
- 新しい報酬・状態量・制御ロジックを，テストで仕様を決めてから実装できるようにする。
- [refactoring-plan.md](refactoring-plan.md) のリファクタを，挙動を変えていないと確かめながら進められるようにする。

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

## 残りの段階

### Phase 4: COM の境界と偽の COM

[refactoring-plan.md](refactoring-plan.md) の C（`SimulatorPort` / `VissimComAdapter` / `FakeAdapter`）と一緒に進める。

- 偽の `Net`（[tests/fakes/vissim_net.py](../tests/fakes/vissim_net.py)）で `Network.buildTopology` を Vissim なしで動かすテストは作成済み（[test_network_topology.py](../tests/unit/network/test_network_topology.py)）。
- 済: `SimulatorPort` と `FakeAdapter` を導入し，偽の `Net` を使うテストは `FakeAdapter` を通すようにした（[refactoring-plan.md](refactoring-plan.md) の C）。
- 残り: Vissim から取った 1 エピソード分の車両データを保存し，`FakeAdapter` で再生すれば，制御器の 1 ステップを Vissim なしで動かせる。

完了条件: 制御器の 1 ステップを `FakeAdapter` で Vissim なしで動かすテストがある。

### Phase 5: Vissim を使うテスト

- **スモークテスト**: 小さいレイアウトで，`drl`（`test` モード）/ `mpc` / `scoot` をそれぞれ数十秒（シミュレーション時間）だけ回し，例外なく終わることを確認する。結果は一時ディレクトリに出し，`data/` は汚さない。
- **回帰テスト（ゴールデンマスタ）**: [refactoring-plan.md](refactoring-plan.md) の「進め方」1 と同じもの。固定シードで 1 エピソード回し，`performance_metrics.csv` と各ステップの状態量が保存した値と一致するかを確認する。
- どちらも `@pytest.mark.vissim` を付け，普段は実行しない。`develop` へのマージ前とリファクタの前後に手動で実行する。

完了条件: 3 つの制御手法のスモークテストと，1 つのレイアウトの回帰テストがある。

## 特性テストで見つかった今の挙動（直すかどうか未定）

テストには今の挙動をそのまま書いてある。直すときは先にテストを「正しい挙動」に書き換えてから直す（TDD）。

1. **speedy_vehicles 報酬が各計測点の最後の計測器しか数えない**。`num_vehs_record` を読む行が計測器のループの外にあり，`'multiple'` の計測器も除外されない。`test_speedy_vehicles_reward_counts_only_last_measurement_of_each_point`（Phase 3 の後は `LocalAgent._collectSpeedyPassCounts` にこの挙動が残っている）
2. **回転後の state の `intersection` の形が違う**。元は `(1, 17)`，`_rotateState` の後は `(17,)`（`unsqueeze` していない）。`test_rotated_intersection_is_not_unsqueezed`
3. **space 報酬は使われていない**。`road_max_queue_map` を設定する場所がなく，`_initProps` も `reward_type: space` を受け付けない。

## CI について

- GitHub Actions の Windows ランナーで `uv sync` → `uv run pytest` を回せば，Vissim 不要のテストは自動で確認できる。
- torch は CUDA 版を取得するので，CI ではダウンロードが重い。CPU 版に切り替える仕組み（`uv` の extra や環境変数）が必要になる。
- Vissim はライセンスが必要なので CI では回さない。導入するかは未定。

## 注意点・未決事項

- **乱数**: 学習の結果そのものは比較しない。shape，値の範囲，対称性，シード固定での再現性などの性質をテストする。
- **GPU**: テストはすべて CPU で動くようにする（`device` を fixture で `cpu` に固定）。
- **スレッド**: `Executor` を使う処理はテストでは `max_workers=1` にして順序を固定する。
- **ファイル書き込み**: `ApexBuffer` などファイルに保存するクラスは，pytest の `tmp_path` に書き出すようにする。保存先をコンストラクタの外から渡せない場合は，最小限の変更を入れる。
- **決定（Phase 2）**: `config.yaml` の読み込み（[config/config.py](../config/config.py)）は watchdog でファイルを監視するので，テストでは本物の `Config` を使わず，スタブだけで済ませる。
- **決定（Phase 2）**: MPC は目的関数の設定（`waiting_vehicles` の `definition` が 4・5 かどうか）で `MpcController` と `NewMpcController`（[new_mpc_controllers.py](../objects/new_mpc_controllers.py)）を使い分けている。特性テストは実験で使っている `NewMpcController` だけに書いた。`MpcController` を変更するときは，先に同じ形の特性テストを足す。
