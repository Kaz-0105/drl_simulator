# 進捗一覧

`docs/todo/` の計画・作業メモと，[design/](../design/) の設計方針の進み具合を，大分類ごとにまとめる。細かい作業項目と経緯は各文書に書き，ここには状態と次にやることだけを書く。

- 更新日: 2026-12-20（SUMO バックエンドの設計方針と B-4 の進捗を反映）
- 更新の仕方: 各文書の「状態」や進め方の表を変えたら，ここも合わせて直す。

✅: 済，🔶: 途中，⬜: 未着手，📄: 記録・調査（作業はない）

## 全体

| 大分類 | 状態 | 次にやること | 止まっている理由 |
| --- | --- | --- | --- |
| [1. 分析・図](#1-分析図) | 🔶 | 旧スクリプトの図と新しいレポートの図を見比べる（段階 3 の残り） | 実データ（`data/performance_metrics`，`data/drl`）が必要 |
| [2. 実験](#2-実験) | ⬜ | SCOOT の取り直しの「確認すること」1〜3 | — |
| [3. コードの整理・テスト](#3-コードの整理テスト) | 🔶 | B-1・B-4 の残り（制御器の作成の整理）と B-3・B-5・B-6 | — |
| [4. 対応範囲の拡張](#4-対応範囲の拡張) | ⬜ | 三差路・五差路のレイアウトを今の形式に直す | — |
| [5. データの追加・別のシミュレーター](#5-データの追加別のシミュレーター) | 🔶 | SUMO バックエンドの設計方針の合意（M0） | 決定事項 D1〜D10 をユーザーが確認する |

## ユーザーの回答待ち

| 内容 | 文書 |
| --- | --- |
| 作り直す図 `green_rate_comparison`・`training_record`・`weight_comparison` の中身 | [analysis-plan.md](analysis-plan.md)「決めること」5 |
| 棒グラフの古い版の SCOOT の図を残すか | [analysis-plan.md](analysis-plan.md)「決めること」8 |
| 旧レイアウト名 `9-4-1-c-sh`・`9-4-1-c-uni` を `9-4-1-c-3`・`9-4-1-c-1` に読み替えてよいか | [analysis-plan.md](analysis-plan.md)「段階 3 の引き継ぎ」2 |
| SUMO バックエンドの決定事項 D1〜D10 の確認（M0） | [design/sumo-backend.md](../design/sumo-backend.md)「3.2 決めたこと」 |
| 学習済みモデル `data/drl/simulator_1/config_3` をこの PC に持ってくるか（drl のスモークテストに必要） | [refactoring-plan.md](refactoring-plan.md)「照合」 |

## 1. 分析・図

`misc/analysis/` の図を新しい仕組み `analysis/` で作れるようにする。

| 文書 | 状態 | 進み具合 | 次にやること |
| --- | --- | --- | --- |
| [analysis-plan.md](analysis-plan.md) | 🔶 | 段階 1・2 は済。段階 3 は図・表とレポートを作って `develop` に入れた。段階 5（足りない図）は B・D・A・E の一部を作った | 段階 3 の旧スクリプトとの見比べ → 段階 4（旧スクリプトを消す）→ 段階 5 の残り → 段階 6（skill を作る） |

段階ごとの状態:

| 段階 | 内容 | 状態 |
| --- | --- | --- |
| 0 | 計画を決める | 🔶（「決めること」5・8 が未決） |
| 1 | 一覧・集計の土台 | ✅ |
| 2 | レポートとコマンド，A の図 | ✅ |
| 3 | C・E・F・G の図を移す | 🔶（見比べが残り） |
| 4 | 旧スクリプトを消す | ⬜ |
| 5 | 足りない図を作る | 🔶 |
| 6 | skill を作り，`experiment-runner` を書き換える | ⬜ |

- 段階 3 で見つけた怪しい挙動は，まだすべて直していない（コードに `TODO` を残してある）。

## 2. 実験

| 文書 | 状態 | 進み具合 | 次にやること |
| --- | --- | --- | --- |
| [scoot-rerun-plan.md](scoot-rerun-plan.md) | ⬜ | 起票したまま。今の `scoot/` の結果はすべて前の実装のもの | 確認すること 1〜3 → パラメータを決める → 結果を移すスクリプトを書く → 96 件を回す → 図を作り直す |
| [drl-training-record.md](drl-training-record.md)，[drl-training/](drl-training/) | 📄 | 評価に使っている DRL モデル（`config_4`・`config_5`）の学習条件の記録 | — |

## 3. コードの整理・テスト

| 文書 | 状態 | 進み具合 | 次にやること |
| --- | --- | --- | --- |
| [refactoring-plan.md](refactoring-plan.md) | 🔶 | A-1（Vissim の再利用），A-2（初期化時の一括取得），C（COM の境界にポートを置く）は済。B-4 は重複していた `control_method` の分岐を `objects/control_methods.py` の表にまとめた | B-1・B-4 の残り（制御器の作成と `drl` だけの処理の分岐）。B-3（依存の整理），B-5（`Container`・`Executor` の安全性），B-6（watchdog の統合）は未着手。B-4 の変更は Vissim のスモークテストで確かめていない |
| [testing-plan.md](testing-plan.md) | 🔶 | Phase 0〜3 は済。`FakeAdapter` を作り，偽の `Net` のテストもこれを通す。スモークテストも作った | 1 エピソード分の車両データを `FakeAdapter` で再生し，制御器の 1 ステップを Vissim なしで動かすテスト |
| [config-structure-plan.md](config-structure-plan.md) | 🔶 | `config.yaml` を新しい階層に移した（4d2f6631a）。旧形式も読める | 利用箇所と資料を新しい階層に合わせ，移行を確かめる |
| [error-codes.md](error-codes.md) | 📄 | エラーコードの一覧 | — |

- 特性テストで見つかった今の挙動（speedy_vehicles 報酬，回転後の state の形，space 報酬）は，直すかどうか決めていない（[testing-plan.md](testing-plan.md)）。

## 4. 対応範囲の拡張

| 文書 | 状態 | 進み具合 | 次にやること |
| --- | --- | --- | --- |
| [control-method-support.md](control-method-support.md) | 📄 | 手法 × レイアウトの対応の調査。全手法で比べられるのは十字路の `9-4-1`・`9-4-1-c-*` だけ | — |
| [drl-3-5-road-support.md](drl-3-5-road-support.md) | ⬜ | 三差路・五差路で DRL を動かすために直す箇所を調べた | 「決めておくこと」（五差路の行動数など）を決め，「進め方の案」1 から進める。先に `layout/legacy/` の 9-3-1・9-5-1 を今の形式に直す必要がある |

## 5. データの追加・別のシミュレーター

| 文書 | 状態 | 進み具合 | 次にやること |
| --- | --- | --- | --- |
| [vissim-additional-data-plan.md](vissim-additional-data-plan.md) | ⬜ | Vissim から追加で取れるデータの候補と優先度を整理した | 優先度「高」（信号状態の変更時刻，車両ごとの旅行時間）から取り込むかを決める |
| [open-source-traffic-simulators.md](open-source-traffic-simulators.md) | 📄 | 研究室の外で実験するなら SUMO + TraCI を推奨。`1-4-1` を SUMO で動かせた | — （続きは下の設計方針で進める） |
| [design/sumo-backend.md](../design/sumo-backend.md) | 🔶 | SUMO を第 2 のバックエンドに加える設計方針。マイルストーン M0〜M7 を決め，M0（設計方針の合意）を進めている。未決事項 Q1〜Q6 は M2〜M6 で決める | M0 の合意 → M1（ポートの操作を意味で呼ぶ形に整理する。Vissim だけで，挙動は変えない）と M2（変換ツールと対応表） |
