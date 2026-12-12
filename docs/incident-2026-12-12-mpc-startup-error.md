# 障害報告: MPC が起動時に AttributeError で止まる

作成日: 2026-12-12
状態: **未修正**（原因は特定済み）

## 概要

`simulator.control_method: mpc` で `uv run main.py` を実行すると，MPC 制御器の初期化中に `AttributeError` が出て，シミュレーションが始まらない。

原因は，2026-04-13 のコミット `12c5067a1`（109-update modification）で `SignalController` の属性名とメソッド名を変えたときに，MPC 側の呼び出しを直していなかったことである。パッケージ更新（numpy 2・pandas 3）の動作確認中に見つかったが，パッケージ更新とは関係ない。

## 発生状況

| 項目 | 内容 |
| --- | --- |
| 発見日 | 2026-12-12 |
| 発見したきっかけ | パッケージ更新計画（[package-update-plan.md](package-update-plan.md)）Step 5 の動作確認 D（MPC） |
| ブランチ | `update-numpy-pandas`（`update-packages` から分岐） |
| 設定 | `control_method: mpc`，`layout_name: 7-4-1`，`inflow_name: balanced_800` |
| 影響を受ける制御手法 | `mpc` のみ（`drl` は同じ環境で動作を確認済み） |

## エラー内容

```
  File "objects\new_mpc_controllers.py", line 55, in _initProps
    self.phases = {phase_id: phase_list for phase_id, phase_list in self.signal_controller.get('phases').items() if phase_id <= self.num_phases}
                                                                    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "libs\common.py", line 6, in get
    raise AttributeError(f"Not found property '{property_name}' in {self.__class__.__name__}.")
AttributeError: Not found property 'phases' in SignalController.
```

呼び出しの流れ: `Vissim.run()` → `Network.activate()` → `MpcControllers.__init__()` → `NewMpcController._initProps()`

## 原因

コミット `12c5067a1` で，[objects/signal_controllers.py](../objects/signal_controllers.py) の `SignalController` に次の変更が入った。

| 変更前 | 変更後 |
| --- | --- |
| 属性 `phases` | `phase_map` |
| メソッド `setNextPhases()` | `setPhases()` |

DRL と SCOOT の呼び出しは新しい名前に直されたが，MPC の 2 ファイルは古い名前のまま残っている。

| ファイル | 行 | 古い呼び出し |
| --- | --- | --- |
| [objects/new_mpc_controllers.py](../objects/new_mpc_controllers.py) | 55 | `get('phases')` |
| [objects/new_mpc_controllers.py](../objects/new_mpc_controllers.py) | 2532, 2554 | `setNextPhases(...)` |
| [objects/mpc_controllers.py](../objects/mpc_controllers.py) | 118 | `get('phases')` |
| [objects/mpc_controllers.py](../objects/mpc_controllers.py) | 2666, 2688 | `setNextPhases(...)` |

今回のエラーは `get('phases')` で出ている。ここを直しても，次は `setNextPhases(...)` で止まる。

`origin/develop` と `origin/main` も同じ状態である。このため，2026-04-13 以降は MPC で一度も実行できていなかったと考えられる（推定）。

## 対応（予定）

1. `develop` から作業ブランチ（例: `fix-mpc-signal-controller-api`）を worktree で作る。
2. 上の 4 か所を新しい名前に直す。
   - `get('phases')` → `get('phase_map')`
   - `setNextPhases(...)` → `setPhases(...)`
3. `control_method: mpc` で実行し，最後まで動くことを確認する。`12c5067a1` ではほかの名前も変わっているので，別のエラーが出ないかも確認する。
4. `fix: ...` でコミットし，`develop` にマージする。
5. `update-packages` にも取り込み，パッケージ更新の動作確認 D（MPC）をやり直す。

## 再発防止

- 属性名やメソッド名を変えるときは，古い名前をリポジトリ全体で検索し，呼び出しがすべて直っていることを確認する（例: `grep -rn "get('phases')" objects libs`）。
- 構造を変えたあとは，`drl` だけでなく `mpc` と `scoot` も短い時間で実行し，起動できることを確認する。
