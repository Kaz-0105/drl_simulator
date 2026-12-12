# 制御手法ごとの対応範囲（n 差路・道路 type・交差点間の接続）

各制御手法が，どの道路数（三差路・十字路・五差路），どの道路 type，交差点どうしがつながった道路網に対応しているかをまとめる。あわせて，各レイアウトで今どの手法が動くかを示す。

- 作成日: 2026-12-12
- 対象: `develop`（6c9540718）時点のコード
- 調べ方: コードと設定を読み，`layout/*/*/vissim/network.inpx` の connector を数えただけで，Vissim では動かしていない。「動く」と書いた組み合わせも，回して確かめたものではない。
- 関連: [drl-3-5-road-support.md](drl-3-5-road-support.md)（DRL を三差路・五差路で動かすために直す箇所）

## 対象範囲と進捗

対象は `legacy/` を除く18レイアウトと，`drl`・`mpc`・`scoot`・`max_pressure` の4手法（計72組み合わせ）。`scoot_legacy` と旧形式レイアウトは対象外。

- `1-4-1` に DRL 学習・評価で読み込む `epsilons.csv` を追加。
- Vissim で100秒の短時間起動確認を開始。確認済み・未確認の組み合わせと見つかった問題は[作業進捗](control-method-support-progress.md)に記録。

以下の表と説明は着手前のコード調査を記録したもの。対象外となった `legacy/` と `scoot_legacy` の記述を含む。

## まとめ

- 今すべての手法を同じ条件で比べられるのは，`9-4-1`（交差点どうしはつながっていない）と `9-4-1-c-*`（3×3 の格子でつながっている）の十字路だけ。
- 三差路（`9-3-1`）と五差路（`9-5-1`）は，`roads.csv` に `type` 列がないため，どの手法でも起動時に止まるはず。
- 交差点どうしがつながっているのは `9-4-1-c-*` だけ。SCOOT の Offset・Cycle の最適化と，Max-Pressure の下流の車両数が実際に効くのはこのレイアウトだけになる。

## 1. どの手法にも関係する問題: `roads.csv` に `type` 列がないレイアウト

[objects/roads.py](../objects/roads.py) の `Road._initProps` が `road_row['type']` を必ず読むので，列がないと `KeyError` で止まる。

| `type` 列 | レイアウト |
| --- | --- |
| あり | `1-4-1`, `7-4-1`, `7-4-1-sb`, `7-4-1-nb`, `9-4-1`, `9-4-1-c-*`（`-sb` も含む）, `9-4-2` |
| **なし** | `1-4-2`, `4-4-1`, `4-4-2`, `16-4-1`, `16-4-2`, `20-4-1`, `20-4-2`, `9-3-1`, `9-5-1` |

三差路・五差路のレイアウトは `9-3-1` と `9-5-1` しかないので，今はどの手法でも三差路・五差路を動かせない。[drl-3-5-road-support.md](drl-3-5-road-support.md) の作業を進める前に，この列を足す必要がある。

## 2. 手法ごとの対応

| 手法 | 三差路 | 十字路 | 五差路 | 道路 type | 交差点間の接続 |
| --- | --- | --- | --- | --- | --- |
| `drl` | ✕ | ○ | ✕ | 問わない | 使わない（交差点ごとに独立） |
| `mpc` | ○ | ○ | ○ | 問わない（右左折の分岐は 1 車線まで） | 使わない（交差点ごとに独立） |
| `scoot` | △（type 1 のみ） | ○（type 1・2・3） | ✕ | 下を参照 | どちらでも動く。つながっていれば Offset 最適化も行う |
| `scoot_legacy` | ✕ | type 1 のみ | ✕ | 1 のみ | 使わない |
| `max_pressure` | ○ | ○ | ✕（設定がない） | 問わない | どちらでも動く。網の外へ出る道路は下流の車両数を 0 とする |

（○: 動くはず，△: 条件つき，✕: 止まる）

### drl

- 十字路以外では，[objects/master_agents.py](../objects/master_agents.py) の対称フェーズの読み込み（`if self.num_roads == 4:` の `else` 節）で `NotImplementedError` になる。`data_augmentation.flg: false` でもここは通る。
- データ拡張の種類の判定と実行（[objects/local_agents.py](../objects/local_agents.py) の `_connectObjects` と `_runDataAugmentation`）も十字路専用。
- 直す箇所は [drl-3-5-road-support.md](drl-3-5-road-support.md) にまとめてある。

### mpc

- [objects/new_mpc_controllers.py](../objects/new_mpc_controllers.py) は道路数を `self.num_roads` で扱っていて，`mpc.phases` に三差路（4）・十字路（4/8/17）・五差路（10）の設定がある。
- 制約は，右左折の分岐リンクが 2 車線以上だと `NotImplementedError` になること（`Not supported multiple lanes in branch link.`）。
- 交差点ごとに独立して最適化するので，交差点間の接続は使わない。

### scoot

- `config.yaml` の `scoot.stages` と `scoot.initial.stage_steps` に三差路と十字路の分しかない。五差路では `KeyError` になる。
- 飽和交通流率の車線のまとめ方（`scoot.saturation_flow.lane_groups`）は，三差路が type 1 だけ，十字路が type 1・2・3。設定のない type だと `NotImplementedError` になる。
- どの流入道路にも，`input` の感知器（data collection point）が必要。
- 交差点間の接続（[objects/scoot_controllers.py](../objects/scoot_controllers.py)）:
  - 流入道路の `upstream_road` から上流の交差点を求め，つながった交差点をまとめて地域にする。地域の中は同じサイクル長で動き，Cycle 最適化も地域ごとに行う。
  - ほかとつながっていない交差点は 1 つで 1 つの地域になり，Offset 最適化はしない。
  - つながった交差点は初期のサイクル長（`initial.stage_steps` の合計）がそろっていないと `ValueError` になる。三差路と十字路が混ざった道路網では，合計を同じにしておく。

### scoot_legacy

- [objects/scoot_legacy_controllers.py](../objects/scoot_legacy_controllers.py) はフェーズの並び（`PHASE_ORDER_LIST = [1, 3, 2, 4]`）と，直進・右折のフェーズの分け方が十字路に固定されている。
- 右折分岐のある道路（type 1）しか扱えず，それ以外は `NotImplementedError` になる。そのため `9-4-2`（type 2）と `7-4-1-nb`（type 3）でも止まる。

### max_pressure

- 計算（[objects/max_pressure.py](../objects/max_pressure.py)）は道路数を引数で受け取り，どの道路数でも動く書き方になっている。
- ただし `config.yaml` の `max_pressure.phases` に `5-road` がないので，五差路では `KeyError` になる。
- 下流の車両数は流出道路の `downstream_road` から数える。網の外へ出る道路（`downstream_road` が `None`）は 0 とみなすので，交差点どうしがつながっていないレイアウトでは，流入側の車両数だけでフェーズを選ぶことになる。

## 3. レイアウトごとの交差点間の接続

`network.inpx` の connector のうち，ある交差点の流出道路から別の交差点の流入道路へつながるものを数えた（コードでは [objects/links.py](../objects/links.py) の `Links._connectObjects` が同じ connector を見て `connect_roads` を呼ぶ）。

| レイアウト | 交差点数 | 交差点間の接続 |
| --- | --- | --- |
| `9-4-1-c-1` 〜 `9-4-1-c-7`（`-sb` も含む） | 9 | **あり**（3×3 の格子。向きを区別して 24 本） |
| `1-4-1`, `1-4-2` | 1 | なし |
| `4-4-1`, `4-4-2` | 4 | なし（全交差点が孤立） |
| `7-4-1`, `7-4-1-sb`, `7-4-1-nb` | 7 | なし（全交差点が孤立） |
| `9-3-1`, `9-4-1`, `9-4-2`, `9-5-1` | 9 | なし（全交差点が孤立） |
| `16-4-1`, `16-4-2` | 16 | なし（全交差点が孤立） |
| `20-4-1`, `20-4-2` | 20 | なし（全交差点が孤立） |

## 4. レイアウト × 手法

| レイアウト | `drl` | `mpc` | `scoot` | `scoot_legacy` | `max_pressure` |
| --- | --- | --- | --- | --- | --- |
| `1-4-1`, `7-4-1`, `7-4-1-sb`, `9-4-1`, `9-4-1-c-*` | ○ | ○ | ○ | ○ | ○ |
| `9-4-2`（type 2） | ○ | ○ | ○ | ✕ | ○ |
| `7-4-1-nb`（type 3） | ○ | ○ | ○ | ✕ | ○ |
| `9-3-1`（三差路） | ✕ | ✕（`type` 列） | ✕（`type` 列） | ✕ | ✕（`type` 列） |
| `9-5-1`（五差路） | ✕ | ✕（`type` 列） | ✕ | ✕ | ✕ |
| `1-4-2`, `4-4-*`, `16-4-*`, `20-4-*` | ✕（`type` 列） | ✕（`type` 列） | ✕（`type` 列） | ✕（`type` 列） | ✕（`type` 列） |

`roads.csv` に `type` 列を足したあとに残るもの:

- 三差路（`9-3-1`）: `drl` と `scoot_legacy` が止まる。`scoot` は道路がすべて type 1 なら動く。
- 五差路（`9-5-1`）: 動くのは `mpc` だけ。`drl`・`scoot`・`scoot_legacy`・`max_pressure` は止まる。

## 5. 対応を広げるときの作業

| 作業 | 対象 | 大きさ |
| --- | --- | --- |
| `roads.csv` に `type` 列を足す | `type` 列のないレイアウトすべて | 小（道路の車線構成を見て値を決める） |
| `max_pressure.phases` に `5-road` を足す | `config.yaml` | 小（使うフェーズ数を決める） |
| `scoot` に五差路のステージ・初期の長さ・`lane_groups` を足す | `config.yaml` | 中（全信号グループが青になるステージの組を選ぶ） |
| `scoot` の三差路に type 2・3 の `lane_groups` を足す | `config.yaml` | 小 |
| `drl` を三差路・五差路に対応させる | [drl-3-5-road-support.md](drl-3-5-road-support.md) | 中 |
| 交差点どうしがつながった三差路・五差路・type 2 のレイアウトを作る | `layout/`（Vissim で編集） | 大 |
| `mpc` で 2 車線以上の分岐リンクに対応する | [objects/new_mpc_controllers.py](../objects/new_mpc_controllers.py) | 中 |
