# 三差路・五差路で DRL を動かすために必要なこと

DRL（`control_method: drl`）は今のところ十字路（道路数 4）でしか動かない。三差路（3）と五差路（5）で動かすために，足りないものと直す箇所をまとめる。

- 作成日: 2026-12-12
- 対象: `develop`（4689e9889）時点のコード
- 調べ方: コードを読んだだけで，三差路・五差路のレイアウトで DRL を実際には回していない。「動くはず」と書いた部分も，最後に Vissim で確かめる必要がある。

## 現状

| 項目 | 三差路 | 十字路 | 五差路 |
| --- | --- | --- | --- |
| フェーズ定義 `phases_<N>.csv` | あり（4 フェーズ） | あり（17） | あり（76） |
| `phases_<N>.csv` の `active_flg` 列 | あり | あり | あり |
| 対称フェーズ定義 `symmetry_phases_<N>.csv` | **なし** | あり | **なし** |
| 道路網 `layout/` | `9-3-1` | 多数 | `9-5-1` |
| DRL | **起動時に止まる** | 動く | **起動時に止まる** |

フェーズは [libs/phase_generator.py](../libs/phase_generator.py) で作れる（すべての流出路を使い，青の経路同士が交差しない組。合流も交差に数える）。

## 必ず直すところ

### 1. `MasterAgent` が十字路以外で止まる

[objects/master_agents.py](../objects/master_agents.py) の `_initProps` で `symmetry_phase_map` を作るところ（`if self.num_roads == 4:` の `else` 節）が，道路数が 4 以外なら `NotImplementedError` を出す。

- `data_augmentation.flg` が `false` でもこの処理は通るので，**データ拡張を切っても止まる**。
- 必要な作業:
  - `symmetry_phases_3.csv` と `symmetry_phases_5.csv` を用意する（下の「対称フェーズの作り方」）。
  - `symmetry_phases_df_map[self.num_roads]` を読む処理を道路数によらない形にする（中身は今の十字路の処理のままでよい）。CSV がない道路数では空の辞書にしておけば，データ拡張を切ったときに動く。

### 2. データ拡張の種類を決める処理が十字路専用

[objects/local_agents.py](../objects/local_agents.py) の `_connectObjects` で `data_augmentation_type` を決めるところ（`if self.num_roads == 4:`）が，道路数が 4 以外なら止まる（`data_augmentation.flg: true` のとき。`config.yaml` の既定値は `true`）。

今の十字路の判定:

| `data_augmentation_type` | 条件 | 使う回転 |
| --- | --- | --- |
| 1 | 全道路の車線数が同じ | 道路 1・2・3 本分 |
| 2 | 道路 1 と 3，道路 2 と 4 の車線数が同じ | 道路 2 本分（180 度） |
| 0 | それ以外 | なし |

道路数によらない形に直すなら，「道路 k 本分回しても，どの道路も回した先の道路と車線数が同じ」になる k を集めればよい。

```python
symmetry_types = [k for k in range(1, num_roads)
                  if all(num_lanes_map[r] == num_lanes_map[(r - 1 + k) % num_roads + 1]
                         for r in range(1, num_roads + 1))]
```

- 十字路ではこれで今の type 1・2・0 と同じ結果になる。
- 三差路・五差路（道路数が素数）では，全道路の車線数が同じなら「すべての回転」，そうでなければ「なし」になる。

### 3. データ拡張の実行が十字路専用

同じファイルの `_runDataAugmentation`（`if self.num_roads == 4:` の `else` 節）も，道路数が 4 以外なら止まる。2 で求めた `symmetry_types` を使う形にすれば，中のループ（`_rotateState` と `symmetry_phase_map` で状態と行動を回す処理）はそのまま使える。`_rotateState` はもともと `self.num_roads` で書かれている。

## 対称フェーズの作り方

`symmetry_phases_4.csv` は，「各フェーズを道路 k 本分回したときにどのフェーズになるか」の表になっている（`type` が k）。信号グループ ID は (道路の order − 1) × (道路数 − 1) + 進路 ID なので，道路 k 本分回すと次のようになる。

```
回した後の ID = (ID - 1 + k * (道路数 - 1)) mod (道路数 * (道路数 - 1)) + 1
```

この式で既存の `symmetry_phases_4.csv`（51 行）を作り直すと完全に一致することを確かめた。三差路は 4 フェーズ × 2 回転 = 8 行，五差路は 76 × 4 = 304 行になる。フェーズの条件は回しても変わらないので，回した先のフェーズは必ず存在する。

`libs/phase_generator.py` にこの計算と CSV の書き出しを足し，`symmetry_phases_4.csv` と一致するかのテストを付けるとよい。

## 道路数によらず書かれていて，動くはずのところ

コードを読んだ限りでは，次の部分は道路数を引数や `self.num_roads` で受け取っていて，三差路・五差路でもそのまま動くはずである。実際に回して確かめる。

| 部分 | ファイル | 確認したこと |
| --- | --- | --- |
| 状態量の次元 | [config/config.py](../config/config.py) `num_features_map` | 道路数 3・4・5 の分をすべて計算している。交差点の特徴量はフェーズ数（`len(phases_<N>.csv)`） |
| Q ネットワーク | [objects/neural_networks/apex/proto_q_net.py](../objects/neural_networks/apex/proto_q_net.py) | 道路数・車線数・フェーズ数を `MasterAgent` から受け取って層を作る。出力（行動）の数はフェーズ数 |
| エージェントの分け方 | [objects/master_agents.py](../objects/master_agents.py) | （道路数, 各道路の車線数）の組ごとに `MasterAgent` を作るので，十字路と五差路が混ざった道路網でも別々に学習する |
| 報酬（`waiting_vehicles`） | [objects/rewards.py](../objects/rewards.py) | 信号グループ ID から道路と進路への変換を道路数で計算している |
| ランダム行動（`num_vehs`） | [objects/local_agents.py](../objects/local_agents.py) | 信号グループの数を `num_roads * (num_roads - 1)` で数えている |
| 右左折率の特徴量 | [objects/local_agents.py](../objects/local_agents.py) | 道路ごとの右左折率をすべて並べる（進路は道路数 − 1 個） |

## 決めておくこと

- **五差路の行動数**: 五差路は 76 フェーズあり，十字路（17）の 4 倍以上ある。探索に時間がかかるなら，`phases_5.csv` の `active_flg` を 0 にして使うフェーズを減らす。どのフェーズを残すかの基準（例: 1 道路だけを全方向青にするフェーズを残すか）は決まっていない。
- **学習済みモデルの使い回し**: ネットワークは（道路数, 車線数）ごとに別なので，十字路で学習したモデルは三差路・五差路には使えない。一から学習する。
- **データ拡張の前提**: 回転によるデータ拡張は「道路の角度や長さが違っても，車線数が同じなら同じ道路とみなせる」という前提に立っている。十字路でも同じ前提だが，`9-5-1` のような五差路は道路の間の角度がそろっていないことが多いので，拡張してよいかを確かめる（拡張あり・なしで学習を比べる）。
- **`phases_3.csv` の `random_prob` 列**: 三差路だけにある列。`random_prob` を読むのは [objects/vissim.py](../objects/vissim.py) の CSV 監視処理だけで，その処理は `phases3.csv`・`phases4.csv`（アンダースコアなし）という名前を見ており，しかも三差路の分は何もしない。なので今は使われていない。残すか消すかを決める。

## 進め方の案

1. `libs/phase_generator.py` に対称フェーズの計算を足し，`symmetry_phases_4.csv` と一致するテストを書く。`symmetry_phases_3.csv` と `symmetry_phases_5.csv` を作る。
2. `data_augmentation_type` の判定を，上の `symmetry_types` を求める関数に切り出す。十字路で今と同じ結果になるテストを先に書く。
3. `MasterAgent._initProps` と `LocalAgent._runDataAugmentation` を，道路数によらない形に直す。
4. `9-3-1` と `9-5-1` で，`simulation_time` を 200 秒ほどにして `drl`（`train`）を回し，止まらないことを確かめる。
5. 本番の長さで学習し，十字路と同じように学習が進むかを見る。
