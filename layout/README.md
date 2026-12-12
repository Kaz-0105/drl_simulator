# layout（道路網）

シミュレーションに使う道路網（レイアウト）を置くディレクトリ。1 つのレイアウトが 1 つのディレクトリで，Vissim のネットワークと，それをコードから扱うための CSV からなる。

## 使い方

`config/config.yaml` の `simulator.layout_name` にレイアウトの**ディレクトリ名だけ**を書く（グループのディレクトリは書かない）。

```yaml
simulator:
  layout_name: 9-4-1-c-3-sb   # layout/9-intersections/9-4-1-c-3-sb/ が使われる
  inflow_name: balanced_800   # その中の link_input_tags/balanced_800.csv が使われる
```

コードは `layout/` 以下から，名前が `layout_name` で `roads.csv` を持つディレクトリを探す（[libs/layout.py](../libs/layout.py)）。そのため，レイアウトの名前は `layout/` 全体で重ならないようにする。結果の保存先（`data/performance_metrics/<layout_name>/`）もディレクトリ名だけで決まるので，グループを変えても過去の結果はそのまま使える。

## ディレクトリ構成

```
layout/
├── README.md               このファイル
├── 1-intersection/         交差点 1 つ
│   └── 1-4-1/
├── 7-intersections/        交差点 7 つ（交差点ごとに右左折率が違う）
│   ├── 7-4-1/
│   ├── 7-4-1-sb/
│   └── 7-4-1-nb/
├── 9-intersections/        交差点 9 つ（全交差点で同じ右左折率。右左折率 7 通り × 分岐 2 通り）
│   ├── 9-4-1-c-1/
│   ├── 9-4-1-c-1-sb/
│   └── …
└── legacy/                 旧形式。今のコードでは読めない（下の「旧形式のレイアウト」）
    ├── 1-4-2/
    └── …
```

1 つのレイアウトの中身:

```
9-4-1-c-3-sb/
├── vissim/                           Vissim のファイル（Vissim で編集し，手で書き換えない）
│   ├── network.inpx                  ネットワーク（道路・信号・車両の発生など）
│   ├── network.layx                  Vissim の画面レイアウト
│   ├── network.sig                   信号制御器の設定（network.inpx から参照される）
│   └── network.inp0                  Vissim が作るバックアップ
├── roads.csv                         道路（id, max_speed [km/h], type）
├── road_link_tags.csv                道路と Vissim のリンクの対応（type: main = 分岐前 / right = 右折分岐）
├── intersections.csv                 交差点（id, num_roads = 交差点につながる道路の数）
├── intersection_road_tags.csv        交差点と道路の対応（type: input / output，order_id: 交差点内での道路の順番）
├── intersection_turn_ratio_tags.csv  交差点の流入道路ごとの右左折率テンプレート ID
├── link_input_tags/                  流入パターン。1 ファイル = 1 パターン（ファイル名が inflow_name）
│   ├── balanced_800.csv              流入リンクごとの交通量（link_id, input_volume [veh/h]）
│   └── …
└── epsilons.csv                      DRL の交差点ごとの探索率 ε（DRL のときだけ必要。1 行目が交差点 1）
```

Vissim を動かすと，`vissim/` に `network_001.err` や `network.results/` が出力される。これらは git 管理外で，[misc/clean/utils.py](../misc/clean/utils.py) で消せる。

交差点の形ごとの現示は [config/meta/phases/](../config/meta/phases/)，右左折率のテンプレートは [config/meta/turn_ratio/](../config/meta/turn_ratio/) にあり，全レイアウトで共通。

## 命名規則

```
<交差点数>-<1 交差点あたりの道路数>-<道路 type>[-c-<右左折率 ID>][-sb | -nb]
```

| 部分 | 意味 |
| --- | --- |
| 交差点数 | 道路網に含まれる交差点の数 |
| 道路数 | 3: 三差路，4: 十字路，5: 五差路 |
| 道路 type | `roads.csv` の `type`（下の表） |
| `c-<ID>` | 全交差点で使う右左折率テンプレートの ID（下の表） |
| `-sb` | short branch。右折分岐を短くした版（分岐長 30 m。通常は 50 m） |
| `-nb` | no branch。右折分岐がない版 |

道路 type（車線の構成と進路の割り当て。SCOOT は十字路のみに対応）:

| type | 分岐前 | 分岐後 | 進路 |
| --- | --- | --- | --- |
| 1 | 1 車線 | 2 車線 | 左車線: 左折・直進，右車線: 右折 |
| 2 | 2 車線 | 3 車線 | 左車線: 左折・直進，中央車線: 直進，右車線: 右折 |
| 3 | 分岐なし | - | - |

十字路の右左折率テンプレート（[turn_ratio_4.csv](../config/meta/turn_ratio/turn_ratio_4.csv)。左折 : 直進 : 右折）:

| ID | 比 | 意味 |
| --- | --- | --- |
| 1 | 1 : 1 : 1 | 均等 |
| 2 | 3 : 1 : 1 | 左折が多い |
| 3 | 1 : 3 : 1 | 直進が多い |
| 4 | 1 : 1 : 3 | 右折が多い |
| 5 | 1 : 3 : 3 | 左折が少ない |
| 6 | 3 : 1 : 3 | 直進が少ない |
| 7 | 3 : 3 : 1 | 右折が少ない |

## レイアウト一覧

使えるレイアウト。すべて十字路で，制限速度は 60 km/h。

| レイアウト | 交差点 | 道路 | 道路 type | 右折分岐 | 右左折率 | 流入パターン | mpc / scoot / max_pressure | drl |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [1-4-1](1-intersection/1-4-1/) | 1 | 8 | 1 | あり | 2（左折が多い） | A | ○ | ×（`epsilons.csv` なし） |
| [7-4-1](7-intersections/7-4-1/) | 7 | 56 | 1 | あり | 交差点 i にテンプレート i（1〜7） | A, B, `unbalanced` | ○ | ○ |
| [7-4-1-sb](7-intersections/7-4-1-sb/) | 7 | 56 | 1 | 短い（30 m） | 同上 | A, B, `unbalanced` | ○ | ○ |
| [7-4-1-nb](7-intersections/7-4-1-nb/) | 7 | 56 | 3 | なし | 同上 | `balanced_400`, A, B, `unbalanced` | ○ | ○ |
| [9-4-1-c-&lt;ID&gt;](9-intersections/)（ID = 1〜7） | 9 | 72 | 1 | あり | 全交差点で ID | A, B, C | ○ | ○ |
| [9-4-1-c-&lt;ID&gt;-sb](9-intersections/)（ID = 1〜7） | 9 | 72 | 1 | 短い（30 m） | 全交差点で ID | A, B, C | ○ | ○ |

流入パターン（`link_input_tags/` のファイル。値は流入リンク 1 本あたりの交通量 [veh/h]。7 交差点は流入リンク 28 本，9 交差点は 12 本）:

| 記号 | パターン | 内容 |
| --- | --- | --- |
| A | `balanced_500`, `balanced_600`, `balanced_700`, `balanced_800` | 全流入リンクが同じ交通量（数字が交通量） |
| B | `main-minor` | 900 と 500 のリンクが半々 |
| C | `unbalanced_1`〜`unbalanced_5` | リンクごとに 500〜900 の偏りがあり，パターンごとに偏り方が違う（9 交差点のみ） |
| - | `unbalanced`（7 交差点のみ） | 900 と 500 のリンクが半々で，`main-minor` とはどのリンクを 900 にするかが違う |
| - | `balanced_400` | 全流入リンクが 400（`7-4-1-nb` のみ） |

## 旧形式のレイアウト（`legacy/`）

以前の形式のまま残しているもの。流入交通量が `link_input_tags.csv` の 1 ファイルだけで，`link_input_tags/` ディレクトリがないため，`layout_name` に指定すると `FileNotFoundError` になる。多くは `roads.csv` に `type` 列もない。使うときは，`link_input_tags/<流入名>.csv` を作り，足りない列を補ってから，`legacy/` の外のグループへ移す。

| レイアウト | 交差点 | 道路数 | 右左折率テンプレート | `roads.csv` の `type` |
| --- | --- | --- | --- | --- |
| [1-4-2](legacy/1-4-2/) | 1 | 4（十字路） | 1 | なし |
| [4-4-1](legacy/4-4-1/), [4-4-2](legacy/4-4-2/) | 4 | 4 | 1〜4 | なし |
| [9-3-1](legacy/9-3-1/) | 9 | 3（三差路） | 1〜3 | なし |
| [9-4-1](legacy/9-4-1/) | 9 | 4 | 1〜7 | あり |
| [9-4-2](legacy/9-4-2/) | 9 | 4 | 1〜3, 5〜7, 11 | あり |
| [9-5-1](legacy/9-5-1/) | 9 | 5（五差路） | [turn_ratio_5.csv](../config/meta/turn_ratio/turn_ratio_5.csv) の 1〜3, 6, 7, 9, 10, 14, 15 | なし |
| [16-4-1](legacy/16-4-1/), [16-4-2](legacy/16-4-2/) | 16 | 4 | 1 | なし |
| [20-4-1](legacy/20-4-1/) | 20 | 4 | 1 | なし |
| [20-4-2](legacy/20-4-2/) | 20 | 4 | 3 | なし |

`9-5-1` の `network.inpx` は，`network.sig` のほかに存在しない `5_fork_network1.sig` も参照している。

## レイアウトを追加するとき

1. 交差点数のグループ（`<交差点数>-intersections/`。なければ作る）の下に，命名規則に沿った名前のディレクトリを作る。名前は `layout/` 全体で重ならないようにする。
2. Vissim のファイルを `vissim/` に，CSV をその上に置く（上の「1 つのレイアウトの中身」）。
3. このファイルの「レイアウト一覧」に行を足す。
