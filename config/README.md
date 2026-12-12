# config.yaml の設定

[config.yaml](config.yaml) は，シミュレーションの実験条件をすべて決める設定ファイルです。`uv run main.py` を実行すると，最初にこのファイルが読み込まれます（読み込みは [config.py](config.py) の `Config`）。

このページでは，各項目が何を決めていて，コードのどこでどう使われるかを説明します。

## 目次

- [全体の構成](#全体の構成)
- [よく変える項目](#よく変える項目)
- [用語](#用語)
- [experiment / simulation（実験条件と実行設定）](#experiment--simulation実験条件と実行設定)
- [controller.drl（深層強化学習）](#controllerdrl深層強化学習)
- [controller.mpc（モデル予測制御）](#controllermpcモデル予測制御)
- [controller.scoot（文献に沿って再現した SCOOT）](#controllerscoot文献に沿って再現した-scoot)
- [controller.scoot_legacy（旧 SCOOT）](#controllerscoot_legacy旧-scoot)
- [controller.max_pressure（Max-Pressure 制御）](#controllermax_pressuremax-pressure-制御)
- [outputs（保存する結果）](#outputs保存する結果)
- [設定と保存先フォルダの関係](#設定と保存先フォルダの関係)
- [注意: 値を変えても効かない項目](#注意-値を変えても効かない項目)
- [config/ のほかのファイル](#config-のほかのファイル)

## 全体の構成

`config.yaml` は 4 つのトップレベルセクションに分かれています。設定は単一ファイルですが，`controller` の中で方式別設定をまとめています。

| セクション | 内容 | 読まれるとき |
| --- | --- | --- |
| `experiment` | シード・レイアウト・流入パターンなど実験ケースの指定 | 常に |
| `simulation` | シミュレーション時間・刻み・並列数・ランタイム設定 | 常に |
| `controller` | 使用方式（`type`）と方式別パラメータ | 選んだ方式のとき |
| `outputs` | 保存する評価指標・道路単位の出力など | 常に |

`controller.type` で方式を選びます。方式別の設定は `controller.drl`，`controller.mpc`，`controller.scoot`，`controller.scoot_legacy`，`controller.max_pressure` に置きます。選択した方式の設定だけが実行に使われます。

主な設定場所は次のとおりです。

| 変える内容 | 設定キー |
| --- | --- |
| 制御方式 | `controller.type` |
| 道路網・流入・乱数 | `experiment.layout` / `experiment.inflow` / `experiment.seed` |
| 実行時間・時間刻み | `simulation.duration_seconds` / `simulation.time_step_seconds` |
| DRL の学習・評価 | `controller.drl.mode` |
| DRL の学習終了条件 | `controller.drl.stopping.episodes` または `.interval` |
| 保存する評価指標 | `outputs.performance_metrics` |

`config.py` はこの公開スキーマを既存コードが利用する内部形式へ変換します。結果フォルダに保存される比較用スナップショットの形式は従来どおりです。古い `simulator` / `drl` / `save` トップレベルを使った設定ファイルも読み込めますが，新規設定はこのページで示す構造を使ってください。

## よく変える項目

実験ごとに変えることが多いのは次の項目です。

| やりたいこと | 変える項目 |
| --- | --- |
| 制御手法を切り替える | `controller.type` |
| 道路網を切り替える | `experiment.layout` |
| 交通量（流入パターン）を切り替える | `experiment.inflow` |
| 乱数を変えて試行を増やす | `experiment.seed` |
| 動作確認のために短く回す | `simulation.duration_seconds`（200 秒程度にする。テスト用に変えた値はコミットしない） |
| DRL の学習と評価を切り替える | `controller.drl.mode`（`train` / `test`） |
| DRL の学習を続ける | `controller.drl.stopping.episodes` を増やす |

## 用語

| 用語 | 意味 |
| --- | --- |
| ステップ | 制御の時間刻み。1 ステップ = `simulation.time_step_seconds` 秒。多くの設定はステップ数で書きます |
| 信号グループ | 1 つの流入道路の 1 つの進路（左折・直進・右折）に対応する信号。番号は `(道路 ID - 1) × (道路数 - 1) + 進路 ID`。十字路では進路 ID 1: 左折，2: 直進，3: 右折 |
| 現示（フェーズ） | 同時に青にする信号グループの組み合わせ。定義は [meta/phases/](meta/phases/) の CSV |
| ステージ | SCOOT で 1 サイクルを構成する現示の並びの 1 区切り |
| 交差点の形 | 道路数（3: 三差路，4: 十字路，5: 五差路）。設定のキーでは `3-road` / `4-road` / `5-road` と書きます |

## experiment / simulation（実験条件と実行設定）

```yaml
experiment:
  seed: 1
  layout: 7-4-1
  inflow: balanced_800

simulation:
  duration_seconds: 500
  time_step_seconds: 2
  red_steps: 1
  max_workers: 7
  runtime:
    debug_enabled: false
    config_reload_enabled: false
```

| キー | 型・単位 | 説明 |
| --- | --- | --- |
| `controller.type` | `drl` / `mpc` / `scoot` / `scoot_legacy` / `max_pressure` | 使う制御手法。これ以外の値ではエラーになります |
| `experiment.seed` | 整数 | Vissim の乱数シード（車両の発生などが変わる）。`mpc`・`scoot`・`scoot_legacy`・`max_pressure`・DRL の `test` で使います。DRL の `train` ではこの値を使わず，エピソードごとに 101〜10000 からランダムに選びます |
| `experiment.layout` | 文字列 | 道路網（レイアウト）の名前（例: `9-4-1-c-3-sb`）。`layout/` 以下から同じ名前のディレクトリを探すので，グループのディレクトリ（`9-intersections/` など）は書きません。命名規則と一覧は [layout/README.md](../layout/README.md) |
| `experiment.inflow` | 文字列 | 流入パターンの名前。`layout/<グループ>/<layout_name>/link_input_tags/<inflow_name>.csv` に書かれた流入交通量を使います（例: `balanced_800`）。レイアウトごとに用意されているパターンが違います |
| `simulation.duration_seconds` | 秒 | 1 回のシミュレーションの長さ。Vissim には `duration_seconds + 2` 秒を設定します（最初に信号の操作権を取るために進める分の余裕） |
| `simulation.time_step_seconds` | 秒 | 制御の時間刻み。1 ステップごとに Vissim を進め，状態の取得・現示の決定を行います。待ち行列長・遅れ・感知器の集計間隔もこの値になります |
| `simulation.red_steps` | ステップ | 現示を切り替えるときに挟む全赤のステップ数。**今のコードでは信号への反映は 1 ステップに固定されていて，この値は SCOOT の計算と保存先フォルダの判定にだけ使われます**（[注意](#注意-値を変えても効かない項目)を参照） |
| `simulation.max_workers` | 整数 | 交差点ごとの処理（状態の更新・最適化など）を並列に回すスレッド数（`libs/executor.py` の `ThreadPoolExecutor`）。シミュレーションを同時に複数回すわけではありません |
| `simulation.runtime.debug_enabled` | true / false | true にすると，信号の制御を始める前に Vissim を 30 秒だけ進めます（車両がいる状態から確認したいとき用） |
| `simulation.runtime.config_reload_enabled` | true / false | true にすると，実行中に `config.yaml` を監視し，書き換えられたら**次のシミュレーション（エピソード）の開始時**に読み直します。DRL の長い学習を止めずに設定を変えたいとき用です |

### 1 回の実行で回すシミュレーションの数

| 制御手法 | 回数 |
| --- | --- |
| `mpc` / `scoot` / `scoot_legacy` / `max_pressure` | 1 回（`simulation_time` 秒）で終了 |
| `drl`（`test`） | 1 回で終了 |
| `drl`（`train`） | 1 エピソードごとに Vissim を開き直し，`controller.drl.stopping` の条件を満たすまで繰り返す |

## controller.drl（深層強化学習）

交差点の形（道路数と各道路の車線数）ごとに 1 つの Q ネットワーク（マスターエージェント）を持ち，同じ形の交差点のエージェント（ローカルエージェント）がそれを共有して学習します。Ape-X にならい，ローカルエージェントが経験を集め，マスターエージェントが学習します。

### 基本

| キー | 説明 |
| --- | --- |
| `mode` | `train`（学習）/ `test`（学習済みモデルの評価）。`test` は探索率 ε = 0 で 1 回だけ回し，評価指標を `data/performance_metrics` に保存します。`train` は評価指標を保存しません |
| `phases` | `test` のときに選べる現示の数（4 / 8 / 17）。現示 ID が 1〜`phases` のものだけから選びます。**`train` では使われず**，[meta/phases/phases_4.csv](meta/phases/phases_4.csv) で `active_flg` が 1 の現示すべて（今は 17 個）から学習します。同じモデルを 4・8・17 現示で評価できるように，学習データの保存先の判定にも含めていません |
| `decision_duration_steps` | 一度選んだ現示を続けるステップ数。エージェントはこのステップ数ごとに現示を選び直します。報酬で数える通過台数も直近このステップ数分です |

### stopping（学習の終了条件）

| キー | 説明 |
| --- | --- |
| `type` | `episode` または `interval` |
| `episodes` | `type: episode` のとき，**累計の**エピソード数がこの値になったら終了します。同じ設定で実行すると前回の続きから学習するので，続けたいときはこの値を増やします。保存済みのエピソード数がこれを超えていると `ValueError` で止まります |
| `interval` | `type: interval` のとき，累計エピソード数がこの値の倍数になったら終了します（1 回の実行で `interval` エピソードずつ進める） |

### learning（学習）

| キー | 説明 |
| --- | --- |
| `learning_rate` | オプティマイザの学習率 |
| `threshold` | 新しい学習データがこの数だけバッファに貯まるたびに 1 回学習します |
| `batch.number` | 1 回の学習で使うミニバッチの数 |
| `batch.size` | ミニバッチの大きさ |
| `epoch` | 1 回の学習で，取り出したミニバッチ群を何周するか |
| `weight_decay` | 重み減衰（L2 正則化）の係数 |
| `norm_clip` | 勾配クリッピングの上限（勾配のノルムの最大値） |

### algorithm（学習アルゴリズム）

今は `type: apex` だけです。

| キー | 説明 |
| --- | --- |
| `apex.td_steps` | TD 誤差を何ステップ先まで見て計算するか（n-step TD の n）。1 ステップは 1 回の行動（`decision_duration_steps` ステップ分）です |
| `apex.local_agent.update_interval` | ローカルエージェントが Q ネットワークを何回使ったら，マスターエージェントの最新の重みを取り込むか |
| `apex.target_network.update_interval` | マスターエージェントが何回更新したら，ターゲットネットワークを Q ネットワークに合わせるか |
| `apex.buffer.size` | 優先度付きリプレイバッファの容量（学習データの数） |
| `apex.buffer.file_capacity` | バッファをファイルに保存するとき，1 ファイルに入れるデータの数 |
| `apex.buffer.priority.initial_value` | 新しいデータに付ける優先度の初期値。大きいほど，新しいデータが一度は学習に使われやすくなります |
| `apex.buffer.priority.reset.type` | 全データの優先度を初期値に戻すタイミング。`target`: ターゲットネットワークを更新したとき，`episode`: `reset.interval` エピソードごと，`none`（または null）: 戻さない |

### observation（状態量）

Q ネットワークに入れる特徴量のオン・オフです。交差点 → 道路 → 車線 → 車両の階層になっています。

| キー | 特徴量 |
| --- | --- |
| `vehicle.number` | 1 車線あたり何台の車両を状態に入れるか（停止線に近い順）。足りない分は 0 で埋めます |
| `vehicle.position` | 停止線までの距離（信号の位置で割ったもの） |
| `vehicle.speed` | 速度（道路の最高速度で割ったもの） |
| `vehicle.route` | 進路（左折・直進・右折など）の one-hot |
| `lane.length` | 車線の長さ（交差点内で最も長い道路の長さで割ったもの） |
| `lane.type` | 車線の種類（左折分岐・本線・右折分岐）の one-hot |
| `lane.num_vehicles` | 車線にいる車両数（車線に入る台数で割ったもの） |
| `road.queue` | 最大待ち行列長（道路の長さで割ったもの） |
| `road.delay` | 平均遅れ |
| `road.route` | 右左折率 |
| `road.inflow` | 流入率（車線数あたりの基準値で割ったもの） |
| `intersection.phase` | 今の現示の one-hot |

> **注意**: 今のコードは，状態を作るとき（`LocalAgent._getState`）にこのフラグを見ず，常にすべての特徴量を作ります。フラグはネットワークの入力の大きさにだけ反映されるので，一部だけ false にすると入力の次元が合わなくなるおそれがあります。`vehicle` の `position`・`speed`・`route` をすべて false にしたときだけ，車両の部分を使わない構成になります。

### exploration（探索時の行動）

ε の確率でランダムに行動（現示）を選ぶときの選び方です。ε は交差点ごとに `layout/<グループ>/<layout_name>/epsilons.csv` で指定します（1 行目が交差点 1。エピソードごとに 1 行ずつずらして割り当てます）。

| キー | 説明 |
| --- | --- |
| `random.type` | `normal`: 使える現示から一様に選ぶ。`top_k`: Q 値の上位 `top_k.num_actions` 個から一様に選ぶ。`num_vehs`: 各現示で青になる進路にいる車両数に比例した確率で選ぶ |
| `random.top_k.num_actions` | `top_k` のときの候補の数 |

### reward（報酬）

| キー | 説明 |
| --- | --- |
| `type` | 報酬の種類。`waiting_vehicles` / `speedy_vehicles` / `throughput` |
| `common.gamma` | 割引率 |

計算は [objects/rewards.py](../objects/rewards.py) にあります。

#### `waiting_vehicles`

流入道路にいる車両を「待っている（-1）」「待っていない（+1）」で数え，直近 `decision_duration_steps` ステップに交差点を通過した車両（+1）を足して，全体の台数で割ったものです（-1〜1 程度）。各車両に重みとボーナスを掛けて数えます。

| キー | 説明 |
| --- | --- |
| `bonus.pass` | 通過した車両に掛ける倍率を `1 + pass` にします |
| `bonus.movement` | 直前の行動で青だった進路の，待っていない車両と通過車両に掛ける倍率を `1 + movement` にします（同じ流れを続けることを評価する） |
| `bonus.spillback` | 延伸（spillback）が起きている道路の車両に掛ける倍率を `1 + spillback` にします |
| `weight.type` | 停止線からの距離に応じた重み `exp(-ln2 × 距離 / 半減距離)`。`exponential`: 半減距離は全道路で `weight.exponential.half` [m]。`queue_exponential`: 道路ごとの半減距離を，その道路の待ち行列の判定距離（`close_threshold`）にする。`queue_all_exponential`: 交差点内の `close_threshold` の最大値を全道路に使う。null: 重みなし |
| `weight.exponential.half` | `exponential` のときの半減距離 [m] |
| `scaler.type` | 報酬のスケーリング。中心 `c = (3 - 道路数) / (道路数 - 1)`（十字路では -1/3）として，`tanh`: `tanh(alpha × (r - c))`。`tanh_linear`: `r < c` では `tanh` と同じ，`r ≥ c` では `alpha × (r - c)`。null: スケーリングしない |
| `scaler.tanh.alpha` / `scaler.tanh_linear.alpha` | スケーリングの傾き |

#### `speedy_vehicles`

速度が `threshold × 道路の最高速度` 以下の車両を -1，それより速い車両を +1 とし，通過した車両（+1）を足して台数で割ったものです。

| キー | 説明 |
| --- | --- |
| `threshold` | 「遅い」とみなす速度の割合（最高速度に対する比） |

#### `throughput`

直近 `decision_duration_steps` ステップに交差点を通過した台数を，1 ステップあたりにしたもの [veh/step] です。

| キー | 説明 |
| --- | --- |
| `baseline` | 正規化の基準 [veh/h]。**今は使われていません**（正規化の処理がコメントアウトされている） |

### network（Q ネットワーク）

今は `type: proto` だけです（[objects/neural_networks/apex/proto_q_net.py](../objects/neural_networks/apex/proto_q_net.py)）。車両 → 車線 → 道路 → 交差点の順に特徴量をまとめていき，最後に dueling 構造で各現示の Q 値を出します。

| キー | 説明 |
| --- | --- |
| `proto.hidden_layers.number.<部分>` | 各部分ネットワークの隠れ層の数。部分は `vehicle_encoder`（車両 1 台）/ `vehicles`（車線内の車両をまとめる）/ `lane_encoder` / `lane` / `lanes`（道路内の車線をまとめる）/ `road_encoder` / `road` / `roads`（交差点内の道路をまとめる）/ `intersection_encoder` / `intersection` / `dueling` |
| `proto.compression.type` | 隠れ層の幅の変え方。`linear`: 入力の幅から出力の幅へ一定の差で変える。`geometric`: 一定の比で変える |
| `proto.compression.rate.<部分>` | 各部分ネットワークの出力の幅を入力の幅の何倍にするか |
| `common.initialization.type` | 重みの初期化。`he`: He の初期化。null: PyTorch の既定 |
| `common.activation_function.type` | 活性化関数。`relu` / `leaky_relu` |
| `common.activation_function.leaky_relu.alpha` | Leaky ReLU の負側の傾き |

### augmentation

| キー | 説明 |
| --- | --- |
| `enabled` | true にすると，交差点を回転させた状態と行動も学習データに加えます（十字路のみ）。4 本の道路の車線数がすべて同じなら 90°・180°・270° の 3 つ，向かい合う道路どうしの車線数が同じなら 180° の 1 つを加え，それ以外の形では加えません。回転したときの現示の対応は [meta/phases/symmetry_phases_4.csv](meta/phases/symmetry_phases_4.csv) |

## controller.mpc（モデル予測制御）

各交差点で，予測ホライズン内の待ち車両数（と信号の切り替えのペナルティ）を最小にする現示の並びを混合整数計画で求め，その先頭の一部だけを使う，を繰り返します（[objects/mpc_controllers.py](../objects/mpc_controllers.py)）。

| キー | 説明 |
| --- | --- |
| `horizon` | 予測ホライズン [ステップ] |
| `utilize_steps` | 最適化した現示のうち，実際に信号に使うステップ数（`horizon / 2` 以下） |
| `remained_steps` | 決まっている現示の残りがこのステップ数以下になったら，次の最適化を始めます（`utilize_steps` 以下）。残っている分は確定済みとして最適化に組み込みます |
| `min_successive_steps` | 同じ現示を最低何ステップ続けるか |
| `num_max_changes` | 1 回の最適化（ホライズン内）で許す現示の切り替え回数 |
| `branch_gap` | 右折分岐の位置の補正 [m]。分岐点までの距離から引くので，負の値なら分岐点を遠くに見ます（Vissim と MPC のモデルで分岐の扱いがずれるのを吸収するため） |
| `bc_buffer` | 行動クローン（BC）用に MPC の判断を保存する設定（`enabled`・`size`・`network_id`）。**BC は今は動かないので `enabled: false` のままにします** |
| `phases.<交差点の形>` | 選べる現示の数。現示 ID が 1〜この値のものだけを使います。`3-road`: 4 のみ，`4-road`: 4 / 8 / 17，`5-road`: 10 のみ |

### objective_function（目的関数）

| キー | 説明 |
| --- | --- |
| `type` | `waiting_vehicles` のみ |
| `waiting_vehicles.definition` | 待ち車両数の定式化。1: δw2 を δp を使って計算，2: δw2 を δp を使わずに計算，3: δw1・δw2 とも δp を使わずに計算，4: δw2 を分岐点の手前と先で別のバイナリに分ける，5: 4 に δp を加えたもの。**4 と 5 では新しい実装（[objects/new_mpc_controllers.py](../objects/new_mpc_controllers.py) の `NewMpcController`）を使います** |
| `waiting_vehicles.range_type` | 待ち行列の範囲の決め方。`common`: 交差点内の全道路で共通の範囲，`separate`: 道路ごとの範囲 |
| `waiting_vehicles.queue_measurement.type` | 待ち行列長の測り方。`vissim`: Vissim の計測値をそのまま使う，`ema`: 指数移動平均でならす |
| `waiting_vehicles.queue_measurement.ema.alpha` | `ema` のときの新しい値の重み |
| `waiting_vehicles.leader_detection.type` | 先頭車両の見つけ方。`single`: 車両が出ていく車線だけから探す，`multiple`: 複数の車線から探す（分岐点まで車列が延びているかも考慮する） |
| `signal_change.type` | 信号の切り替えのペナルティの単位。`global`: 交差点全体で 1 つのバイナリ，`local`: 信号グループごとのバイナリ |
| `signal_change.weight` | 切り替えのペナルティの重み |

## controller.scoot（文献に沿って再現した SCOOT）

公開文献（Hunt et al. 1981, TRRL LR 1014; Robertson & Bretherton 1991, IEEE Trans. Vehicular Technology 40(1)）に沿って再現した SCOOT です。SCOOT は商用の製品で細部は公開されていないので，論文などでは「SCOOT-like」として扱ってください。計算は [objects/scoot.py](../objects/scoot.py)，ステップごとの処理は [objects/scoot_controllers.py](../objects/scoot_controllers.py) にあります。

使う情報は，流入道路の上流端の感知器（`input` 型の計測点）の台数だけです。サイクル内の位置ごとに台数をならして周期流入パターンを作り，走行時間と車群分散モデルで停止線への到着を予測して，Split・Offset・Cycle を少しずつ調整します。

交差点のつながりは `road.upstream_road`（Vissim のコネクタから記録した道路のつながり）から求めます。つながった交差点のまとまりが 1 つの地域になり，地域の中は同じサイクル長で動きます。隣とつながっていない交差点は Offset 最適化をしません。

| キー | 説明 |
| --- | --- |
| `stages.<交差点の形>` | 1 サイクルのステージの並び（現示 ID。定義は [meta/phases/](meta/phases/)）。十字路の `[1, 3, 2, 4]` は「道路 1・3 の左折・直進 → 道路 1・3 の右折（と道路 2・4 の左折） → 道路 2・4 の左折・直進 → 道路 2・4 の右折（と道路 1・3 の左折）」の順 |
| `initial.stage_steps.<交差点の形>` | 各ステージの初期の長さ [ステップ]（`stages` と同じ順，全赤のステップを含む）。合計が初期のサイクル長です。**つながった交差点どうしは合計（サイクル長）をそろえる必要があります** |
| `limits.cycle.min` / `max` | サイクル長の下限・上限 [ステップ] |
| `limits.stage.min` | ステージの最短の長さ [ステップ]（全赤を含む） |
| `detector.smoothing` | 周期流入パターンを更新するときの，最新の台数の重み（指数平滑）。サンプルが少ないうちは単純平均 |
| `dispersion.alpha` / `beta` | Robertson の車群分散モデルのパラメータ。感知器から停止線までの間に車群がどれだけ広がるか。`alpha: 0` なら広がらず，走行時間の分だけずらします |
| `saturation_flow.per_lane` | 1 車線あたりの飽和交通流率 [veh/s] |
| `saturation_flow.lane_groups` | 停止線の車線のまとまり（交差点の形・道路 type ごと）。`routes` の進路が `lanes` 本の車線を共有します。同じ車線を使う進路は右左折率で分け合います |
| `split.change_steps` | Split 最適化: ステージが切り替わる直前に，切り替えをこのステップ数だけ早める・そのまま・遅らせるのうち，飽和度の最大値が最も小さいものを選びます（サイクルの最後のステージを除く） |
| `split.permanent_change_steps` | 上の判断の向きに，保存している計画のステージの長さをこのステップ数だけ変えます |
| `offset.enabled` | Offset 最適化をするか（隣とつながっている交差点だけ） |
| `offset.change_steps` | Offset 最適化: サイクルの最後のステージで 1 回，次のサイクルの始まりをこのステップ数だけ早める・そのまま・遅らせるのうち，PI が最も小さいものを選びます |
| `offset.stop_weight` | PI（遅れ + `stop_weight` × 停止回数）での，停止 1 回を遅れに換算した値 [s] |
| `cycle.interval` | Cycle 最適化をする間隔 [s] |
| `cycle.target_saturation` | 地域の中で最も混んでいる交差点の飽和度がこの値以下になる，最も短いサイクル長を目指します |
| `cycle.change_steps` | 1 回に変えるサイクル長 [ステップ]。今のサイクル長が `max_cycle` 以下の最初の行の `steps` を使います（`max_cycle: null` はそれより長いすべて） |

## controller.scoot_legacy（旧 SCOOT）

以前の SCOOT 風の実装です（[objects/scoot_legacy_controllers.py](../objects/scoot_legacy_controllers.py)）。過去の結果と比べるために残しています。飽和度による通常の調整と，待ち行列・通過なし・閉塞のときの緊急の調整で，スプリットとサイクル長を変えます。

| キー | 説明 |
| --- | --- |
| `initial.split` | 各現示の初期のスプリット [ステップ] |
| `limits.cycle.min` / `max` | サイクル長の下限・上限 [ステップ] |
| `limits.split.min` | スプリットの最小値 [ステップ] |
| `adjustment.split.normal.saturation.threshold.up` / `down` | 飽和度がこれより上ならスプリットを延ばし，下なら縮めます |
| `adjustment.split.normal.saturation.max` | 1 回の調整で変えるスプリットの最大ステップ数 |
| `adjustment.split.emergency.priority` | 緊急の調整を試す順（`queue` / `blocked` / `pass`） |
| `adjustment.split.emergency.queue` | 待ち行列長（道路の長さに対する比）が `threshold.up` を超えたら延ばし，`threshold.down` を下回ったら縮めます。`max` は変更回数の上限 |
| `adjustment.split.emergency.pass` | `threshold` ステップ続けて通過車両がなければ切り上げます。`max` は変更回数の上限 |
| `adjustment.split.emergency.blocked` | 下流が詰まって流れないときの調整。`max` は変更回数の上限 |
| `adjustment.cycle.normal.saturation` | 飽和度によるサイクル長の調整（スプリットと同じ形） |
| `adjustment.cycle.emergency.queue` | 待ち行列長によるサイクル長の調整。`max` は増減するステップ数の上限 |
| `constants.spillback_length` | 分岐点で延伸とみなす待ち行列の長さ（分岐後の車線の長さに対する比） |
| `constants.flow_rate` | 各進路の最大流出率の初期値 [veh/s] |

各項目の `enabled` を false にすると，その緊急の調整をしません。

## controller.max_pressure（Max-Pressure 制御）

Varaiya（2013）の Max-Pressure 制御です（計算は [objects/max_pressure.py](../objects/max_pressure.py)，ステップごとの処理は [objects/max_pressure_controllers.py](../objects/max_pressure_controllers.py)）。各進路の圧力を「流入道路のその進路の車両数 - 行き先の道路の車両数（右左折率で按分）」とし，圧力の合計が最大の現示を選びます。網の外へ出る道路は詰まらない（圧力 0）とみなします。

| キー | 説明 |
| --- | --- |
| `decision_steps` | 現示を選び直す間隔 [ステップ]。最短の青時間（全赤を含む）にもなります |
| `count_type` | 数える車両。`all`: 道路にいる全車両，`queue`: 待ち行列にいる車両だけ |
| `phases.<交差点の形>` | 選べる現示の数（MPC と同じ）。`3-road`: 4 のみ，`4-road`: 4 / 8 / 17 |

## outputs（保存する結果）

| キー | 説明 |
| --- | --- |
| `performance_metrics.queue` | 待ち行列長（平均・最大） |
| `performance_metrics.delay` | 遅れ |
| `performance_metrics.speed` | 平均速度 |
| `performance_metrics.calc_time` | 1 回の判断にかかった計算時間（`mpc` と `drl` のみ。`calc_time.csv` に保存） |
| `performance_metrics.outflow` | 流出台数 |
| `performance_metrics.phase` | 選ばれた現示 |
| `performance_metrics.reward` | 報酬（`drl` のみ） |
| `road_level_metrics_enabled` | true にすると，交差点ごとの結果に加えて流入道路ごとの結果（`road_<order_id>/`）も保存します |
| `outputs.drl.model_enabled` / `outputs.drl.replay_buffer_enabled` | DRL のモデル・リプレイバッファを保存するか。**今はコードから読まれていません**（[注意](#注意-値を変えても効かない項目)を参照） |

評価指標は `mpc`・`scoot`・`scoot_legacy`・`max_pressure`・DRL の `test` のときだけ保存されます（DRL の `train` では保存しません）。

## 設定と保存先フォルダの関係

結果の保存先は，設定の値から自動で決まります。**同じ設定のフォルダがあればそこを使い（上書き・続きから学習），なければ番号を 1 つ増やして新しく作ります。** 各フォルダの `config.yaml` に，判定に使った設定が書かれています。

保存先比較用の `config.yaml` は互換性のため現行コードの内部キー（例: `simulator`，`drl`，`save`）で記録します。入力として編集する `config/config.yaml` の公開スキーマとは異なります。

### 評価指標（`data/performance_metrics/`）

```
data/performance_metrics/<layout_name>/<inflow_name>/
└── simulator_<N>/                 # simulator の num_red_steps, simulation_time, time_step, seed で判定
    └── <control_method>/
        └── config_<N>/            # 制御手法のセクションで判定
```

制御手法のフォルダ（`config_<N>`）の判定に使う範囲は手法によって違います。

| 手法 | 判定に使う設定 |
| --- | --- |
| `mpc` | `mpc` セクションから `bc_buffer` を除き，`phases` はそのレイアウトにある交差点の形のものだけ |
| `scoot` / `scoot_legacy` | そのセクション全体 |
| `max_pressure` | `max_pressure` セクション（`phases` はそのレイアウトにある交差点の形のものだけ） |
| `drl`（`test`） | DRL 設定から `mode`・`stopping`・`learning`・`augmentation`・`exploration`・`algorithm.apex` の `local_agent`・`target_network`・`buffer.priority` を除き，`reward` と `network` は選んでいる `type` のものだけ |

### DRL の学習データ（`data/drl/`）

```
data/drl/simulator_<N>/            # simulator の time_step, num_red_steps で判定
└── config_<N>/                    # drl セクションと交差点の形（各道路の車線数）で判定
```

`config_<N>` の判定では，上の DRL（`test`）で除く項目に加えて `phases` も除きます。そのため，

- `train` と `test` で同じモデルを使うには，`mode` 以外（と判定から除かれる項目）を同じにしておきます。
- `layout_name`・`inflow_name`・`seed`・`simulation_time` は判定に使わないので，**別のレイアウトや流入パターンでも，交差点の形と DRL の設定が同じなら同じモデルを使い回します**（続きから学習します）。
- 学習率や `stop` などを変えても新しいフォルダは作られず，同じモデルの続きになります。
- 最初から学習し直したいときは，対応する `config_<N>` を消すか，判定に使う設定を変えます。

## 注意: 値を変えても効かない項目

今のコードでは，次の項目は書き換えても期待どおりには効きません。

| 項目 | 今の挙動 |
| --- | --- |
| `simulation.red_steps` | 信号の切り替えで挟む全赤は，この値に関係なく常に 1 ステップです（`SignalGroup.setSignalColors`）。SCOOT の青時間の計算と，保存先フォルダの判定にだけ使われます |
| `controller.drl.phases` | `test` のときだけ効きます。`train` では `active_flg` が 1 の現示すべてから選びます |
| `controller.drl.observation` の一部のフラグ | 状態はフラグに関係なくすべての特徴量で作られます（上の [observation](#observation状態量) の注意を参照） |
| `controller.drl.reward.throughput.baseline` | 使われていません |
| `outputs.drl.model_enabled` / `outputs.drl.replay_buffer_enabled` | 読まれていません |
| `controller.mpc.bc_buffer.enabled` | true にすると，今の DRL 設定にない項目（`features` など）を読みに行くため動きません |

## config/ のほかのファイル

| パス | 内容 |
| --- | --- |
| [config.py](config.py) | `config.yaml` とレイアウトの CSV を読み込み，結果の保存先を決める |
| [figure_config.yaml](figure_config.yaml) | 集計・可視化スクリプトの図の体裁（サイズ・フォント・線幅など） |
| [meta/phases/](meta/phases/) | 交差点の形ごとの現示の定義（`phases_<道路数>.csv`: 現示 ID ごとに青にする信号グループと，DRL の学習で使うかの `active_flg`）と，データ拡張で使う現示の対称性（`symmetry_phases_4.csv`） |
| [meta/turn_ratio/](meta/turn_ratio/) | 右左折率のテンプレート（`turn_ratio_<道路数>.csv`）。レイアウト名の `c-<ID>` はこの `id` |
| [analysis/](analysis/) | 新しい集計・可視化の仕組みの設定（`methods.yaml` など） |
