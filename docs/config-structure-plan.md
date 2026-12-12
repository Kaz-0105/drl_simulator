# `config.yaml` 構造化設計案

## 目的

現行の `config/config.yaml` は、シミュレーション共通設定、制御方式ごとの設定、DRL の学習・モデル設定、保存設定を一つの YAML にまとめている。現行の実装は `simulator.control_method` を見て方式別セクションを選択するため、設定を不用意に分割・移動すると `Config`、保存先の判定、実行時の設定再読込に影響する。

この案では、まず**トップレベルの分類と命名を整え、単一 YAML のまま読みやすくする**。設定ファイルの物理分割や loader の全面変更は別段階とし、段階ごとに互換性を確認できるようにする。

## 現行構造で迷いやすい点

1. `simulator` が実行条件と実装制御を兼ねる。制御方式の選択、レイアウト・流入・時間などの実験条件に加え、`debug` と実行中の設定変更も入っている。
2. `drl` の直下に学習、探索方式、状態・行動、報酬、ネットワーク構造、データ拡張が並び、異なる関心事を同じ階層で読む必要がある。
3. 選択値と選択肢別パラメータの形が揃っていない。例: `framework.type` と `framework.apex`、`reward.type` と報酬別設定、`action.random.type`。
4. `flg` が各所にあり、真偽値の意味や設定の有効範囲が名前だけでは分かりにくい。
5. フェーズ数・フェーズ選択設定が DRL、MPC、Max Pressure に個別配置されている。方式固有の意味と共通概念の区別が見えにくい。
6. `save.common` と `save.drl` の分け方、および `road_scale_flg` の位置が他の設定群と揃っていない。

## 設計方針

- YAML は当面 `config/config.yaml` 一つに保つ。物理分割より先に、論理的な階層と名前を整える。
- 設定値は「実験条件」「制御方式」「出力」の所有者を明確にする。
- 方式選択に依存する値は、現時点では方式別セクションの下に置く。意味と制約が本当に共通だと確認できるまで無理に共有化しない。
- `enabled` を真偽値の標準名とし、実行条件は `run`、出力は `outputs` など役割が分かる名前にする。
- 選択型設定は `type` と選択肢別のパラメータを同じパターンで表現し、未選択の設定が無視されることを明示する。
- 既存の保存先決定・設定スナップショット・ホットリロードの挙動を変えない。構造移行と挙動変更を同じ変更に混ぜない。
- 設定キーの移動・改名はコード変更を伴うため、旧形式を一時的に受け入れる互換層または一括移行のどちらかを採用し、混在状態を黙って許容しない。

## 提案する論理構造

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

controller:
  type: drl
  drl:
    mode: train
    phases: 17
    decision_duration_steps: 5
    stopping:
      type: episode
      episodes: 40
      interval: 100
    learning: {}
    exploration: {}
    observation: {}
    action: {}
    reward: {}
    model: {}
    augmentation:
      enabled: true
  mpc: {}
  scoot: {}
  scoot_legacy: {}
  max_pressure: {}

outputs:
  performance_metrics: {}
  road_level_metrics_enabled: true
  drl:
    model_enabled: true
    replay_buffer_enabled: true
```

上記は分類を示す骨格であり、すべてのキー名を確定するものではない。とくに `decision_duration_steps`、`stopping`、`outputs` の詳細名はコードと README の語彙に合わせて確定する。既存 `Config` が現在の方式セクションのみを読み込むことを踏まえ、`controller.type` と `controller.<type>` の構成が実装上自然かを移行時に確認する。

### セクションの責務

| セクション | 含めるもの | 現行設定の例 |
| --- | --- | --- |
| `experiment` | シード、レイアウト、流入など実験ケースを識別する条件 | `simulator.seed`, `layout_name`, `inflow_name` |
| `simulation` | 時間刻み、実行時間、並列数、ランタイム動作 | `simulation_time`, `time_step`, `num_red_steps`, `max_workers`, `debug`, `config_change` |
| `controller` | 使用方式と方式別パラメータ | `control_method`, `drl`, `mpc`, `scoot`, `scoot_legacy`, `max_pressure` |
| `outputs` | 指標、モデル、バッファ等の保存選択 | `save` |

## DRL 節の再編

DRL は、直下に並ぶ関心事を次のグループに整理する。

| 提案グループ | 現行キー | 意味 |
| --- | --- | --- |
| `mode` / `stopping` | `simulation_type`, `stop` | train/test の実行モードと終了条件 |
| `phases` | `num_phases` | 評価時に選ぶフェーズ数。学習時の挙動との差を説明に残す |
| `learning` | `training` | optimizer、閾値、batch、epoch、gradient clipping |
| `exploration` | `action.random` | 行動選択時の探索ルールとそのパラメータ |
| `observation` | `state` | 車両・車線・道路・交差点の入力特徴 |
| `action` | 行動選択の決定部分 | 探索と実際の行動定義を分ける必要があるかコードを確認 |
| `reward` | `reward` | 報酬方式と方式別設定 |
| `model` | `framework`, `architecture` | 学習アルゴリズムとネットワーク構造。さらに分けるなら `algorithm` と `network` |
| `augmentation` | `data_augmentation` | データ拡張の有効化 |
| `decision_duration_steps` | `duration_steps` | 1 回選んだ現示を継続するステップ数 |

`framework` は実質 `type: apex` のみ、`architecture` は `type: proto` のみである。複数実装を使わない間は `type` を省くか、将来の選択肢を示すため残すかを決める。現状の README ではそれぞれ apex/proto のみと説明されているため、型選択が未実装なら単一の設定として平坦化する方が利用者には分かりやすい。

選択型設定では、例えば `reward.type: waiting_vehicles` に対して他の報酬設定値が無視されること、`stopping.type` が選択するフィールドだけ有効であることを README に明記する。未選択値を保存先識別に含めるかどうかも現在の `Config` の正規化処理に沿って記録する。

## フェーズ設定の扱い

フェーズ構成そのものは `config/meta/phases/` の CSV が持っており、YAML の `drl.num_phases`・`mpc.phases`・`max_pressure.phases` は CSV の代替ではなく、方式ごとの選択・制限値である。まずキーの説明を揃え、方式固有値として維持するのを推奨する。

将来共通化する場合は、単なる `phases` ではなく選択規則を明示する（例: `phase_selection.mode` と `phase_selection.count_by_intersection_type`）。ただし DRL の `train` と `test` で `num_phases` の意味が異なるため、共通化は挙動を整理した後に行う。

## 命名規則案

- 真偽値: `enabled` 接尾辞（例: `road_level_metrics_enabled`）。設定オブジェクトにまとめるなら `augmentation.enabled` のようにする。
- 単位: 可能な場合は名前に含める（`duration_seconds`、`time_step_seconds`）。ステップ数は `_steps` を維持。
- 数量: `num_`、閾値: `threshold`、間隔: `interval` のように意味で選ぶ。
- 略語: `flg` を新規キーでは使わない。既存 `flg` はコード移行と同時に改名。
- リスト順序が意味を持つ場合は、キーのコメントまたは README に順序と単位を記載する。

## 移行計画

### 0. 基準を固定

- 現行 YAML の値と、同一条件で保存される設定スナップショットを記録する。
- 設定キーの参照箇所を `config/config.py`、`objects/`、分析スクリプトで洗い出す。
- 保存先の識別に含まれるキーと除外されるキーを一覧化する。現行 README の `config_<N>` 説明も移行仕様として扱う。

### 1. 文書と命名を先に揃える

- 新しい論理構造と各キーの意味、単位、適用方式を `config/README.md` に反映する。
- 大きな挙動変更をせず、現行 YAML 内の節順・コメント・空白を整える。
- 明らかな名前の曖昧さ（`flg` など）は一覧化し、移行時に一括改名する。

### 2. YAML と loader を一括移行

- 新スキーマを読み取る loader を実装し、各クラスに渡す内部情報（例: `simulator_info`, `drl_info`）を保つ。YAML の公開構造と内部 API を同時に変えないことで、変更範囲を絞る。
- `Config._initProps`、設定再読込 (`readConfigFile` / `reshapeDrlInfo`)、保存先構築 (`_initSaveDirPathMap`) を移行対象に含める。
- 保存済み設定スナップショットとの比較ロジックを更新し、同じ実験設定が別の `config_<N>` として誤認識されないことを確認する。
- 旧キー対応を設ける場合は移行期間と削除条件を決め、旧新両方が指定されたときは明示的なエラーにする。

### 3. 利用箇所と資料を追従

- `config/README.md`、ルート README、`misc/analysis/**/config.yaml` のうち主設定と同じ設定概念を持つファイルを更新する。
- 分析用 YAML は主設定とはスキーマが異なる場合があるため、同じ名前に機械的に置換しない。用途別に対象を分類する。
- サンプル設定を用意するなら、最小実行用と全パラメータ参照用を分ける。

### 4. 移行確認

- DRL train/test と各制御方式について設定読込・設定再読込・保存先決定が成立することを確認する。
- 旧設定スナップショットと新設定の正規化後の比較を確認する。
- 新旧設定から同じ内部設定値が生成されることを比較する。
- 実験を再現するために保存する YAML が、入力値または正規化後の値のどちらか一貫した形式で出力されることを確認する。

## 実装時に採用した決定

1. YAML は単一ファイルを維持する。
2. `controller.type` と `controller.<method>` を採用し、方式設定を controller 配下にまとめる。
3. `algorithm.type: apex` と `network.type: proto` は残す。今後の選択肢追加や保存スキーマとの対応が明確になるため。
4. `drl.num_phases` は公開キー `controller.drl.phases` とし、train/test の適用差は README に記載する。
5. 旧トップレベル設定も loader で読み込めるようにする。新しい既定設定と旧設定の両方を受け入れるが、旧キーと新キーが混在したファイルは扱わない。

## 実装状況

- 公開 YAML を新しい階層へ移行し、真偽値キーの `flg` を `enabled` 系へ変更した。
- `Config._normalizeConfigYaml` で公開形式を従来の内部辞書に変換する。制御器や保存先識別ロジックは従来の内部形式を使う。
- 保存済み結果の設定スナップショット形式は変えていない。README で入力 YAML と内部スナップショットを区別して説明する。
- 利用箇所と移行確認は、静的な確認の後に別途実施する。

## 推奨する最初の実装単位

初回は、(a) 単一ファイルを維持、(b) `experiment`・`simulation`・`controller`・`outputs` の責務を明確化、(c) DRL 内を学習・観測・行動・報酬・モデルに整理、(d) `flg` を `enabled` 系に改名、(e) README と保存先判定を同時更新、までを一つのスキーマ変更として行う。ファイル分割、分析用設定の統一、挙動の意味変更は後続に分ける。
