# Vissim から追加取得するデータの計画

交通制御手法を比較する分析で不足しているデータのうち、Vissim から直接取得できるものを整理する。制御プログラム自身の処理時間や、学習器の内部状態など、Vissim の評価・COM インターフェースから取得するデータではないものは対象外。

確認日: 2026-12-12  
対象: `analysis-stage3` worktree の `objects/`、`config/config.yaml`、分析計画

## 現在すでに保存しているデータ

`config/config.yaml` では queue、delay、speed、calc_time、outflow、phase、reward が有効になっている。`objects/network.py` は交差点単位と道路単位の時系列を保存し、各手法の制御ログから phase と reward、MPC/DRL から計算時間を追加する。

したがって、平均・最大待ち行列長、遅れ、速度、道路・交差点単位の流出台数、選択フェーズ ID、報酬、対応手法の計算時間は、この文書では新規取得項目にしない。既存の出力は時間間隔や道路・経路の集約を含むため、以下ではより細かい信号状態・車両単位の記録を対象にする。

## 追加取得候補

| 優先度 | 取得するデータ | Vissim での取得方法 | 分析で分かること | 注意点 |
| --- | --- | --- | --- | --- |
| 高 | 信号群ごとの状態変更時刻と直前状態の継続時間 | Vissim の Signal Changes を有効にして `.lsa` を保存。COM で各 Signal Group の `SigState` をシミュレーション刻みごとに読む方法もある | 実際に表示された青・黄・赤の割合、切り替え回数、青時間・赤時間の分布。`phase` の選択 ID と実際の信号状態の対応確認 | 現在保存する `phase` はコントローラーが記録したフェーズ ID。信号群ごとの実色・状態継続時間とは別の値。COM 取得では全信号群 × 全時刻の出力サイズが増えるため、変更イベントを記録する `.lsa` を第一候補にする |
| 高 | 交差点または経路単位の車両旅行時間と個々の車両の遅れ | Vehicle Travel Time Measurement の From/To 区間を定義し、raw data の `.rsr` を保存 | 平均だけでなく中央値・分位点・裾の長さ、車両間の不公平、信号制御による旅行時間の変化 | 現在の `delay` は道路・経路別に集約した時系列。計測区間を全手法で同じ位置に置く。計測区間を完走した車両だけが記録されるので、未完走車両の扱いと対象時間帯を決める |
| 中 | 信号群ごとの青・赤時間の度数と平均 | Signal Controller Green Time Distribution を有効にして `.lzv` を保存 | `green_rate_comparison` の再作成、青時間・赤時間分布の比較 | `.lzv` は集計済みの分布。状態変更時刻が必要な分析では `.lsa` を使う。信号群 ID と交差点・道路・方向の対応表を一緒に保存する |
| 中 | 流入・流出の車両数、速度、queue delay、occupancy を車両クラス別に集計 | Data Collection Measurement の評価を車両クラス別に設定し、結果を保存。必要なら測定点ごとの raw `.mer` も保存 | 乗用車・大型車などの影響差、進入需要と交差点流出の比較、流出量だけでは分からない測定点の占有・queue delay | 現在の `outflow` はデータ収集点の値を道路・交差点で合算している。方向・移動経路・車両クラスを保つキーを追加し、全実験で同じ測定点とクラス定義を使う |
| 低（必要な実験だけ） | 車両ごとの時刻別位置・速度などの軌跡 | Vehicle Record を有効にして `.fzp` を保存し、必要な属性だけ選ぶ | 交差点間の波及、滞留車両、車線変更、個々の車両の挙動を事後に詳しく調べる | 車両 × 時刻の行数となり、全シナリオで保存すると容量が非常に大きい。全実験の標準出力にせず、代表シナリオの診断用に限定する |
| 低 | 時間区間ごとの queue stops | Queue Counter の `QStops` 評価を有効にし、時刻・測定位置・車両クラスと一緒に保存 | queue length と別の観点である停止回数・停止頻度の比較 | 現在の queue counter は `QLen` を読んでいる。`QStops` は評価属性なので、シミュレーション刻みごとの値か集計時間区間かを明記し、既存の queue length と単位・期間を混同しない |

## 取得時の共通ルール

1. 各出力にレイアウト、流入条件、交差点、道路・信号群・計測器 ID、制御手法、シミュレーション seed、Vissim のバージョンを結び付ける。
2. 信号群・測定点の番号だけで保存せず、交差点名・進行方向・移動経路への対応表も保存する。
3. raw 出力は必要なシナリオだけで開始し、`.lsa` / `.lzv` / `.rsr` / `.mer` / `.fzp` の容量と出力時間を確認してから対象を広げる。
4. Vissim の評価区間、集計幅、車両クラス、queue 条件を実験間で固定し、設定を結果と一緒に保存する。

## 取得対象から外した項目

- SCOOT や Max-Pressure の制御計算時間は分析上は不足しているが、Vissim の交通評価値ではなく、コントローラーを実行する側の wall-clock 時間である。この文書の対象外とする。
- DRL の学習報酬、epsilon、更新回数などは学習プログラムの記録であり、Vissim から取得するデータではない。
- 排出量は Vissim の出力にできる構成があるが、排出モデル DLL や追加モジュール等が必要な場合がある。現在の制御比較に必須ではないため、この取得計画には含めない。

## 参考資料

- PTV Vissim 2026 COM Help: [COM でオブジェクト属性へアクセスする](https://cgi.ptvgroup.com/vision-help/VISSIM_2026_COM-Help/FS-access-obj-attr.html)。Signal Group の `SigState` を `AttValue` で読む例を掲載。
- PTV Vissim 2024 Help: [信号変更の評価](https://cgi.ptvgroup.com/vision-help/VISSIM_2024_ENG/Content/11_Auswertungen/AuswertungLSAUmschaltungen.htm)。`.lsa` に信号群ごとの変更時刻、新しい状態、直前状態の継続時間を記録。
- PTV Vissim 2024 Help: [信号制御器の青時間分布](https://cgi.ptvgroup.com/vision-help/VISSIM_2024_ENG/Content/11_Auswertungen/AuswertungLSAGruenzeitverteilungen.htm)。`.lzv` に信号群ごとの青・赤時間分布と平均を出力。
- PTV Vissim 2024 Help: [車両旅行時間の評価](https://cgi.ptvgroup.com/vision-help/VISSIM_2024_ENG/Content/11_Auswertungen/AuswertungFzg_Reisezeitmessungen.htm)。`.rsr` の車両 ID・車種・旅行時間・距離・遅れと、From/To 区間の設定を説明。
- PTV Vissim 2024 Help: [データ収集計測の評価](https://cgi.ptvgroup.com/vision-help/VISSIM_2024_ENG/Content/11_Auswertungen/AuswertungQuerschnittsmessungen.htm)。車両数・速度・queue delay・occupancy と raw `.mer` を説明。
- PTV Vissim 2024 Help: [Vehicle Record の保存](https://www.cgi.ptvgroup.com/vision-help/VISSIM_2024_ENG/Content/11_Auswertungen/AuswertungFahrzeugprotokoll.htm)。車両ごと・シミュレーション刻みごとの raw `.fzp` を説明。
- PTV Vissim 2024 Help: [Queue Counter の結果](https://www.cgi.ptvgroup.com/vision-help/VISSIM_2024_ENG/Content/11_Auswertungen/AuswertungStaulaengen.htm)。`QLen`、`QLenMax`、`QStops` の定義と queue 判定条件を説明。
