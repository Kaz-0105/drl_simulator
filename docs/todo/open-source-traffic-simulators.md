# 研究室外で信号制御実験を行うためのオープンソース交通シミュレーター調査

2026-12-19 調査。対象は `develop` の `616dc4564` と、`layout/legacy` を除く18レイアウト。Windows x64、Python 3.11、Eclipse SUMO 1.25.0 で検証した。

## 結論

**研究室外で既存の道路網を使って実験するには、Eclipse SUMO と Python の TraCI を推奨する。** このリポジトリの `.inpx` から道路網を作り、Vissim を起動せずに既存の現示で車を走らせられた。まず自宅で単独交差点の制御器を開発し、研究室の Vissim で同条件の結果を照合する運用が現実的である。

| やりたいこと | 調査結果 |
| --- | --- |
| 自宅の Windows PC で既存レイアウトを試す | 末尾の再現手順で `1-4-1` を実行できる。Vissim、COM、GPU は不要 |
| 研究室外で制御器の比較・DRL 学習をする | 実現の見込みがある。現行の `main.py` は Vissim 専用で、道路・車両・計測値を SUMO から渡す実装が必要 |
| 過去の Vissim の評価値と直接比較する | 同等性は未確認。速度、待ち行列、遅れの定義と交通挙動を照合するまで、結果と学習モデルを分けて扱う |

今回の実測範囲は全18レイアウトの構造検査と、単独交差点の少数車両による動作確認まで。実需要での性能比較、学習速度、学習済みモデルの移植性、Vissim との数値比較は未検証である。

## 1. 候補の比較

選定で重視したのは、既存道路網の再利用、進路別の信号操作、個々の車両と感知器の観測、Windows での導入のしやすさである。SUMO 以外は公式資料に基づく評価で、速度の優劣は測っていない。

| 候補 | 利点 | この研究での判断 |
| --- | --- | --- |
| [Eclipse SUMO](https://github.com/eclipse-sumo/sumo)（EPL-2.0、条件により GPL-2.0-or-later） | 車両単位のシミュレーション。[Vissim 取込機能](https://sumo.dlr.de/docs/Tools/Import/VISSIM.html)と [Python 制御 API](https://sumo.dlr.de/docs/TraCI/Interfacing_TraCI_from_Python.html) があり、[Windows・Linux 等で利用可能](https://sumo.dlr.de/docs/Installing/index.html) | **第一候補**。道路網を流用でき、DRL・MPC・SCOOT・Max-Pressure に必要なデータを同じ基盤から取得できる見通し |
| [CityFlow](https://github.com/cityflow-project/CityFlow)（Apache-2.0） | 多交差点の強化学習向け。車両情報の取得や信号操作が可能。[Python API](https://cityflow.readthedocs.io/en/latest/start.html) | 大規模な学習が主目的なら次の候補。[道路網と現示](https://cityflow.readthedocs.io/en/latest/roadnet.html)・需要を専用形式に変換し、感知器相当の集計を設計する必要がある。[Windows では WSL または Docker を推奨](https://cityflow.readthedocs.io/en/latest/install.html) |
| [UXsim](https://github.com/toruseo/UXsim)（MIT） | Python 製のマクロ・メソ交通流シミュレーター。PyTorch を使う信号制御例もある | 道路別の集計値を使う予備実験に向く。現行 DRL の車線別・車両別の観測や分岐部の挙動を維持するには再設計が大きい |

[SUMO-RL](https://github.com/LucasAlegre/sumo-rl) は SUMO を Gymnasium / PettingZoo から利用するライブラリで、新しい RL ベースラインに使える。既存の Ape-X、報酬、信号遷移と非学習手法を共通に扱う場合は、まず TraCI を直接使う。通信に時間がかかる場合は、同じ条件で処理時間を計測し、プロセス内で動く [libsumo](https://sumo.dlr.de/docs/Libsumo.html) を試す。

## 2. 既存レイアウトをどこまで移せたか

### 道路と信号

[netconvert](https://sumo.dlr.de/docs/netconvert.html) の `--vissim-file` で全件変換できた。ただし、**通常変換だけでは18件とも信号プログラム（`tlLogic`）が0件だった。** そこで、生成した道路網から流入車線が4本以上の通常交差点を抽出し、その ID を `--tls.set` に渡して元の `.inpx` を再変換した。これは今回の十字路で用いた抽出条件で、他の形状では見直す。信号の点灯順は Python 側で指定した。

| レイアウト | ファイル数 | 1ファイルあたりの信号交差点 | 元の信号グループと対応した SUMO の接続数（各ファイル） |
| --- | ---: | ---: | ---: |
| `1-4-1` | 1 | 1 | 12 / 12 |
| `7-4-1`、`-sb`、`-nb` | 3 | 7 | 84 / 84 |
| `9-4-1-c-1` 〜 `9-4-1-c-7` と各 `-sb` | 14 | 9 | 108 / 108 |

計148交差点、1,776進路で対応を確認した。手順は以下のとおり。

1. `.inpx` の `signalHead` から、信号制御器番号、グループ番号、対象コネクタの流入・流出リンク番号を読む。
2. SUMO の `connection` の `from` と `to` を照合する。分割された `1[0]`、`1[1]` などは元のリンク `1` に戻して照合し、各進路の `(tl, linkIndex)` が一意に決まることを確認する。
3. 実行時は [getControlledLinks](https://sumo.dlr.de/docs/TraCI/Traffic_Lights_Value_Retrieval.html) と突き合わせ、グループごとの色を `linkIndex` 順に並べて [setRedYellowGreenState](https://sumo.dlr.de/docs/TraCI/Change_Traffic_Lights_State.html) で一括反映する。`1-4-1` のグループ1は index 10 だが、`9-4-1-c-3` の制御器1では index 1 だった。配列の使い回しは避ける。

### 現示の競合と通行側

[十字路の17現示](../config/meta/phases/phases_4.csv)について、同時に青になる進路同士を SUMO の[交差点の競合情報（`request.foes`）](https://sumo.dlr.de/docs/Networks/SUMO_Road_Networks.html)と照合した。接続の `via` から交差点内の車線をたどり、途中で分割された場合は後段まで追って `intLanes` の順序で判定した。

- **17レイアウト**では、全141交差点で17現示とも競合の指摘はなかった。これは変換後の静的な検査で、走行中の衝突や現示切替時の安全性までは判定できない。
- **`7-4-1-nb`** では、全7交差点で現示3・4を除く15現示に競合があった。試しに `--lefthand` で再変換すると指摘は0件になった。元の全18ファイルは `trafReg="RIGHTHANDTRAFFIC"` であり、右折分岐の配置と通行側の意図は研究室で確認する。確認前はこのレイアウトを比較対象から外す。ほかの道路網を含め、一律に左側通行に変更しない。

### 車を走らせた結果

[単独交差点](../layout/1-intersection/1-4-1/)で、4方向から左折・直進・右折を各1台、合計12台発生させた。乱数シード1、内部刻み1秒、制御間隔2秒、実行時間200秒で、TraCI から信号を設定して読み戻した。

| 信号操作 | 出発 | 経路終端に到着 | 終了時に網内 | 強制移動開始 | 衝突検知 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 全赤を維持 | 12 | 0 | 12 | 0 | 0 |
| 最初の30秒は全赤、現示1〜4を各30秒、間は全赤2秒、最後は全赤 | 12 | 12 | 0 | 0 | 0 |

信号計画をファイルで与えた場合にも到着数は同じだった。ファイル方式では全赤のみの計画で青がない警告、切替時に黄がない警告が出た。この試験は信号操作と経路の疎通確認用で、現行制御器の遷移規則や `balanced_800` の交通量は再現していない。到着台数も交差点の流出台数とは計測位置が異なる。

## 3. 実験条件をそろえるための作業

[現在の設定](../config/config.yaml)は `7-4-1`、`balanced_800`、500秒、2秒刻み、DRL の判断間隔は5ステップ。次の違いを解消してから、実需要での比較に進む。

| 項目 | 見つかった差と対応案 |
| --- | --- |
| 流入量・経路 | `1-4-1` の `.inpx` の初期値は各700台/時だが、[balanced_800.csv](../layout/1-intersection/1-4-1/link_input_tags/balanced_800.csv) は各800台/時。[Network](../objects/network.py) は実行時に `Volume(1)` と `RelFlow(1)` を上書きする。SUMO でも CSV から流入を生成し、[同交差点の指定](../layout/1-intersection/1-4-1/intersection_turn_ratio_tags.csv)と[テンプレート2](../config/meta/turn_ratio/turn_ratio_4.csv)に従い左折・直進・右折を 3：1：1 にする。多交差点では通過先ごとに分岐を選び、網外までの経路を作る |
| 速度・位置 | 変換した全18件の通常車線の `speed` は 13.89 m/s（約50 km/h）。[単独交差点の roads.csv](../layout/1-intersection/1-4-1/roads.csv) の `max_speed` は60 km/h。Vissim の希望速度分布と実際の自由走行速度も調べて設定する。[TraCI の車速](https://sumo.dlr.de/docs/TraCI/Vehicle_Value_Retrieval.html)は3.6倍して km/h に変換し、車線始点からの位置は分割区間を加味して元リンク上に戻す |
| 進路・車両 | [Link](../objects/links.py) が読む ID、位置、車長、待ち判定、速度、車線、経路、次リンクを復元する。SUMO の経路と現在位置から分岐の先の流出道路を探し、[NetworkBuilder](../objects/network_builder.py) と同じ道路順で `route_id` を決める。経路決定点より前の未決定車は `0` とし、SUMO の既知の将来経路を先に見せない |
| 時刻・信号 | [Simulation](../objects/simulation.py) は通常、開始後1秒で全赤を設定し、以降2秒ずつ進める。[SignalGroup](../objects/signal_controllers.py) は前の要求色が赤で次が青のグループだけ、最初の1ステップを赤にする。再現試験の一律全赤とは異なる。要求現示と実際の各色を別々に記録し、初回・継続青・切替を照合する。SUMO の [`G` と `g` の優先関係](https://sumo.dlr.de/docs/Simulation/Traffic_Lights.html)も確認する |
| 感知器・流出量 | [DataCollection](../objects/data_collections.py) の `Vehs(Current, Last, All)` に対応させる。流入点・進路別通過点を特定し、[E1 検出器](https://sumo.dlr.de/docs/TraCI/Induction_Loop_Value_Retrieval.html)や車両 ID の通過記録で集計する。内部1秒刻みなら直近1回の台数だけを使わず、2回分を合計する。窓の始点と、流率計算で使う60秒の履歴もそろえる |
| 待ち行列 | 車両別の `InQueue` と [`QLen(Current, Last)`](../objects/queue_counters.py)（m）は別に扱う。単独交差点の `.inpx` には開始5・終了10 km/h、最大車間20 m、最大長500 m、隣接車線考慮ありの設定がある。[SUMO の E2](https://sumo.dlr.de/docs/Simulation/Output/Lanearea_Detectors_%28E2%29.html) は速度・時間・車間のしきい値で判定する。状態を保持した独自集計も候補とし、停止台数をそのまま列長に使わない |
| 遅れ | [`VehDelay(Current, Last, All)`](../objects/delay_measurements.py) は経路別の計測区間に紐づく。SUMO の [TripInfo の timeLoss](https://sumo.dlr.de/docs/Simulation/Output/TripInfo.html) は走行全体で理想速度を下回って失った時間。比較用には同じ始終点で区間所要時間と自由走行時との差を計算し、通過車ゼロの区間と未到着車の扱いを明示する |

## 4. このリポジトリへの導入案

### どこを変更するか

[main.py](../main.py) は [Vissim](../objects/vissim.py) を起動し、`win32com.client` を読み込む。[SimulatorPort](../objects/simulator_port.py) は既にあるが、`get_network`、`get_child`、`read_attributes` などは COM のオブジェクトや属性名を前提としている。`FakeAdapter` はテスト用で車両の走行を計算しない。Vissim と SUMO の両方を残す場合、次の分け方を推奨する。

1. **起動と終了**　新設する `simulation.backend` で `vissim` と `sumo` を選択する。省略時は従来の Vissim とし、COM の import をその分岐内に閉じる。SUMO のエピソード開始時に車両、信号履歴、感知器集計を初期化し、学習状態だけ引き継ぐ。
2. **道路網の構築**　Vissim の接続情報は既存の [NetworkBuilder](../objects/network_builder.py) で読む。SUMO 用には変換済みネットワークと CSV から道路、進路、信号グループ、計測点の対応表を構築する。未対応・重複があれば開始前に対象 ID を表示して止める。
3. **制御ループ**　エンジンごとに「車両・計測値を取得」「信号色を反映」「指定時刻まで進める」を実装する。[Network.update](../objects/network.py) は毎回キュー・遅れ・感知器も読むため、初期試作では必要な観測だけを使う独立ループが小さい。未実装指標は欠測扱いにする。
4. **保存と分析**　`data/drl` の学習再開先と `data/performance_metrics` の結果をエンジン別に分け、[分析側](analysis-plan.md)でも区別する。エンジン名、版、変換オプション、道路網・需要の版、シード、時間刻み、指標定義を保存する。既存の Vissim 用重みを SUMO 学習で上書きしない。

### 試す順序と判定基準

| 順序 | 試す内容 | 次に進む条件 |
| --- | --- | --- |
| 1 | `1-4-1` で固定現示、次に [Max-Pressure](../objects/max_pressure.py) の `count_type: all` を試す。現行設定は4現示、5ステップごとに判断 | 12進路の通過、信号ログ、出発・到着・残存台数の収支が合う。同じ進路別台数を与えたとき既存関数と同じ現示になる |
| 2 | `7-4-1` で右左折率を変え、接続のある `9-4-1-c-3` で下流混雑を試す。[SCOOT](../objects/scoot_controllers.py) に上流感知器の台数を渡す | 交差点別の流入・流出、下流負荷、感知器から停止線までの移動時間、オフセット調整を追跡できる |
| 3 | [MPC](../objects/new_mpc_controllers.py) の車線・分岐・停止線位置と、[旧 SCOOT](../objects/scoot_legacy_controllers.py) の待ち行列・流率を検証する | 同じ車両配置を入力して、車線別の並び、待ち判定、制御器の入力値が一致する |
| 4 | [DRL](../objects/local_agents.py) の観測、[報酬](../objects/rewards.py)、行動と現示の対応を確認し、短い学習と再開を試す | 固定した観測例でテンソル形状・単位・進路順・報酬が一致する。エピソード間に車両や履歴が残らず、専用の保存先から再開できる |

**研究室で最初に取る比較データ**は、同じ固定信号計画を用いた `1-4-1` の低需要・高需要（例として `balanced_500` と `balanced_800`）の記録がよい。速度分布、青開始後の発進間隔、実流入、進路別流出、列長、区間所要時間、終了時残存台数を保存する。過飽和時は網に入れなかった車も数える。

両エンジンで同じ乱数シードを指定しても同じ到着列になる保証はない。可能なら出発予定時刻と経路を共通ファイルに固定する。複数シードで初期区間の扱いと評価窓をそろえ、調整に使わない条件でも平均・ばらつきと手法の順位を確認する。許容差は Vissim の反復実験のばらつきと研究で識別したい効果量から事前に決める。差が大きければ、SUMO で候補を絞り、最終比較を Vissim で行う。

## 付録　Windows で単独交差点の試験を再現する

Python 3.11 と `uv` が使える PC で、リポジトリのルートから以下を PowerShell で実行する。[SUMO の配布パッケージ](https://pypi.org/project/eclipse-sumo/1.25.0/)と TraCI を一時環境に読み込み、変換結果と経路ファイルは一時ディレクトリに作る。初回はパッケージのダウンロードが必要で、実行中は Python と SUMO 間のローカル通信が必要になる。プロジェクトの依存関係や元の `.inpx` は変更しない。

以下の進路と信号グループの配列は **SUMO 1.25.0、`1-4-1`、記載の変換オプション専用**。別の条件では第2節の方法で対応を取り直す。

```powershell
@'
import csv, subprocess, tempfile
import traci
from pathlib import Path

src = Path("layout/1-intersection/1-4-1/vissim/network.inpx")
with open("config/meta/phases/phases_4.csv", encoding="utf-8-sig") as f:
    phases = {int(r["id"]): {int(r[f"signal_group{i}"]) for i in range(1, 5)}
              for r in csv.DictReader(f)}
# Incoming link, right branch, exits (left, straight, right)
arms = [(5, 11, (2, 6, 3)), (4, 10, (6, 3, 7)),
        (8, 12, (3, 7, 2)), (1, 9, (7, 2, 6))]
sg = [5, 4, 9, 8, 7, 12, 11, 10, 3, 2, 1, 6]  # linkIndex -> group
with tempfile.TemporaryDirectory() as d:
    net, rou = Path(d)/"a.net.xml", Path(d)/"a.rou.xml"
    subprocess.run(["netconvert", "--vissim-file", str(src), "--tls.set", "1",
                    "-o", str(net)], check=True)
    with rou.open("w") as f:
        print("<routes>", file=f)
        for j in range(3):
            for a, b, exits in arms:
                via = b if j == 2 else f"{a}[1]"
                print(f'<vehicle id="v{a}_{j}" depart="{4*j}">'
                      f'<route edges="{a}[0] {via} {exits[j]}"/></vehicle>', file=f)
        print("</routes>", file=f)
    for control in (False, True):
        traci.start(["sumo", "-n", str(net), "-r", str(rou), "--seed", "1",
                     "--step-length", "1", "--no-step-log", "--collision.check-junctions",
                     "--collision.action", "warn"], numRetries=5)
        try:
            tls = traci.trafficlight
            assert len(tls.getControlledLinks("1")) == 12
            dep = arr = tele = coll = 0
            for t in range(200):
                if t % 2 == 0:
                    k = (t - 30) // 32
                    green = phases[k+1] if control and 0 <= k < 4 and (t-30)%32 < 30 else set()
                    state = "".join("G" if g in green else "r" for g in sg)
                    tls.setRedYellowGreenState("1", state)
                    assert tls.getRedYellowGreenState("1") == state
                traci.simulationStep()
                dep += traci.simulation.getDepartedNumber()
                arr += traci.simulation.getArrivedNumber()
                tele += traci.simulation.getStartingTeleportNumber()
                coll += traci.simulation.getCollidingVehiclesNumber()
            print(control, dep, arr, traci.vehicle.getIDCount(), tele, coll)
        finally:
            traci.close()
'@ | uv run --no-project --python 3.11 --with eclipse-sumo==1.25.0 --with traci==1.25.0 python -
```

出力列は順に、現示切替の有無、出発台数、到着台数、網内台数、強制移動開始台数、各ステップの衝突車両数の累計。今回の結果は次のとおり。

```text
False 12 0 12 0 0
True 12 12 0 0 0
```
