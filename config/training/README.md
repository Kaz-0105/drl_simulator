# 学習計画（DRL）

DRL を「どのレイアウト・流入で何エピソードずつ，どの順に学習するか」を書いたファイル。
`training/` の仕組み（`uv run python -m training ...`）がこれを読んで，ブロックごとに `config.yaml` を書き換えて `main.py` を実行する。

- 1 ブロック = (レイアウト, 流入, 時間) を固定した 1 回の `main.py` の実行。レイアウトは起動時に読み込むので，ブロックごとに実行し直す（ε の割り当てのずれもブロックごとに 0 に戻る）。
- 学習済みのエピソード数から続きのブロックを選ぶので，止まっても同じコマンドで続きから始まる。
- Claude Code では，会話で作るなら `/drl-plan`，回すなら `/drl-train`。

## 書き方

```yaml
name: retrain_config_4          # 計画の名前。記録は data/drl/_training/<name>/ に置く
description: |                  # 何のための学習か（記録にも残る）
  ...
reference: docs/drl-training/config_4_session.csv   # 比べる学習曲線（任意）
retries: 2                      # ブロックが進まなかったとき実行し直す回数（既定 2）
stall_hours: 2                  # status でこの時間エピソードが増えなければ知らせる（既定 2）

overrides:                      # 全ブロックで config.yaml に上書きする値（ドット区切りのキー）
  controller.drl.reward.common.gamma: 0.8
  ...

sets:
  # 組み合わせ: layouts × inflows を episodes_per_block ずつ
  - name: 7交差点
    episodes_per_block: 10
    order: layout_major         # layout_major: レイアウトが外側（既定），inflow_major: 流入が外側
    layouts: [7-4-1, 7-4-1-sb]
    inflows: [balanced_700, main-minor]
    duration_seconds: 500       # 任意。書かなければ overrides か config.yaml の値
    snapshot_after: true        # 任意。このセットが終わったらモデルを data/drl/_snapshots/<name>/ep<N>/ にコピー

  # 個別: ブロックを 1 つずつ並べる
  - name: 9交差点の長い時間
    blocks:
      - {layout: 9-4-1-c-5, inflow: balanced_800, episodes: 5, duration_seconds: 1000}
```

- エピソード番号は計画の先頭からの累計。セットは書いた順に続く。
- `controller.type: drl`，`mode: train`，`stopping`（`type: episode`，`episodes` = ブロックの最後のエピソード），`experiment.layout` / `inflow`，`config_reload_enabled: false` は自動で書く。overrides にはレイアウト・流入・stopping.episodes を書かない。
- overrides のキーは `config.yaml` にあるものだけ（打ち間違いを防ぐため，ないキーは誤りにする）。
- **学習の途中で計画の overrides を変えない。** モデルの保存先（`data/drl/simulator_*/config_*`）は設定で決まるので，ネットワーク・報酬・状態量などを変えると別のモデルになる。変わったことに気づくと実行は止まる。

## コマンド

```bash
uv run python -m training show   retrain_config_4    # ブロックの表，config.yaml と違う値，誤り
uv run python -m training trial  retrain_config_4    # 最初のブロックを 1 エピソード・200 秒だけ回す（作ったものは消す）
uv run python -m training run    retrain_config_4 retrain_config_5   # 順に実行（数日かかる）
uv run python -m training status retrain_config_4    # 進み具合，元の学習曲線との比較，気になる点
uv run python -m training plot   retrain_config_4    # 学習曲線の図（data/drl/_training/<name>/curve.png）
uv run python -m training stop                       # 実行中のブロックが終わったら止める
```

実行中は `config/config.yaml` が書き換わる（もとの内容は `config/config.yaml.training-backup`。終わる・止まる・失敗すると戻る）。学習は worktree で回し，メインの作業ディレクトリでは回さない。

## 記録（data/drl/_training/<name>/）

| ファイル | 内容 |
| --- | --- |
| `state.json` | 状態（running / finished / stopped / failed），保存先，ブロックごとの開始・終了時刻と実行回数 |
| `runner.log` | 何をいつ実行したか |
| `logs/block_XX_tryN.log` | ブロックごとの `main.py` の出力 |
| `curve.png` | `plot` の図 |
