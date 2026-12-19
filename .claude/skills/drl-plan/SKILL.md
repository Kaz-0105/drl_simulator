---
name: drl-plan
description: DRL の学習計画（config/training/*.yaml）を会話しながら作る・直す。「学習計画を作りたい」「config_4 を学習し直す計画を作って」「この計画に 9 交差点を足して」のように，どの設定で・どのレイアウトと流入を・何エピソードずつ・どの順に学習するかを決めたいときに使う。作った計画は /drl-train で回す。
---

# /drl-plan

会話で学習計画を作り，`config/training/<名前>.yaml` に保存するスキル。
書き方は [config/training/README.md](../../../config/training/README.md)。例は `config/training/config_1.yaml`。

## 進め方

一度に全部を聞かない。**分かっていることは埋めて案を見せ，違うところだけ直してもらう**。
引数や会話ですでに分かっている項目は聞かない。

### 1. 目的を聞く

何を学習するのか。次のどれかに当たることが多い:

- **既存のモデルを学習し直す**（例: config_4）: [docs/todo/drl-training-record.md](../../../docs/todo/drl-training-record.md) と
  `docs/todo/drl-training/<モデル>_config.yaml`，`<モデル>_session.csv` から，設定とエピソードの並びを読み取って案を作る。
  わかっていない値（記録の「わかっていないこと」）は，記録に書かれた扱いを案に入れ，その旨を description に書く。
- **新しい設定で学習する**: いまの `config/config.yaml` を出発点に，変えたい値を聞く。
- **既存の計画を直す・続きを足す**: その計画を読み，変えるところを聞く。学習中・学習済みの計画の
  `overrides` を変えると別のモデルになるので，続きを足すときは `sets` の末尾に足すだけにする。

### 2. 設定（overrides）を決める

- config.yaml の既定値と違う値は必ず書く。そのほか，結果に効く主な値（学習率・γ・報酬・状態量・探索・ネットワーク・
  `simulation.duration_seconds` / `time_step_seconds` / `max_workers` など）は，既定値と同じでも書いておく。
  あとで既定値が変わっても計画の意味が変わらないようにするため。
- キーは `config/config.yaml` を読んで正しいドット区切りの名前にする。

### 3. セット（エピソードの並び）を決める

聞くこと（分かっていれば聞かない）:

- レイアウト: `layout/<グループ>/<名前>` から選ぶ。名前の意味は CLAUDE.md の「レイアウト名の命名規則」
  （例: `-sb` は右折分岐が短い版）。似た名前の候補があれば並べて見せる。
- 流入: そのレイアウトの `link_input_tags/*.csv` の名前から選ぶ。
- 1 ブロックのエピソード数，回す順（レイアウトが外側か流入が外側か），シミュレーション時間。
- 途中のモデルを残したい切れ目があるか（`snapshot_after`）。
- 比べたい学習曲線があるか（`reference`）。学習し直しなら `docs/todo/drl-training/<モデル>_session.csv`。

不規則な並び（途中から時間を変えるなど）は `blocks:` で書く。

### 4. 案を見せて確認する

1. 作業用の worktree を作る（CLAUDE.md の手順。ブランチは `plan-<計画名>`）。
2. 計画ファイルを書き，`<WT>\.venv\Scripts\python.exe -m training show <計画名>` を実行する。
3. 出力の **ブロックの表** と **config.yaml と違う値** をそのまま見せ，「誤り」があれば直してから見せる。
   エピソード数の合計と，1 エピソードの時間がわかれば見込み時間も添える
   （元の学習の記録や前回の `state.json` から。わからなければ書かない）。
4. 直したいと言われたら直して 2〜3 をくり返す。OK をもらうまで保存しない。

### 5. 保存する

1. `config(#<Issue>): 学習計画<計画名>を追加` でコミットする（Issue がなければ番号を省く）。
   `tests/unit/training/test_plan.py` の「リポジトリの学習計画は誤りがない」を含め `uv run pytest tests/unit/training` を通す。
2. CLAUDE.md の手順で develop にマージして push し，worktree とブランチを消す（確認なしでよい）。
3. 最後に「`/drl-train start <計画名>` で回せる」と伝える。

## 決めごと

- 計画名は英小文字・数字・`_` / `-`（例: `config_1`, `gamma09_7x`）。`data/drl/_training/<計画名>/` に記録が入るので，既存の計画と重ねない。
- 学習し直しの計画では，元と違う点（不明な値をどう決めたか，時間を変えたなど）を必ず description に書く。
- 計画ファイルの中のコメントは，読む人が元の記録を見なくてもわかる程度に短く。
