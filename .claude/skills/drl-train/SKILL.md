---
name: drl-train
description: DRL の学習計画（config/training/*.yaml）で学習を回す・様子を見る・止める・まとめる。「学習を始めて」「学習の様子は？」「学習止めて」「学習結果をまとめて」のように，数十〜数百エピソードの DRL の学習を任せたいときに使う。引数は start <計画...> / status [計画] / stop / report <計画>。計画を作るのは /drl-plan。
---

# /drl-train

数百エピソードの DRL の学習を，学習計画どおりに回して見張るスキル。
実際の実行は `training/` の仕組み（`python -m training`）が行い，Claude はいなくてもよい。
Claude の役目は，**始める前の確認・起動・様子を見ての判断・最後のまとめ**。

計画の書き方とコマンドは [config/training/README.md](../../../config/training/README.md)。

## 引数

| 引数 | やること |
| --- | --- |
| `start <計画> [<計画> ...]` | 確認 → 試運転 → 本番を切り離して起動。計画を複数渡すと順に回す |
| `status [<計画>]`（引数なしも） | 進み具合を見て，異常があれば原因を調べて報告 |
| `stop` | 実行中のブロックが終わったら止める |
| `report <計画>` | 終わった学習をまとめ，記録を docs に残し，データをメインに移す |

引数がなければ，学習中のものがあれば `status`，なければ何をしたいか聞く。

## 場所

- MAIN: メインの作業ディレクトリ。`git rev-parse --path-format=absolute --git-common-dir` の親。
- 学習用 worktree（以下 WT）: `<MAINの親>/simulator_drl-worktrees/train-<ラベル>`，ブランチ `train-<ラベル>`。
  ラベルは計画名（複数なら `train-<日付>` など短く）。学習が終わって `report` するまで消さない。
- 学習中のものを探すとき: `git worktree list` で `train-` の WT を探し，その `data/drl/_training/*/state.json` を見る。
- Python は WT の `.venv\Scripts\python.exe` を使う（`uv` が PATH にない PC がある。`uv sync` は
  `uv` がなければ `$env:USERPROFILE\.local\bin\uv.exe`）。以下 `py` と書く。

## start

1. **計画を確かめる。** `config/training/<計画>.yaml` が `origin/develop` にあるか確認する
   （`git show origin/develop:config/training/<計画>.yaml`）。なければ，どのブランチにあるか確認して，
   そのブランチを WT の作成元にするかユーザーに聞く。
2. **WT を作る**（CLAUDE.md の worktree の手順。`git branch --unset-upstream`，`uv sync`）。
   WT がすでにあれば，続きからの再開として扱い作り直さない。
3. **始める前の確認**（どれかが NG なら起動せず報告する）:
   - `py -m training show <計画>` が「誤りなし」。出た表と「config.yaml と違う値」をユーザーに見せる。
   - Vissim が動いていない: `Get-Process | Where-Object { $_.ProcessName -like '*vissim*' }`。
     動いていればライセンス・CPU を取り合うので，止めずにユーザーに聞く。
   - 同じ WT で `training run` が動いていない（state.json が running でプロセスが生きている）。
   - ディスクの空き: 1 計画あたり 1.5 GB 以上（リプレイバッファ最大 1 GB ＋ モデル）。
   - GPU: `py -c "import torch; print(torch.cuda.is_available())"`。False でも動くが遅いので伝える。
4. **試運転**: WT の `data/drl` に学習の保存先がまだなければ，`py -m training trial <最初の計画>` を実行する
   （Vissim で 200 秒 × 1 エピソード，数分）。失敗したらログ（出力に出るパス）の末尾を読み，原因を報告して止まる。
   再開のとき（保存先がすでにある）は飛ばす。
5. **本番を切り離して起動する。** Claude のセッションが終わっても止まらないよう，`run_in_background` ではなく
   `Start-Process` で起動する:
   ```powershell
   $wt = '<WT>'
   New-Item -ItemType Directory -Force "$wt\data\drl\_training" | Out-Null
   $p = Start-Process -FilePath "$wt\.venv\Scripts\python.exe" -WorkingDirectory $wt -WindowStyle Minimized -PassThru `
        -ArgumentList '-m','training','run','<計画1>','<計画2>' `
        -RedirectStandardOutput "$wt\data\drl\_training\run.out" -RedirectStandardError "$wt\data\drl\_training\run.err"
   $p.Id
   ```
6. 1〜2 分待ってから `py -m training status <計画>` を実行し，running でプロセスが動いていることを確かめる。
7. **報告**: WT の場所，PID，ブロック数とエピソード数，見込み時間（1 ブロック終わると status に出る），
   様子の見方。見張りを続けるなら `/loop 1h /drl-train status` を勧める。

## status

1. 学習中の計画を探し（「場所」を参照），`py -m training status <計画>` を実行する。
   複数の計画を順に回しているときは，running のもの（なければ最後に動いたもの）を見る。
2. **「気になる点」がなし**: 3〜5 行で返す（何エピソード目 / 全体，今のブロック，元の曲線と比べて同じくらいか，終わる見込み）。
   `/loop` の中で呼ばれたときは，これだけで終える。
3. **気になる点があるとき**は原因を調べる:
   - `data/drl/_training/<計画>/runner.log` の末尾と，最新の `logs/block_XX_tryN.log` の末尾（Traceback，`ErrorCode`。
     エラーコードの意味は [docs/todo/error-codes.md](../../../docs/todo/error-codes.md)）。
   - `run.err` の末尾。
   - 「プロセスがない」: PC の再起動・強制終了など。同じ `start` の手順 5 で起動し直せば続きから始まる。
     **ユーザーに確認してから**起動し直す（start のときに「止まったら自動で再開してよい」と言われていれば確認せず再開し，そう報告する）。
   - 「報酬がかなり低い」: 1 ブロックだけなら seed のぶれのこともある。続けて 2 ブロック以上低い，
     または NaN なら，学習が壊れている可能性が高いので `stop` を勧める。
   - 「失敗で止まった」: 保存先が変わった（設定がずれた）・レイアウトが計画と違う・進まない実行が続いた，のどれか。
     メッセージとログから原因を書き，直し方を提案する。コードは直さない。
4. `/loop` の中で異常を見つけたら，PushNotification で一言知らせる（使えるとき）。

## stop

`py -m training stop` を実行する（WT で）。実行中のブロック（最大 10 エピソード）が終わったところで止まる。
すぐに止めたいと言われたら，`state.json` の `pid` のプロセスと，その子の `python main.py`・Vissim を止める
（自分が起動したものに限る。止める前に PID を見せて確認する）。強制終了したブロックは次の `start` で頭からやり直しではなく，
学習済みのエピソードの続きから始まる。

## report

学習が `finished` になってから行う（途中なら，途中までのまとめにするか聞く）。

1. `py -m training status <計画> --all` と `py -m training plot <計画>` を実行し，図を見て学習曲線を元と比べる。
2. **記録を docs に残す**（WT のブランチ `train-<ラベル>` で）:
   - `docs/todo/drl-training/<計画名>/` に `session.csv`（`data/drl/<保存先>/session/session.csv`），
     `config.yaml`（`data/drl/<保存先>/config.yaml`），`curve.png`，計画ファイルのコピーを置く。
   - [docs/todo/drl-training-record.md](../../../docs/todo/drl-training-record.md) に「学習し直した結果」の節を足す:
     日付，計画名，保存先，元との違い（計画の description に書いたことなど），学習曲線の比べた結果。
   - `exp: <計画名>で<N>エピソード学習した記録を保存` でコミットし，CLAUDE.md の手順で develop にマージして push する。
3. **データをメインに移す**: WT の `data/drl/simulator_*/`（`config.yaml` と使った `config_*`）と `_training/<計画名>/`，
   `_snapshots/<計画名>/` を，MAIN の `data/drl/` の同じ相対パスにコピーする。
   - MAIN に同じパスがあれば上書きしない。`data/drl/_incoming/<ラベル>/` に置いて報告する
     （保存先の番号は設定ごとの連番なので，MAIN 側の `simulator_*/config.yaml`・`config_*/config.yaml` と中身が一致する番号に入れる。
     一致するものがなければ空き番号にする。迷ったらユーザーに聞く）。
   - コピー後，ファイル数とサイズが一致することを確かめる。
4. 計画をすべて report し，コピーを確かめたら，WT とブランチを消す。
5. **報告**: 学習曲線の比較の結論（2〜3 文），図のパス，MAIN での保存先，docs のコミット。

## やってはいけないこと

- MAIN で学習を回さない（`config.yaml` が書き換わる）。MAIN の `config/config.yaml` を触らない。
- 学習の途中で計画の `overrides` を書き換えない（別のモデルになる）。変えたいと言われたら，その影響を説明する。
- コード（`objects/`, `libs/`, `training/` など）を直さない。直す必要があれば，原因と提案を報告する。
- 自分が起動したもの以外のプロセスを止めない。
- `data/` の大きなファイル（buffer の `.h5`，モデル）を読まない。見るのは `session.csv`，`state.json`，ログ。
