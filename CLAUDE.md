# CLAUDE.md

このファイルは Claude Code がこのリポジトリで作業する際のガイドです。

## プロジェクト概要

PTV Vissim（COM API 経由）を用いた信号機制御シミュレーター。
以下の制御手法を切り替えて比較評価できる。

- `drl`  : 深層強化学習（Ape-X ベースの DQN 系，PyTorch）
- `mpc`  : モデル予測制御
- `scoot`: SCOOT（公開文献に沿って再現したもの。上流の感知器の台数だけを使い，Split・Offset・Cycle を調整する）
- `scoot_legacy`: 以前の SCOOT 風の適応制御（過去の結果と比べるために残している）
- `max_pressure`: Max-Pressure 制御（Varaiya 2013。各交差点で上流と下流の車両数の差が最大のフェーズを選ぶ）

<!-- TODO: 研究の目的・評価指標（遅延，待ち台数など）を 1〜2 行で追記 -->

## 実行環境

- OS: Windows（Vissim と `win32com` が必須。Linux/Mac では動かない）
- Python: 3.11（`.python-version`）。パッケージ管理は uv（`pyproject.toml` / `uv.lock`，仮想環境は `.venv/`）
- Vissim のバージョン: PTV Vissim 2021（2021.00-13）。COM の ProgID は `VISSIM.Vissim-64.2100`
- GPU: あれば CUDA を使用（`torch.cuda.is_available()` で自動判定）。torch は CUDA 12.6 版（cu126）を PyTorch の index から取得

```bash
uv sync
```

- 依存の追加・削除は `uv add` / `uv remove` で行い，`pyproject.toml` と `uv.lock` を一緒にコミットする（`pip install` は使わない）。

## 実行方法

```bash
uv run main.py
```

設定はすべて [config/config.yaml](config/config.yaml) で行う。主な項目:

- `simulator.control_method`: `drl` / `mpc` / `scoot` / `scoot_legacy` / `max_pressure`
- `simulator.layout_name`: レイアウトのディレクトリ名（例: `9-4-1-c-3`）。`layout/` 以下から名前で探すので，グループのディレクトリは書かない
- `simulator.inflow_name`: 流入パターン名（例: `balanced_800`）
- `simulator.max_workers`: 並列実行数
- `drl.simulation_type`: `train` / `test`

## 実装の計画（必須）

コードを書く作業は，**実装に取り掛かる前に計画を作り，ユーザーの確認を取ってから始める。** 手順と雛形はスキル `impl-plan`（[.claude/skills/impl-plan/](.claude/skills/impl-plan/SKILL.md)）にある。

- 計画は `docs/design/<名前>.md` に書き，[docs/design/README.md](docs/design/README.md) の一覧に足す。目的・現状と問題点・設計・方針・決めることを書く。
- **マイルストンのチェックボックスは，方針ごとにその説明のすぐ下に置く**（最後にまとめない）。
- 実装は計画のチェックボックスを上から順に進め，**1 つ終わるたびにチェックを付ける。** 方針や設計を変えるときは，先に計画を直してから実装を変える。
- 計画が要らないもの: typo・文言の修正，数行で終わる明らかな修正，`config.yaml` などの設定値だけの変更，ドキュメントだけの変更，実験の実行と結果の保存。迷ったら計画を作る。

## テスト

テストは pytest で書く（`tests/`）。導入の計画と今後の段階は [docs/todo/testing-plan.md](docs/todo/testing-plan.md) を参照。

```bash
uv run pytest                 # 普段のテスト（Vissim 不要，数秒で終わる）
uv run pytest -m vissim       # Vissim が必要なテスト（手動で実行）
uv run pytest -m "vissim or not vissim"   # すべて
uv run pytest --update-snapshots          # 特性テストの期待値（tests/fixtures/snapshots/）を作り直す
```

- コミット前に `uv run pytest` を通す。
- バグを直すときは，先にそのバグを再現するテストを書く。
- 新しい報酬・状態量・制御ロジックは，計算部分を関数にしてテストから書く（TDD）。
- 既存コードの「今の挙動」を記録するテスト（特性テスト）は，正しいかどうかわからない挙動もそのまま期待値にする。挙動を直すときにテストも書き換える。
- 上位オブジェクト（`config`, `master_agent` など）が必要なクラスは，[tests/fakes/stubs.py](tests/fakes/stubs.py) のスタブに必要な属性だけを持たせて渡す。交差点 1 つ分の道路・リンク・車両データは [tests/fakes/intersection.py](tests/fakes/intersection.py)，コンストラクタを通さない `LocalAgent` は [tests/fakes/local_agent.py](tests/fakes/local_agent.py) で作る。
- 特性テストの期待値は `snapshot` fixture（`snapshot.assert_match('名前', value)`）で `tests/fixtures/snapshots/` に保存して比べる。
- テストは CPU で動かし，乱数は [tests/conftest.py](tests/conftest.py) で毎回固定する。ファイルを書き出すクラスは pytest の `tmp_path` に出す。`data/` の実験結果は使わない。
- Vissim のスモークテスト（[tests/vissim/test_smoke.py](tests/vissim/test_smoke.py)）は，`7-4-1` で `drl`（test，学習済みモデル `data/drl/simulator_1/config_3`）/ `mpc` / `scoot` を 100 秒ずつ並列に回す（全体で 5 分程度）。設定・レイアウト・結果は `tmp_path` に作るので，`config.yaml` や `data/` は変わらない。
- シミュレーションの挙動に影響しうる変更をするときは，作業を始める前に before の結果を作り，変更後に比べる。

```bash
uv run pytest -m vissim tests/vissim --smoke-save=<dir>       # 変更前: 結果を保存
uv run pytest -m vissim tests/vissim --smoke-baseline=<dir>   # 変更後: 保存した結果と比べる
```

- Vissim が必要なテストには `@pytest.mark.vissim`，数分以上かかるテストには `@pytest.mark.slow` を付ける（普段は実行されない）。
- 動作確認やテストのために Vissim でシミュレーションを回すときは，`simulator.simulation_time` を 200 秒程度に短くする（既定値は本番の実験用）。テスト用に変えた `config.yaml` の値はコミットしない。
- 期待値（スナップショット）を作り直すコミットは，コードの変更と分け，理由を本文に書く。

## ディレクトリ構成

| パス | 内容 |
| --- | --- |
| `main.py` | エントリポイント。`objects.vissim.Vissim` を生成して `run()` |
| `config/` | `config.yaml`（実験設定），`figure_config.yaml`（図の体裁），`meta/`（フェーズ・右左折率の定義） |
| `libs/` | 共通基盤（`Common`, `Object`, `Container`, `Executor`, `SharedResources` など） |
| `objects/` | シミュレーション要素（交差点・道路・リンク・信号）と制御器（DRL エージェント，MPC，SCOOT，Max-Pressure） |
| `objects/neural_networks/` | DRL のネットワーク定義（`apex/`） |
| `layout/<グループ>/<name>/` | 道路網ごと。Vissim のファイルは `vissim/`，その上に CSV（`roads.csv` など）。構成と一覧は [layout/README.md](layout/README.md) |
| `data/` | 実験結果・学習データ（`data/drl`, `data/performance_metrics` は git 管理外） |
| `training/` | DRL の学習計画（`config/training/*.yaml`）をブロックごとに実行・見張る仕組み。`uv run python -m training show / trial / run / status / plot / stop`。書き方は [config/training/README.md](config/training/README.md) |
| `analysis/` | 結果の集計・可視化の新しい仕組み（作成中。設計と移行の段階は [docs/todo/analysis-plan.md](docs/todo/analysis-plan.md)）。手法の定義は `config/analysis/methods.yaml`，図・表の組み合わせはレポート `config/analysis/reports/*.yaml`。`uv run python -m analysis run <レポート>` で作り，`data/analysis/reports/<レポート>/` に出す |
| `misc/analysis/` | 結果の集計・可視化スクリプト（各ディレクトリに `config.yaml` とスクリプト。`analysis/` への移行が終わるまで残す） |
| `results/plots/` | 出力図 |
| `docs/` | 開発の文書。`todo/`（計画・作業メモ），`design/`（実装前の設計方針とマイルストーン），`operations/`（運用の手順）。構成は [docs/README.md](docs/README.md) |
| `tests/` | pytest のテスト（`unit/`, `integration/`, `vissim/`，スタブは `fakes/`，小さな入力データは `fixtures/`） |
| `.claude/agents/` | Claude Code のサブエージェント定義（`experiment-runner`: 実験の実行と分析を裏で行う） |
| `.claude/skills/` | Claude Code のスキル（`impl-plan`: 実装の計画を作ってチェックしながら実装する，`drl-plan`: 学習計画を会話で作る，`drl-train`: 学習計画で学習を回して見張る） |

### レイアウト名の命名規則

```
<交差点数>-<1 交差点あたりの道路数>-<道路 type>[-c-<右左折率 ID>][-sb | -nb]
```

| 部分 | 意味 |
| --- | --- |
| 交差点数 | 道路網に含まれる交差点の数 |
| 道路数 | 3: 三差路，4: 十字路，5: 五差路 |
| 道路 type | `roads.csv` の `type`。1: 分岐前 1 車線・分岐後 2 車線，2: 分岐前 2 車線・分岐後 3 車線，3: 分岐なし |
| `c-<ID>` | 全交差点で使う右左折率テンプレートの ID（`config/meta/turn_ratio/turn_ratio_<道路数>.csv` の `id`） |
| `-sb` | short branch。右折分岐を短くした版（30 m。通常は 50 m） |
| `-nb` | no branch。右折分岐がない版 |

例: `9-4-1-c-3-sb` は，9 交差点・十字路・type 1 の道路で，右左折率テンプレート 3（直進が多い），右折分岐が短い版。

## コード規約

- クラスは `libs/common.py` の `Common` を継承する。属性アクセスは `obj.get('name')` / `obj.set('name', value)` を使う。
- 同種オブジェクトの集合は `Container` を継承し，`elements` 辞書で管理する（例: `Intersections` と `Intersection`）。
- メソッド名は camelCase（例: `_initProps`, `getKeys`）。
- 並列処理は `Executor`（`ThreadPoolExecutor`）経由で `submit` / `wait` する。
- 新しい設定値は `config.yaml` に追加し，コード内にハードコードしない。
- コメントは日本語・英語どちらでも可。<!-- TODO: 方針があれば -->

## ブランチ運用

```
main ─────────●────────────────●──── 安定版（実験に使える状態）
               \              /
develop ────────●──●──●──●───●────── 開発の統合先
                 \    /  \  /
feature           ●──●    ●●         <Issue番号>-<説明（-区切り）>
```

| ブランチ | 役割 | 作成元 | マージ先 |
| --- | --- | --- | --- |
| `main` | 安定版。直接コミットしない | - | - |
| `develop` | 開発の統合先。直接コミットせず，作業ブランチをマージする | `main` | `main` |
| `<Issue番号>-<説明>` | 機能追加・修正・実験 | `develop` | `develop` |
| `hotfix-<説明（-区切り）>` | main の緊急修正 | `main` | `main` と `develop` |

- 作業ブランチ名は `<Issue番号>-<説明>` とし，説明は英小文字の単語を `-` でつなぐ（例: `143-add-reward-type`）。Issue がない場合は番号を省略する（例: `update-branch-naming`）。
- 作業ブランチ → `develop` へは，Pull Request を作らずにローカルでマージして push してよい（Claude も確認なしで実施してよい）。
- `develop` が安定したら `develop` → `main` へ，Pull Request を作らずにローカルでマージして push してよい。ただし Claude は実施前に必ずユーザーの確認を取る。
- `main` と `develop` で直接作業しない。作業を始める前に必ずブランチを切る。

### worktree での作業

- Claude は作業を始めるとき，メインの作業ディレクトリ（`simulator_drl/`）でブランチを切り替えず，**worktree を作ってその中でブランチを切って作業する**。複数のエージェントが同時に作業しても変更が混ざらないようにするため。
- worktree は `../simulator_drl-worktrees/<ブランチ名>` に作る。
- メインの作業ディレクトリにある未コミットの変更（ユーザーや他のエージェントの作業中のもの）には触らない。
- 新しい worktree では最初に `uv sync` を実行する（`.venv/` は worktree ごとに別）。
- `data/drl` などの git 管理外ファイルは worktree にはコピーされない。必要ならユーザーに確認する。
- 同じブランチは複数の worktree で同時にチェックアウトできない。`develop` へのマージは，下の手順のように作業用の worktree でデタッチして行う。
- `develop` への push が終わったら worktree とブランチを削除する。

```bash
# 作業開始（メインの作業ディレクトリで実行）
git fetch origin
git worktree add ../simulator_drl-worktrees/143-add-reward-type -b 143-add-reward-type origin/develop
cd ../simulator_drl-worktrees/143-add-reward-type
git branch --unset-upstream
uv sync

# 作業完了後，developへ取り込んでpush（worktree の中で実行）
git fetch origin
git switch --detach origin/develop
git merge 143-add-reward-type
git push origin HEAD:develop

# 後片付け（メインの作業ディレクトリで実行）
git worktree remove ../simulator_drl-worktrees/143-add-reward-type
git branch -d 143-add-reward-type
```

### main への取り込み

```bash
# developが安定したらmainへ取り込んでpush（Claudeはユーザーの確認後に実施）
git switch main
git pull origin main
git merge develop
git push origin main
```

## コミット規約

### 形式

```
<type>(#<Issue番号>): <要約>

<本文（任意）: 何を・なぜ変えたか>
```

- 要約は日本語で簡潔に（50文字程度まで），末尾に句点を付けない。
- Issue 番号はブランチ名の番号と同じものを付ける。Issue がない場合は `(#<番号>)` を省略する。
- 1 コミット 1 目的。コードの変更と実験結果の保存は別コミットにする。

### type 一覧

| type | 用途 |
| --- | --- |
| `feat` | 新機能（新しい制御手法・報酬・状態量・レイアウトなど） |
| `fix` | バグ修正 |
| `refactor` | 挙動を変えないコード整理 |
| `config` | `config/` 以下の設定変更 |
| `exp` | 実験結果・学習経過の保存（`data/`, `results/`） |
| `analysis` | `analysis/`・`misc/analysis/` の集計・可視化スクリプト |
| `test` | `tests/` のテストの追加・修正 |
| `layout` | `layout/` 以下の道路網の追加・変更 |
| `docs` | README・CLAUDE.md などのドキュメント |
| `chore` | 依存関係・`.gitignore` などその他 |

### 例

```
feat(#143): 報酬にthroughputタイプを追加
fix(#144): 車両がいないときにMPCの最適化が失敗する問題を修正
exp(#135): balanced_800で40エピソード学習した結果を保存
test(#150): SumTreeのテストを追加
config(#135): 学習率を1e-5に変更
docs: CLAUDE.mdを追加
```

## 注意事項

- Vissim の COM 呼び出しは重いので，ループ内での不要な呼び出しを避ける。
- `layout/` 内の `.inpx` / `.layx` は Vissim で編集するファイル。手で書き換えない。
- レイアウトを追加・変更したら [layout/README.md](layout/README.md) の一覧も直す。レイアウト名は `layout/` 全体で重ならないようにする。
- `data/` 以下の大量の結果ファイルは読み込まない・変更しない。
- `.venv/` は触らない（中身は `uv sync` で作り直す）。

<!-- TODO: その他，よくハマる点・やってほしくないことを追記 -->
