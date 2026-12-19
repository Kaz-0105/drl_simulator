# <タイトル>

<1〜2 文で，何を・なぜするのか。>

- 作成日: YYYY-MM-DD
- 状態: 計画中 ／ 実装中（方針 N の途中。次は〇〇）／ 完了（YYYY-MM-DD）
- ブランチ: `<Issue番号>-<説明>`（作成元 `develop` の <コミット>）
- 関連: Issue #<番号>，[関連する設計](xxx.md)，[関連するメモ](../todo/xxx.md)

## 目的

1. **<目的 1>。** <説明>
2. **<目的 2>。** <説明>

## 現状と問題点

- <今どうなっているか。関係するファイルは `path/to/file.py` のように書く。>
- <何が困るのか。>

## 設計

<全体の構成・データの流れ・クラスや関数の分け方。必要なら表や図（mermaid）を使う。>

| 変更するファイル | 変更の内容 |
| --- | --- |
| `path/to/file.py` | <内容> |

- シミュレーションの挙動への影響: あり（smoke の before/after を比べる）／なし（理由: <理由>）

## 方針とマイルストン

### 1. <方針 1>

<何をどうするか，なぜそうするか。>

- [ ] （挙動が変わりうる場合）smoke の before を保存する（`uv run pytest -m vissim tests/vissim --smoke-save=<dir>`）
- [ ] <テストを書く（失敗することを確かめる）>
- [ ] <実装する>
- [ ] `uv run pytest` が通る
- [ ] コミットする

### 2. <方針 2>

<説明>

- [ ] <項目>
- [ ] `uv run pytest` が通る
- [ ] コミットする

### N. 仕上げ

- [ ] （挙動が変わりうる場合）smoke を before と比べる（`uv run pytest -m vissim tests/vissim --smoke-baseline=<dir>`）
- [ ] ドキュメント（CLAUDE.md，README，`layout/README.md` など）を直す
- [ ] `develop` にマージして push し，worktree とブランチを削除する
- [ ] 「状態」と `docs/design/README.md` の進捗を完了にする

## 決めること

1. <決まっていないこと>（案: <案>）

## 作業記録

- YYYY-MM-DD: <計画から変えたこと・判断したことと，その理由>
