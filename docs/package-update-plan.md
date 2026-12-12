# パッケージ更新計画

作成日: 2026-12-12
作業ブランチ: `update-packages`

## 目的

- 依存パッケージを新しいバージョンに更新する。
- 更新後も Vissim（COM API）との接続と，GPU（CUDA）での学習が動くことを確認する。

## 前提となる環境

| 項目 | 内容 |
| --- | --- |
| GPU | NVIDIA GeForce RTX 2060 SUPER（Turing 世代，compute capability 7.5，VRAM 8GB） |
| ドライバ | 610.88（CUDA 13.3 まで対応） |
| Python | 3.11.9 |
| uv | 0.13.14 |

## 更新対象（2026-12-12 時点）

| パッケージ | 現在 | 最新 | 区分 |
| --- | --- | --- | --- |
| torch | 2.3.0+cu118 | 2.15.0 | メジャー相当（CUDA 版の変更を含む） |
| pywin32 | 310 | 312 | マイナー |
| pyyaml | 6.0.2 | 6.0.4 | パッチ |
| matplotlib | 3.10.3 | 3.11.2 | マイナー |
| scipy | 1.15.3 | 1.17.1 | マイナー |
| watchdog | 6.0.0 | 7.1.1 | **メジャー** |
| numpy | 1.26.4 | 2.4.6 | **メジャー** |
| pandas | 2.2.3 | 3.1.2 | **メジャー** |
| h5py / seaborn / sympy | — | 更新なし | — |

## 更新の順番

基本方針:

- 影響の小さいものから順に上げる。問題が出たときに原因を特定しやすくするため。
- 1 ステップごとに動作確認し，問題がなければ `chore: ...` でコミットする（`pyproject.toml` と `uv.lock` を一緒にコミットする）。
- numpy 2 と pandas 3 は互いに関係が深いので，最後にまとめて扱う。

### Step 1: 小さな更新（pyyaml, pywin32, matplotlib）

- 対象: `pyyaml==6.0.4`，`pywin32==312`，`matplotlib==3.11.2`
- 影響が小さいので一度に上げる。
- pywin32 は Vissim の COM 接続に使う。コードは `win32com.client.Dispatch('Vissim.Vissim')`（[objects/vissim.py](../objects/vissim.py) 73 行目）で，Vissim のバージョンに依存しない ProgID なので影響は小さいはず。
- 確認: [動作確認](#動作確認の手順) の A（Vissim 接続）

### Step 2: torch（CUDA 11.8 → 12.6）

- 対象: `torch==2.14.1`（cu126 版）
- `pyproject.toml` の PyTorch の index を `cu118` から `cu126` に変える。

  ```toml
  [tool.uv.sources]
  torch = { index = "pytorch-cu126" }

  [[tool.uv.index]]
  name = "pytorch-cu126"
  url = "https://download.pytorch.org/whl/cu126"
  explicit = true
  ```

- CUDA 版の選び方:
  - cu118 版の torch は 2.7.1 で終了しているため，CUDA 版の変更が必要。
  - cu126 は Turing（RTX 2060 SUPER）を含む古い世代の GPU まで対応しており，最新の torch 2.14.1 が提供されている。研究室の他の PC でも動かしやすい。
  - cu130 でも Turing は動くが，Pascal 以前の GPU が対象外になる。
  - cu132（torch 2.15.0）は Turing を含むか未確認のため，今回は見送る。
- 注意: torch 2.6 から `torch.load` の既定値が `weights_only=True` に変わった。このリポジトリの `torch.load` は以下の 4 か所で，どれも `state_dict` を読むだけなのでそのまま動く見込み。読み込みでエラーが出た場合のみ対処する。
  - [objects/master_agents.py](../objects/master_agents.py) 443, 452, 462 行目
  - [objects/bc_agent.py](../objects/bc_agent.py) 175 行目
- 確認: [動作確認](#動作確認の手順) の B（GPU）と C（学習・既存モデルの読み込み）
- **注意: 約 2〜3GB のダウンロード・展開があり，PC が重くなる。実験を回していないときに行う。**

### Step 3: scipy

- 対象: `scipy==1.17.1`
- scipy 1.17 は numpy 1.26 でも動くので，numpy より先に単独で上げられる。MPC の最適化で使っている場合は結果が変わらないか確認する。
- 確認: [動作確認](#動作確認の手順) の D（MPC）

### Step 4: watchdog（6 → 7）

- 対象: `watchdog==7.1.1`
- 使用箇所は設定ファイルの監視のみ（[config/config.py](../config/config.py)，[objects/vissim.py](../objects/vissim.py) の `Observer` と `FileSystemEventHandler`）。
- 更新前に 7.0 の変更履歴（Breaking changes）を確認する。
- 確認: シミュレーション実行中に `config.yaml` を書き換え，変更が反映されること

### Step 5: numpy 2 と pandas 3（まとめて）

- 対象: `numpy==2.4.6`，`pandas==3.1.2`
- 一番影響が大きいので最後に行う。必要に応じて別ブランチに分ける。
- 主な変更点と確認すること:
  - numpy 2: `np.float` などの廃止済みの別名は，このリポジトリでは使われていない（確認済み）。型の昇格規則（NEP 50）の変更で，数値の型や計算結果が変わることがある。
  - pandas 3: Copy-on-Write が既定になる。`df[...][...] = 値` のような連鎖代入は元の DataFrame を書き換えなくなる。文字列の列の型が既定で `str` 型になる。
  - `inplace=True` は使用箇所がある（[objects/bc_agent.py](../objects/bc_agent.py) 244–245 行目，[objects/mpc_controllers.py](../objects/mpc_controllers.py) 2765–2766 行目）。`sort_values` / `reset_index` の `inplace=True` は pandas 3 でも動くが，警告が出ないか確認する。
  - h5py・matplotlib・seaborn・scipy が numpy 2 に対応した版になっていることを `uv.lock` で確認する。
  - `misc/analysis/` の集計スクリプトも pandas を使うので，あわせて実行して確認する。
- 確認: [動作確認](#動作確認の手順) の A〜E すべて

### Step 6: 仕上げ

- `CLAUDE.md` の「torch は CUDA 11.8 版」の記述を cu126 に更新する（`docs:` コミット）。
- `develop` にマージして push する。

## 動作確認の手順

| ID | 内容 | 確認方法 |
| --- | --- | --- |
| A | Vissim 接続 | `simulator.control_method` を何か 1 つにして `uv run main.py` を短い時間で実行し，Vissim が起動してシミュレーションが進むこと |
| B | GPU | `uv run python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"` で `True` と GPU 名が出ること |
| C | DRL | `drl.simulation_type: train` で短い学習が回ること。`test` で既存の学習済みモデルを読み込めること |
| D | MPC | `control_method: mpc` で実行し，最適化が失敗しないこと |
| E | 集計 | `misc/analysis/` の主なスクリプトを実行し，図が出力されること |

## 戻し方

うまくいかない場合は，そのステップの変更を取り消して元の環境に戻す。

```bash
git restore pyproject.toml uv.lock
uv sync
```
