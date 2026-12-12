# シミュレーション環境の作成
## 仮想環境の作り方

パッケージ管理には [uv](https://docs.astral.sh/uv/) を使う．
uvが入っていない場合は，PowerShellで下記のコマンドを入力してインストールする．

```
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

ルートディレクトリにて下記のコマンドを入力．

```
uv sync
```

これにより`.venv`フォルダが作成され，`pyproject.toml`と`uv.lock`に記載されたパッケージがインストールされる．
Python本体（`.python-version`に記載のバージョン）がなければuvが自動で取得する．

シミュレーションは下記のコマンドで実行する（仮想環境の有効化は不要）．

```
uv run main.py
```

モジュールを追加・削除するときは下記のコマンドを入力．`pyproject.toml`と`uv.lock`が自動で更新されるので，両方をコミットする．

```
uv add {モジュール名}
uv remove {モジュール名}
```

torchはCUDA 11.8版をPyTorchの公式indexから取得するよう`pyproject.toml`で設定している．

## yamlファイルの作り方
以下の記事を参照するとよい．

https://qiita.com/mnoguchi/items/75fb224918f452a409cd


## Pythonのバージョンについて
3.11を使う（`.python-version`で指定）．


# シミュレーションのパラメータについて
## 道路パラメータについて
SCOOTのシミュレーション用にroads.csvにtypeカラムが存在する．
これは道路の車線数と各車線に紐づけられた進路の種類によって決まる．
現在は1と2のみが存在する．

1. type = 1
    - 車線：交差点付近で車線分岐が存在．分岐前は1車線．分岐後は2車線．
    - 進路：左車線は左折と直進．右車線は右折．
2. type = 2
    - 車線：交差点付近で車線分岐が存在．分岐前は2車線．分岐後は3車線．
    - 進路：左車線は左折と直進．真ん中の車線は直進．右車線は右折．

ただし，十字路のみ実装したので3差路と5差路は考えない．





