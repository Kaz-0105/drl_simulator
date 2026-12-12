"""Vissim の COM オブジェクトのふりをする小さな偽物。

本物と同じ呼び方（`AttValue` / `GetMultiAttValues` / `GetMultipleAttributes`）に，辞書で答える。
呼ばれた回数を `calls` に記録するので，COM の往復の回数もテストできる。
"""


class FakeComCollection:
    """`link.Vehs` などのコレクション。rows は {属性名: 値} の dict のリスト（Vissim が返す順）。"""

    def __init__(self, rows, key='No'):
        self.rows = [dict(row) for row in rows]
        self.key = key
        self.calls = []

    def GetMultiAttValues(self, attribute):
        self.calls.append(('GetMultiAttValues', attribute))
        return tuple((row[self.key], row[attribute]) for row in self.rows)

    def GetMultipleAttributes(self, attributes):
        self.calls.append(('GetMultipleAttributes', tuple(attributes)))
        return tuple(tuple(row[attribute] for attribute in attributes) for row in self.rows)


class FakeCom:
    """`AttValue` に辞書で答える COM オブジェクト。子のコレクションはキーワード引数で渡す。"""

    def __init__(self, attributes=None, **children):
        self.attributes = dict(attributes or {})
        self.calls = []
        for name, child in children.items():
            setattr(self, name, child)

    def AttValue(self, attribute):
        self.calls.append(('AttValue', attribute))
        return self.attributes[attribute]


class InlineExecutor:
    """`Executor` の代わり。submit したらその場で実行する（順序が決まるのでテストしやすい）。"""

    def submit(self, func, *args):
        func(*args)

    def wait(self):
        pass
