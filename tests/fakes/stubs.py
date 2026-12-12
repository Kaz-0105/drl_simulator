"""テストで上位オブジェクトの代わりに渡すスタブ。

既存のクラスはコンストラクタで上位オブジェクトを受け取り，`upper_object.get(...)` などで値を読む。
スタブには必要な属性だけを持たせる。足りない属性があると `Common.get` が AttributeError を出すので，
テスト対象が何に依存しているかがわかる。
"""
from libs.common import Common


class StubObject(Common):
    """キーワード引数で渡した値をそのまま属性に持つスタブ。"""

    def __init__(self, **attributes):
        super().__init__()
        for name, value in attributes.items():
            self.set(name, value)


class StubConfig(StubObject):
    """`Config` の代わり。例: StubConfig(drl_info={...}, simulator_info={...})"""


class MasterAgent(StubObject):
    """`ProtoQNet` に渡す MasterAgent のスタブ。

    `ProtoQNet` はクラス名が 'MasterAgent' かどうかでエージェントの種類を判定するため，
    このスタブも同じクラス名にしている。
    """
