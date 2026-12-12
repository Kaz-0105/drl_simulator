import pytest

from libs.container import Container
from tests.fakes.stubs import StubObject


@pytest.fixture
def container():
    container = Container()
    # 追加順とキーの順をわざとずらす
    for element_id, color in [(3, 'red'), (1, 'blue'), (2, 'red')]:
        container.add(StubObject(id=element_id, color=color))
    return container


def test_add_uses_id_as_key(container):
    assert container.getKeys(container_flg=True) == [3, 1, 2]


def test_add_with_explicit_element_id():
    container = Container()
    container.add(StubObject(id=1), element_id='x')
    assert container.getKeys(container_flg=True) == ['x']
    # container_flg=False は要素の id 属性を返す
    assert container.getKeys() == [1]


def test_get_keys_sorted(container):
    assert container.getKeys(sorted_flg=True) == [1, 2, 3]
    assert container.getKeys(container_flg=True, sorted_flg=True) == [1, 2, 3]


def test_count(container):
    assert container.count() == 3


def test_getitem(container):
    assert container[2].get('id') == 2


def test_get_all_keeps_insertion_order(container):
    assert [element.get('id') for element in container.getAll()] == [3, 1, 2]


def test_get_all_sorted(container):
    assert [element.get('id') for element in container.getAll(sorted_flg=True)] == [1, 2, 3]


def test_items_sorted(container):
    assert [key for key, _ in container.items(sorted_flg=True)] == [1, 2, 3]
    assert all(key == element.get('id') for key, element in container.items(sorted_flg=True))


def test_get_multi_att_values(container):
    assert container.getMultiAttValues('color') == ['red', 'blue', 'red']


def test_find_all(container):
    found = container.findAll({'color': 'red'})
    assert sorted(element.get('id') for element in found) == [2, 3]
    assert container.findAll({'color': 'green'}) == []


def test_delete(container):
    container.delete(1)
    assert container.getKeys(container_flg=True) == [3, 2]


# --- 特性テスト: 今の挙動を記録する -------------------------------------------
# refactoring-plan.md B-5: 存在しないキーで KeyError を握りつぶしている。
# 挙動を直すときは，これらのテストを KeyError を期待する形に書き換える。

def test_getitem_missing_key_returns_none(container, capsys):
    assert container[99] is None
    assert 'Key 99 is not found in the container.' in capsys.readouterr().out


def test_delete_missing_key_does_not_raise(container, capsys):
    container.delete(99)
    assert container.count() == 3
    assert 'Key 99 is not found in the container.' in capsys.readouterr().out
