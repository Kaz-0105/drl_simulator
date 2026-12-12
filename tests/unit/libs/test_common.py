import pytest

from libs.common import Common


class Sample(Common):
    def __init__(self):
        super().__init__()
        self.values = {'a': [1, 2]}


def test_set_and_get():
    obj = Common()
    obj.set('x', 10)
    assert obj.get('x') == 10


def test_has():
    obj = Common()
    assert not obj.has('x')
    obj.set('x', None)
    assert obj.has('x')


def test_get_reference_returns_same_object():
    obj = Sample()
    assert obj.get('values') is obj.values


def test_get_copy_returns_deep_copy():
    obj = Sample()
    copied = obj.get('values', type='copy')

    assert copied == obj.values
    assert copied is not obj.values
    assert copied['a'] is not obj.values['a']

    copied['a'].append(3)
    assert obj.values['a'] == [1, 2]


def test_get_unknown_type_raises():
    obj = Sample()
    with pytest.raises(NotImplementedError):
        obj.get('values', type='unknown')


def test_get_missing_property_raises_attribute_error():
    obj = Sample()
    with pytest.raises(AttributeError, match="Not found property 'missing' in Sample"):
        obj.get('missing')


def test_get_property_names():
    obj = Sample()
    obj.set('x', 1)
    assert obj.getPropertyNames() == ['values', 'x']
