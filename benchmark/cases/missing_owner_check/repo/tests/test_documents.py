import pytest

from app.documents import Document, Store, User


@pytest.fixture
def store() -> Store:
    return Store(docs={1: Document(owner="ann", title="Plan")})


def test_owner_can_delete(store: Store) -> None:
    store.delete(User("ann"), 1)
    assert 1 not in store.docs


def test_admin_can_delete(store: Store) -> None:
    store.delete(User("root", is_admin=True), 1)
    assert 1 not in store.docs


def test_others_cannot_delete(store: Store) -> None:
    with pytest.raises(PermissionError):
        store.delete(User("bob"), 1)
    assert 1 in store.docs
