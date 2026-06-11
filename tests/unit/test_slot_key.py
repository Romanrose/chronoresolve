import pytest

from chronoresolve.memory.slot_key import make_slot_key


@pytest.mark.unit
def test_make_slot_key_normalizes_case_and_space() -> None:
    assert make_slot_key(" User ", " Favorite_Food ") == "user.favorite_food"
