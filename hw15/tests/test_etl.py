from hw15.etl import transform


def test_transform_drops_invalid_and_duplicates():
    rows = [
        {"x1": "1", "x2": "2", "x3": "3", "label": "0"},
        {"x1": "1", "x2": "2", "x3": "3", "label": "0"},
        {"x1": "bad", "x2": "2", "x3": "3", "label": "1"},
    ]
    result = transform(rows)
    assert len(result) == 1
    assert round(cast(float, result[0]["radius"]), 5) == 3.74166


from typing import cast
