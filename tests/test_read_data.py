import pandas as pd
import pytest

from pyirr import read_data


def test_photo_is_a_list_of_two_rating_tables(photo):
    assert len(photo) == 2
    for frame in photo:
        assert frame.shape == (5, 3)
        assert list(frame.columns) == [0, 1, 2]
        assert (frame.dtypes == "float64").all()
    # Janson and Olsson (2001), Table 1, as in irr's iota help page: weights, then heights.
    assert photo[0].to_numpy().tolist() == [[71, 74, 76], [73, 80, 80], [86, 101, 93], [59, 62, 66], [71, 83, 77]]
    assert photo[1].to_numpy().tolist() == [
        [166, 171, 171],
        [160, 170, 165],
        [187, 174, 185],
        [161, 163, 162],
        [172, 182, 181],
    ]


@pytest.mark.parametrize("name", ["anxiety", "diagnoses", "gonio", "nmm", "video", "vision"])
def test_csv_datasets_load_as_frames(name):
    assert isinstance(read_data(name), pd.DataFrame)
