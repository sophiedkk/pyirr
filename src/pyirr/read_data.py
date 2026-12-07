from importlib.resources import files
from typing import Literal, overload

import pandas as pd


@overload
def read_data(name: Literal["photo"]) -> list[pd.DataFrame]: ...
@overload
def read_data(name: Literal["anxiety", "diagnoses", "gonio", "nmm", "video", "vision"]) -> pd.DataFrame: ...


def read_data(name: str) -> pd.DataFrame | list[pd.DataFrame]:
    """Reads sample data into DataFrame

    Parameters
    ----------
    name: str
        {"anxiety", "diagnoses", "gonio", "nmm", "photo", "video", "vision"}

    """
    if name == "photo":
        return [_read_csv(f"photo_{i}") for i in (1, 2)]
    return _read_csv(name)


def _read_csv(name: str) -> pd.DataFrame:
    with (files("pyirr") / "data" / f"{name}.csv").open("rb") as file:
        frame: pd.DataFrame = pd.read_csv(file, index_col=0)
    if name.startswith("photo_"):
        frame.columns = frame.columns.astype(int)  # match the other datasets' integer rater labels
    return frame
