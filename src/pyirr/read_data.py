from importlib.resources import files

import pandas as pd


def read_data(name):
    """Reads sample data into DataFrame

    Parameters
    ----------
    name: str
        {"anxiety", "diagnoses", "gonio", "nmm", "photo", "video", "vision"}

    """
    data = files("pyirr") / "data"
    if name == "photo":
        with (data / "photo.p").open("rb") as file:
            return pd.read_pickle(file)
    with (data / f"{name}.csv").open("rb") as file:
        return pd.read_csv(file, index_col=0)
