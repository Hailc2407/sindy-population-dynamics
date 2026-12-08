"""Experiment 4, data: download the Hudson's Bay lynx-hare pelt series and build data/lynx_hare.csv.

Output: data/raw/hudson-bay-lynx-hare.csv and data/lynx_hare.csv (columns year, hare, lynx)
"""
import common

from sindypop.lynx_hare import PeltSeries, download, parse, sha256

PROCESSED_SHA256 = "51ab3a3912b247c09e12058593abbcf5cbe65f15dd9db7f7e0d5184d655500e4"


def main() -> None:
    raw = download(common.DATA / "raw")
    path = common.DATA / "lynx_hare.csv"
    parse(raw).save(path)
    digest = sha256(path)
    if digest != PROCESSED_SHA256:
        raise ValueError(f"{path.name}: SHA-256 {digest} differs from {PROCESSED_SHA256}")
    series = PeltSeries.load(path)
    print(f"{series.year.size} years {series.year[0]:.0f}-{series.year[-1]:.0f} -> {path.relative_to(common.ROOT)}")


if __name__ == "__main__":
    main()
