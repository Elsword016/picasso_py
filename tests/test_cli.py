"""End-to-end tests for the picasso-unmix CLI."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from picasso_py.cli import main
from picasso_py.io import load_multichannel_tiff, save_multichannel_tiff


def test_cli_end_to_end_4channel(tmp_path: Path) -> None:
    yy, xx = np.mgrid[0:64, 0:64]
    pure = np.stack(
        [
            np.exp(-((yy - 16) ** 2 + (xx - 16) ** 2) / 40.0),
            np.exp(-((yy - 16) ** 2 + (xx - 48) ** 2) / 40.0),
            np.exp(-((yy - 48) ** 2 + (xx - 16) ** 2) / 40.0),
            np.exp(-((yy - 48) ** 2 + (xx - 48) ** 2) / 40.0),
        ],
        axis=0,
    )
    mixing = np.array(
        [
            [1.0, 0.3, 0.0, 0.0],
            [0.2, 1.0, 0.25, 0.0],
            [0.0, 0.15, 1.0, 0.3],
            [0.0, 0.0, 0.2, 1.0],
        ]
    )
    mixed = np.moveaxis((mixing @ pure.reshape(4, -1)).reshape(4, 64, 64), 0, -1)

    in_tif = tmp_path / "four_color.tif"
    out_tif = tmp_path / "four_color_out.tif"
    mat_csv = tmp_path / "umm.csv"
    cmp_png = tmp_path / "comparison.png"
    conv_png = tmp_path / "convergence.png"

    save_multichannel_tiff(in_tif, mixed, bit_depth=16)

    rc = main(
        [
            str(in_tif),
            "-o",
            str(out_tif),
            "--bin-factor",
            "4",
            "--max-iter",
            "15",
            "--q-n",
            "50",
            "--save-matrix",
            str(mat_csv),
            "--save-comparison",
            str(cmp_png),
            "--save-convergence",
            str(conv_png),
            "--channel-names",
            "A",
            "B",
            "C",
            "D",
        ]
    )

    assert rc == 0
    assert out_tif.is_file()
    assert mat_csv.is_file()
    assert cmp_png.is_file()
    assert conv_png.is_file()

    saved = load_multichannel_tiff(out_tif)
    assert saved.shape == (64, 64, 4)
    umm = np.loadtxt(mat_csv, delimiter=",")
    assert umm.shape == (4, 4)
