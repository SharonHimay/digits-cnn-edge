import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from gambar import augmentasi_geser, geser, muat_data


def test_bentuk_data():
    X_latih, X_uji, y_latih, y_uji = muat_data()
    assert X_latih.shape == (1437, 8, 8, 1) and X_uji.shape == (360, 8, 8, 1)
    assert X_latih.min() >= 0.0 and X_latih.max() <= 1.0


def test_geser_memindahkan_piksel():
    gambar = np.zeros((1, 8, 8, 1), dtype="float32")
    gambar[0, 3, 3, 0] = 1.0
    hasil = geser(gambar, dy=0, dx=1)
    assert hasil[0, 3, 4, 0] == 1.0 and hasil[0, 3, 3, 0] == 0.0


def test_augmentasi_hanya_menambah_salinan():
    X_latih, _, y_latih, _ = muat_data()
    X_aug, y_aug = augmentasi_geser(X_latih[:10], y_latih[:10], np.random.default_rng(0), salinan=3)
    assert len(X_aug) == 40 and len(y_aug) == 40
    assert np.array_equal(X_aug[:10], X_latih[:10])             # data asli tetap utuh di awal