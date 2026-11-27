"""Fungsi data gambar: pemuatan, pergeseran, dan augmentasi."""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


def muat_data():
    digits = load_digits()
    X = (digits.images / 16.0).astype("float32")[..., None]       # skala 0..1, bentuk (n, 8, 8, 1)
    y = digits.target
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def geser(gambar, dy, dx):
    """Geser gambar (n, 8, 8, 1) sejauh dy baris dan dx kolom; sisanya diisi 0."""
    keluar = np.zeros_like(gambar)
    h, w = gambar.shape[1], gambar.shape[2]
    ys, yd = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
    xs, xd = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
    keluar[:, yd, xd, :] = gambar[:, ys, xs, :]
    return keluar


def augmentasi_geser(gambar, label, rng, salinan=3):
    """Tambahkan salinan yang digeser acak -1, 0, atau +1 piksel. HANYA untuk data latih."""
    daftar, lab = [gambar], [label]
    for _ in range(salinan):
        baru = np.empty_like(gambar)
        for i in range(len(gambar)):
            dy, dx = rng.integers(-1, 2, size=2)
            baru[i] = geser(gambar[i:i + 1], int(dy), int(dx))[0]
        daftar.append(baru)
        lab.append(label)
    return np.concatenate(daftar), np.concatenate(lab)