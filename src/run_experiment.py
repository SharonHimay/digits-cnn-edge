"""Eksperimen: MLP vs CNN kecil pada digit 8x8, termasuk ketahanan terhadap pergeseran.

Pemakaian:  python src/run_experiment.py        (sekitar 3 menit di CPU)
"""
import json
import os
import platform
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression

from gambar import augmentasi_geser, geser, muat_data
from model import bangun_cnn, bangun_mlp

ROOT = Path(__file__).resolve().parent.parent
ARAH = [(0, 1), (0, -1), (1, 0), (-1, 0)]
SEED = range(3)


def akurasi_geser(prediksi, X_uji, y_uji):
    return float(np.mean([np.mean(prediksi(geser(X_uji, dy, dx)) == y_uji) for dy, dx in ARAH]))


def ringkas(nilai):
    nilai = [float(v) for v in nilai]
    return {"nilai": [round(v, 3) for v in nilai], "rata2": round(float(np.mean(nilai)), 3),
            "std": round(float(np.std(nilai)), 3)}


def main():
    X_latih, X_uji, y_latih, y_uji = muat_data()
    print("Latih:", X_latih.shape, " Uji:", X_uji.shape)

    hasil = {}
    rata = lambda a: a.reshape(len(a), -1)

    log = LogisticRegression(max_iter=2000).fit(rata(X_latih), y_latih)
    prediksi_log = lambda g: log.predict(rata(g))
    hasil["logistik_piksel"] = {"normal": round(float(np.mean(prediksi_log(X_uji) == y_uji)), 3),
                                "digeser": round(akurasi_geser(prediksi_log, X_uji, y_uji), 3),
                                "parameter": int(log.coef_.size + log.intercept_.size)}

    konfigurasi = [("mlp", bangun_mlp, False, 30), ("cnn", bangun_cnn, False, 30),
                   ("mlp_aug", bangun_mlp, True, 15), ("cnn_aug", bangun_cnn, True, 15)]
    for nama, bangun, augmentasi, epoch in konfigurasi:
        normal, digeser = [], []
        for seed in SEED:
            X_t, y_t = X_latih, y_latih
            if augmentasi:
                X_t, y_t = augmentasi_geser(X_latih, y_latih, np.random.default_rng(seed))
            keras.utils.set_random_seed(seed)
            model = bangun()
            model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.003),
                          loss="sparse_categorical_crossentropy", metrics=["accuracy"])
            model.fit(X_t, y_t, epochs=epoch, batch_size=32, verbose=0)
            prediksi = lambda g: np.argmax(model.predict(g, verbose=0), axis=1)
            normal.append(float(np.mean(prediksi(X_uji) == y_uji)))
            digeser.append(akurasi_geser(prediksi, X_uji, y_uji))
        hasil[nama] = {"normal": ringkas(normal), "digeser": ringkas(digeser),
                       "parameter": int(model.count_params())}
        print(f"{nama:<8} normal {hasil[nama]['normal']['rata2']:.3f}  "
              f"digeser {hasil[nama]['digeser']['rata2']:.3f}  parameter {hasil[nama]['parameter']}", flush=True)

    print(f"{'logistik':<8} normal {hasil['logistik_piksel']['normal']:.3f}  "
          f"digeser {hasil['logistik_piksel']['digeser']:.3f}  parameter {hasil['logistik_piksel']['parameter']}")

    # MAC per gambar (dihitung dari arsitektur)
    hasil["mac_per_gambar"] = {"mlp": 64 * 32 + 32 * 10,
                               "cnn": 8 * 8 * 9 * 1 * 8 + 4 * 4 * 9 * 8 * 16 + 64 * 10}

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "docs").mkdir(exist_ok=True)
    keluaran = {"lingkungan": {"python": platform.python_version(), "keras": keras.__version__},
                "hasil": hasil}
    (ROOT / "results" / "metrics.json").write_text(json.dumps(keluaran, indent=2), encoding="utf-8")

    baris = ["| Model | Parameter | Akurasi normal | Akurasi digeser 1 piksel |", "|---|---|---|---|"]
    baris.append(f"| Regresi logistik (piksel) | {hasil['logistik_piksel']['parameter']} | "
                 f"{hasil['logistik_piksel']['normal']:.3f} | {hasil['logistik_piksel']['digeser']:.3f} |")
    for nama in ("mlp", "cnn", "mlp_aug", "cnn_aug"):
        h = hasil[nama]
        baris.append(f"| {nama} | {h['parameter']} | {h['normal']['rata2']:.3f} ± {h['normal']['std']:.3f} | "
                     f"{h['digeser']['rata2']:.3f} ± {h['digeser']['std']:.3f} |")
    (ROOT / "results" / "ringkasan.md").write_text("\n".join(baris) + "\n", encoding="utf-8")

    nama_grafik = ["logistik_piksel", "mlp", "cnn", "mlp_aug", "cnn_aug"]
    normal = [hasil[n]["normal"] if n == "logistik_piksel" else hasil[n]["normal"]["rata2"] for n in nama_grafik]
    geser_ = [hasil[n]["digeser"] if n == "logistik_piksel" else hasil[n]["digeser"]["rata2"] for n in nama_grafik]
    x = np.arange(len(nama_grafik))
    plt.figure(figsize=(7, 4))
    plt.bar(x - 0.2, normal, 0.4, label="Gambar normal")
    plt.bar(x + 0.2, geser_, 0.4, label="Digeser 1 piksel")
    plt.xticks(x, ["logistik", "MLP", "CNN", "MLP+aug", "CNN+aug"])
    plt.ylim(0, 1.05)
    plt.ylabel("Akurasi")
    plt.title("Ketahanan terhadap pergeseran")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(ROOT / "docs" / "ketahanan_geser.png", dpi=120)
    print("Tersimpan: results/metrics.json, results/ringkasan.md, docs/ketahanan_geser.png")


if __name__ == "__main__":
    main()