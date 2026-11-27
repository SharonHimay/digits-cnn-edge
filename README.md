# Digits CNN Edge: MLP vs CNN Kecil pada Digit 8×8

Membandingkan MLP dan CNN kecil untuk mengenali digit tulisan tangan 8×8, dengan fokus pada **ketahanan terhadap pergeseran gambar** dan **biaya komputasi untuk perangkat kecil**.

> **Catatan data:** memakai dataset `load_digits` dari scikit-learn (1797 gambar, 8×8, sangat bersih). Hasil ini menunjukkan metode dan temuannya, bukan akurasi di dunia nyata.

## Temuan utama

1. **Akurasi pada gambar rapi menipu.** Regresi logistik, MLP, dan CNN semuanya 0.958-0.974. Pada gambar normal, model sederhana sudah cukup.
2. **Pergeseran 1 piksel meruntuhkan model biasa.** MLP turun dari 0.974 ke 0.442, CNN dari 0.971 ke 0.590. CNN lebih tahan, tetapi tetap jatuh jauh.
3. **Augmentasi geser mengubah hasilnya.** CNN + augmentasi mencapai 0.946 pada gambar bergeser dengan akurasi normal 0.973. MLP + augmentasi naik ke 0.900, tetapi akurasi normalnya turun ke 0.953.
4. **Hemat parameter belum tentu hemat komputasi.** CNN punya parameter lebih sedikit (1898 vs 2410), tetapi MAC per gambar sekitar 10 kali lebih banyak (23680 vs 2368).

## Hasil

| Model | Parameter | Akurasi normal | Akurasi digeser 1 piksel |
|---|---|---|---|
| Regresi logistik (piksel) | 650 | 0.958 | 0.414 |
| mlp | 2410 | 0.974 ± 0.001 | 0.442 ± 0.013 |
| cnn | 1898 | 0.971 ± 0.001 | 0.590 ± 0.026 |
| mlp_aug | 2410 | 0.953 ± 0.006 | 0.900 ± 0.004 |
| cnn_aug | 1898 | 0.973 ± 0.007 | 0.946 ± 0.007 |


![Ketahanan terhadap pergeseran](docs/ketahanan_geser.png)

## Metode

- Data: `load_digits`, dibagi 80/20 (stratified), piksel diskalakan ke 0-1.
- Model: regresi logistik (piksel), MLP (1 lapisan tersembunyi 32 unit), CNN kecil (Conv2D 8 filter dan 16 filter, kernel 3×3, masing-masing diikuti MaxPooling 2×2).
- Augmentasi: salinan data latih digeser acak -1, 0, atau +1 piksel. Hanya data latih.
- Evaluasi: akurasi pada data uji normal dan pada data uji yang digeser 1 piksel ke 4 arah. Rata-rata ± std dari 3 seed.

## Cara menjalankan

```
python -m pip install -r requirements.txt
python src/run_experiment.py
python -m pytest -q
```

Eksperimen butuh sekitar 3 menit di CPU.

## Keterbatasan

- Data kecil dan sangat bersih, belum tentu berlaku untuk gambar nyata.
- Hanya 3 seed, jadi ± std kasar. Selisih MLP vs CNN pada gambar normal (0.974 vs 0.971) bukan perbedaan nyata.
- Hanya diuji pergeseran 1 piksel; belum rotasi, noise, atau skala.
- Tanpa pencarian hyperparameter, satu ukuran arsitektur per jenis.
- MAC dihitung dari arsitektur, bukan diukur di perangkat sungguhan.

## Langkah berikutnya

Menjalankan model di mikrokontroler (misalnya ESP32) dan mengukur latensi serta memori yang sebenarnya.