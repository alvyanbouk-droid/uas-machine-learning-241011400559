# UAS Machine Learning: K-Means, PCA, dan Q-Learning

| | |
|---|---|
| **Nama** | Alfianus Feri Bouk |
| **NIM** | 241011400559 |
| **Kelas** | Reg B |
| **random_state** | 59 (2 digit terakhir NIM) |

Semua model dan metrik (`StandardScaler`, `KMeans`, `silhouette_score`, `PCA`, `GridWorld`, `QLearning`) diimplementasikan sendiri dengan NumPy. Scikit-learn hanya dipakai pada soal bonus sebagai pembanding.

## Isi repositori

| File | Keterangan |
|---|---|
| `tugas_UAS.ipynb` | Notebook jawaban, sudah dijalankan lengkap dengan output |
| `Kopi_Data.csv` | Data 120 pelanggan kedai kopi |
| `Smartphone_Data.csv` | Data 120 smartphone dengan 7 spesifikasi |
| `Maze_Map.csv` | Peta labirin 7 × 9 |

## Ringkasan hasil

### Bagian A: segmentasi pelanggan kopi (K-Means)

- **K terpilih: 4**, didukung elbow method dan silhouette score tertinggi (**0,633**). Inertia = 23,69.
- Dari 10 inisialisasi, satu (`random_state=63`) terjebak di local minimum dengan inertia 45,79.

| Cluster | Kunjungan/bulan | Belanja/kunjungan | Jumlah | Estimasi porsi omzet |
|---|---|---|---|---|
| Harian Hemat | 21,8 | Rp27,9 ribu | 35 | 23,6% |
| Pengunjung Sesekali | 4,5 | Rp47,4 ribu | 30 | 7,0% |
| Reguler Menengah | 13,9 | Rp75,8 ribu | 31 | 36,0% |
| Premium | 10,3 | Rp121,8 ribu | 24 | 33,3% |

### Bagian B: segmentasi smartphone (PCA + K-Means)

- **Explained variance** 2 komponen: **78,9%** (PC1 44,5% + PC2 34,4%). Untuk minimal 80% dibutuhkan 3 komponen (85,8%).
- **PC1** = performa dan harga (Harga, RAM, Storage, Kamera). **PC2** = ukuran fisik (Berat, Baterai, Layar).
- **K terpilih: 4**, silhouette score **0,710** di ruang PCA.
- Dibandingkan K-Means pada 7 fitur, hanya 2 dari 120 smartphone (1,7%) yang dikelompokkan berbeda.

| Segmen | Harga | RAM | Kamera | Baterai | Jumlah |
|---|---|---|---|---|---|
| Entry-level | Rp1,56 juta | 3,2 GB | 10,5 MP | 5.622 mAh | 30 |
| Mid-range Ringkas | Rp5,06 juta | 8,4 GB | 85 MP | 4.658 mAh | 32 |
| Gaming / Baterai Jumbo | Rp7,92 juta | 14,1 GB | 57 MP | 6.228 mAh | 30 |
| Flagship | Rp14,71 juta | 14,4 GB | 130 MP | 4.521 mAh | 28 |

### Bagian C: robot di labirin (Q-Learning)

- **Jalur yang dipelajari:** 10 langkah, total reward **11**, memutar menghindari lumpur
  `(0,0) → (1,0) → (2,0) → (2,1) → (2,2) → (3,2) → (4,2) → (4,1) → (4,0) → (5,0) → (6,0)`
- Rata-rata total reward naik dari **−47,72** (50 episode pertama) menjadi **9,76** (50 episode terakhir). Sebagai pembanding, random agent hanya mendapat −54,03.
- **Reward lumpur** −1 dan −2 membuat agent memotong lewat lumpur (8 langkah), sedangkan −5 dan −10 membuatnya memutar. Total reward kedua jalur sama pada reward lumpur −3.
- **Hyperparameter:** `alpha = 0.01` terlalu lambat (hanya 1 dari 10 `random_state` yang policy-nya mencapai goal). `epsilon_decay = 0.999` menemukan jalur yang benar, tetapi reward selama training tetap rendah karena epsilon akhir masih 0,607.

### Bonus: perbandingan dengan scikit-learn

Scaling, PCA, silhouette score, dan cluster data kopi hasilnya sama. Pada data smartphone, inertia berbeda sekitar 0,04% karena satu ponsel di perbatasan cluster akibat titik awal centroid yang berbeda.

## Cara menjalankan

```bash
pip install numpy pandas matplotlib scikit-learn notebook
jupyter notebook tugas_UAS.ipynb
```

Jalankan dengan **Run All**. Semua file CSV harus berada di folder yang sama dengan notebook.
