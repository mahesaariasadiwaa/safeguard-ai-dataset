# SAFEGUARD AI

Klasifikasi pemakaian helm (**HELMET / NO_HELMET**) dengan fitur HOG, LBP, dan facial landmark,
seleksi fitur Algoritma Genetika, dan klasifikasi KNN.

Tugas Besar Kecerdasan Buatan, S1 Teknik Komputer, Fakultas Teknik Elektro, Telkom University (2026/2027)
Dosen Pengampu: Dr. Budhi Irawan, S.Si., M.T. · Kelas TK-48-06

## Isi repository

| Folder | Isi |
|---|---|
| `notebooks/` | Program Python: notebook Google Colab untuk dataset, ekstraksi fitur, GA, KNN, dan evaluasi |
| `src/` | Modul Python ekstraksi fitur dan inferensi (`sgc.py`, `sgc2.py`, `sgc_hybrid.py`) dan konfigurasi model |
| `dataset/` | 600 foto, ROI kepala, anotasi, dan pembagian data latih/validasi/uji |

## Hasil utama

Model 3 (HOG + LBP + 34 fitur geometri landmark, GA, KNN), konfigurasi C-netral: 353 fitur, K = 19,
akurasi 86,7% dan macro-F1 0,861 pada data uji.

## Tautan

- Kode backend (FastAPI): https://github.com/dioaliqbal/safeguard-ai-model3-backend
- Kode website (React): https://github.com/dioaliqbal/safeguard-ai
- Laporan (PDF): https://drive.google.com/file/d/1ou49Yy4uZT2FTQCDlHiVO7IN-Qex2RqI/view?usp=sharing
- Video presentasi: https://youtu.be/7WQacvdJKb8

## Tim

| Nama | NIM | GitHub | Tugas |
|---|---|---|---|
| Dio Al Iqbal Framoko | 101032400060 | [@dioaliqbal](https://github.com/dioaliqbal) | Website dan model ML |
| Mahesa Aria Sadiwa | 101032400233 | [@mahesaariasadiwaa](https://github.com/mahesaariasadiwaa) | Laporan dan dataset |
| Danar Fadhilah Azzaky | 101032400017 | [@Vague233](https://github.com/Vague233) | GitHub dan deploy Vercel |
