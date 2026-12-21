# Program Python SAFEGUARD AI

Notebook Google Colab yang dipakai untuk membangun dataset, mengekstraksi fitur HOG + LBP + facial landmark,
menyeleksi fitur dengan Algoritma Genetika (DEAP), melatih KNN, dan mengevaluasi model.

- `notebooks/` : notebook Colab (Python), lengkap dengan output-nya.
- `src/` : modul Python ekstraksi fitur dan inferensi (sgc.py, sgc2.py, sgc_hybrid.py).
- `dataset/` : 600 foto, ROI kepala, anotasi, dan pembagian data.

Kode backend (FastAPI): https://github.com/dioaliqbal/safeguard-ai-model3-backend
Kode website (React): https://github.com/dioaliqbal/safeguard-ai
