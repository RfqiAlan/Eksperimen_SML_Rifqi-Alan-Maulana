# Eksperimen SML: Telco Customer Churn

Eksplorasi dan preprocessing dataset [Telco Customer Churn (IBM)](https://github.com/IBM/telco-customer-churn-on-icp4d) untuk memprediksi pelanggan yang berhenti berlangganan.

- `telco_churn_raw/`: data mentah
- `preprocessing/Eksperimen_Rifqi-Alan-Maulana.ipynb`: EDA dan preprocessing manual
- `preprocessing/automate_Rifqi-Alan-Maulana.py`: preprocessing otomatis
- `preprocessing/telco_churn_preprocessing/`: data siap latih
- `.github/workflows/preprocessing.yml`: menjalankan preprocessing dan menyimpan hasil terbaru

Jalankan lokal:

    pip install -r requirements.txt
    python preprocessing/automate_Rifqi-Alan-Maulana.py
