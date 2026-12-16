# Loan Approval Classification & Data Mining Benchmark (Scikit-learn & Weka)

Proyek *supervised machine learning* dan *data mining* untuk memprediksi kelayakan persetujuan pinjaman (`Loan_Status`) menggunakan **Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn (`ColumnTransformer`, `Pipeline`, `GridSearchCV`)**, serta dilengkapi eksperimen **Weka Data Mining** (`IBk / KNN` & konversi dataset `.arff`).

---

## 1. Dataset & Preprocessing Pipeline

* **Dataset:** `LoanApprovalPrediction.csv` (**598 baris**, 13 kolom: `Gender`, `Married`, `Dependents`, `Education`, `Self_Employed`, `ApplicantIncome`, `CoapplicantIncome`, `LoanAmount`, `Loan_Amount_Term`, `Credit_History`, `Property_Area`, target `Loan_Status`).
* **Data Cleaning & Imputasi:**
  * Menghapus kolom ID (`Loan_ID`) yang tidak relevan.
  * Menangani *missing values* pada `Dependents` (12), `LoanAmount` (21), `Loan_Amount_Term` (14), dan `Credit_History` (49) menggunakan **median** untuk fitur numerik dan **modus (*most_frequent*)** untuk fitur kategorikal di dalam `Pipeline` agar bebas *data leakage*.
* **Feature Engineering (`ColumnTransformer`):**
  * Numerik: `StandardScaler`
  * Kategorikal: `OneHotEncoder(handle_unknown="ignore")`

![EDA Loan Approval](screenshots/01-eda-loan-approval.png)

---

## 2. Pemodelan, Hyperparameter Tuning & Evaluasi

Dilakukan pembagian data `80:20` (*stratified split*, `n_test = 120`) dan *hyperparameter tuning* `RandomForestClassifier` menggunakan **5-Fold `GridSearchCV`** (`n_estimators: [50, 100]`, `max_depth: [None, 5, 10]`, `min_samples_split: [2, 5]`).

* **Parameter Terbaik:** `n_estimators = 100`, `max_depth = 5`, `min_samples_split = 2`

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **81.67%** | 80.00% | 97.56% | **87.91%** |
| **Random Forest (GridSearchCV Tuned)** | **80.83%** | 79.21% | 97.56% | **87.43%** |
| **Decision Tree (`max_depth=5`, J48 equiv)** | 80.00% | 79.00% | 96.34% | 86.81% |
| **KNN (`k=8`, Weka IBk equiv)** | 74.17% | 73.83% | 96.34% | 83.60% |

![Confusion Matrix & Feature Importance](screenshots/02-confusion-matrix-feature-importance.png)

![Model Comparison & Prediction Distribution](screenshots/03-perbandingan-model-dan-prediksi.png)

---

## 3. Eksperimen Weka Data Mining

Selain pipeline Python/Scikit-learn, repositori ini juga menyediakan:
* File `weka/LoanApprovalPrediction.arff` untuk eksplorasi langsung di **Weka Explorer** (`J48`, `RandomForest`, `IBk`).
* Benchmark efek *data preprocessing* di **Weka (`IBk k=8`, 10-Fold Cross-Validation)** pada studi kasus *Life Expectancy* (`2.938 instances`), di mana `ReplaceMissingValues` + `Discretize` + `Standardize` menurunkan **MAE dari `1.2468` → `0.1462`**, **RMSE dari `1.8897` → `0.2752`**, dan mencapai akurasi **85.13%** (Weighted F-Measure **0.852**).

![Weka IBk Output](screenshots/04-weka-ibk-preprocessing.png)

---

## 4. Kesimpulan Utama

1. **`Credit_History` merupakan prediktor terkuat** dalam menentukan persetujuan pinjaman (`Credit_History = 1.0` & `0.0` mendominasi *feature importance* Random Forest).
2. **Pembatasan kedalaman pohon (`max_depth=5`)** mencegah *overfitting* pada dataset berukuran menengah (`n=598`) dan menjaga F1-Score tetap tinggi (`87.43%`).
3. **Preprocessing konsisten** (*imputation + scaling + encoding* dalam `Pipeline` maupun filter di Weka) terbukti krusial terutama bagi algoritma berbasis jarak seperti KNN/IBk.

---

## Cara Menjalankan

```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
jupyter notebook notebooks/loan_approval_classification.ipynb
```
