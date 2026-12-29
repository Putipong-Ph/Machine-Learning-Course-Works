# 🎵 Spotify Tracks Classification (ML-03)

โปรเจกต์การจัดหมวดหมู่ระดับความนิยมของเพลงจาก Spotify (Supervised Learning) ด้วยอัลกอริทึม **Decision Tree Classifier** พร้อมการปรับจูนพารามิเตอร์ด้วย **GridSearchCV (5-Fold Cross-Validation)** และเปรียบเทียบผลลัพธ์ระหว่างโมเดล Baseline กับ Tuned Model

---

## 📁 โครงสร้างโปรเจกต์ (Project Structure)

* **`spotify-dataset/`** — ชุดข้อมูลเพลงจาก Spotify (`dataset.csv`)
* **`result_plot/`** — กราฟผลลัพธ์ทั้งหมด (`.png`)
* **`result_csv/`** — ไฟล์ตารางผลลัพธ์ (`.csv`)
* **`model/`** — ไฟล์โมเดลที่เทรนเสร็จแล้ว (`dt_base.pkl`, `dt_best.pkl`)
* **`load_data.py`** — Step 1: โหลดข้อมูล, สุ่มตัวอย่าง 5,000 เพลง และสร้างตารางสรุปข้อมูล
* **`plot_data.py`** — Step 2: สร้างกราฟสำรวจข้อมูลเบื้องต้น (EDA)
* **`preprocess.py`** — Step 3: คลีนข้อมูล, สร้างป้ายกำกับคลาส (Low/Medium/High) และแบ่ง Train/Test (80/20)
* **`decision_tree.py`** — Step 4: เทรนโมเดล Decision Tree แบบค่าเริ่มต้น (Baseline)
* **`fine_tune.py`** — Step 5: ค้นหาพารามิเตอร์ที่ดีที่สุดด้วย GridSearchCV และสร้างกราฟ Depth Curve
* **`dt_test.py`** — Step 6: ทดสอบและเปรียบเทียบ Baseline vs Tuned บน Test Set
* **`run_proj.py`** — ไฟล์หลักสำหรับสั่งรันทุกขั้นตอนตามลำดับ
* **`requirements.txt`** — รายชื่อไลบรารีที่ใช้งาน
* **`README.md`** — เอกสารสรุปผลการทดลอง

---

## ⚙️ การตั้งค่าชุดข้อมูลและการทดลอง (Dataset and Experiment Setup)

| รายการตั้งค่า | รายละเอียด |
| :--- | :--- |
| **ชุดข้อมูล (Dataset)** | Spotify Tracks Dataset (Kaggle) — สุ่มตัวอย่าง `5,000` เพลง |
| **ไฟล์ข้อมูล** | `dataset.csv` ในโฟลเดอร์ `spotify-dataset/` |
| **ฟีเจอร์ที่ใช้ (Features)** | 6 คุณลักษณะทางเสียง: `danceability`, `energy`, `loudness`, `acousticness`, `valence`, `tempo` |
| **เป้าหมายที่ทำนาย (Target)** | `Popularity_Level` แบ่งเป็น 3 คลาส: `Low` (0–25), `Medium` (26–50), `High` (51–100) |
| **การเตรียมข้อมูล (Preprocessing)** | ลบแถวที่มีค่าว่าง (`dropna`), ลบเพลงซ้ำ (`drop_duplicates`), และแบ่ง Train/Test `80/20` แบบ `stratify=y` |
| **โมเดลหลัก (Algorithm)** | `DecisionTreeClassifier` (`random_state=42`) |
| **การจูนพารามิเตอร์ (Tuning)** | `GridSearchCV` (256 ชุดพารามิเตอร์ × 5-Fold `StratifiedKFold`) |
| **พารามิเตอร์ที่ค้นหา** | `criterion` (`gini`, `entropy`), `max_depth` (`4–20`, `None`), `min_samples_split` (`2, 10, 20, 50`), `min_samples_leaf` (`1, 5, 10, 20`) |
| **ตัวชี้วัด (Metrics)** | `Accuracy`, `Precision (macro)`, `Recall (macro)`, `F1-score (macro)` และ `Confusion Matrix` |

---

## 📊 1. การสำรวจข้อมูลเบื้องต้น (EDA)

| กราฟการกระจายตัว (Histogram) | ความสัมพันธ์ของฟีเจอร์ (Correlation) |
| :---: | :---: |
| ![Histogram](result_plot/02_histogram.png) | ![Correlation](result_plot/02_correlation.png) |

| จำนวนเพลงแต่ละคลาส (Class Distribution) | ฟีเจอร์แยกตามคลาส (Boxplot) |
| :---: | :---: |
| ![Class Distribution](result_plot/02_class_distribution.png) | ![Boxplot by Class](result_plot/02_boxplot_by_class.png) |

---

## 🌳 2. ผลลัพธ์โมเดล Baseline (Default Parameters)

| ความสำคัญของฟีเจอร์ (Feature Importance) | โครงสร้างต้นไม้ 3 ชั้นแรก (Top 3 Levels) |
| :---: | :---: |
| ![Baseline Feature Importance](result_plot/04_baseline_feature_importance.png) | ![Baseline Tree](result_plot/04_baseline_tree.png) |

---

## 🔧 3. การจูนพารามิเตอร์ (Fine Tuning - GridSearchCV)

พารามิเตอร์ที่ดีที่สุด (นำค่าจริงจากไฟล์ `result_csv/05_best_params.csv` มาเติม):

| พารามิเตอร์ | ค่าที่ดีที่สุด |
| :--- | :---: |
| `criterion` | *(เติมจาก CSV)* |
| `max_depth` | *(เติมจาก CSV)* |
| `min_samples_split` | *(เติมจาก CSV)* |
| `min_samples_leaf` | *(เติมจาก CSV)* |
| `best_cv_accuracy` | *(เติมจาก CSV)* |

| กราฟเปรียบเทียบ Train vs Validation (Depth Curve) | 15 ชุดพารามิเตอร์ที่ดีที่สุด (Top 15 Params) |
| :---: | :---: |
| ![Depth Curve](result_plot/05_depth_curve.png) | ![Top Params](result_plot/05_top_params.png) |

| ความสำคัญของฟีเจอร์ (Tuned) | โครงสร้างต้นไม้หลังจูน (Tuned Top 3 Levels) |
| :---: | :---: |
| ![Best Feature Importance](result_plot/05_best_feature_importance.png) | ![Best Tree](result_plot/05_best_tree.png) |

---

## 🏆 4. เปรียบเทียบผลการทดสอบจริง (Baseline vs Tuned)

นำตัวเลขจริงจากไฟล์ `result_csv/06_compare_models.csv` มาเติมลงในตาราง:

| Model | Accuracy | Precision | Recall | F1-score | Depth | Leaves | ขนาดไฟล์โมเดล |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline** (`dt_base.pkl`) | *(เติม)* | *(เติม)* | *(เติม)* | *(เติม)* | *(เติม)* | *(เติม)* | ~311 KB |
| **Tuned** (`dt_best.pkl`) | *(เติม)* | *(เติม)* | *(เติม)* | *(เติม)* | *(เติม)* | *(เติม)* | ~5.7 KB |

![Compare Models](result_plot/06_compare_models.png)

| Confusion Matrix (Baseline) | Confusion Matrix (Tuned) |
| :---: | :---: |
| ![CM Baseline](result_plot/06_confusion_matrix_baseline.png) | ![CM Tuned](result_plot/06_confusion_matrix_tuned.png) |

---

## 🚀 วิธีการรันโปรเจกต์ (How to Run)

1. ติดตั้งไลบรารีที่จำเป็น:
   `pip install -r requirements.txt`
2. สั่งรันโปรเจกต์ทั้งหมดตั้งแต่ Step 1 ถึง Step 6:
   `python run_proj.py`

   ---

## Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)
![Seaborn](https://img.shields.io/badge/Seaborn-4C72B0?style=for-the-badge&logo=python&logoColor=white)

## Summary

โมเดล Decision Tree สามารถจำแนกเพลง Spotify ออกเป็น 3 ระดับความนิยม ได้แก่ **Low**, **Medium** และ **High** โดยใช้คุณลักษณะทางเสียง 6 ตัว (`danceability`, `energy`, `loudness`, `acousticness`, `valence` และ `tempo`) ซึ่งหลังจากปรับจูนพารามิเตอร์ด้วย `GridSearchCV` (5-fold `StratifiedKFold`) ได้ค่าความแม่นยำ (Accuracy) เท่ากับ **[เติม Accuracy เช่น XX.X]%** การจูนช่วยให้ต้นไม้ถูกตัดแต่งให้กะทัดรัดขึ้นอย่างชัดเจนเมื่อเทียบกับโมเดล Baseline โดยลดขนาดไฟล์โมเดลจากประมาณ 311 KB เหลือประมาณ 5.7 KB และช่วยลดปัญหา Overfitting ได้ดี สำหรับฟีเจอร์ที่มีอิทธิพลต่อการจำแนกคลาสมากที่สุดคือ **[เติมชื่อฟีเจอร์อันดับ 1 จาก `05_best_feature_importance.csv`]** และ **[เติมอันดับ 2]** ทั้งนี้ หากเพิ่มฟีเจอร์ทางเสียงอื่นๆ (เช่น `speechiness`, `instrumentalness`, `duration_ms`) หรือลองใช้โมเดลแบบ Ensemble อย่าง Random Forest ก็อาจช่วยเพิ่มประสิทธิภาพในการทำนายได้ดียิ่งขึ้น