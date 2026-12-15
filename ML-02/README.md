# 🎵 Spotify Tracks Clustering (ML-02-Clustering)

โปรเจกต์การจัดกลุ่มข้อมูลเพลงจาก Spotify (Unsupervised Learning) ด้วยอัลกอริทึม **K-Means Clustering** เพื่อวิเคราะห์และแบ่งกลุ่มอารมณ์ของเพลงจากค่าคุณลักษณะทางเสียง (Audio Features)

---

## 📁 โครงสร้างโปรเจกต์ (Project Structure)

```text
ML-02-Clustering/
├── spotify-dataset/        # ชุดข้อมูลเพลงจาก Spotify (dataset.csv)
├── figures/                # กราฟผลลัพธ์ทั้งหมด (.png)
├── results/                # ไฟล์ตารางผลลัพธ์ (.csv)
├── load_data.py            # Step 1: โหลดข้อมูลและสุ่มตัวอย่าง 2,000 เพลง
├── preprocess.py           # Step 2: ลบข้อมูลซ้ำและจัดการค่าผิดปกติ (Outliers)
├── k_mean.py               # Step 3: ปรับสเกลข้อมูล, หาค่า Elbow (SSE), เทรน K-Means และทำ PCA
├── evaluation.py           # Step 4: ประเมินผลโมเดล (Internal & External Metrics)
├── tune_kmean.py           # Step 5: ทดลองจูนพารามิเตอร์ (Grid Search & Stability Test)
├── plot_result.py          # Step 6: สร้างกราฟสรุปผลทั้งหมด
├── k_cluster_run.py        # ไฟล์หลักสำหรับสั่งรันทุกขั้นตอนตามลำดับ
├── requirements.txt        # รายชื่อไลบรารีที่ใช้งาน
└── README.md               # เอกสารสรุปผลการทดลอง

---

## 📊 1. ข้อมูลที่ใช้ในการทดลอง (Dataset)
- **แหล่งที่มา:** Spotify Tracks Dataset (Kaggle)
- **จำนวนข้อมูล:** สุ่มตัวอย่างมา `2,000` เพลง และหลังทำความสะอาดข้อมูล (ลบเพลงซ้ำ) เหลือ **`1,954` เพลง**
- **Audio Features ที่ใช้จัดกลุ่ม (6 ตัวแปร):**
  - `danceability` (ความเหมาะสมในการเต้น)
  - `energy` (ความหนักแน่น/พลังงานของเพลง)
  - `loudness` (ความดังเฉลี่ย dB)
  - `acousticness` (ความเป็นดนตรีโปร่ง/อะคูสติก)
  - `valence` (ความสดใส/อารมณ์บวกของเพลง)
  - `tempo` (ความเร็วของจังหวะ BPM)

---

## 📉 2. การหาจำนวนกลุ่มที่เหมาะสมด้วยค่า SSE (Elbow Method)
ทดสอบแบ่งกลุ่มตั้งแต่ $k = 2$ ถึง $10$ เพื่อเปรียบเทียบค่าความคลาดเคลื่อนรวมภายในกลุ่ม (**SSE / Inertia**) และค่า **Silhouette Score**:

| จำนวนกลุ่ม ($k$) | ค่า SSE (Inertia) | Silhouette Score |
| :---: | :---: | :---: |
| 2 | 7,979.13 | 0.3330 |
| 3 | 6,420.60 | 0.2425 |
| **4 (เลือกใช้หลัก)** | **5,646.59** | **0.2233** |
| 5 | 5,039.06 | 0.2155 |
| 6 | 4,696.95 | 0.1909 |

![Elbow Method](figures/2_elbow.png)

---

## 🎯 3. ผลลัพธ์การจัดกลุ่มเพลง (K-Means Clustering)

### 3.1 การแบ่งเป็น 4 กลุ่มอารมณ์เพลง ($k = 4$)
จากการรัน K-Means ด้วย $k = 4$ สามารถแบ่งเพลงทั้ง 1,954 เพลงออกเป็น 4 กลุ่มย่อย ดังนี้:

| Cluster | จำนวนเพลง | ลักษณะเด่นของกลุ่มเพลง |
| :---: | :---: | :--- |
| **Cluster 0** | 484 เพลง | กลุ่มเพลงจังหวะปานกลาง-เร็ว มีความโดดเด่นเฉพาะตัว |
| **Cluster 1** | 568 เพลง | กลุ่มเพลงที่มีจังหวะสนุกสนาน เต้นตามง่าย (`danceability` และ `valence` สูง) |
| **Cluster 2** | 694 เพลง | กลุ่มเพลงพลังงานสูง ดนตรีหนักแน่น (`energy` และ `loudness` สูง) |
| **Cluster 3** | 208 เพลง | กลุ่มเพลงฟังสบาย ดนตรีโปร่ง (`acousticness` สูง, พลังงานต่ำ) |

*(หมายเหตุ: สามารถดูค่าเฉลี่ยของจุดศูนย์กลางแต่ละกลุ่มแบบละเอียดได้ที่ไฟล์ `results/cluster_centers.csv`)*

![Cluster PCA k=4](figures/3_cluster_pca_k4.png)

### 3.2 การเปรียบเทียบกับการแบ่ง 2 กลุ่มใหญ่ ($k = 2$)
เปรียบเทียบการแยกกลุ่มใหญ่ระหว่าง **กลุ่มเพลงชิลล์/อะคูสติก** กับ **กลุ่มเพลงทั่วไป/พลังงานสูง**:

![Cluster PCA k=2](figures/4_cluster_pca_k2.png)

---

## 📈 4. การประเมินผลและการจูนพารามิเตอร์ (Evaluation & Tuning)

### 4.1 กราฟเปรียบเทียบค่าวัดผล (Silhouette, ARI, NMI, Purity)
![Evaluation](figures/7_evaluation.png)

### 4.2 ผลการทดสอบจูนพารามิเตอร์ (Grid Search & Stability)
ทดลองปรับเปลี่ยน Scaler (`Standard`, `MinMax`, `Robust`), วิธีสุ่มจุดเริ่มต้น (`k-means++`, `random`) และจำนวนรอบ (`n_init`) เพื่อหาค่าที่เสถียรที่สุด:

| การทดลอง | กราฟผลลัพธ์ |
| :---: | :---: |
| **ผลของ Scaler และค่า $k$** | ![Tuning Scaler](figures/8_tuning_scaler_k.png) |
| **ผลของแต่ละพารามิเตอร์** | ![Tuning Params](figures/9_tuning_params.png) |
| **ความเสถียร (10 Seeds)** | ![Tuning Stability](figures/10_tuning_stability.png) |

---

## 🚀 วิธีการรันโปรเจกต์ (How to Run)
1. ติดตั้งไลบรารีที่จำเป็น:
   ```bash
   pip install -r requirements.txt
   ```
2. สั่งรันไฟล์หลักเพื่อประมวลผลตั้งแต่ต้นจนจบ:
   ```bash
   python k_cluster_run.py
   ```