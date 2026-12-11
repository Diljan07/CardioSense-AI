# CardioSense-AI
AI-Based ECG Signal Analyzer using Machine Learning, MIT-BIH Arrhythmia Dataset, SMOTE, Random Forest and Streamlit for ECG signal classification and analysis.

# ❤️ CardioSense AI – AI-Based ECG Signal Analyzer

\<p align="center">   \<b>An Intelligent ECG Signal Analysis and Arrhythmia Classification System Using Machine Learning\</b> \</p>

\<p align="center">   \<img src="[https://img.shields.io/badge/Python-3.x-blue?logo=python](https://img.shields.io/badge/Python-3.x-blue?logo=python)" />   \<img src="[https://img.shields.io/badge/Framework-Streamlit-FF4B4B?logo=streamlit](https://img.shields.io/badge/Framework-Streamlit-FF4B4B?logo=streamlit)" />   \<img src="[https://img.shields.io/badge/ML-Random%20Forest-green](https://img.shields.io/badge/ML-Random%20Forest-green)" />   \<img src="[https://img.shields.io/badge/Dataset-MIT--BIH-orange](https://img.shields.io/badge/Dataset-MIT--BIH-orange)" />   \<img src="[https://img.shields.io/badge/Status-Completed-success](https://img.shields.io/badge/Status-Completed-success)" /> \</p>

## 📌 Project Overview

**CardioSense AI** is an AI-powered ECG Signal Analyzer designed to analyze Electrocardiogram (ECG) signals and identify potential cardiac abnormalities using Machine Learning techniques.

The project uses the MIT-BIH Arrhythmia Database to process ECG signals, extract meaningful features, and classify cardiac patterns using a Random Forest machine learning model.

An interactive Streamlit dashboard provides model performance analysis, ECG data visualization, and prediction capabilities through an intuitive user interface.

The primary objective is to demonstrate how Artificial Intelligence and Machine Learning can support ECG signal analysis and assist in understanding cardiac signal patterns.

## 🎯 Objectives

- Analyze ECG signals using digital signal processing techniques.
- Perform ECG signal preprocessing and feature extraction.
- Apply Machine Learning for ECG classification.
- Handle imbalanced datasets using SMOTE.
- Evaluate model performance using Accuracy and Macro F1-score.
- Develop an interactive Streamlit-based visualization dashboard.

## ✨ Key Features

- ❤️ **ECG Signal Analysis:** Analyze ECG signals and identify important signal characteristics.
- 🧹 **Data Preprocessing:** Clean and prepare ECG signals for machine learning.
- 📊 **Feature Extraction:** Extract statistical and signal-based features.
- ⚖️ **SMOTE:** Handle class imbalance during model training.
- 🌳 **Random Forest Classifier:** Perform machine learning-based classification.
- 📈 **Performance Evaluation:** Display accuracy, Macro F1-score, and model comparison.
- 📂 **CSV Upload:** Upload ECG CSV files for analysis.
- 🖥️ **Interactive Dashboard:** Explore ECG analysis and model results through Streamlit.

## 🛠️ Technology Stack

| Category             | Technologies                |
| -------------------- | --------------------------- |
| Programming Language | Python                      |
| Frontend / Dashboard | Streamlit                   |
| Machine Learning     | Scikit-learn                |
| Data Processing      | Pandas, NumPy               |
| Data Visualization   | Matplotlib, Plotly          |
| Class Balancing      | Imbalanced-learn (SMOTE)    |
| Dataset              | MIT-BIH Arrhythmia Database |
| Model                | Random Forest               |
| Model Storage        | Joblib                      |

## 🧠 Machine Learning Workflow

1. Dataset Collection – MIT-BIH Arrhythmia Database.
2. Data Loading – Load ECG records.
3. Preprocessing – Prepare and clean ECG signals.
4. Feature Extraction – Extract numerical ECG features.
5. Class Balancing – Apply SMOTE to training data.
6. Model Training – Train the Random Forest classifier.
7. Model Evaluation – Evaluate classification performance.
8. Deployment – Display results through Streamlit.

## 📊 Model Performance

The project includes multiple experimental model versions.

| Model Version | Features | Accuracy | Macro F1 |
| ------------- | -------: | -------: | -------: |
| Version 1     |      258 |   86.62% |   0.4384 |
| Version 2     |      258 |   84.17% |   0.5030 |
| Version 3     |      288 |   83.39% |   0.5210 |

*Note: These are recorded experimental results. Accuracy and Macro F1 measure different aspects of model performance. Version 3 has the highest Macro F1 among these experiments.*

## 📁 Project Structure

```text
CardioSense-AI/
│
├── data/
│
├── models/
│
├── outputs/
│
├── src/
│   ├── train_model.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   └── feature_extraction.py
│
├── app.py
├── dashboard.py
│
├── test_ecg.py
├── test_features.py
│
├── requirements.txt
├── README.md
├── .gitignore
│
├── screenshots/
│   ├── dashboard.png
│   ├── performance.png
│   └── prediction.png
│
└── docs/
    └── project_report.pdf
```

*Note: The screenshots and docs folders are suggested additions for project documentation. Keep only the files and folders you actually create.*

## 🚀 Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Diljan07/CardioSense-AI.git
```

### 2. Navigate to Project Directory

```bash
cd CardioSense-AI
```

### 3. Create Virtual Environment

```bash
python -m venv venv
```

### 4. Activate Virtual Environment

**Windows:**

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Download Dataset

The project uses the MIT-BIH Arrhythmia Database.

Dataset Source:

[https://physionet.org/content/mitdb/1.0.0/](https://physionet.org/content/mitdb/1.0.0/)

Download and configure the dataset according to the project's data loader requirements.

### 7. Train the Model

```bash
python -m src.train_model
```

### 8. Run the Streamlit Application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal, usually:

```text
http://localhost:8501
```

## 📸 Dashboard Preview

Add your actual project screenshots in the `screenshots/` directory.

### Main Dashboard



### Model Performance



### ECG Prediction



## 📚 Dataset Information

**MIT-BIH Arrhythmia Database**

- Source: PhysioNet
- Contains annotated ECG recordings.
- Used for ECG signal analysis and arrhythmia research.
- Project experimentation uses 48 available records.

Dataset: [https://physionet.org/content/mitdb/1.0.0/](https://physionet.org/content/mitdb/1.0.0/)

## 🔮 Future Improvements

- Deep Learning-based ECG classification.
- CNN and LSTM model integration.
- Real-time ECG signal monitoring.
- Improved classification of rare cardiac abnormalities.
- Cloud-based deployment.
- Advanced ECG visualization and reporting.

## ⚠️ Medical Disclaimer

CardioSense AI is an academic and experimental machine learning project. It is not a certified medical device and must not be used for medical diagnosis, treatment decisions, or emergency healthcare decisions. All predictions require validation by qualified medical professionals.

## 👨‍💻 Developer

**Diljan Ansari**

B.Tech – Computer Science Engineering (Data Science & AI)
Shri Ramswaroop Memorial University
2024–2028

**GitHub:** [https://github.com/Diljan07](https://github.com/Diljan07)

**Areas of Interest:**

- Data Science
- Machine Learning
- Artificial Intelligence
- Data Analytics
- Healthcare AI

## ⭐ Support

If you find this project interesting, consider giving the repository a ⭐ Star on GitHub.


