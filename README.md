# ⚡ Sentira: Parallel Sentiment Analysis Engine

**Sentira** is a high-performance, real-time sentiment analysis dashboard built with Python and Streamlit. It utilizes a hybrid Machine Learning approach, combining the predictive power of a **Random Forest Classifier** with the contextual nuance of **NLTK's VADER**. 

By leveraging CPU multiprocessing and parallel execution, the engine delivers highly optimized, low-latency inference for textual data (such as news headlines).

---

## 🚀 Key Features

- **Hybrid NLP Engine:** Combines a custom-trained Random Forest model (for baseline predictions) with VADER sentiment scores (for contextual overrides).
- **Parallel Computing:** Dynamically utilizes all available CPU cores via `joblib.loky` to maximize throughput and minimize latency.
- UI: A sleek, modern, dark-themed interface built using Streamlit, featuring real-time metric tracking and aesthetic micro-interactions.
- **Performance Metrics:** Real-time calculation of system latency, overall accuracy, and F1-scores built directly into the dashboard.

---

## 🛠️ Tech Stack

- **Frontend / Dashboard:** Streamlit
- **Machine Learning:** Scikit-Learn (Random Forest)
- **Natural Language Processing:** NLTK (VADER, WordNet, Stopwords)
- **Parallelization:** Multiprocessing, Joblib

---

## ⚙️ Installation & Usage

### 1. Clone the repository
```bash
git clone https://github.com/your-username/Sentira.git
cd Sentira
```

### 2. Install dependencies
Ensure you have Python 3.8+ installed, then run:
```bash
pip install -r requirements.txt
```

### 3. Run the application
Start the Streamlit development server:
```bash
streamlit run app.py
```
*Note: Make sure `parallel_rf_model.pkl` and `tfidf_vectorizer.pkl` are in the root directory before running.*

---

## 📸 Overview
<img width="1251" height="491" alt="image" src="https://github.com/user-attachments/assets/46898a05-3c31-41e6-a5b6-6060acc4bdd1" />
<img width="787" height="482" alt="image" src="https://github.com/user-attachments/assets/e5079331-a279-462b-ad30-ccec8d7d9221" />




## 👨‍💻 Developed By
**Syed Muhammad Zeeshan**  
A project focusing on Parallel and Distributed Computing (PDC) and modern Natural Language Processing implementations.
