# 🧠 Breast Cancer Detection using CNN

This project implements a **Deep Learning-based image classification system** to detect **benign vs malignant breast cancer cells** using histopathology images.

The model is built using **Convolutional Neural Networks (CNN)** and trained on a publicly available dataset.

---

## 🚀 Features

* 📥 Automatic dataset download using KaggleHub
* 🖼️ Image visualization (benign vs malignant samples)
* 🎨 Image processing techniques:

  * Channel decomposition (RGB)
  * Sampling & interpolation
* 📊 Data preprocessing and normalization
* 🧠 CNN model for binary classification
* 📈 Performance evaluation:

  * Accuracy, Loss, AUC
  * Confusion Matrix
  * ROC Curve
  * Precision-Recall Curve
* 🔍 Prediction on new images

---

## 🛠️ Tech Stack

* Python
* TensorFlow / Keras
* OpenCV
* NumPy
* Matplotlib
* Scikit-learn
* SciPy

---

## 📂 Project Structure

```text
cv_project/
│── cv.py                # Main ML pipeline (training + evaluation)
│── datasetcheck.py      # Dataset validation
│── .gitignore
│── requirements.txt
```

---

## 📊 Dataset

* Dataset used: **Breast Histopathology Images**
* Automatically downloaded using:

```python
kagglehub.dataset_download("paultimothymooney/breast-histopathology-images")
```

---

## ⚙️ Installation & Setup

1. Clone the repository:

```bash
git clone https://github.com/rastogikriti050-sketch/cv_project.git
cd cv_project
```

2. Create virtual environment:

```bash
python -m venv venv
venv\Scripts\activate
```

3. Install dependencies:

```bash
pip install kagglehub opencv-python matplotlib numpy tensorflow scikit-learn scipy
```

---

## ▶️ How to Run

Run the main model:

```bash
python cv.py
```

---

## 🧠 Model Architecture

* Conv2D (32 filters) + BatchNorm + MaxPooling
* Conv2D (64 filters) + MaxPooling
* Conv2D (128 filters) + MaxPooling
* Fully Connected Layer (256 neurons)
* Dropout (0.5)
* Output Layer (Sigmoid)

---

## 📈 Evaluation Metrics

* Accuracy
* AUC (Area Under Curve)
* Confusion Matrix
* ROC Curve
* Precision-Recall Curve

---

## 🔍 Prediction

The model predicts:

* **BENIGN (Non-cancerous)**
* **MALIGNANT (Cancerous)**

---

## 🔮 Future Improvements

* Add GUI (Streamlit / Web App)
* Deploy model on cloud
* Improve accuracy using transfer learning
* Add model saving/loading

---

## 👩‍💻 Author

**Kriti Rastogi**
GitHub: https://github.com/rastogikriti050-sketch


## 📜 License

This project is open-source under the MIT License.
