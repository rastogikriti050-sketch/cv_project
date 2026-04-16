# ================= INSTALL (RUN ONCE) =================
# pip install kagglehub opencv-python matplotlib numpy tensorflow scikit-learn scipy

import kagglehub
import os, glob, cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft2, fftshift

# ================= STEP 1: DOWNLOAD DATASET =================
print("Downloading dataset (first time only)...")

DATASET_PATH = kagglehub.dataset_download(
    "paultimothymooney/breast-histopathology-images"
)

print("✅ Dataset path:", DATASET_PATH)

# ================= STEP 2: LOAD IMAGES =================
all_imgs = glob.glob(os.path.join(DATASET_PATH, "**", "*.png"), recursive=True)

print("Total images found:", len(all_imgs))

# ⚠️ LIMIT DATA FOR FASTER RUN (IMPORTANT)
all_imgs = all_imgs[:20000]

# ================= SAMPLE IMAGES =================
benign_imgs = [p for p in all_imgs if "class0" in p][:5]
malignant_imgs = [p for p in all_imgs if "class1" in p][:5]

def load_image(path):
    img = cv2.imread(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# ================= IMAGE FORMATION =================
fig, axes = plt.subplots(2,5, figsize=(18,7))

for i,p in enumerate(benign_imgs):
    axes[0,i].imshow(load_image(p))
    axes[0,i].set_title("Benign"); axes[0,i].axis('off')

for i,p in enumerate(malignant_imgs):
    axes[1,i].imshow(load_image(p))
    axes[1,i].set_title("Malignant"); axes[1,i].axis('off')

plt.tight_layout(); plt.show()

# ================= CHANNEL DECOMPOSITION =================
img = load_image(all_imgs[0])

fig, axes = plt.subplots(1,4, figsize=(16,4))
axes[0].imshow(img); axes[0].set_title("RGB"); axes[0].axis('off')

for i,c in enumerate(['Reds','Greens','Blues']):
    axes[i+1].imshow(img[:,:,i], cmap=c)
    axes[i+1].set_title(["Red","Green","Blue"][i])
    axes[i+1].axis('off')

plt.show()

# ================= SAMPLING =================
fig, axes = plt.subplots(1,5, figsize=(15,4))
for ax,r in zip(axes,[1,2,4,8,16]):
    ax.imshow(img[::r,::r])
    ax.set_title(f"1/{r}")
    ax.axis('off')
plt.show()

# ================= INTERPOLATION =================
small = cv2.resize(img,(16,16))
methods = [cv2.INTER_NEAREST, cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_LANCZOS4]
titles = ["Nearest","Bilinear","Bicubic","Lanczos"]

fig, axes = plt.subplots(1,4, figsize=(15,4))
for ax,m,t in zip(axes,methods,titles):
    up = cv2.resize(small,(img.shape[1],img.shape[0]),interpolation=m)
    ax.imshow(up); ax.set_title(t); ax.axis('off')
plt.show()

# ================= DATA PREPARATION =================
from sklearn.model_selection import train_test_split
from collections import Counter

IMG_SIZE = 50
X, y = [], []

print("Loading dataset...")

for path in all_imgs:
    img = cv2.imread(path)
    if img is None: continue

    img = cv2.resize(img,(IMG_SIZE,IMG_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    label = 1 if "class1" in path else 0

    X.append(img)
    y.append(label)

X = np.array(X)/255.0
y = np.array(y)

print("Total:", len(X))
print("Class distribution:", Counter(y))

# ================= SPLIT =================
X_train, X_temp, y_train, y_temp = train_test_split(X,y,test_size=0.3,stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp,y_temp,test_size=0.5)

# ================= CLASS DISTRIBUTION =================
plt.bar(['Benign','Malignant'], np.bincount(y_train))
plt.title("Class Distribution")
plt.show()

# ================= CNN MODEL =================
import tensorflow as tf
from tensorflow.keras import layers, models

model = models.Sequential([
    layers.Conv2D(32,(3,3),activation='relu',input_shape=(50,50,3)),
    layers.BatchNormalization(),
    layers.MaxPooling2D(),

    layers.Conv2D(64,(3,3),activation='relu'),
    layers.MaxPooling2D(),

    layers.Conv2D(128,(3,3),activation='relu'),
    layers.MaxPooling2D(),

    layers.Flatten(),
    layers.Dense(256,activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(1,activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
)

model.summary()

# ================= TRAIN =================
history = model.fit(
    X_train, y_train,
    epochs=10,
    validation_data=(X_val, y_val)
)

# ================= TRAINING GRAPHS =================
plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Val')
plt.legend(); plt.title("Loss"); plt.show()

plt.plot(history.history['accuracy'], label='Train')
plt.plot(history.history['val_accuracy'], label='Val')
plt.legend(); plt.title("Accuracy"); plt.show()

plt.plot(history.history['auc'], label='Train')
plt.plot(history.history['val_auc'], label='Val')
plt.legend(); plt.title("AUC"); plt.show()

# ================= EVALUATION =================
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc

y_prob = model.predict(X_test).flatten()
y_pred = (y_prob > 0.5).astype(int)

print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.imshow(cm)
plt.title("Confusion Matrix")
plt.colorbar()
plt.show()

# ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_prob)
plt.plot(fpr, tpr)
plt.plot([0,1],[0,1])
plt.title("ROC Curve")
plt.show()

# Precision-Recall
from sklearn.metrics import precision_recall_curve
p, r, _ = precision_recall_curve(y_test, y_prob)
plt.plot(r, p)
plt.title("Precision-Recall")
plt.show()

# ================= PREDICTION =================
def predict_image(path):
    img = cv2.imread(path)
    img = cv2.resize(img,(50,50))/255.0
    pred = model.predict(img[np.newaxis,...])[0][0]
    return "MALIGNANT" if pred>0.5 else "BENIGN"

for p in all_imgs[:5]:
    plt.imshow(load_image(p))
    plt.title(predict_image(p))
    plt.axis('off')
    plt.show()