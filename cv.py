# ── Step 0: Install dependencies ──────────────────────────────────────────────
!pip install kaggle opencv-python-headless scikit-image matplotlib numpy

import os, zipfile, random, cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import exposure, filters, transform
from scipy.fft import fft2, fftshift
from google.colab import files


import os
import zipfile

# Path to your zip file
zip_path = "dataset.zip"   # change if name is different
extract_path = "dataset"   # folder where it will extract

# Extract dataset
if not os.path.exists(extract_path):
    print("Extracting dataset...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_path)
    print("✅ Dataset extracted!")
else:
    print("✅ Dataset already extracted.")
# ── Step 2: IMAGE FORMATION ───────────────────────────────────────────────────
# Image formation: how a scene is captured as a discrete 2D grid of pixel values
# Each pixel = (R, G, B) intensity sampled at a spatial location

import glob

# Load sample images (class 0 = benign, class 1 = malignant)
benign_imgs   = glob.glob('breast_cancer_data/**/0/*.png', recursive=True)[:5]
malignant_imgs = glob.glob('breast_cancer_data/**/1/*.png', recursive=True)[:5]

def load_image(path):
    img = cv2.imread(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# 2a: Display raw images
fig, axes = plt.subplots(2, 5, figsize=(18, 7))
fig.suptitle("IMAGE FORMATION — Raw Histology Images", fontsize=14, fontweight='bold')
for i, path in enumerate(benign_imgs):
    axes[0, i].imshow(load_image(path))
    axes[0, i].set_title("Benign", color='green')
    axes[0, i].axis('off')
for i, path in enumerate(malignant_imgs):
    axes[1, i].imshow(load_image(path))
    axes[1, i].set_title("Malignant", color='red')
    axes[1, i].axis('off')
plt.tight_layout(); plt.show()

# 2b: Channel decomposition — image formation fundamentals
img = load_image(benign_imgs[0])
channels = ['Red', 'Green', 'Blue']
colors   = ['Reds', 'Greens', 'Blues']

fig, axes = plt.subplots(1, 4, figsize=(16, 4))
fig.suptitle("Image Formation — RGB Channel Decomposition", fontsize=13)
axes[0].imshow(img); axes[0].set_title("Original RGB"); axes[0].axis('off')
for i in range(3):
    axes[i+1].imshow(img[:, :, i], cmap=colors[i])
    axes[i+1].set_title(f"{channels[i]} Channel")
    axes[i+1].axis('off')
plt.tight_layout(); plt.show()

# 2c: Color space conversion — HSV and Grayscale
img_hsv  = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
img_gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
img_lab  = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)

fig, axes = plt.subplots(1, 4, figsize=(16, 4))
fig.suptitle("Image Formation — Color Space Analysis", fontsize=13)
for ax, im, title, cmap in zip(axes,
    [img, img_gray, img_hsv, img_lab],
    ['RGB', 'Grayscale', 'HSV', 'LAB'],
    [None, 'gray', None, None]):
    ax.imshow(im, cmap=cmap); ax.set_title(title); ax.axis('off')
plt.tight_layout(); plt.show()

# 2d: Pixel intensity histogram (how tissue staining distributes in RGB space)
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
fig.suptitle("Image Formation — Intensity Histograms (Tissue Stain Analysis)", fontsize=13)
for i, (ch, col) in enumerate(zip(['Red','Green','Blue'], ['red','green','blue'])):
    axes[i].hist(img[:, :, i].ravel(), bins=256, color=col, alpha=0.7)
    axes[i].set_title(f"{ch} Channel Distribution")
    axes[i].set_xlabel("Pixel Intensity"); axes[i].set_ylabel("Frequency")
plt.tight_layout(); plt.show()

print(f"Image shape: {img.shape}")
print(f"Dtype: {img.dtype}, Min: {img.min()}, Max: {img.max()}")

# ── Step 3: SAMPLING ──────────────────────────────────────────────────────────
# Sampling = converting a continuous signal into discrete pixels
# Nyquist theorem: sampling rate must be ≥ 2× the highest frequency in the signal

img = load_image(malignant_imgs[0])
h, w = img.shape[:2]
print(f"Original size: {w}×{h}")

# 3a: Downsampling at different rates
sample_rates = [1, 2, 4, 8, 16]
fig, axes = plt.subplots(1, len(sample_rates), figsize=(18, 4))
fig.suptitle("SAMPLING — Downsampling (Every Nth pixel)", fontsize=13, fontweight='bold')

for ax, rate in zip(axes, sample_rates):
    downsampled = img[::rate, ::rate]
    ax.imshow(downsampled)
    ax.set_title(f"Rate 1/{rate}\n{downsampled.shape[1]}×{downsampled.shape[0]}px")
    ax.axis('off')
plt.tight_layout(); plt.show()

# 3b: Aliasing demonstration — what happens below Nyquist rate
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
fig.suptitle("SAMPLING — Aliasing Effect (Moiré patterns in tissue texture)", fontsize=13)
gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(float)

for ax, rate, title in zip(axes, [1, 8, 16],
    ['Original (No aliasing)', 'Moderate aliasing (1/8)', 'Severe aliasing (1/16)']):
    sampled = gray[::rate, ::rate]
    # Resize back to original for comparison
    restored = cv2.resize(sampled, (w, h), interpolation=cv2.INTER_NEAREST)
    ax.imshow(restored, cmap='gray')
    ax.set_title(title); ax.axis('off')
plt.tight_layout(); plt.show()

# 3c: Anti-aliasing — Gaussian blur before downsampling
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
fig.suptitle("SAMPLING — Anti-Aliasing (Gaussian pre-filter before downsample)", fontsize=13)

rate = 8
no_aa   = cv2.resize(img[::rate, ::rate], (w, h), interpolation=cv2.INTER_NEAREST)
blurred = cv2.GaussianBlur(img, (5, 5), sigmaX=2)
with_aa = cv2.resize(blurred[::rate, ::rate], (w, h), interpolation=cv2.INTER_NEAREST)

for ax, im, title in zip(axes, [img, no_aa, with_aa],
    ['Original', 'No Anti-Aliasing', 'With Anti-Aliasing (Gaussian)']):
    ax.imshow(im); ax.set_title(title); ax.axis('off')
plt.tight_layout(); plt.show()

# ── Step 4: INTERPOLATION ─────────────────────────────────────────────────────
# Interpolation = estimating pixel values between known samples when resizing
# Critical for: upscaling, rotation, correcting resolution mismatches

img = load_image(benign_imgs[2])
small = cv2.resize(img, (16, 16))  # aggressively downscale first
target_size = (img.shape[1], img.shape[0])

methods = {
    'Nearest Neighbor': cv2.INTER_NEAREST,
    'Bilinear':         cv2.INTER_LINEAR,
    'Bicubic':          cv2.INTER_CUBIC,
    'Lanczos4':         cv2.INTER_LANCZOS4,
}

# 4a: Visual comparison of interpolation methods
fig, axes = plt.subplots(1, 5, figsize=(20, 4))
fig.suptitle("INTERPOLATION — Upscaling from 16×16 → Original Size", fontsize=13, fontweight='bold')
axes[0].imshow(img); axes[0].set_title("Ground Truth\n(Original)"); axes[0].axis('off')

for ax, (name, flag) in zip(axes[1:], methods.items()):
    upscaled = cv2.resize(small, target_size, interpolation=flag)
    ax.imshow(upscaled); ax.set_title(name); ax.axis('off')
plt.tight_layout(); plt.show()

# 4b: MSE comparison — quantify interpolation quality
print("📊 Interpolation Quality (MSE vs. Original):")
print(f"{'Method':<20} {'MSE':>10} {'PSNR (dB)':>12}")
print("-" * 44)
orig_f = img.astype(np.float64)
for name, flag in methods.items():
    up = cv2.resize(small, target_size, interpolation=flag).astype(np.float64)
    mse = np.mean((orig_f - up) ** 2)
    psnr = 10 * np.log10((255**2) / mse) if mse > 0 else float('inf')
    print(f"{name:<20} {mse:>10.2f} {psnr:>12.2f}")

# 4c: Zoomed patch — see interpolation artifacts clearly
fig, axes = plt.subplots(1, 5, figsize=(20, 4))
fig.suptitle("INTERPOLATION — Zoomed Patch (Artifacts visible in cell boundaries)", fontsize=13)
crop = (10, 10, 30, 30)  # y1, x1, y2, x2
axes[0].imshow(img[crop[0]:crop[2], crop[1]:crop[3]])
axes[0].set_title("GT Patch"); axes[0].axis('off')
for ax, (name, flag) in zip(axes[1:], methods.items()):
    up = cv2.resize(small, target_size, interpolation=flag)
    ax.imshow(up[crop[0]:crop[2], crop[1]:crop[3]])
    ax.set_title(name); ax.axis('off')
plt.tight_layout(); plt.show()

# ── Step 5: TRANSFORMATIONS ───────────────────────────────────────────────────
# Geometric + Intensity + Frequency domain transformations

img = load_image(malignant_imgs[3])
gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
h, w = img.shape[:2]
cx, cy = w // 2, h // 2

# ── 5a: Geometric Transformations ────────────────────────────────────────────
fig, axes = plt.subplots(2, 4, figsize=(20, 10))
fig.suptitle("TRANSFORMATIONS — Geometric (used in data augmentation)", fontsize=13, fontweight='bold')

# Translation
M_trans = np.float32([[1, 0, 10], [0, 1, 10]])
translated = cv2.warpAffine(img, M_trans, (w, h))

# Rotation
M_rot = cv2.getRotationMatrix2D((cx, cy), 45, 1.0)
rotated = cv2.warpAffine(img, M_rot, (w, h))

# Scaling
scaled_up   = cv2.resize(img, (w*2, h*2))
scaled_down = cv2.resize(img, (w//2, h//2))

# Horizontal & Vertical Flip
flipped_h = cv2.flip(img, 1)
flipped_v = cv2.flip(img, 0)

# Shear transformation
M_shear = np.float32([[1, 0.3, 0], [0, 1, 0]])
sheared = cv2.warpAffine(img, M_shear, (w, h))

transforms = [
    (img,        "Original"),
    (translated, "Translation (+10,+10)"),
    (rotated,    "Rotation 45°"),
    (flipped_h,  "Horizontal Flip"),
    (flipped_v,  "Vertical Flip"),
    (sheared,    "Shear (0.3)"),
    (scaled_up,  f"Scale Up (2×)\n{scaled_up.shape[1]}×{scaled_up.shape[0]}"),
    (scaled_down,f"Scale Down (0.5×)\n{scaled_down.shape[1]}×{scaled_down.shape[0]}"),
]
for ax, (im, title) in zip(axes.ravel(), transforms):
    ax.imshow(im); ax.set_title(title, fontsize=9); ax.axis('off')
plt.tight_layout(); plt.show()

# ── 5b: Intensity / Photometric Transformations ───────────────────────────────
fig, axes = plt.subplots(2, 4, figsize=(20, 10))
fig.suptitle("TRANSFORMATIONS — Intensity / Photometric", fontsize=13, fontweight='bold')

gamma_dark  = np.power(img / 255.0, 2.2) * 255
gamma_light = np.power(img / 255.0, 0.4) * 255
equalized   = cv2.equalizeHist(gray)
clahe       = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4,4)).apply(gray)
log_tf      = (np.log1p(gray.astype(np.float32)) / np.log(256) * 255).astype(np.uint8)
neg         = 255 - img
bright      = np.clip(img.astype(int) + 60, 0, 255).astype(np.uint8)
contrast    = np.clip((img.astype(int) - 128) * 1.5 + 128, 0, 255).astype(np.uint8)

itransforms = [
    (img,                   "Original",          None),
    (gamma_dark.astype(np.uint8), "Gamma=2.2 (darker)", None),
    (gamma_light.astype(np.uint8),"Gamma=0.4 (lighter)",None),
    (equalized,             "Histogram Equalized",'gray'),
    (clahe,                 "CLAHE",             'gray'),
    (log_tf,                "Log Transform",     'gray'),
    (neg,                   "Negative",          None),
    (bright,                "Brightness +60",    None),
]
for ax, (im, title, cmap) in zip(axes.ravel(), itransforms):
    ax.imshow(im, cmap=cmap); ax.set_title(title, fontsize=9); ax.axis('off')
plt.tight_layout(); plt.show()

# ── 5c: Frequency Domain Transformation (FFT) ────────────────────────────────
fft  = fft2(gray)
fshift = fftshift(fft)
magnitude = np.log1p(np.abs(fshift))

# High-pass filter (edge detection via FFT)
mask_hp = np.ones_like(gray, dtype=np.float32)
mask_hp[cy-10:cy+10, cx-10:cx+10] = 0
fshift_hp = fshift * mask_hp
img_hp = np.abs(np.fft.ifft2(np.fft.ifftshift(fshift_hp))).astype(np.uint8)

# Low-pass filter (smoothing via FFT)
mask_lp = np.zeros_like(gray, dtype=np.float32)
mask_lp[cy-15:cy+15, cx-15:cx+15] = 1
fshift_lp = fshift * mask_lp
img_lp = np.abs(np.fft.ifft2(np.fft.ifftshift(fshift_lp))).astype(np.uint8)

fig, axes = plt.subplots(1, 4, figsize=(18, 4))
fig.suptitle("TRANSFORMATIONS — Frequency Domain (FFT) Analysis", fontsize=13, fontweight='bold')
for ax, (im, title, cmap) in zip(axes, [
    (gray,      "Original Grayscale", 'gray'),
    (magnitude, "FFT Magnitude Spectrum", 'inferno'),
    (img_hp,    "High-Pass Filter (Edges)", 'gray'),
    (img_lp,    "Low-Pass Filter (Smoothed)", 'gray'),
]):
    ax.imshow(im, cmap=cmap); ax.set_title(title); ax.axis('off')
plt.tight_layout(); plt.show()

# ── 5d: Medical-specific transforms (stain normalization proxy) ───────────────
img_lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
img_lab[:, :, 0] = cv2.equalizeHist(img_lab[:, :, 0].astype(np.uint8))
normalized = cv2.cvtColor(img_lab.astype(np.uint8), cv2.COLOR_LAB2RGB)

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
fig.suptitle("TRANSFORMATIONS — Stain Normalization (LAB equalization)", fontsize=13)
for ax, (im, title) in zip(axes, [
    (img, "Original H&E Stain"),
    (normalized, "Normalized (LAB L-channel eq.)"),
    (cv2.absdiff(img, normalized), "Difference Map"),
]):
    ax.imshow(im); ax.set_title(title); ax.axis('off')
plt.tight_layout(); plt.show()


# ── Step 6: FULL PIPELINE SUMMARY ─────────────────────────────────────────────
print("""
╔══════════════════════════════════════════════════════════╗
║      BREAST CANCER IMAGE PROCESSING PIPELINE SUMMARY     ║
╠══════════════════════════════════════════════════════════╣
║ 1. IMAGE FORMATION                                       ║
║    ✔ RGB channel decomposition                           ║
║    ✔ Color space conversion (HSV, LAB, Grayscale)        ║
║    ✔ Intensity histogram analysis (stain distribution)   ║
║                                                          ║
║ 2. SAMPLING                                              ║
║    ✔ Downsampling at rates 1/2 → 1/16                    ║
║    ✔ Aliasing demonstration (Nyquist violation)          ║
║    ✔ Anti-aliasing via Gaussian pre-filter               ║
║                                                          ║
║ 3. INTERPOLATION                                         ║
║    ✔ Nearest Neighbor, Bilinear, Bicubic, Lanczos4       ║
║    ✔ MSE & PSNR quality comparison                       ║
║    ✔ Artifact visualization on cell boundaries           ║
║                                                          ║
║ 4. TRANSFORMATIONS                                       ║
║    ✔ Geometric: translate, rotate, flip, shear, scale    ║
║    ✔ Intensity: gamma, histogram eq, CLAHE, log, neg     ║
║    ✔ Frequency: FFT, high-pass, low-pass filters         ║
║    ✔ Medical: LAB stain normalization                    ║
╚══════════════════════════════════════════════════════════╝
""")

# ── Step 7: DATA PREPARATION ──────────────────────────────────────────────────
import os, glob, cv2, numpy as np
from sklearn.model_selection import train_test_split
from collections import Counter

IMG_SIZE = 50  # original patch size in IDC dataset

# Load all images + labels
X, y = [], []
all_imgs = glob.glob('breast_cancer_data/**/*.png', recursive=True)

print("Loading images...")
for path in all_imgs:
    label = 1 if '/1/' in path else 0   # 1=malignant, 0=benign
    img = cv2.imread(path)
    if img is None: continue
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    X.append(img)
    y.append(label)

X = np.array(X, dtype=np.float32) / 255.0   # normalize to [0,1]
y = np.array(y)

print(f"✅ Total images: {len(X)}")
print(f"   Benign (0):    {Counter(y)[0]}")
print(f"   Malignant (1): {Counter(y)[1]}")

# Train / Validation / Test split  (70 / 15 / 15)
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp)

print(f"\nSplit sizes:")
print(f"  Train : {len(X_train)}")
print(f"  Val   : {len(X_val)}")
print(f"  Test  : {len(X_test)}")


# ── Step 8: CLASS IMBALANCE ────────────────────────────────────────────────────
import matplotlib.pyplot as plt
from sklearn.utils.class_weight import compute_class_weight

# Visualize imbalance
labels, counts = np.unique(y_train, return_counts=True)
plt.figure(figsize=(6,4))
plt.bar(['Benign (0)', 'Malignant (1)'], counts, color=['steelblue','tomato'])
plt.title("Class Distribution in Training Set")
plt.ylabel("Count")
for i, c in enumerate(counts):
    plt.text(i, c+100, str(c), ha='center', fontweight='bold')
plt.tight_layout(); plt.show()

# Compute class weights to penalize majority class
class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
class_weight_dict = {0: class_weights[0], 1: class_weights[1]}
print(f"Class weights: {class_weight_dict}")

# ── Step 9: CNN MODEL ─────────────────────────────────────────────────────────
import tensorflow as tf
from tensorflow.keras import layers, models

def build_cnn(input_shape=(50, 50, 3)):
    model = models.Sequential([
        # Block 1 — Edge/texture detection
        layers.Conv2D(32, (3,3), activation='relu', padding='same', input_shape=input_shape),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3,3), activation='relu', padding='same'),
        layers.MaxPooling2D(2,2),
        layers.Dropout(0.25),

        # Block 2 — Pattern detection
        layers.Conv2D(64, (3,3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3,3), activation='relu', padding='same'),
        layers.MaxPooling2D(2,2),
        layers.Dropout(0.25),

        # Block 3 — High-level features
        layers.Conv2D(128, (3,3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2,2),
        layers.Dropout(0.40),

        # Classifier head
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.50),
        layers.Dense(1, activation='sigmoid')   # binary output
    ])
    return model

model = build_cnn()
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss='binary_crossentropy',
    metrics=['accuracy',
             tf.keras.metrics.AUC(name='auc'),
             tf.keras.metrics.Precision(name='precision'),
             tf.keras.metrics.Recall(name='recall')]
)
model.summary()

# ── Step 10: DATA AUGMENTATION (uses your transformation principles!) ──────────
from tensorflow.keras.preprocessing.image import ImageDataGenerator

train_datagen = ImageDataGenerator(
    rotation_range=20,          # geometric transform
    width_shift_range=0.1,      # translation
    height_shift_range=0.1,
    horizontal_flip=True,       # flip
    vertical_flip=True,
    zoom_range=0.1,             # scale
    brightness_range=[0.8,1.2], # intensity transform
    fill_mode='nearest'         # interpolation at borders
)

# Only rescaling for val/test (no augmentation)
val_datagen = ImageDataGenerator()

train_gen = train_datagen.flow(X_train, y_train, batch_size=64)
val_gen   = val_datagen.flow(X_val,   y_val,   batch_size=64, shuffle=False)

# Preview augmented images
sample = X_train[:1]
aug_iter = train_datagen.flow(sample, batch_size=1)
fig, axes = plt.subplots(1, 8, figsize=(18, 3))
fig.suptitle("Augmented Training Samples", fontsize=12)
for ax in axes:
    ax.imshow(next(aug_iter)[0])
    ax.axis('off')
plt.tight_layout(); plt.show()

# ── Step 11: TRAINING ─────────────────────────────────────────────────────────
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

callbacks = [
    EarlyStopping(monitor='val_auc', patience=8, mode='max', restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, verbose=1),
    ModelCheckpoint('best_model.h5', monitor='val_auc', save_best_only=True, mode='max')
]

history = model.fit(
    train_gen,
    epochs=40,
    validation_data=val_gen,
    class_weight=class_weight_dict,
    callbacks=callbacks,
    verbose=1
)


# ── Step 12: TRAINING CURVES ──────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Training History", fontsize=14, fontweight='bold')

for ax, metric, title in zip(axes,
    ['loss', 'accuracy', 'auc'],
    ['Loss', 'Accuracy', 'AUC']):
    ax.plot(history.history[metric],       label='Train', linewidth=2)
    ax.plot(history.history[f'val_{metric}'], label='Val', linewidth=2, linestyle='--')
    ax.set_title(title); ax.set_xlabel("Epoch"); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()

# ── Step 13: EVALUATION ───────────────────────────────────────────────────────
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_curve, auc, ConfusionMatrixDisplay)

# Predictions
y_pred_prob = model.predict(X_test, verbose=0).flatten()
y_pred      = (y_pred_prob >= 0.5).astype(int)

# Classification Report
print("=" * 50)
print("CLASSIFICATION REPORT")
print("=" * 50)
print(classification_report(y_test, y_pred,
      target_names=['Benign', 'Malignant']))

# Confusion Matrix
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Model Evaluation", fontsize=14, fontweight='bold')

cm = confusion_matrix(y_test, y_pred)
ConfusionMatrixDisplay(cm, display_labels=['Benign','Malignant']).plot(ax=axes[0], colorbar=False)
axes[0].set_title("Confusion Matrix")

# ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
roc_auc = auc(fpr, tpr)
axes[1].plot(fpr, tpr, color='tomato', lw=2, label=f'AUC = {roc_auc:.3f}')
axes[1].plot([0,1],[0,1],'k--')
axes[1].set_xlabel("False Positive Rate"); axes[1].set_ylabel("True Positive Rate")
axes[1].set_title("ROC Curve"); axes[1].legend(); axes[1].grid(alpha=0.3)

# Precision-Recall Curve
from sklearn.metrics import precision_recall_curve
prec, rec, _ = precision_recall_curve(y_test, y_pred_prob)
axes[2].plot(rec, prec, color='steelblue', lw=2)
axes[2].set_xlabel("Recall"); axes[2].set_ylabel("Precision")
axes[2].set_title("Precision-Recall Curve"); axes[2].grid(alpha=0.3)
plt.tight_layout(); plt.show()


# ── Step 14: PREDICT ON NEW IMAGES ────────────────────────────────────────────
def predict_image(img_path, model):
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (50, 50)).astype(np.float32) / 255.0
    prob = model.predict(img[np.newaxis, ...], verbose=0)[0][0]
    label = "🔴 MALIGNANT" if prob >= 0.5 else "🟢 BENIGN"
    return label, prob

# Show predictions on 10 test images
fig, axes = plt.subplots(2, 5, figsize=(18, 8))
fig.suptitle("Predictions on Test Images", fontsize=14, fontweight='bold')

test_paths = glob.glob('breast_cancer_data/**/*.png', recursive=True)[-10:]
for ax, path in zip(axes.ravel(), test_paths):
    label, prob = predict_image(path, model)
    img_disp = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    true_label = "Malignant" if '/1/' in path else "Benign"
    ax.imshow(img_disp)
    color = 'red' if 'MALIGNANT' in label else 'green'
    ax.set_title(f"Pred: {label}\nConf: {prob:.2f}\nTrue: {true_label}",
                 color=color, fontsize=8)
    ax.axis('off')
plt.tight_layout(); plt.show()