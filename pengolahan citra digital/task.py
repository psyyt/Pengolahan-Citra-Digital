import cv2
import numpy as np
import matplotlib.pyplot as plt

# 1. Baca gambar kamu (ganti 'foto.jpg' sesuai nama file)
img_bgr = cv2.imread('foto.jpg')

# Cek apakah gambar terbaca
if img_bgr is None:
    raise ValueError("⚠️ Gambar tidak ditemukan! Pastikan file 'foto.jpg' ada di folder yang sama dengan script ini.")

# 2. Konversi ke RGB dan Grayscale
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

# 3a. Contrast Stretching (min-max normalization)
min_val, max_val = np.min(img_gray), np.max(img_gray)
contrast_stretch = ((img_gray - min_val) / (max_val - min_val) * 255).astype(np.uint8)

# 3b. Histogram Equalization
hist_eq = cv2.equalizeHist(img_gray)

# 3c. CLAHE (adaptive equalization)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
clahe_img = clahe.apply(img_gray)

# 4. Tampilkan hasil
plt.figure(figsize=(12, 8))
plt.subplot(2,3,1); plt.imshow(img_rgb); plt.title('Original RGB'); plt.axis('off')
plt.subplot(2,3,2); plt.imshow(img_gray, cmap='gray'); plt.title('Grayscale'); plt.axis('off')
plt.subplot(2,3,3); plt.imshow(contrast_stretch, cmap='gray'); plt.title('Contrast Stretching'); plt.axis('off')
plt.subplot(2,3,4); plt.imshow(hist_eq, cmap='gray'); plt.title('Histogram Equalization'); plt.axis('off')
plt.subplot(2,3,5); plt.imshow(clahe_img, cmap='gray'); plt.title('CLAHE'); plt.axis('off')
plt.tight_layout()
plt.show()

# 5. Histogram RGB
colors = ('r', 'g', 'b')
plt.figure(figsize=(8,5))
for i, col in enumerate(colors):
    hist = cv2.calcHist([img_rgb], [i], None, [256], [0,256])
    plt.plot(hist, color=col)
    plt.xlim([0,256])
plt.title('RGB Histogram of Original Image')
plt.xlabel('Pixel Intensity')
plt.ylabel('Frequency')
plt.show()
