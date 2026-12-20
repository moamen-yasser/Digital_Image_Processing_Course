# ==============================================================================
# Digital Image Processing (DIP) - Section 6
# Frequency Domain Filtering (Fourier Transform - FFT):
# 1. Ideal Low Pass & Ideal High Pass Filters
# 2. Gaussian Low Pass & Gaussian High Pass Filters
# ==============================================================================


# ------------------------------------------------------------------------------
# 1. Ideal Low Pass & Ideal High Pass Filters (FFT)
# ------------------------------------------------------------------------------
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# Read the image and convert to grayscale
img = Image.open("image.png").convert("L")
# Convert PIL Image to NumPy array
img_array = np.array(img)

# FFT
f = np.fft.fft2(img_array)
fshift = np.fft.fftshift(f)
rows, cols = img_array.shape
crow, ccol = rows//2, cols//2

# Create Ideal Low Pass Filter
R = 50
mask_Low = np.zeros((rows, cols), np.uint8)
for u in range(rows):
    for v in range(cols):
        if np.sqrt((u-crow)**2 + (v-ccol)**2) <= R:
            mask_Low[u, v] = 1

# Create Ideal High Pass Filter
mask_High = np.ones((rows, cols), np.uint8)
for u in range(rows):
    for v in range(cols):
        if np.sqrt((u-crow)**2 + (v-ccol)**2) <= R:
            mask_High[u, v] = 0

# Apply filters
filterlow = fshift * mask_Low
filterhigh = fshift * mask_High

# Back to spatial - LP
x = np.fft.ifftshift(filterlow)
img_Low = np.abs(np.fft.ifft2(x))

# Back to spatial - HP
y = np.fft.ifftshift(filterhigh)
img_High = np.abs(np.fft.ifft2(y))

# Show results
plt.figure(figsize=(20, 15))
plt.subplot(1, 3, 1)
plt.title("Original")
plt.imshow(img_array, cmap='gray')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.title("Ideal Low Pass")
plt.imshow(img_Low, cmap='gray')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.title("Ideal High Pass")
plt.imshow(img_High, cmap='gray')
plt.axis('off')

plt.show()


# ------------------------------------------------------------------------------
# 2. Gaussian Low Pass & Gaussian High Pass Filters (FFT)
# ------------------------------------------------------------------------------
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read the image as grayscale and move it to the frequency domain (FFT)
img = cv2.imread('image.png', cv2.IMREAD_GRAYSCALE)
f = np.fft.fft2(img)
fshift = np.fft.fftshift(f)
rows, cols = img.shape
crow, ccol = rows//2, cols//2

# Gaussian Filters
R = 50  # cutoff frequency

# Gaussian Low Pass Filter
mask_G_low = np.zeros((rows, cols), np.float32)
for u in range(rows):
    for v in range(cols):
        D = np.sqrt((u-crow)**2 + (v-ccol)**2)
        mask_G_low[u, v] = np.exp(-(D**2) / (2*(R**2)))

# Gaussian High Pass Filter
mask_G_high = 1 - mask_G_low

# Apply filters and go back to the spatial domain
G_low_freq = fshift * mask_G_low
G_high_freq = fshift * mask_G_high
img_G_low = np.abs(np.fft.ifft2(np.fft.ifftshift(G_low_freq)))
img_G_high = np.abs(np.fft.ifft2(np.fft.ifftshift(G_high_freq)))

# Show results
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.title("Gaussian Low Pass")
plt.imshow(img_G_low, cmap='gray')
plt.axis('off')
plt.subplot(1, 2, 2)
plt.title("Gaussian High Pass")
plt.imshow(img_G_high, cmap='gray')
plt.axis('off')
plt.show()