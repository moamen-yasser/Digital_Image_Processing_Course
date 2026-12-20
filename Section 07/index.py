# ==============================================================================
# Digital Image Processing (DIP) - Section 7
# Frequency Domain Filtering (Fourier Transform - FFT):
# 1. Butterworth Low Pass Filter (smoothing)
# 2. Butterworth High Pass Filter (sharpening / high-frequency emphasis)
# ==============================================================================


# ------------------------------------------------------------------------------
# 1. Butterworth Low Pass Filter (FFT)
# ------------------------------------------------------------------------------
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# Parameters
cutoff = 40
order = 2

# Load image as grayscale and convert to NumPy array
img = Image.open('input.jpg').convert('L')
img_array = np.array(img)
rows, cols = img_array.shape
crow, ccol = rows // 2, cols // 2

# 1. Transform to frequency domain and shift zero-frequency to center
dft = np.fft.fft2(img_array)
dft_shift = np.fft.fftshift(dft)

# 2. Compute distance from center and create Butterworth mask
y, x = np.ogrid[:rows, :cols]
distance = np.sqrt((x - ccol)**2 + (y - crow)**2)
mask = 1 / (1 + (distance / cutoff)**(2 * order))

# 3. Apply mask and inverse transform back to spatial domain
fshift = dft_shift * mask
f_ishift = np.fft.ifftshift(fshift)
img_back = np.abs(np.fft.ifft2(f_ishift))

# 4. Clip values to valid range
filtered_array = np.clip(img_back, 0, 255).astype(np.uint8)

# 5. Show result: Original vs Butterworth Low Pass
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.title("Original")
plt.imshow(img_array, cmap='gray')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.title("Butterworth Low Pass")
plt.imshow(filtered_array, cmap='gray')
plt.axis('off')
plt.show()


# ------------------------------------------------------------------------------
# 2. Butterworth High Pass Filter - Sharpening (FFT)
# ------------------------------------------------------------------------------
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# Parameters
cutoff = 30
order = 2
sharpen_strength = 1.0  # Increase for stronger sharpening

# Load image as grayscale and convert to NumPy array
img = Image.open('input.jpg').convert('L')
img_array = np.array(img, dtype=np.float64)
rows, cols = img_array.shape
crow, ccol = rows // 2, cols // 2

# 1. Transform to frequency domain and shift zero-frequency to center
dft = np.fft.fft2(img_array)
dft_shift = np.fft.fftshift(dft)

# 2. Compute distance from center and create Butterworth High-Pass mask
y, x = np.ogrid[:rows, :cols]
distance = np.sqrt((x - ccol)**2 + (y - crow)**2)
low_pass_mask = 1 / (1 + (distance / cutoff)**(2 * order))
high_pass_mask = 1 - low_pass_mask

# 3. Apply high-pass mask and inverse transform back to spatial domain
fshift = dft_shift * high_pass_mask
f_ishift = np.fft.ifftshift(fshift)
high_freq_edges = np.real(np.fft.ifft2(f_ishift))

# 4. Add extracted edges back to the original image to sharpen
sharpened_array = img_array + (sharpen_strength * high_freq_edges)

# 5. Clip values to valid range
sharpened_array = np.clip(sharpened_array, 0, 255).astype(np.uint8)

# 6. Show result: Original vs Butterworth High Pass (Sharpened)
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.title("Original")
plt.imshow(img_array, cmap='gray')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.title("Butterworth High Pass (Sharpened)")
plt.imshow(sharpened_array, cmap='gray')
plt.axis('off')
plt.show()


# ------------------------------------------------------------------------------
# 3. Final Comparison: Original vs Low Pass vs High Pass
# ------------------------------------------------------------------------------
plt.figure(figsize=(15, 5))
plt.subplot(1, 3, 1)
plt.title("Original")
plt.imshow(img_array, cmap='gray')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.title("Butterworth Low Pass (cutoff=40)")
plt.imshow(filtered_array, cmap='gray')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.title("Butterworth High Pass - Sharpened (cutoff=30)")
plt.imshow(sharpened_array, cmap='gray')
plt.axis('off')

plt.show()
