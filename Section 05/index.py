# ==============================================================================
# Digital Image Processing (DIP) - Section 5
# Edge Detection (Sharpening / High Pass Spatial Filtering):
# 1. Sobel Operator (First-Order Derivative Edge Detection)
# 2. Laplacian Operator (Second-Order Derivative Edge Detection)
# ==============================================================================


# ------------------------------------------------------------------------------
# 1. Sobel Operator (First-Order Derivative Edge Detection)
# ------------------------------------------------------------------------------
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# Read image and convert to grayscale
img = Image.open("sob_lap-image.png").convert("L")
img = np.array(img, dtype=float)

# Sobel kernels
Gx = np.array([
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1]
])

Gy = np.array([
    [-1, -2, -1],
    [ 0,  0,  0],
    [ 1,  2,  1]
])

# Get image dimensions
rows, cols = img.shape

# Initialize gradient images
gradient_x = np.zeros((rows, cols))
gradient_y = np.zeros((rows, cols))

# Apply Sobel convolution pixel by pixel
for i in range(1, rows - 1):
    for j in range(1, cols - 1):

        region = img[i-1:i+2, j-1:j+2]

        gradient_x[i, j] = np.sum(region * Gx)
        gradient_y[i, j] = np.sum(region * Gy)

# Calculate gradient magnitude
magnitude = np.sqrt(gradient_x**2 + gradient_y**2)

# Normalize to 0-255
magnitude = magnitude / magnitude.max() * 255

# Display results
plt.figure(figsize=(12, 5))

plt.subplot(1, 3, 1)
plt.imshow(img, cmap='gray')
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(gradient_x, cmap='gray')
plt.title("Sobel X")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(magnitude, cmap='gray')
plt.title("Sobel Edge Detection")
plt.axis("off")

plt.tight_layout()
plt.show()


# ------------------------------------------------------------------------------
# 2. Laplacian Operator (Second-Order Derivative Edge Detection)
# ------------------------------------------------------------------------------
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# Read image and convert to grayscale
img = Image.open("sob_lap-image.png").convert("L")
img = np.array(img, dtype=float)

# Laplacian kernel (4-neighborhood)
kernel = np.array([
    [ 0, -1,  0],
    [-1,  4, -1],
    [ 0, -1,  0]
])

# Image dimensions
rows, cols = img.shape

# Initialize output image
laplacian = np.zeros((rows, cols))

# Apply convolution pixel by pixel
for i in range(1, rows - 1):
    for j in range(1, cols - 1):

        region = img[i-1:i+2, j-1:j+2]

        laplacian[i, j] = np.sum(region * kernel)

# Absolute values
laplacian = np.abs(laplacian)

# Normalize to 0-255
laplacian = laplacian / laplacian.max() * 255

# Display results
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(img, cmap='gray')
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(laplacian, cmap='gray')
plt.title("Laplacian Edge Detection")
plt.axis("off")

plt.tight_layout()
plt.show()
