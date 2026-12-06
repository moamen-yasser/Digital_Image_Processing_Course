# ==============================================================================
# Digital Image Processing (DIP) - Section 8
# Image Segmentation:
# 1. Edge-Based Segmentation (Sobel, Prewitt, Laplacian, Canny-like + hole filling)
# 2. Color-Based Segmentation with KNN (K-Nearest Neighbors) pixel classification
# ==============================================================================


# ------------------------------------------------------------------------------
# 1. Edge-Based Segmentation (Sobel, Prewitt, Laplacian, Canny-like)
# ------------------------------------------------------------------------------
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage

# Read image
img = Image.open("coins.png").convert("L")
gray = np.array(img, dtype=float)

# Normalize image
gray = gray / 255.0

# 1. Sobel Edge Detection
sobel_x = ndimage.sobel(gray, axis=1)
sobel_y = ndimage.sobel(gray, axis=0)

sobel = np.sqrt(sobel_x**2 + sobel_y**2)

# 2. Prewitt Edge Detection
prewitt_x = ndimage.prewitt(gray, axis=1)
prewitt_y = ndimage.prewitt(gray, axis=0)

prewitt = np.sqrt(prewitt_x**2 + prewitt_y**2)

# 3. Laplacian Edge Detection
laplacian = ndimage.laplace(gray)
laplacian = np.abs(laplacian)

# 4. Canny-like Edge Detection
smoothed = ndimage.gaussian_filter(gray, sigma=1.0)

gx = ndimage.sobel(smoothed, axis=1)
gy = ndimage.sobel(smoothed, axis=0)

magnitude = np.sqrt(gx**2 + gy**2)

# Thresholding
threshold = 0.15
canny_like = magnitude > threshold

# Segmentation using edge filling
filled = ndimage.binary_fill_holes(canny_like)

# Display results
images = [
    gray,
    sobel,
    prewitt,
    laplacian,
    canny_like,
    filled
]

titles = [
    "Original Image",
    "Sobel",
    "Prewitt",
    "Laplacian",
    "Canny-like Edges",
    "Edge-based Segmentation"
]

plt.figure(figsize=(14, 9))

for i in range(6):
    plt.subplot(2, 3, i + 1)
    plt.imshow(images[i], cmap="gray")
    plt.title(titles[i])
    plt.axis("off")

plt.tight_layout()
plt.show()


# ------------------------------------------------------------------------------
# 2. Color-Based Segmentation with KNN (K-Nearest Neighbors)
# ------------------------------------------------------------------------------
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.neighbors import KNeighborsClassifier

# 1. Read image
img = np.array(
    Image.open("smarties.png").convert("RGB")
)

# 2. Prepare training data
X_train = [
    [255, 0, 0],    # Red
    [250, 10, 10],
    [0, 255, 0],    # Green
    [10, 250, 10],
    [0, 0, 255],    # Blue
    [10, 10, 250]
]

y_train = [
    0, 0,   # Class 0
    1, 1,   # Class 1
    2, 2    # Class 2
]

# 3. Create KNN model
knn = KNeighborsClassifier(n_neighbors=3)

# 4. Train model
knn.fit(X_train, y_train)

# 5. Convert image pixels into RGB features
pixels = img.reshape(-1, 3)

# 6. Classify pixels
result = knn.predict(pixels)

# 7. Reconstruct segmented image
segmented = result.reshape(img.shape[:2])

# 8. Display results
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(img)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(segmented, cmap="viridis")
plt.title("KNN Segmentation (K=3)")
plt.axis("off")

plt.show()