# ==============================================================================
# Digital Image Processing (DIP) - Section 9
# Image Feature Extraction:
# 1. Color Features   (Color Histogram)
# 2. Texture Features (GLCM - Haralick properties)
# 3. Shape Features   (HOG - Histogram of Oriented Gradients)
# ==============================================================================


# ------------------------------------------------------------------------------
# 1. Color Features (Color Histogram)
# ------------------------------------------------------------------------------
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load image in BGR format
img = cv2.imread("fig.jpg")

# Compute a 32-bin histogram for each channel (Blue, Green, Red)
hist_features = []
for channel in range(3):
    hist = cv2.calcHist([img], [channel], None, [32], [0, 256])
    cv2.normalize(hist, hist)  # Normalize so image size doesn't skew values
    hist_features.extend(hist.flatten())

color_vector = np.array(hist_features)
print("Color feature vector shape:", color_vector.shape)  # Output: (96,)

# Display results
plt.figure(figsize=(14, 4))

plt.subplot(1, 3, 1)
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))  # OpenCV uses BGR, Matplotlib uses RGB
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
colors = ["b", "g", "r"]
for channel in range(3):
    plt.plot(color_vector[channel * 32:(channel + 1) * 32], color=colors[channel], label=colors[channel].upper())
plt.title("32-bin Histogram per Channel")
plt.xlabel("Bin")
plt.ylabel("Normalized count")
plt.legend()

plt.subplot(1, 3, 3)
plt.bar(range(len(color_vector)), color_vector, color=["b"] * 32 + ["g"] * 32 + ["r"] * 32)
plt.title(f"Color Feature Vector {color_vector.shape}")
plt.xlabel("Feature index")

plt.tight_layout()
plt.show()


# ------------------------------------------------------------------------------
# 2. Texture Features (GLCM - Gray Level Co-occurrence Matrix)
# ------------------------------------------------------------------------------
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.feature import graycomatrix, graycoprops

# Load image as grayscale
gray = cv2.imread("fig.jpg", cv2.IMREAD_GRAYSCALE)

# Compute GLCM at distance=1 and angle=0 radians
glcm = graycomatrix(gray, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)

# Extract standard Haralick texture properties
contrast = graycoprops(glcm, "contrast")[0, 0]
homogeneity = graycoprops(glcm, "homogeneity")[0, 0]
energy = graycoprops(glcm, "energy")[0, 0]
correlation = graycoprops(glcm, "correlation")[0, 0]

texture_vector = np.array([contrast, homogeneity, energy, correlation])
print("Texture feature vector:", texture_vector)

# Display results
plt.figure(figsize=(14, 4))

plt.subplot(1, 3, 1)
plt.imshow(gray, cmap="gray")
plt.title("Grayscale Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(np.log1p(glcm[:, :, 0, 0] * 1e4), cmap="hot")  # log scale to see small values
plt.title("GLCM (d=1, angle=0) - log scale")
plt.xlabel("Gray level j (right neighbor)")
plt.ylabel("Gray level i (pixel)")

plt.subplot(1, 3, 3)
names = ["Contrast", "Homogeneity", "Energy", "Correlation"]
plt.bar(names, texture_vector, color=["tab:red", "tab:green", "tab:blue", "tab:orange"])
plt.yscale("log")  # contrast is much larger than the other three
for i, value in enumerate(texture_vector):
    plt.text(i, value, f"{value:.3f}", ha="center", va="bottom")
plt.title("Texture Feature Vector (log scale)")

plt.tight_layout()
plt.show()


# ------------------------------------------------------------------------------
# 3. Shape / Edge Features (HOG - Histogram of Oriented Gradients)
# ------------------------------------------------------------------------------
import cv2
import matplotlib.pyplot as plt
from skimage.exposure import rescale_intensity
from skimage.feature import hog

# Load and resize image to a fixed dimension (required for consistent HOG vector length)
gray = cv2.imread("fig.jpg", cv2.IMREAD_GRAYSCALE)
resized = cv2.resize(gray, (128, 64))

# Extract HOG descriptor and visualization image
hog_vector, hog_image = hog(
    resized,
    orientations=9,
    pixels_per_cell=(8, 8),
    cells_per_block=(2, 2),
    visualize=True
)

print("HOG feature vector shape:", hog_vector.shape)  # Output: (3780,)

# Display results
hog_image = rescale_intensity(hog_image, in_range=(0, 10))  # brighten the gradient lines

plt.figure(figsize=(14, 4))

plt.subplot(1, 3, 1)
plt.imshow(resized, cmap="gray")
plt.title("Resized Image (128 x 64)")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(hog_image, cmap="gray")
plt.title("HOG Visualization")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.plot(hog_vector)
plt.title(f"HOG Feature Vector {hog_vector.shape}")
plt.xlabel("Feature index")

plt.tight_layout()
plt.show()
