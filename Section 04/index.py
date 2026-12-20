# ==============================================================================
# Digital Image Processing (DIP) - Section 4
# Spatial Domain Filtering (Neighborhood Processing - Smoothing):
# 1. Average Filter (Low Pass / Smoothing - 3x3 Mean Mask)
# 2. Median Filter (Non-Linear Order-Statistic - 3x3 Neighborhood)
# ==============================================================================


# ------------------------------------------------------------------------------
# 1. Average Filter (Low Pass Spatial Domain Filtering)
# ------------------------------------------------------------------------------
# Low Pass SPatial Domain Filtering
# to observe the blurring effect
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# Read the image
img=Image.open("avg_med_image.png").convert("RGB")
# Convert PIL Image to NumPy array
img_array = np.array(img)

# Obtain number of rows and columns
# of the image
m, n, _ = img_array.shape # Get shape from NumPy array

# Develop Averaging filter(3, 3) mask
mask = np.ones([3, 3], dtype = int)
mask = mask / 9

# Convolve the 3X3 mask over the image
img_new = np.zeros([m, n])

for i in range(1, m-1):
    for j in range(1, n-1):
        temp = img_array[i-1, j-1, :] * mask[0, 0] + \
               img_array[i-1, j, :] * mask[0, 1] + \
               img_array[i-1, j + 1, :] * mask[0, 2] + \
               img_array[i, j-1, :] * mask[1, 0] + \
               img_array[i, j, :] * mask[1, 1] + \
               img_array[i, j + 1, :] * mask[1, 2] + \
               img_array[i + 1, j-1, :] * mask[2, 0] + \
               img_array[i + 1, j, :] * mask[2, 1] + \
               img_array[i + 1, j + 1, :] * mask[2, 2]

        img_new[i, j]= np.mean(temp) # Take the mean of the color channels

img_new = img_new.astype(np.uint8)
plt.figure(figsize=(10,5))
plt.subplot(1,2,1)
plt.imshow(img_array) # Use img_array for displaying the original image
plt.title("Original")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(img_new, cmap='gray') # Use cmap='gray' for grayscale output
plt.title(f"Average Filter ({3}x{3})")
plt.axis("off")

plt.tight_layout()
plt.show()


# ------------------------------------------------------------------------------
# 2. Median Filter (Median Spatial Domain Filtering)
# ------------------------------------------------------------------------------
# Median Spatial Domain Filtering

# Traverse the image. For every 3X3 area,
# find the median of the pixels and
# replace the center pixel by the median
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import cv2


# Read the image
img = Image.open("avg_med_image.png").convert("RGB")
# Convert PIL Image to NumPy array
img_array = np.array(img)

# Obtain number of rows and columns and channels
m, n, c = img_array.shape

img_new1 = np.zeros_like(img_array, dtype=np.uint8) # Create a new array with the same shape and type

for k in range(c): # Iterate over each color channel
    for i in range(1, m-1):
        for j in range(1, n-1):
            temp = [img_array[i-1, j-1, k],
                   img_array[i-1, j, k],
                   img_array[i-1, j + 1, k],
                   img_array[i, j-1, k],
                   img_array[i, j, k],
                   img_array[i, j + 1, k],
                   img_array[i + 1, j-1, k],
                   img_array[i + 1, j, k],
                   img_array[i + 1, j + 1, k]]

            temp = sorted(temp)
            img_new1[i, j, k]= temp[4] # Median is the 5th element in a sorted list of 9


plt.figure(figsize=(10,5))
plt.subplot(1,2,1)
plt.imshow(img_array) # Use img_array for displaying the original image
plt.title("Original")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(img_new1) # Display the color filtered image
plt.title(f"Median Filter ({3}x{3})")
plt.axis("off")

plt.tight_layout()
plt.show()
