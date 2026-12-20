# ==============================================================================
# Digital Image Processing (DIP) - Section 10
# Image Classification with the Section 9 features:
# 1. Image Classification (Color + Texture + HOG features -> Random Forest)
# 2. Testing the Model on New Images
# ==============================================================================


# ------------------------------------------------------------------------------
# 1. Image Classification: Color + Texture + HOG Features -> Random Forest
# ------------------------------------------------------------------------------
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.feature import graycomatrix, graycoprops, hog
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split


# 1. Full feature extraction function (color + texture + shape)
def extract_features(img_path):
    img = cv2.imread(img_path)
    if img is None:
        return None

    # Resize all images to the same size (required so all HOG vectors have the same length)
    img = cv2.resize(img, (128, 128))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # a. Color features (Color Histogram - 8 bins per channel)
    hist_features = []
    for ch in range(3):
        hist = cv2.calcHist([img], [ch], None, [8], [0, 256])
        cv2.normalize(hist, hist)
        hist_features.extend(hist.flatten())

    # b. Texture features (GLCM - very useful for X-rays and plant leaves)
    glcm = graycomatrix(
        gray, distances=[1], angles=[0], levels=256, symmetric=True, normed=True
    )
    texture_features = [
        graycoprops(glcm, prop)[0, 0]
        for prop in ("contrast", "homogeneity", "energy", "correlation")
    ]

    # c. Shape and edge features (HOG)
    hog_features = hog(
        gray, orientations=8, pixels_per_cell=(16, 16), cells_per_block=(2, 2)
    )

    # Combine all features into one row
    return np.hstack([hist_features, texture_features, hog_features])


# 2. Read the images from the folders automatically
dataset_path = "dataset"  # main folder
X, y, paths = [], [], []
class_names = sorted(os.listdir(dataset_path))  # sub-folder names are the classes

for label_idx, class_name in enumerate(class_names):
    class_folder = os.path.join(dataset_path, class_name)
    if not os.path.isdir(class_folder):
        continue

    print(f"Processing folder: {class_name} ...")
    for file_name in os.listdir(class_folder):
        file_path = os.path.join(class_folder, file_name)
        features = extract_features(file_path)
        if features is not None:
            X.append(features)
            y.append(label_idx)
            paths.append(file_path)

X = np.array(X)
y = np.array(y)
print(f"\nNumber of images: {len(X)} | Features per image: {X.shape[1]}")

# 3. Split the data and train the model
X_train, X_test, y_train, y_test, paths_train, paths_test = train_test_split(
    X, y, paths, test_size=0.2, random_state=42, stratify=y
)

clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

# 4. Evaluate the model and show a detailed report
y_pred = clf.predict(X_test)
print("\nPerformance:")
print(classification_report(y_test, y_pred, target_names=class_names))

# 5. Display the test images with true and predicted labels
plt.figure(figsize=(16, 5))

for i in range(len(paths_test)):
    plt.subplot(2, len(paths_test) // 2, i + 1)
    plt.imshow(cv2.cvtColor(cv2.imread(paths_test[i]), cv2.COLOR_BGR2RGB))
    color = "green" if y_pred[i] == y_test[i] else "red"
    plt.title(f"True: {class_names[y_test[i]]}\nPred: {class_names[y_pred[i]]}", color=color)
    plt.axis("off")

plt.suptitle("Random Forest Predictions on the Test Set")
plt.tight_layout()
plt.show()


# ------------------------------------------------------------------------------
# 2. Testing the Model on New Images (not in the dataset)
# ------------------------------------------------------------------------------
# Uses extract_features(), clf and class_names from Program 1
import cv2
import matplotlib.pyplot as plt

new_images = ["test_healthy.jpg", "test_diseased.jpg"]

plt.figure(figsize=(10, 5))

for i in range(len(new_images)):
    # Extract features for the tested image
    new_features = extract_features(new_images[i]).reshape(1, -1)
    prediction_idx = clf.predict(new_features)[0]
    confidence = clf.predict_proba(new_features).max() * 100

    print(f"{new_images[i]} -> result: {class_names[prediction_idx]} (prob.: {confidence:.1f}%)")

    plt.subplot(1, 2, i + 1)
    plt.imshow(cv2.cvtColor(cv2.imread(new_images[i]), cv2.COLOR_BGR2RGB))
    plt.title(f"{new_images[i]}\nPrediction: {class_names[prediction_idx]} ({confidence:.1f}%)")
    plt.axis("off")

plt.tight_layout()
plt.show()
