# 🎓 Digital Image Processing (DIP) — Section 10
## Visual Algorithm Guide & Pseudocode
### Image Classification: Color + Texture + HOG Features → Random Forest

> **For Teaching Assistants & Students:**  
> This guide visually breaks down the **classification pipeline** **before** writing Python code.  
> *Tip: In VS Code, press `Ctrl + K, V` to open the visual Markdown Preview with interactive flowcharts and formulas.*

---

## 🗺️ The Big Picture: What Are We Doing?

**Section 9** described one image with three kinds of features (color histogram, GLCM texture, HOG shape).  
**Section 10** computes those features for **every** image in a dataset and trains a classifier that decides what a **new** image **is** (*healthy* leaf vs *diseased* leaf).

| Step | Tool (ready-made library) | Program |
| :--- | :--- | :--- |
| Extract color + texture + HOG for every image | `cv2.calcHist`, `graycomatrix`, `hog`, `np.hstack` | **1** |
| Train and evaluate | `train_test_split`, `RandomForestClassifier`, `classification_report` (scikit-learn) | **1** |
| Predict new images | `clf.predict`, `clf.predict_proba` | **2** |

```
┌──────────────────────────────────────────────────────────────────────────┐
│                     FEATURE EXTRACTION + CLASSIFICATION                   │
└──────────────────────────────────────────────────────────────────────────┘

   image ──┬──▶ Color histogram  ──▶ [ 24 numbers ]  ─┐
           │                                           │
           ├──▶ GLCM texture     ──▶ [  4 numbers ]  ──┼──▶ np.hstack ──▶ [ 1596 numbers ] ──▶ Random Forest ──▶ "healthy" / "diseased"
           │                                           │      (one row per image)
           └──▶ HOG shape        ──▶ [1568 numbers ]  ─┘
```

### 🖼️ Images Used in This Section
All images come from the **PlantVillage** dataset (public dataset of leaf photos, $256 \times 256$ RGB, used in many plant-disease papers).

| File / folder | Content | Used in |
| :--- | :--- | :--- |
| `dataset/healthy/` | **20** healthy apple leaves | Program 1 (training + testing) |
| `dataset/diseased/` | **20** apple leaves with Cedar apple rust | Program 1 (training + testing) |
| `test_healthy.jpg`, `test_diseased.jpg` | **2 new leaves** that are **not** in the dataset | Program 2 |

> **Why 20 images per class and not 2?** `train_test_split(..., test_size=0.2, stratify=y)` needs **at least one test image per class**. With only 2 images per folder (4 total) the test set would have 1 image → the code crashes. 20 per class → 32 for training, 8 for testing.

---

## 1️⃣ Algorithm 1: Image Classification with All Features (Random Forest)

### 💡 Concept
1. Write **one function** `extract_features(path)` that returns **color + texture + HOG** for any image.
2. Loop over the folders: **folder name = class label**. Every image → **one row** of `X`; its label → `y`.
3. Split into **train (80 %)** and **test (20 %)**, train a **Random Forest**, and measure the performance on the test images.

### 📁 Dataset Folder Structure
```
dataset/
├── diseased/        ← label 0   (sorted alphabetically: "diseased" < "healthy")
│   ├── diseased_01.jpg
│   ├── ...
│   └── diseased_20.jpg
└── healthy/         ← label 1
    ├── healthy_01.jpg
    ├── ...
    └── healthy_20.jpg
```

### 🧮 The Combined Feature Vector (image resized to 128 × 128)
| Part | Settings | Count |
| :--- | :--- | :---: |
| Color histogram | 3 channels × **8** bins | $24$ |
| GLCM texture | contrast, homogeneity, energy, correlation | $4$ |
| HOG | 8 orientations, $16 \times 16$ cells → $8 \times 8$ cells → $7 \times 7$ blocks × $(2 \times 2 \times 8)$ | $49 \times 32 = 1568$ |
| **Total** | `np.hstack([...])` | $\mathbf{1596}$ |

```
            feature 0 … 23   24 … 27        28 … 1595
            ┌──────────────┬─────────┬──────────────────────────────┐
  image 1   │    color     │ texture │             HOG              │  label 0
  image 2   │    color     │ texture │             HOG              │  label 0
   ...      │     ...      │   ...   │             ...              │   ...
  image 40  │    color     │ texture │             HOG              │  label 1
            └──────────────┴─────────┴──────────────────────────────┘
                              X  (40 × 1596)                            y (40,)
```

### 🌳 Random Forest in One Picture
```
                    new image's feature vector
            ┌──────────────┼──────────────┐
            ▼              ▼              ▼
       Decision tree   Decision tree   …  Decision tree        (100 trees, n_estimators=100)
       (random rows +  (random rows +      (random rows +
        random features) random features)   random features)
            │              │              │
         healthy        diseased        healthy
            └──────────────┼──────────────┘
                     MAJORITY VOTE  →  "healthy"   (prob. = share of the votes)
```
Each tree asks simple questions like *"is feature 70 (red histogram bin) > 0.21?"*. One tree overfits; **many random trees voting** are much more reliable.

### 📏 Reading the Classification Report
| Metric | Meaning (for class *diseased*) |
| :--- | :--- |
| **Precision** | Of the leaves the model **called** diseased, how many **were** diseased? |
| **Recall** | Of the leaves that **were** diseased, how many did the model **find**? |
| **F1-score** | Balance of precision and recall: $\dfrac{2PR}{P + R}$ |
| **Support** | Number of test images of this class (here 4) |

**Result:** 40 images → 32 train / 8 test → accuracy **75 %** (6 of 8 correct).  
With only 40 images the result changes a lot with the split; **color** is the most useful feature here (a rust leaf has orange spots), while the **1568 HOG numbers** mostly describe the leaf's outline and orientation, which says little about the disease.

### 📋 Pseudocode
```text
FUNCTION extract_features(path):
    img ← read path; IF img is None: RETURN None         // skip non-image files
    img ← resize(img, 128 × 128); gray ← grayscale(img)
    color   ← 8-bin normalized histogram of B, G, R      // 24
    texture ← GLCM(gray) → contrast, homogeneity, energy, correlation   // 4
    shape   ← HOG(gray, 8 orientations, 16 × 16 cells, 2 × 2 blocks)    // 1568
    RETURN hstack(color, texture, shape)                 // 1596

ALGORITHM TrainImageClassifier(DATASET):
    1. class_names ← sorted sub-folder names of DATASET    // ["diseased", "healthy"]
    2. FOR label, class IN enumerate(class_names):
           FOR file IN DATASET/class:
               f ← extract_features(file)
               IF f is not None: X.append(f); y.append(label)
    3. X_train, X_test, y_train, y_test ← split(X, y, 20 % test, stratify = y)
    4. clf ← RandomForest(100 trees); clf.fit(X_train, y_train)
    5. y_pred ← clf.predict(X_test)
    6. PRINT classification_report(y_test, y_pred)
    7. PLOT every test image with "True" and "Pred" (green = correct, red = wrong)
```

### 🔄 Flowchart
```mermaid
flowchart TD
    Start([Start]) --> Names["class_names = sorted(os.listdir('dataset'))"]
    Names --> Loop{"for each class folder<br/>for each image file"}
    Loop -->|next file| F["features = extract_features(file_path)<br/>(color 24 + GLCM 4 + HOG 1568)"]
    F --> OK{"features is None?"}
    OK -->|No| Add["X.append(features)<br/>y.append(label_idx)"]
    OK -->|Yes| Loop
    Add --> Loop
    Loop -->|done| Arr["X = np.array(X)  (40 × 1596)<br/>y = np.array(y)"]
    Arr --> Split["train_test_split(test_size=0.2, stratify=y)"]
    Split --> Fit["clf = RandomForestClassifier(100)<br/>clf.fit(X_train, y_train)"]
    Fit --> Pred["y_pred = clf.predict(X_test)"]
    Pred --> Rep["print(classification_report(...))"]
    Rep --> Show["Plot test images: True vs Pred"]
    Show --> End([Done])
```

---

## 2️⃣ Algorithm 2: Testing the Model on New Images

### 💡 Concept
A trained model is used on images it has **never seen**. The new image must go through **exactly the same** `extract_features` function (same size, same bins, same HOG settings) → otherwise the vector length/meaning is different and the model fails.

- `extract_features(...)` returns shape `(1596,)`; `.reshape(1, -1)` → `(1, 1596)` = **one row** (scikit-learn always expects a 2-D table of samples).
- `clf.predict(...)[0]` → the class index; `class_names[idx]` → its name.
- `clf.predict_proba(...)` → the **share of the 100 trees** that voted for each class, e.g. `[[0.67, 0.33]]` (diseased, healthy) → `.max() * 100` = **67 %** confidence.

**Result:** `test_healthy.jpg` → **healthy (55 %)**, `test_diseased.jpg` → **diseased (67 %)**. Both correct, but the confidence is low, as expected from a model trained on only 32 images.

### 📋 Pseudocode
```text
ALGORITHM PredictNewImage(clf, class_names, PATH):
    1. f ← extract_features(PATH).reshape(1, −1)          // same function as training!
    2. idx ← clf.predict(f)[0]
    3. confidence ← max(clf.predict_proba(f)) × 100       // % of trees that agree
    4. PRINT class_names[idx], confidence
    5. PLOT image with title "Prediction: class (confidence %)"
```

### 🔄 Flowchart
```mermaid
flowchart TD
    Start([Start]) --> Loop{"for each new image"}
    Loop -->|next| F["new_features = extract_features(path).reshape(1, -1)"]
    F --> P["prediction_idx = clf.predict(new_features)[0]"]
    P --> C["confidence = clf.predict_proba(new_features).max() * 100"]
    C --> Out["print + plot: class_names[prediction_idx], confidence"]
    Out --> Loop
    Loop -->|done| End([Done])
```

---

## 📊 Summary

| Step | Code | Shape / result |
| :--- | :--- | :--- |
| Features of one image | `extract_features(path)` | `(1596,)` |
| Whole dataset | loop over class folders | `X` → `(40, 1596)`, `y` → `(40,)` |
| Split | `train_test_split(..., test_size=0.2, stratify=y)` | 32 train / 8 test |
| Train | `RandomForestClassifier(100).fit(X_train, y_train)` | 100 trees |
| Evaluate | `classification_report(y_test, y_pred)` | accuracy 75 % |
| New image | `clf.predict(f.reshape(1, -1))`, `predict_proba` | class + confidence |

### 🧱 The General Recipe (Classical Machine Learning)
```
  images ──▶ resize to one size ──▶ extract_features ──▶ X (one row per image) ──▶ train / test split
                                                                                          │
  new image ──▶ SAME extract_features ──▶ clf.predict ◀── clf.fit(X_train, y_train) ◀──────┘
```

> **Rule of thumb:** a classifier is only as good as its **features**. Pick features that **differ between the classes** (here: color for orange rust spots), resize every image to **one size**, and always use the **same** `extract_features` for training and for new images.  
> *(In deep learning / CNNs, the network learns its own features instead of us choosing them by hand.)*
