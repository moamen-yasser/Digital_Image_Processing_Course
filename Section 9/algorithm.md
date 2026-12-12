# 🎓 Digital Image Processing (DIP) — Section 9
## Visual Algorithm Guide & Pseudocode
### Image Feature Extraction: Color, Texture (GLCM) & Shape (HOG) → Image Classification

> **For Teaching Assistants & Students:**  
> This guide visually breaks down **feature extraction** **before** writing Python code.  
> *Tip: In VS Code, press `Ctrl + K, V` to open the visual Markdown Preview with interactive flowcharts and formulas.*

---

## 🗺️ The Big Picture: What Are We Doing?

Section 8 **segmented** the image (gave a label to every **pixel**).  
**Section 9** describes the **whole image** with a short list of numbers, a **feature vector**, and gives it to a classifier that decides what the image **is** (e.g. *healthy* leaf vs *diseased* leaf).

A $256 \times 256 \times 3$ image has $196\,608$ raw values. A feature vector keeps only the **useful information**:

| Feature type | Question it answers | Tool (ready-made library) | Program |
| :--- | :--- | :--- | :--- |
| **Color** | *Which colors* appear, and how much? | `cv2.calcHist` | **1** |
| **Texture** | Is the surface *smooth or rough*? | `graycomatrix` / `graycoprops` (scikit-image) | **2** |
| **Shape / edges** | *Which directions* do the edges go? | `hog` (scikit-image) | **3** |
| **All three** | Healthy or diseased? | `np.hstack` + `RandomForestClassifier` (scikit-learn) | **4, 5** |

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
| `fig.jpg` | One apple leaf with **Cedar apple rust** (orange-yellow spots) | Programs 1, 2, 3 |
| `dataset/healthy/` | **20** healthy apple leaves | Program 4 (training + testing) |
| `dataset/diseased/` | **20** apple leaves with Cedar apple rust | Program 4 (training + testing) |
| `test_healthy.jpg`, `test_diseased.jpg` | **2 new leaves** that are **not** in the dataset | Program 5 |

> **Why 20 images per class and not 2?** `train_test_split(..., test_size=0.2, stratify=y)` needs **at least one test image per class**. With only 2 images per folder (4 total) the test set would have 1 image → the code crashes. 20 per class → 32 for training, 8 for testing.

---

## 1️⃣ Algorithm 1: Color Features (Color Histogram)

### 💡 Concept
Count how many pixels fall in each **range (bin)** of intensity, **separately for each channel** (Blue, Green, Red). A healthy leaf is mostly dark green; a diseased leaf has extra **yellow/orange** (high Red + high Green) pixels from the rust spots → the histograms are different.

### 🧮 Bins
With **32 bins** over $[0, 256)$, every bin is $256 / 32 = 8$ gray levels wide:

$$\text{bin}(v) = \left\lfloor \frac{v}{8} \right\rfloor \qquad \text{e.g. } v = 200 \Rightarrow \text{bin } 25$$

```
 Blue channel              Green channel             Red channel
 bins 0 … 31               bins 0 … 31               bins 0 … 31
 ┌────────────────┐        ┌────────────────┐        ┌────────────────┐
 │▁▂▅▇▅▃▂▁▁▃▇▅▁   │   +    │ ▁▂▃▅▇▅▃▇█▅▁    │   +    │ ▁▃▂▃▅▃▂▃▇█▆▁   │   =   96 numbers
 └────────────────┘        └────────────────┘        └────────────────┘
   features 0–31             features 32–63            features 64–95
```

### ⚖️ Why Normalize?
`cv2.normalize(hist, hist)` uses the **L2 norm** by default: it divides the histogram by $\sqrt{\sum h_k^2}$ → the vector has **length 1**.
A $1000 \times 1000$ image has 15× more pixels than a $256 \times 256$ one; without normalizing, a **big image** would look like a **different** image. After normalizing only the **shape** of the histogram matters.

> ⚠️ OpenCV reads images as **BGR**: channel `0` = Blue, `1` = Green, `2` = Red. To **show** the image with Matplotlib we convert it: `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)`.

### 📋 Pseudocode
```text
ALGORITHM ColorHistogramFeatures(IMAGE, BINS = 32):
    1. img ← read IMAGE (BGR)
    2. features ← empty list
    3. FOR channel IN (Blue, Green, Red):
           hist ← count pixels of this channel in BINS equal ranges over [0, 256)
           hist ← hist / ||hist||                       // L2 normalization
           append hist to features
    4. RETURN features                                  // 3 × BINS = 96 numbers
```

### 🔄 Flowchart
```mermaid
flowchart TD
    Start([Start]) --> Read["img = cv2.imread('fig.jpg')  (BGR)"]
    Read --> Loop{"channel in 0, 1, 2"}
    Loop -->|each channel| Hist["hist = cv2.calcHist([img], [channel], None, [32], [0, 256])"]
    Hist --> Norm["cv2.normalize(hist, hist)  (L2)"]
    Norm --> Ext["hist_features.extend(hist.flatten())"]
    Ext --> Loop
    Loop -->|done| Vec["color_vector = np.array(hist_features)  → (96,)"]
    Vec --> Show["Plot image | 3 histograms | feature vector"]
    Show --> End([Done])
```

---

## 2️⃣ Algorithm 2: Texture Features (GLCM)

### 💡 Concept
A histogram says **which** gray levels appear, but **not where**. Two images can have the **same histogram** and a completely different texture (smooth gradient vs. noisy checkerboard).
The **GLCM** (Gray-Level Co-occurrence Matrix) counts **pairs of neighboring pixels**:

$$\text{GLCM}(i, j) = \text{how many times a pixel with value } i \text{ has a neighbor with value } j$$

`distances=[1], angles=[0]` → the neighbor is **1 pixel to the right**.

### ✏️ Worked Example (4 gray levels)
```
   Image (4 × 4)            GLCM (right neighbor)        symmetric=True  (GLCM + GLCMᵀ)
                               j=0  j=1  j=2  j=3               j=0  j=1  j=2  j=3
   0  0  1  1           i=0 [  2    2    1    0 ]        i=0 [  4    2    1    0 ]
   0  0  1  1           i=1 [  0    2    0    0 ]        i=1 [  2    4    0    0 ]
   0  2  2  2           i=2 [  0    0    3    1 ]        i=2 [  1    0    6    1 ]
   2  2  3  3           i=3 [  0    0    0    1 ]        i=3 [  0    0    1    2 ]
                                                          total = 24 pairs
```
e.g. GLCM$(0,1) = 2$: the pair "0 then 1" appears **twice** (rows 1 and 2).  
- `symmetric=True` → count the pair in **both directions** (left↔right is the same texture).  
- `normed=True` → divide by the total ($24$) → $P(i, j)$ = **probability** of the pair.  
- `levels=256` → for our 8-bit image the GLCM is a $256 \times 256$ matrix.

**Reading the GLCM:** values on the **diagonal** ($i = j$) mean neighbors are **similar** → smooth. Values **far from the diagonal** mean sudden changes → rough / edges.

### 🧮 The 4 Haralick Properties (`graycoprops`)
| Property | Formula | High value means… | 4 × 4 example |
| :--- | :--- | :--- | :---: |
| **Contrast** | $\sum_{i,j} P(i,j)\,(i - j)^2$ | Big differences between neighbors (rough, spots, edges) | $0.583$ |
| **Homogeneity** | $\sum_{i,j} \dfrac{P(i,j)}{1 + (i - j)^2}$ | Neighbors are similar (smooth) | $0.808$ |
| **Energy** | $\sqrt{\sum_{i,j} P(i,j)^2}$ | Few pair types repeat a lot (uniform / regular) | $0.382$ |
| **Correlation** | $\sum_{i,j} \dfrac{(i - \mu_i)(j - \mu_j)\,P(i,j)}{\sigma_i\,\sigma_j}$ | A pixel's value **predicts** its neighbor's value | $0.720$ |

Contrast by hand: off-diagonal pairs → $(0,1),(1,0)$: $4 \times 1^2$; $(0,2),(2,0)$: $2 \times 2^2$; $(2,3),(3,2)$: $2 \times 1^2$ → $\dfrac{4 + 8 + 2}{24} = 0.583$ ✅

**Result on `fig.jpg`:** contrast $= 54.27$, homogeneity $= 0.332$, energy $= 0.030$, correlation $= 0.987$ → the GLCM is a thin bright band along the diagonal (neighbors mostly similar), but with 256 levels even small differences add up to a large contrast.

### 📋 Pseudocode
```text
ALGORITHM GLCMTextureFeatures(IMAGE, d = 1, θ = 0):
    1. gray ← read IMAGE as grayscale                    // values 0 … 255
    2. G ← 256 × 256 zeros
    3. FOR every pixel (r, c) with a neighbor at (r, c + d):
           G[gray[r, c], gray[r, c + d]] += 1
    4. G ← G + Gᵀ                                        // symmetric
    5. P ← G / sum(G)                                    // normed
    6. contrast    ← Σ P(i,j) (i − j)²
       homogeneity ← Σ P(i,j) / (1 + (i − j)²)
       energy      ← √(Σ P(i,j)²)
       correlation ← Σ (i − μi)(j − μj) P(i,j) / (σi σj)
    7. RETURN [contrast, homogeneity, energy, correlation]
```

### 🔄 Flowchart
```mermaid
flowchart TD
    Start([Start]) --> Read["gray = cv2.imread('fig.jpg', cv2.IMREAD_GRAYSCALE)"]
    Read --> G["glcm = graycomatrix(gray, distances=[1], angles=[0],<br/>levels=256, symmetric=True, normed=True)"]
    G --> P1["contrast = graycoprops(glcm, 'contrast')[0, 0]"]
    G --> P2["homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]"]
    G --> P3["energy = graycoprops(glcm, 'energy')[0, 0]"]
    G --> P4["correlation = graycoprops(glcm, 'correlation')[0, 0]"]
    P1 --> V["texture_vector = [contrast, homogeneity, energy, correlation]"]
    P2 --> V
    P3 --> V
    P4 --> V
    V --> Show["Plot gray image | GLCM (log) | 4 properties"]
    Show --> End([Done])
```

> **Why `[0, 0]`?** `graycoprops` returns a table with one row per **distance** and one column per **angle**. We gave 1 distance and 1 angle → a $1 \times 1$ table → `[0, 0]` takes the single number.

---

## 3️⃣ Algorithm 3: Shape / Edge Features (HOG)

### 💡 Concept
**HOG** = **H**istogram of **O**riented **G**radients. It describes the **shape** of an object by the **directions of its edges**, measured in small regions.

```
  1. Gradients               2. Cells (8 × 8 px)             3. Histogram per cell          4. Blocks (2 × 2 cells)
  (Sobel-like, Section 5)    one histogram per cell          9 bins over 0°–180°            normalized together
  gx, gy per pixel           ┌──┬──┬──┬──┐                   ▇                              ┌─────┬─────┐
  magnitude = √(gx²+gy²)     │  │  │  │  │                   ▇ ▃     ▅                      │cell │cell │ ──▶ 4 × 9 = 36
  angle = atan(gy / gx)      ├──┼──┼──┼──┤                   ▇ ▇ ▁ ▂ ▇ ▁ ▁ ▃ ▁              ├─────┼─────┤     numbers
                             │  │  │  │  │                   0° 20° … 160°                  │cell │cell │
                             └──┴──┴──┴──┘                   (each pixel votes with its     └─────┴─────┘
                                                              magnitude into its angle bin)  block slides 1 cell
```

1. Compute the **gradient** (magnitude + direction) of every pixel, like Sobel in Section 5.
2. Divide the image into **cells** of $8 \times 8$ pixels.
3. In each cell build a **histogram of 9 directions** ($0°, 20°, \dots, 160°$); each pixel adds its **magnitude** to the bin of its **direction**.
4. Group $2 \times 2$ cells into a **block** and **normalize** it (so light/dark lighting does not matter). Blocks **overlap**: they slide by 1 cell.
5. Concatenate all block vectors → the HOG feature vector.

### 🧮 Counting the HOG Length
`cv2.resize(gray, (128, 64))` → **width 128, height 64** (OpenCV takes `(width, height)`!) → array shape $64 \times 128$.

| Step | Calculation | Result |
| :--- | :--- | :---: |
| Cells | $\frac{64}{8} \times \frac{128}{8}$ | $8 \times 16$ |
| Block positions (2 × 2 cells, step 1 cell) | $(8 - 1) \times (16 - 1)$ | $7 \times 15 = 105$ |
| Numbers per block | $2 \times 2 \text{ cells} \times 9 \text{ bins}$ | $36$ |
| **Total** | $105 \times 36$ | $\mathbf{3780}$ |

> **Why resize first?** The HOG length depends on the image size. A classifier needs **every image to give the same number of features** → all images must be resized to the **same size**.

### 📋 Pseudocode
```text
ALGORITHM HOGFeatures(IMAGE, orientations = 9, cell = 8 × 8, block = 2 × 2):
    1. gray ← read IMAGE as grayscale; gray ← resize(gray, 128 × 64)
    2. FOR each pixel: gx, gy ← gradients; mag ← √(gx² + gy²); angle ← atan2(gy, gx) mod 180°
    3. FOR each 8 × 8 cell:
           hist ← 9 bins over [0°, 180°); each pixel adds mag to the bin of its angle
    4. FOR each 2 × 2 group of cells (sliding by 1 cell):
           block ← concatenate the 4 cell histograms (36 numbers)
           block ← normalize(block)
    5. RETURN concatenation of all blocks                // 105 × 36 = 3780 numbers
```

### 🔄 Flowchart
```mermaid
flowchart TD
    Start([Start]) --> Read["gray = cv2.imread('fig.jpg', cv2.IMREAD_GRAYSCALE)"]
    Read --> Resize["resized = cv2.resize(gray, (128, 64))  → 64 rows × 128 cols"]
    Resize --> H["hog_vector, hog_image = hog(resized, orientations=9,<br/>pixels_per_cell=(8, 8), cells_per_block=(2, 2), visualize=True)"]
    H --> Print["print(hog_vector.shape)  → (3780,)"]
    Print --> Show["Plot resized | HOG visualization | feature vector"]
    Show --> End([Done])
```

---

## 4️⃣ Algorithm 4: Image Classification with All Features (Random Forest)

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

## 5️⃣ Algorithm 5: Testing the Model on New Images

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

## 📊 Summary Comparison for Students

| | Color histogram | GLCM texture | HOG |
| :--- | :--- | :--- | :--- |
| Describes | **Which colors** and how much | **Smooth vs rough** surface | **Edge directions** (shape) |
| Input | Color (B, G, R) | Grayscale | Grayscale, **fixed size** |
| Keeps position info? | ❌ No | Only neighbor pairs | ✅ Yes (per cell) |
| Length here | $96$ (32 bins) / $24$ (8 bins) | $4$ | $3780$ / $1568$ |
| Good for | Ripeness, rust spots, skin color | X-rays, fabrics, leaf surface | Pedestrians, objects with a clear outline |
| Main weakness | Same colors in a different arrangement look identical | Depends on distance / angle choice | Very long; sensitive to rotation |

### 🧱 The General Recipe (Classical Machine Learning)
```
  images ──▶ resize to one size ──▶ extract_features ──▶ X (one row per image) ──▶ train / test split
                                                                                          │
  new image ──▶ SAME extract_features ──▶ clf.predict ◀── clf.fit(X_train, y_train) ◀──────┘
```

> **Rule of thumb:** a classifier is only as good as its **features**. Pick features that **differ between the classes** (here: color for orange rust spots), resize every image to **one size**, and always use the **same** `extract_features` for training and for new images.  
> *(In deep learning / CNNs, the network learns its own features instead of us choosing them by hand.)*
