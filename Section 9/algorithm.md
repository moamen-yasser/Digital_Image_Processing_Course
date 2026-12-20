# 🎓 Digital Image Processing (DIP) — Section 9
## Visual Algorithm Guide & Pseudocode
### Image Feature Extraction: Color, Texture (GLCM) & Shape (HOG)

> **For Teaching Assistants & Students:**  
> This guide visually breaks down **feature extraction** **before** writing Python code.  
> *Tip: In VS Code, press `Ctrl + K, V` to open the visual Markdown Preview with interactive flowcharts and formulas.*

---

## 🗺️ The Big Picture: What Are We Doing?

Section 8 **segmented** the image (gave a label to every **pixel**).  
**Section 9** describes the **whole image** with a short list of numbers, a **feature vector**, that a classifier can later use to decide what the image **is** (e.g. *healthy* leaf vs *diseased* leaf, **Section 10**).

A $256 \times 256 \times 3$ image has $196\,608$ raw values. A feature vector keeps only the **useful information**:

| Feature type | Question it answers | Tool (ready-made library) | Program |
| :--- | :--- | :--- | :--- |
| **Color** | *Which colors* appear, and how much? | `cv2.calcHist` | **1** |
| **Texture** | Is the surface *smooth or rough*? | `graycomatrix` / `graycoprops` (scikit-image) | **2** |
| **Shape / edges** | *Which directions* do the edges go? | `hog` (scikit-image) | **3** |

```
   image ──┬──▶ Color histogram  ──▶ [   96 numbers ]
           ├──▶ GLCM texture     ──▶ [    4 numbers ]      ──▶  (Section 10)  classifier ──▶ "healthy" / "diseased"
           └──▶ HOG shape        ──▶ [ 3780 numbers ]
```

### 🖼️ Image Used in This Section
| File | Content | Used in |
| :--- | :--- | :--- |
| `fig.jpg` | One apple leaf with **Cedar apple rust** (orange-yellow spots), from the **PlantVillage** dataset ($256 \times 256$ RGB) | Programs 1, 2, 3 |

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

## 📊 Summary Comparison for Students

| | Color histogram | GLCM texture | HOG |
| :--- | :--- | :--- | :--- |
| Describes | **Which colors** and how much | **Smooth vs rough** surface | **Edge directions** (shape) |
| Input | Color (B, G, R) | Grayscale | Grayscale, **fixed size** |
| Keeps position info? | ❌ No | Only neighbor pairs | ✅ Yes (per cell) |
| Length here | $96$ (32 bins) | $4$ | $3780$ |
| Good for | Ripeness, rust spots, skin color | X-rays, fabrics, leaf surface | Pedestrians, objects with a clear outline |
| Main weakness | Same colors in a different arrangement look identical | Depends on distance / angle choice | Very long; sensitive to rotation |

> **Next — Section 10:** the three features are joined into **one** vector per image and fed to a **Random Forest** classifier.
