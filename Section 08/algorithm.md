# 🎓 Digital Image Processing (DIP) — Section 8
## Visual Algorithm Guide & Pseudocode
### Image Segmentation: Edge-Based Segmentation & KNN Color Segmentation

> **For Teaching Assistants & Students:**  
> This guide visually breaks down **image segmentation** **before** writing Python code.  
> *Tip: In VS Code, press `Ctrl + K, V` to open the visual Markdown Preview with interactive flowcharts and formulas.*

---

## 🗺️ The Big Picture: What Are We Doing?

Sections 2–7 **changed how an image looks** (enhancement, smoothing, sharpening, filtering).  
**Section 8** starts to **understand** the image: **segmentation** = dividing the image into meaningful regions (objects vs background, or one region per color / class).

There are two main ways to find regions:

| Approach | Idea | Program in this section |
| :--- | :--- | :--- |
| **Discontinuity** (edges) | Regions are separated by **sudden changes** in intensity → find the **boundaries**, then fill them | **1. Edge-based segmentation** |
| **Similarity** (classification) | Pixels that **look alike** belong to the same region → give every pixel a **label** | **2. KNN color segmentation** |

```
┌──────────────────────────────────────────────────────────────────┐
│               SEGMENTATION METHODS COVERED IN THIS SECTION       │
└──────────────────────────────────────────────────────────────────┘

   1. Edge-based (grayscale)                  2. KNN color classification (RGB)
   ┌─────────────┐   ┌─────────────┐          ┌─────────────┐   ┌─────────────┐
   │   ▓▓▓  ▓▓▓  │   │   ╭─╮  ╭─╮  │          │  🔴    🟢   │   │  0     1    │
   │  ▓▓▓▓▓ ▓▓▓▓ │──▶│  │ │  │ │ │──▶ fill   │     🔵      │──▶│     2       │
   │   ▓▓▓  ▓▓▓  │   │   ╰─╯  ╰─╯  │   holes  │  🔴    🔵   │   │  0     2    │
   └─────────────┘   └─────────────┘          └─────────────┘   └─────────────┘
       image          edges (outlines)          pixels (R,G,B)     label per pixel
```

### 🖼️ Images Used in This Section
| Program | Image | Why this image? |
| :--- | :--- | :--- |
| 1. Edge-based | `coins.png` — **Coins** ($303 \times 384$, grayscale) | The classic segmentation image from **scikit-image** (Greek coins from Pompeii). 24 coins with **clear closed outlines** on a darker background — perfect for "find the edges, then fill the inside". |
| 2. KNN color | `smarties.png` — **Smarties** ($356 \times 413$, RGB) | The classic color-segmentation sample from **OpenCV**: **red, green and blue** candies on a white background — exactly the three classes in our training data. |

---

## 1️⃣ Algorithm 1: Edge-Based Segmentation

### 💡 Concept
1. Compute the **edge strength** of every pixel with four detectors and compare them.
2. Take the cleanest one (**Canny-like** = Gaussian smoothing + Sobel), **threshold** it → binary edge map.
3. **Fill the holes** inside the closed outlines → every coin becomes a solid white object = **segmented**.

### 🧮 The Edge Detectors (from Section 5)
| Detector | Masks | Derivative | Edge strength |
| :--- | :--- | :--- | :--- |
| **Sobel** | $G_x = \begin{bmatrix}-1&0&1\\-2&0&2\\-1&0&1\end{bmatrix}$, $\ G_y = G_x^T$ | 1st | $\sqrt{G_x^2 + G_y^2}$ |
| **Prewitt** | $G_x = \begin{bmatrix}-1&0&1\\-1&0&1\\-1&0&1\end{bmatrix}$, $\ G_y = G_x^T$ | 1st | $\sqrt{G_x^2 + G_y^2}$ |
| **Laplacian** | $\begin{bmatrix}0&1&0\\1&-4&1\\0&1&0\end{bmatrix}$ | 2nd | $\lvert \nabla^2 f \rvert$ |
| **Canny-like** | Gaussian ($\sigma = 1$) **then** Sobel | 1st | $\sqrt{g_x^2 + g_y^2} > 0.15$ |

- `axis=1` → derivative along **x** (columns) → **vertical** edges; `axis=0` → along **y** (rows) → **horizontal** edges.
- **Sobel vs Prewitt:** Sobel gives the center row weight $2$ → a bit of smoothing, slightly less noise.
- **Laplacian:** no smoothing at all → very sensitive to noise and texture (the coin details light up too).
- The image is divided by $255$ first → values in $[0, 1]$, so the threshold $0.15$ is on that scale (max magnitude here ≈ $1.95$).

> **Why "Canny-like" and not Canny?** Real Canny has 4 steps: Gaussian → gradient → **non-maximum suppression** (thin edges to 1 pixel) → **hysteresis** (two thresholds). Our code does only the first two + **one** threshold → thicker edges, but that is actually **good** for filling: thick outlines are **closed**.

### 🪣 Hole Filling (`binary_fill_holes`)
```
   Edge map (True = edge)            After binary_fill_holes
   . . . . . . . . . .               . . . . . . . . . .
   . . # # # # # . . .               . . # # # # # . . .
   . # . . . . . # . .               . # # # # # # # . .
   . # . . . . . # . .     ──▶       . # # # # # # # . .      inside of a CLOSED
   . # . . . . . # . .               . # # # # # # # . .      outline → filled
   . . # # # # # . . .               . . # # # # # . . .
   . . . . . . . . . .               . . . . . . . . . .
```
A "hole" = background pixels that **cannot reach the image border**. If an outline has a **gap**, the inside leaks to the border and is **not** filled ⚠️.  
Result here: **24 coins** become solid objects (plus a few tiny noise specks).

### 📋 Pseudocode
```text
ALGORITHM EdgeBasedSegmentation(IMAGE, sigma = 1.0, T = 0.15):
    1. gray ← grayscale array(IMAGE) as float / 255            // values in [0, 1]
    2. sobel     ← sqrt(sobel_x(gray)² + sobel_y(gray)²)
    3. prewitt   ← sqrt(prewitt_x(gray)² + prewitt_y(gray)²)
    4. laplacian ← |laplace(gray)|
    5. smoothed  ← gaussian_filter(gray, sigma)
       magnitude ← sqrt(sobel_x(smoothed)² + sobel_y(smoothed)²)
    6. edges  ← magnitude > T                                  // binary edge map
    7. filled ← fill_holes(edges)                              // segmentation mask
    8. PLOT gray | sobel | prewitt | laplacian | edges | filled   (2 × 3 grid)
```

### 🔄 Flowchart
```mermaid
flowchart TD
    Start([Start]) --> Read["Image.open('coins.png').convert('L')<br/>gray = array / 255.0"]
    Read --> S["Sobel: √(sobel_x² + sobel_y²)"]
    Read --> P["Prewitt: √(prewitt_x² + prewitt_y²)"]
    Read --> L["Laplacian: |laplace(gray)|"]
    Read --> G["smoothed = gaussian_filter(gray, σ = 1)"]
    G --> M["magnitude = √(gx² + gy²)  (Sobel on smoothed)"]
    M --> T["canny_like = magnitude > 0.15"]
    T --> F["filled = binary_fill_holes(canny_like)"]
    S --> Show["Plot 2 × 3 grid of the 6 images"]
    P --> Show
    L --> Show
    F --> Show
    Show --> End([Done])
```

---

## 2️⃣ Algorithm 2: KNN Color Segmentation

### 💡 Concept
Treat **every pixel as a point** in 3-D color space $(R, G, B)$. We give the computer a few **labelled examples** (training data), and every pixel gets the label of the **majority of its $K$ nearest examples**.  
This is **supervised** segmentation: *we* decide the classes (Red = 0, Green = 1, Blue = 2).

```
                 B (255)
                  ▲   ● ● Blue (class 2)
                  │
                  │        ✕ unknown pixel → measure distance to all 6 points
                  │                         → take the K = 3 closest → majority vote
                  └──────────────────▶ G (255)   ● ● Green (class 1)
                 ╱
                ╱  ● ● Red (class 0)
          R (255)
```

### 🧮 Distance & Vote
$$d = \sqrt{(R - R_i)^2 + (G - G_i)^2 + (B - B_i)^2}$$

**Worked example** — a red-candy pixel $(200, 30, 40)$:

| Training point | $(255,0,0)$ | $(250,10,10)$ | $(0,255,0)$ | $(10,250,10)$ | $(0,0,255)$ | $(10,10,250)$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Class | 0 | 0 | 1 | 1 | 2 | 2 |
| Distance $d$ | **74.3** | **61.6** | 303.7 | 292.2 | 295.2 | **283.9** |

3 nearest → $61.6$ (class 0), $74.3$ (class 0), $283.9$ (class 2) → votes **0, 0, 2** → **class 0 (Red)** ✅

### 🧱 Reshaping: Image ⇄ Table of Pixels
```
   img (H × W × 3)          pixels = img.reshape(-1, 3)        result (H·W,)        segmented (H × W)
   ┌───────────┐            ┌─────────────────┐               ┌───┐                ┌───────────┐
   │ each cell │   ──▶      │ R   G   B       │   predict     │ 0 │   reshape      │ label per │
   │ = (R,G,B) │            │ 255 255 255     │   ───────▶    │ 0 │   ───────▶     │ pixel     │
   └───────────┘            │ 238  10  22     │               │ 1 │  (H, W)        └───────────┘
   356 × 413 × 3            │ ...             │               │...│
                            └─────────────────┘               └───┘
                            147 028 rows × 3 columns          147 028 labels
```
scikit-learn wants **one row per sample** → `reshape(-1, 3)`; after predicting, `reshape(img.shape[:2])` puts the labels back on the image grid.

### ⚠️ KNN Has No "Background" Class
Every pixel **must** be one of the 3 classes:
- **White** $(255, 255, 255)$ is at the **same** distance from every class → the 3 neighbors are one of each → **tie 1–1–1** → scikit-learn picks the **smallest label → class 0 (Red)**.
- The **dark brown** candy $(42, 6, 9)$ is closest to the red points → class 0 too.

That is why **≈ 91 %** of the pixels are class 0, and the **red candies disappear** in the result (same dark-purple label as the background). Fix: add a 4th class (e.g. white `[255, 255, 255]` → class 3) to the training data.

### 🎨 Reading the Output Colors (`cmap="viridis"`)
| Label | Class | Color on screen |
| :---: | :--- | :--- |
| 0 | Red (+ white background, brown) | Dark purple |
| 1 | Green | Teal |
| 2 | Blue | Yellow |

### 📋 Pseudocode
```text
ALGORITHM KNNColorSegmentation(IMAGE, K = 3):
    1. img ← RGB array(IMAGE)                          // H × W × 3
    2. X_train ← 6 colors (2 red, 2 green, 2 blue)
       y_train ← [0, 0, 1, 1, 2, 2]
    3. knn ← KNeighborsClassifier(K)
    4. knn.fit(X_train, y_train)                       // KNN just STORES the points
    5. pixels ← img.reshape(-1, 3)                     // (H·W) × 3
    6. FOR each pixel p:                               // done by knn.predict(pixels)
           d_i ← distance(p, X_train[i]) for all i
           label(p) ← majority class among the K smallest d_i
    7. segmented ← labels.reshape(H, W)
    8. PLOT img | segmented (viridis)
```

### 🔄 Flowchart
```mermaid
flowchart TD
    Start([Start]) --> Read["img = np.array(Image.open('smarties.png').convert('RGB'))"]
    Read --> Train["X_train = 6 RGB colors<br/>y_train = 0,0,1,1,2,2"]
    Train --> Model["knn = KNeighborsClassifier(n_neighbors=3)"]
    Model --> Fit["knn.fit(X_train, y_train)"]
    Fit --> Flat["pixels = img.reshape(-1, 3)"]
    Flat --> Pred["result = knn.predict(pixels)<br/>(3 nearest colors → majority vote)"]
    Pred --> Back["segmented = result.reshape(img.shape[:2])"]
    Back --> Show["Plot Original | KNN Segmentation (K=3)"]
    Show --> End([Done])
```

---

## 📊 Summary Comparison for Students

| | 1. Edge-based segmentation | 2. KNN color segmentation |
| :--- | :--- | :--- |
| Approach | **Discontinuity** (find boundaries) | **Similarity** (classify pixels) |
| Input | Grayscale (intensity) | Color (R, G, B) |
| Needs training data? | ❌ No | ✅ Yes (supervised) |
| Key parameters | `sigma = 1.0`, `threshold = 0.15` | `n_neighbors = 3`, training colors |
| Output | Binary mask (object / background) | Label map (0, 1, 2) |
| Main weakness | Gaps in an outline → region not filled | Every pixel forced into a class (no "other") |

### ⚖️ Edge Detectors Compared
| | Sobel | Prewitt | Laplacian | Canny-like |
| :--- | :---: | :---: | :---: | :---: |
| Derivative | 1st | 1st | 2nd | 1st |
| Smoothing | Little (weights $1,2,1$) | Very little | None | Gaussian $\sigma = 1$ |
| Noise sensitivity | Medium | Medium | **High** | **Low** |
| Output | Gray magnitude | Gray magnitude | Gray magnitude | **Binary** edges |

> **Rule of thumb:** **smooth before you differentiate**; segmentation by edges works only if the outlines are **closed**; KNN segments by **distance in color space**, so the classes are only as good as the **training colors** you give it.
