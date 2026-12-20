# 🎓 Digital Image Processing (DIP) — Section 5
## Visual Algorithm Guide & Pseudocode
### Edge Detection (High Pass Filtering): Sobel & Laplacian

> **For Teaching Assistants & Students:**  
> This guide visually breaks down edge detection with $3 \times 3$ masks in the spatial domain **before** writing Python code.  
> *Tip: In VS Code, press `Ctrl + K, V` to open the visual Markdown Preview with interactive flowcharts and formulas.*

---

## 🗺️ The Big Picture: What Are We Doing?

In **Section 4** we used **smoothing (low pass)** masks: they keep slow changes and remove noise (mask sum = 1).  
In **Section 5** we use **sharpening (high pass)** masks: they keep **fast changes** (edges) and turn flat regions into $0$ (mask sum = 0). The sliding-window formula is the same:
$$g(x, y) = \sum_{s=-1}^{1} \sum_{t=-1}^{1} w(s, t)\, f(x+s,\ y+t)$$

```
┌──────────────────────────────────────────────────────────────────┐
│               EDGE DETECTORS COVERED IN THIS SECTION             │
└──────────────────────────────────────────────────────────────────┘

   1. Sobel (1st derivative)              2. Laplacian (2nd derivative)
   Gx ┌──┬──┬──┐                            ┌──┬──┬──┐
      │-1│ 0│ 1│                            │ 0│-1│ 0│
      │-2│ 0│ 2│                            │-1│ 4│-1│
      │-1│ 0│ 1│                            │ 0│-1│ 0│
      └──┴──┴──┘                            └──┴──┴──┘
   + Gy (transposed)                        one kernel,
   |∇f| = √(Gx²+Gy²)                        all directions
   sum = 0                                  sum = 0
```

### ⚠️ The Border Problem
Both programs loop with `range(1, rows-1)` and `range(1, cols-1)`, so the outermost one-pixel frame is **never computed** and keeps its initial value `0` → a thin **black border** in every output.

### ⚠️ Why `float` for Edge Detection?
Sobel and Laplacian produce **negative** values and values **above 255** (e.g. $760$). In `uint8` these would wrap around (Section 3: $250 + 50 = 44$). So the image is converted with `np.array(img, dtype=float)`, and only normalized to $[0, 255]$ at the end.

---

## 1️⃣ Algorithm 1: Sobel Operator (Gradient, 1st Derivative)

### 💡 Concept
An edge is where the intensity **changes fast** → large first derivative. Sobel estimates the derivative in $x$ and $y$ with two kernels, then combines them:

$$G_x = \begin{bmatrix} -1 & 0 & 1 \\ -2 & 0 & 2 \\ -1 & 0 & 1 \end{bmatrix}
\quad
G_y = \begin{bmatrix} -1 & -2 & -1 \\ 0 & 0 & 0 \\ 1 & 2 & 1 \end{bmatrix}
\quad
|\nabla f| = \sqrt{G_x^2 + G_y^2}$$

| Kernel | Measures change along | Detects |
| :--- | :--- | :--- |
| $G_x$ | horizontal (left → right) | **vertical** edges |
| $G_y$ | vertical (top → bottom) | **horizontal** edges |

### 📋 Pseudocode
```text
ALGORITHM Sobel(GRAY_IMG):
    1. img ← float(GRAY_IMG);  rows, cols ← shape
    2. gx ← zeros(rows, cols);  gy ← zeros(rows, cols)
    3. FOR i from 1 TO rows-2 DO:
         FOR j from 1 TO cols-2 DO:
             region ← img[i-1 : i+2, j-1 : j+2]      // 3x3 window
             gx[i, j] ← sum(region * Gx)
             gy[i, j] ← sum(region * Gy)
         END FOR
       END FOR
    4. magnitude ← sqrt(gx² + gy²)
    5. magnitude ← magnitude / max(magnitude) * 255    // normalize
    6. RETURN gx, magnitude
```

### 🔄 Flowchart
```mermaid
flowchart TD
    Start([Start]) --> Read["Read sob_lap-image.png as grayscale 'L' → float array"]
    Read --> Kernels["Define Gx and Gy"]
    Kernels --> Init["gradient_x, gradient_y = zeros(rows, cols)"]
    Init --> Loop{"More interior pixels (i, j)?"}
    Loop -- Yes --> Region["region = img[i-1:i+2, j-1:j+2]"]
    Region --> Conv["gradient_x = Σ region·Gx<br/>gradient_y = Σ region·Gy"]
    Conv --> Loop
    Loop -- No --> Mag["magnitude = √(gx² + gy²)"]
    Mag --> Norm["magnitude = magnitude / max × 255"]
    Norm --> Show["Display Original | Sobel X | Magnitude"]
    Show --> End([Done])
```

---

## 2️⃣ Algorithm 2: Laplacian Operator (2nd Derivative)

### 💡 Concept
$$\nabla^2 f \approx f(x+1,y) + f(x-1,y) + f(x,y+1) + f(x,y-1) - 4f(x,y)$$
The code uses the negated form (center $+4$, neighbors $-1$); after `np.abs` the sign does not matter.

```
  intensity            1st derivative (Sobel)     2nd derivative (Laplacian)
       ┌─────               ┌┐                           ┌┐
       │                    ││                       ────┘│┌────
  ─────┘               ─────┘└─────                       └┘
  step edge            one thick peak              +/− pair → "double edge"
                                                   edge = zero-crossing
```
- ✅ Single kernel, responds to edges in **all directions** (isotropic).
- ❌ An isolated noisy pixel gives a **huge** response → very **noise-sensitive**.

### 📋 Pseudocode
```text
ALGORITHM Laplacian(GRAY_IMG):
    1. img ← float(GRAY_IMG);  rows, cols ← shape
    2. kernel ← [[0,-1,0], [-1,4,-1], [0,-1,0]]
    3. lap ← zeros(rows, cols)
    4. FOR i from 1 TO rows-2 DO:
         FOR j from 1 TO cols-2 DO:
             region ← img[i-1 : i+2, j-1 : j+2]
             lap[i, j] ← sum(region * kernel)
         END FOR
       END FOR
    5. lap ← |lap|
    6. lap ← lap / max(lap) * 255
    7. RETURN lap
```

### 🔄 Flowchart
```mermaid
flowchart TD
    Start([Start]) --> Read["Read sob_lap-image.png as grayscale 'L' → float array"]
    Read --> Kernel["kernel = [[0,-1,0],[-1,4,-1],[0,-1,0]]"]
    Kernel --> Init["laplacian = zeros(rows, cols)"]
    Init --> Loop{"More interior pixels (i, j)?"}
    Loop -- Yes --> Region["region = img[i-1:i+2, j-1:j+2]"]
    Region --> Conv["laplacian[i, j] = Σ region·kernel"]
    Conv --> Loop
    Loop -- No --> Abs["laplacian = |laplacian|"]
    Abs --> Norm["laplacian = laplacian / max × 255"]
    Norm --> Show["Display Original vs Laplacian"]
    Show --> End([Done])
```

---

## 📊 Summary Comparison for Students

| Filter | Category | Linear? | Rule | Output in code | Best for | Weakness |
| :--- | :--- | :---: | :--- | :--- | :--- | :--- |
| **1. Sobel** | High pass, 1st derivative | ✅ | $\sqrt{G_x^2 + G_y^2}$ | Gray edge magnitude | Robust edge detection | Thick edges, 2 kernels |
| **2. Laplacian** | High pass, 2nd derivative | ✅ | $4f - (\text{4 neighbors})$ | Gray $\lvert\nabla^2 f\rvert$ | Fine detail, all directions, sharpening | Very noise-sensitive, double edges |

> **Rule of thumb:** edge masks **sum to 0**. Smooth first (Section 4), then detect edges.
