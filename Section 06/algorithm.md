# 🎓 Digital Image Processing (DIP) — Section 6
## Visual Algorithm Guide & Pseudocode
### Frequency Domain Filtering (FFT): Ideal & Gaussian Low Pass / High Pass

> **For Teaching Assistants & Students:**  
> This guide visually breaks down filtering in the **frequency domain** **before** writing Python code.  
> *Tip: In VS Code, press `Ctrl + K, V` to open the visual Markdown Preview with interactive flowcharts and formulas.*

---

## 🗺️ The Big Picture: What Are We Doing?

In **Sections 4 & 5** a small $3 \times 3$ mask slid over the pixels (**spatial domain**).  
In **Section 6** we move the **whole image** to the **frequency domain** with the FFT, **multiply** it by a mask $H(u, v)$ of the same size, and move it back:
$$G(u, v) = F(u, v) \cdot H(u, v) \qquad \Longleftrightarrow \qquad g = f * h \ \text{(convolution theorem)}$$

- **Low frequencies** (near the center after `fftshift`) = flat regions, smooth skin, background, average brightness.
- **High frequencies** (near the borders) = edges, fine detail, **noise**.

```
┌──────────────────────────────────────────────────────────────────┐
│                 THE FFT FILTERING PIPELINE (BOTH PROGRAMS)       │
└──────────────────────────────────────────────────────────────────┘

  f(x,y) ─fft2─▶ F(u,v) ─fftshift─▶ centered F ─× H(u,v)─▶ G ─ifftshift─▶ ─ifft2─▶ abs ─▶ g(x,y)
  image          DC in the          DC in the     the mask       filtered                 filtered
                 top-left corner    CENTER        (0..1)         spectrum                 image
```

```
┌──────────────────────────────────────────────────────────────────┐
│               FILTERS COVERED IN THIS SECTION (R = 50)           │
└──────────────────────────────────────────────────────────────────┘

   1. Ideal LP / HP (sharp cutoff)          2. Gaussian LP / HP (smooth cutoff)
   ┌─────────────┐  ┌─────────────┐         ┌─────────────┐  ┌─────────────┐
   │             │  │█████████████│         │  ░░░░░░░░░  │  │██▓▓▓▓▓▓▓▓▓██│
   │    █████    │  │████     ████│         │ ░▒▒▓▓▓▓▓▒▒░ │  │▓▓▒▒░░░░░▒▒▓▓│
   │   ███████   │  │███       ███│         │ ░▒▓█████▓▒░ │  │▓▒░       ░▒▓│
   │    █████    │  │████     ████│         │ ░▒▒▓▓▓▓▓▒▒░ │  │▓▓▒▒░░░░░▒▒▓▓│
   │             │  │█████████████│         │  ░░░░░░░░░  │  │██▓▓▓▓▓▓▓▓▓██│
   └─────────────┘  └─────────────┘         └─────────────┘  └─────────────┘
       LP: 1 inside     HP: 1 outside           LP: e^(-D²/2R²)  HP: 1 - LP
       → ringing ⚠️                             → no ringing ✅
```

### 📏 Distance From the Center
Every mask value depends only on the distance of $(u, v)$ from the center $(crow, ccol)$:
$$D(u, v) = \sqrt{(u - crow)^2 + (v - ccol)^2}$$
For `image.png` ($148 \times 148$): center $= (74, 74)$, farthest corner $D \approx 104.7$, cutoff $R = 50$.

### ⚠️ Why `fftshift` / `ifftshift`?
`fft2` puts the DC component (the average brightness) in the **top-left corner**. `fftshift` moves it to the **center**, so a circle around the center = low frequencies. Before `ifft2` we must **undo** the shift with `ifftshift`, otherwise the image comes back scrambled.

### ⚠️ Why `np.abs` at the End?
`ifft2` returns **complex** numbers. The imaginary parts are only tiny rounding errors (the masks are symmetric), so `np.abs` turns the result back into a real image we can display.

---

## 1️⃣ Algorithm 1: Ideal Low Pass & Ideal High Pass

### 💡 Concept
A **binary** mask with a sharp wall at $D = R$:
$$H_{LP}(u, v) = \begin{cases} 1 & D \le R \\ 0 & D > R \end{cases}
\qquad
H_{HP}(u, v) = \begin{cases} 0 & D \le R \\ 1 & D > R \end{cases}
\qquad
H_{HP} = 1 - H_{LP}$$

| Filter | Keeps | Removes | Output |
| :--- | :--- | :--- | :--- |
| **Ideal LP** | Frequencies inside the circle | Edges, detail, noise | Blurred image |
| **Ideal HP** | Frequencies outside the circle | DC + flat regions | Dark image with bright edges / noise |

```
  Mask profile through the center       →   Equivalent spatial filter (sinc-like)
  H                                          h
1 ┤    ┌──────┐                               ┤      ╭╮
  │    │      │     sharp walls               │  ╭╮ ╭╯╰╮ ╭╮       ripples around
0 ┼────┘      └────▶ D                        ┼──╯╰─╯  ╰─╯╰──▶ x  every strong edge
     -R   0   R                                                    = RINGING ⚠️
```

### 📋 Pseudocode
```text
ALGORITHM IdealFilters(GRAY_IMG, R):
    1. img ← array(GRAY_IMG);  rows, cols ← shape
    2. F ← fftshift(fft2(img))
    3. crow, ccol ← rows // 2, cols // 2
    4. mask_low  ← zeros(rows, cols)
       mask_high ← ones(rows, cols)
    5. FOR u from 0 TO rows-1 DO:
         FOR v from 0 TO cols-1 DO:
             D ← sqrt((u - crow)² + (v - ccol)²)
             IF D ≤ R THEN:
                 mask_low[u, v]  ← 1
                 mask_high[u, v] ← 0
         END FOR
       END FOR
    6. img_low  ← |ifft2(ifftshift(F * mask_low))|
       img_high ← |ifft2(ifftshift(F * mask_high))|
    7. RETURN img_low, img_high
```
*(The professor's code builds the two masks in two separate double loops; the result is the same.)*

### 🔄 Flowchart
```mermaid
flowchart TD
    Start([Start]) --> Read["Read image.png as grayscale 'L' → NumPy array"]
    Read --> FFT["f = fft2(img)<br/>fshift = fftshift(f)"]
    FFT --> Center["crow, ccol = rows//2, cols//2<br/>R = 50"]
    Center --> Init["mask_Low = zeros (uint8)<br/>mask_High = ones (uint8)"]
    Init --> Loop{"More (u, v)?"}
    Loop -- Yes --> Dist["D = √((u-crow)² + (v-ccol)²)"]
    Dist --> Check{"D ≤ R ?"}
    Check -- Yes --> Set["mask_Low[u,v] = 1<br/>mask_High[u,v] = 0"]
    Check -- No --> Loop
    Set --> Loop
    Loop -- No --> Mult["filterlow = fshift × mask_Low<br/>filterhigh = fshift × mask_High"]
    Mult --> Back["img_Low = |ifft2(ifftshift(filterlow))|<br/>img_High = |ifft2(ifftshift(filterhigh))|"]
    Back --> Show["Display Original | Ideal LP | Ideal HP"]
    Show --> End([Done])
```

---

## 2️⃣ Algorithm 2: Gaussian Low Pass & Gaussian High Pass

### 💡 Concept
A **smooth** bell-shaped mask ($R$ plays the role of $\sigma$):
$$H_{LP}(u, v) = e^{-D^2(u, v) / 2R^2}
\qquad\qquad
H_{HP}(u, v) = 1 - e^{-D^2(u, v) / 2R^2}$$

| $D$ | $0$ | $R/2$ | $R$ | $2R$ | $3R$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| $H_{LP}$ | $1.000$ | $0.882$ | $0.607$ | $0.135$ | $0.011$ |
| $H_{HP}$ | $0.000$ | $0.118$ | $0.393$ | $0.865$ | $0.989$ |

```
  H                                        H
1 ┤      ╭──╮       Gaussian LP          1 ┤──╮          ╭──    Gaussian HP
  │    ╭─╯  ╰─╮     no walls               │   ╰╮      ╭╯       = 1 − LP
  │  ╭─╯      ╰─╮                          │    ╰─╮  ╭─╯
0 ┼──╯     0    ╰──▶ D                   0 ┼──────╰──╯──────▶ D
```
- ✅ The Fourier Transform of a Gaussian is **also a Gaussian** (no ripples) → **no ringing**.
- ⚠️ With the **same** $R$, the Gaussian LP passes more high frequencies than the ideal LP (its tail continues past $R$), so it blurs **less** and keeps more noise.
- The mask must be **`float32`**: values like $0.607$ cannot be stored in `uint8`.

### 📋 Pseudocode
```text
ALGORITHM GaussianFilters(GRAY_IMG, R):
    1. img ← GRAY_IMG;  rows, cols ← shape
    2. F ← fftshift(fft2(img))
    3. crow, ccol ← rows // 2, cols // 2
    4. mask_low ← zeros(rows, cols)  as float
    5. FOR u from 0 TO rows-1 DO:
         FOR v from 0 TO cols-1 DO:
             D ← sqrt((u - crow)² + (v - ccol)²)
             mask_low[u, v] ← exp(-D² / (2·R²))
         END FOR
       END FOR
    6. mask_high ← 1 - mask_low                      // no second loop needed
    7. img_low  ← |ifft2(ifftshift(F * mask_low))|
       img_high ← |ifft2(ifftshift(F * mask_high))|
    8. RETURN img_low, img_high
```

### 🔄 Flowchart
```mermaid
flowchart TD
    Start([Start]) --> Read["cv2.imread('image.png', IMREAD_GRAYSCALE)"]
    Read --> FFT["f = fft2(img)<br/>fshift = fftshift(f)"]
    FFT --> Center["crow, ccol = rows//2, cols//2<br/>R = 50"]
    Center --> Init["mask_G_low = zeros (float32)"]
    Init --> Loop{"More (u, v)?"}
    Loop -- Yes --> Dist["D = √((u-crow)² + (v-ccol)²)"]
    Dist --> Gauss["mask_G_low[u,v] = exp(-D² / 2R²)"]
    Gauss --> Loop
    Loop -- No --> HP["mask_G_high = 1 - mask_G_low"]
    HP --> Mult["G_low_freq = fshift × mask_G_low<br/>G_high_freq = fshift × mask_G_high"]
    Mult --> Back["img_G_low = |ifft2(ifftshift(G_low_freq))|<br/>img_G_high = |ifft2(ifftshift(G_high_freq))|"]
    Back --> Show["Display Gaussian LP | Gaussian HP"]
    Show --> End([Done])
```

---

## 📊 Summary Comparison for Students

| Filter | Type | Mask $H(u, v)$ | Mask dtype | Transition | Ringing? | Output in code |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **1. Ideal LP** | Low pass | $1$ if $D \le R$, else $0$ | `uint8` | Sharp | ✅ Yes | Blurred, less noise, faint ripples |
| **1. Ideal HP** | High pass | $0$ if $D \le R$, else $1$ | `uint8` | Sharp | ✅ Yes | Dark, bright edges + noise |
| **2. Gaussian LP** | Low pass | $e^{-D^2/2R^2}$ | `float32` | Smooth | ❌ No | Natural blur |
| **2. Gaussian HP** | High pass | $1 - e^{-D^2/2R^2}$ | `float32` | Smooth | ❌ No | Edges + noise, no ripples |

> **Rule of thumb:** filtering in frequency = **multiplication**; **HP = 1 − LP**; **smaller $R$** → stronger blur (LP) / only the finest details (HP). Prefer **Gaussian** over Ideal to avoid ringing.
