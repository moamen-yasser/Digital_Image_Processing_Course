# 🎓 Digital Image Processing (DIP) — Section 7
## Visual Algorithm Guide & Pseudocode
### Frequency Domain Filtering (FFT): Butterworth Low Pass / High Pass (Sharpening)

> **For Teaching Assistants & Students:**  
> This guide visually breaks down **Butterworth** filtering in the **frequency domain** **before** writing Python code.  
> *Tip: In VS Code, press `Ctrl + K, V` to open the visual Markdown Preview with interactive flowcharts and formulas.*

---

## 🗺️ The Big Picture: What Are We Doing?

**Section 6** gave us two extremes:
- **Ideal** filter → sharp wall → **ringing** ⚠️
- **Gaussian** filter → very smooth → no ringing, but no control over the steepness

**Section 7** adds the **Butterworth** filter: one formula with an extra knob, the **order $n$**, that moves smoothly between the two:
$$H_{LP}(u, v) = \frac{1}{1 + \left(\dfrac{D(u, v)}{D_0}\right)^{2n}} \qquad\qquad H_{HP}(u, v) = 1 - H_{LP}(u, v)$$

The pipeline is the **same as Section 6**:
```
┌──────────────────────────────────────────────────────────────────┐
│                 THE FFT FILTERING PIPELINE (BOTH PROGRAMS)       │
└──────────────────────────────────────────────────────────────────┘

  f(x,y) ─fft2─▶ F(u,v) ─fftshift─▶ centered F ─× H(u,v)─▶ G ─ifftshift─▶ ─ifft2─▶ g(x,y)
  image          DC in the          DC in the     Butterworth    filtered            filtered
                 top-left corner    CENTER        mask (0..1)    spectrum            image
```

```
┌──────────────────────────────────────────────────────────────────┐
│                 FILTERS COVERED IN THIS SECTION (n = 2)          │
└──────────────────────────────────────────────────────────────────┘

   1. Butterworth LP (D0 = 40)        2. Butterworth HP (D0 = 30) + add back
   ┌─────────────┐                    ┌─────────────┐      ┌─────────────┐
   │             │                    │█████████████│      │             │
   │   ░▒▓▓▓▒░   │                    │████▓▒░▒▓████│      │  original   │
   │  ░▓█████▓░  │                    │███▒     ▒███│  ──▶ │      +      │
   │   ░▒▓▓▓▒░   │                    │████▓▒░▒▓████│      │  k × edges  │
   │             │                    │█████████████│      │             │
   └─────────────┘                    └─────────────┘      └─────────────┘
     → smooth blur                      → edges (±)          → sharpened
```

### 🖼️ Image Used: `input.jpg` (Cameraman, $512 \times 512$)
The classic test image for frequency filtering: smooth **sky** (low frequencies), sharp **coat / tripod edges** and **grass texture** (high frequencies).  
Center $= (256, 256)$, farthest corner $D \approx 362$.

### 📏 Mask Values (order $n$ controls the steepness)
| $H_{LP}$ at $D =$ | $0$ | $D_0/2$ | $D_0$ | $2D_0$ | $3D_0$ | Shape |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| $n = 1$ | $1$ | $0.800$ | $0.500$ | $0.200$ | $0.100$ | Very gradual |
| $n = 2$ (**our code**) | $1$ | $0.941$ | $0.500$ | $0.059$ | $0.012$ | Smooth, almost no ringing |
| $n = 10$ | $1$ | $\approx 1.000$ | $0.500$ | $\approx 0.000$ | $\approx 0.000$ | Almost a wall → ringing |
| $n \to \infty$ | $1$ | $1$ | $0.5$ | $0$ | $0$ | = **Ideal** filter |

> At $D = D_0$ the mask is **always $0.5$**, whatever the order: $\ \dfrac{1}{1 + 1^{2n}} = \dfrac{1}{2}$.

### ⚡ New Trick: Building the Mask Without Loops (`np.ogrid`)
```
  y, x = np.ogrid[:rows, :cols]

  y = ┌ 0 ┐ (rows × 1)        x = [ 0  1  2 ... cols-1 ]  (1 × cols)
      │ 1 │
      │ ⋮ │        (x - ccol)**2 + (y - crow)**2   ──broadcasting──▶  full rows × cols matrix
      └ ⋮ ┘
```
Same distance matrix as the double `for` loops of Section 6, computed in **one line**.

---

## 1️⃣ Algorithm 1: Butterworth Low Pass (Smoothing)

### 💡 Concept
Attenuate frequencies beyond $D_0 = 40$ with a smooth curve → blur the image **without** the ripples of the Ideal LP.

```
  H_LP profile through the center (n = 2, D0 = 40)
  1.0 ┤        ╭───╮
      │      ╭─╯   ╰─╮
  0.5 ┤·····●·········●·····      ← always 0.5 at D = D0
      │   ╭─╯         ╰─╮
  0.0 ┼───╯      0      ╰───▶ D
         -D0           +D0
```

### 📋 Pseudocode
```text
ALGORITHM ButterworthLowPass(IMAGE, D0 = 40, n = 2):
    1. img ← grayscale array(IMAGE);  rows, cols ← shape
    2. crow, ccol ← rows // 2, cols // 2
    3. F ← fftshift(fft2(img))
    4. y, x ← ogrid[0..rows-1, 0..cols-1]
       D ← sqrt((x - ccol)² + (y - crow)²)          // whole matrix at once
    5. H ← 1 / (1 + (D / D0)^(2n))
    6. g ← |ifft2(ifftshift(F * H))|
    7. g ← clip(g, 0, 255) as uint8
    8. PLOT original | g
```

### 🔄 Flowchart
```mermaid
flowchart TD
    Start([Start]) --> Params["cutoff = 40, order = 2"]
    Params --> Read["Image.open('input.jpg').convert('L') → NumPy array"]
    Read --> FFT["dft = fft2(img_array)<br/>dft_shift = fftshift(dft)"]
    FFT --> Grid["y, x = np.ogrid[:rows, :cols]<br/>distance = √((x-ccol)² + (y-crow)²)"]
    Grid --> Mask["mask = 1 / (1 + (distance/cutoff)^(2·order))"]
    Mask --> Mult["fshift = dft_shift × mask"]
    Mult --> Back["img_back = |ifft2(ifftshift(fshift))|"]
    Back --> Clip["clip(0, 255) → uint8"]
    Clip --> Show["Plot Original | Butterworth Low Pass"]
    Show --> End([Done])
```

---

## 2️⃣ Algorithm 2: Butterworth High Pass → Sharpening

### 💡 Concept
1. Extract the edges with the HP mask ($D_0 = 30$): $\ \text{edges} = \mathcal{F}^{-1}\{F \cdot H_{HP}\}$
2. **Add them back** to the original: $\ g = f + k \cdot \text{edges}$ ($k$ = `sharpen_strength` $= 1.0$)

Equivalent single mask in the frequency domain (**high-frequency emphasis**):
$$G = F \cdot \big(1 + k \cdot H_{HP}\big)$$

```
  H_HP (n = 2, D0 = 30)                    1 + k·H_HP  (k = 1)
  1.0 ┤──╮           ╭──              2.0 ┤──╮           ╭──   high freq. ×2 (boosted)
      │   ╰╮       ╭╯                     │   ╰╮       ╭╯
  0.5 ┤····●·······●····              1.5 ┤····●·······●····
      │     ╰╮   ╭╯                       │     ╰╮   ╭╯
  0.0 ┼──────╰─0─╯──────▶ D           1.0 ┼──────╰─0─╯──────▶ D   low freq. ×1 (kept)
```

### ⚠️ Three Details That Matter
| Detail in the code | Why |
| :--- | :--- |
| `np.array(img, dtype=np.float64)` | `img + edges` can be $< 0$ or $> 255$; `uint8` would **wrap around** ($250 + 10 = 4$). |
| `np.real(...)` instead of `np.abs(...)` | Edges have **negative** (dark side) and **positive** (bright side) values. `abs` would destroy the dark side. |
| `np.clip(..., 0, 255)` at the end | Brings the over/undershoots back to valid pixels (≈ 4 % of the pixels here). |

### 📋 Pseudocode
```text
ALGORITHM ButterworthSharpen(IMAGE, D0 = 30, n = 2, k = 1.0):
    1. f ← grayscale array(IMAGE) as float64;  rows, cols ← shape
    2. crow, ccol ← rows // 2, cols // 2
    3. F ← fftshift(fft2(f))
    4. y, x ← ogrid[0..rows-1, 0..cols-1]
       D ← sqrt((x - ccol)² + (y - crow)²)
    5. H_LP ← 1 / (1 + (D / D0)^(2n))
       H_HP ← 1 - H_LP
    6. edges ← real(ifft2(ifftshift(F * H_HP)))     // signed values, mean ≈ 0
    7. g ← f + k · edges
    8. g ← clip(g, 0, 255) as uint8
    9. PLOT original | g
```

### 🔄 Flowchart
```mermaid
flowchart TD
    Start([Start]) --> Params["cutoff = 30, order = 2<br/>sharpen_strength = 1.0"]
    Params --> Read["Image.open('input.jpg').convert('L')<br/>→ NumPy array (float64)"]
    Read --> FFT["dft = fft2(img_array)<br/>dft_shift = fftshift(dft)"]
    FFT --> Grid["y, x = np.ogrid[:rows, :cols]<br/>distance = √((x-ccol)² + (y-crow)²)"]
    Grid --> LP["low_pass_mask = 1 / (1 + (distance/cutoff)^(2·order))"]
    LP --> HP["high_pass_mask = 1 - low_pass_mask"]
    HP --> Mult["fshift = dft_shift × high_pass_mask"]
    Mult --> Back["high_freq_edges = real(ifft2(ifftshift(fshift)))"]
    Back --> Add["sharpened = img_array + strength × high_freq_edges"]
    Add --> Clip["clip(0, 255) → uint8"]
    Clip --> Show["Plot Original | Butterworth High Pass (Sharpened)"]
    Show --> End([Done])
```

---

## 3️⃣ Final Comparison
At the end of the program the three images are plotted side by side: **Original | Butterworth Low Pass | Butterworth High Pass (Sharpened)**.

---

## 📊 Summary Comparison for Students

| Filter | Mask $H(u, v)$ | Code parameters | Back to spatial | Result |
| :--- | :--- | :--- | :--- | :--- |
| **1. Butterworth LP** | $\dfrac{1}{1 + (D/D_0)^{2n}}$ | `cutoff=40`, `order=2` | `np.abs` | Smooth blur, no visible ringing |
| **2. Butterworth HP** | $1 - H_{LP}$ | `cutoff=30`, `order=2` | `np.real` | Signed edge image |
| **2. Sharpened** | $1 + k \cdot H_{HP}$ | `sharpen_strength=1.0` | original + edges, clip | Crisper edges and texture |

### ⚖️ Ideal vs Gaussian vs Butterworth
| | Ideal (S6) | Gaussian (S6) | Butterworth (S7) |
| :--- | :---: | :---: | :---: |
| Transition | Sharp wall | Very smooth | Smooth, **tunable** ($n$) |
| $H_{LP}$ at $D = D_0$ | $1 \to 0$ | $0.607$ | $0.5$ |
| Ringing | ✅ Strong | ❌ None | ❌ Little (grows with $n$) |
| Mask built with | Double loop | Double loop | `np.ogrid` (no loop) |

> **Rule of thumb:** **HP = 1 − LP**; **larger $n$** → closer to the Ideal filter (steeper, more ringing); to **sharpen**, add the HP output back to the original in **float**, keep the **real** part, then **clip**.
