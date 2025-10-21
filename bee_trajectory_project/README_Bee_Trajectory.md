# 🐝 Bee Trajectory Simulation

This project simulates the 3D movement of a point (a **bee**) governed by a **Lorenz-like system** of differential equations.

---

## 🧠 Project Overview

We simulate a dynamical system defined by:

\[
\dot{x} = a (y - b), \quad
\dot{y} = b x - y - xz, \quad
\dot{z} = xy - c z
\]

where:

| Parameter | Meaning | Default |
|------------|----------|----------|
| a | sensitivity of x to y | 10.0 |
| b | rate of change in y | 28.0 |
| c | damping in z | 2.667 |

Initial conditions:
\( x_0 = 0, \; y_0 = 1, \; z_0 = 1.05 \)

You can also run the **classic Lorenz system** using `--classic`, where \( \dot{x} = a(y - x) \).

---

## ⚙️ Algorithm Steps

### Step-by-step logic:
1. **Initialize** parameters and starting values (x₀, y₀, z₀, a, b, c, dt, tₘₐₓ)
2. **Compute derivatives** using the system equations
3. **Integrate** numerically using the Runge–Kutta 4th order (RK4) method
4. **Store** each (t, x, y, z) in a CSV file
5. **Plot** the 3D trajectory of the bee’s motion
6. **Save** the figure and data to the `/outputs/` and `/data/` folders

---

## 🧩 Flowchart

Below is the **algorithm flowchart** used for this simulation (counts for 20 marks):

![Flowchart](flowchart.png)

---

## 🖥️ How to Run

### 1. Setup Environment
```bash
python -m venv .venv
.venv\Scripts\activate       # (Windows)
pip install numpy matplotlib
```

### 2. Run Simulation
```bash
python bee_trajectory.py
```

or for classic Lorenz form:
```bash
python bee_trajectory.py --classic
```

---

## 📁 Output Files

| File | Location | Description |
|------|-----------|-------------|
| `data/bee_trajectory.csv` | ✓ | Time-series data of (t, x, y, z) |
| `outputs/bee_trajectory.png` | ✓ | 3D trajectory of the bee |
| *(optional)* `outputs/bee_trajectory_classic.png` | ✓ | Classic Lorenz path |

---

## 📊 Example Output

| t | x | y | z |
|---|---|---|---|
| 0.00 | 0.000 | 1.000 | 1.050 |
| 0.01 | 0.065 | 1.092 | 1.074 |
| ... | ... | ... | ... |

---

## 🧾 Credits

Developed for **Hackathon-2025 Computer Vision (Python Track)**  
Author: *Padhmasini*  
Date: *October 2025*

---
