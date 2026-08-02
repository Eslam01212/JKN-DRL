# harsh.py — writes harsh.png (257x257), L=3.0 m, FWHM ≈ 0.4 m
import numpy as np
from PIL import Image

N = 33
L = 3.0
sigma = 0.4 / 2.355        # FWHM ≈ 0.4 m
base = 0.5                 # mid-gray = "flat"

Z = np.full((N, N), base, dtype=np.float32)
xs = np.linspace(-L/2, L/2, N)
X, Y = np.meshgrid(xs, xs)

# centers kept within ±1.2 m (since L/2 = 1.5 m)
hills = [(-1.2, -1.2), (-1.2, 1.2), (1.2, -1.2), (1.2, 1.2), (0.0, 0.0)]
holes = [(0.0, -1.0), (0.0, 1.0)]  # add a third, mild
ah, al = 0.1, 0.15  # hill/holes amplitudes

for cx, cy in hills:
    Z += ah * np.exp(-((X - cx)**2 + (Y - cy)**2) / (2 * sigma**2))
for cx, cy in holes:
    Z -= al * np.exp(-((X - cx)**2 + (Y - cy)**2) / (2 * sigma**2))

Image.fromarray((np.clip(Z, 0.0, 1.0) * 255).astype(np.uint8)).save("harsh.png")
print("wrote harsh.png")
