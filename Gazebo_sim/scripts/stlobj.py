#!/usr/bin/env python3
import math

SIZE = 3.0      # meters
RES = 64        # grid resolution
BASE_H = 0.0

# (x, y, radius, height)
FEATURES = [
    (0.75, 0.75, 0.40, 0.06),
    (2.25, 0.75, 0.40, 0.06),
    (1.50, 1.50, 0.40, 0.06),
    (0.75, 2.25, 0.40, 0.06),
    (2.25, 2.25, 0.40, 0.06),
    (1.5,  0.75,  0.40, -0.06),
    (1.5,  2.25,  0.40, -0.06),
]

OBJ_PATH = "harsh_terrain.obj"
MTL_PATH = "harsh_terrain.mtl"
TEXTURE_NAME = "harsh.png"  # put this next to the MTL (models/.../materials/textures)

xs = [i * SIZE / (RES - 1) for i in range(RES)]
ys = [i * SIZE / (RES - 1) for i in range(RES)]

heights = []
for j, y in enumerate(ys):
    row = []
    for i, x in enumerate(xs):
        z = BASE_H
        for fx, fy, fr, fh in FEATURES:
            d = math.hypot(x - fx, y - fy)
            if d < fr:
                w = 0.5 * (1 + math.cos(math.pi * d / fr))
                z += fh * w
        row.append(z)
    heights.append(row)

lines = []
lines.append("mtllib harsh_terrain.mtl")
lines.append("usemtl harsh_mat")

# vertices + UVs
for j, y in enumerate(ys):
    for i, x in enumerate(xs):
        z = heights[j][i]
        lines.append(f"v {x:.4f} {y:.4f} {z:.4f}")
        # planar UV: u along x, v along y
        u = x / SIZE
        v = y / SIZE
        lines.append(f"vt {u:.6f} {v:.6f}")

def vid(i, j):
    return j * RES + i + 1  # 1-based

# faces: need to reference both vertex and texcoord: v_idx/vt_idx
for j in range(RES - 1):
    for i in range(RES - 1):
        v1 = vid(i, j)
        v2 = vid(i+1, j)
        v3 = vid(i+1, j+1)
        v4 = vid(i, j+1)
        # note: vt index == v index because we wrote them interleaved
        lines.append(f"f {v1}/{v1} {v2}/{v2} {v3}/{v3}")
        lines.append(f"f {v1}/{v1} {v3}/{v3} {v4}/{v4}")

with open(OBJ_PATH, "w") as f:
    f.write("\n".join(lines))

# write the MTL
with open(MTL_PATH, "w") as f:
    f.write("newmtl harsh_mat\n")
    f.write("Ka 1.0 1.0 1.0\n")   # ambient
    f.write("Kd 1.0 1.0 1.0\n")   # diffuse
    f.write(f"map_Kd {TEXTURE_NAME}\n")

print("wrote", OBJ_PATH, "and", MTL_PATH)
