#!/usr/bin/env python3
"""
render_shells_pov.py:
High-resolution matte-satin scientific POV-Ray raytracer for the three real
generated 7-water local solvation shells (`DDAA`, `DAA-don`, `DA-don`) stored
in `cluster3d/eval_samples.npz`.

Strictly reads `eval_samples.npz` and `metrics_3d.json` read-only and outputs:
  - `cluster3d/pov_shells/shell_0_DDAA.png`
  - `cluster3d/pov_shells/shell_1_DAA-don.png`
  - `cluster3d/pov_shells/shell_2_DA-don.png`
  - `cluster3d/pov_shells/shells_meta.json` (exact projected atom coords for clean annotations)
"""

import json
import os
import subprocess
import numpy as np

CLUSTER_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(CLUSTER_DIR, "pov_shells")
POVRAY_BIN = "/opt/homebrew/bin/povray"

HB_ROO_CUT = 3.5
HB_COS_CUT = np.cos(np.deg2rad(30.0))

# Mathematically optimized per-cluster viewing angles (elev, azim in deg):
# Keeps Probe O-H pointing cleanly RIGHT (+x) and Partner O-H pointing UP-LEFT,
# while guaranteeing zero atom/H-bond occlusion across all 3 real shells.
SHELL_SPECS = [
    {"idx": 0, "name": "DDAA",    "elev": +22.0, "azim": +38.0},
    {"idx": 1, "name": "DAA-don", "elev": -39.0, "azim": -34.0},
    {"idx": 2, "name": "DA-don",  "elev": -10.0, "azim": +6.0},
]


def hex_to_srgb(h: str) -> str:
    h = h.lstrip("#")
    r, g, b = (int(h[i:i+2], 16) / 255.0 for i in (0, 2, 4))
    return f"srgb <{r:.4f}, {g:.4f}, {b:.4f}>"


def rotate_coords(pts: np.ndarray, elev_deg: float, azim_deg: float) -> np.ndarray:
    el = np.deg2rad(elev_deg)
    az = np.deg2rad(azim_deg)
    Ry = np.array([
        [np.cos(az), 0.0, np.sin(az)],
        [0.0, 1.0, 0.0],
        [-np.sin(az), 0.0, np.cos(az)],
    ])
    Rx = np.array([
        [1.0, 0.0, 0.0],
        [0.0, np.cos(el), -np.sin(el)],
        [0.0, np.sin(el), np.cos(el)],
    ])
    return pts @ (Rx @ Ry).T


def pov_vec(p: np.ndarray) -> str:
    """Map right-handed (x, y, z) -> POV-Ray (x, y, -z) to preserve true 3D handedness."""
    return f"<{p[0]:.5f}, {p[1]:.5f}, {-p[2]:.5f}>"


def dashed_cylinder_pov(p1: np.ndarray, p2: np.ndarray, radius: float,
                        tex_name: str,
                        end_trim_1: float = 0.28, end_trim_2: float = 0.38,
                        duty: float = 0.36) -> list[str]:
    """Generate clean rounded 3D dashed cylinders directly in POV-Ray with unmistakable white gaps."""
    v = p2 - p1
    dist = float(np.linalg.norm(v))
    if dist <= end_trim_1 + end_trim_2 + 0.15:
        return []
    u = v / dist
    a0 = p1 + u * end_trim_1
    b0 = p2 - u * end_trim_2
    span = float(np.linalg.norm(b0 - a0))
    # 3 crisp dashes for ~1.1-1.35 A spans (e.g. d3 probe H-bond), 4 for longer spans
    n_seg = 3 if span < 1.35 else min(5, max(4, int(round(span / 0.42))))
    step = span / n_seg
    # Account for spherical end-caps (+2*radius) so visual dash duty stays crisp (~40%) with wide gaps
    cyl_len = max(0.03, step * duty - 1.75 * radius)
    lines = []
    for k in range(n_seg):
        mid = (k + 0.5) * step
        pa = a0 + u * (mid - 0.5 * cyl_len)
        pb = a0 + u * (mid + 0.5 * cyl_len)
        lines.append(
            f"union {{\n"
            f"  cylinder {{ {pov_vec(pa)}, {pov_vec(pb)}, {radius:.4f} }}\n"
            f"  sphere {{ {pov_vec(pa)}, {radius:.4f} }}\n"
            f"  sphere {{ {pov_vec(pb)}, {radius:.4f} }}\n"
            f"  texture {{ {tex_name} }}\n"
            f"  no_shadow\n"
            f"}}"
        )
    return lines


def build_shell_geometry(D, idx: int, elev_deg: float, azim_deg: float):
    up = D["showcase_u_probe"][idx].astype(np.float64)
    uq = D["showcase_u_partner"][idx].astype(np.float64)
    On = D["showcase_O_nbr"][idx].astype(np.float64)
    u1 = D["showcase_u1_nbr"][idx].astype(np.float64)
    u2 = D["showcase_u2_nbr"][idx].astype(np.float64)

    O0 = np.zeros((1, 3), dtype=np.float64)
    raw_coords = np.vstack([O0, up[None], uq[None], On, On + u1, On + u2])
    coords = rotate_coords(raw_coords, elev_deg, azim_deg)

    # Exact Luzar-Chandler H-bond classification (rotation invariant, done on raw coords)
    r_c = np.linalg.norm(On, axis=-1)
    u_O0_Om = On / np.maximum(r_c[:, None], 1e-8)

    probe_hb = []
    partner_hb = []
    accepted_hb = []
    hb_nbrs = set()

    for m in range(6):
        if r_c[m] < HB_ROO_CUT and float(np.dot(up, u_O0_Om[m])) > HB_COS_CUT:
            probe_hb.append((1, 3 + m))
            hb_nbrs.add(m)
        if r_c[m] < HB_ROO_CUT and float(np.dot(uq, u_O0_Om[m])) > HB_COS_CUT:
            partner_hb.append((2, 3 + m))
            hb_nbrs.add(m)
        if r_c[m] < HB_ROO_CUT:
            u_Om_O0 = -u_O0_Om[m]
            if float(np.dot(u1[m], u_Om_O0)) > HB_COS_CUT:
                accepted_hb.append((9 + m, 0))
                hb_nbrs.add(m)
            if float(np.dot(u2[m], u_Om_O0)) > HB_COS_CUT:
                accepted_hb.append((15 + m, 0))
                hb_nbrs.add(m)

    return {
        "coords": coords,
        "probe_hb": probe_hb,
        "partner_hb": partner_hb,
        "accepted_hb": accepted_hb,
        "hb_nbrs": hb_nbrs,
    }


def write_pov_scene(pov_path: str, geom: dict, cx: float, cy: float,
                    w_world: float, h_world: float, cam_dist: float = 28.0):
    coords = geom["coords"]
    hb_nbrs = geom["hb_nbrs"]

    # Clean matte-satin scientific finish (NO harsh plastic glare!)
    header = f"""#version 3.7;
global_settings {{
  assumed_gamma 1.0
  ambient_light srgb <1.0, 1.0, 1.0>
}}

background {{ srgb <1.0, 1.0, 1.0> }}

camera {{
  perspective
  location <{cx:.5f}, {cy:.5f}, {-cam_dist:.5f}>
  direction <0, 0, 1>
  up <0, {h_world / cam_dist:.6f}, 0>
  right <{w_world / cam_dist:.6f}, 0, 0>
  look_at <{cx:.5f}, {cy:.5f}, 0>
}}

// Balanced soft scientific studio lighting (key + shadowless fill + subtle rim)
light_source {{
  <{cx - 12.0:.3f}, {cy + 15.0:.3f}, {-cam_dist - 4.0:.3f}>
  color rgb <0.82, 0.82, 0.82>
  area_light <5, 0, 0>, <0, 5, 0>, 5, 5
  adaptive 1
  jitter
}}
light_source {{
  <{cx + 16.0:.3f}, {cy + 5.0:.3f}, {-cam_dist + 4.0:.3f}>
  color rgb <0.42, 0.42, 0.42>
  shadowless
}}
light_source {{
  <{cx:.3f}, {cy - 14.0:.3f}, {-cam_dist + 8.0:.3f}>
  color rgb <0.25, 0.25, 0.25>
  shadowless
}}

#declare F_SATIN = finish {{
  ambient 0.26
  diffuse 0.72
  specular 0.16
  roughness 0.16
  brilliance 1.05
}}

#declare F_WHITE = finish {{
  ambient 0.25
  diffuse 0.74
  specular 0.14
  roughness 0.18
  brilliance 1.05
}}

#declare F_BOND = finish {{
  ambient 0.28
  diffuse 0.70
  specular 0.12
  roughness 0.20
}}

#declare F_HB = finish {{
  ambient 0.36
  diffuse 0.64
  specular 0.10
  roughness 0.22
}}

#declare F_SPEC = finish {{
  ambient 0.40
  diffuse 0.52
  specular 0.05
  roughness 0.30
}}

// Central H2O: unmistakable deep crimson O + crisp white H
#declare T_O_CEN  = texture {{ pigment {{ {hex_to_srgb("#991B1B")} }} finish {{ F_SATIN }} }}
// 1st-shell H-bonded neighbor O: classic scientific CPK red-coral
#declare T_O_HB   = texture {{ pigment {{ {hex_to_srgb("#DC4C3E")} }} finish {{ F_SATIN }} }}
// Core Hydrogen: crisp clean off-white with gentle sculptural shading on white bg
#declare T_H_CORE = texture {{ pigment {{ {hex_to_srgb("#EAEFF5")} }} finish {{ F_WHITE }} }}
// Probe O-H covalent bond: warm golden-amber highlight
#declare T_COV_PROBE   = texture {{ pigment {{ {hex_to_srgb("#E07A00")} }} finish {{ F_BOND }} }}
// Partner & neighbor covalent bonds: clean dark slate
#declare T_COV_PARTNER = texture {{ pigment {{ {hex_to_srgb("#2D3748")} }} finish {{ F_BOND }} }}
#declare T_COV_NBR     = texture {{ pigment {{ {hex_to_srgb("#5A6675")} }} finish {{ F_BOND }} }}

// 3D Dashed H-Bonds
#declare T_HB_PROBE   = texture {{ pigment {{ {hex_to_srgb("#D55E00")} }} finish {{ F_HB }} }}
#declare T_HB_PARTNER = texture {{ pigment {{ {hex_to_srgb("#0072B2")} }} finish {{ F_HB }} }}
#declare T_HB_ACC     = texture {{ pigment {{ {hex_to_srgb("#2F3640")} }} finish {{ F_HB }} }}

// Spectator waters (non-H-bonded in 1+6 shell): faded semi-transparent cool grey (alpha ~0.25)
#declare T_SPEC_O = texture {{ pigment {{ color srgbt <0.54, 0.60, 0.68, 0.77> }} finish {{ F_SPEC }} }}
#declare T_SPEC_H = texture {{ pigment {{ color srgbt <0.74, 0.78, 0.84, 0.80> }} finish {{ F_SPEC }} }}
#declare T_SPEC_B = texture {{ pigment {{ color srgbt <0.60, 0.66, 0.74, 0.79> }} finish {{ F_SPEC }} }}
"""

    objs = []

    # 1. Central H2O (O0, H_probe, H_partner)
    objs.append(f"sphere {{ {pov_vec(coords[0])}, 0.38 texture {{ T_O_CEN }} }}")
    objs.append(f"sphere {{ {pov_vec(coords[1])}, 0.22 texture {{ T_H_CORE }} }}")
    objs.append(f"sphere {{ {pov_vec(coords[2])}, 0.22 texture {{ T_H_CORE }} }}")
    objs.append(f"cylinder {{ {pov_vec(coords[0])}, {pov_vec(coords[1])}, 0.105 texture {{ T_COV_PROBE }} }}")
    objs.append(f"cylinder {{ {pov_vec(coords[0])}, {pov_vec(coords[2])}, 0.092 texture {{ T_COV_PARTNER }} }}")

    # 2. Neighbor waters: H-bonded (crisp CPK) vs Spectator (semi-transparent faded)
    for m in range(6):
        o_p = coords[3 + m]
        h1_p = coords[9 + m]
        h2_p = coords[15 + m]
        if m in hb_nbrs:
            objs.append(f"sphere {{ {pov_vec(o_p)}, 0.33 texture {{ T_O_HB }} }}")
            objs.append(f"sphere {{ {pov_vec(h1_p)}, 0.20 texture {{ T_H_CORE }} }}")
            objs.append(f"sphere {{ {pov_vec(h2_p)}, 0.20 texture {{ T_H_CORE }} }}")
            objs.append(f"cylinder {{ {pov_vec(o_p)}, {pov_vec(h1_p)}, 0.080 texture {{ T_COV_NBR }} }}")
            objs.append(f"cylinder {{ {pov_vec(o_p)}, {pov_vec(h2_p)}, 0.080 texture {{ T_COV_NBR }} }}")
        else:
            objs.append(
                f"union {{\n"
                f"  sphere {{ {pov_vec(o_p)}, 0.29 texture {{ T_SPEC_O }} }}\n"
                f"  sphere {{ {pov_vec(h1_p)}, 0.17 texture {{ T_SPEC_H }} }}\n"
                f"  sphere {{ {pov_vec(h2_p)}, 0.17 texture {{ T_SPEC_H }} }}\n"
                f"  cylinder {{ {pov_vec(o_p)}, {pov_vec(h1_p)}, 0.064 texture {{ T_SPEC_B }} }}\n"
                f"  cylinder {{ {pov_vec(o_p)}, {pov_vec(h2_p)}, 0.064 texture {{ T_SPEC_B }} }}\n"
                f"  no_shadow\n"
                f"}}"
            )

    # 3. Unmistakable 3D dashed H-bonds (wide gaps so even shorter H-bonds like d3 stay clearly dashed!)
    for ia, ib in geom["probe_hb"]:
        objs.extend(dashed_cylinder_pov(coords[ia], coords[ib], 0.068, "T_HB_PROBE", end_trim_1=0.28, end_trim_2=0.38, duty=0.38))
    for ia, ib in geom["partner_hb"]:
        objs.extend(dashed_cylinder_pov(coords[ia], coords[ib], 0.068, "T_HB_PARTNER", end_trim_1=0.28, end_trim_2=0.38, duty=0.38))
    for ia, ib in geom["accepted_hb"]:
        objs.extend(dashed_cylinder_pov(coords[ia], coords[ib], 0.062, "T_HB_ACC", end_trim_1=0.26, end_trim_2=0.41, duty=0.38))

    with open(pov_path, "w") as f:
        f.write(header + "\n" + "\n".join(objs) + "\n")


def project_to_uv(pt: np.ndarray, cx: float, cy: float,
                  w_world: float, h_world: float, cam_dist: float = 28.0) -> tuple[float, float]:
    """Exact projection matching the POV-Ray perspective camera -> (u, v) in [0, 1] x [0, 1] (bottom-left origin)."""
    scale = cam_dist / (cam_dist - pt[2])
    xp = cx + (pt[0] - cx) * scale
    yp = cy + (pt[1] - cy) * scale
    u = (xp - (cx - 0.5 * w_world)) / w_world
    v = (yp - (cy - 0.5 * h_world)) / h_world
    return float(u), float(v)


def render_all(width_px: int = 1140, height_px: int = 1000):
    os.makedirs(OUT_DIR, exist_ok=True)
    D = np.load(os.path.join(CLUSTER_DIR, "eval_samples.npz"))
    cam_dist = 28.0

    # Precompute geometries and bounding boxes so we choose a tight physical scale (~1.25x zoom!)
    geoms = []
    centers = []
    spans_w = []
    spans_h = []
    for spec in SHELL_SPECS:
        g = build_shell_geometry(D, spec["idx"], spec["elev"], spec["azim"])
        geoms.append(g)
        c = g["coords"]
        # Perspective-adjusted xy bounds at cam_dist
        s = cam_dist / (cam_dist - c[:, 2])
        px = c[:, 0] * s
        py = c[:, 1] * s
        xmin, xmax = float(px.min()) - 0.34, float(px.max()) + 0.34
        ymin, ymax = float(py.min()) - 0.34, float(py.max()) + 0.34
        centers.append((0.5 * (xmin + xmax), 0.5 * (ymin + ymax)))
        spans_w.append(xmax - xmin)
        spans_h.append(ymax - ymin)

    aspect = width_px / height_px
    max_w = max(spans_w) + 0.12
    max_h = max(spans_h) + 0.12
    if max_w / max_h > aspect:
        w_world_all = max_w
        h_world_all = max_w / aspect
    else:
        h_world_all = max_h
        w_world_all = max_h * aspect

    print(f"Spans W={np.round(spans_w, 2)}, H={np.round(spans_h, 2)} -> unified box {w_world_all:.2f} x {h_world_all:.2f} A")

    meta_out = {}
    for i, spec in enumerate(SHELL_SPECS):
        g = geoms[i]
        # Center each shell cleanly in its camera frame (shift DDAA slightly up for bottom label clearance!)
        cx, cy = centers[i]
        c = g["coords"]
        if spec["name"] == "DDAA":
            hb_idx = [0, 1, 2] + [3 + m for m in g["hb_nbrs"]]
            cx = 0.45 * cx + 0.55 * float(np.mean(c[hb_idx, 0]))
            cy = cy - 0.18
        w_w, h_w = w_world_all, h_world_all

        pov_path = os.path.join(OUT_DIR, f"shell_{i}_{spec['name']}.pov")
        png_path = os.path.join(OUT_DIR, f"shell_{i}_{spec['name']}.png")
        write_pov_scene(pov_path, g, cx, cy, w_w, h_w, cam_dist=cam_dist)

        cmd = [
            POVRAY_BIN,
            f"+I{pov_path}",
            f"+O{png_path}",
            f"+W{width_px}",
            f"+H{height_px}",
            "+FN",
            "+A0.08",
            "+AM2",
            "+R3",
            "-D",
            "-GA",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"POV-Ray failed for {spec['name']}:\n{res.stderr}\n{res.stdout}")

        # Record exact (u, v) of key atoms for precision matplotlib annotations
        meta_out[spec["name"]] = {
            "png": png_path,
            "elev": spec["elev"],
            "azim": spec["azim"],
            "w_world": w_w,
            "h_world": h_w,
            "O0_uv": project_to_uv(c[0], cx, cy, w_w, h_w, cam_dist),
            "H_probe_uv": project_to_uv(c[1], cx, cy, w_w, h_w, cam_dist),
            "H_partner_uv": project_to_uv(c[2], cx, cy, w_w, h_w, cam_dist),
            "n_hb_nbrs": len(g["hb_nbrs"]),
        }
        print(f"Rendered {png_path} | H_partner_uv={np.round(meta_out[spec['name']]['H_partner_uv'], 3)}")

    # Also render tight-width same-physical-scale crops specifically for compact horizontal
    # strips like fig1 Panel (b), so zero horizontal whitespace is wasted while keeping
    # identical Angstrom-to-pixel scale across DDAA, DAA-don, and DA-don!
    h_world_f1 = max(spans_h) + 0.16
    px_per_ang = 120.0
    fig1_h_px = int(round(h_world_f1 * px_per_ang))
    for i, spec in enumerate(SHELL_SPECS):
        g = geoms[i]
        cx, cy = centers[i]
        w_w_f1 = spans_w[i] + 0.22
        fig1_w_px = int(round(w_w_f1 * px_per_ang))
        pov_f1 = os.path.join(OUT_DIR, f"fig1_shell_{i}_{spec['name']}.pov")
        png_f1 = os.path.join(OUT_DIR, f"fig1_shell_{i}_{spec['name']}.png")
        write_pov_scene(pov_f1, g, cx, cy, w_w_f1, h_world_f1, cam_dist=cam_dist)
        cmd_f1 = [
            POVRAY_BIN,
            f"+I{pov_f1}",
            f"+O{png_f1}",
            f"+W{fig1_w_px}",
            f"+H{fig1_h_px}",
            "+FN", "+A0.08", "+AM2", "+R3", "-D", "-GA",
        ]
        res_f1 = subprocess.run(cmd_f1, capture_output=True, text=True)
        if res_f1.returncode != 0:
            raise RuntimeError(f"POV-Ray fig1 render failed for {spec['name']}:\n{res_f1.stderr}")
        meta_out[spec["name"]]["fig1_png"] = png_f1
        meta_out[spec["name"]]["fig1_w_world"] = w_w_f1
        meta_out[spec["name"]]["fig1_h_world"] = h_world_f1
        meta_out[spec["name"]]["fig1_H_partner_uv"] = project_to_uv(
            g["coords"][2], cx, cy, w_w_f1, h_world_f1, cam_dist
        )
        print(f"Rendered fig1 tight shell {png_f1} ({fig1_w_px}x{fig1_h_px}, {w_w_f1:.2f}x{h_world_f1:.2f} A)")

    meta_path = os.path.join(OUT_DIR, "shells_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta_out, f, indent=2)
    print(f"Saved metadata to {meta_path}")


if __name__ == "__main__":
    render_all()
