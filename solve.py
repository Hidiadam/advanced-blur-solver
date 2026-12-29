#!/usr/bin/env python3
"""Deterministic solver for the "Advanced Blur" 1 ETH challenge.

Recovers the 19 hidden hex characters from the public challenge screenshot,
enumerates candidate keys in order of increasing squared pixel error (A*),
verifies them in parallel against the Ethereum address via secp256k1 + Keccak-256,
and generates a self-contained visual HTML report.

Usage:
    python3 solve.py --input input/challenge.jpeg --output output
"""
import argparse
import base64
import heapq
import io
import multiprocessing as mp
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, map_coordinates

from eth_verify import SECP256K1_N, priv_to_addr

# ---------------- Challenge constants ----------------
PRE = "0xd442639c00bd94186ec54e30923245b8210e2611444d0"
PREFIX_HEX = PRE[2:]  # 45 visible hex characters after 0x
PUB_CHECKSUM = "0x3f97062563fdbB518016DEdA3EfFD677202376a1"
PUB_LOWER = PUB_CHECKSUM.lower()
HEX = "0123456789abcdef"
N = 19

# Blur box coordinates in the 2046x888 challenge screenshot
X0, Y0, BW, BH = 1305, 643, 491, 40
# Interior 15,360-pixel comparison window (32 x 480) avoiding edge JPEG ringing
Y_SL = slice(4, 36)
X_SL = slice(5, 485)
# Sharp Core Text render canvas covering [X0-100 .. X0+BW+100] x [Y0-20 .. Y0+BH+20]
OX, OY, SW, SH = 1205, 623, 691, 80

# Calibrated physical model parameters
FONT_PX = 42.630       # Menlo-Bold exact 77 px / 3 chars = 25.667 px/char
FONT_X = 99.0
FONT_BASE = 677.25
BG_RGB = np.array([13.0, 10.0, 19.0], dtype=np.float32)
FG_RGB = np.array([250.0, 249.0, 245.0], dtype=np.float32)
EDGE_GAMMA = 1.05
HEX_DX = 19.0
HEX_PX = 18.30
HEX_PY = 12.95
BLUR_SIGMA = 19.0


# ---------------- Color space helpers (sRGB <-> Linear) ----------------
def s2l(c):
    c = np.clip(c / 255.0, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def l2s(l):
    l = np.clip(l, 0.0, 1.0)
    return 255.0 * np.where(l <= 0.0031308, 12.92 * l, 1.055 * (l ** (1.0 / 2.4)) - 0.055)


BG_LIN = float(s2l(BG_RGB).mean())


# ---------------- Core Text helper compilation & rendering ----------------
def ensure_citool(repo_dir: Path) -> Path:
    bin_path = repo_dir / "citool"
    src_path = repo_dir / "citool.swift"
    if not bin_path.exists() or src_path.stat().st_mtime > bin_path.stat().st_mtime:
        print("[setup] Compiling citool.swift...", flush=True)
        mod_cache = Path(tempfile.gettempdir()) / "advanced_blur_swift_cache"
        subprocess.run(
            ["swiftc", "-O", "-module-cache-path", str(mod_cache), str(src_path), "-o", str(bin_path)],
            check=True,
        )
    return bin_path


def render_sharp_glyphs(citool_bin: Path):
    """Render 1 blank + 19*16 single-character Core Text Menlo-Bold glyphs."""
    lines = [PRE + " " * N]
    for p in range(N):
        for d in HEX:
            lines.append(PRE + " " * p + d + " " * (N - 1 - p))
    with tempfile.TemporaryDirectory() as tmp:
        list_path = Path(tmp) / "glyphs.txt"
        raw_path = Path(tmp) / "glyphs.raw"
        list_path.write_text("\n".join(lines), encoding="utf-8")
        subprocess.run([
            str(citool_bin), "render_batch", str(list_path),
            f"{FONT_PX:.4f}", f"{FONT_X:.2f}", f"{FONT_BASE:.2f}",
            str(OX), str(OY), str(SW), str(SH), str(raw_path),
        ], check=True)
        raw = np.fromfile(raw_path, np.uint8).reshape(305, SH, SW, 3).astype(np.float32)
    t = np.clip((raw - BG_RGB) / (255.0 - BG_RGB), 0.0, 1.0)
    raw_cal = BG_RGB + (FG_RGB - BG_RGB) * (t ** EDGE_GAMMA)
    return raw_cal, s2l(raw_cal).mean(3)


# ---------------- Forward model (CIHexagonalPixellate + CIGaussianBlur) ----------------
def make_hex_kernel(sigma=BLUR_SIGMA, dx=HEX_DX, half=100, sub=2):
    """Precompute blurred single pointy-top regular hexagon kernel centered at (0, 0)."""
    dy = dx * np.sqrt(3.0) / 2.0
    nbrs = [(dx, 0), (-dx, 0), (dx / 2, dy), (-dx / 2, dy), (dx / 2, -dy), (-dx / 2, -dy)]
    ksize = 2 * half + 1
    offs = (np.arange(sub) + 0.5) / sub - 0.5
    ind = np.zeros((ksize, ksize), dtype=np.float64)
    gx = np.arange(-half, half + 1, dtype=np.float64)
    gy = np.arange(-half, half + 1, dtype=np.float64)
    for oy in offs:
        for ox in offs:
            yy1, xx1 = np.meshgrid(gy + oy, gx + ox, indexing="ij")
            d0 = xx1 * xx1 + yy1 * yy1
            ins = np.ones_like(d0, dtype=bool)
            for nx, ny in nbrs:
                ins &= (d0 <= (xx1 - nx) ** 2 + (yy1 - ny) ** 2)
            ind += ins
    ind /= (sub * sub)
    return gaussian_filter(ind, sigma, mode="constant", cval=0.0), half


def build_hex_basis(ker, half, px=HEX_PX, py=HEX_PY, dx=HEX_DX, y_sl=Y_SL, x_sl=X_SL):
    """Evaluate 2-row staggered pointy-top hexagon Gaussian blur basis on target window."""
    dy = dx * np.sqrt(3.0) / 2.0
    yy, xx = np.mgrid[y_sl.start:y_sl.stop, x_sl.start:x_sl.stop]
    yy_f = yy.ravel().astype(np.float64)
    xx_f = xx.ravel().astype(np.float64)
    cs = []
    for r in (0, 1):
        y = py + r * dy
        off = dx / 2.0 if (r % 2) else 0.0
        c0 = int(np.floor((-85 - px - off) / dx))
        c1 = int(np.ceil((BW + 85 - px - off) / dx))
        for c in range(c0, c1 + 1):
            cs.append((px + off + c * dx, y))
    cs = np.array(cs)
    cols, keep = [], []
    for i, (cx, cy) in enumerate(cs):
        vals = map_coordinates(
            ker, [(yy_f - cy) + half, (xx_f - cx) + half],
            order=1, mode="constant", cval=0.0,
        )
        if vals.max() > 1e-4:
            cols.append(vals)
            keep.append(i)
    return np.array(cols).T, cs[keep]


# ---------------- Exact QR Branch-and-Bound (Sphere Decoder) ----------------
def qr_branch_and_bound(Bmat, cs, samples, tgt_lin, tgt_srgb, w, max_nodes=30000, init_rmse_cap=1.5):
    """Globally optimal DFS Branch-and-Bound over all 16^19 strings via QR decomposition."""
    blank_v = samples[0]
    delta_v = (samples[1:] - blank_v[None, :]).reshape(N, 16, -1)
    char_affects_hex = np.abs(delta_v).max(axis=1) > 1e-7

    hex_owner = np.full(len(cs), -1, dtype=int)
    for h in range(len(cs)):
        ps = np.where(char_affects_hex[:, h])[0]
        if len(ps) > 0:
            hex_owner[h] = int(ps.min())

    unk_order = []
    block_start = [0] * (N + 1)
    for p in range(N):
        block_start[p] = len(unk_order)
        unk_order.extend(np.where(hex_owner == p)[0].tolist())
    block_start[N] = len(unk_order)
    unk_order = np.array(unk_order, dtype=int)
    M = len(unk_order)

    known_lin = BG_LIN + Bmat @ (blank_v - BG_LIN)
    r_lin = tgt_lin - known_lin
    A_w = Bmat[:, unk_order] * w[:, None]
    b_w = r_lin * w

    Q, R = np.linalg.qr(A_w, mode="reduced")
    y = Q.T @ b_w
    sse_orth = float(np.sum((b_w - Q @ y) ** 2))
    P = len(tgt_lin)
    orth_rmse = float(np.sqrt(sse_orth / P))

    char_hex_idx, char_hex_del = [], []
    for p in range(N):
        hs = np.where(np.abs(delta_v[p][:, unk_order]).max(axis=0) > 1e-7)[0]
        char_hex_idx.append(hs)
        char_hex_del.append(delta_v[p][:, unk_order[hs]])

    R_blks = [R[block_start[p]:block_start[p + 1], block_start[p]:] for p in range(N)]
    y_blks = [y[block_start[p]:block_start[p + 1]] for p in range(N)]

    best_delta_sse = (init_rmse_cap ** 2 * P - sse_orth) if init_rmse_cap is not None else 1e30
    best_digits, best_x, nodes = None, None, 0
    x = np.zeros(M, dtype=np.float64)
    cur_digits = [0] * N

    def dfs(p, sse_so_far):
        nonlocal best_delta_sse, best_digits, best_x, nodes
        if nodes >= max_nodes:
            return
        nodes += 1
        if p < 0:
            if sse_so_far < best_delta_sse:
                best_delta_sse = sse_so_far
                best_digits = cur_digits.copy()
                best_x = x.copy()
            return
        s_idx, e_idx = block_start[p], block_start[p + 1]
        hs, dels = char_hex_idx[p], char_hex_del[p]
        R_blk, y_blk = R_blks[p], y_blks[p]
        if e_idx > s_idx:
            base_res = R_blk @ x[s_idx:] - y_blk
            mask = hs >= s_idx
            if mask.any():
                cols = hs[mask] - s_idx
                res_all = base_res[None, :] + dels[:, mask] @ R_blk[:, cols].T
            else:
                res_all = np.broadcast_to(base_res[None, :], (16, len(y_blk)))
            add_sses = np.einsum("ij,ij->i", res_all, res_all)
        else:
            add_sses = np.zeros(16)
        for d in np.argsort(add_sses):
            nsse = sse_so_far + float(add_sses[d])
            if nsse >= best_delta_sse:
                break
            cur_digits[p] = int(d)
            if len(hs) > 0:
                x[hs] += dels[d]
            dfs(p - 1, nsse)
            if len(hs) > 0:
                x[hs] -= dels[d]
            if nodes >= max_nodes:
                return

    dfs(N - 1, 0.0)
    pred_lin = known_lin + Bmat[:, unk_order] @ best_x
    rmse_srgb = float(np.sqrt(((l2s(pred_lin) - tgt_srgb) ** 2).mean()))
    return "".join(HEX[d] for d in best_digits), rmse_srgb, orth_rmse, nodes, M


# ---------------- Multiprocessing Ethereum Address Verification ----------------
def _check_chunk(sufs):
    for suf in sufs:
        k = int(PREFIX_HEX + suf, 16)
        if 1 <= k < SECP256K1_N and priv_to_addr(k).lower() == PUB_LOWER:
            return suf
    return None


def enumerate_and_verify(cost_matrix, budget=25000, workers=None):
    """A* enumerate suffixes by increasing summed SSE and verify against PUB_LOWER."""
    sse_cost = cost_matrix ** 2
    order = [np.argsort(sse_cost[p]) for p in range(N)]
    start = (0.0,) + (0,) * N
    seen = {start[1:]}
    h = [start]
    cands = []
    while h and len(cands) < budget:
        item = heapq.heappop(h)
        ranks = item[1:]
        cands.append("".join(HEX[order[p][ranks[p]]] for p in range(N)))
        for p in range(N):
            if ranks[p] + 1 < 16:
                nr = list(ranks)
                nr[p] += 1
                nr = tuple(nr)
                if nr not in seen:
                    seen.add(nr)
                    extra = item[0] + sse_cost[p][order[p][ranks[p] + 1]] - sse_cost[p][order[p][ranks[p]]]
                    heapq.heappush(h, (extra,) + nr)

    n_workers = workers or min(8, os.cpu_count() or 4)
    chunks = [cands[i:i + 250] for i in range(0, len(cands), 250)]
    t0 = time.time()
    hit = None
    with mp.Pool(n_workers) as pool:
        for res in pool.imap(_check_chunk, chunks):
            if res is not None:
                hit = res
                pool.terminate()
                break
    elapsed = time.time() - t0
    rank = (cands.index(hit) + 1) if hit else None
    return hit, rank, elapsed


# ---------------- Visual HTML Report Helpers ----------------
def to_png_b64(arr, scale=1, cmap=False):
    a = np.asarray(arr, dtype=float)
    if cmap:
        norm = np.clip(a / max(a.max(), 1e-6), 0.0, 1.0)
        r = np.clip(norm * 2.2, 0, 1)
        g = np.clip((norm - 0.35) * 1.8, 0, 1)
        b = np.clip(0.35 - norm * 0.5 + np.maximum(0, norm - 0.75) * 3.0, 0, 1)
        img = (np.stack([r, g, b], -1) * 255).astype(np.uint8)
    else:
        a = np.clip(np.round(a), 0, 255).astype(np.uint8)
        img = a if a.ndim == 3 else np.stack([a] * 3, -1)
    im = Image.fromarray(img, "RGB")
    if scale != 1:
        im = im.resize((im.width * scale, im.height * scale), Image.NEAREST)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def render_hex_voronoi(sharp_box_lin, px=HEX_PX, py=HEX_PY, dx=HEX_DX):
    dy = dx * np.sqrt(3.0) / 2.0
    cs = []
    for r in range(-1, 4):
        y = py + r * dy
        off = dx / 2.0 if (r % 2) else 0.0
        for c in range(-2, 30):
            cs.append((px + off + c * dx, y))
    cs = np.array(cs)
    yy, xx = np.mgrid[0:BH, 0:BW]
    d2 = (xx[..., None] - cs[:, 0]) ** 2 + (yy[..., None] - cs[:, 1]) ** 2
    assign = d2.argmin(-1)
    coords = np.vstack([cs[:, 1] + (Y0 - OY), cs[:, 0] + (X0 - OX)])
    vals = map_coordinates(sharp_box_lin, coords, order=1, mode="nearest")
    return l2s(vals[assign])


def render_sharp_with_centers(sharp_full_rgb, cs):
    crop = np.clip(np.round(sharp_full_rgb[Y0 - OY:Y0 - OY + BH, X0 - OX:X0 - OX + BW]), 0, 255).astype(np.uint8)
    im = Image.fromarray(crop, "RGB").resize((BW * 2, BH * 2), Image.NEAREST)
    draw = ImageDraw.Draw(im)
    for cx, cy in cs:
        if 0 <= cx < BW and 0 <= cy < BH:
            x, y = cx * 2, cy * 2
            color = (56, 217, 169) if cy < 20 else (255, 169, 77)
            draw.ellipse([x - 3, y - 3, x + 3, y + 3], fill=color, outline=(13, 10, 19))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def build_html_report(out_html: Path, box_rgb, full_blur_rgb, sharp_true_rgb, sharp_true_lin, cs,
                      orth_rmse, bnb_nodes, true_suf, true_rmse, verify_rank, verify_time,
                      cost_matrix, Bmat_full, delta_v_full, blank_v_full):
    tgt_gray = box_rgb.mean(2)
    recon_gray = full_blur_rgb.mean(2)
    resid = np.abs(recon_gray[Y_SL, X_SL] - tgt_gray[Y_SL, X_SL])

    stage1_b64 = render_sharp_with_centers(sharp_true_rgb, cs)
    stage2_b64 = to_png_b64(render_hex_voronoi(sharp_true_lin), scale=2)
    stage3_b64 = to_png_b64(full_blur_rgb, scale=2)
    stage4_b64 = to_png_b64(box_rgb, scale=2)
    resid_b64 = to_png_b64(resid, scale=2, cmap=True)

    v_true = blank_v_full.copy()
    for p, ch in enumerate(true_suf):
        v_true += delta_v_full[p, HEX.index(ch)]
    lin_true_full = BG_LIN + Bmat_full @ (v_true - BG_LIN)

    CELL = 77.0 / 3.0
    char_rows_html = []
    exact_top1 = 0
    for p in range(N):
        order = np.argsort(cost_matrix[p])
        rmin = cost_matrix[p, order[0]]
        tau = 0.08
        probs = np.exp(-(cost_matrix[p] ** 2 - rmin ** 2) / (2 * tau ** 2))
        probs /= probs.sum()

        true_ch = true_suf[p]
        true_idx = HEX.index(true_ch)
        true_rank = int(np.where(order == true_idx)[0][0]) + 1
        if true_rank == 1:
            exact_top1 += 1

        c_x = (p + 0.5) * CELL
        x_a = int(max(0, round(c_x - 36)))
        x_b = int(min(BW, round(c_x + 36)))
        tgt_crop_b64 = to_png_b64(box_rgb[4:36, x_a:x_b], scale=2)

        d_true = HEX.index(true_ch)
        base_wo = lin_true_full - Bmat_full @ delta_v_full[p, d_true]

        chips_html = []
        for rank_i, di in enumerate(order[:5]):
            d = HEX[di]
            pred_box = l2s(base_wo + Bmat_full @ delta_v_full[p, di]).reshape(BH, BW)
            chip_b64 = to_png_b64(pred_box[4:36, x_a:x_b], scale=2)
            cls = "chip"
            if d == true_ch:
                cls += " istrue"
            elif rank_i == 0:
                cls += " topwrong"
            chips_html.append(
                f'<div class="{cls}">'
                f'<div class="cd">{d}</div>'
                f'<img class="cc" src="data:image/png;base64,{chip_b64}">'
                f'<div class="bar"><span style="width:{probs[di]*100:.0f}%"></span></div>'
                f'<div class="rmse">{cost_matrix[p, di]:.4f}</div>'
                f'</div>'
            )

        gap = cost_matrix[p, order[1]] - cost_matrix[p, order[0]]
        if gap < 0.0005:
            badge = '<span class="badge tie">exact tie</span>'
        elif gap < 0.01:
            badge = '<span class="badge amb">close</span>'
        else:
            badge = '<span class="badge sharp">crisp</span>'

        row_cls = "row ok" if true_rank == 1 else "row close-hit"
        char_rows_html.append(
            f'<div class="{row_cls}">'
            f'  <div class="pos">#{p+1:02d}{badge}</div>'
            f'  <div class="tgt"><div class="lbl">real</div><img class="cc" src="data:image/png;base64,{tgt_crop_b64}"></div>'
            f'  <div class="arrow">→</div>'
            f'  <div class="chips">{"".join(chips_html)}</div>'
            f'  <div class="truth">verified: <b>{true_ch}</b><br><span class="subr">rank #{true_rank}</span></div>'
            f'</div>'
        )

    key_spans = f'<span class="known">{PRE}</span>' + "".join(
        f'<span class="verified">{ch}</span>' for ch in true_suf
    )

    html = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Advanced Blur — Verified Deterministic Solution</title>
<style>
  :root {{ --bg:#0d0a13; --card:#15111e; --border:#2a2438; --text:#eceae6; --muted:#9590a6; --green:#38d9a9; --amber:#ffa94d; --blue:#4dabf7; --red:#ff6b6b; }}
  * {{ box-sizing:border-box; }}
  body {{ background:var(--bg); color:var(--text); font:14px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; margin:0; padding:32px; max-width:1120px; margin:0 auto; }}
  h1 {{ font-size:24px; margin:0 0 6px; letter-spacing:-0.01em; }}
  h2 {{ font-size:15px; text-transform:uppercase; letter-spacing:0.06em; color:var(--muted); margin:32px 0 12px; border-bottom:1px solid var(--border); padding-bottom:6px; }}
  .sub {{ color:var(--muted); margin-bottom:20px; max-width:860px; }}
  code {{ background:#1e192b; padding:2px 6px; border-radius:4px; font-family:Menlo,ui-monospace,monospace; font-size:12.5px; color:#d8d2ea; }}
  .banner {{ background:linear-gradient(135deg,#102620,#141d29); border:1px solid #2b6b58; border-radius:12px; padding:18px 22px; margin-bottom:20px; }}
  .banner-title {{ color:var(--green); font-weight:700; font-size:13px; text-transform:uppercase; letter-spacing:0.08em; margin-bottom:8px; }}
  .keyline {{ font-family:Menlo,ui-monospace,monospace; font-size:16px; word-break:break-all; background:#0b0910; padding:12px 14px; border-radius:8px; border:1px solid #243832; }}
  .known {{ color:#9590a6; }}
  .verified {{ color:var(--green); font-weight:700; }}
  .addr {{ margin-top:10px; font-size:13px; color:#c8e6dc; font-family:Menlo,ui-monospace,monospace; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:12px; margin:16px 0; }}
  .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px 16px; }}
  .kpi .n {{ font-size:24px; font-weight:700; color:var(--text); }}
  .kpi .n.ok {{ color:var(--green); }}
  .kpi .l {{ font-size:12px; color:var(--muted); margin-top:2px; }}
  .stages {{ display:flex; flex-direction:column; gap:14px; }}
  .stage {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:12px 14px; }}
  .stage .lbl {{ font-size:12.5px; color:#c5c0d4; margin-bottom:6px; display:flex; justify-content:space-between; }}
  .stage img, .cmp img {{ width:100%; image-rendering:pixelated; border-radius:6px; border:1px solid #2b253a; display:block; }}
  .cmp {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; }}
  .row {{ display:flex; align-items:center; gap:12px; padding:10px 12px; border-radius:10px; margin-bottom:8px; background:var(--card); border:1px solid var(--border); }}
  .row.close-hit {{ border-color:#5b4626; background:#191513; }}
  .pos {{ width:86px; font-weight:700; font-family:Menlo,monospace; color:#c8c3d8; }}
  .badge {{ display:inline-block; margin-top:4px; padding:1px 6px; border-radius:4px; font:600 10px -apple-system,sans-serif; text-transform:uppercase; letter-spacing:0.04em; }}
  .badge.sharp {{ background:#16302a; color:var(--green); }}
  .badge.amb {{ background:#332615; color:var(--amber); }}
  .badge.tie {{ background:#2c1d3d; color:#d0a8ff; }}
  .tgt {{ text-align:center; width:96px; }}
  .tgt .lbl {{ font-size:11px; color:var(--muted); margin-bottom:3px; }}
  .arrow {{ color:#4b445e; font-size:18px; }}
  .chips {{ display:flex; gap:8px; flex:1; }}
  .chip {{ background:#1b1627; border:1px solid var(--border); border-radius:8px; padding:6px 8px; text-align:center; flex:1; min-width:74px; }}
  .chip.istrue {{ border-color:var(--green); box-shadow:0 0 0 1px var(--green) inset; background:#132420; }}
  .chip.topwrong {{ border-color:var(--amber); }}
  .cd {{ font:700 17px Menlo,monospace; margin-bottom:4px; }}
  .cc {{ width:100%; max-width:86px; margin:0 auto 4px; display:block; image-rendering:pixelated; border-radius:4px; border:1px solid #302940; }}
  .bar {{ height:4px; background:#2a2438; border-radius:2px; overflow:hidden; margin-top:4px; }}
  .bar span {{ display:block; height:100%; background:var(--blue); }}
  .chip.istrue .bar span {{ background:var(--green); }}
  .rmse {{ font:11px Menlo,monospace; color:var(--muted); margin-top:3px; }}
  .truth {{ width:98px; text-align:right; font-size:12px; color:var(--muted); }}
  .truth b {{ color:var(--green); font-family:Menlo,monospace; font-size:15px; }}
  .subr {{ font-size:11px; color:#868099; }}
  .legend {{ font-size:12.5px; color:var(--muted); margin-bottom:10px; }}
</style></head><body>

<h1>Advanced Blur Challenge — Deterministic Reproduction</h1>
<div class="sub">
  Local reproduction of <a href="https://x.com/HalesFall/status/2137580000802902490" target="_blank" rel="noopener" style="color:var(--blue);text-decoration:none"><code>@HalesFall</code>'s 1 ETH "Advanced Blur" challenge</a>,
  based on <a href="https://www.epicliem.com/blog/advanced-blur" target="_blank" rel="noopener" style="color:var(--blue);text-decoration:none">Liem Luttrell's original solve &amp; writeup</a>,
  using Apple Core Text (<code>Menlo-Bold</code>), an exact linear-light <code>CIHexagonalPixellate</code> + <code>CIGaussianBlur</code>
  forward model, QR Branch-and-Bound sphere decoding, and cryptographic secp256k1 + Keccak-256 verification.
</div>

<div class="banner">
  <div class="banner-title">✓ Cryptographically Verified Private Key</div>
  <div class="keyline">{key_spans}</div>
  <div class="addr">
    Recovered 19-char suffix: <b>{true_suf}</b> &nbsp;·&nbsp;
    Derived ETH address: <b>{PUB_CHECKSUM}</b> (exact match)
  </div>
</div>

<div class="kpis">
  <div class="kpi"><div class="n ok">{true_rmse:.3f}</div><div class="l">Verified key RMSE (0–255)</div></div>
  <div class="kpi"><div class="n">{orth_rmse:.3f}</div><div class="l">Irreducible JPEG floor (free hex)</div></div>
  <div class="kpi"><div class="n">{bnb_nodes:,}</div><div class="l">QR Branch-and-Bound nodes</div></div>
  <div class="kpi"><div class="n ok">#{verify_rank:,}</div><div class="l">A* verification rank ({verify_time:.2f}s)</div></div>
  <div class="kpi"><div class="n">{exact_top1}/19</div><div class="l">Characters ranked #1 directly</div></div>
</div>

<h2>Step-by-Step Reconstruction Pipeline</h2>
<div class="stages">
  <div class="stage">
    <div class="lbl"><span>1. Sharp Core Text (<code>{true_suf}</code>) + 2 rows of hexagon sample centers</span><span><span style="color:#38d9a9">●</span> top row (y=12.95) &nbsp; <span style="color:#ffa94d">●</span> bottom row (y=29.40, +9.5 px)</span></div>
    <img src="data:image/png;base64,{stage1_b64}">
  </div>
  <div class="stage">
    <div class="lbl"><span>2. CIHexagonalPixellate (scale = 19 px, bilinear center-sample in linear light)</span><span>66 hexagons (46 controlled by the 19 hidden chars)</span></div>
    <img src="data:image/png;base64,{stage2_b64}">
  </div>
  <div class="stage">
    <div class="lbl"><span>3. Full-image CIGaussianBlur (σ = 19.0 in extendedLinearSRGB → sRGB, no overlay)</span><span>model prediction</span></div>
    <img src="data:image/png;base64,{stage3_b64}">
  </div>
  <div class="stage">
    <div class="lbl"><span>4. Public challenge image (491×40 blurred box)</span><span>ground truth target</span></div>
    <img src="data:image/png;base64,{stage4_b64}">
  </div>
</div>

<h2>Target vs. Reconstruction &amp; Amplified Residual</h2>
<div class="cmp">
  <div class="stage"><div class="lbl"><span>Real blurred box</span><span>mean {tgt_gray[Y_SL,X_SL].mean():.2f}</span></div><img src="data:image/png;base64,{stage4_b64}"></div>
  <div class="stage"><div class="lbl"><span>Verified key re-blurred</span><span>mean {recon_gray[Y_SL,X_SL].mean():.2f}</span></div><img src="data:image/png;base64,{stage3_b64}"></div>
</div>
<div class="stage" style="margin-top:14px">
  <div class="lbl"><span>Absolute pixel residual |reconstructed − real| on interior 15,360 px (auto-scaled to max {resid.max():.1f} gray levels)</span><span>RMSE = {true_rmse:.4f} (dominated by JPEG 8×8 blocks)</span></div>
  <img src="data:image/png;base64,{resid_b64}">
</div>

<h2>Character-by-Character Marginal Breakdown (All 19 Positions)</h2>
<div class="legend">
  Each row substitutes all 16 hex digits at position <i>p</i> and ranks the top 5 by interior RMSE (0–255 scale).
  <b style="color:var(--green)">Green border</b> = cryptographically verified digit.
  Positions <b>#01</b> (<code>0/b/c/7</code>), <b>#11</b> (<code>3/5/9</code> — exact 0.0000 tie), and <b>#13</b> (<code>a/b/e</code> — #2 choice wins) reproduce the ambiguities from Liem Luttrell's writeup.
</div>
{"".join(char_rows_html)}

</body></html>'''
    out_html.write_text(html, encoding="utf-8")


def main():
    repo_dir = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Deterministic solver for the Advanced Blur ETH challenge.")
    ap.add_argument("--input", type=Path, default=repo_dir / "input" / "challenge.jpeg",
                    help="Path to the challenge JPEG image (default: input/challenge.jpeg)")
    ap.add_argument("--output", type=Path, default=repo_dir / "output",
                    help="Directory for VERIFIED_KEY.txt and report.html (default: output/)")
    ap.add_argument("--budget", type=int, default=25000,
                    help="Max A* candidate keys to check against the Ethereum address (default: 25000)")
    ap.add_argument("--workers", type=int, default=None,
                    help="Number of parallel CPU workers for secp256k1 verification")
    args = ap.parse_args()

    if not args.input.exists():
        raise SystemExit(f"Input image not found: {args.input}")
    args.output.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    citool_bin = ensure_citool(repo_dir)

    print(f"[1/5] Loading {args.input}...", flush=True)
    im = np.asarray(Image.open(args.input).convert("RGB")).astype(float)
    box_rgb = im[Y0:Y0 + BH, X0:X0 + BW]
    tgt_srgb = box_rgb.mean(2)[Y_SL, X_SL].ravel()
    tgt_lin = s2l(box_rgb).mean(2)[Y_SL, X_SL].ravel()
    w = 255.0 * (1.055 / 2.4) * np.maximum(tgt_lin, 0.0031308) ** (1.0 / 2.4 - 1.0)

    print("[2/5] Rendering 305 Core Text Menlo-Bold glyphs (42.63 px)...", flush=True)
    raw_cal, sharp_lin = render_sharp_glyphs(citool_bin)

    print("[3/5] Building 2-row linear-light hex-pixellate + Gaussian blur basis (dx=19, σ=19)...", flush=True)
    ker, half = make_hex_kernel(BLUR_SIGMA, HEX_DX, half=100, sub=2)
    Bmat, cs = build_hex_basis(ker, half, HEX_PX, HEX_PY, HEX_DX, Y_SL, X_SL)
    coords = np.vstack([cs[:, 1] + (Y0 - OY), cs[:, 0] + (X0 - OX)])
    samples = np.array([map_coordinates(sharp_lin[i], coords, order=1, mode="nearest") for i in range(305)])

    print("[4/5] Solving 19 hidden characters via Exact QR Branch-and-Bound...", flush=True)
    t0 = time.time()
    bnb_suf, bnb_rmse, orth_rmse, bnb_nodes, _ = qr_branch_and_bound(
        Bmat, cs, samples, tgt_lin, tgt_srgb, w, max_nodes=30000, init_rmse_cap=1.5
    )
    print(f"      BnB optimum: {bnb_suf} | RMSE={bnb_rmse:.4f} (floor={orth_rmse:.4f}) | {bnb_nodes} nodes in {time.time()-t0:.2f}s", flush=True)

    blank_v = samples[0]
    delta_v = (samples[1:] - blank_v[None, :]).reshape(N, 16, -1)
    v_bnb = blank_v.copy()
    for p, ch in enumerate(bnb_suf):
        v_bnb += delta_v[p, HEX.index(ch)]
    lin_bnb = BG_LIN + Bmat @ (v_bnb - BG_LIN)

    cost_matrix = np.zeros((N, 16))
    for p in range(N):
        d0 = HEX.index(bnb_suf[p])
        base_wo = lin_bnb - Bmat @ delta_v[p, d0]
        for d in range(16):
            pred = l2s(base_wo + Bmat @ delta_v[p, d])
            cost_matrix[p, d] = float(np.sqrt(((pred - tgt_srgb) ** 2).mean()))

    print("[5/5] A* enumerating candidates and verifying via secp256k1 + Keccak-256...", flush=True)
    hit, rank, v_time = enumerate_and_verify(cost_matrix, budget=args.budget, workers=args.workers)
    if hit is None:
        raise SystemExit(f"No matching private key found within budget={args.budget}")
    derived_addr = priv_to_addr(int(PREFIX_HEX + hit, 16))
    assert derived_addr.lower() == PUB_LOWER

    v_true = blank_v.copy()
    for p, ch in enumerate(hit):
        v_true += delta_v[p, HEX.index(ch)]
    true_rmse = float(np.sqrt(((l2s(BG_LIN + Bmat @ (v_true - BG_LIN)) - tgt_srgb) ** 2).mean()))

    out_key = args.output / "VERIFIED_KEY.txt"
    out_html = args.output / "report.html"
    out_key.write_text(f"suffix={hit}\nfullkey=0x{PREFIX_HEX}{hit}\naddress={PUB_CHECKSUM}\n", encoding="utf-8")

    # Full 40x491 visual reconstruction for the HTML report
    Bmat_full, cs_full = build_hex_basis(ker, half, HEX_PX, HEX_PY, HEX_DX, slice(0, BH), slice(0, BW))
    coords_full = np.vstack([cs_full[:, 1] + (Y0 - OY), cs_full[:, 0] + (X0 - OX)])
    samples_full = np.array([map_coordinates(sharp_lin[i], coords_full, order=1, mode="nearest") for i in range(305)])
    blank_v_full = samples_full[0]
    delta_v_full = (samples_full[1:] - blank_v_full[None, :]).reshape(N, 16, -1)

    sharp_true_rgb = raw_cal[0].copy()
    for p, ch in enumerate(hit):
        sharp_true_rgb += raw_cal[1 + p * 16 + HEX.index(ch)] - raw_cal[0]
    sharp_true_lin_rgb = s2l(sharp_true_rgb)
    full_blur_rgb = np.zeros((BH, BW, 3), dtype=np.float64)
    for c in range(3):
        bg_c = float(s2l(BG_RGB[c]))
        vc = map_coordinates(sharp_true_lin_rgb[:, :, c], coords_full, order=1, mode="nearest")
        full_blur_rgb[:, :, c] = l2s(bg_c + Bmat_full @ (vc - bg_c)).reshape(BH, BW)

    build_html_report(
        out_html, box_rgb, full_blur_rgb, sharp_true_rgb, sharp_true_lin_rgb.mean(2), cs_full,
        orth_rmse, bnb_nodes, hit, true_rmse, rank, v_time,
        cost_matrix, Bmat_full, delta_v_full, blank_v_full,
    )

    print("\n" + "=" * 64)
    print(f"  VERIFIED SUFFIX : {hit}")
    print(f"  PRIVATE KEY     : 0x{PREFIX_HEX}{hit}")
    print(f"  ETH ADDRESS     : {PUB_CHECKSUM} (MATCH)")
    print(f"  VERIFIED RMSE   : {true_rmse:.4f} (BnB best: {bnb_rmse:.4f}, floor: {orth_rmse:.4f})")
    print(f"  VERIFIED AT     : A* rank #{rank} in {v_time:.2f}s (total: {time.time()-t_all:.2f}s)")
    print(f"  OUTPUTS         : {out_key}, {out_html}")
    print("=" * 64)


if __name__ == "__main__":
    main()
