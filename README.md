# Advanced Blur ETH Challenge — Deterministic Solver

Open-source, end-to-end deterministic reproduction of [`@HalesFall`'s 1 ETH "Advanced Blur" challenge](https://x.com/HalesFall/status/2137580000802902490), inspired by [Liem Luttrell's writeup](https://www.epicliem.com/blog/advanced-blur).

Recovers all **19 blurred hex characters** from the public screenshot in **~9 seconds** on Apple Silicon, verifies the candidate private keys against the target Ethereum address (`0x3f97062563fdbB518016DEdA3EfFD677202376a1`) using pure-Python `secp256k1 + Keccak-256`, and outputs a self-contained visual HTML report.

> The wallet is already swept and the challenge author explicitly gave public permission.

![Report Preview](report-preview.png)

## How It Works

1. **Core Text Glyph Basis (`citool.swift`):** Renders the visible prefix plus all `19 × 16` single-character candidates in macOS `Menlo-Bold` at `42.63 px` (matching the exact `77 px / 3 chars` advance width) with calibrated warm-white ink `(250, 249, 245)` on `(13, 10, 19)`.
2. **Linear-Light Forward Model:** Models Apple's `CIHexagonalPixellate(scale=19)` followed by full-image `CIGaussianBlur(radius=19.0)` in `extendedLinearSRGB → sRGB` (zero overlay). Only **2 staggered rows of hexagons** intersect the text; rows above/below sample flat background.
3. **Exact QR Branch-and-Bound (Sphere Decoder):** Orders the unknown hexagons by character and computes the upper-triangular QR decomposition `W·B = Q·R`. Depth-first branch-and-bound prunes the `16^19` search space to **~7,500 nodes (`0.12 s`)** and finds the global optimum (`RMSE ≈ 0.67` gray levels vs `0.55` JPEG noise floor).
4. **Marginal Enumeration & Address Verification (`eth_verify.py`):** Computes per-position RMSE marginals (capturing exact ties and close #2/#3 candidates at ambiguous positions like #1, #11, and #13), A*-enumerates suffixes in order of increasing squared pixel error, and verifies them in parallel across all CPU cores until `address(privkey) == 0x3f97062563fdbB518016DEdA3EfFD677202376a1`.

## Requirements

- **macOS** (uses Apple Core Text via Swift for exact `Menlo-Bold` glyph rasterization)
- **Swift** command-line tools (`xcode-select --install`)
- **Python 3.9+** with `numpy`, `scipy`, `Pillow` (no external crypto libraries required)

```bash
pip3 install numpy scipy pillow
```

## Usage

Place the challenge screenshot at `input/challenge.jpeg` and run:

```bash
python3 solve.py --input input/challenge.jpeg --output output
```

Outputs written to `output/`:
- `output/VERIFIED_KEY.txt` — the cryptographically verified suffix, full private key, and matching Ethereum address
- `output/report.html` — visual step-by-step reconstruction, residual heatmap, and per-character marginal breakdown

## Repository Structure

```text
.
├── solve.py        # Main end-to-end solver + HTML report generator
├── citool.swift    # Minimal Core Text batch renderer (auto-compiled on first run)
├── eth_verify.py   # Pure-Python secp256k1 + Keccak-256 address derivation
├── input/          # Place challenge.jpeg here
└── output/         # Generated VERIFIED_KEY.txt and report.html
```

## Credits

- Challenge by [`@HalesFall`](https://x.com/HalesFall/status/2137580000802902490)
- Original solve & writeup by [Liem Luttrell (`epicliem.com`)](https://www.epicliem.com/blog/advanced-blur)