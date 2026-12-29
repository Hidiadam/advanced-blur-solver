"""Pure-Python Ethereum address derivation (secp256k1 + Keccak-256, zero external crypto deps)."""

SECP256K1_N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
_P = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F
_GX = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798
_GY = 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8

_RC = [
    0x0000000000000001, 0x0000000000008082, 0x800000000000808A, 0x8000000080008000,
    0x000000000000808B, 0x0000000080000001, 0x8000000080008081, 0x8000000000008009,
    0x000000000000008A, 0x0000000000000088, 0x0000000080008009, 0x000000008000000A,
    0x000000008000808B, 0x800000000000008B, 0x8000000000008089, 0x8000000000008003,
    0x8000000000008002, 0x8000000000000080, 0x000000000000800A, 0x800000008000000A,
    0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008,
]
_R = [
    [0, 36, 3, 41, 18],
    [1, 44, 10, 45, 2],
    [62, 6, 43, 15, 61],
    [28, 55, 25, 21, 56],
    [27, 20, 39, 8, 14],
]


def _rol(x: int, n: int) -> int:
    return ((x << n) | (x >> (64 - n))) & 0xFFFFFFFFFFFFFFFF


def _keccak_f(S):
    for rc in _RC:
        C = [S[x][0] ^ S[x][1] ^ S[x][2] ^ S[x][3] ^ S[x][4] for x in range(5)]
        D = [C[(x - 1) % 5] ^ _rol(C[(x + 1) % 5], 1) for x in range(5)]
        for x in range(5):
            for y in range(5):
                S[x][y] ^= D[x]
        B = [[0] * 5 for _ in range(5)]
        for x in range(5):
            for y in range(5):
                B[y][(2 * x + 3 * y) % 5] = _rol(S[x][y], _R[x][y])
        for x in range(5):
            for y in range(5):
                S[x][y] = B[x][y] ^ ((~B[(x + 1) % 5][y]) & B[(x + 2) % 5][y])
        S[0][0] ^= rc
    return S


def keccak256(data: bytes) -> bytes:
    rate = 136
    S = [[0] * 5 for _ in range(5)]
    pad = data + b"\x01" + b"\x00" * ((-len(data) - 2) % rate) + b"\x80"
    for off in range(0, len(pad), rate):
        blk = pad[off:off + rate]
        for i in range(rate // 8):
            S[i % 5][i // 5] ^= int.from_bytes(blk[i * 8:i * 8 + 8], "little")
        S = _keccak_f(S)
    out = b""
    while len(out) < 32:
        for i in range(rate // 8):
            out += int(S[i % 5][i // 5]).to_bytes(8, "little")
        if len(out) < 32:
            S = _keccak_f(S)
    return out[:32]


def _jdouble(Pt):
    X1, Y1, Z1 = Pt
    if Y1 == 0:
        return (0, 0, 0)
    S = (4 * X1 * Y1 * Y1) % _P
    M = (3 * X1 * X1) % _P
    X3 = (M * M - 2 * S) % _P
    Y3 = (M * (S - X3) - 8 * (Y1 * Y1) ** 2) % _P
    Z3 = (2 * Y1 * Z1) % _P
    return (X3, Y3, Z3)


def _jadd(Pt, Qt):
    X1, Y1, Z1 = Pt
    X2, Y2, Z2 = Qt
    if Z1 == 0:
        return Qt
    if Z2 == 0:
        return Pt
    Z1Z1 = (Z1 * Z1) % _P
    Z2Z2 = (Z2 * Z2) % _P
    U1 = (X1 * Z2Z2) % _P
    U2 = (X2 * Z1Z1) % _P
    S1 = (Y1 * Z2 * Z2Z2) % _P
    S2 = (Y2 * Z1 * Z1Z1) % _P
    if U1 == U2:
        if S1 != S2:
            return (0, 0, 0)
        return _jdouble(Pt)
    H = (U2 - U1) % _P
    Rr = (S2 - S1) % _P
    HH = (H * H) % _P
    HHH = (H * HH) % _P
    V = (U1 * HH) % _P
    X3 = (Rr * Rr - HHH - 2 * V) % _P
    Y3 = (Rr * (V - X3) - S1 * HHH) % _P
    Z3 = (Z1 * Z2 * H) % _P
    return (X3, Y3, Z3)


def _scalar_mul(k: int):
    R = (0, 0, 0)
    Qt = (_GX, _GY, 1)
    while k:
        if k & 1:
            R = _jadd(R, Qt)
        Qt = _jdouble(Qt)
        k >>= 1
    return R


def priv_to_addr(k: int) -> str:
    """Derive lowercase 0x-prefixed Ethereum address from integer private key k."""
    X, Y, Z = _scalar_mul(k)
    zi = pow(Z, _P - 2, _P)
    zi2 = (zi * zi) % _P
    x = (X * zi2) % _P
    y = (Y * zi2 * zi) % _P
    pub = x.to_bytes(32, "big") + y.to_bytes(32, "big")
    return "0x" + keccak256(pub)[-20:].hex()
