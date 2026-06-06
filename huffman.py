import heapq
import struct
from collections import defaultdict
from typing import Union
import numpy as np

#NÚT CÂY HUFFMAN

class HuffNode:
    __slots__ = ("val", "freq", "left", "right", "_id")
    _counter = 0

    def __init__(self, val, freq, left=None, right=None):
        self.val   = val 
        self.freq  = freq
        self.left  = left
        self.right = right
        HuffNode._counter += 1
        self._id = HuffNode._counter

    def __lt__(self, other):
        if self.freq != other.freq:
            return self.freq < other.freq
        return self._id < other._id

    def is_leaf(self):
        return self.val is not None

#XÂY CÂY-GEN CODEBOOK

def build_huffman(symbols: Union[list, np.ndarray]) -> tuple[dict, HuffNode]:

    if isinstance(symbols, np.ndarray):
        symbols = symbols.tolist()

    freq: dict[int, int] = defaultdict(int)
    for s in symbols:
        freq[s] += 1

    heap = [HuffNode(v, f) for v, f in freq.items()]
    heapq.heapify(heap)

    if len(heap) == 1:
        only = heapq.heappop(heap)
        root = HuffNode(None, only.freq, left=only)
        return {only.val: "0"}, root

    while len(heap) > 1:
        l = heapq.heappop(heap)
        r = heapq.heappop(heap)
        heapq.heappush(heap, HuffNode(None, l.freq + r.freq, l, r))

    root = heap[0]
    codebook: dict[int, str] = {}

    def _traverse(node: HuffNode, code: str):
        if node.is_leaf():
            codebook[node.val] = code if code else "0"
            return
        if node.left:
            _traverse(node.left,  code + "0")
        if node.right:
            _traverse(node.right, code + "1")

    _traverse(root, "")
    return codebook, root

#ENCODE

def encode(symbols: Union[list, np.ndarray], codebook: dict) -> str:
    """Q[k] → chuoi bit '0'/'1'."""
    if isinstance(symbols, np.ndarray):
        symbols = symbols.tolist()
    return "".join(codebook[s] for s in symbols)

#DECODE

def decode(bitstring: str, root: HuffNode) -> list:
    if root.is_leaf():
        return [root.val] * len(bitstring)

    result = []
    node   = root
    for bit in bitstring:
        node = node.left if bit == "0" else node.right
        if node.is_leaf():
            result.append(node.val)
            node = root
    return result

#REBUILD CÂY TỪ CODEBOOK

def rebuild_tree(codebook: dict) -> HuffNode:
    root = HuffNode(None, 0)
    for sym, code in codebook.items():
        node = root
        for bit in code:
            if bit == "0":
                if node.left  is None: node.left  = HuffNode(None, 0)
                node = node.left
            else:
                if node.right is None: node.right = HuffNode(None, 0)
                node = node.right
        node.val = sym
    return root

#PACK / UNPACK

def pack_bits(bitstring: str) -> tuple[bytes, int]:
    n   = len(bitstring)
    pad = (8 - n % 8) % 8
    padded = bitstring + "0" * pad
    data = bytearray(int(padded[i:i+8], 2) for i in range(0, len(padded), 8))
    return bytes(data), n


def unpack_bits(data: bytes, n_bits: int) -> str:
    bits = "".join(f"{b:08b}" for b in data)
    return bits[:n_bits]

#SERIALIZE / DESERIALIZE CODEBOOK

def serialize_codebook(codebook: dict) -> bytes:
    buf = bytearray()
    buf += struct.pack(">H", len(codebook))
    for sym in sorted(codebook.keys()):
        code      = codebook[sym]
        code_data, _ = pack_bits(code)
        buf += struct.pack(">i", int(sym)) 
        buf += struct.pack("B",  len(code))
        buf += code_data
    return bytes(buf)


def deserialize_codebook(data: bytes, offset: int = 0) -> tuple[dict, int]:
    start  = offset
    n_sym, = struct.unpack_from(">H", data, offset); offset += 2
    codebook: dict[int, str] = {}
    for _ in range(n_sym):
        sym,      = struct.unpack_from(">i", data, offset); offset += 4
        code_len, = struct.unpack_from("B",  data, offset); offset += 1
        n_bytes   = (code_len + 7) // 8
        raw       = data[offset: offset + n_bytes];        offset += n_bytes
        codebook[sym] = unpack_bits(raw, code_len)
    return codebook, offset - start
#THỐNG KÊ

def stats(symbols: Union[list, np.ndarray],
          codebook: dict,
          label: str = "") -> dict:
    if isinstance(symbols, np.ndarray):
        symbols = symbols.tolist()

    total      = len(symbols)
    n_unique   = len(codebook)
    zero_pct   = 100.0 * symbols.count(0) / total if total else 0
    avg_bits   = sum(len(codebook[s]) for s in symbols) / total if total else 0

    if label:
        print(f"  [{label}] symbols={total}, unique={n_unique}, "
              f"zero={zero_pct:.1f}%, avg_code={avg_bits:.3f} bit/coeff")
    return {"avg_bits": avg_bits, "n_symbols": total,
            "n_unique": n_unique, "zero_pct": zero_pct}

#DEMO

def _demo():
    from collections import Counter

    print("=" * 60)
    print("HUFFMAN — ROUNDTRIP FRAME HE SO MDCT")
    print("=" * 60)
    rng = np.random.default_rng(42)
    N   = 512
    Q   = rng.laplace(0, 1.5, N).astype(int)
    Q[N // 2:] = 0  

    print(f"\n[1] Q[k]: {N} he so | zeros={np.sum(Q==0)} ({100*np.sum(Q==0)/N:.0f}%)")

    #Build
    codebook, root = build_huffman(Q)
    info = stats(Q, codebook, label="frame0")

    #Encode
    bitstring          = encode(Q, codebook)
    data_bytes, n_bits = pack_bits(bitstring)
    cb_bytes           = serialize_codebook(codebook)

    orig_bits  = N * 16 
    huff_bits  = n_bits
    hdr_bits   = len(cb_bytes) * 8
    total_bits = huff_bits + hdr_bits

    print(f"\n[2] Bitstream")
    print(f"Fixed 16-bit : {orig_bits:6d} bit")
    print(f"Huffman data     : {huff_bits:6d} bit")
    print(f"Codebook header  : {hdr_bits:6d} bit")
    print(f"Total             : {total_bits:6d} bit  →  {orig_bits/total_bits:.2f}x compressed")

    #Decode roundtrip
    codebook2, _  = deserialize_codebook(cb_bytes)
    root2         = rebuild_tree(codebook2)
    Q_rec         = np.array(decode(unpack_bits(data_bytes, n_bits), root2))
    ok = np.array_equal(Q, Q_rec)
    print(f"\n[3] Roundtrip: {'matched' if ok else 'not matched'}")

    print(f"\n[4] Top-10 symbol:")
    print(f"    {'Symbol':>8}  {'Freq':>6}  {'Code':>6}  code")
    for sym, code in sorted(codebook.items(), key=lambda x: len(x[1]))[:10]:
        print(f"    {sym:>8}  {Counter(Q.tolist())[sym]:>6}  {len(code):>4}b  {code}")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    _demo()
