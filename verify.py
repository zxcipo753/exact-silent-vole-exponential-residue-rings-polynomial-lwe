#!/usr/bin/env python3
"""Finite checks for silent VOLE, random OLE and Beaver triples.

Python 3.9 standard library, integer and rational arithmetic throughout.
The fixed testing RNG is for reproducibility. Never use it in a protocol.
"""

import itertools
import json
import random
from bisect import bisect_right
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
from math import gcd, prod
from operator import getitem
from typing import NamedTuple


def ceil_div(a, b):
    return (a + b - 1) // b


def dot(x, y):
    assert len(x) == len(y)
    return sum(a * b for a, b in zip(x, y))


def plus(x, y, a, q):
    """x + a*y, component by component."""
    assert len(x) == len(y)
    return tuple((v + a * w) % q for v, w in zip(x, y))


def dist(x, q):
    return min(x % q, (-x) % q)


def rnd(z, q, p):
    return ((2 * p * z + q) // (2 * q)) % p


# VOLE geometry, distribution laws, generator and protocol.


def check_carries():
    seed = {}
    rows = 0
    cases = [(p, cell) for p in (2, 3, 5, 7) for cell in range(1, 13)]
    cases.extend([(5, 16), (7, 32)])
    for p, cell in cases:
        q = p * cell
        tie = int(cell % 2 == 0)
        for e in range(-cell - tie, cell - tie + 1):
            for z in range(p):
                bad = sum((rnd(x, q, p) + rnd(cell * z + e - x, q, p) - z) % p != 0
                          for x in range(q))
                assert F(bad, q) == F(abs(e + tie), cell)
                rows += 1
                if (p, cell, e) in ((5, 16, 1), (5, 16, 3), (7, 32, 2), (7, 32, 5)):
                    seed[str((p, cell, e))] = str(F(bad, q))
    assert list(seed.values()) == ["1/8", "1/4", "3/32", "3/16"]
    # An exhaustive minimum over pairs of arbitrary local functions.
    minima = []
    for p, cell in [(2, 2), (2, 3), (3, 1)]:
        q = p * cell
        functions = list(itertools.product(range(p), repeat=q))
        edges = [(x, (cell * z + noise - x) % q, z)
                 for x, z, noise in itertools.product(range(q), range(p), range(2))]
        best = min(sum((f[x] + g[y] - z) % p != 0 for x, y, z in edges)
                   for f, g in itertools.product(functions, repeat=2))
        assert F(best, len(edges)) == F(1, 2 * cell)
        f0 = tuple(x // cell for x in range(q))
        g0 = tuple(-((-y) % q // cell) for y in range(q))
        assert all(((f0[x] + g0[y] - z) % p != 0) ==
                   (x % cell == 0 and (x + y - cell * z) % q == 1)
                   for x, y, z in edges)
        minima.append([p, cell, len(functions) ** 2, str(F(best, len(edges)))])
    return dict(signed_cases=rows, seed=seed, optimal_local_p_B_pairs_error=minima)


def check_vector_bound():
    # Two mixed moduli with correlated sparse noise. Use the swap coupling.
    group = list(itertools.product(range(2), range(3)))
    noise = {(0, 0): 2, (1, 0): 1, (0, 1): 1}
    code = [(0, 0), (1, 2)]

    def change(a, b, mult):
        return ((a[0] + mult * b[0]) % 2, (a[1] + mult * b[1]) % 3)

    overlaps = []
    for step in [(1, 0), (0, 1)]:
        overlaps.append(F(sum(min(noise.get(e, 0), noise.get(change(e, step, 1), 0))
                              for e in group), sum(noise.values())))
    bound = F(1, 2) / (1 + sum(1 / eta for eta in overlaps))
    assert overlaps == [F(1, 2), F(1, 4)] and bound == F(1, 14)
    edges = []
    for z, x, e in itertools.product(range(2), group, noise):
        y = change(change(code[z], e, 1), x, -1)
        edges.append((group.index(x), group.index(y), z, noise[e]))
    maps = list(itertools.product(range(2), repeat=len(group)))
    failures = min(sum(w for x, y, z, w in edges if f[x] ^ g[y] != z)
                   for f, g in itertools.product(maps, repeat=2))
    best = F(failures, sum(row[-1] for row in edges))
    assert best == F(1, 4) and best >= bound
    return dict(map_pairs=len(maps) ** 2, lower_bound=str(bound), minimum=str(best))


def bucket(z, B, L):
    return ((z + L // 2) // L) % B


def cut(z, L):
    return abs(z % L - L // 2)


def guard(z, B, L, E, inner=False):
    return 1 <= bucket(z, B, L) <= B - 1 - int(inner) and cut(z, L) > E * (1 + inner)


def check_geometry():
    identities = inclusions = models = 0
    for B, L in itertools.product((4, 8, 16), (4, 8, 16, 32, 64)):
        q = B * L
        for E in range((L - 1) // 8 + 1):
            models += 1
            assert guard(L, B, L, E, True)
            assert bucket(0, B, L) - bucket(-L, B, L) == 1 - B
            rejected = 0
            for z in range(q):
                assert bucket(z, B, L) == rnd(z, q, B)
                assert cut(z, L) == min(abs(z - (2*h + 1)*L//2) for h in range(-1, B+1))
                inner = guard(z, B, L, E, True)
                rejected += not inner
                if not guard(z, B, L, E):
                    assert not inner
                    continue
                for u, e in itertools.product((0, 1), range(-E, E+1)):
                    y = L*u+e
                    for d in (0, 1):
                        assert bucket(z, B, L) - bucket((z-d*y) % q, B, L) == d*u
                        identities += 1
                    if inner:
                        assert guard((z+y) % q, B, L, E)
                        inclusions += 1
            assert rejected == 2*L + (B-2)*(4*E+1)
    return dict(models=models, integer_identities=identities, inner_shifts=inclusions)


class Params(NamedTuple):
    n: int
    b: int
    N: int
    t: int
    B: int
    L: int
    c: int
    k: int
    q: int
    nu: int
    D: int
    Dp: int
    mo: int
    E: int
    R: int
    f: int
    a: int
    gain: int


def params(n, b, N):
    # Width b alone suffices. Even the large-n table never constructs 2**b.
    assert n >= 2 and min(b, N) >= 1
    c, t = (2*n*n).bit_length(), N*(n+b)
    w = (256*t*b - 1).bit_length()
    B = 1 << w
    assert 256*t*b <= B < 512*t*b
    k = max(4*c + 8, w + 4)
    while True:
        q, nu, D = 1 << k, n*k, (n+1)*k
        mo, E = D+2*n, nu*D*n*n
        threshold = max(32*E, 128*b*t*B*(4*E+1), 8*mo*n*n)
        if q > threshold:
            break
        # The threshold is nondecreasing. Every skipped k would also fail.
        k = threshold.bit_length()
    if k > max(4*c+8, w+4):
        prev_E = n**3*(n+1)*(k-1)**2
        assert (q >> 1) <= max(32*prev_E, 128*b*t*B*(4*prev_E+1),
                              8*((n+1)*(k-1)+2*n)*n*n)
    R = 8*n*n
    f = R - 2*n*c - 2*n
    a = (2*n*n+n)*k + R + R + f - 1
    gain = n*(k - 2*c - 2)
    L = q // B
    assert L*B == q and L % 2 == 0 and L > 128*b*t*(4*E+1) > 8*E
    assert f > 0 and 2*gain >= nu
    assert F(2*t, B) + F(t*B*(4*E+1), q) < F(1, 64*b)
    assert F(2*E, q) + F(1, 16) < F(1, 8)
    return Params(n, b, N, t, B, L, c, k, q, nu, D, (n+2)*k, mo, E, R, f, a, gain)


def grouped_tv(P, G, I, max_shares):
    # Each observed bit mask supports just {0}, just {1}, or both.
    # Weight each pattern by the number of concrete masks giving it.
    b = (P-1).bit_length()
    multiplicities = {(0,): G-I, (1,): G-I, (0, 1): I}
    types = Counter()
    for pattern in itertools.product(multiplicities, repeat=b):
        choices = tuple(x for x in range(P)
                        if all((x >> r) & 1 in opt for r, opt in enumerate(pattern)))
        if choices:
            types[choices] += prod(multiplicities[z] for z in pattern)
    assert types[tuple(range(P))] == I**b
    assert all(sum(count for ds, count in types.items() if x in ds) == G**b for x in range(P))
    gamma = F(I, G)**b
    pairs = list(itertools.combinations(range(P), 2))
    tv = {}
    for s in range(1, max_shares+1):
        denom = P**(s-1) * G**(s*b)
        mass, l1 = [0]*P, [0]*len(pairs)
        for observed in itertools.product(types, repeat=s):
            mult = prod(types[t] for t in observed)
            ways = Counter(sum(vals) % P for vals in itertools.product(*observed))
            if any(len(t) == P for t in observed):
                assert all(ways[i] == ways[0] for i in range(P))
            for d in range(P):
                mass[d] += mult*ways[d]
            for j, (d, e) in enumerate(pairs):
                l1[j] += mult*abs(ways[d]-ways[e])
        assert mass == [denom]*P
        distance = F(max(l1), 2*denom)
        bound = (1-gamma)**s
        assert 0 < distance <= bound
        tv[str(s)] = dict(max_TV=str(distance), bound=str(bound))
    return dict(P=P, b=b, gamma=str(gamma), by_share_count=tv)


def check_mask_laws():
    B, L, E = 8, 16, 1
    q, secret, cols = B*L, (L+E, 0), ((1, 1), (0, 1))
    universe = list(itertools.product(range(q), repeat=2))

    def valid(t, inner):
        return all(guard(dot(t, col), B, L, E, inner) for col in cols)

    good = {t for t in universe if valid(t, False)}
    inner = {t for t in universe if valid(t, True)}
    shifted = {plus(t, secret, -1, q) for t in good}
    common = good & shifted
    assert (0, L) in inner and inner <= common <= good
    assert len(good) == 91**2 and len(common) == 91*72
    assert F(len(common), len(good)) >= F(len(inner), q*q)
    for t in good:
        for d in (0, 1):
            a = plus(t, secret, -d, q)
            for col, u in zip(cols, (1, 0)):
                assert bucket(dot(t, col), B, L) - bucket(dot(a, col), B, L) == d*u
    small = [grouped_tv(P, len(good), len(common), 4 if P < 5 else 3) for P in (3, 4, 6)]
    # A second test uses theorem-sized margins. All exported columns coincide
    # and have phase L+E. Last-coordinate uniformity cancels equal fiber factors.
    p = params(2, 2, 1)
    G = (p.B-1)*(p.L-2*p.E-1)
    I = (p.B-2)*(p.L-3*p.E-1)
    assert F(I, G)**2 > F(63, 64)
    tight = [grouped_tv(P, G, I, 3) for P in (3, 4)]
    return dict(G=len(good), I=len(common), inner=len(inner), small=small, wide=tight)


@lru_cache(None)
def cdf(n):
    weights = []
    for t in range(-n * n, n * n + 1):
        x, term, acc = F(t * t, 2 * n * n), F(1), F(1)
        for j in range(1, 16 * n * n + 1):
            term *= x / j
            acc += term
        weights.append(1 / acc)
    assert weights == weights[::-1]
    endpoints = []
    total = sum(weights)
    cumul = F(0)
    for w in weights:
        cumul += w
        endpoints.append(int((1 << (4 * n)) * cumul / total))
    assert endpoints[-1] == 1 << (4 * n) and endpoints == sorted(endpoints)
    return tuple(endpoints)


def error(n, tape):
    assert 0 <= tape < 1 << (4 * n)
    return bisect_right(cdf(n), tape) - n * n


def bits(x, length):
    assert 0 <= x < 1 << length
    return tuple((x >> h) & 1 for h in range(length))


def value(tape):
    return sum(bit << i for i, bit in enumerate(tape))


def toeplitz(tape, h, f):
    size = len(tape)
    assert len(h) == size + f - 1
    return tuple(sum(h[i - j + size - 1] * bit for j, bit in enumerate(tape)) % 2
                 for i in range(f))


def stretch(tape, par):
    assert len(tape) == par.a
    n, k, R, f = par.n, par.k, par.R, par.f
    pos = 2 * n * n * k
    prefix = tape[:pos]
    matrix = [tuple(value(prefix[i + k * j:i + k * (j + 1)]) for j in range(n))
              for i in range(0, pos, n * k)]
    s = tuple(value(tape[pos + j * k:pos + (j + 1) * k]) for j in range(n))
    pos += n * k
    z, h = tape[pos:pos + R], tape[pos + R:]
    result = list(prefix)
    for i, row in enumerate(matrix):
        e = error(n, value(z[4 * n * i:4 * n * (i + 1)]))
        result.extend(bits((e - dot(row, s)) % par.q, k))
    answer = tuple(result) + h + toeplitz(z, h, f)
    assert len(answer) == par.a + par.gain
    return answer


def generate(tape, par):
    assert len(tape) == par.a
    if par.t <= par.a:
        return tape[:par.t]
    if par.t <= par.a + par.gain:
        return stretch(tape, par)[:par.t]

    def double_seed(state):
        buf = ()
        for _ in range(ceil_div(par.a, par.gain)):
            tmp = stretch(state, par)
            state, buf = tmp[:par.a], buf + tmp[par.a:]
        return state, buf[:par.a]

    level = [tape]
    while len(level)*par.a < par.t:
        level = [child for parent in level for child in double_seed(parent)]
    return tuple(itertools.chain.from_iterable(level))[:par.t]


def reduce_bits(tape, par, P):
    assert len(tape) == par.t and par.b == (P-1).bit_length()
    width = par.n + par.b
    return tuple(value(tape[i:i+width]) % P for i in range(0, par.t, width))


def check_generator(rng):
    for x in range(1, 16):
        counts = Counter(toeplitz(bits(x, 4), bits(h, 6), 3) for h in range(64))
        assert len(counts) == 8 and set(counts.values()) == {8}
    for n in (2, 3):
        hist = Counter(error(n, t) for t in range(1 << (4*n)))
        assert min(hist) >= -n*n and max(hist) <= n*n
        assert sum(hist.values()) == 1 << (4*n)
        for P in range(2, 50):
            width = (P-1).bit_length()+n
            counts = Counter(i % P for i in range(1 << width))
            tv = sum(abs(F(c, 1 << width)-F(1, P)) for c in counts.values())/2
            assert tv <= F(P, 1 << width) <= F(1, 1 << n)
    par = params(2, 2, 480)
    assert par.t > 2*par.a
    x = bits(rng.getrandbits(par.a), par.a)
    raw = generate(x, par)
    u = reduce_bits(raw, par, 3)
    assert raw == generate(x, par) and len(u) == par.N and set(u) == {0, 1, 2}
    return dict(seed_bits=par.a, step_gain=par.gain, raw_bits=len(raw),
                symbols=len(u), nonzero_hash_differences=15, reduction_laws=96)


def uniform_vector(rng, size, q):
    return tuple(rng.randrange(q) for _ in range(size))


def encrypt(rng, secret, message, par):
    # secret includes a final unit coordinate.
    a = uniform_vector(rng, par.n, par.q)
    e = error(par.n, rng.getrandbits(4 * par.n))
    return a + ((message + e - dot(a, secret[:-1])) % par.q,)


# A gate is (left, right) in the previous layer. None at right means copy.
# Constants are the two final wires at depth zero.
class Circuit:
    def __init__(self, a):
        self.layers = [[]]
        self.forward = {}
        self.zero, self.one = (0, a), (0, a+1)

    def emit(self, level, x, y):
        if level == len(self.layers):
            self.layers.append([])
        gate = (level, len(self.layers[level]))
        self.layers[level].append((x, y))
        return gate

    def pad(self, x, depth):
        while x[0] < depth:
            if x not in self.forward:
                self.forward[x] = self.emit(x[0]+1, x[1], None)
            x = self.forward[x]
        return x

    def nand(self, x, y):
        d = max(x[0], y[0])
        return self.emit(d+1, self.pad(x, d)[1], self.pad(y, d)[1])

    def inv(self, x):
        return self.nand(x, x)

    def either(self, x, y):
        return self.nand(self.inv(x), self.inv(y))

    def xor(self, x, y):
        z = self.nand(x, y)
        return self.nand(self.nand(x, z), self.nand(y, z))

    def tree(self, xs, op):
        if not xs:
            return self.zero
        while len(xs) > 1:
            xs = [op(x, y) for x, y in zip(xs[::2], xs[1::2])] + xs[len(xs)//2*2:]
        return xs[0]

    def noise(self, z, p):
        # Literal interval decoder specialized to n=2 (8 input bits).
        tests = [self.one]
        for t in cdf(p.n)[:-1]:
            ge = self.one
            for x, bit in zip(z, bits(t, len(z))):
                ge = self.inv(self.nand(x, ge)) if bit else self.either(x, ge)
            tests.append(ge)
        tests.append(self.zero)
        active = [self.inv(self.nand(lo, self.inv(hi))) for lo, hi in zip(tests, tests[1:])]
        selected = {}
        ans = []
        for j in range(p.k):
            pattern = tuple(i for i in range(len(active)) if ((i-p.n**2) >> j) & 1)
            if pattern not in selected:
                selected[pattern] = self.tree([active[i] for i in pattern], self.either)
            ans.append(selected[pattern])
        return ans

    def full_add(self, x, y, z):
        t = self.nand(x, y)
        a = self.nand(self.nand(x, t), self.nand(y, t))
        b = self.nand(a, z)
        return (self.nand(self.nand(a, b), self.nand(z, b)), self.nand(t, b))

    def add_rows(self, rows):
        # Carry-save layers followed by one ripple addition, all modulo 2^k.
        while len(rows) > 2:
            out = []
            for i in range(0, len(rows)-2, 3):
                pairs = [self.full_add(*abc) for abc in zip(*rows[i:i+3])]
                out.extend([[x for x, y in pairs], [self.zero]+[y for x, y in pairs[:-1]]])
            rows = out + rows[len(rows)//3*3:]
        carry = self.zero
        result = []
        for x, y in zip(*rows):
            z, carry = self.full_add(x, y, carry)
            result.append(z)
        return result


def stretch_circuit(p):
    assert p.n == 2 and p.a < p.t <= p.a+p.gain
    n, k = p.n, p.k
    c = Circuit(p.a)
    data = [(0, i) for i in range(p.a)]
    pos = 2*n*n*k
    s, z, h = data[pos:pos+n*k], data[pos+n*k:pos+n*k+p.R], data[pos+n*k+p.R:]
    outputs = data[:pos]
    # Each complemented partial row equals -product_row - 2**j.
    # The correction is n*sum(2**j) == -n (mod q).
    correction = [c.one if bit else c.zero for bit in bits(p.q-n, k)]
    for i in range(2*n):
        rows = [c.noise(z[i*4*n:(i+1)*4*n], p), correction]
        for v in range(n):
            start = (i*n+v)*k
            for j in range(k):
                rows.append([c.zero]*j + [c.nand(x, s[v*k+j]) for x in data[start:start+k-j]])
        outputs.extend(c.add_rows(rows))
    outputs.extend(h)
    for i in range(p.f):
        terms = [c.inv(c.nand(x, h[i-j+p.R-1])) for j, x in enumerate(z)]
        outputs.append(c.tree(terms, c.xor))
    assert len(outputs) == p.a + p.gain
    depth = len(c.layers)-1
    assert depth <= 64*k*k
    # Keep the complete stretch for auditing. Only a prefix is used by each ring.
    ids = [c.pad(w, depth)[1] for w in outputs]
    c.layers.append([(i, None) for i in ids])
    c.layers.append([(i, None) for i in range(len(ids))])
    return c.layers[1:]


def plain_layer(old, layer):
    return tuple(old[x] if y is None else 1-old[x]*old[y] for x, y in layer)


def subset_tables(rows, p):
    # Pack coordinates far enough apart that subset sums never carry across.
    gap = p.k + len(rows).bit_length()
    assert len(rows)*(p.q-1) < (1 << gap)
    packed = [sum(t << (gap*j) for j, t in enumerate(row)) for row in rows]
    tables = []
    for start in range(0, len(rows), 8):
        lut = [0]
        for z in packed[start:start+8]:
            lut += [v+z for v in lut]
        tables.append(lut)
    return tables, gap


def subset_sum(key, vec, p):
    tables, gap = key
    w = sum(map(getitem, tables, vec.to_bytes(len(tables), 'little')))
    assert p.n == 2
    m = p.q-1
    return w & m, (w >> gap) & m, (w >> (2*gap)) & m


def controls(rng, old, new, p, dense):
    """Two encodings of actual public control columns on specified coins.

    Early test layers use zero errors and masks in {0,q/2}^2, compressed
    by bit planes. The final copy and export use full-range sampled rows.
    The evaluator receives columns and never reads the old secret.
    """
    q, k = p.q, p.k
    audit = tuple(b for z in old[:-1] for b in bits(z, k))
    result = []
    lows = [[tuple(bit << (j*k+h) for h in range(k-1)) for j in range(3)]
            for bit in (0, 1)]
    for position, beta in enumerate(audit):
        if dense:
            cols = []
            for j in range(p.D):
                i, h = divmod(j, k)
                col = list(encrypt(rng, new, 0, p))
                col[i] = (col[i]+(beta << h)) % q
                assert dist(dot(col, new)-(beta << h)*new[i], q) <= p.n**2
                cols.append(tuple(col))
            result.append(subset_tables(cols, p))
        else:
            # Generate the entire D-bit row of high bits in one call.
            x, y = rng.getrandbits(p.D), rng.getrandbits(p.D)
            # The two possible half-turn shifts preserve mask variation
            # along copy paths, so the final dense layers see nontrivial inputs.
            if position in (0, k):
                x = (1 << (3*k-2)) if position == 0 else 0
                y = (1 << (3*k-2)) if position == k else 0
            z = (x if new[0] & 1 else 0) ^ (y if new[1] & 1 else 0)
            # Store each actual matrix row in bit planes: the diagonal
            # gadget affects the top plane too, by addition mod 2.
            packed = []
            for j, top in enumerate((x, y, z)):
                low = lows[beta][j]
                packed.append(low + (top ^ (beta << (j*k+k-1)),))
            result.append(tuple(packed))
    return result, audit


def sparse_sum(key, vec, p):
    # Only the two most significant planes of each coordinate of a difference
    # can be nonzero on the structured tapes. Read just the selected columns.
    ans = []
    for row in key:
        v, acc = vec, 0
        while v:
            j = (v & -v).bit_length()-1
            h = j % p.k
            assert h >= p.k-2
            if h != p.k-1:
                acc += ((row[h] >> j) & 1) << h
            acc += ((row[-1] >> j) & 1) << (p.k-1)
            v &= v-1
        ans.append(acc % p.q)
    return tuple(ans)


def refresh(column, mode, keys, p, dense, stats, audit):
    """Evaluate a public table. The audit callback checks, never selects, entries."""
    q, k = p.q, p.k
    Q = 8*(p.nu+1)
    values = [(a << j) % q for a in column[:-1] for j in range(k)] + [column[-1]]
    shifts = [((2*Q*v+q)//(2*q)) % Q for v in values]
    # In the structured layers each rotation is a whole number of eighths
    # of a turn. The initial table is constant on each eighth. Pointwise
    # updates preserve this partition, so one representative suffices.
    stride = 1 if dense else Q//8
    assert all(shift % stride == 0 for shift in shifts)
    shifts = [shift//stride for shift in shifts]
    initial = []
    for r in range(0, Q, stride):
        j = ((8*r+Q)//(2*Q)) % 4
        on = (j < 2) if mode == "nand" else (j in (1, 2))
        initial.append((p.L if mode == "export" else q//4) if on else 0)
    row = [(0, 0, z) for z in initial]
    stats["table_evaluations"] += 1
    m = q-1
    for index, (shift, key) in enumerate(zip(shifts, keys)):
        if not shift:
            # Y-X is zero for the entire table, independently of the control.
            stats["zero_rotations_skipped"] += 1
            continue
        nxt, cache = [], {}
        for x, y in zip(row, row[shift:]+row[:shift]):
            pair = x, y
            z = cache.get(pair)
            if z is None:
                vec = ((y[0]-x[0]) & m) | (((y[1]-x[1]) & m) << k) | (((y[2]-x[2]) & m) << (2*k))
                a, b, c = subset_sum(key, vec, p) if dense else sparse_sum(key, vec, p)
                z = ((x[0]+a) & m, (x[1]+b) & m, (x[2]+c) & m)
                cache[pair] = z
            nxt.append(z)
        row = nxt
        audit(index, shift, row, initial)
        stats["dense_entries" if dense else "structured_entries"] += Q
        stats["audited_representatives"] += len(row)
    return row[shifts[-1]]


def audited_gate(col, mode, key, new, p, dense, stats):
    matrices, old_bits = key
    offset = 0

    def check(index, shift, row, initial):
        nonlocal offset
        offset = (offset+old_bits[index]*shift) % len(row)
        bound = (index+1)*p.D*p.n**2 if dense else 0
        q = p.q
        for (x, y, z), target in zip(row, initial[offset:]+initial[:offset]):
            discrepancy = (x*new[0]+y*new[1]+z-target) & (q-1)
            assert discrepancy <= bound or discrepancy >= q-bound

    return refresh(col, mode, matrices, p, dense, stats, check)


def encrypted_stretch(rng, p):
    layers = stretch_circuit(p)
    x = bits(rng.getrandbits(p.a), p.a)
    truth = x+(0, 1)
    q = p.q
    old = uniform_vector(rng, p.n, q)+(1,)
    # A supported error tape for 0 exists. Use structured input masks to
    # make the number of distinct column pairs small in a full stretch.
    assert 0 in {error(p.n, i) for i in range(1 << (4*p.n))}
    wires = []
    for bit in x:
        a = tuple(rng.getrandbits(1)*(q//2) for _ in range(2))
        wires.append(a+((bit*(q//4)-dot(a, old[:-1])) % q,))
    wires.extend([(0, 0, 0), (0, 0, q//4)])
    assert all(dot(c, old) % q == b*(q//4) for c, b in zip(wires, truth))
    stats = Counter()
    for level, layer in enumerate(layers, 1):
        final = level == len(layers)
        dense = level >= len(layers)-1
        new = uniform_vector(rng, p.n, q)+(1,)
        key = controls(rng, old, new, p, dense)
        after, local = [], {}
        following = plain_layer(truth, layer)
        for (i, j), bit in zip(layer, following):
            mode = "export" if final else ("copy" if j is None else "nand")
            stats[mode] += 1
            if j is not None:
                stats["input_%d%d" % (truth[i], truth[j])] += 1
            col = wires[i] if j is None else plus(wires[i], wires[j], 1, q)
            if (mode, col) not in local:
                local[mode, col] = audited_gate(col, mode, key, new, p, dense, stats)
            out = local[mode, col]
            assert dist(dot(out, new)-bit*(p.L if final else q//4), q) <= p.E
            after.append(out)
        truth, wires, old = following, after, new
    assert truth == stretch(x, p) and len(truth) > len(x)
    assert all(stats["input_%d%d" % a] for a in itertools.product((0, 1), repeat=2))
    cols, S = tuple(y+(1,) for y in wires), old+(0,)
    errors = [dist(dot(y, S)-u*p.L, q) for y, u in zip(cols, truth)]
    assert 0 < max(errors) <= p.E
    stats.update(depth=len(layers), max_export_error=max(errors), input_bits=p.a,
                 output_bits=len(truth), distinct_exports=len(set(cols)))
    return x, cols, S, dict(stats)


def check_dense_gates(rng, p):
    # Stress the general case independently of the full stretch's special tapes.
    old, new = [uniform_vector(rng, p.n, p.q)+(1,) for _ in range(2)]
    key = controls(rng, old, new, p, True)
    stats = Counter()
    for x, y in itertools.product((0, 1), repeat=2):
        a = encrypt(rng, old, x*(p.q//4), p)
        b = encrypt(rng, old, y*(p.q//4), p)
        col = plus(a, b, 1, p.q)
        out = audited_gate(col, "nand", key, new, p, True, stats)
        assert dist(dot(out, new)-(1-x*y)*(p.q//4), p.q) <= p.E
    return dict(stats)


def transfer(rng, strings, choice, p):
    """A single pair of matrices for both D'-bit strings, fresh coins per bit."""
    q = p.q
    chooser = uniform_vector(rng, p.n, q)+(1,)
    sent, used = [], 0
    for j in (0, 1):
        if j == choice:
            matrix = [encrypt(rng, chooser, 0, p) for _ in range(p.mo)]
        else:
            matrix = [uniform_vector(rng, p.n+1, q) for _ in range(p.mo)]
        used += sum(len(row)*p.k for row in matrix)
        tables = subset_tables(matrix, p)
        messages = []
        for coord in strings[j]:
            for bit in bits(coord, p.k):
                coins = rng.getrandbits(p.mo)
                a, b, c = subset_sum(tables, coins, p)
                if not messages:
                    # Compare packing with a direct matrix-vector product.
                    picked = [row for i, row in enumerate(matrix) if (coins >> i) & 1]
                    assert (a, b, c) == tuple(sum(row[h] for row in picked) % q for h in range(3))
                messages.append((a, b, (c+bit*(q//2)) % q))
        assert len(messages) == p.Dp
        used += sum(len(row)*p.k for row in messages)
        sent.append(messages)
    decoded = [rnd(dot(chooser, ct), q, 2) for ct in sent[choice]]
    result = tuple(value(decoded[t:t+p.k]) for t in range(0, len(decoded), p.k))
    assert result == strings[choice]
    assert used == 2*(p.mo+p.Dp)*p.D
    return result, used


def draw_scalar(p, P, candidates):
    for _ in range(p.n):
        x = next(candidates)
        assert 0 <= x < 1 << p.b
        if x < P:
            return x, False
    return 0, True


def check_scalar_caps():
    cases = 0
    for n in (2, 3):
        for P in range(2, 10):
            p = params(n, (P-1).bit_length(), 1)
            space = 1 << p.b
            runs = Counter(draw_scalar(p, P, iter(tape))
                           for tape in itertools.product(range(space), repeat=n))
            assert runs[0, True] == (space-P)**n
            total = space**n
            assert sum(runs.values()) == total
            assert len({runs[x, False] for x in range(P)}) == 1
            law = Counter()
            for (v, _), count in runs.items():
                law[v] += count
            tv = sum(abs(F(law[v], total)-F(1, P)) for v in range(P))/2
            fail = F(runs[0, True], total)
            assert tv == fail*F(P-1, P) and fail <= F(1, 1 << n)
            cases += 1
    return cases


def check_transfer_hash():
    # Tiny unchosen branch over Z/4. Enumerate a *shared* matrix and
    # independent encryption tapes for two bits, including the message shifts.
    q, m = 4, 4
    inputs = list(itertools.product(range(2), repeat=m))
    pairs = list(itertools.combinations(range(len(inputs)), 2))
    equalities = [0]*len(pairs)
    one_l1 = two_l1 = 0
    size = len(inputs)
    for matrix in itertools.product(range(q), repeat=m):
        values = [dot(matrix, r) % q for r in inputs]
        for j, (u, v) in enumerate(pairs):
            equalities[j] += values[u] == values[v]
        hist = Counter(values)
        conditional = Counter((a, (b+q//2) % q) for a in values for b in values)
        one_l1 += sum(abs(hist[a]*q-size) for a in range(q))
        two_l1 += sum(abs(conditional[a, b]*q*q-size**2)
                      for a, b in itertools.product(range(q), repeat=2))
    assert set(equalities) == {q**(m-1)}
    tv1 = F(one_l1, 2*q**m*q*size)
    tv2 = F(two_l1, 2*q**m*q*q*size**2)
    assert 4*tv1**2 <= F(q, size) and tv1 <= tv2 <= 2*tv1
    return dict(matrices=q**m, input_pairs=len(pairs), one_bit_TV=str(tv1),
                same_matrix_two_bit_TV=str(tv2))


def guarded(t, cols, p):
    return all(guard(dot(t, y), p.B, p.L, p.E) for y in cols)


def draw_mask(p, cols, candidates):
    for _ in range(p.n):
        t = next(candidates)
        if guarded(t, cols, p):
            return t, False
    fallback = (0,)*(p.n+1)+(p.L,)
    assert guarded(fallback, cols, p)
    return fallback, True


def expand(masks, cols, pad, p, P):
    # Evaluate one side alone. Factor the binary weights to save additions.
    width = p.n+p.b
    ans = []
    for j in range(p.N):
        block = cols[j*width:(j+1)*width]
        x = pad[j]
        for (_, r), t in masks.items():
            z = sum(bucket(dot(t, col), p.B, p.L) << l for l, col in enumerate(block))
            x += z << r
        ans.append(x % P)
    return tuple(ans)


def costs(p, depth):
    desc = p.a*p.D + depth*p.nu*p.D**2
    keys = 2*desc + 3*p.a + 2*p.n*p.b*p.Dp + p.n*p.b
    setup = desc + p.a + p.n*p.b*(2*p.mo*p.D+2*p.Dp*p.D+p.Dp)
    return desc, keys, setup


def run_setup(rng, p, P, x, cols, S, depth, chosen):
    q = p.q
    raw = generate(x, p)
    u = reduce_bits(raw, p, P)
    sigma = bits(rng.getrandbits(p.a), p.a)
    pad = reduce_bits(generate(sigma, p), p, P)
    assert len(cols) == len(raw) == p.t
    assert all(col[-1] == 1 and dist(dot(col, S)-bit*p.L, q) <= p.E
               for col, bit in zip(cols, raw))
    desc, keys, communication = costs(p, depth)
    transcript = desc+p.a
    scalar_fallbacks = 0
    if chosen:
        delta = (1 << (p.b-2))+7
    else:
        delta, failed = draw_scalar(p, P, (rng.getrandbits(p.b) for _ in range(p.n)))
        scalar_fallbacks += failed
    shares = []
    for _ in range(p.n-1):
        if chosen:
            tape = itertools.repeat(P-1)
        elif P != 1 << p.b:
            tape = itertools.repeat(P)  # force exactly n rejections
        else:
            tape = (rng.getrandbits(p.b) for _ in range(p.n))
        a, failed = draw_scalar(p, P, tape)
        scalar_fallbacks += failed
        shares.append(a)
    shares.append((delta-sum(shares)) % P)
    assert sum(shares) % P == delta
    if chosen:
        assert sum(shares) == P+delta
    elif P != 1 << p.b:
        assert scalar_fallbacks > 0
    sender, receiver = {}, {}
    fallback_count = 0
    choices = Counter()
    for i, share in enumerate(shares):
        for r, d in enumerate(bits(share, p.b)):
            force = (i == 0 and r == 0) or (not chosen and r % 17 == 0)
            tape = (itertools.repeat((0,)*(p.n+2)) if force else
                    (uniform_vector(rng, p.n+2, q) for _ in range(p.n)))
            t, failed = draw_mask(p, cols, tape)
            assert not force or failed
            fallback_count += failed
            receiver[i, r] = t
            R = uniform_vector(rng, p.n+2, q)
            pair = R, plus(R, S, 1, q)
            Z, used = transfer(rng, pair, d, p)
            J = plus(t, Z, -1, q)
            transcript += used+len(J)*p.k
            a = plus(J, R, 1, q)
            assert a == plus(t, S, -d, q)
            sender[i, r] = a
            choices[d] += 1
            for y, bit in zip(cols, raw):
                diff = bucket(dot(t, y), p.B, p.L)-bucket(dot(a, y), p.B, p.L)
                assert diff == d*bit
    assert transcript == communication and len(sender) == p.n*p.b
    assert choices[0] and choices[1] and fallback_count
    w = expand(sender, cols, pad, p, P)
    v = expand(receiver, cols, pad, p, P)
    assert all((wi+delta*ui) % P == vi for wi, ui, vi in zip(w, u, v))
    return dict(delta=delta, additive_wrap=sum(shares) >= P, mask_fallbacks=fallback_count,
                scalar_fallbacks=scalar_fallbacks, OT_choices=[choices[0], choices[1]],
                relations=len(w), bit_identities=p.n*p.b*p.t, key_bits=keys, setup_bits=transcript,
                first_coordinate=dict(u=u[0], w=w[0], v=v[0]))


def end_to_end():
    moduli = [((1 << 127)-1, 6), (1 << 128, 6), (10**30, 8)]
    first = params(2, 127, 6)
    x, exports, S, stats = encrypted_stretch(random.Random(7), first)
    reports = []
    for P, N in moduli:
        p = params(2, (P-1).bit_length(), N)
        # The three prefix lengths use the very same full stretch circuit.
        assert p._replace(b=first.b, N=first.N, t=first.t) == first
        assert p.a < p.t <= p.a+p.gain
        runs = {}
        for chosen in (True, False):
            rng = random.Random(P+int(chosen))
            runs["chosen" if chosen else "random_tape"] = run_setup(
                rng, p, P, x, exports[:p.t], S, stats["depth"], chosen)
        reports.append(dict(P=P, N=N, b=p.b, raw_bits=p.t, runs=runs))
    return dict(circuit=stats, n=first.n, k=first.k, B=first.B, L=first.L, E=first.E,
                examples=reports, extra_dense_NAND=check_dense_gates(random.Random(19), first))


def extremal_checks(rng):
    cases = []
    for P in (2, 3, 4, 6, 257, (1 << 127)-1, 1 << 128, 10**30):
        p = params(3, (P-1).bit_length(), 2)
        q = p.q
        S = uniform_vector(rng, p.n, q)+(1, 0)
        raw = tuple((i//2) % 2 for i in range(p.t))
        cols = []
        for i, bit in enumerate(raw):
            head = uniform_vector(rng, p.n, q)
            e = p.E if i % 2 else -p.E
            cols.append(head+((bit*p.L+e-dot(head, S[:-2])) % q, 1))
        pad = uniform_vector(rng, p.N, P)
        u = reduce_bits(raw, p, P)
        ts = {}
        for i, r in itertools.product(range(p.n), range(p.b)):
            # First and last admissible buckets, just inside each guard.
            z = (p.L, p.L//2+p.E+1, q-p.L//2-p.E-1)[i]
            ts[i, r] = (0,)*(p.n+1)+(z,)
            assert guarded(ts[i, r], cols, p)
        v = expand(ts, cols, pad, p, P)
        deltas = range(P) if P <= 257 else (0, 1, P//2, P-1)
        for delta in deltas:
            ds = [P-1, P-1, (delta+2) % P]
            aa = {(i, r): plus(t, S, -((ds[i] >> r) & 1), q) for (i, r), t in ts.items()}
            w = expand(aa, cols, pad, p, P)
            assert all((vj-wj-delta*uj) % P == 0 for vj, wj, uj in zip(v, w, u))
        cases.append([P, len(deltas)])
    return cases


def scaled_costs(p):
    if p.t <= p.a:
        steps = 0
    elif p.t <= p.a+p.gain:
        steps = 1
    else:
        height = (ceil_div(p.t, p.a)-1).bit_length()
        steps = height*ceil_div(p.a, p.gain)
    depth_cap = 2 + 64*p.k*p.k*steps
    _, K, C = costs(p, depth_cap)
    return depth_cap, K, C


def log_ceiling(x, y):
    # Smallest integer j with x/y <= 2**j.
    j = x.bit_length()-y.bit_length()
    if x << max(-j, 0) > y << max(j, 0):
        j += 1
    assert x << max(-j, 0) <= y << max(j, 0)
    assert x << max(1-j, 0) > y << max(j-1, 0)
    return j


def check_scaling():
    table = []
    for exponent in (1, 3, 7, 10, 16, 32, 48, 64, 80, 96, 128):
        n = 1 << exponent
        M = n**5
        for b in (1, n, n**3):
            for size in (1, M, n*M):
                p = params(n, b, size)
                assert p.k <= 32*(n*(b+1)*(size+1)).bit_length()
                assert p.a <= 12*n*n*p.k and p.mo <= 2*p.D and p.Dp <= 2*p.D
                depth, K, C = scaled_costs(p)
                desc = p.a*p.D + depth*p.nu*p.D**2
                assert 0 < K-2*desc-3*p.a <= 5*n*n*b*p.k
                assert 0 < C-desc-p.a <= 16*n**3*b*p.k**2
                if size == M and b == n:
                    table.append(dict(log2_n=exponent, k=p.k, log2_B=p.B.bit_length()-1,
                                      depth_cap=depth, key_cap=K, setup_cap=C,
                                      ceil_log2_key_over_N=log_ceiling(K, M),
                                      ceil_log2_setup_over_N=log_ceiling(C, M),
                                      ceil_log2_key_over_Nb=log_ceiling(K, M*b),
                                      ceil_log2_setup_over_Nb=log_ceiling(C, M*b)))
                if exponent >= 96 and size == M:
                    assert K < M*b and C < M*b
                    if b == n:
                        assert K < M and C < M
            for N in (M, M+1, 3*M-1, n*M+1):
                blocks = ceil_div(N, M)
                assert blocks*M < 2*N and (blocks-1)*M < N <= blocks*M
    return table


def verify_vole():
    return {
        "rounding": check_carries(),
        "vector_bound": check_vector_bound(),
        "guard": check_geometry(),
        "sender_distributions": check_mask_laws(),
        "plain_generator": check_generator(random.Random(5)),
        "scalar_cap_laws": check_scalar_caps(),
        "transfer_hash": check_transfer_hash(),
        "extreme_phase_P_and_delta_counts": extremal_checks(random.Random(93)),
        "scaling_P_2n_N_n5": check_scaling(),
        "end_to_end": end_to_end(),
    }


# Random OLE and triples use a different error budget and stretch.
# List-based bit words support signed inputs and in-place circuit assembly.


def clog(x):
    return (x - 1).bit_length()


def list_bits(x, length):
    return [(x >> j) & 1 for j in range(length)]


def pack(v, k=1):
    value = 0
    for x in reversed(v):
        assert 0 <= x < 1 << k
        value = (value << k) + x
    return value


def add(x, y, q):
    assert len(x) == len(y)
    return tuple((a + b) % q for a, b in zip(x, y))


def sub(x, y, q):
    assert len(x) == len(y)
    return tuple((a - b) % q for a, b in zip(x, y))


def centered(z, q):
    return (z + q // 2) % q - q // 2


class OLEParams:
    def __init__(self, n, N, b):
        self.n, self.N, self.b = n, N, b
        self.t, self.r = b + n, 1 + clog(n) ** 2
        self.M = N * self.t ** 2
        self.w = clog(256 * self.M)
        self.B = 1 << self.w
        self.c = clog(2 * n * n + 1)
        k = max(4 * self.c + 8, self.w + 4)
        while True:
            self.D, self.nu = (n + 1) * k, n * k
            self.mo = self.D + 2 * n
            self.E = 4 * self.nu * self.D * n * n
            self.q = 1 << k
            if self.q > max(32 * self.E, 128 * self.M * self.B * (4 * self.E + 1),
                            8 * self.mo * n * n):
                break
            k += 1
        self.k, self.L = k, self.q // self.B
        self.m = 2 * n
        self.R = 4 * n * self.m
        self.f = self.R - self.m * self.c - 4 * n
        self.a = (self.m * n + n) * k + 2 * self.R + self.f - 1
        self.g = n * (k - 2 * self.c - 4)
        assert self.f > 0 and 2 * self.g >= n * k
        T = N * self.t
        self.height = clog(ceil_div(T, self.a))
        self.it = ceil_div(self.a, self.g)
        J = 0 if T <= self.a else (1 if T <= self.a + self.g else self.height * self.it)
        self.depth_bound = 1 + 64 * k * k * J
        assert F(2 * self.M, self.B) + F(self.M * (4 * self.E + 1), self.L) < F(1, 64)

    def cost(self, depth):
        n, k, r, D, nu, a = self.n, self.k, self.r, self.D, self.nu, self.a
        H, Dp = D * k, (n + 2) * k
        desc = (r + 1) * (a * D + depth * nu * D ** 2) + 2 * r * nu * D ** 2
        comm = desc + a + 2 * r * nu * (2 * self.mo * D + 2 * H * D) + r * Dp
        keys = (2 * desc + (r + 3) * a + 3 * r * Dp + (r + 1) * (depth + 1) * nu
                + 2 * r * nu + 4 * r * nu * D * self.c)
        return keys, comm


def sample_err(p, rng):
    return error(p.n, rng.getrandbits(4 * p.n))


def step(p, seed):
    # Direct arithmetic specification, independent of the NAND implementation.
    assert len(seed) == p.a
    n, k, m = p.n, p.k, p.m
    stop = (m + 1) * n * k
    words = [pack(seed[i:i+k]) for i in range(0, stop, k)]
    s, z, h = words[-n:], seed[stop:stop+p.R], seed[stop+p.R:]
    out = seed[:m*n*k]
    for i in range(m):
        noise = error(n, pack(z[i*4*n:(i+1)*4*n]))
        out += list_bits((noise - dot(words[i*n:(i+1)*n], s)) % p.q, k)
    out += h
    out += [sum(z[j] * h[p.R-1+i-j] for j in range(p.R)) % 2 for i in range(p.f)]
    assert len(out) == p.a + p.g
    return out


def expand_bits(p, seed):
    T = p.N * p.t
    if T <= p.a:
        return seed[:T]
    if T <= p.a + p.g:
        return step(p, seed)[:T]
    level = [seed]
    for _ in range(p.height):
        new = []
        for state in level:
            saved = []
            for _ in range(p.it):
                row = step(p, state)
                saved.extend(row[p.a:])
                state = row[:p.a]
            new.extend((state, saved[:p.a]))
        level = new
    return [b for state in level for b in state][:T]


def residues(p, P, u):
    return tuple(pack(u[j*p.t:(j+1)*p.t]) % P for j in range(p.N))


def fresh(p, s, a, e, z=0):
    return tuple(a) + ((z + e - dot(a, s)) % p.q,)


def phase(p, s, x):
    return (dot(s, x[:-1]) + x[-1]) % p.q


def gadget(p, j):
    return tuple((1 << (j % p.k)) if i == j // p.k else 0 for i in range(p.n + 1))


def select(p, x, y, matrix):
    # matrix(j) returns an actual public gadget column. No control-bit input.
    h = pack(sub(y, x, p.q), p.k)
    z = list(x)
    while h:
        index = (h & -h).bit_length() - 1
        h &= h - 1
        for j, a in enumerate(matrix(index)):
            z[j] += a
    return tuple(a % p.q for a in z)


def ole_refresh(p, old, count, matrices, gate):
    # old is the concatenation of all top coordinates, then one combined bottom.
    # count is the number of secret bits, not the number of active rotations.
    q = p.q
    Q = 8 * (count + 1)
    assert (len(old) - 1) * p.k == count

    def shift(z):
        return ((2 * Q * (z % q) + q) // (2 * q)) % Q

    # Only a multiple of Q/2 can occur on the structured, half-circle tapes.
    active = []
    stride = Q
    for i, a in enumerate(old[:-1]):
        j = 0
        while a:
            ell = shift(a)
            if ell:
                active.append((i * p.k + j, ell))
                stride = gcd(stride, ell)
            a = (a << 1) % q
            j += 1
    base = shift(old[-1])
    size = Q // stride
    table = []
    for i in range(size):
        j = ((8 * ((base + i * stride) % Q) + Q) // (2 * Q)) % 4
        flag = {'nand': j in (0, 1), 'copy': j in (1, 2), 'and': j == 2}[gate]
        table.append((0,) * p.n + (int(flag) * (p.L if gate == 'and' else q // 4),))
    for t, rotation in active:
        m = matrices(t)
        d = rotation // stride
        # Memoizing equal public pairs is useful for dense-orbit test tapes.
        memo = {}
        new = []
        for i, x in enumerate(table):
            pair = (x, table[(i + d) % size])
            if pair not in memo:
                memo[pair] = select(p, *pair, m)
            new.append(memo[pair])
        table = new
    return table[0]


class Personal:
    """One full encrypted step on a supported structured tape, using real gates."""
    def __init__(self, p, rng):
        self.p = p
        self.rng = rng
        self.secrets = [tuple(rng.randrange(p.q) for _ in range(p.n))]
        self.layers = []
        self.cache = {}
        self.up = {}
        self.cnt = Counter()
        self.nands = {}

    def enc(self, b):
        p = self.p
        top = tuple(self.rng.randrange(2) * (p.q // 2) for _ in range(p.n))
        return (0, fresh(p, self.secrets[0], top, 0, b * (p.q // 4)))

    def controls(self, level):
        p = self.p
        if level == len(self.layers):
            old = self.secrets[level]
            s = tuple(self.rng.randrange(p.q) for _ in range(p.n))
            self.secrets.append(s)
            # Higher shifts are identically zero, so their unused zero rows
            # can have all-zero top masks. All personal errors are zero here.
            rows = [tuple((int(i == j) << (p.D - 2)) for j in range(p.n)) for i in range(p.n)]

            @lru_cache(None)
            def public(t):
                i, h = divmod(t, p.k)
                assert h == 0
                ctrl = old[i] & 1

                @lru_cache(None)
                def col(j):
                    a = tuple(((word >> j) & 1) * (p.q // 2) for word in rows[i])
                    x = fresh(p, s, a, 0)
                    return add(x, gadget(p, j), p.q) if ctrl else x
                return col
            self.layers.append(public)
        return self.layers[level]

    def transition(self, lev, old, kind):
        key = (lev, old, kind)
        if key not in self.cache:
            p = self.p
            result = ole_refresh(p, old, p.nu, self.controls(lev), kind)
            # The two secret lookups here are independent assertions.
            a = phase(p, self.secrets[lev], old)
            assert a % (p.q // 4) == 0
            u = a // (p.q // 4)
            assert u <= (2 if kind == 'nand' else 1)
            target = int(u < 2) if kind == 'nand' else u
            assert phase(p, self.secrets[lev + 1], result) == target * (p.q // 4)
            assert all(x in (0, p.q // 2) for x in result[:-1])
            self.cache[key] = (lev + 1, result)
        return self.cache[key]

    def pad(self, v, level):
        if v[0] == level:
            return v
        key = (v, level)
        if key in self.up:
            return self.up[key]
        while v[0] < level:
            v = self.transition(*v, 'copy')
        self.up[key] = v
        return v

    def nand(self, x, y):
        self.cnt['nand'] += 1
        key = (x, y)
        if key not in self.nands:
            level = max(x[0], y[0])
            X, Y = self.pad(x, level)[1], self.pad(y, level)[1]
            self.nands[key] = self.transition(level, add(X, Y, self.p.q), 'nand')
        return self.nands[key]

    def encrypted_step(self, seed):
        p, nand = self.p, self.nand
        n, m, k = p.n, p.m, p.k
        w = [self.enc(x) for x in seed]
        if p.N * p.t <= p.a:
            cols = [self.pad(x, 1)[1] for x in w]
            s = self.secrets[1]
            assert [phase(p, s, v) for v in cols] == [b * (p.q // 4) for b in seed]
            return 1, s, cols, 0, len(self.cache)
        assert p.N * p.t <= p.a + p.g
        zero = (0, (0,) * (n + 1))
        one = (0, (0,) * n + (p.q // 4,))
        stop = (m + 1) * n * k
        words = [w[i:i+k] for i in range(0, stop, k)]
        secret, z, h = words[-n:], w[stop:stop+p.R], w[stop+p.R:]

        def inv(x):
            return nand(x, x)

        def both(x, y):
            return inv(nand(x, y))

        def either(x, y):
            return nand(inv(x), inv(y))

        def xor(x, y):
            t = nand(x, y)
            return nand(nand(t, x), nand(t, y))

        def fold(op, xs):
            if not xs:
                return zero
            while len(xs) > 1:
                xs = [op(a, b) for a, b in zip(xs[::2], xs[1::2])] + (xs[-1:] if len(xs) % 2 else [])
            return xs[0]

        def sample(zs):
            previous = zero
            flags = []
            for end in cdf(n):
                lo = zero
                if end == 1 << len(zs):
                    lo = one
                else:
                    for a, b in zip(zs, list_bits(end, len(zs))):
                        lo = either(inv(a), lo) if b else both(inv(a), lo)
                flags.append(both(lo, inv(previous)))
                previous = lo
            return [fold(either, [f for i, f in enumerate(flags) if ((i - n*n) >> j) & 1])
                    for j in range(k)]

        def fa(a, b, c):
            t = nand(a, b)
            d = nand(nand(a, t), nand(b, t))
            v = nand(d, c)
            return nand(nand(d, v), nand(c, v)), nand(t, v)

        def sum_words(rows):
            # Carry-save reduction, followed by one ripple addition.
            while len(rows) >= 3:
                end = len(rows) // 3 * 3
                nxt = rows[end:]
                for i in range(0, end, 3):
                    a, b = zip(*(fa(*v) for v in zip(*rows[i:i+3])))
                    nxt.extend([list(a), [zero] + list(b[:-1])])
                rows = nxt
            out, carry = [], zero
            for a, b in zip(*rows):
                bit, carry = fa(a, b, carry)
                out.append(bit)
            return out

        out = w[:m*n*k]
        for i in range(m):
            rows = [sample(z[4*n*i:4*n*(i+1)]), [one if b else zero for b in list_bits(-n, k)]]
            for r in range(n):
                for j, a in enumerate(secret[r]):
                    rows.append([zero] * j + [nand(a, b) for b in words[i*n+r][:k-j]])
            out += sum_words(rows)
        out += h
        for i in range(p.f):
            out.append(fold(xor, [both(a, h[p.R-1+i-j]) for j, a in enumerate(z)]))
        depth = max(v[0] for v in out) + 1
        cols = [self.pad(v, depth)[1] for v in out]
        s = self.secrets[-1]
        assert depth == len(self.layers) <= p.depth_bound
        assert [phase(p, s, v) for v in cols] == [b * (p.q // 4) for b in step(p, seed)]
        return depth, s, cols, self.cnt['nand'], len(self.cache)


@lru_cache(None)
def stripes(H):
    # Four interleaved sets of bit positions in one string.
    return tuple(sum(1 << j for j in range(i, H, 4)) for i in range(4))


def ole_transfer(p, rng, choice, strings, cnt):
    """Both matrix messages and all bit ciphertexts, packed in bit planes."""
    n, q, D, H = p.n, p.q, p.D, p.k * p.D
    s = tuple(rng.randrange(q) for _ in range(n))
    tapes = stripes(H)
    allbits = (1 << H) - 1
    assert sum(tapes) == allbits
    result = None
    for branch, string in enumerate(strings):
        if branch == choice:
            M = [fresh(p, s, [rng.randrange(q) for _ in range(n)], sample_err(p, rng))
                 for _ in range(p.mo)]
        else:
            M = [tuple(rng.randrange(q) for _ in range(n + 1)) for _ in range(p.mo)]
        cnt['matrix_bits'] += len(M) * D
        planes = [0] * D
        # A particular tape repeats its selectors at positions 4 apart.
        for group in tapes:
            r = rng.getrandbits(p.mo)
            v = pack([sum(x for i, x in enumerate(col) if (r >> i) & 1) % q
                      for col in zip(*M)], p.k)
            for j in range(D):
                if (v >> j) & 1:
                    planes[j] |= group
        planes[-1] ^= pack(string, p.k)
        cnt['response_bits'] += len(planes) * H
        if branch != choice:
            continue
        # Lower D-1 planes are constant within a stripe. Split by the
        # transmitted high plane and decrypt each distinct received column.
        decoded = 0
        for group in tapes:
            loc = (group & -group).bit_length() - 1
            lower = pack([(word >> loc) & 1 for word in planes[:-1]])
            for high, positions in enumerate((group & ~planes[-1], group & planes[-1])):
                if positions:
                    ct = lower | (high << (D - 1))
                    y = tuple((ct >> (p.k * i)) % q for i in range(n + 1))
                    a = phase(p, s, y)
                    mu = ((a + q // 4) // (q // 2)) % 2
                    assert abs(centered(a - mu * (q // 2), q)) <= p.mo * n * n
                    if mu:
                        decoded |= positions
        result = [(decoded >> (p.k * j)) % q for j in range(D)]
        assert result == string
    cnt['transfers'] += 1
    cnt['choice_ones'] += choice
    return result


def joint_controls(p, rng, left, right, cnt):
    q, n, k = p.q, p.n, p.k
    shares = [tuple(rng.randrange(q) for _ in range(n)) for _ in range(2)]
    s = add(*shares, q)
    public = []
    for owner, old in enumerate((left, right)):
        for beta in list_bits(pack(old, k), p.nu):
            ctrl, other = shares[owner], shares[1-owner]
            tops, priv, e, ep, g = [], [], [], [], []
            payload = [[], []]
            for j in range(p.D):
                v = gadget(p, j)
                a = tuple(rng.randrange(q) for _ in range(n))
                w = add(a, v[:-1], q) if beta else a
                tops.append(w)
                priv.append(a)
                g.append(v)
                e.append(sample_err(p, rng))
                ep.append(sample_err(p, rng))
                for bit in (0, 1):
                    z = sub(w, v[:-1], q) if bit else w
                    payload[bit].append((ep[-1] - dot(z, other)) % q)
            recovered = ole_transfer(p, rng, beta, payload, cnt)
            matrix = []
            for j, (a, v, w) in enumerate(zip(priv, g, tops)):
                b = (recovered[j] - dot(a, ctrl) + e[j] + beta * v[-1]) % q
                col = w + (b,)
                # Exact dealer law, and the chooser simulator's reconstruction.
                ref = fresh(p, s, a, e[j] + ep[j])
                assert col == (add(ref, v, q) if beta else ref)
                assert (b + dot(a, ctrl) - e[j] - beta * v[-1]) % q == recovered[j]
                assert (sub(w, v[:-1], q) if beta else w) == a
                matrix.append(col)
            cnt['control_bits'] += len(matrix) * p.D
            public.append(matrix)
    return shares, public


def good(z, B, L, E, inner=False):
    return (abs(z % L - L // 2) > (2 if inner else 1) * E
            and 1 <= bucket(z, B, L) <= B - 1 - int(inner))


def ole_guard(p, mask, columns, inner=False):
    return all(good(dot(mask, y), p.B, p.L, p.E, inner) for y in columns)


def choose_mask(p, raw, cols):
    return raw if ole_guard(p, raw, cols) else (0,) * (p.n + 1) + (p.L,)


def public_product(p, left, right, mats):
    col = left[:-1] + right[:-1] + ((left[-1] + right[-1]) % p.q,)
    return ole_refresh(p, col, 2 * p.nu, lambda t: mats[t].__getitem__, 'and') + (1,)


def labels(p, M, table):
    return {pair: bucket(dot(M, y), p.B, p.L) for pair, y in table.items()}


def evaluate(p, P, lab, left, right):
    # Horner evaluation, separately on one party's own label table.
    out = []
    for j in range(p.N):
        block = slice(j*p.t, (j+1)*p.t)
        value = 0
        for x in reversed(left[block]):
            row = 0
            for y in reversed(right[block]):
                row = 2 * row + lab[x, y]
            value = 2 * value + row
        out.append(value % P)
    return tuple(out)


def fixture(p, rng):
    cnt = Counter()
    seeds = [list_bits(rng.getrandbits(p.a), p.a) for _ in range(p.r + 1)]
    padseed = list_bits(rng.getrandbits(p.a), p.a)
    personal = []
    for seed in seeds:
        depth, s, cols, ng, nc = Personal(p, rng).encrypted_step(seed)
        cnt['nand'] += ng
        cnt['distinct_transitions'] += nc
        cnt['personal_bits'] += len(seed) * p.D + depth * p.nu * p.D ** 2
        if personal:
            assert depth == personal[0][0]
        personal.append((depth, s, cols))
    _, sl, left = personal[0]
    lanes = []
    for i, (_, sr, right) in enumerate(personal[1:]):
        (s0, s1), mats = joint_controls(p, rng, sl, sr, cnt)
        S = add(s0 + (0, 0), s1 + (1, 0), p.q)
        # Evaluate every distinct pair, both locally. The second traversal
        # uses a fresh table, in the reverse order.
        pairs = list(itertools.product(sorted(set(left)), sorted(set(right))))
        table = {pair: public_product(p, *pair, mats) for pair in pairs}
        assert table == {pair: public_product(p, *pair, mats) for pair in reversed(pairs)}
        check = {}
        for (x, y), c in table.items():
            u = phase(p, sl, x) // (p.q // 4)
            v = phase(p, sr, y) // (p.q // 4)
            diff = centered(dot(S, c) - u * v * p.L, p.q)
            assert abs(diff) <= p.E
            cnt['peak_error'] = max(cnt['peak_error'], abs(diff))
            check[x, y] = u * v
        assert len(set(table.values())) > 2
        cnt['evaluated_pairs'] += len(pairs)
        cnt['distinct_columns_by_lane'] += len(set(table.values()))
        lanes.append((right, s0, s1, table, check))
    assert 0 < cnt['choice_ones'] < cnt['transfers'] == 2 * p.r * p.nu
    assert cnt['matrix_bits'] == cnt['transfers'] * 2 * p.mo * p.D
    assert cnt['response_bits'] == cnt['transfers'] * 2 * p.D ** 2 * p.k
    return seeds, padseed, left, lanes, cnt, depth


def run_ole(p, P, data, rng, mode):
    seeds, padseed, left, lanes, count, depth = data
    count = count.copy()
    inputs = [residues(p, P, expand_bits(p, s)) for s in seeds]
    x = inputs[0]
    y = tuple(sum(a) % P for a in zip(*inputs[1:]))
    pi = residues(p, P, expand_bits(p, padseed))
    z0, z1 = sub((0,) * p.N, pi, P), pi
    for i, (right, s0, s1, table, check) in enumerate(lanes):
        S = add(s0 + (0, 0), s1 + (1, 0), p.q)
        # The guard depends only on pairs occurring at a common coordinate.
        seen = set()
        for j in range(p.N):
            block = slice(j*p.t, (j+1)*p.t)
            seen.update(itertools.product(set(left[block]), set(right[block])))
        assert seen <= set(table)
        if p.N * p.t > p.a:
            assert seen == set(table)
        cols = {table[v] for v in seen}
        if mode == 'all fallback' or (mode == 'late' and i == 0):
            raw = (0,) * len(S)
        elif mode == 'boundary' and i == 0:
            raw = (0,) * (len(S) - 1) + (p.L,)
        else:
            raw = tuple(rng.randrange(p.q) for _ in S)
            assert ole_guard(p, sub(raw, S, p.q), cols, True)
        T = choose_mask(p, raw, cols)
        count['fallbacks'] += int(raw != T)
        assert ole_guard(p, T, cols)
        J = sub(T, s1 + (1, 0), p.q)
        A = sub(J, s0 + (0, 0), p.q)
        assert A == sub(T, S, p.q) and J == add(A, s0 + (0, 0), p.q)
        flag = ole_guard(p, sub(raw, S, p.q), cols, True)
        assert flag == (raw == T and ole_guard(p, A, cols, True))
        count['inner'] += int(flag)
        lt, la = labels(p, T, table), labels(p, A, table)
        for pair in seen:
            assert lt[pair] - la[pair] == check[pair]
        # Verify against independently expanded clear bits on every occurrence.
        xb = expand_bits(p, seeds[0])
        yb = expand_bits(p, seeds[i+1])
        for j in range(p.N):
            block = slice(j*p.t, (j+1)*p.t)
            for u, c in zip(xb[block], left[block]):
                for v, d in zip(yb[block], right[block]):
                    assert lt[c, d] - la[c, d] == u * v
        count['integer_bits'] += p.M
        z0 = sub(z0, evaluate(p, P, la, left, right), P)
        z1 = add(z1, evaluate(p, P, lt, left, right), P)
    assert add(z0, z1, P) == tuple(a * b % P for a, b in zip(x, y))
    cost = p.cost(depth)
    assert sum(count[k] for k in ('personal_bits', 'control_bits', 'matrix_bits', 'response_bits')) + p.a + p.r * (p.n + 2) * p.k == cost[1]
    keylengths = []
    for side, m in enumerate((1, p.r)):
        keylengths.append(count['personal_bits'] + count['control_bits'] + (m+1)*p.a
                          + m*(depth+1)*p.nu + p.r*p.nu + 2*p.r*p.nu*p.D*p.c
                          + (1+side)*p.r*(p.n+2)*p.k)
    assert sum(keylengths) == cost[0]
    return (x, z0), (y, z1), count


def triples(P, u, v):
    (a0, u0), (b1, u1), _ = u
    (b0, v0), (a1, v1), _ = v
    c0 = add(tuple(a*b % P for a, b in zip(a0, b0)), add(u0, v0, P), P)
    c1 = add(tuple(a*b % P for a, b in zip(a1, b1)), add(u1, v1, P), P)
    assert add(c0, c1, P) == tuple(a*b % P for a, b in zip(add(a0, a1, P), add(b0, b1, P)))


def guard_audit():
    counts = Counter()
    for B, L, E in itertools.product((4, 6, 8, 16), (8, 16, 32, 64), (0, 1, 2, 3)):
        if 4 * E >= L:
            continue
        q = B * L
        exact = 0
        for u in range(q):
            always = True
            for bit, e in itertools.product((0, 1), range(-E, E+1)):
                s = bit * L + e
                diff = bucket(u, B, L) - bucket((u-s) % q, B, L)
                always &= diff == bit
                if good(u, B, L, E):
                    assert diff == bit
                    counts['integer'] += 1
                if good(u, B, L, E, True):
                    assert good((u+s) % q, B, L, E)
                    counts['inner_shift'] += 1
            exact += always
        assert exact == (B - 1) * (L - 2 * E)
        assert sum(good(u, B, L, E) for u in range(q)) == (B-1) * (L-2*E-1)
        assert bucket(0, B, L) - bucket(-L, B, L) == 1-B
        counts['settings'] += 1
    # Two different public column families give different acceptance masses.
    B, L, E = 4, 8, 1
    q = B * L
    space = list(itertools.product(range(q), repeat=2))
    weights = []
    for ys, S in [([(0, 1), (0, 1)], (3, 0)), ([(0, 1), (1, 1)], (9, 0)),
                  ([(0, 1), (1, 1)], (7, 0))]:
        def ok(u, inner=False):
            return all(good(dot(u, y), B, L, E, inner) for y in ys)
        law = Counter()
        unmarked = Counter()
        for raw in space:
            v = sub(raw, S, q)
            t = raw if ok(raw) else (0, L)
            a = sub(t, S, q)
            for y in ys:
                assert bucket(dot(t, y), B, L) - bucket(dot(a, y), B, L) == bucket(dot(S, y), B, L)
            if ok(v, True):
                assert a == v
                law[a] += 1
            else:
                unmarked[a] += 1
        assert law == Counter(a for a in space if ok(a, True))
        assert sum(unmarked.values()) + len(law) == len(space)
        weights.append(F(len(law), len(space)))
    assert weights[0] != weights[1] == weights[2]
    # The marked experiment samples a candidate on the ENTIRE space.
    total = F()
    for i, hit in enumerate(weights):
        before = F(1)
        for other in weights[:i]:
            before *= (1-other)
        total += before * hit
    none = F(1)
    for hit in weights:
        none *= (1-hit)
    assert total + none == 1
    assert weights == [F(3, 16), F(9, 256), F(9, 256)] and none == F(793117, 1048576)
    # Binary adjacent-noise bound for arbitrary Boolean
    # functions. The counts below are q times the conditional probabilities.
    for B, L in ((2, 2), (2, 3), (3, 2)):
        q = B * L
        for f, g in itertools.product(itertools.product((0, 1), repeat=q), repeat=2):
            d00 = sum(a != b for a, b in zip(f, g))
            d01 = sum(f[j] != g[j-1] for j in range(q))
            d10 = sum(f[j] == g[j-L] for j in range(q))
            assert (L+1)*d00 + L*d01 + d10 >= q
            counts['local_map_pairs'] += 1
    B, L, E = 8, 16, 1
    for fallback in (False, True):
        support = [a for a in range(B*L) if good(a, B, L, E)]
        if fallback:
            support += [L] * (B*L - len(support))
        laws = [Counter(bucket(a-u*L, B, L) for a in support) for u in (0, 1)]
        distance = F(sum(abs(laws[0][h]-laws[1][h]) for h in range(B)), 2*len(support))
        if fallback:
            assert laws[0][0] == 0 and laws[1][0] >= L
        else:
            assert distance == F(1, B-1)
    return dict(counts, subprobabilities=list(map(str, weights)), no_mark=str(none))


def sampling_audit():
    for n in (2, 3):
        ends = cdf(n)
        law = Counter(error(n, w) for w in range(1 << (4 * n)))
        for i, high in enumerate(ends):
            low = ends[i-1] if i else 0
            assert law[i-n*n] == high - low
            if high > low:
                assert error(n, low) == error(n, high-1) == i-n*n
        assert 0 in law
    for d in range(1, 1 << 5):
        law = Counter()
        for h in range(1 << 7):
            w = list_bits(h, 7)
            law[pack([sum(w[4+i-j] * ((d >> j) & 1) for j in range(5)) % 2
                      for i in range(3)])] += 1
        assert set(law.values()) == {16} and len(law) == 8
    for P in range(2, 66):
        n = 3
        m = 1 << (clog(P) + n)
        law = Counter(z % P for z in range(m))
        assert sum(abs(F(v, m)-F(1, P)) for v in law.values()) / 2 <= F(1, 1 << n)
    tv1, tv2 = 0, 0
    for v in itertools.product(range(4), repeat=4):
        masses = Counter(dot(v, a) % 4 for a in itertools.product(range(2), repeat=4))
        tv1 += sum(abs(masses[t]-4) for t in range(4))
        tv2 += sum(abs(masses[t]*masses[u]-16) for t, u in itertools.product(range(4), repeat=2))
    t1, t2 = F(tv1, 2*256*16), F(tv2, 2*256*256)
    assert t1 == F(113, 1024) and t2 == F(671, 4096) <= 2*t1
    p = OLEParams(2, 60, 128)
    seed = list_bits(random.Random(5).getrandbits(p.a), p.a)
    tree = expand_bits(p, seed)
    assert len(tree) == p.N * p.t and p.height >= 3
    assert tree[:p.a] != seed and len(set(tree)) == 2
    return dict(tree_length=len(tree), tree_height=p.height, ot_joint_tv=[str(t1), str(t2)])


def full_orbit(p):
    # Full-range old masks and near-extremal old errors. All but the last
    # control use supported zero rows, so equal public pairs can be cached.
    rng = random.Random(556)
    q, k = p.q, p.k
    target = tuple(rng.randrange(q) for _ in range(p.n))
    cases = 0
    for name in ('nand', 'copy', 'and'):
        two = name == 'and'
        count = (2 if two else 1) * p.nu
        old = tuple(rng.randrange(q) for _ in range(count // k))
        V = list_bits(pack(old, k), count)
        rows = [fresh(p, target, [rng.randrange(q) for _ in target], sample_err(p, rng))
                for _ in range(p.D)]
        zero = (0,) * (p.n + 1)

        def mats(i):
            def col(j):
                x = rows[j] if i == count-1 else zero
                return add(x, gadget(p, j), q) if V[i] else x
            return col

        for a, b in itertools.product(range(2), repeat=2):
            Q = 8 * (count + 1)
            while True:
                top = tuple(rng.randrange(q) for _ in old)
                if (top[-1] % 2 and gcd(Q, *((2*x*Q+q)//(2*q) for x in top)) == 1):
                    break
            z = (a if name == 'copy' else a+b) * (q // 4)
            z += (-1 if b else 1) * (p.E if name == 'copy' else 2*p.E)
            wire = fresh(p, old, top, 0, z)
            c = ole_refresh(p, wire, count, mats, name)
            expected = {'nand': (1-a*b)*(q//4), 'copy': a*(q//4), 'and': a*b*p.L}[name]
            assert abs(centered(phase(p, target, c)-expected, q)) <= p.E
            cases += 1
    for e, h, flag in itertools.product((-p.E, p.E), (1, p.B-1), (0, 1)):
        for t in (-p.L//2+p.E+1, p.L//2-p.E-1):
            z = h*p.L + t
            assert good(z, p.B, p.L, p.E)
            assert bucket(z, p.B, p.L)-bucket(z-flag*p.L-e, p.B, p.L) == flag
    return cases


def ratios():
    def upper(x, y):
        d = x.bit_length()-y.bit_length()
        return d + int((x << max(0, -d)) > (y << max(0, d)))
    ans = []
    for j in (7, 32, 64, 128, 256):
        n = 1 << j
        N = n ** 5
        for b in (1, n, n**3):
            p = OLEParams(n, N, b)
            K, C = p.cost(p.depth_bound)
            # Two copies for Beaver. Here P is exactly 2^b.
            ans.append([j, {1: '1', n: 'n', n**3: 'n^3'}[b], p.k,
                        upper(2*K, N*b), upper(2*C, N*b)])
    assert max(max(row[-2:]) for row in ans[-3:]) < 0
    return ans


def small_rings():
    rng = random.Random(1979)
    p = OLEParams(2, 112, 1)
    fixtures = [fixture(p, rng) for _ in range(2)]
    summary = Counter()
    for P, N in ((2, 112), (3, 63), (4, 63), (6, 40)):
        t = OLEParams(2, N, clog(P))
        assert (t.k, t.w, t.r, t.a) == (p.k, p.w, p.r, p.a)
        assert t.N * t.t <= t.a
        u, v = [run_ole(t, P, data, rng, mode)
                for data, mode in zip(fixtures, ('late', 'all fallback'))]
        triples(P, u, v)
        for a in (u, v):
            summary['integer_bits'] += a[2]['integer_bits']
            summary['fallbacks'] += a[2]['fallbacks']
            summary['ole_coordinates'] += N
        summary['triple_coordinates'] += N
    return dict(summary, k=p.k, w=p.w, transfers=sum(f[-2]['transfers'] for f in fixtures))


def verify_ole_and_beaver():
    report = {'rounding': guard_audit(), 'sampling': sampling_audit(), 'scaling': ratios()}
    p = OLEParams(2, 6, 127)
    report['full_orbit'] = full_orbit(p)
    rng = random.Random(311)
    trials = [fixture(p, rng) for _ in range(2)]
    report['fixtures'] = [dict(t[-2], depth=t[-1]) for t in trials]
    assert all(t[-1] == trials[0][-1] for t in trials)
    report['params'] = dict(k=p.k, w=p.w, E=p.E, a=p.a, g=p.g, r=p.r, cost=p.cost(trials[0][-1]))
    report['rings'] = []
    totals = Counter()
    for P, N in ((2**127 - 1, 6), (2**128, 6), (10**30, 8)):
        t = OLEParams(2, N, clog(P))
        assert (t.n, t.k, t.w, t.r) == (p.n, p.k, p.w, p.r)
        assert t.a < t.N * t.t <= t.a + t.g
        report['rings'].append(dict(P=str(P), N=N, width=t.b, prefix=N*t.t, M=t.M))
        for modes in [('late', 'boundary'), ('all fallback', 'all fallback'), ('fresh', 'fresh')]:
            u, v = [run_ole(t, P, f, rng, mode) for f, mode in zip(trials, modes)]
            triples(P, u, v)
            totals['triple_coordinates'] += N
            for result, mode in zip((u, v), modes):
                for name in ['fallbacks', 'inner', 'integer_bits']:
                    totals[name] += result[2][name]
                assert result[2]['fallbacks'] == {'late': 1, 'all fallback': t.r}.get(mode, 0)
                assert result[2]['inner'] == {'late': 1, 'all fallback': 0, 'boundary': 1, 'fresh': t.r}[mode]
                totals['ole_coordinates'] += N
    report['totals'] = totals
    report['small_rings'] = small_rings()
    return report


# Exact floor endpoints computed separately by clearing the degree-s Taylor
# denominators with (2*n*n)**s * s! and evaluating by integer Horner.
CDF_FIXTURES = {
    2: (7, 24, 55, 101, 154, 200, 231, 248, 256),
    3: (6, 21, 57, 131, 267, 491, 822, 1259, 1775, 2320,
        2836, 3273, 3604, 3828, 3964, 4038, 4074, 4089, 4096),
    4: (2, 7, 22, 55, 128, 277, 564, 1084, 1968, 3382,
        5504, 8497, 12461, 17395, 23164, 29499, 36036, 42371, 48140, 53074,
        57038, 60031, 62153, 63567, 64451, 64971, 65258, 65407, 65480, 65513,
        65528, 65533, 65536),
    5: (0, 1, 3, 8, 20, 48, 110, 238, 496, 996,
        1926, 3586, 6434, 11131, 18570, 29893, 46450, 69712, 101112, 141836,
        192581, 253334, 323216, 400448, 482455, 566120, 648127, 725359, 795241, 855994,
        906739, 947463, 978863, 1002125, 1018682, 1030005, 1037444, 1042141, 1044989, 1046649,
        1047579, 1048079, 1048337, 1048465, 1048527, 1048555, 1048567, 1048572, 1048574, 1048575,
        1048576),
}


# Protocol, n, b, N, k, seed length, gain, SHA-256 of the packed stream.
STREAM_FIXTURES = (
    ("vole", 2, 2, 24, 49, 565, 78,
     "e9a4822bbaf3da68e2eb126fc4dda064079b65dbf344b3919eea3dec9023417b"),
    ("vole", 2, 127, 6, 68, 755, 116,
     "7144039af32bc5e6adb9ad6f93b7cc36ebccecda9a816a51a29e535e6e5c7c2a"),
    ("vole", 2, 2, 480, 58, 655, 96,
     "f7780a74b32c130f33f892915a4ce45e5c9367f7dd758e7c0d4cd9f0a136b2da"),
    ("vole", 3, 4, 270, 62, 1481, 150,
     "839cd4624eb44c26a8cacdfc2f4f2d90f880152ce8244a6750338b8436a783db"),
    ("ole", 2, 2, 24, 53, 601, 82,
     "e9a4822bbaf3da68e2eb126fc4dda064079b65dbf344b3919eea3dec9023417b"),
    ("ole", 2, 127, 6, 70, 771, 116,
     "cbd4c079140c6459a61324741a2dff706260937c7de731724eab41d7923ed1ed"),
    ("ole", 2, 128, 60, 77, 841, 130,
     "508805494080a5a88c73e96a589a616047697eec875b7ee9b9c7b5d9e085bfd7"),
    ("ole", 3, 4, 270, 66, 1559, 156,
     "bc33dbe7bfd13848a9a1766ffe6e4a4d31fdb68ee4e2e06bd04fc49deb55fe99"),
)


def reference_stream(seed, n, k, a, gain, count):
    """Independent packed-integer stretch, carryless hash and depth-first tree."""
    width = 8*n*n
    matrix_size = 2*n*n*k
    f = gain + width - n*k
    assert a == matrix_size + n*k + 2*width + f - 1
    mask = (1 << k) - 1
    state_mask = (1 << a) - 1

    def advance(state):
        result = state & ((1 << matrix_size) - 1)
        words = state >> matrix_size
        secret = [(words >> (k*j)) & mask for j in range(n)]
        tape = (words >> (k*n)) & ((1 << width) - 1)
        diagonals = words >> (k*n + width)
        for i in range(2*n):
            word = (tape >> (4*n*i)) % (1 << (4*n))
            noise = sum(end <= word for end in CDF_FIXTURES[n]) - n*n
            for j in range(n):
                noise -= secret[j] * ((state >> (k*(n*i+j))) & mask)
            result |= (noise & mask) << (matrix_size + i*k)
        poly = 0
        for j in range(width):
            if tape & (1 << j):
                poly ^= diagonals << j
        hashed = (poly >> (width-1)) & ((1 << f) - 1)
        suffix = diagonals | (hashed << (width+f-1))
        return result | (suffix << (matrix_size + 2*n*k))

    def visit(state, depth):
        if depth == 0:
            return state
        tail, length = 0, 0
        while length < a:
            out = advance(state)
            state = out & state_mask
            tail |= (out >> a) << length
            length += gain
        left = visit(state, depth-1)
        right = visit(tail & state_mask, depth-1)
        return left | (right << (a << (depth-1)))

    if count <= a:
        out = seed
    elif count <= a + gain:
        out = advance(seed)
    else:
        depth = 0
        while a << depth < count:
            depth += 1
        out = visit(seed, depth)
    return (out % (1 << count)).to_bytes((count+7)//8, 'little')


def check_regressions():
    # Compare endpoints and decode all nonempty interval boundaries. At n=5
    # a zero-width first interval must be skipped even on the all-zero tape.
    for n, ends in CDF_FIXTURES.items():
        assert cdf(n) == ends
        start = 0
        for j, end in enumerate(ends):
            if start < end:
                assert error(n, start) == error(n, end-1) == j - n*n
            start = end
        assert start == 1 << (4*n)
    lengths = {}
    for kind, n, b, N, k, a, gain, digest in STREAM_FIXTURES:
        count = N*(n+b)
        seed = random.Random(5).getrandbits(a)
        expected = reference_stream(seed, n, k, a, gain, count)
        assert sha256(expected).hexdigest() == digest
        if kind == "vole":
            p = params(n, b, N)
            assert (p.k, p.a, p.gain) == (k, a, gain)
            stream = generate(bits(seed, a), p)
        else:
            p = OLEParams(n, N, b)
            assert (p.k, p.a, p.g) == (k, a, gain)
            stream = expand_bits(p, list_bits(seed, a))
        assert len(stream) == count
        assert all(v in (0, 1) for v in stream)
        assert value(stream).to_bytes((count+7)//8, 'little') == expected
        lengths.setdefault(kind, []).append(count)
    return dict(cdf_parameters=sorted(CDF_FIXTURES), stream_lengths=lengths)


def check_tape_law():
    # A tape equal to the noise is independent of (X,Y), yet it lets the
    # second decoder recover the message with the first decoder's share.
    inputs = list(itertools.product(range(2), repeat=3))
    visible = Counter()
    for z, x, e in inputs:
        y, tape = z ^ x ^ e, e
        visible[x, y, tape] += 1
        assert x ^ (y ^ tape) == z
    assert visible == Counter(inputs)
    # With an independent tape pair (allowed to be correlated internally),
    # check the translation inequality by summing the unnormalized masses.
    maps = list(itertools.product(range(2), repeat=2))
    errors = []
    for f, g in itertools.product(maps, repeat=2):
        failures = sum((f[x] ^ g[z ^ e ^ x]) != z for z, x, e in inputs)
        changes = sum(f[x] != f[1-x] for _, x, _ in inputs)
        assert changes <= 2*failures
        assert len(inputs) <= 2*failures + changes
        errors.append(failures)
    # Two pairs of decoder tapes with weights 1/4 and 3/4. Swap coupling,
    # unit overlap, one unit step. No conditioning on a successful answer.
    for first, second in itertools.product(errors, repeat=2):
        assert 4*len(inputs) <= 4*(first + 3*second)
    return dict(visible_cells=len(visible), independent_mixtures=len(errors)**2)


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    report = {
        "regressions": check_regressions(),
        "tape_independence": check_tape_law(),
        "vole": verify_vole(),
        "ole_and_beaver": verify_ole_and_beaver(),
        "status": "PASS_FINITE_CHECKS",
        "scope": ("Deterministic checks of finite instances. The asymptotic and "
                  "computational security claims require the proofs in the manuscript.")
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
