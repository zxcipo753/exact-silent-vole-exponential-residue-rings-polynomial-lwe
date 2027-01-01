#!/usr/bin/env python3
"""Deterministic finite checks.

Python 3.9 standard library, integer and rational arithmetic throughout.
The fixed testing RNG is for reproducibility. This is not cryptographic code.
"""

import itertools
import json
import random
from bisect import bisect_right
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from math import prod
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
    cumul = F(0)
    for w in weights:
        cumul += w
        endpoints.append(int((1 << (4 * n)) * cumul / sum(weights)))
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


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    results = {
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
        "status": "PASS_FINITE_CHECKS",
        "scope": "Deterministic finite examples on specified coins. Security, asymptotics and novelty are not tested."
    }
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
