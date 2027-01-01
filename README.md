# Exact Zero-Error Silent VOLE, Silent OLE, and Silent Beaver Triples over Exponential Residue Rings from Polynomial-Modulus Plain LWE

**Qian Peng** (corresponding author, qianpeng@student.unimelb.edu.au) and **Peiwei Wu**

Version 1.1.0 · January 1, 2027 · [All versions on Zenodo](https://doi.org/10.5281/zenodo.25875499)

The [manuscript](main.tex) gives two-party pseudorandom correlation generators over every ring $\mathbb Z/P\mathbb Z$ with $P\ge 2$ of polynomial bit width. The assumption is plain decisional LWE at a polynomial modulus. Each equation holds on every honest tape, including sampling fallbacks. Multiplication of vectors is coordinatewise.

| Correlation | Outputs | Exact relation |
|---|---|---|
| Silent VOLE | $(u,w)$ and $(\Delta,v)$ | $v=w+\Delta u$ |
| Silent random OLE | $(x,z_0)$ and $(y,z_1)$ | $z_0+z_1=x\odot y$ |
| Silent Beaver triples | $(a_p,b_p,c_p)$ for each party $p$ | $c_0+c_1=(a_0+a_1)\odot(b_0+b_1)$ |

The VOLE receiver may choose the scalar before either party draws private coins. The generators supply all other operands. Four rounds over private channels suffice for one static semi-honest corruption. Setup scans a fixed public batch, and expansion requires no communication. Each phase costs $N\,\mathrm{poly}(n,\log P)$ bit operations. For polynomial batches $N\ge n^5$, combined key length and setup communication each use $o(N\log P)$ bits. These are asymptotic bounds.

## Changes in v1.1.0

The [first release](https://doi.org/10.5281/zenodo.25875500) appeared on January 1, 2027. This revision adds exact silent random OLE and Beaver triples, the joint encrypted product gate, the proof using unnormalized mask probabilities and setup-view simulation. It also specifies source independence in Proposition 6, clarifies auxiliary sampling in reductions, updates the literature comparisons and adds independent regression checks.

## Reproduce the finite checks

Run the standalone [verification program](verify.py) with Python 3.9 or later from this directory. It uses only the standard library. Keep assertions enabled.

```sh
python3 -I -B -W error verify.py
```

A successful run exits 0 and prints one JSON object with status `PASS_FINITE_CHECKS`. The VOLE and OLE tests cover guard geometry, exact mask distributions, encrypted generator steps, transfers and local expansion. Two independent OLE fixtures also check triple recombination. Fixed CDF tables and eight reference streams check the samplers and plaintext generators. The program includes the counterexample and independence tests for Proposition 6.

The selected tapes and small examples illustrate the identities and cost formulas. The growing generator trees are evaluated in plaintext. The manuscript proves the security reductions, every-tape correctness and asymptotic bounds. The test code is unsuitable for deployment.

## Typesetting and licenses

The LaTeX source includes its bibliography. Run `tectonic main.tex` in this directory to typeset it. [CITATION.cff](CITATION.cff) records the software citation and repository. The [license notices](LICENSE) cover the manuscript and this README under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and the verification program under MIT.

## AI Disclosure

Qian Peng and Peiwei Wu conceived the research program, formulated the algorithmic framework and proof strategy, reviewed and revised the manuscript, and take responsibility for the content of the paper. AI assistants (Antigravity and Codex) contributed to proof exploration, verification scripting, and manuscript drafting.
