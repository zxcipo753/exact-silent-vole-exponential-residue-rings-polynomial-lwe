# Exact Silent VOLE over Exponential Residue Rings from Polynomial-Modulus LWE

Qian Peng and Peiwei Wu

The [manuscript](main.tex) constructs a pseudorandom correlation generator for vector oblivious linear evaluation over $\mathbb{Z}/P\mathbb{Z}$. The modulus $P$ may be prime or composite and have polynomial bit length in the security parameter $n$. Under plain decisional LWE at a polynomial modulus, the two parties expand their keys locally. Every choice of coins gives $v = w + \Delta u$, including when a bounded sampler uses its fallback.

The sender obtains a pseudorandom vector $u$. The receiver may fix $\Delta$ before setup or sample it during setup. The four-message protocol assumes private channels and static semi-honest parties. Setup and expansion each take $N\,\mathrm{poly}(n,\log P)$ bit operations. For polynomial batches $N \ge n^5$, combined key length and setup communication are each $o(N\log P)$ bits. Larger batches use fresh keys for each block of capacity $n^5$ and share one scalar.

## Reproducing the finite checks

The [verification program](verify.py) uses the Python 3.9 standard library and fixed test tapes. From the directory containing the program, run

```sh
python3 -I -B -W error verify.py
```

A successful run exits with code 0 and prints a JSON object with status `PASS_FINITE_CHECKS`. The checks include exact rounding counts, mask distributions, one encrypted generator step and six protocol runs over three rings. The larger generator tree is evaluated in plaintext. The security reductions and asymptotic bounds are proved in the manuscript. The fixed random tapes are intended only for reproducing the calculations.

## Typesetting and citation

The LaTeX source includes the bibliography. Running `tectonic main.tex` produces the paper. [CITATION.cff](CITATION.cff) gives citation details for the [repository](https://github.com/zxcipo753/exact-silent-vole-exponential-residue-rings-polynomial-lwe).

## Licenses

The manuscript and this README are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The verification program is distributed under the MIT License. Both notices appear in [LICENSE](LICENSE).
