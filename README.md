# coupled-safety-theorems

Code for S. M. Amin, "Information and coupling limits on the safety of interdependent systems" (manuscript, 2026). The scripts reproduce every number in Table S1 of the SI Appendix and both figures. No data files are needed.

## Requirements

Python 3 with NumPy, SciPy and Matplotlib. `case118.py` also needs pandapower and NetworkX.

```
pip install numpy scipy matplotlib pandapower networkx
```

## Scripts

Run each script from this folder with `python3 <script>`. Each prints its results.

| Script | Results in the paper | Run time on two cores |
|---|---|---|
| `p1_monotone.py` | Theorem 1 and its converse (five-node networked SIS model), the two-sided one-bit example, the box example | more than ten minutes |
| `p2_flows.py` | Theorems 3 and 4 and Proposition 1 (DC and Weymouth gas flow on the 14-node network) | under a minute |
| `p3_learned.py` | Theorem 7, its sharpness example, Proposition 2 | under a minute |
| `p4_new.py` | Theorem 5 (lossless AC flow), Theorem 8 (local bound), Theorem 2 (one common cause) | under a minute |
| `case118.py` | Theorems 3 and 5 on the IEEE 118-bus topology (pandapower `case118`), all 177 connected single-branch outages under DC, lossless AC and Weymouth laws | about two minutes |
| `figs.py` | Figures 1 and 2; writes `Fig1.png`, `Fig1.tif`, `Fig2.png`, `Fig2.tif` | under a minute |

## Labels in the printed output

The scripts print labels from the working numbering used while the results were developed. They correspond to the paper as follows.

| Printed label | In the paper |
|---|---|
| `T1.1` | Theorem 1 |
| `Ex1.4a` | the two-sided example (one bit per step) |
| `Ex1.4b` | the box example (correlated coordinates) |
| `T2.1` | Theorem 3 |
| `T2.2` | Theorem 4 |
| `P2.3` | Proposition 1 |
| `T3.1`, `T13.1` | Theorem 7 |
| `Ex3.2` | the sharpness example of Theorem 7 |
| `P3.3` | Proposition 2 |
| `T7.4` | Theorem 5 |
| `T8.4` | Theorem 2 |
| `T13.2` | Theorem 8 |

In the output of `p3_learned.py`, `L` is the paper's κ and `eps_D` is the paper's ε.

## Checked

On December 18, 2026, with Python 3 and pandapower 3.5.6, all six scripts ran and reproduced the values reported in the paper and in Table S1.

## Use of AI tools

A large language model (Claude, Anthropic) assisted in writing the simulation code. The author verified the results and takes full responsibility for the content.

## License

MIT License; see `LICENSE`.

## Contact

S. Massoud Amin, University of Minnesota. Email: amin@umn.edu
