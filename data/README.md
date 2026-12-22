# Public Empirical Benchmark Data

This directory holds the public confocal melanoma spheroid dataset published by Browning et al. (2021) across two human melanoma cell lines (`WM983b` and `WM793b`, 994 observations).

- File: `data/browning2021_confocal_spheroids.csv`
- Citation: Browning, A. P., Sharp, J. A., Murphy, R. J., Gunasingh, G.,
  Lawson, B., Burrage, K., Haass, N. K., and Simpson, M. J. (2021).
  *Quantitative analysis of tumour spheroid structure*. *eLife*, 10:e73020.
  DOI: `10.7554/eLife.73020`
- Upstream repository: <https://github.com/ap-browning/Spheroids>
  (`Data/AllConfocalData.csv`, Software Heritage
  `swh:1:rev:27f9e32bb702cb56a62bacaae1e49746a3c4342d`)
- License: **CC-BY-4.0** (<https://creativecommons.org/licenses/by/4.0/>)
- SHA-256: `ed33ada34fa3bac2e3dd6d460f295c5e48f26ad6a710f918972dcbb48e4a6682`

Set `PHYSICELL_BROWNING_CSV=data/browning2021_confocal_spheroids.csv` when
running tests or benchmark scripts outside the original build host.
