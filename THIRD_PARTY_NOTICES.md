# Third-Party Notices and Upstream Licenses

`physicell-mads` is an independent differentiable two-dimensional Python and JAX
port of biological rules, physical constants, and spatial operators from the
upstream open-source projects listed below. It is not affiliated with, endorsed
by, or promoted by Paul Macklin, the PhysiCell Project, the BioFVM Project, or
their contributors (see BSD 3-Clause condition 3 below).

---

## 1. PhysiCell

Upstream reference implementation (`MathCancer/PhysiCell`, version 1.14.2), distributed under the BSD 3-Clause License.

Source: <https://github.com/MathCancer/PhysiCell>

Primary citation: Ghaffarizadeh, Heiland, Friedman, Mumenthaler, and Macklin (2018), *PhysiCell: An Open Source Physics-Based Cell Simulator for 3-D Multicellular Systems*, *PLOS Computational Biology* 14(2): e1005991 (<https://doi.org/10.1371/journal.pcbi.1005991>).

```text
BSD 3-Clause License (see https://opensource.org/licenses/BSD-3-Clause)

Copyright (c) 2016-2021, Paul Macklin and the PhysiCell Project
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

1. Redistributions of source code must retain the above copyright notice,
this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright
notice, this list of conditions and the following disclaimer in the
documentation and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
contributors may be used to endorse or promote products derived from this
software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED
TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A
PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER
OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

---

## 2. BioFVM

Upstream reaction-diffusion solver (`MathCancer/BioFVM`, version 1.1.7, bundled inside PhysiCell), distributed under the BSD 3-Clause License.

- Source: <https://github.com/MathCancer/BioFVM>
- Primary citation: Ghaffarizadeh, Friedman, and Macklin (2016), *BioFVM: an
  efficient parallelized diffusive transport solver for 3-D biological
  simulations*, *Bioinformatics* 32(8): 1256-1258.
  DOI: `10.1093/bioinformatics/btv730`

```text
BSD 3-Clause License (see https://opensource.org/licenses/BSD-3-Clause)

Copyright (c) 2015-2021, Paul Macklin and the BioFVM Project
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

1. Redistributions of source code must retain the above copyright notice,
this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright
notice, this list of conditions and the following disclaimer in the
documentation and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
contributors may be used to endorse or promote products derived from this
software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED
TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A
PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER
OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

---

## 3. Cancer-Immune Benchmark Module

Upstream tumour-immune reference module (`MathCancer/pc4cancerimmune`, version 1.6.0), distributed under the BSD 2-Clause License.

- Source: <https://github.com/MathCancer/pc4cancerimmune>
- Primary citations: Ozik et al. (2018), *BMC Bioinformatics* (`PMC6302449`), and
  Ozik et al. (2019), *Molecular Systems Design and Engineering* (`PMC6690424`).

```text
BSD 2-Clause License

Copyright (c) 2019, Paul Macklin
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

---

## 4. Browning et al. (2021) Confocal Melanoma Spheroid Dataset

Public experimental benchmark dataset containing 994 fixed confocal melanoma spheroid measurements under Creative Commons Attribution 4.0 International.

- Local copy: `data/browning2021_confocal_spheroids.csv` (994 rows)
- Source: <https://github.com/ap-browning/Spheroids> (`Data/AllConfocalData.csv`,
  archived at `swh:1:rev:27f9e32bb702cb56a62bacaae1e49746a3c4342d`)
- Primary citation: Browning, Sharp, Murphy, Baker, Burrage, and Simpson
  (2021), *Quantitative analysis of tumour spheroid structure*, *eLife*
  10:e73020. DOI: `10.7554/eLife.73020`
- License: **Creative Commons Attribution 4.0 International (CC-BY-4.0)**
  (<https://creativecommons.org/licenses/by/4.0/>), permitting unrestricted
  use and redistribution provided the original authors and source are credited.
- SHA-256 checksum: `ed33ada34fa3bac2e3dd6d460f295c5e48f26ad6a710f918972dcbb48e4a6682`

---

## 5. Companion Compiler Library

Core differentiable simulator framework (`murzua7/mads-jax`), distributed under Apache License 2.0.

- Source: <https://github.com/murzua7/mads-jax>
- License: **Apache License 2.0** (<https://www.apache.org/licenses/LICENSE-2.0>)
