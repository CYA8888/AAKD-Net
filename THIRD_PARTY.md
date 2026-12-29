# Comparison method sources

- **POCS-Net**. The 3-D model file comes from [sevenysw/MathGeo](https://github.com/sevenysw/MathGeo) at commit `a0151233b11b7fde38b91618d78229104a89a130`. The byte-preserved model and its GPL-2.0 license are together under `third_party/pocs_net/`. The original method is described in [Chen et al.](https://doi.org/10.1190/geo2022-0326.1).
- **3-D CNN**. The 19-layer network is a local reimplementation of the method in [Chai et al.](https://doi.org/10.1109/TGRS.2020.3016343).
- **MSJ-WaveNet**. The study used a local implementation with orthonormal 3-D Haar transforms and an explicit blind-trace path. The [authors' reference repository](https://github.com/ProgrammerDAX/-MSJ-WaveNet) was consulted at commit `193b2e32b7e3419736646e9c3f9e8406f4af516b`. The included module is the separately maintained implementation used for the comparison.
- **Fast SSL**. The local implementation follows the architecture and observed-data objective in [Li et al.](https://doi.org/10.1109/TGRS.2024.3401130).
