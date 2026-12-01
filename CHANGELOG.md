# Changelog

## [0.3.1](https://github.com/uermel/cryoet-alignment/compare/cryoet-alignment-v0.3.0...cryoet-alignment-v0.3.1) (2026-12-01)


### 🐞 Bug Fixes

* accept non-ascending SEC columns and legacy dark frames in AreTomo .aln files ([#26](https://github.com/uermel/cryoet-alignment/issues/26)) ([9424ba5](https://github.com/uermel/cryoet-alignment/commit/9424ba59430ce6dbbedf3fa2343bed6268e71604))

## [0.3.0](https://github.com/uermel/cryoet-alignment/compare/cryoet-alignment-v0.2.0...cryoet-alignment-v0.3.0) (2026-11-03)


### ✨ Features

* add _TLT.txt tilt-file reader and writer ([#20](https://github.com/uermel/cryoet-alignment/issues/20)) ([74ea65f](https://github.com/uermel/cryoet-alignment/commit/74ea65f7d10be2343d080930a69ac75452c3633f))
* add .tomostar and .settings project-file models ([#21](https://github.com/uermel/cryoet-alignment/issues/21)) ([2f98bc3](https://github.com/uermel/cryoet-alignment/commit/2f98bc3e1cfb13eeacc30a9ab47bdd2e84b0e029))
* RELION per-tilt CTF columns and a SerialEM mdoc reader ([#23](https://github.com/uermel/cryoet-alignment/issues/23)) ([9376862](https://github.com/uermel/cryoet-alignment/commit/937686219a0425eea5fd26af1dab47abbc018bd1))
* rigid CETS profile codec (cets-rigid/0.2) with annotations, and Warp/AreTomo3/hub fixes ([#22](https://github.com/uermel/cryoet-alignment/issues/22)) ([7124a8b](https://github.com/uermel/cryoet-alignment/commit/7124a8b601fcf34c914d316f2709532a64435717))

## [0.2.0](https://github.com/uermel/cryoet-alignment/compare/cryoet-alignment-v0.1.2...cryoet-alignment-v0.2.0) (2026-09-01)


### ✨ Features

* add the AreTomo3 _CTF.txt CTF model ([#17](https://github.com/uermel/cryoet-alignment/issues/17)) ([8ec16c1](https://github.com/uermel/cryoet-alignment/commit/8ec16c13c7b7b1511be2b7b31f09643741b9bbee))
* parse and emit the AreTomo3 Thickness header line ([#16](https://github.com/uermel/cryoet-alignment/issues/16)) ([79db879](https://github.com/uermel/cryoet-alignment/commit/79db879b5773987fc522894b555ad55f5cf718ac))
* **relion:** support RELION 5 tilt-series alignments ([#19](https://github.com/uermel/cryoet-alignment/issues/19)) ([8fdce32](https://github.com/uermel/cryoet-alignment/commit/8fdce32512e5b9f4fae5fea60e7eb9d363843b7e))
* Support warp alignments ([#14](https://github.com/uermel/cryoet-alignment/issues/14)) ([57bb0d2](https://github.com/uermel/cryoet-alignment/commit/57bb0d2fd9fbe6a6e78955de0afa81edfc250fea))


### 🧹 Miscellaneous Chores

* **ci:** fix pre-commit job — asdf@v4 and actually run action-validator ([#15](https://github.com/uermel/cryoet-alignment/issues/15)) ([84cbbb9](https://github.com/uermel/cryoet-alignment/commit/84cbbb95e94847f93d24c997ed1bea5352caab12))

## [0.1.2](https://github.com/uermel/cryoet-alignment/compare/cryoet-alignment-v0.1.1...cryoet-alignment-v0.1.2) (2025-12-02)


### 🐞 Bug Fixes

* Allow for negative XAXISTILT values in imod .com files ([#10](https://github.com/uermel/cryoet-alignment/issues/10)) ([2e5e6af](https://github.com/uermel/cryoet-alignment/commit/2e5e6afa018d824f3fd960bc0814a8b6249936ea))

## [0.1.1](https://github.com/uermel/cryoet-alignment/compare/cryoet-alignment-v0.1.0...cryoet-alignment-v0.1.1) (2025-11-03)


### 🐞 Bug Fixes

* remove pin to numpy&lt;2 ([#11](https://github.com/uermel/cryoet-alignment/issues/11)) ([1022419](https://github.com/uermel/cryoet-alignment/commit/10224198f81c7826a696c94e4da854e605914fb6))

## [0.1.0](https://github.com/uermel/cryoet-alignment/compare/cryoet-alignment-v0.0.10...cryoet-alignment-v0.1.0) (2025-07-08)


### ✨ Features

* fix ALN file creating from data portal metadata. ([#8](https://github.com/uermel/cryoet-alignment/issues/8)) ([35342cc](https://github.com/uermel/cryoet-alignment/commit/35342cc31d45aa368023fb27f95e2f5c4a2b789e))


### 🧹 Miscellaneous Chores

* add CI ([#6](https://github.com/uermel/cryoet-alignment/issues/6)) ([378d5dc](https://github.com/uermel/cryoet-alignment/commit/378d5dc6c02ea5b9a75fcda0a248a501485a9885))
* update tests to use uv ([#9](https://github.com/uermel/cryoet-alignment/issues/9)) ([2e88508](https://github.com/uermel/cryoet-alignment/commit/2e88508a0a34c654b394ab17c2b671492fd062fc))
