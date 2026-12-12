# Changelog

## 0.2.0 (2026-12-12)


### Features

* a tested tool that verifies downloaded release assets ([#104](https://github.com/ibrahimayadi/goldenhour/issues/104)) ([0caf46b](https://github.com/ibrahimayadi/goldenhour/commit/0caf46be5ef723b918628f4be4e72c34683a2954))
* data contracts, one row per collision, and reconciliation with DfT totals ([#52](https://github.com/ibrahimayadi/goldenhour/issues/52)) ([d1eda84](https://github.com/ibrahimayadi/goldenhour/commit/d1eda8490f21bf846eab1b96ff69857b1a4e0214))
* decode coded fields from the official data guide ([#47](https://github.com/ibrahimayadi/goldenhour/issues/47)) ([58be34a](https://github.com/ibrahimayadi/goldenhour/commit/58be34a21d1ae13ef1fb1331c6b80feeaf126bbb))
* download STATS19 with a SHA-256 manifest, never storing 2024 ([#51](https://github.com/ibrahimayadi/goldenhour/issues/51)) ([3cf863a](https://github.com/ibrahimayadi/goldenhour/commit/3cf863ae32844a44ea24202d61107a2bbec4d28f))
* EDA of the development years with DfT's reporting-regime dates, and the data card draft ([#55](https://github.com/ibrahimayadi/goldenhour/issues/55)) ([de731df](https://github.com/ibrahimayadi/goldenhour/commit/de731df797dec9a3db7bcefcb4d155d6d3d5f208))
* **evaluation:** add the metric suite with shared bootstrap resamples ([#79](https://github.com/ibrahimayadi/goldenhour/issues/79)) ([667b7aa](https://github.com/ibrahimayadi/goldenhour/commit/667b7aa2fce1c8a70084168a5daddd2e15594626))
* **evaluation:** calibrate on the validation year by cross-fitted log loss ([#76](https://github.com/ibrahimayadi/goldenhour/issues/76)) ([d6ba333](https://github.com/ibrahimayadi/goldenhour/commit/d6ba333785a6dbddfc42a95870f754be7cffbaa5)), closes [#12](https://github.com/ibrahimayadi/goldenhour/issues/12)
* **evaluation:** draw the protocol's evaluation figures for the baselines ([#82](https://github.com/ibrahimayadi/goldenhour/issues/82)) ([6db696b](https://github.com/ibrahimayadi/goldenhour/commit/6db696b175a22843b7f21111740b9575b33e054e))
* **evaluation:** implement the protocol's metrics and bootstrap intervals ([#75](https://github.com/ibrahimayadi/goldenhour/issues/75)) ([32a94a8](https://github.com/ibrahimayadi/goldenhour/commit/32a94a872d0ddb389249b056d51d583392f3929b))
* **evaluation:** run the three baselines on the validation year ([#81](https://github.com/ibrahimayadi/goldenhour/issues/81)) ([ecbf584](https://github.com/ibrahimayadi/goldenhour/commit/ecbf584073d7ca41d60c0f45e481fa393d022429))
* feature allowlist and leakage gate at the model input ([#48](https://github.com/ibrahimayadi/goldenhour/issues/48)) ([b83edf5](https://github.com/ibrahimayadi/goldenhour/commit/b83edf5a42d1d04bf5f54124691f8d4e07526424))
* **features:** add the reporting regime and harmonise police forces ([#74](https://github.com/ibrahimayadi/goldenhour/issues/74)) ([fc74da3](https://github.com/ibrahimayadi/goldenhour/commit/fc74da3eeda8e13302c9d801cc6a648d5545568d))
* **features:** build the feature table and gate every model call ([#73](https://github.com/ibrahimayadi/goldenhour/issues/73)) ([7be7943](https://github.com/ibrahimayadi/goldenhour/commit/7be794358d224b0533e0c0280b415333ad391aea))
* **models:** add the protocol's three baselines ([#78](https://github.com/ibrahimayadi/goldenhour/issues/78)) ([39e52aa](https://github.com/ibrahimayadi/goldenhour/commit/39e52aa6349d53c13f4c5c72c68be09dfd61498d)), closes [#12](https://github.com/ibrahimayadi/goldenhour/issues/12)


### Bug Fixes

* **data:** reconcile ADR-0008's exclusion counts with their denominator ([#69](https://github.com/ibrahimayadi/goldenhour/issues/69)) ([dc52d32](https://github.com/ibrahimayadi/goldenhour/commit/dc52d32f56cccda71c3532c26d396f48fa289cf2))


### Documentation

* accept ADR-0017 and record [#110](https://github.com/ibrahimayadi/goldenhour/issues/110)'s follow-ups ([#114](https://github.com/ibrahimayadi/goldenhour/issues/114)) ([fe91f41](https://github.com/ibrahimayadi/goldenhour/commit/fe91f4184a0051a7ac2407d4db657934107551ab))
* add the M0 completion report and mark M0 complete ([#44](https://github.com/ibrahimayadi/goldenhour/issues/44)) ([6f3113b](https://github.com/ibrahimayadi/goldenhour/commit/6f3113b90d07d291249a485bd9caabbbf660bdbd)), closes [#43](https://github.com/ibrahimayadi/goldenhour/issues/43)
* evaluation protocol and label-handling ADR, before any model code ([#54](https://github.com/ibrahimayadi/goldenhour/issues/54)) ([a88c4a1](https://github.com/ibrahimayadi/goldenhour/commit/a88c4a130d94a087cc9298482817ec247abcfdc9))
* M1 completion report and STATUS for the M1 STOP ([#59](https://github.com/ibrahimayadi/goldenhour/issues/59)) ([253f32a](https://github.com/ibrahimayadi/goldenhour/commit/253f32a299093982f32d0c5b5f8ed239a742023e))
* M2 completion report and STOP ([#92](https://github.com/ibrahimayadi/goldenhour/issues/92)) ([07ff536](https://github.com/ibrahimayadi/goldenhour/commit/07ff536ca4260508ebf583a070c485ccb0f28165))
* record [#106](https://github.com/ibrahimayadi/goldenhour/issues/106)'s merge in STATUS ([#116](https://github.com/ibrahimayadi/goldenhour/issues/116)) ([a7d6ce0](https://github.com/ibrahimayadi/goldenhour/commit/a7d6ce0895ce24a17be0d5ae2f8232b13e6654c8))
* record PR [#110](https://github.com/ibrahimayadi/goldenhour/issues/110)'s merge in STATUS ([#112](https://github.com/ibrahimayadi/goldenhour/issues/112)) ([3df3fe8](https://github.com/ibrahimayadi/goldenhour/commit/3df3fe8e30586ffbfc5f4eb70d621077f2328ef3))
* record that the scratch copy of the old RAS0101 table is deleted ([#77](https://github.com/ibrahimayadi/goldenhour/issues/77)) ([20faaf1](https://github.com/ibrahimayadi/goldenhour/commit/20faaf12df2abf39182ebf82332eec4ea46c6a39)), closes [#65](https://github.com/ibrahimayadi/goldenhour/issues/65)
* record the owner's acceptance of ADR-0006 and prepare the remaining M1 STOP decisions ([#62](https://github.com/ibrahimayadi/goldenhour/issues/62)) ([58573ab](https://github.com/ibrahimayadi/goldenhour/commit/58573abebc66ddfd71985bd93fead43593e3fab7))
* record the owner's decisions after the M2 STOP ([#106](https://github.com/ibrahimayadi/goldenhour/issues/106)) ([6b3809f](https://github.com/ibrahimayadi/goldenhour/commit/6b3809fb51c4dcae4c4c25fd36f2dcc6ec14ad6f))
* record the owner's M1 STOP decisions and lock S2 and S4 (protocol 1.2) ([#70](https://github.com/ibrahimayadi/goldenhour/issues/70)) ([2b650f2](https://github.com/ibrahimayadi/goldenhour/commit/2b650f25409f09248e3bb6a28ba1ac33f0e4b0c4))
* record the owner's M2 STOP decisions on ADRs 0011–0015 and protocol 1.3 ([#95](https://github.com/ibrahimayadi/goldenhour/issues/95)) ([fa90d70](https://github.com/ibrahimayadi/goldenhour/commit/fa90d70cf1254f4fa44de3c91a217b9e32d72d4c))
* say exactly which 2024 records were never stored ([#88](https://github.com/ibrahimayadi/goldenhour/issues/88)) ([1163105](https://github.com/ibrahimayadi/goldenhour/commit/11631052308c785102ad73a8e49caf330a6e9cb1))

This file is maintained by [release-please](https://github.com/googleapis/release-please) from
Conventional Commit messages. Do not edit released sections by hand.
