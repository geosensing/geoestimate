# Changelog

This project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

## 0.3.0 - 2027-01-02

- Require Python 3.14 or later. Python 3.13 users can stay on 0.2.0.
- Require SciPy 1.16.1 or later.

## 0.2.0 - 2026-12-28

### Added

- `Sample` accepts `weights` and `strata`. Means, ratios, and means of ratios
  use the weights; `total` without `population_size` is the Horvitz-Thompson
  total.
- `Sample.post_stratify` calibrates weights to known population shares and
  adjusts the variance for the calibration.
- `Sample.share_at_least` estimates the share of units at or above a threshold.
- Tests compare weighted, stratified, clustered, and post-stratified estimates
  and standard errors with R's `survey` package.

### Changed

- Require Python 3.13 or newer.
- Variance estimation is delegated to `svy`. Because `svy` runs on polars,
  worker processes must be started with `spawn` or `forkserver`, not `fork`.
- A weighted total after `post_stratify` keeps the sampling error of the
  weight total, because shares fix the mix of cells and not the population
  size.
- Clustered intervals use clusters minus strata degrees of freedom.
- Bootstrap inference raises for stratified and post-stratified samples.

### Correctness

- Reject non-finite or non-real thresholds (including booleans) in
  `Sample.share_at_least`.
- Start `simulate._route(..., routing="systematic")` at its own random offset
  in `systematic_order` so step 0 to step 1 walks consecutively instead of
  jumping to an unrelated grid point.
- Validate coordinates in $O(n)$ in `geoestimate.pipeline` instead of
  allocating an $O(n^2)$ pairwise distance matrix.
- Reject duplicate column names and boolean `weights` columns in `Sample`.
- Accept NumPy integral scalars (`numbers.Integral`, excluding `bool`) for
  `population_size`, `bootstrap_reps`, and `seed`.

## 0.1.1 - 2026-09-20

### Changed

- Renamed the distribution, import package, command, documentation, and
  repository from `geoinference` to `geoestimate`.
- Replaced the proportion-specific entry point with an immutable `Sample`
  object and scalar `Estimate` results.
- Added inference for means, population totals with known population size,
  ratios of totals, and means of row-level ratios.
- Simplified uncertainty selection to design-based, iid, cluster-sandwich, or
  pairs-bootstrap inference with matching confidence intervals.
- Reorganized the documentation around tasks, estimands, sampling assumptions,
  file workflows, and stable versus experimental APIs.

### Correctness

- Require users to define the analysis domain before estimating row-level
  ratios with zero denominators.
- Require a known row-level population size for population totals and state
  that finite population corrections are not implemented.
- Validate every estimand's variables and option domains at the public boundary.
- Cross-check equal-probability analytic standard errors against the R `survey`
  package under equivalent designs.

## 0.1.0 - 2026-09-20

### Added

- People-weighted ratio and location-weighted frame estimators.
- Iid and cluster-sandwich standard errors with normal and cluster-t intervals.
- Optional pairs-bootstrap standard errors and percentile intervals.
- Parquet, CSV, and TSV input through Python and command-line interfaces.
- Experimental spatial diagnostics and collection-design simulation tools.
- Integration helpers for `geo-sampling` and `allocator` geometries.

### Correctness

- Reject invalid counts, undefined samples, incomplete clusters, invalid
  confidence levels, and unavailable uncertainty methods at the public boundary.
- Keep simulated visits inside their assigned shifts and reject infeasible routes.
- Match convenience-scheduler capacity to its requested itinerary count.
- Use common population draws when comparing simulation pipelines and methods.
- Use the requested standard error when measuring simulation coverage.
- Retain every bootstrap resample for which the estimand is defined.
- Center two-sided Moran permutation tests on their permutation null distribution.

### Removed before first release

- PPS, GRTS, annotation-subsampling, finite-population, and walk-spacing options
  that did not affect the estimator.
- The unverified public wild-cluster-bootstrap interval.
- Spatial diagnostics from the stable `estimate` result.
