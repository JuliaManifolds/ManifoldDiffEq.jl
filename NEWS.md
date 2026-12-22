# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.11] - 2026-12-22

### Fixed

* Compatibility with `OrdinaryDiffEqCore` v4.23 (new `ODEIntegrator` fields).
  The lower compat bound of `OrdinaryDiffEqCore` was raised to v4.23.

## [0.2.10] - 2026-12-15

### Added

* Support for `stage_limiter` and `step_limiter` keyword arguments of `solve` in all algorithms.

### Fixed

* Lie group algorithms (`ManifoldLieEuler`, `RKMK4`) now correctly recompute the FSAL derivative
  after the state is modified, for example by a step limiter or a callback.

* Compatibility with `OrdinaryDiffEqCore` v4.20 (new `DEOptions` and `ODEIntegrator` fields).
  The lower compat bound of `OrdinaryDiffEqCore` was raised to v4.20.

* `CG2_3`, `CG3` and `CG4a` passed wrong times (`t_from = t`, `t_to = t + c2h`) to the vector
  transport operator when transporting the second stage vector to the third stage point.
  The correct times `t + c2h` and `t + c3h` are now used. Additionally, in `CG2`, `CG2_3`,
  `CG3` and `CG4a` vectors transported to the point being updated in the final step update
  now use `t_to = t + dt` instead of `t`. This only affects custom time-dependent vector
  transport operators.

## [0.2.9] - 2026-05-12

### Changed

* Added compatibility with `SciMLLogging` v2.

## [0.2.8] - 2026-05-05

### Changed

* Compatibility with `OrdinaryDiffEq` v7 instead of v6.

## [0.2.7] - 2026-04-20

### Changed

* Compatibility with `OrdinaryDiffEqCore` v3 instead of v1.
* Updated setup-julia action to v3.
* Use dependabot instead of CompatHelper for dependency updates.

## [0.2.6] - 2025-10-21

### Changed

* `CompatHelper` bumped to v3.
* Compatibility with `SciMLOperators` v1.

## [0.2.5] - 2025-10-18

### Added

* Compatibility with `SciMLOperators` v0.4

### Fixed

* Example usage was updated to the `LieGroups.jl` refactor.

## [0.2.4] - 2025-10-09

### Changed

* Bumped dependencies of all JuliaManifolds ecosystem packages to be consistent with ManifoldsBase.jl 2.0 and Manifolds.jl 0.11
* `ManifoldLieEuler` and `RKMK4` no longer store the manifold separately from the action, and instead use the manifold used in the action.

## [0.2.3] - 2025-05-11

### Changed

* Enable ManifoldODESolution to support abstract numeric types (include Complex with previously supported Real)

## [0.2.2] – 2025-03-25

### Changed

* Substituting `SciMLBase.AbstractDiffEqOperator` with `SciMLOperators.AbstractSciMLOperator`.

## [0.2.1] – 2025-02-10

### Changed

* Increased `ManifoldsBase.jl` compatibility to 1.0.

### Fixed

* Added a few missing retraction methods in some solvers.

## [0.2.0] – 2024-09-03

### Changed

* ODE solutions are no longer stored in `SciMLBase.ODESolution` but in `ManifoldODESolution` to avoid having to define `ndims` for all points.
* `SciMLBase.jl` newer than 2.39 is supported again.
* Julia 1.10 is now required due to SciML dependencies.
