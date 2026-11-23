# Canopy prototype transport corrections

This branch repairs the legacy `add-api` canopy prototype based on `c30e208c`.
It is **not current upstream RRTMGP**: upstream `main` at `a64796f8` (1.1.1),
confirmed by fetch/pull on 2026-11-07, has no canopy module and uses a newer
storage/API design. The current-main incident-diffuse correction is separately
maintained in `RRTMGP-diffuse-boundary-fix`.

The original dirty `RRTMGP.jl` checkout is untouched. These corrections provide
validated transport equations and a prototype measurement; they do not establish
compatibility with current ClimaLand. Prefer a downstream canopy adapter over
reintroducing a canopy/physiology monolith into modern RRTMGP.

## Transport and geometry

Diffuse extinction per one-sided LAI is `2 G_hemi`; for a normalized,
azimuthally uniform leaf distribution `G_hemi = 1/2`. Direct extinction is
`G_dir / cos(SZA)`. The former must not inherit the solar angle. The normalized
CanopyOptics 0.2.2 geometry supplies both hemisphere backscatter fractions;
leaf reflectance and transmittance are bi-Lambertian. There is no clipping of a
canopy backscatter fraction into an atmospheric asymmetry parameter.

For diffuse absorption `a0`, backscatter `b`, and direct scattering rates `su,sd`,
transport per LAI uses the generator

```text
          [ -(a0+b)    b       sd ]
    M  =  [    -b    (a0+b)   -su ]
          [     0      0       -k ]
```

The diffuse slab response is analytic, including the exactly conservative
limit. Direct sources use a bounded thin-slab exponential series and adding/
doubling. All three coupled series increments must fall below source roundoff
before early termination. `TwoStreamNumerics` controls the thin-slab norm and
maximum series terms. No absorptance floor, flux clipping, or post-hoc APAR
rescaling is applied by the canopy solver. Existing atmospheric coefficient
approximations are unchanged.

`fill_beta_dir!` now prepares **both** direct and diffuse geometry, as well as G,
using one caller-supplied quadrature. This preparation runs on the host and can
copy to device arrays. Recompute it when leaf optics, leaf-angle distribution,
or solar angle changes. Canopy leaf optics remain shared across vertical layers
within each column in this prototype; LAI can vary by layer.

## Boundaries and diagnostics

- Both shortwave sweeps honor prescribed diffuse incidence. This input is a
  horizontal downward flux **per g-point**, not a broadband value to repeat.
- Prescribed diffuse forcing can propagate with a nonpositive solar cosine;
  the direct beam is zero in that case.
- The direct profile is populated at every interface and accumulated over all
  g-points on CPU and CUDA.
- Public `solve_sw!` resets band absorption and incident-band diagnostics on
  every call. The CUDA driver accepts and fills the same optional output.
- `CanopyState` can be adapted to CUDA without losing its floating-point type.

Construct diagnostics with explicit `par_band_weights`, one value in [0,1] per
shortwave band. `compute_canopy_radiation!` rejects absent weights: band bounds
alone cannot infer the energy in the PAR portion of a partially overlapping
band. Partial weights are the host's spectral assumption, applied to absorption
and canopy-top downward incidence. The legacy positional band-bounds argument
is retained, but no longer silently defines a PAR spectrum.

`apar` and `apar_by_band` retain their existing **broadband absorbed-energy**
units, W m^-2; their historical names do not imply photon conversion. `fAPAR`
uses weighted absorption divided by weighted canopy-top incidence. The host
owns spectral photon conversion. Without a layout, `green_apar` retains the
historical pigment weighting of all shortwave absorption. Downstream callers
such as CanopyColumn must supply explicit PAR
weights before using the corrected diagnostics.

Extension-only dependencies are weak dependencies, with Unitful and
CanopyOptics jointly activating their extension. Add/load required extensions
in the host environment; the radiation core does not require them.

## Validation and measurement

- `test/canopy_transport_regression.jl`: FP32/64 inferred scalar types,
  independent dense matrix exponential, black/conservative/transparent limits,
  diffuse solar-angle invariance, full beam profiles, and a PAR/NIR counterexample.
- `test/canopy_transport_gpu.jl`: actual CUDA sweeps and diagnostics with mixed
  angles/optics/LAI, conservative layers, and prescribed night-time diffuse.
  Near-zero absorption uses an incident-energy-scaled roundoff bound, because it
  subtracts finite fluxes; no results are modified to satisfy the checks.
- `test/canopy_public_driver.jl`: real atmospheric lookup data, public CPU/CUDA
  dispatch, per-band diagnostics, and identical repeated calls.
- `CanopyModelExamples/benchmarks/global_rt`: actual 19,440-column CPU/CUDA
  timings and selected-column comparison against 32/64-stream vSmartMOM.

These timings measure canopy transport with prescribed optical properties and
prepared geometry. They exclude atmospheric gas optics, leaf physiology, SIF,
and the angular APAR distribution. Hemispheric flux accuracy does not establish
accuracy of those other quantities.

The combined real-atmosphere FP32 comparison uses the existing clear-sky
0.04 W m^-2 tolerance. With bounds checking enabled, a 0.0061 W m^-2 CPU/CUDA
upward-flux discrepancy also occurs with the canopy removed (0.0059 W m^-2);
both are within 0.013 W m^-2 of the FP64 reference. The public-driver regression
therefore includes empty-canopy and FP64 controls, while retaining strict
canopy-only coefficient, spectral-diagnostic and FT64 comparisons. This does not
change the runtime solver or the benchmarked canopy physics.

## Canopy shortwave intervals

`CanopySubbandLayout(parent_band, weights; nbnd_sw)` maps the canopy shortwave
optics rows to atmospheric bands. Group intervals in order of ascending parent
band and supply at least one row per band. A whole band has one row with weight
one. The weights are shares of unreflected incident horizontal energy flux
within each band. The constructor checks the per-band sums to a tolerance
scaled by the number of intervals and floating-point precision, then normalizes
its own read-only copy of the weights. Pass the layout as `sw_layout` to
`CanopyState` and, when diagnostics are needed, to `CanopyRadiationOutput`. In both constructors
`nbnd_sw` denotes the number of atmospheric bands. Canopy shortwave leaf,
backscatter, pigment and soil arrays have one row per interval. With a layout,
the surface albedos in the boundary conditions must have the same dimensions.
Derive the shares and aggregate the optics using a **canopy-top (surface)**
reference spectrum. A top-of-atmosphere spectrum omits the effect of atmospheric
absorption on the within-band shape. The physics review found a 4.2% decrease
in clear-sky red-edge PAR absorption when using TOA shares. The legacy
`fill_leaf_optics!` helper accepts bounds in interval order and uses an
unweighted wavelength sample mean. It assigns a sample on a shared split
boundary to the longer-wavelength interval, so the 700 and 730 nm samples
each contribute to one row. Whole-band averages use inclusive bounds.
For flux-weighted means, fill the arrays
with the host's aggregated values and call `fill_beta_dir!` to prepare
scattering.

The atmosphere retains its original lookup bands and g-points. For a split
g-point, an atmospheric top-down adding pass gives the relation
`D = D_atm0 + R_atm U` at canopy top. Here `D_atm0` is the downward diffuse
flux for zero upwelling at that interface, including scattering of the direct
beam, and `R_atm` is atmospheric diffuse reflectance seen from below. For
interval `j`, the canopy and soil give `U_j = R_j D_j + w_j S_j`, where
`S_j` is the upwelling source from the full g-point direct beam. The direct
beam in interval `j` is `w_j` times that beam. Substitution gives

```text
D_j = w_j (D_atm0 + R_atm S_j) / (1 - R_atm R_j)
U_c = sum(R_j D_j + w_j S_j)
```

Each interval's diffuse return depends on its own reflectance and beam
scattering. Summing the interval equations gives
`sum(D_j) = D_atm0 + R_atm U_c`. A single atmospheric profile pass from
`U_c` therefore recovers the summed atmospheric fluxes. Canopy layer
coefficients are computed once per solve for each illuminated column,
layer and active interval of a configured layout.

The solve is equivalent to independent interval solves when the canopy and
soil optics are piecewise constant over the intervals, the atmosphere is grey
within each g-point, and the unreflected direct and diffuse inputs have
shares `w_j` at each g-point. The unreflected diffuse input is the flux
obtained with zero upwelling at canopy top. The red-edge atmospheric band
12850–16000 cm⁻¹ spans about 625–778 nm and can be split at 700 and 730 nm.
Its absorbing g-points sample wavelengths at or beyond 687 nm. The within-band
shape thus differs between g-points, and a common surface reference across
g-points and between the unreflected direct and diffuse streams is an
approximation.

`apar_by_subband[j, layer, column]` and `incident_by_subband[j, column]`
include the incident-flux weight and are reported in W m⁻². Summing the
intervals of one parent recovers `apar_by_band` and `incident_by_band` to
rounding. Use `par_subband_weights` for `compute_canopy_radiation!` when
configured. For the red-edge split, the selector is `[1, 0, 0]`. It applies
to `fAPAR` and to `green_apar`. With a layout, `green_apar` is the layer's
PAR absorbed by chlorophyll plus the carotenoid contribution weighted by
`η_car`, in W m⁻². Photon conversion remains with the host. As with band diagnostics,
the interval diagnostics use native solver fluxes before any optional metric
scaling applied to the broadband profiles.

The CPU solver supports layouts. CUDA rejects a configured layout.
