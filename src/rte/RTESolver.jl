module RTESolver

import ClimaComms
using Adapt

using ..AngularDiscretizations
using ..Vmrs
using ..AtmosphericStates
using ..Fluxes
using ..BCs
using ..Sources
using ..RTE
using ..Optics
using ..LookUpTables
using ..Canopy

# Public API:
#   - `solve_lw!`, `solve_sw!`: high-level solvers for the atm-only and
#     atm+canopy-SW RTEs already shipped with RRTMGP.
#   - `rte_lw_2stream!`: the generic per-g-point longwave two-stream kernel.
#     Exported so downstream canopy/land packages can run their own
#     expanded-column LW with externally-assembled τ/ssa/g and Planck
#     sources (see CanopyColumn.jl for the canonical example).
export solve_lw!, solve_sw!, rte_lw_2stream!

include("longwave1scalar.jl")
include("longwave2stream.jl")
include("shortwave1scalar.jl")
include("shortwave2stream.jl")
include("sw_canopy_solve.jl")
# lw_canopy_solve.jl removed — canopy LW assembly lives in downstream packages


"""
    solve_lw!((; context, flux, src, bcs, op)::NoScatLWRTE, as::GrayAtmosphericState, metric_scaling::M = nothing)

Non-scattering RTE solver for the longwave problem, using gray optics. 
Additionally, takes an optional argument `metric_scaling` which scales the resultant fluxes by the 
corresponding factor to account for column expansion in `deep-atmosphere` configurations.
"""
function solve_lw!(
    (; context, flux, src, bcs, op, angle_disc)::NoScatLWRTE,
    as::GrayAtmosphericState,
    metric_scaling::M = nothing,
) where {M}
    rte_lw_noscat_solve!(context.device, flux, src, bcs, op, angle_disc, as)
    apply_metric_scaling!(flux, metric_scaling)
end

"""
    solve_lw!((; context, flux, src, bcs, op)::TwoStreamLWRTE, as::GrayAtmosphericState, metric_scaling::M = nothing)

`Two Stream` RTE solver for the longwave problem, using gray optics.
Additionally, takes an optional argument `metric_scaling` which scales the resultant fluxes by the 
corresponding factor to account for column expansion in `deep-atmosphere` configurations.
"""
function solve_lw!(
    (; context, flux, src, bcs, op)::TwoStreamLWRTE,
    as::GrayAtmosphericState,
    metric_scaling::M = nothing,
) where {M}
    rte_lw_2stream_solve!(context.device, flux, src, bcs, op, as)
    apply_metric_scaling!(flux, metric_scaling)
end

"""
    solve_lw!(
        (; context, fluxb, flux, src, bcs, op)::NoScatLWRTE,
        as::AtmosphericState,
        lookup_lw::LookUpLW,
        lookup_lw_cld::Union{LookUpCld, Nothing},
        lookup_lw_aero::Union{LookUpAerosolMerra, Nothing},
        metric_scaling = nothing
    )

Non-scattering RTE solver for the longwave problem, using RRTMGP optics.
Additionally, takes an optional argument `metric_scaling` which scales the resultant fluxes by the 
corresponding factor to account for column expansion in `deep-atmosphere` configurations.
"""
function solve_lw!(
    (; context, fluxb, flux, src, bcs, op, angle_disc)::NoScatLWRTE,
    as::AtmosphericState,
    lookup_lw::LookUpLW,
    lookup_lw_cld::Union{LookUpCld, Nothing} = nothing,
    lookup_lw_aero::Union{LookUpAerosolMerra, Nothing} = nothing,
    metric_scaling::M = nothing,
) where {M}
    rte_lw_noscat_solve!(
        context.device,
        fluxb,
        flux,
        src,
        bcs,
        op,
        angle_disc,
        as,
        lookup_lw,
        lookup_lw_cld,
        lookup_lw_aero,
    )
    apply_metric_scaling!(flux, metric_scaling)
end

"""
    solve_lw!(
        (; context, fluxb, flux, src, bcs, op)::TwoStreamLWRTE,
        as::AtmosphericState,
        lookup_lw::LookUpLW,
        lookup_lw_cld::Union{LookUpCld, Nothing},
        lookup_lw_aero::Union{LookUpAerosolMerra, Nothing},
        metric_scaling = nothing
    )

`Two Stream` RTE solver for the longwave problem, using RRTMGP optics.
Additionally, takes an optional argument `metric_scaling` which scales the resultant fluxes by the 
corresponding factor to account for column expansion in `deep-atmosphere` configurations.
"""
function solve_lw!(
    (; context, fluxb, flux, src, bcs, op)::TwoStreamLWRTE,
    as::AtmosphericState,
    lookup_lw::LookUpLW,
    lookup_lw_cld::Union{LookUpCld, Nothing} = nothing,
    lookup_lw_aero::Union{LookUpAerosolMerra, Nothing} = nothing,
    metric_scaling::M = nothing,
) where {M}
    rte_lw_2stream_solve!(
        context.device,
        fluxb,
        flux,
        src,
        bcs,
        op,
        as,
        lookup_lw,
        lookup_lw_cld,
        lookup_lw_aero,
    )
    apply_metric_scaling!(flux, metric_scaling)
end

"""
    solve_sw!((; context, flux, bcs, op)::NoScatSWRTE, as::GrayAtmosphericState)

Non-scattering RTE solver for the shortwave problem, using gray optics.
Additionally, takes an optional argument `metric_scaling` which scales the resultant fluxes by the 
corresponding factor to account for column expansion in `deep-atmosphere` configurations.
"""
function solve_sw!(
    (; context, flux, bcs, op)::NoScatSWRTE,
    as::GrayAtmosphericState,
    metric_scaling::M = nothing,
) where {M}
    rte_sw_noscat_solve!(context.device, flux, op, bcs, as) # non-scattering solver, gray optics
    apply_metric_scaling!(flux, metric_scaling)
end

"""
    solve_sw!((; context, flux, src, bcs, op)::TwoStreamSWRTE, as::GrayAtmosphericState, metric_scaling = nothing)

`Two Stream` RTE solver for the shortwave problem, using gray optics.
Additionally, takes an optional argument `metric_scaling` which scales the resultant fluxes by the 
corresponding factor to account for column expansion in `deep-atmosphere` configurations.
"""
function solve_sw!(
    (; context, flux, src, bcs, op)::TwoStreamSWRTE,
    as::GrayAtmosphericState,
    metric_scaling::M = nothing,
) where {M}
    rte_sw_2stream_solve!(context.device, flux, op, bcs, src, as)
    apply_metric_scaling!(flux, metric_scaling)
end

"""
    solve_sw!(
        (; context, fluxb, flux, bcs, op)::NoScatSWRTE,
        as::AtmosphericState,
        lookup_sw::LookUpSW,
        metric_scaling = nothing,
    )

Non-scattering RTE solver for the shortwave problem, using RRTMGP optics.
Additionally, takes an optional argument `metric_scaling` which scales the resultant fluxes by the 
corresponding factor to account for column expansion in `deep-atmosphere` configurations.
"""
function solve_sw!(
    (; context, fluxb, flux, bcs, op)::NoScatSWRTE,
    as::AtmosphericState,
    lookup_sw::LookUpSW,
    metric_scaling::M = nothing,
) where {M}
    rte_sw_noscat_solve!(context.device, fluxb, flux, op, bcs, as, lookup_sw)
    apply_metric_scaling!(flux, metric_scaling)
end

"""
    solve_sw!(
        (; context, fluxb, flux, src, bcs, op)::TwoStreamSWRTE,
        as::AtmosphericState,
        lookup_sw::LookUpSW,
        lookup_sw_cld::Union{LookUpCld, Nothing},
        lookup_sw_aero::Union{LookUpAerosolMerra, Nothing},
        metric_scaling = nothing
    )

`Two Stream` RTE solver for the shortwave problem, using RRTMGP optics.
Additionally, takes an optional argument `metric_scaling` which scales the resultant fluxes by the 
corresponding factor to account for column expansion in `deep-atmosphere` configurations.
"""
function solve_sw!(
    (; context, fluxb, flux, src, bcs, op)::TwoStreamSWRTE,
    as::AtmosphericState,
    lookup_sw::LookUpSW,
    lookup_sw_cld::Union{LookUpCld, Nothing} = nothing,
    lookup_sw_aero::Union{LookUpAerosolMerra, Nothing} = nothing,
    metric_scaling::M = nothing,
) where {M}
    rte_sw_2stream_solve!(
        context.device,
        fluxb,
        flux,
        op,
        bcs,
        src,
        as,
        lookup_sw,
        lookup_sw_cld,
        lookup_sw_aero,
    )
    apply_metric_scaling!(flux, metric_scaling)
end

"""
    solve_sw!(canopy_rte::TwoStreamSWCanopyRTE, as, lookup_sw, ...)

`Two Stream` RTE solver for the shortwave problem with coupled canopy.

Uses physically-computed `beta_dir` for canopy layers and standard PIFM
coefficients for atmospheric layers.
"""
function solve_sw!(
    (;
        context,
        op_atm,
        op_exp,
        src_exp,
        bcs,
        fluxb,
        flux,
        canopy,
    )::TwoStreamSWCanopyRTE,
    as::AtmosphericState,
    lookup_sw::LookUpSW,
    lookup_sw_cld::Union{LookUpCld, Nothing} = nothing,
    lookup_sw_aero::Union{LookUpAerosolMerra, Nothing} = nothing,
    metric_scaling::M = nothing;
    rad_output::Union{CanopyRadiationOutput, Nothing} = nothing,
) where {M}
    layout = canopy.sw_layout
    nbnd_sw = LookUpTables.get_n_bnd(lookup_sw)
    if !isnothing(rad_output)
        Canopy.check_canopy_output_layout(rad_output, canopy)
        _, ncol = AtmosphericStates.get_dims(as)
        ncanlay = canopy.ncanlay
        size(rad_output.apar_by_band) == (nbnd_sw, ncanlay, ncol) &&
            size(rad_output.incident_by_band) == (nbnd_sw, ncol) ||
            throw(DimensionMismatch("Radiation output and atmospheric band dimensions differ"))
        if !isnothing(layout)
            nsw = length(layout.weights)
            size(rad_output.apar_by_subband) == (nsw, ncanlay, ncol) &&
                size(rad_output.incident_by_subband) == (nsw, ncol) ||
                throw(DimensionMismatch("Radiation output and canopy interval dimensions differ"))
            fill!(rad_output.apar_by_subband, zero(eltype(rad_output.apar_by_subband)))
            fill!(rad_output.incident_by_subband, zero(eltype(rad_output.incident_by_subband)))
        end
        fill!(rad_output.apar_by_band, zero(eltype(rad_output.apar_by_band)))
        fill!(
            rad_output.incident_by_band,
            zero(eltype(rad_output.incident_by_band)),
        )
    end
    rte_sw_2stream_canopy_solve!(
        context.device,
        fluxb,
        flux,
        op_atm,
        op_exp,
        bcs,
        src_exp,
        as,
        lookup_sw,
        lookup_sw_cld,
        lookup_sw_aero,
        canopy,
        rad_output,
    )
    apply_metric_scaling!(flux, metric_scaling)
end

# `solve_lw!(::TwoStreamLWCanopyRTE, ...)` has been removed. Downstream
# canopy packages should call the generic `rte_lw_2stream!` kernel
# directly with their own assembled τ/ssa/g, Planck level sources, and
# surface source.

end
