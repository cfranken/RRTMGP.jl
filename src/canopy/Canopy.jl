module Canopy

using Adapt
using DocStringExtensions
import ClimaComms

import ..RRTMGPGridParams
import ..Parameters as RP
using ..Sources
using ..Optics

include("two_stream_coefficients.jl")

export TwoStreamNumerics,
    canopy_layer_coeffs,
    CanopySubbandLayout,
    CanopyState,
    CanopyRadiationOutput,
    canopy_2stream_props,
    canopy_sw_2stream_coeffs,
    compute_beta_dir,
    planck_interp,
    fill_canopy_sw_optics!,
    compute_canopy_radiation!

# Own the layout data and expose only read access through the array interface.
struct LayoutVector{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(v::LayoutVector) = size(getfield(v, :data))
Base.IndexStyle(::Type{<:LayoutVector}) = IndexLinear()
@inline Base.getindex(v::LayoutVector, i::Int) = getfield(v, :data)[i]
Base.getproperty(::LayoutVector, ::Symbol) = throw(ArgumentError("Canopy layout arrays are read-only"))

"""
    CanopySubbandLayout(parent_band, weights; nbnd_sw)

Assign each canopy shortwave interval to an atmospheric band. Supply parent
indices in nondecreasing order, with at least one interval for every band
from 1 through `nbnd_sw`. Each band's weights are finite, nonnegative shares
of incident flux that sum to one to rounding. Use the floating-point type of
the canopy grid. The constructor copies and normalizes its inputs. The stored
arrays are read-only.
"""
struct CanopySubbandLayout{FT <: AbstractFloat}
    parent_band::LayoutVector{Int}
    weights::LayoutVector{FT}
    band_intervals::LayoutVector{UnitRange{Int}}

    function CanopySubbandLayout(
        parent_band::AbstractVector{<:Integer},
        weights::AbstractVector{FT};
        nbnd_sw::Int,
    ) where {FT <: AbstractFloat}
        nbnd_sw > 0 || throw(ArgumentError("nbnd_sw must be positive"))
        length(parent_band) == length(weights) ||
            throw(DimensionMismatch("One weight per shortwave interval is required"))
        parents = Vector{Int}(parent_band)
        shares = Vector{FT}(weights)
        issorted(parents) ||
            throw(ArgumentError("Sort canopy intervals by parent band"))
        all(w -> isfinite(w) && w >= zero(FT), shares) ||
            throw(ArgumentError("Canopy interval weights must be finite and nonnegative"))

        ranges = [searchsorted(parents, band) for band in 1:nbnd_sw]
        all(r -> !isempty(r), ranges) && first(parents) == 1 && last(parents) == nbnd_sw ||
            throw(ArgumentError("Canopy intervals must cover exactly the atmospheric bands 1:nbnd_sw"))
        AT = promote_type(FT, Float64)
        for range in ranges
            total = sum(AT, @view shares[range])
            tolerance = min(max(16, length(range))*eps(FT), sqrt(eps(FT)))
            abs(total - one(AT)) <= tolerance ||
                throw(ArgumentError("Canopy interval weights must sum to one in each atmospheric band"))
            @views shares[range] ./= total
        end
        return new{FT}(LayoutVector(parents), LayoutVector(shares), LayoutVector(ranges))
    end
end

function check_sw_layout(layout, nbnd_sw, ::Type{FT}) where {FT}
    isnothing(layout) && return nothing
    layout isa CanopySubbandLayout{FT} ||
        throw(ArgumentError("Canopy interval weights must use the grid's floating-point type"))
    length(layout.band_intervals) == nbnd_sw ||
        throw(DimensionMismatch("Canopy layout and atmospheric band count differ"))
    return nothing
end

"""
    CanopyState{FT, V1, V2, V2B, L}

State container for canopy radiative transfer within an expanded atmospheric column.

Canopy layers sit below the atmospheric layers (index 1 = soil surface).
All arrays are allocated on the appropriate device via `RRTMGPGridParams`.

# Fields
$(DocStringExtensions.FIELDS)
"""
struct CanopyState{FT, V1, V2, V2B, L}
    "number of canopy sublayers"
    ncanlay::Int
    "optional canopy shortwave interval layout"
    sw_layout::L
    "LAI per sublayer (ncanlay, ncol)"
    lai_layer::V2
    "leaf reflectance by shortwave interval, or by band with no layout"
    leaf_r::V2B
    "leaf transmittance by shortwave interval, or by band with no layout"
    leaf_t::V2B
    "LW leaf single-scattering albedo per band (nbnd_lw, ncol)"
    leaf_omega_lw::V2B
    "Ross G-function at cos(SZA) per column (ncol)"
    G_dir::V1
    "hemispheric-mean G per column (ncol)"
    G_hemi::V1
    "direct-beam backscatter fraction on the same grid as leaf reflectance"
    beta_dir::V2B
    "diffuse hemispheric backscatter fraction on the same grid as leaf reflectance"
    beta_diffuse::V2B
    "typed thin-slab numerical controls"
    numerics::TwoStreamNumerics{FT}
    "canopy level temperatures, bottom to top (ncanlay+1, ncol)"
    t_canopy_lev::V2
    "soil direct albedo on the same grid as leaf reflectance"
    soil_alb_direct::V2B
    "soil diffuse albedo on the same grid as leaf reflectance"
    soil_alb_diffuse::V2B
    "soil emissivity per LW band (nbnd_lw, ncol)"
    soil_emis::V2B
    "soil surface temperature (ncol)"
    t_soil::V1
    "chlorophyll absorption fraction on the same grid as leaf reflectance"
    f_cab_band::V2B
    "carotenoid absorption fraction on the same grid as leaf reflectance"
    f_car_band::V2B
end
Adapt.@adapt_structure CanopyState

"""
    CanopyState(grid_params::RRTMGPGridParams; ncanlay, nbnd_sw, nbnd_lw, sw_layout=nothing)

Construct a `CanopyState` with all arrays allocated on the correct device.
Arrays are initialized to zero and must be filled by the user before solving.
`nbnd_sw` always counts atmospheric bands. With a `CanopySubbandLayout`,
each shortwave optics array has one row per interval in layout order.
"""
function CanopyState(
    grid_params::RRTMGPGridParams;
    ncanlay::Int,
    nbnd_sw::Int,
    nbnd_lw::Int,
    numerics = TwoStreamNumerics(eltype(grid_params)),
    sw_layout = nothing,
)
    DA = ClimaComms.array_type(grid_params)
    FT = eltype(grid_params)
    ncol = grid_params.ncol
    check_sw_layout(sw_layout, nbnd_sw, FT)
    nsw = isnothing(sw_layout) ? nbnd_sw : length(sw_layout.weights)

    lai_layer = DA{FT, 2}(zeros(FT, ncanlay, ncol))
    leaf_r = DA{FT, 2}(zeros(FT, nsw, ncol))
    leaf_t = DA{FT, 2}(zeros(FT, nsw, ncol))
    leaf_omega_lw = DA{FT, 2}(zeros(FT, nbnd_lw, ncol))
    G_dir = DA{FT, 1}(zeros(FT, ncol))
    G_hemi = DA{FT, 1}(zeros(FT, ncol))
    beta_dir = DA{FT, 2}(zeros(FT, nsw, ncol))
    beta_diffuse = similar(beta_dir)
    fill!(beta_diffuse, zero(FT))
    t_canopy_lev = DA{FT, 2}(zeros(FT, ncanlay + 1, ncol))
    soil_alb_direct = DA{FT, 2}(zeros(FT, nsw, ncol))
    soil_alb_diffuse = DA{FT, 2}(zeros(FT, nsw, ncol))
    soil_emis = DA{FT, 2}(zeros(FT, nbnd_lw, ncol))
    t_soil = DA{FT, 1}(zeros(FT, ncol))
    f_cab_band = DA{FT, 2}(zeros(FT, nsw, ncol))
    f_car_band = DA{FT, 2}(zeros(FT, nsw, ncol))

    return CanopyState{FT, typeof(G_dir), typeof(lai_layer), typeof(leaf_r), typeof(sw_layout)}(
        ncanlay,
        sw_layout,
        lai_layer,
        leaf_r,
        leaf_t,
        leaf_omega_lw,
        G_dir,
        G_hemi,
        beta_dir,
        beta_diffuse,
        numerics,
        t_canopy_lev,
        soil_alb_direct,
        soil_alb_diffuse,
        soil_emis,
        t_soil,
        f_cab_band,
        f_car_band,
    )
end

using ..Fluxes

include("canopy_utils.jl")
include("canopy_optics.jl")
include("canopy_diagnostics.jl")

# Stubs for extension functions (implemented in RRTMGPCanopyOpticsExt)
"""
    fill_leaf_optics!(canopy, leaf, opti, bnd_lims_wn)

Band-average PROSPECT leaf R/T onto RRTMGP bands. Requires `CanopyOptics.jl`.
"""
function fill_leaf_optics! end

"""
    fill_G!(canopy, ld, cos_zenith)

Fill G_dir and G_hemi from a leaf angle distribution. Requires `CanopyOptics.jl`.
"""
function fill_G! end

"""
    fill_beta_dir!(canopy, ld, cos_zenith; nθ=90, nφ=360)

Precompute directional backscatter per band. Requires `CanopyOptics.jl`.
"""
function fill_beta_dir! end

end # module
