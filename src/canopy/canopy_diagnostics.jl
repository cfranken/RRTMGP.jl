"""
    CanopyRadiationOutput{FT, V1, V2, V3}

Diagnostic output for canopy radiation absorption, fAPAR, and green-APAR.

# Fields
$(DocStringExtensions.FIELDS)
"""
struct CanopyRadiationOutput{FT, V1, V2, V3}
    "SW absorbed per canopy layer — total (ncanlay, ncol)"
    apar::V2
    "SW absorbed per canopy layer per band (nbnd_sw, ncanlay, ncol)"
    apar_by_band::V3
    "downward canopy-top incident flux per band (nbnd_sw,ncol)"
    incident_by_band::V2
    "explicit PAR weight for each band (nbnd_sw); NaN means unconfigured"
    par_weights::V1
    "LW net absorbed per canopy layer (ncanlay, ncol)"
    lw_absorbed::V2
    "fAPAR: fraction of incoming PAR absorbed by canopy (ncol)"
    fAPAR::V1
    "green-APAR per canopy layer (ncanlay, ncol)"
    green_apar::V2
    "carotenoid energy transfer efficiency [0-1]"
    η_car::FT
end
Adapt.@adapt_structure CanopyRadiationOutput

"""
    CanopyRadiationOutput(grid_params; ncanlay, nbnd_sw, η_car=0.0)

Construct a `CanopyRadiationOutput` with arrays allocated on the correct device.
"""
function CanopyRadiationOutput(
    grid_params::RRTMGPGridParams;
    ncanlay::Int,
    nbnd_sw::Int,
    η_car = nothing,
    par_band_weights = nothing,
)
    DA = ClimaComms.array_type(grid_params)
    FT = eltype(grid_params)
    ncol = grid_params.ncol

    η = isnothing(η_car) ? FT(0) : FT(η_car)
    apar = DA{FT, 2}(zeros(FT, ncanlay, ncol))
    apar_by_band = DA{FT, 3}(zeros(FT, nbnd_sw, ncanlay, ncol))
    incident_by_band = DA{FT, 2}(zeros(FT, nbnd_sw, ncol))
    par_weights = DA{FT, 1}(
        isnothing(par_band_weights) ? fill(FT(NaN), nbnd_sw) :
        FT.(par_band_weights),
    )
    length(par_weights)==nbnd_sw ||
        throw(DimensionMismatch("One PAR weight per band is required"))
    lw_absorbed = DA{FT, 2}(zeros(FT, ncanlay, ncol))
    fAPAR = DA{FT, 1}(zeros(FT, ncol))
    green_apar = DA{FT, 2}(zeros(FT, ncanlay, ncol))

    return CanopyRadiationOutput{
        FT,
        typeof(fAPAR),
        typeof(apar),
        typeof(apar_by_band),
    }(
        apar,
        apar_by_band,
        incident_by_band,
        par_weights,
        lw_absorbed,
        fAPAR,
        green_apar,
        η,
    )
end

"""
    compute_canopy_radiation!(output, flux_sw, flux_lw, canopy, nlay_atm, bnd_lims_wn)

Compute fAPAR and green-APAR from accumulated flux profiles.

`flux_sw` and `flux_lw` are the accumulated fluxes from the expanded-column solve.
`bnd_lims_wn` is retained for call compatibility. Explicit `output.par_weights`
select PAR bands; partial-band weights are caller-supplied spectral assumptions.
The denominator uses per-band downward flux at canopy top, accumulated by the
solver in `incident_by_band`. Broadband flux cannot determine this denominator.
The stored `apar` and `apar_by_band` remain absorbed energy fluxes in W m^-2;
photon conversion belongs to the host's spectral adapter.
"""
function compute_canopy_radiation!(
    output::CanopyRadiationOutput,
    flux_sw::FluxSW,
    flux_lw::Union{FluxLW, Nothing},
    canopy::CanopyState,
    nlay_atm::Int,
    bnd_lims_wn::AbstractMatrix,
)
    weights = output.par_weights
    all(x->isfinite(x)&&zero(x)<=x<=one(x), weights) || throw(
        ArgumentError(
            "Supply explicit par_band_weights to CanopyRadiationOutput; band bounds alone do not determine PAR in a partially overlapping band",
        ),
    )
    output.apar .=
        _canopy_absorption.(Ref(flux_sw), CartesianIndices(output.apar))
    output.fAPAR .= _canopy_fapar.(Ref(output), axes(output.fAPAR, 1))
    output.green_apar .= _canopy_green.(
        Ref(output),
        Ref(canopy),
        CartesianIndices(output.green_apar),
    )
    if !isnothing(flux_lw)
        output.lw_absorbed .= _canopy_absorption.(
            Ref(flux_lw),
            CartesianIndices(output.lw_absorbed),
        )
    end
    return nothing
end

@inline function _canopy_absorption(flux, index)
    layer, column = Tuple(index)
    @inbounds return flux.flux_dn[layer + 1, column]+flux.flux_up[
        layer,
        column,
    ] - flux.flux_dn[layer, column]-flux.flux_up[layer + 1, column]
end

@inline function _canopy_fapar(output, column)
    FT = eltype(output.fAPAR)
    absorbed, incoming = zero(FT), zero(FT)
    @inbounds for band in axes(output.apar_by_band, 1)
        weight = output.par_weights[band]
        incoming += weight*output.incident_by_band[band, column]
        for layer in axes(output.apar_by_band, 2)
            absorbed += weight*output.apar_by_band[band, layer, column]
        end
    end
    return incoming>zero(FT) ? absorbed/incoming : zero(FT)
end

@inline function _canopy_green(output, canopy, index)
    layer, column = Tuple(index)
    FT = eltype(output.green_apar)
    green = zero(FT)
    @inbounds for band in axes(output.apar_by_band, 1)
        green +=
            output.apar_by_band[band, layer, column] * (
                canopy.f_cab_band[band, column]+output.η_car*canopy.f_car_band[
                    band,
                    column,
                ]
            )
    end
    return green
end

@inline function accumulate_canopy_band!(output, flux, band, column, ncanlay)
    @inbounds begin
        output.incident_by_band[band, column] +=
            flux.flux_dn[ncanlay + 1, column]
        for layer in 1:ncanlay
            output.apar_by_band[band, layer, column] +=
                flux.flux_dn[layer + 1, column]+flux.flux_up[layer, column] -
                flux.flux_dn[layer, column]-flux.flux_up[layer + 1, column]
        end
    end
    return nothing
end
