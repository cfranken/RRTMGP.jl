"""
    CanopyRadiationOutput

Diagnostic output for canopy radiation absorption, fAPAR, and green-APAR.

# Fields
$(DocStringExtensions.FIELDS)
"""
struct CanopyRadiationOutput{FT, V1, V2, V3, L, S3, S2}
    "SW absorbed per canopy layer — total (ncanlay, ncol)"
    apar::V2
    "SW absorbed per canopy layer per band (nbnd_sw, ncanlay, ncol)"
    apar_by_band::V3
    "downward canopy-top incident flux per band (nbnd_sw,ncol)"
    incident_by_band::V2
    "optional layout matching the canopy state"
    sw_layout::L
    "weighted SW absorbed per interval and layer (ninterval, ncanlay, ncol), or nothing"
    apar_by_subband::S3
    "weighted downward canopy-top incident flux (ninterval, ncol), or nothing"
    incident_by_subband::S2
    "explicit PAR weights in band or interval order; NaN means unconfigured"
    par_weights::V1
    "LW net absorbed per canopy layer (ncanlay, ncol)"
    lw_absorbed::V2
    "fAPAR: fraction of incoming PAR absorbed by canopy (ncol)"
    fAPAR::V1
    "pigment-weighted absorbed energy per canopy layer (ncanlay, ncol), restricted to PAR with a layout"
    green_apar::V2
    "carotenoid energy transfer efficiency [0-1]"
    η_car::FT
end
Adapt.@adapt_structure CanopyRadiationOutput

"""
    CanopyRadiationOutput(grid_params; ncanlay, nbnd_sw, η_car=0.0,
                          sw_layout=nothing, par_band_weights=nothing, par_subband_weights=nothing)

Construct a `CanopyRadiationOutput` with arrays allocated on the correct device.
With a layout, band arrays retain atmospheric dimensions and interval arrays
report their contributions in W m⁻², including the incident-flux share.
Supply `par_subband_weights` for interval-resolved PAR diagnostics, or
`par_band_weights` for the default band-resolved diagnostics.
"""
function CanopyRadiationOutput(
    grid_params::RRTMGPGridParams;
    ncanlay::Int,
    nbnd_sw::Int,
    η_car = nothing,
    par_band_weights = nothing,
    sw_layout = nothing,
    par_subband_weights = nothing,
)
    DA = ClimaComms.array_type(grid_params)
    FT = eltype(grid_params)
    ncol = grid_params.ncol
    check_sw_layout(sw_layout, nbnd_sw, FT)

    η = isnothing(η_car) ? FT(0) : FT(η_car)
    apar = DA{FT, 2}(zeros(FT, ncanlay, ncol))
    apar_by_band = DA{FT, 3}(zeros(FT, nbnd_sw, ncanlay, ncol))
    incident_by_band = DA{FT, 2}(zeros(FT, nbnd_sw, ncol))
    if isnothing(sw_layout)
        isnothing(par_subband_weights) ||
            throw(ArgumentError("PAR interval weights require a canopy subband layout"))
        apar_by_subband = incident_by_subband = nothing
        nsw = nbnd_sw
        weights = par_band_weights
    else
        isnothing(par_band_weights) ||
            throw(ArgumentError("Supply par_subband_weights with a canopy subband layout"))
        nsw = length(sw_layout.weights)
        apar_by_subband = DA{FT, 3}(zeros(FT, nsw, ncanlay, ncol))
        incident_by_subband = DA{FT, 2}(zeros(FT, nsw, ncol))
        weights = par_subband_weights
    end
    par_weights = DA{FT, 1}(
        isnothing(weights) ? fill(FT(NaN), nsw) : FT.(weights),
    )
    length(par_weights) == nsw ||
        throw(DimensionMismatch("One PAR weight per canopy shortwave optics row is required"))
    lw_absorbed = DA{FT, 2}(zeros(FT, ncanlay, ncol))
    fAPAR = DA{FT, 1}(zeros(FT, ncol))
    green_apar = DA{FT, 2}(zeros(FT, ncanlay, ncol))

    return CanopyRadiationOutput{
        FT,
        typeof(fAPAR),
        typeof(apar),
        typeof(apar_by_band),
        typeof(sw_layout),
        typeof(apar_by_subband),
        typeof(incident_by_subband),
    }(
        apar,
        apar_by_band,
        incident_by_band,
        sw_layout,
        apar_by_subband,
        incident_by_subband,
        par_weights,
        lw_absorbed,
        fAPAR,
        green_apar,
        η,
    )
end

function check_canopy_output_layout(output::CanopyRadiationOutput, canopy::CanopyState)
    expected, actual = canopy.sw_layout, output.sw_layout
    expected === actual && return nothing
    if isnothing(expected) || isnothing(actual) || typeof(expected) !== typeof(actual) ||
       expected.parent_band != actual.parent_band || expected.weights != actual.weights
        throw(ArgumentError("Radiation output and canopy state must use the same shortwave layout"))
    end
    return nothing
end

"""
    compute_canopy_radiation!(output, flux_sw, flux_lw, canopy, nlay_atm, bnd_lims_wn)

Compute fAPAR and green-APAR from accumulated flux profiles.

`flux_sw` and `flux_lw` are the accumulated fluxes from the expanded-column solve.
`bnd_lims_wn` is retained for call compatibility. Explicit `output.par_weights`
select PAR bands or intervals. The denominator uses their downward flux at
canopy top. The stored absorption arrays contain energy fluxes in W m⁻².
With a layout, `green_apar` sums PAR-weighted interval absorption multiplied by
the chlorophyll fraction plus `η_car` times the carotenoid fraction. The
unsplit diagnostic retains its historical full-shortwave pigment weighting.
Photon conversion belongs to the host's spectral adapter.
"""
function compute_canopy_radiation!(
    output::CanopyRadiationOutput,
    flux_sw::FluxSW,
    flux_lw::Union{FluxLW, Nothing},
    canopy::CanopyState,
    nlay_atm::Int,
    bnd_lims_wn::AbstractMatrix,
)
    check_canopy_output_layout(output, canopy)
    weights = output.par_weights
    all(x->isfinite(x)&&zero(x)<=x<=one(x), weights) || throw(
        ArgumentError(
            "Supply explicit par_band_weights (or par_subband_weights for a layout) to CanopyRadiationOutput; band bounds alone do not determine PAR in a partially overlapping band",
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
    split = !isnothing(output.apar_by_subband)
    absorption = split ? output.apar_by_subband : output.apar_by_band
    incidence = split ? output.incident_by_subband : output.incident_by_band
    AT = split ? promote_type(FT, Float64) : FT
    absorbed, incoming = zero(AT), zero(AT)
    @inbounds for band in axes(absorption, 1)
        weight = AT(output.par_weights[band])
        incoming += weight*incidence[band, column]
        for layer in axes(absorption, 2)
            absorbed += weight*absorption[band, layer, column]
        end
    end
    return incoming>zero(AT) ? FT(absorbed/incoming) : zero(FT)
end

@inline function _canopy_green(output, canopy, index)
    layer, column = Tuple(index)
    FT = eltype(output.green_apar)
    split = !isnothing(output.apar_by_subband)
    absorption = split ? output.apar_by_subband : output.apar_by_band
    AT = split ? promote_type(FT, Float64) : FT
    green = zero(AT)
    for band in axes(absorption, 1)
        pigment_absorption =
            absorption[band, layer, column] * (
                canopy.f_cab_band[band, column]+output.η_car*canopy.f_car_band[
                    band,
                    column,
                ]
            )
        green += split ? AT(output.par_weights[band])*pigment_absorption : pigment_absorption
    end
    return FT(green)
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
