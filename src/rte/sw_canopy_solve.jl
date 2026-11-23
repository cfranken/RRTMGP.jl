using ..Canopy:
    CanopyState,
    fill_canopy_sw_optics!,
    canopy_layer_coeffs,
    accumulate_canopy_band!

"""
    rte_sw_2stream!(op, src_sw, bcs_sw, flux, solar_frac, igpt, n_gpt, ibnd, nlev, gcol, canopy)

Canopy-aware two-stream solver for the shortwave problem.

Identical to the standard `rte_sw_2stream!` except that layers `1:ncanlay` use
`canopy_layer_coeffs` with separate diffuse and direct geometry, while layers
above the canopy use the standard `sw_2stream_coeffs`.
"""
function rte_sw_2stream!(
    (; τ, ssa, g)::TwoStream,
    (; albedo, src)::SourceSW2Str,
    bcs_sw::SwBCs,
    (; flux_up, flux_dn, flux_dn_dir)::FluxSW,
    solar_frac::FT,
    igpt::Int,
    n_gpt::Int,
    ibnd::Int,
    nlev::Int,
    gcol::Int,
    canopy::CanopyState,
    canopy_coefficients = nothing,
) where {FT}
    nlay = nlev - 1
    ncanlay = canopy.ncanlay
    @inbounds begin
        mu0 = bcs_sw.cos_zenith[gcol]
        mu_path = max(mu0, eps(FT))
        beam = bcs_sw.toa_flux[gcol]*solar_frac*max(mu0, zero(FT))
        flux_dn_dir[nlev, gcol] = beam
        for layer in nlay:-1:1
            beam *= exp(-τ[layer, gcol]/mu_path)
            flux_dn_dir[layer, gcol] = beam
        end
        diffuse =
            isnothing(bcs_sw.inc_flux_diffuse) ? zero(FT) :
            bcs_sw.inc_flux_diffuse[gcol, igpt]
        flux_dn[nlev, gcol] = diffuse
        albedo[1, gcol] = bcs_sw.sfc_alb_diffuse[ibnd, gcol]
        src[1, gcol] = beam*bcs_sw.sfc_alb_direct[ibnd, gcol]
        for layer in 1:nlay
            u, d, _, r, t =
                layer<=ncanlay ?
                (isnothing(canopy_coefficients) ?
                 canopy_layer_coeffs(canopy, layer, ibnd, gcol, mu0) :
                 canopy_coefficients[layer, ibnd, gcol]) :
                sw_2stream_coeffs(
                    τ[layer, gcol],
                    ssa[layer, gcol],
                    g[layer, gcol],
                    mu_path,
                )
            denominator = inv(one(FT)-r*albedo[layer, gcol])
            incident_beam = flux_dn_dir[layer + 1, gcol]
            albedo[layer + 1, gcol] = r+t*t*albedo[layer, gcol]*denominator
            src[layer + 1, gcol] =
                u*incident_beam+t *
                                denominator *
                                (
                                    src[layer, gcol]+albedo[layer, gcol]*d*incident_beam
                                )
        end
        flux_up[nlev, gcol] = diffuse*albedo[nlev, gcol]+src[nlev, gcol]
        flux_dn[nlev, gcol] += flux_dn_dir[nlev, gcol]
        for layer in nlay:-1:1
            _, d, _, r, t =
                layer<=ncanlay ?
                (isnothing(canopy_coefficients) ?
                 canopy_layer_coeffs(canopy, layer, ibnd, gcol, mu0) :
                 canopy_coefficients[layer, ibnd, gcol]) :
                sw_2stream_coeffs(
                    τ[layer, gcol],
                    ssa[layer, gcol],
                    g[layer, gcol],
                    mu_path,
                )
            diffuse =
                (t*diffuse+r*src[layer, gcol]+d*flux_dn_dir[layer + 1, gcol]) /
                (one(FT)-r*albedo[layer, gcol])
            flux_up[layer, gcol] = diffuse*albedo[layer, gcol]+src[layer, gcol]
            flux_dn[layer, gcol] = diffuse+flux_dn_dir[layer, gcol]
        end
    end
    return nothing
end

include("sw_canopy_subbands.jl")

function check_canopy_sw_dimensions(canopy, bcs, nbnd, ncol, ::Type{FT}) where {FT}
    layout = canopy.sw_layout
    Canopy.check_sw_layout(layout, nbnd, FT)
    nsw = isnothing(layout) ? nbnd : length(layout.weights)
    for name in (
        :leaf_r, :leaf_t, :beta_dir, :beta_diffuse, :soil_alb_direct, :soil_alb_diffuse,
        :f_cab_band, :f_car_band,
    )
        size(getfield(canopy, name)) == (nsw, ncol) ||
            throw(DimensionMismatch("canopy.$name must have size ($nsw, $ncol)"))
    end
    for name in (:sfc_alb_direct, :sfc_alb_diffuse)
        size(getfield(bcs, name)) == (nsw, ncol) ||
            throw(DimensionMismatch("bcs.$name must have size ($nsw, $ncol)"))
    end
    size(canopy.lai_layer) == (canopy.ncanlay, ncol) ||
        throw(DimensionMismatch("Canopy LAI must have one row per layer and one column per atmospheric column"))
    size(canopy.G_dir) == size(canopy.G_hemi) == (ncol,) ||
        throw(DimensionMismatch("Canopy geometry must have one value per atmospheric column"))
    return nothing
end

"""
    rte_sw_2stream_canopy_solve!(device, flux, flux_sw, op_atm, op_exp, bcs_sw, src_sw, as, lookup_sw, lookup_sw_cld, lookup_sw_aero, canopy)

CPU dispatch for the coupled atmosphere-canopy shortwave 2-stream solver.

For each g-point and column:
1. Computes atmospheric optical properties via `compute_optical_props!`
2. Fills expanded column (atmosphere + canopy) via `fill_canopy_sw_optics!`
3. Solves using canopy-aware `rte_sw_2stream!` with `beta_dir` dispatch
"""
function rte_sw_2stream_canopy_solve!(
    device::ClimaComms.AbstractCPUDevice,
    flux::FluxSW,
    flux_sw::FluxSW,
    op_atm::TwoStream,
    op_exp::TwoStream,
    bcs_sw::SwBCs,
    src_sw::SourceSW2Str,
    as::AtmosphericState,
    lookup_sw::LookUpSW,
    lookup_sw_cld::Union{LookUpCld, Nothing},
    lookup_sw_aero::Union{LookUpAerosolMerra, Nothing},
    canopy::CanopyState,
    rad_output::Union{CanopyRadiationOutput, Nothing} = nothing,
)
    nlay_atm, ncol = AtmosphericStates.get_dims(as)
    ncanlay = canopy.ncanlay
    nlay_total = nlay_atm + ncanlay
    nlev_total = nlay_total + 1
    n_gpt = length(lookup_sw.solar_src_scaled)
    FT = eltype(flux.flux_up)
    check_canopy_sw_dimensions(canopy, bcs_sw, LookUpTables.get_n_bnd(lookup_sw), ncol, FT)
    subbands = isnothing(canopy.sw_layout) ? nothing : prepare_canopy_subbands(device, canopy, bcs_sw, FT)
    @inbounds begin
        (; cloud_state, aerosol_state) = as
        bld_cld_mask = cloud_state isa CloudState
        flux_up_sw = flux_sw.flux_up
        flux_dn_sw = flux_sw.flux_dn
        flux_dn_dir_sw = flux_sw.flux_dn_dir
        flux_net_sw = flux_sw.flux_net
        (; flux_up, flux_dn, flux_dn_dir) = flux
        cos_zenith = bcs_sw.cos_zenith
        if aerosol_state isa AerosolState
            ClimaComms.@threaded device for gcol in 1:ncol
                Optics.compute_aero_mask!(
                    view(aerosol_state.aero_mask, :, gcol),
                    view(aerosol_state.aero_mass, :, :, gcol),
                )
            end
        end
        for igpt in 1:n_gpt
            ClimaComms.@threaded device for gcol in 1:ncol
                bld_cld_mask && Optics.build_cloud_mask!(
                    view(cloud_state.mask_sw, :, gcol),
                    view(cloud_state.cld_frac, :, gcol),
                    cloud_state.mask_type,
                )
                # Compute atmospheric optical properties
                compute_optical_props!(
                    op_atm,
                    as,
                    gcol,
                    igpt,
                    lookup_sw,
                    lookup_sw_cld,
                    lookup_sw_aero,
                )
                if cos_zenith[gcol] > 0 || !isnothing(bcs_sw.inc_flux_diffuse)
                    solar_frac = lookup_sw.solar_src_scaled[igpt]
                    ibnd = lookup_sw.band_data.major_gpt2bnd[igpt]
                    if isnothing(canopy.sw_layout)
                        # Preserve the original sweep and accumulation for the unsplit solve.
                        fill_canopy_sw_optics!(
                            op_exp, op_atm, canopy, ibnd, gcol, nlay_atm,
                        )
                        rte_sw_2stream!(
                            op_exp, src_sw, bcs_sw, flux, solar_frac, igpt,
                            n_gpt, ibnd, nlev_total, gcol, canopy,
                        )
                    else
                        solve_canopy_subbands!(
                            op_atm, op_exp, src_sw, bcs_sw, flux, solar_frac,
                            igpt, n_gpt, ibnd, nlay_atm, gcol, canopy, subbands, rad_output,
                        )
                    end
                    # Accumulate fluxes
                    if igpt == 1
                        map!(
                            x -> x,
                            view(flux_up_sw, :, gcol),
                            view(flux_up, :, gcol),
                        )
                        map!(
                            x -> x,
                            view(flux_dn_sw, :, gcol),
                            view(flux_dn, :, gcol),
                        )
                        map!(
                            x -> x,
                            view(flux_dn_dir_sw, :, gcol),
                            view(flux_dn_dir, :, gcol),
                        )
                    else
                        for ilev in 1:nlev_total
                            @inbounds flux_up_sw[ilev, gcol] +=
                                flux_up[ilev, gcol]
                            @inbounds flux_dn_sw[ilev, gcol] +=
                                flux_dn[ilev, gcol]
                        end
                        @inbounds for level in 1:nlev_total
                            flux_dn_dir_sw[level, gcol] +=
                                flux_dn_dir[level, gcol]
                        end
                    end
                    # Per-band APAR accumulation for fAPAR/green-APAR diagnostics
                    if !isnothing(rad_output)
                        accumulate_canopy_band!(
                            rad_output,
                            flux,
                            ibnd,
                            gcol,
                            ncanlay,
                        )
                    end
                else
                    set_flux_to_zero!(flux_sw, gcol)
                end
            end
        end

        ClimaComms.@threaded device for gcol in 1:ncol
            if cos_zenith[gcol] > 0 || !isnothing(bcs_sw.inc_flux_diffuse)
                for ilev in 1:nlev_total
                    flux_net_sw[ilev, gcol] =
                        flux_up_sw[ilev, gcol] - flux_dn_sw[ilev, gcol]
                end
            end
        end
    end
    return nothing
end
