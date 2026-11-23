function prepare_canopy_subbands(device, canopy, bcs, ::Type{FT}) where {FT}
    ninterval, ncol = size(canopy.leaf_r)
    coefficients = Array{NTuple{5, FT}}(undef, canopy.ncanlay, ninterval, ncol)
    profiles = Matrix{NTuple{2, promote_type(FT, Float64)}}(undef, canopy.ncanlay, ncol)
    ClimaComms.@threaded device for column in 1:ncol
        mu = bcs.cos_zenith[column]
        if mu > 0 || !isnothing(bcs.inc_flux_diffuse)
            @inbounds for interval in 1:ninterval
                iszero(canopy.sw_layout.weights[interval]) && continue
                for layer in 1:canopy.ncanlay
                    coefficients[layer, interval, column] =
                        canopy_layer_coeffs(canopy, layer, interval, column, mu)
                end
            end
        end
    end
    return (; coefficients, profiles)
end

# The existing sweep can also handle an atmospheric band with a single
# canopy interval. Only the optics row and the interval diagnostics differ.
function solve_canopy_subbands!(
    op_atm, op_exp, src, bcs, flux, solar_frac, igpt, n_gpt, band, nlay_atm,
    column, canopy::CanopyState, workspace, output,
)
    layout = canopy.sw_layout
    intervals = layout.band_intervals[band]
    if length(intervals) == 1
        interval = first(intervals)
        nlev = nlay_atm + canopy.ncanlay + 1
        fill_canopy_sw_optics!(op_exp, op_atm, canopy, interval, column, nlay_atm)
        rte_sw_2stream!(
            op_exp, src, bcs, flux, solar_frac, igpt, n_gpt,
            interval, nlev, column, canopy, workspace.coefficients,
        )
        if !isnothing(output)
            @inbounds begin
                output.incident_by_subband[interval, column] +=
                    flux.flux_dn[canopy.ncanlay + 1, column]
                for layer in 1:canopy.ncanlay
                    output.apar_by_subband[interval, layer, column] +=
                        Canopy._canopy_absorption(flux, CartesianIndex(layer, column))
                end
            end
        end
    else
        rte_sw_subbands!(
            op_atm, src, bcs, flux, solar_frac, igpt, intervals, column, canopy, workspace, output,
        )
    end
    return nothing
end

# Add a layer to the region below it. Albedo is its linear diffuse response,
# and source is the upwelling due to direct-beam scattering in that region.
@inline function add_sw_layer!(albedo, source, beam, layer, column, coeffs)
    u, d, _, r, t = coeffs
    @inbounds begin
        a = albedo[layer, column]
        inverse = inv(one(a) - r*a)
        inc = beam[layer + 1, column]
        albedo[layer + 1, column] = r + t*t*a*inverse
        source[layer + 1, column] = u*inc + t*inverse*(source[layer, column] + a*d*inc)
    end
    return nothing
end

@inline function transmit_sw_diffuse(albedo, source, beam, layer, column, coeffs, diffuse)
    _, d, _, r, t = coeffs
    @inbounds return (t*diffuse + r*source[layer, column] + d*beam[layer + 1, column]) /
                     (one(diffuse) - r*albedo[layer, column])
end

function add_sw_canopy!(albedo, source, beam, bcs, coefficients, interval, column, ncanlay)
    @inbounds begin
        albedo[1, column] = bcs.sfc_alb_diffuse[interval, column]
        source[1, column] = beam[1, column]*bcs.sfc_alb_direct[interval, column]
        for layer in 1:ncanlay
            coeffs = coefficients[layer, interval, column]
            add_sw_layer!(albedo, source, beam, layer, column, coeffs)
        end
    end
    return nothing
end

function rte_sw_subbands!(
    (; τ, ssa, g)::TwoStream,
    (; albedo, src)::SourceSW2Str,
    bcs::SwBCs,
    (; flux_up, flux_dn, flux_dn_dir)::FluxSW,
    solar_frac::FT,
    igpt::Int,
    intervals::UnitRange{Int},
    column::Int,
    canopy::CanopyState,
    (; coefficients, profiles),
    output::Union{CanopyRadiationOutput, Nothing},
) where {FT}
    ncanlay = canopy.ncanlay
    nlay_atm = size(τ, 1)
    canopy_top = ncanlay + 1
    top = canopy_top + nlay_atm
    weights = canopy.sw_layout.weights
    AT = promote_type(FT, Float64)
    @inbounds begin
        mu = bcs.cos_zenith[column]
        mu_path = max(mu, eps(FT))

        # Looking upward from an interface, D = D₀ + R*U. For the next
        # layer use U_top = r*D_top + t*U_bottom + u*beam and
        # D_bottom = t*D_top + r*U_bottom + d*beam to eliminate D_top.
        atm_r = zero(FT)
        atm_d0 = isnothing(bcs.inc_flux_diffuse) ? zero(FT) : bcs.inc_flux_diffuse[column, igpt]
        flux_dn_dir[top, column] = bcs.toa_flux[column]*solar_frac*max(mu, zero(FT))
        for layer in nlay_atm:-1:1
            level = ncanlay + layer
            u, d, beam_t, r, t = sw_2stream_coeffs(τ[layer, column], ssa[layer, column], g[layer, column], mu_path)
            beam = flux_dn_dir[level + 1, column]
            flux_dn_dir[level, column] = beam_t*beam
            albedo[level + 1, column], src[level + 1, column] = atm_r, atm_d0
            inverse = inv(one(FT) - r*atm_r)
            atm_d0 = d*beam + (t*inverse)*(atm_d0 + atm_r*(u*beam))
            atm_r = r + t*t*atm_r*inverse
        end

        # Direct extinction is shared through the canopy as well. Work with
        # the parent beam and apply the interval weights to the resulting fluxes.
        for layer in ncanlay:-1:1
            depth = canopy.G_dir[column]*canopy.lai_layer[layer, column]
            flux_dn_dir[layer, column] = flux_dn_dir[layer + 1, column]*exp(-depth/mu_path)
            profiles[layer, column] = (zero(AT), zero(AT))
        end

        # Solve D_j = w_j*D_atm0 + R_atm*U_j and U_j = R_j*D_j + w_j*S_j
        # independently. Here dn and the canopy profile are divided by w_j.
        canopy_up = zero(AT)
        for interval in intervals
            weight = AT(weights[interval])
            iszero(weight) && continue
            add_sw_canopy!(albedo, src, flux_dn_dir, bcs, coefficients, interval, column, ncanlay)
            canopy_r, canopy_s = albedo[canopy_top, column], src[canopy_top, column]
            dn = (atm_d0 + atm_r*canopy_s) / (one(FT) - atm_r*canopy_r)
            above_dn = dn + flux_dn_dir[canopy_top, column]
            above_up = dn*canopy_r + canopy_s
            canopy_up += weight*above_up
            if !isnothing(output)
                output.incident_by_subband[interval, column] += FT(weight*above_dn)
            end
            for layer in ncanlay:-1:1
                coeffs = coefficients[layer, interval, column]
                dn = transmit_sw_diffuse(albedo, src, flux_dn_dir, layer, column, coeffs, dn)
                below_dn = dn + flux_dn_dir[layer, column]
                below_up = dn*albedo[layer, column] + src[layer, column]
                sum_dn, sum_up = profiles[layer, column]
                profiles[layer, column] = (sum_dn + weight*below_dn, sum_up + weight*below_up)
                if !isnothing(output)
                    absorbed = above_dn + below_up - below_dn - above_up
                    output.apar_by_subband[interval, layer, column] += FT(weight*absorbed)
                end
                above_dn, above_up = below_dn, below_up
            end
        end
        for layer in 1:ncanlay
            flux_dn[layer, column], flux_up[layer, column] = profiles[layer, column]
        end

        # By linearity the atmosphere sees only the sum of the interval
        # upwelling fluxes. Recover its profile using the saved D₀ and R above
        # each layer and the same U_top equation as in the adding pass.
        up = FT(canopy_up)
        flux_up[canopy_top, column] = up
        flux_dn[canopy_top, column] = atm_d0 + atm_r*up + flux_dn_dir[canopy_top, column]
        for layer in 1:nlay_atm
            level = ncanlay + layer + 1
            u, _, _, r, t = sw_2stream_coeffs(τ[layer, column], ssa[layer, column], g[layer, column], mu_path)
            atm_r, atm_d0 = albedo[level, column], src[level, column]
            beam = flux_dn_dir[level, column]
            up = (r*atm_d0 + t*up + u*beam) / (one(FT) - r*atm_r)
            flux_up[level, column] = up
            flux_dn[level, column] = atm_d0 + atm_r*up + beam
        end
    end
    return nothing
end
