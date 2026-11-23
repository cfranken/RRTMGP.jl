module RRTMGPCanopyOpticsExt

import CanopyOptics
import CanopyOptics:
    LeafDistribution, LeafProspectProProperties, LeafOpticalProperties
import CanopyOptics: prospect, createLeafOpticalStruct, G
using Unitful: ustrip, @u_str

using RRTMGP
using RRTMGP.Canopy: CanopyState, compute_beta_dir
import RRTMGP.Canopy: fill_leaf_optics!, fill_G!, fill_beta_dir!

# Access pdf from Distributions via CanopyOptics (which depends on it)
const _pdf = CanopyOptics.Distributions.pdf

"""
    fill_leaf_optics!(canopy::CanopyState, leaf, opti, bnd_lims_wn)

Band-average PROSPECT leaf R/T onto RRTMGP SW bands and fill `canopy.leaf_r`, `canopy.leaf_t`.
Also computes per-band chlorophyll and carotenoid absorption fractions (`f_cab_band`, `f_car_band`).

`leaf` is a `LeafProspectProProperties`, `opti` is from `createLeafOpticalStruct`,
and `bnd_lims_wn` gives lower and upper wavenumber limits in cm⁻¹ for each
shortwave optics row, in layout order when a subband layout is configured.
This helper averages wavelength samples without spectral weighting. At a shared
boundary within a split band, the sample belongs to the longer-wavelength
interval. Whole bands use inclusive bounds. Callers can fill the optics arrays
directly with flux-weighted interval means.

Returns a `BitVector` indicating which bands overlap with the PROSPECT wavelength range.
"""
function fill_leaf_optics!(
    canopy::CanopyState,
    leaf::LeafProspectProProperties,
    opti::LeafOpticalProperties,
    bnd_lims_wn::AbstractMatrix,
)
    size(bnd_lims_wn) == (2, size(canopy.leaf_r, 1)) ||
        throw(DimensionMismatch("Supply two wavenumber bounds per canopy shortwave optics row"))
    T_leaf, R_leaf = prospect(leaf, opti)
    λ_nm = ustrip.(u"nm", opti.λ)

    # Compute per-wavelength component absorption fractions
    (; N, Ccab, Ccar, Canth, Cbrown, Cw, Cm, Cprot, Ccbc) = leaf
    (; Kcab, Kcar, Kant, Kb, Kw, Km, Kp, Kcbc) = opti
    K_unnorm =
        Ccab .* Kcab .+ Ccar .* Kcar .+ Canth .* Kant .+ Cbrown .* Kb .+
        Cw .* Kw .+ Cm .* Km .+ Cprot .* Kp .+ Ccbc .* Kcbc
    FT = eltype(canopy.leaf_r)
    f_cab_λ = (Ccab .* Kcab) ./ max.(K_unnorm, eps(FT))
    f_car_λ = (Ccar .* Kcar) ./ max.(K_unnorm, eps(FT))
    α_λ = FT(1) .- R_leaf .- T_leaf  # total leaf absorptance

    nbnd = size(bnd_lims_wn, 2)
    ncol = size(canopy.leaf_r, 2)
    band_in_prospect = falses(nbnd)
    layout = canopy.sw_layout
    wn_samples = if !isnothing(layout) && any(r -> length(r) > 1, layout.band_intervals)
        WT = typeof(float(bnd_lims_wn[1, 1]))
        WT(1e7) ./ WT.(λ_nm)
    end

    for ibnd in 1:nbnd
        wn_lo, wn_hi = bnd_lims_wn[1, ibnd], bnd_lims_wn[2, ibnd]
        λ_hi_nm = 1e7 / wn_lo
        λ_lo_nm = 1e7 / wn_hi

        intervals = isnothing(layout) ? (ibnd:ibnd) : layout.band_intervals[layout.parent_band[ibnd]]
        idx = if length(intervals) == 1
            findall(λ_lo_nm .≤ λ_nm .≤ λ_hi_nm)
        elseif any(j -> j != ibnd && bnd_lims_wn[2, j] == wn_lo, intervals)
            findall(wn_lo .< wn_samples .≤ wn_hi)
        else
            findall(wn_lo .≤ wn_samples .≤ wn_hi)
        end

        if !isempty(idx)
            R_avg = sum(R_leaf[idx]) / length(idx)
            T_avg = sum(T_leaf[idx]) / length(idx)
            band_in_prospect[ibnd] = true

            # Absorptance-weighted component fractions
            α_sum = sum(α_λ[idx])
            f_cab_avg =
                α_sum > eps(FT) ? sum(f_cab_λ[idx] .* α_λ[idx]) / α_sum : FT(0)
            f_car_avg =
                α_sum > eps(FT) ? sum(f_car_λ[idx] .* α_λ[idx]) / α_sum : FT(0)

            for gcol in 1:ncol
                canopy.leaf_r[ibnd, gcol] = R_avg
                canopy.leaf_t[ibnd, gcol] = T_avg
                canopy.f_cab_band[ibnd, gcol] = f_cab_avg
                canopy.f_car_band[ibnd, gcol] = f_car_avg
            end
        end
    end
    return band_in_prospect
end

"""
    fill_G!(canopy::CanopyState, ld::LeafDistribution, cos_zenith)

Fill `G_dir` from leaf angle distribution and zenith angle, set `G_hemi` to 0.5.
"""
function fill_G!(
    canopy::CanopyState,
    ld::LeafDistribution,
    cos_zenith::AbstractVector;
    quadrature = CanopyOptics.CanopyQuadrature(),
)
    FT = eltype(canopy.G_dir)
    values = CanopyOptics.G(FT.(Array(cos_zenith)), ld; quadrature)
    copyto!(canopy.G_dir, vec(values))
    fill!(canopy.G_hemi, one(FT)/FT(2))
    return nothing
end

"""
    fill_beta_dir!(canopy, ld, cos_zenith; quadrature=CanopyQuadrature())

Prepare direct/diffuse scattering and extinction from the same normalized
continuous leaf-angle measure. Geometry preparation is on the host; results are
copied to the canopy's storage. Nonpositive solar cosines have no direct source.
The hemispheric coefficients use CanopyOptics' bi-Lambertian geometry.
"""
function fill_beta_dir!(
    canopy::CanopyState,
    ld::LeafDistribution,
    cos_zenith::AbstractVector;
    quadrature = CanopyOptics.CanopyQuadrature(),
    nθ = nothing,
    nφ = nothing,
)
    if !isnothing(nθ) || !isnothing(nφ)
        quadrature = CanopyOptics.CanopyQuadrature(
            n_leaf = isnothing(nθ) ? quadrature.n_leaf : nθ,
            n_azimuth = isnothing(nφ) ? quadrature.n_azimuth : nφ,
        )
    end
    FT = eltype(canopy.beta_dir)
    rho, tau = Array(canopy.leaf_r), Array(canopy.leaf_t)
    mu = FT.(Array(cos_zenith))
    direct, diffuse = similar(rho), similar(rho)
    projections = similar(mu)
    for column in eachindex(mu)
        # At night only diffuse geometry is used; choose an arbitrary valid
        # reference zenith for the unused solar coefficients.
        solar_mu = mu[column]>zero(FT) ? mu[column] : one(FT)
        geom = CanopyOptics.FourSAILGeometry(
            ld;
            sza_deg = acosd(solar_mu),
            vza_deg = zero(FT),
            raa_deg = zero(FT),
            quadrature,
        )
        projections[column] = geom.ks*solar_mu
        for band in axes(rho, 1)
            r, t = rho[band, column], tau[band, column]
            omega = r+t
            direct[band, column] =
                iszero(omega) ? zero(FT) :
                (geom.sdb*r+geom.sdf*t)/(geom.ks*omega)
            diffuse[band, column] =
                iszero(omega) ? zero(FT) : (geom.ddb*r+geom.ddf*t)/omega
        end
    end
    copyto!(canopy.beta_dir, direct)
    copyto!(canopy.beta_diffuse, diffuse)
    copyto!(canopy.G_dir, projections)
    fill!(canopy.G_hemi, one(FT)/FT(2))
    return nothing
end

end # module
