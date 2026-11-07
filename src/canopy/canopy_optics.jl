"""
    canopy_2stream_props(R_b::FT, T_b::FT, G_val::FT, LAI_layer::FT) where {FT}

Legacy atmospheric-equivalent mapping; not used by the canopy solver.
This mapping cannot represent independent diffuse and direct canopy geometry.
Use `canopy_layer_coeffs` for canopy transport.

Returns `(τ, ssa, g_eff)` where:
  - `τ = G(μ₀) × LAI_layer` (optical depth)
  - `ssa = R + T` (single scattering albedo)
  - `g_eff` maps the PIFM backward-scatter fraction to canopy `β = R/(R+T)`

The asymmetry parameter `g_eff` is derived from the PIFM relation between
`γ₁`, `γ₂` and the hemispheric backscatter fraction `β = R/(R+T)`:
  `g = 1 - β(8 - 2ω) / (3ω)`
"""
function canopy_2stream_props(
    R_b::FT,
    T_b::FT,
    G_val::FT,
    LAI_layer::FT,
) where {FT}
    τ = G_val * LAI_layer
    ω = R_b + T_b
    if ω > eps(FT)
        β = R_b / ω
        g_eff =
            clamp(FT(1) - β * (FT(8) - FT(2) * ω) / (FT(3) * ω), FT(-1), FT(1))
    else
        g_eff = FT(0)
    end
    return (τ, ω, g_eff)
end

"""
    canopy_sw_2stream_coeffs(τ::FT, ssa::FT, g::FT, μ₀::FT, β_dir::FT) where {FT}

Two-stream coefficients for canopy layers with physically-computed γ₃.

Legacy atmospheric-equivalent coefficients, retained for explicit old callers.
The production canopy sweep uses `canopy_layer_coeffs` and separate diffuse
geometry; an atmospheric effective asymmetry does not generally reproduce it.

Returns `(Rdir, Tdir, Tnoscat, Rdif, Tdif)` — same tuple as `sw_2stream_coeffs`.
"""
function canopy_sw_2stream_coeffs(
    τ::FT,
    ssa::FT,
    g::FT,
    μ₀::FT,
    β_dir::FT,
) where {FT}
    k_min = sqrt(eps(FT))
    # PIFM γ₁, γ₂ from g_eff (hemispheric, correct for diffuse)
    γ1 = (FT(8) - ssa * (FT(5) + FT(3) * g)) * FT(0.25)
    γ2 = FT(3) * (ssa * (FT(1) - g)) * FT(0.25)
    # Direct beam: use β_dir from leaf angle geometry instead of PIFM
    γ3 = β_dir
    γ4 = FT(1) - γ3
    α1 = γ1 * γ4 + γ2 * γ3
    α2 = γ1 * γ3 + γ2 * γ4
    k = sqrt(max((γ1 - γ2) * (γ1 + γ2), k_min))

    exp_minusktau = exp(-τ * k)
    exp_minus2ktau = exp_minusktau * exp_minusktau

    RT_term =
        FT(1) / (k * (FT(1) + exp_minus2ktau) + γ1 * (FT(1) - exp_minus2ktau))

    Rdif = RT_term * γ2 * (FT(1) - exp_minus2ktau)
    Tdif = RT_term * FT(2) * k * exp_minusktau

    T₀ = Tnoscat = exp(-τ / max(μ₀, eps(FT)))

    k_μ = k * μ₀
    k_γ3 = k * γ3
    k_γ4 = k * γ4

    if abs(FT(1) - k_μ * k_μ) ≥ eps(FT)
        RT_term = ssa * RT_term / (FT(1) - k_μ * k_μ)
    else
        RT_term = ssa * RT_term / eps(FT)
    end

    Rdir_unconstrained =
        RT_term * (
            (FT(1) - k_μ) * (α2 + k_γ3) -
            (FT(1) + k_μ) * (α2 - k_γ3) * exp_minus2ktau -
            FT(2) * (k_γ3 - α2 * k_μ) * exp_minusktau * T₀
        )
    Tdir_unconstrained =
        -RT_term * (
            (FT(1) + k_μ) * (α1 + k_γ4) * T₀ -
            (FT(1) - k_μ) * (α1 - k_γ4) * exp_minus2ktau * T₀ -
            FT(2) * (k_γ4 + α1 * k_μ) * exp_minusktau
        )
    Rdir = max(FT(0), min(Rdir_unconstrained, (FT(1) - T₀)))
    Tdir = max(FT(0), min(Tdir_unconstrained, (FT(1) - T₀ - Rdir)))
    return (Rdir, Tdir, Tnoscat, Rdif, Tdif)
end

"""
    fill_canopy_sw_optics!(op_exp, op_atm, canopy, ibnd, gcol, nlay_atm)

Fill expanded column optical properties for one SW g-point and column.

Copies atmospheric optics from `op_atm` into the upper layers of `op_exp`
and fills the lower canopy layers from `canopy` leaf properties for band `ibnd`.
"""
function fill_canopy_sw_optics!(
    op_exp::TwoStream,
    op_atm::TwoStream,
    canopy::CanopyState,
    ibnd::Int,
    gcol::Int,
    nlay_atm::Int,
)
    ncanlay = canopy.ncanlay
    FT = eltype(op_exp.τ)

    # Copy atmospheric optics to upper layers of expanded column
    @inbounds for ilay in 1:nlay_atm
        op_exp.τ[ncanlay + ilay, gcol] = op_atm.τ[ilay, gcol]
        op_exp.ssa[ncanlay + ilay, gcol] = op_atm.ssa[ilay, gcol]
        op_exp.g[ncanlay + ilay, gcol] = op_atm.g[ilay, gcol]
    end

    # Fill canopy layers from leaf properties
    R_b = canopy.leaf_r[ibnd, gcol]
    T_b = canopy.leaf_t[ibnd, gcol]
    G_dir = canopy.G_dir[gcol]

    @inbounds for ilay in 1:ncanlay
        lai = canopy.lai_layer[ilay, gcol]
        # The expanded optical-depth buffer is for beam attenuation only.
        # Canopy diffuse coefficients come directly from independent rates.
        τ_c, ω_c, g_c = FT(G_dir)*FT(lai), FT(R_b)+FT(T_b), zero(FT)
        op_exp.τ[ilay, gcol] = τ_c
        op_exp.ssa[ilay, gcol] = ω_c
        op_exp.g[ilay, gcol] = g_c
    end
    return nothing
end

# LW canopy optics and Planck source assembly are NOT provided here.
# Downstream packages (e.g. CanopyColumn.jl) construct their own
# expanded-column LW optical properties + Planck sources from their
# own canopy physics (leaf optics, leaf vs canopy-air temperature
# convention, source-of-truth for ground emission) and call the
# generic two-stream solver `RRTMGP.RTESolver.rte_lw_2stream!` directly.
# Keeping this assembly out of RRTMGP avoids conflating leaf, canopy-air,
# ground, and atm-bottom temperatures inside an RT package whose job
# should stop at "given τ/ssa/g and Planck sources, solve fluxes".
