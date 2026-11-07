using Test, TOML, LinearAlgebra, RRTMGP, CanopyOptics, ClimaComms
using RRTMGP.Canopy, RRTMGP.Optics, RRTMGP.Sources, RRTMGP.Fluxes, RRTMGP.BCs
using RRTMGP.Canopy: fill_beta_dir!
const canopy_test_settings =
    TOML.parsefile(joinpath(@__DIR__, "canopy_transport_regression.toml"))

function canopy_regression_fixture(::Type{FT}; ncol = 1, nlay = 1) where {FT}
    p = canopy_test_settings
    grid = RRTMGP.RRTMGPGridParams(
        FT;
        context = ClimaComms.SingletonCommsContext(
            ClimaComms.CPUSingleThreaded(),
        ),
        nlay,
        ncol,
    )
    numerics = TwoStreamNumerics(
        FT(p["numerics"]["thin_norm"]),
        p["numerics"]["source_terms"],
    )
    canopy =
        CanopyState(grid; ncanlay = nlay, nbnd_sw = 2, nbnd_lw = 1, numerics)
    optical, source, flux = TwoStream(grid), SourceSW2Str(grid), FluxSW(grid)
    return (; grid, canopy, optical, source, flux)
end

@testset "Independent canopy coefficients and public sweep" begin
    for FT in (Float32, Float64)
        p = canopy_test_settings
        rtol = p["numerics"][FT===Float32 ? "float32_rtol" : "float64_rtol"]
        atol = p["numerics"][FT===Float32 ? "float32_atol" : "float64_atol"]
        f = canopy_regression_fixture(FT)
        quad = CanopyQuadrature(
            n_leaf = p["geometry"]["leaf_nodes"],
            n_azimuth = p["geometry"]["azimuth_nodes"],
        )
        for (aL, bL) in zip(
                p["geometry"]["leaf_beta_alpha"],
                p["geometry"]["leaf_beta_beta"],
            ),
            (rho, tau) in
            zip(p["optics"]["reflectance"], p["optics"]["transmittance"])

            lad = beta_leaves(FT(aL), FT(bL))
            fill!(f.canopy.leaf_r, FT(rho))
            fill!(f.canopy.leaf_t, FT(tau))
            diffuse_reference = nothing
            for sza in p["geometry"]["solar_zenith_degrees"]
                mu = cosd(FT(sza))
                fill_beta_dir!(f.canopy, lad, FT[mu]; quadrature = quad)
                g = FourSAILGeometry(
                    lad;
                    sza_deg = FT(sza),
                    vza_deg = zero(FT),
                    raa_deg = zero(FT),
                    quadrature = quad,
                )
                absorption = one(FT)-FT(rho+tau)
                backscatter = g.ddb*FT(rho)+g.ddf*FT(tau)
                su, sd, k = g.sdb*FT(rho)+g.sdf*FT(tau),
                g.sdf*FT(rho)+g.sdb*FT(tau),
                g.ks
                for L in p["optics"]["lai"]
                    fill!(f.canopy.lai_layer, FT(L))
                    result =
                        @inferred canopy_layer_coeffs(f.canopy, 1, 1, 1, mu)
                    @test all(x->x isa FT, result)
                    @test all(isfinite, result)
                    @test minimum(result)>=-atol
                    u, d, beam, r, t = result
                    # Independent dense exponential of the continuous flux generator.
                    aa, bb, uu, dd, kk = Float64.((
                        absorption+backscatter,
                        backscatter,
                        su,
                        sd,
                        k,
                    ))
                    E = exp(L*[-aa bb dd; -bb aa -uu; 0 0 -kk])
                    tref = inv(E[2, 2])
                    rref = -E[2, 1]*tref
                    uref = -E[2, 3]*tref
                    dref = E[1, 3]+E[1, 2]*uref
                    @test all(
                        isapprox.(
                            result,
                            (uref, dref, exp(-kk*L), rref, tref);
                            rtol,
                            atol,
                        ),
                    )
                    @test u+d+beam<=one(FT)+atol
                    @test r+t<=one(FT)+atol
                    if rho+tau==1
                        @test isapprox(r+t, one(FT); rtol, atol)
                        @test isapprox(u+d+beam, one(FT); rtol, atol)
                    end
                    if L==last(p["optics"]["lai"])
                        if isnothing(diffuse_reference)
                            diffuse_reference=(r, t)
                        else
                            @test all(
                                isapprox.(
                                    (r, t),
                                    diffuse_reference;
                                    rtol,
                                    atol,
                                ),
                            )
                        end
                    end
                end
            end
        end
        # Transparent direct/diffuse boundary and complete direct diagnostic.
        fill!(f.canopy.lai_layer, zero(FT))
        fill!(f.canopy.leaf_r, zero(FT))
        fill!(f.canopy.leaf_t, zero(FT))
        fill!(f.canopy.G_dir, one(FT)/FT(2))
        fill!(f.canopy.G_hemi, one(FT)/FT(2))
        for mu in (
                cosd(FT(first(p["geometry"]["solar_zenith_degrees"]))),
                FT(p["forcing"]["night_cosine"]),
            ),
            use_canopy in (false, true)

            direct = mu>0 ? FT(p["forcing"]["direct"]) : zero(FT)
            diffuse = FT(p["forcing"]["diffuse"])
            bcs = SwBCs(
                FT[mu],
                FT[mu>0 ? direct/mu : 0],
                zeros(FT, 2, 1),
                fill(diffuse, 1, 1),
                zeros(FT, 2, 1),
            )
            for name in (:flux_up, :flux_dn, :flux_dn_dir)
                fill!(getproperty(f.flux, name), FT(NaN))
            end
            args = (f.optical, f.source, bcs, f.flux, one(FT), 1, 1, 1, 2, 1)
            use_canopy ? RRTMGP.RTESolver.rte_sw_2stream!(args..., f.canopy) :
            RRTMGP.RTESolver.rte_sw_2stream!(args...)
            @test all(isapprox.(f.flux.flux_dn, direct+diffuse; rtol, atol))
            @test all(isapprox.(f.flux.flux_dn_dir, direct; rtol, atol))
            @test all(iszero, f.flux.flux_up)
        end
    end
end

@testset "Spectral PAR denominator and missing metadata" begin
    for FT in (Float32, Float64)
        p = canopy_test_settings["spectral"]
        f = canopy_regression_fixture(FT)
        output = CanopyRadiationOutput(
            f.grid;
            ncanlay = 1,
            nbnd_sw = 2,
            par_band_weights = FT.(p["par_weights"]),
        )
        incoming = FT[p["par_incoming"], p["nir_incoming"]]
        absorption =
            incoming .*
            FT[p["par_absorbed_fraction"], p["nir_absorbed_fraction"]]
        output.incident_by_band[:, 1] .= incoming
        output.apar_by_band[:, 1, 1] .= absorption
        f.flux.flux_up .= zero(FT)
        f.flux.flux_dn[:, 1] .= (sum(incoming)-sum(absorption), sum(incoming))
        bands = transpose(
            hcat(
                FT.(p["band_lower_wavenumber"]),
                FT.(p["band_upper_wavenumber"]),
            ),
        )
        compute_canopy_radiation!(output, f.flux, nothing, f.canopy, 0, bands)
        @test output.fAPAR[1]≈FT(p["par_absorbed_fraction"])
        @test output.apar[1]≈sum(absorption)
        fill!(output.incident_by_band, zero(FT))
        fill!(output.apar_by_band, zero(FT))
        compute_canopy_radiation!(output, f.flux, nothing, f.canopy, 0, bands)
        @test iszero(output.fAPAR[1])
        missing = CanopyRadiationOutput(f.grid; ncanlay = 1, nbnd_sw = 2)
        @test_throws ArgumentError compute_canopy_radiation!(
            missing,
            f.flux,
            nothing,
            f.canopy,
            0,
            bands,
        )
    end
end
