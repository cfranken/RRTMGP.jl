# Exercise real lookup tables and the public CPU/CUDA atmosphere-canopy driver.
using Test, TOML, NCDatasets, Adapt, CanopyOptics, ClimaComms, RRTMGP
using RRTMGP.Optics
using RRTMGP.Canopy, RRTMGP.RTE, RRTMGP.RTESolver, RRTMGP.LookUpTables
using RRTMGP.AtmosphericStates, RRTMGP.Vmrs, RRTMGP.ArtifactPaths
import RRTMGP.Parameters.RRTMGPParameters
import ClimaParams
include("reference_files.jl")
include("read_clear_sky.jl")

function canopy_public_fixture(::Type{FT}, p) where {FT}
    context=ClimaComms.SingletonCommsContext(ClimaComms.CPUSingleThreaded())
    lookup, idx=Dataset(get_lookup_filename(:gas, :sw), "r") do ds
        LookUpSW(ds, FT, Array)
    end
    params=RRTMGPParameters(
        FT,
        (;
            grav = p["atmosphere"]["gravity"],
            molmass_dryair = p["atmosphere"]["dry_air_molar_mass"],
            molmass_water = p["atmosphere"]["water_molar_mass"],
        ),
    )
    ncol=length(p["geometry"]["solar_zenith_degrees"])
    as=Dataset(get_input_filename(:gas, :lw), "r") do ds
        first(
            setup_clear_sky_as(
                context,
                ds,
                idx,
                1,
                lookup,
                ncol,
                FT,
                VmrGM,
                params,
            ),
        )
    end
    nlay, _=RRTMGP.AtmosphericStates.get_dims(as)
    grid=RRTMGP.RRTMGPGridParams(FT; context, nlay, ncol)
    nbnd=RRTMGP.LookUpTables.get_n_bnd(lookup)
    canopy=CanopyState(
        grid;
        ncanlay = ncol,
        nbnd_sw = nbnd,
        nbnd_lw = 1,
        numerics = TwoStreamNumerics(
            FT(p["numerics"]["thin_norm"]),
            p["numerics"]["source_terms"],
        ),
    )
    fill!(canopy.lai_layer, FT(p["optics"]["lai"][end])/FT(ncol))
    fill!(canopy.leaf_r, FT(p["optics"]["reflectance"][2]))
    fill!(canopy.leaf_t, FT(p["optics"]["transmittance"][2]))
    fill!(canopy.soil_alb_direct, FT(p["optics"]["soil_albedo"][2]))
    copyto!(canopy.soil_alb_diffuse, canopy.soil_alb_direct)
    mu=cosd.(FT.(p["geometry"]["solar_zenith_degrees"]))
    mu[end]=FT(p["forcing"]["night_cosine"])
    lad=beta_leaves(
        FT(first(p["geometry"]["leaf_beta_alpha"])),
        FT(first(p["geometry"]["leaf_beta_beta"])),
    )
    RRTMGP.Canopy.fill_beta_dir!(canopy, lad, mu)
    direct=fill(FT(p["forcing"]["direct"]), ncol)
    # Incident diffuse is per g-point; distribute a prescribed broadband total.
    inc=repeat(
        transpose(FT(p["forcing"]["diffuse"]) .* lookup.solar_src_scaled),
        ncol,
        1,
    )
    solver=TwoStreamSWCanopyRTE(
        grid;
        canopy,
        cos_zenith = mu,
        toa_flux = direct,
        inc_flux_diffuse = inc,
    )
    # Synthetic selector for repeatability tests; spectral PAR itself is tested separately.
    output=CanopyRadiationOutput(
        grid;
        ncanlay = ncol,
        nbnd_sw = nbnd,
        par_band_weights = ones(FT, nbnd),
    )
    (; grid, solver, as, lookup, output)
end

function check_canopy_public_driver(; gpu = false)
    p=TOML.parsefile(joinpath(@__DIR__, "canopy_transport_regression.toml"))
    @testset "Public canopy driver (CUDA=$gpu)" begin
        for FT in (Float32, Float64),
            total_lai in
            (zero(last(p["optics"]["lai"])), last(p["optics"]["lai"]))

            case = deepcopy(p)
            case["optics"]["lai"][end] = total_lai
            f=canopy_public_fixture(FT, case)
            rtol=FT(
                p["numerics"][FT===Float32 ? "float32_rtol" : "float64_rtol"],
            )
            atol=FT(p["numerics"]["flux_roundoff_ulps"])*eps(FT)*FT(
                p["forcing"]["direct"]+p["forcing"]["diffuse"],
            )
            # The atmosphere retains its existing clear-sky FP32 error budget.
            # It is tested separately from the stricter canopy-only coefficients.
            flux_atol =
                FT===Float32 ? FT(p["atmosphere"]["float32_flux_atol"]) : atol
            truth =
                FT===Float32 ? canopy_public_fixture(Float64, case) : nothing
            if !isnothing(truth)
                solve_sw!(truth.solver, truth.as, truth.lookup)
            end
            solve_sw!(f.solver, f.as, f.lookup; rad_output = f.output)
            reference=deepcopy(f.output)
            solve_sw!(f.solver, f.as, f.lookup; rad_output = f.output)
            @test f.output.apar_by_band==reference.apar_by_band
            @test f.output.incident_by_band==reference.incident_by_band
            @test all(isfinite, f.solver.flux.flux_dn_dir)
            @test all(iszero, f.solver.flux.flux_dn_dir[:, end])
            @test f.solver.flux.flux_dn[end, end]≈FT(p["forcing"]["diffuse"])
            if iszero(total_lai)
                @test maximum(abs, f.output.apar_by_band)<=atol
            else
                @test sum(f.output.apar_by_band[:, :, end])>zero(FT)
            end
            if !isnothing(truth)
                for name in (:flux_up, :flux_dn, :flux_dn_dir)
                    @test maximum(
                        abs.(
                            getproperty(f.solver.flux, name) .-
                            getproperty(truth.solver.flux, name),
                        ),
                    )<=flux_atol
                end
            end
            if gpu
                context=ClimaComms.SingletonCommsContext(
                    ClimaComms.CUDADevice(),
                )
                grid=RRTMGP.RRTMGPGridParams(
                    FT;
                    context,
                    nlay = f.grid.nlay,
                    ncol = f.grid.ncol,
                )
                c=adapt(CUDA.CuArray, f.solver.canopy)
                b=adapt(CUDA.CuArray, f.solver.bcs)
                solver=TwoStreamSWCanopyRTE(
                    grid;
                    canopy = c,
                    cos_zenith = b.cos_zenith,
                    toa_flux = b.toa_flux,
                    inc_flux_diffuse = b.inc_flux_diffuse,
                )
                output=adapt(CUDA.CuArray, f.output)
                as=adapt(CUDA.CuArray, f.as)
                lookup=adapt(CUDA.CuArray, f.lookup)
                solve_sw!(solver, as, lookup; rad_output = output)
                CUDA.synchronize()
                first_abs=Array(output.apar_by_band)
                solve_sw!(solver, as, lookup; rad_output = output)
                CUDA.synchronize()
                @test Array(output.apar_by_band)==first_abs
                for name in (:flux_up, :flux_dn, :flux_dn_dir)
                    actual = Array(getproperty(solver.flux, name))
                    expected = getproperty(f.solver.flux, name)
                    @test all(
                        isapprox.(actual, expected; rtol, atol = flux_atol),
                    )
                    if !isnothing(truth)
                        @test maximum(
                            abs.(
                                actual .- getproperty(truth.solver.flux, name),
                            ),
                        )<=flux_atol
                    end
                end
                for name in (:apar_by_band, :incident_by_band)
                    @test all(
                        isapprox.(
                            Array(getproperty(output, name)),
                            getproperty(f.output, name);
                            rtol,
                            atol,
                        ),
                    )
                end
            end
        end
    end
end
if get(ENV, "CANOPY_TEST_GPU", "false")=="true"
    using CUDA
    CUDA.functional(true) || error("CUDA required")
    CUDA.allowscalar(false)
    check_canopy_public_driver(; gpu = true)
else
    check_canopy_public_driver()
end
