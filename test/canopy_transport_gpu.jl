using CUDA, Adapt
include("canopy_transport_regression.jl")
CUDA.functional(true) || error("CUDA is required")
CUDA.allowscalar(false)

function sweep_canopy_column!(f, bcs, output, column)
    FT = eltype(bcs.toa_flux)
    nlay = f.canopy.ncanlay
    for band in axes(f.canopy.leaf_r, 1)
        RRTMGP.Canopy.fill_canopy_sw_optics!(
            f.optical,
            f.optical,
            f.canopy,
            band,
            column,
            0,
        )
        RRTMGP.RTESolver.rte_sw_2stream!(
            f.optical,
            f.source,
            bcs,
            f.flux,
            one(FT),
            band,
            size(f.canopy.leaf_r, 1),
            band,
            nlay+1,
            column,
            f.canopy,
        )
        RRTMGP.Canopy.accumulate_canopy_band!(
            output,
            f.flux,
            band,
            column,
            nlay,
        )
    end
    return nothing
end
function sweep_canopy_kernel!(f, bcs, output, ncol)
    column = (blockIdx().x-1)*blockDim().x+threadIdx().x
    column<=ncol && sweep_canopy_column!(f, bcs, output, column)
    return nothing
end

@testset "Canopy sweep and spectral diagnostics on CUDA" begin
    for FT in (Float32, Float64)
        p=canopy_test_settings
        ncol=p["gpu"]["columns"]
        f=canopy_regression_fixture(
            FT;
            ncol,
            nlay = length(p["geometry"]["solar_zenith_degrees"]),
        )
        rtol=FT(p["numerics"][FT===Float32 ? "float32_rtol" : "float64_rtol"])
        atol=FT(p["numerics"][FT===Float32 ? "float32_atol" : "float64_atol"])
        angles=FT.(p["geometry"]["solar_zenith_degrees"])
        mu=[cosd(angles[mod1(i, length(angles))]) for i in 1:ncol]
        mu[end]=FT(p["forcing"]["night_cosine"])
        for column in 1:ncol, layer in 1:f.canopy.ncanlay
            f.canopy.lai_layer[layer, column]=FT(
                p["optics"]["lai"][mod1(
                    column+layer,
                    length(p["optics"]["lai"]),
                )],
            )
        end
        for column in 1:ncol, band in 1:2
            index=mod1(column+band, length(p["optics"]["reflectance"]))
            f.canopy.leaf_r[band, column]=FT(p["optics"]["reflectance"][index])
            f.canopy.leaf_t[band, column]=FT(
                p["optics"]["transmittance"][index],
            )
        end
        quad=CanopyQuadrature(
            n_leaf = p["geometry"]["leaf_nodes"],
            n_azimuth = p["geometry"]["azimuth_nodes"],
        )
        fill_beta_dir!(
            f.canopy,
            beta_leaves(
                FT(first(p["geometry"]["leaf_beta_alpha"])),
                FT(first(p["geometry"]["leaf_beta_beta"])),
            ),
            mu;
            quadrature = quad,
        )
        bcs=SwBCs(
            mu,
            fill(FT(p["forcing"]["direct"]), ncol),
            fill(FT(p["optics"]["soil_albedo"][2]), 2, ncol),
            fill(FT(p["forcing"]["diffuse"]), ncol, 2),
            fill(FT(p["optics"]["soil_albedo"][2]), 2, ncol),
        )
        output=CanopyRadiationOutput(
            f.grid;
            ncanlay = f.canopy.ncanlay,
            nbnd_sw = 2,
            par_band_weights = FT.(p["spectral"]["par_weights"]),
        )
        for column in 1:ncol
            sweep_canopy_column!(f, bcs, output, column)
        end
        compute_canopy_radiation!(
            output,
            f.flux,
            nothing,
            f.canopy,
            0,
            zeros(FT, 2, 2),
        )
        device_f=adapt(
            CuArray,
            (;
                canopy = f.canopy,
                optical = f.optical,
                source = f.source,
                flux = f.flux,
            ),
        )
        device_bcs=adapt(CuArray, bcs)
        device_output=adapt(CuArray, output)
        fill!(device_output.apar_by_band, zero(FT))
        fill!(device_output.incident_by_band, zero(FT))
        for field in (:flux_up, :flux_dn, :flux_dn_dir)
            fill!(getproperty(device_f.flux, field), FT(NaN))
        end
        threads=p["gpu"]["threads"]
        @cuda threads=threads blocks=cld(ncol, threads) sweep_canopy_kernel!(
            device_f,
            device_bcs,
            device_output,
            ncol,
        )
        CUDA.synchronize()
        compute_canopy_radiation!(
            device_output,
            device_f.flux,
            nothing,
            device_f.canopy,
            0,
            zeros(FT, 2, 2),
        )
        CUDA.synchronize()
        for field in (:flux_up, :flux_dn, :flux_dn_dir)
            actual=Array(getproperty(device_f.flux, field))
            reference=getproperty(f.flux, field)
            @test all(isfinite, actual)
            @test all(isapprox.(actual, reference; rtol, atol))
        end
        for field in
            (:apar, :apar_by_band, :incident_by_band, :fAPAR, :green_apar)
            actual=Array(getproperty(device_output, field))
            reference=getproperty(output, field)
            # Absorption subtracts O(incident) fluxes, including conservative layers.
            # Bound roundoff by incident energy, not by nearly zero absorptance.
            diagnostic_atol =
                field===:fAPAR ? atol :
                max(
                    atol,
                    FT(p["numerics"]["flux_roundoff_ulps"])*eps(FT)*FT(
                        p["forcing"]["direct"]+p["forcing"]["diffuse"],
                    ),
                )
            @test all(
                isapprox.(actual, reference; rtol, atol = diagnostic_atol),
            )
        end
        @test all(iszero, Array(device_f.flux.flux_dn_dir)[:, end])
        @test Array(device_f.flux.flux_dn)[end, end]≈FT(p["forcing"]["diffuse"])
    end
end
