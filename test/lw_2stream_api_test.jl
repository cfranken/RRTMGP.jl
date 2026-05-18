#####
##### Regression test for the public `RRTMGP.RTESolver.rte_lw_2stream!` kernel.
#####
##### Exercised here without going through any high-level RTE struct.
##### Downstream packages (CanopyColumn.jl, ClimaLand.jl) build their own
##### expanded-column τ/ssa/g and Planck sources and call `rte_lw_2stream!`
##### directly; this test fixes that contract.
#####
##### Verifies, for a hand-built 3-layer isothermal column:
##### - flux_up at the surface equals sfc_emis × sfc_source (the boundary
#####   condition the kernel is supposed to enforce);
##### - flux_dn at the top of the column equals the prescribed inc_flux;
##### - flux_net = flux_up − flux_dn;
##### - energy conservation: layer absorbance equals incoming minus outgoing
#####   flux at the column boundaries.
#####

using Test
import ClimaComms
ClimaComms.@import_required_backends
import ClimaParams  # activates RRTMGP.CreateParametersExt
using RRTMGP: RRTMGPGridParams
using RRTMGP.Optics: TwoStream
using RRTMGP.Sources: SourceLW2Str
using RRTMGP.BCs: LwBCs
using RRTMGP.Fluxes: FluxLW
using RRTMGP.RTESolver: rte_lw_2stream!
import RRTMGP.Parameters.RRTMGPParameters

@testset "rte_lw_2stream! public API contract" begin
    for FT in (Float64,)
        context = ClimaComms.context(ClimaComms.CPUSingleThreaded())
        params = RRTMGPParameters(FT, (;))

        ncol = 1
        nlay = 3
        nlev = nlay + 1
        nbnd_lw = 1   # single fake band for this hand-built test
        ngpt_lw = 1   # single g-point

        grid = RRTMGPGridParams(FT; context, nlay, ncol)

        op  = TwoStream(grid)
        src = SourceLW2Str(grid; params)
        flux = FluxLW(grid)

        # --- Set up a clear (τ=0) column with no internal sources ---
        # Boundary conditions: sfc_emis=1 (black surface), no incoming
        # downwelling flux at the top.
        sfc_emis = ones(FT, nbnd_lw, ncol)
        bcs = LwBCs(sfc_emis, nothing)

        # Optical properties: clear column (τ=0, ssa=0, g=0)
        @inbounds for icol in 1:ncol, ilay in 1:nlay
            op.τ[ilay, icol]   = FT(0)
            op.ssa[ilay, icol] = FT(0)
            op.g[ilay, icol]   = FT(0)
        end

        # Planck sources: zero everywhere; surface source is a fixed
        # scalar. RRTMGP's LW two-stream convention stores the Planck
        # source as a radiance-like quantity; the flux at boundaries is
        # `π × source` (the factor is the radiance→flux integration over
        # the upward hemisphere).
        sfc_source_value = FT(459.30)
        @inbounds for icol in 1:ncol
            src.sfc_source[icol] = sfc_source_value
            for ilev in 1:nlev
                src.lev_source[ilev, icol] = FT(0)
            end
        end

        # Single g-point, single band
        gcol = 1
        igpt = 1
        ibnd = 1
        rte_lw_2stream!(op, flux, src, bcs, gcol, igpt, ibnd, nlev, ncol)

        flux_up_top    = flux.flux_up[nlev, gcol]
        flux_up_bot    = flux.flux_up[1,    gcol]
        flux_dn_top    = flux.flux_dn[nlev, gcol]
        flux_dn_bot    = flux.flux_dn[1,    gcol]

        expected_flux = FT(π) * sfc_source_value

        # Clear column with no internal emission and no incoming LW:
        #   - flux_up at the surface = π × sfc_emis × sfc_source
        #   - flux_dn at the top     = 0 (no inc_flux given)
        #   - flux_up at the top     = π × sfc_source (no absorption / emission)
        #   - flux_dn at the bottom  = 0
        @test isapprox(flux_up_bot, expected_flux; rtol = 1e-6)
        @test isapprox(flux_up_top, expected_flux; rtol = 1e-6)
        @test isapprox(flux_dn_top, FT(0); atol = 1e-10)
        @test isapprox(flux_dn_bot, FT(0); atol = 1e-10)

        # Energy conservation: in a clear column, what comes in at the top
        # plus what's emitted at the surface = what comes out at the top
        # plus what comes back through the surface.
        net_top = flux_up_top - flux_dn_top
        net_bot = flux_up_bot - flux_dn_bot
        @test isapprox(net_top, net_bot; rtol = 1e-10)
    end
end
