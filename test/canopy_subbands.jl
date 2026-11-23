# Uses the real-lookup fixture from canopy_public_driver.jl.
using Unitful: @u_str

function subband_fixture(f, sw_layout, par_subband_weights)
    old = f.solver.canopy
    nbnd_sw, ncanlay = length(sw_layout.band_intervals), old.ncanlay
    canopy = @inferred CanopyState(f.grid; ncanlay, nbnd_sw, nbnd_lw = 1,
                                  old.numerics, sw_layout)
    for name in (:lai_layer, :G_dir, :G_hemi)
        copyto!(getproperty(canopy, name), getproperty(old, name))
    end
    for name in (:leaf_r, :leaf_t, :beta_dir, :beta_diffuse, :soil_alb_direct, :soil_alb_diffuse)
        getproperty(canopy, name) .= getproperty(old, name)[sw_layout.parent_band, :]
    end
    (; cos_zenith, toa_flux, inc_flux_diffuse) = f.solver.bcs
    solver = @inferred TwoStreamSWCanopyRTE(f.grid; canopy, cos_zenith, toa_flux, inc_flux_diffuse)
    output = @inferred CanopyRadiationOutput(f.grid; ncanlay, nbnd_sw, sw_layout, par_subband_weights)
    return (; solver, output)
end

function replace_canopy_test_field(object, field, value)
    return typeof(object)((name === field ? value : getfield(object, name) for name in fieldnames(typeof(object)))...)
end

@testset "Canopy subband layouts, red-edge absorption and conservation" begin
    p = TOML.parsefile(joinpath(@__DIR__, "canopy_transport_regression.toml"))
    for FT in (Float32, Float64)
        f = canopy_public_fixture(FT, p)
        nbnd = LookUpTables.get_n_bnd(f.lookup)
        bounds = f.lookup.band_data.bnd_lims_wn
        red = only(findall(b -> bounds[:, b] == FT[12850, 16000], 1:nbnd))
        @test red == 10
        # Synthetic reference with constant incident energy per nm.
        λlo, λhi = FT(1e7)/bounds[2, red], FT(1e7)/bounds[1, red]
        shares = diff(FT[λlo, 700, 730, λhi]) ./ (λhi - λlo)
        parents = vcat(1:red, red, red, (red + 1):nbnd)
        weights = vcat(ones(FT, red - 1), shares, ones(FT, nbnd - red))
        layout = @inferred CanopySubbandLayout(parents, weights; nbnd_sw = nbnd)
        intervals = layout.band_intervals[red]
        @test sum(layout.weights[intervals]) ≈ one(FT)
        @test_throws ArgumentError CanopySubbandLayout([1, 1], FT[0.2, 0.7]; nbnd_sw = 1)
        @test_throws ArgumentError CanopySubbandLayout([1, 1], FT[-0.1, 1.1]; nbnd_sw = 1)
        @test_throws ArgumentError CanopySubbandLayout([1, 1], FT[NaN, 1]; nbnd_sw = 1)
        @test_throws ArgumentError CanopySubbandLayout([1, 3], FT[1, 1]; nbnd_sw = 3)
        @test_throws ArgumentError CanopySubbandLayout([1, 2, 1], FT[0.5, 1, 0.5]; nbnd_sw = 2)
        @test_throws DimensionMismatch CanopySubbandLayout([1, 1], FT[1]; nbnd_sw = 1)
        @test CanopySubbandLayout([1, 1], FT[0, 1]; nbnd_sw = 1).weights == FT[0, 1]
        input_parents = [1, 1]
        input_shares = FT[0.25, 0.75 + 8eps(FT)]
        normalized = CanopySubbandLayout(input_parents, input_shares; nbnd_sw = 1)
        fill!(input_parents, 99)
        fill!(input_shares, FT(NaN))
        @test normalized.parent_band == [1, 1]
        @test maximum(abs, normalized.weights .- FT[0.25, 0.75]) <= 2eps(FT)
        @test sum(normalized.weights) ≈ one(FT) atol=eps(FT) rtol=0
        @test_throws Base.CanonicalIndexError setindex!(normalized.band_intervals, 1:99, 1)
        @test_throws DimensionMismatch CanopyState(f.grid; ncanlay = 1, nbnd_sw = nbnd + 1,
                                                   nbnd_lw = 1, sw_layout = layout)

        par = zeros(FT, length(weights))
        par[first(intervals)] = one(FT)
        split = subband_fixture(f, layout, par)
        canopy = split.solver.canopy
        @test size(canopy.leaf_r, 1) == length(weights)
        @test size(canopy.leaf_omega_lw, 1) == 1
        @test_throws ArgumentError solve_sw!(split.solver, f.as, f.lookup; rad_output = f.output)
        other_weights = copy(weights)
        other_weights[intervals] .= FT[0.5, 0.25, 0.25]
        other_layout = CanopySubbandLayout(parents, other_weights; nbnd_sw = nbnd)
        @test_throws ArgumentError solve_sw!(
            split.solver, f.as, f.lookup;
            rad_output = CanopyRadiationOutput(f.grid; canopy.ncanlay, nbnd_sw = nbnd, sw_layout = other_layout),
        )
        @test_throws DimensionMismatch solve_sw!(
            split.solver, f.as, f.lookup;
            rad_output = CanopyRadiationOutput(f.grid; ncanlay = 1, nbnd_sw = nbnd, sw_layout = layout),
        )
        for name in (
            :leaf_r, :leaf_t, :beta_dir, :beta_diffuse, :soil_alb_direct, :soil_alb_diffuse,
            :f_cab_band, :f_car_band,
        ), dims in ((nbnd, f.grid.ncol), (length(weights), f.grid.ncol - 1))
            wrong_canopy = replace_canopy_test_field(canopy, name, zeros(FT, dims))
            wrong_solver = replace_canopy_test_field(split.solver, :canopy, wrong_canopy)
            @test_throws DimensionMismatch solve_sw!(wrong_solver, f.as, f.lookup)
        end
        for (solver, nsw) in ((split.solver, length(weights)), (f.solver, nbnd))
            bcs = solver.bcs
            for name in (:sfc_alb_direct, :sfc_alb_diffuse),
                dims in ((nsw - 1, f.grid.ncol), (nsw, f.grid.ncol - 1))
                wrong_bcs = replace_canopy_test_field(bcs, name, zeros(FT, dims))
                wrong_solver = replace_canopy_test_field(solver, :bcs, wrong_bcs)
                @test_throws DimensionMismatch solve_sw!(wrong_solver, f.as, f.lookup)
            end
        end

        # A row for every band with unit weight follows exactly the original
        # arithmetic, including the direct and diffuse profiles.
        singleton = subband_fixture(
            f, CanopySubbandLayout(collect(1:nbnd), ones(FT, nbnd); nbnd_sw = nbnd), ones(FT, nbnd),
        )
        solve_sw!(f.solver, f.as, f.lookup; rad_output = f.output)
        solve_sw!(singleton.solver, f.as, f.lookup; rad_output = singleton.output)
        @inferred solve_sw!(split.solver, f.as, f.lookup; rad_output = split.output)
        atol = 32eps(FT)*maximum(f.solver.flux.flux_dn)
        for name in (:flux_up, :flux_dn, :flux_dn_dir, :flux_net)
            expected = getproperty(f.solver.flux, name)
            @test reinterpret(UInt8, vec(getproperty(singleton.solver.flux, name))) ==
                  reinterpret(UInt8, vec(expected))
            @test maximum(abs, getproperty(split.solver.flux, name) .- expected) <= atol
        end
        @test singleton.output.apar_by_subband == f.output.apar_by_band
        @test singleton.output.incident_by_subband == f.output.incident_by_band
        @test maximum(abs, split.output.apar_by_band .- f.output.apar_by_band) <= atol

        # Strongly absorbing red leaf, then successively brighter red-edge
        # and NIR leaf and soil. All atmospheric optical properties stay fixed.
        for (name, values) in (
            (:leaf_r, FT[0.04, 0.35, 0.47]),
            (:leaf_t, FT[0.02, 0.25, 0.48]),
            (:soil_alb_direct, FT[0.07, 0.40, 0.65]),
            (:soil_alb_diffuse, FT[0.10, 0.45, 0.70]),
        )
            getproperty(canopy, name)[intervals, :] .= values
            getproperty(f.solver.canopy, name)[red, :] .= sum(layout.weights[intervals] .* values)
        end
        lad = beta_leaves(FT(first(p["geometry"]["leaf_beta_alpha"])),
                          FT(first(p["geometry"]["leaf_beta_beta"])))
        for solver in (split.solver, f.solver)
            Canopy.fill_beta_dir!(solver.canopy, lad, solver.bcs.cos_zenith)
        end
        solve_sw!(split.solver, f.as, f.lookup; rad_output = split.output)
        solve_sw!(f.solver, f.as, f.lookup; rad_output = f.output)
        flux, output = split.solver.flux, split.output
        canopy_top = canopy.ncanlay + 1
        @test all(iszero, flux.flux_dn_dir[:, end])  # night with prescribed diffuse
        for band in 1:nbnd, column in axes(flux.flux_dn, 2)
            rows = layout.band_intervals[band]
            @test sum(output.incident_by_subband[rows, column]) ≈ output.incident_by_band[band, column] atol=atol
            for layer in 1:canopy.ncanlay
                @test sum(output.apar_by_subband[rows, layer, column]) ≈
                    output.apar_by_band[band, layer, column] atol=atol
            end
        end
        for column in axes(flux.flux_dn, 2)
            absorbed = sum(output.apar_by_subband[:, :, column])
            ground = flux.flux_dn[1, column] - flux.flux_up[1, column]
            reflected = flux.flux_up[canopy_top, column]
            @test flux.flux_dn[canopy_top, column] ≈ absorbed + ground + reflected atol=atol
        end
        @test maximum(abs, split.output.apar_by_band[red, :, :] .- f.output.apar_by_band[red, :, :]) > FT(0.1)
        red_absorbed = vec(sum(output.apar_by_subband[intervals, :, 1]; dims = 2))
        @test all(>(zero(FT)), red_absorbed)
        # Pin column one's band-10 transport independently of the band-mean
        # solve, which shares the production g-point-to-band mapping.
        @test maximum(abs, output.incident_by_subband[intervals, 1] .-
                           FT[103.4462, 41.5781, 67.4140]) <= FT(0.002)
        @test maximum(abs, red_absorbed .- FT[94.0936, 27.6133, 12.5885]) <= FT(0.002)
        @test red_absorbed[1] > layout.weights[first(intervals)]*sum(f.output.apar_by_band[red, :, 1])
        # Far-red pigments absorb energy even where the PAR selector is zero.
        canopy.f_cab_band[intervals, :] .= FT[0.7, 0.8, 0.4]
        canopy.f_car_band[intervals, :] .= FT[0.2, 0.1, 0.2]
        pigment_output = CanopyRadiationOutput(
            f.grid; canopy.ncanlay, nbnd_sw = nbnd, sw_layout = layout,
            par_subband_weights = par, η_car = FT(0.5),
        )
        solve_sw!(split.solver, f.as, f.lookup; rad_output = pigment_output)
        compute_canopy_radiation!(pigment_output, flux, nothing, canopy, f.grid.nlay, bounds)
        compute_canopy_radiation!(output, flux, nothing, canopy, f.grid.nlay, bounds)
        @test output.fAPAR[1] ≈ red_absorbed[1]/output.incident_by_subband[first(intervals), 1]
        @test output.green_apar ≈ FT(0.7) .* output.apar_by_subband[first(intervals), :, :]
        @test pigment_output.green_apar ≈ FT(0.8) .* output.apar_by_subband[first(intervals), :, :]
        first_absorption, first_incidence = copy(output.apar_by_subband), copy(output.incident_by_subband)
        first_flux = copy(flux.flux_up)
        solve_sw!(split.solver, f.as, f.lookup; rad_output = output)
        @test output.apar_by_subband == first_absorption
        @test output.incident_by_subband == first_incidence
        solve_sw!(split.solver, f.as, f.lookup)
        @test flux.flux_up == first_flux
    end
end

@testset "Split g-point against independent full-column solves" begin
    for FT in (Float32, Float64)
        context = ClimaComms.SingletonCommsContext(ClimaComms.CPUSingleThreaded())
        nlay, ncanlay = 3, 2
        grid = RRTMGP.RRTMGPGridParams(FT; context, nlay, ncol = 1)
        layout = CanopySubbandLayout([1, 1, 1], FT[0.5, 0.1875, 0.3125]; nbnd_sw = 1)
        canopy = CanopyState(grid; ncanlay, nbnd_sw = 1, nbnd_lw = 1, sw_layout = layout)
        canopy.lai_layer[:, 1] .= FT[0.55, 1.2]
        canopy.G_dir .= FT(0.53)
        canopy.G_hemi .= FT(0.5)
        for (name, values) in (
            (:leaf_r, FT[0.03, 0.35, 0.55]),
            (:leaf_t, FT[0.02, 0.35, 0.43]),
            (:beta_dir, FT[0.35, 0.45, 0.52]),
            (:beta_diffuse, FT[0.4, 0.48, 0.50]),
            (:soil_alb_direct, FT[0.04, 0.5, 0.8]),
            (:soil_alb_diffuse, FT[0.06, 0.55, 0.85]),
        )
            getproperty(canopy, name)[:, 1] .= values
        end
        toa_flux, toa_diffuse, mu = FT(190), FT(20), FT(0.75)
        top = nlay + ncanlay + 1
        canopy_top = ncanlay + 1
        incoming = Float64(toa_flux*mu + toa_diffuse)
        atol = 16eps(FT)*incoming
        solver = TwoStreamSWCanopyRTE(
            grid; canopy, cos_zenith = [mu], toa_flux = [toa_flux],
            inc_flux_diffuse = fill(toa_diffuse, 1, 1),
        )
        (; bcs, op_atm, src_exp, fluxb) = solver
        workspace = RRTMGP.RTESolver.prepare_canopy_subbands(context.device, canopy, bcs, FT)
        for (sky, props) in (
            ("clear", (0.16, 0.65, 0.05)),
            ("hazy", (0.65, 0.93, 0.60)),
            ("cloudy", (7.5, 0.9999, 0.85)),
        )
            @testset "$FT $sky" begin
                τ, ssa, g = props
                op_atm.τ[:, 1] .= FT[0.1, τ, 0.06]
                op_atm.ssa[:, 1] .= FT[0.45, ssa, 0.7]
                op_atm.g[:, 1] .= FT[0.03, g, 0.02]
                output = CanopyRadiationOutput(grid; ncanlay, nbnd_sw = 1, sw_layout = layout)
                @inferred RRTMGP.RTESolver.rte_sw_subbands!(
                    op_atm, src_exp, bcs, fluxb, one(FT), 1, 1:3, 1, canopy, workspace, output,
                )

                # Each legacy solve sees just one interval's canopy and an
                # independently scaled beam and top-of-atmosphere diffuse flux.
                expected_up, expected_dn, expected_beam = zeros(top), zeros(top), zeros(top)
                atmospheric_absorption = 0.0
                for j in 1:3
                    single = CanopyState(grid; ncanlay, nbnd_sw = 1, nbnd_lw = 1)
                    for name in (:lai_layer, :G_dir, :G_hemi)
                        copyto!(getproperty(single, name), getproperty(canopy, name))
                    end
                    for name in (:leaf_r, :leaf_t, :beta_dir, :beta_diffuse, :soil_alb_direct, :soil_alb_diffuse)
                        getproperty(single, name)[1, 1] = getproperty(canopy, name)[j, 1]
                    end
                    weight = layout.weights[j]
                    reference = TwoStreamSWCanopyRTE(
                        grid; canopy = single, cos_zenith = [mu], toa_flux = [weight*toa_flux],
                        inc_flux_diffuse = fill(weight*toa_diffuse, 1, 1),
                    )
                    fill_canopy_sw_optics!(reference.op_exp, op_atm, single, 1, 1, nlay)
                    RRTMGP.RTESolver.rte_sw_2stream!(
                        reference.op_exp, reference.src_exp, reference.bcs, reference.fluxb,
                        one(FT), 1, 1, 1, top, 1, single,
                    )
                    ref = reference.fluxb
                    expected_up .+= vec(ref.flux_up)
                    expected_dn .+= vec(ref.flux_dn)
                    expected_beam .+= vec(ref.flux_dn_dir)
                    @test output.incident_by_subband[j, 1] ≈ ref.flux_dn[canopy_top] atol=atol rtol=0
                    for layer in 1:ncanlay
                        absorbed = Float64(ref.flux_dn[layer + 1]) + ref.flux_up[layer] -
                                   ref.flux_dn[layer] - ref.flux_up[layer + 1]
                        @test output.apar_by_subband[j, layer, 1] ≈ absorbed atol=atol rtol=0
                    end
                    atmospheric_absorption += Float64(ref.flux_dn[top]) - ref.flux_up[top] -
                                              ref.flux_dn[canopy_top] + ref.flux_up[canopy_top]
                end
                # Full profiles include ground, canopy top, and TOA upward.
                @test maximum(abs, vec(fluxb.flux_up) .- expected_up) <= atol
                @test maximum(abs, vec(fluxb.flux_dn) .- expected_dn) <= atol
                @test maximum(abs, vec(fluxb.flux_dn_dir) .- expected_beam) <= atol
                ground = Float64(fluxb.flux_dn[1]) - fluxb.flux_up[1]
                absorbed = sum(Float64, output.apar_by_subband)
                canopy_incident = sum(Float64, output.incident_by_subband)
                @test canopy_incident ≈ fluxb.flux_dn[canopy_top] atol=atol rtol=0
                @test canopy_incident ≈ absorbed + ground + fluxb.flux_up[canopy_top] atol=atol rtol=0
                @test incoming ≈ absorbed + ground + atmospheric_absorption + fluxb.flux_up[top] atol=atol rtol=0
            end
        end
    end
end

@testset "Many Float32 intervals conserve a transparent column" begin
    FT = Float32
    context = ClimaComms.SingletonCommsContext(ClimaComms.CPUSingleThreaded())
    grid = RRTMGP.RRTMGPGridParams(FT; context, nlay = 1, ncol = 1)
    ninterval = 16_000
    layout = CanopySubbandLayout(ones(Int, ninterval), fill(inv(FT(ninterval)), ninterval); nbnd_sw = 1)
    canopy = CanopyState(grid; ncanlay = 1, nbnd_sw = 1, nbnd_lw = 1, sw_layout = layout)
    solver = TwoStreamSWCanopyRTE(grid; canopy, cos_zenith = FT[1], toa_flux = FT[1])
    (; bcs, op_atm, src_exp, fluxb) = solver
    fill!(op_atm.τ, 0)
    fill!(op_atm.ssa, 0)
    fill!(op_atm.g, 0)
    output = CanopyRadiationOutput(grid; ncanlay = 1, nbnd_sw = 1, sw_layout = layout)
    workspace = RRTMGP.RTESolver.prepare_canopy_subbands(context.device, canopy, bcs, FT)
    RRTMGP.RTESolver.rte_sw_subbands!(
        op_atm, src_exp, bcs, fluxb, one(FT), 1, 1:ninterval, 1, canopy, workspace, output,
    )
    @test fluxb.flux_dn[1] ≈ 1 atol=eps(FT) rtol=0
    @test fluxb.flux_dn[2] - fluxb.flux_dn[1] ≈ 0 atol=eps(FT) rtol=0
    @test all(iszero, output.apar_by_subband)
    @test sum(Float64, output.incident_by_subband) ≈ 1 atol=eps(FT) rtol=0
end

@testset "PROSPECT split endpoints" begin
    for FT in (Float32, Float64)
        context = ClimaComms.SingletonCommsContext(ClimaComms.CPUSingleThreaded())
        grid = RRTMGP.RRTMGPGridParams(FT; context, nlay = 1, ncol = 1)
        layout = CanopySubbandLayout([1, 1, 1], FT[0.5, 0.25, 0.25]; nbnd_sw = 1)
        split = CanopyState(grid; ncanlay = 1, nbnd_sw = 1, nbnd_lw = 1, sw_layout = layout)
        whole = CanopyState(grid; ncanlay = 1, nbnd_sw = 1, nbnd_lw = 1)
        leaf = CanopyOptics.LeafProspectProProperties{FT}(
            N = FT(1.4), Ccab = FT(40), Ccar = FT(10), Canth = FT(0.5), Cbrown = FT(0),
            Cw = FT(0.012), Cm = FT(0), Cprot = FT(0.001), Ccbc = FT(0.009),
        )
        wavelengths = 625:778
        opti = CanopyOptics.createLeafOpticalStruct((625.0:779.0) * u"nm")
        T, R = CanopyOptics.prospect(leaf, opti)
        bounds = FT(1e7) ./ FT[700 730 778; 625 700 730]
        @test all(Canopy.fill_leaf_optics!(split, leaf, opti, bounds))
        for (row, λ) in enumerate((625:699, 700:729, 730:778))
            samples = λ .- first(wavelengths) .+ 1
            @test split.leaf_r[row, 1] ≈ sum(R[samples])/length(samples) rtol=2eps(FT)
            @test split.leaf_t[row, 1] ≈ sum(T[samples])/length(samples) rtol=2eps(FT)
        end
        # Use exactly representable 625 and 640 nm boundaries to exercise
        # the unsplit helper's inclusive wavelength comparison.
        @test all(Canopy.fill_leaf_optics!(whole, leaf, opti, reshape(Any[FT(15625), FT(16000)], 2, 1)))
        @test whole.leaf_r[1, 1] ≈ sum(R[1:16])/16 rtol=2eps(FT)
        @test whole.leaf_t[1, 1] ≈ sum(T[1:16])/16 rtol=2eps(FT)
    end
end
