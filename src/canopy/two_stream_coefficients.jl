"""Numerical controls for the thin-slab source expansion; no empirical optical parameters."""
struct TwoStreamNumerics{FT}
    thin_norm::FT
    source_terms::Int
    function TwoStreamNumerics(thin_norm::FT, source_terms::Int) where {FT}
        isfinite(thin_norm) && thin_norm > zero(FT) ||
            throw(ArgumentError("thin_norm must be positive"))
        source_terms > 0 ||
            throw(ArgumentError("source_terms must be positive"))
        new{FT}(thin_norm, source_terms)
    end
end
TwoStreamNumerics(
    ::Type{FT};
    thin_norm = one(FT)/FT(2),
    source_terms = precision(FT),
) where {FT <: AbstractFloat} = TwoStreamNumerics(FT(thin_norm), source_terms)

"""
    canopy_layer_coeffs(absorption, backscatter, beam_up, beam_down, extinction, lai, numerics)

Two-stream flux coefficients `(Rdir,Tdir,Tbeam,Rdif,Tdif)` from independent rates
per one-sided LAI. Diffuse absorption/backscatter do not depend on solar angle.
The source is integrated with a thin-slab matrix-exponential series and doubling.
The conservative diffuse limit is analytic; no absorptance floor or flux clipping.
"""
@inline function canopy_layer_coeffs(
    absorption::FT,
    backscatter::FT,
    beam_up::FT,
    beam_down::FT,
    extinction::FT,
    lai::FT,
    numerics::TwoStreamNumerics{FT},
) where {FT}
    iszero(lai) && return (zero(FT), zero(FT), one(FT), zero(FT), one(FT))
    a, b, k = absorption+backscatter, backscatter, extinction
    h = lai
    doublings = 0
    while h*max(a+b, k)>numerics.thin_norm
        h /= FT(2)
        doublings += 1
    end
    m = sqrt(absorption*(absorption+FT(2)*b))
    z = m*h
    attenuation = exp(-z)
    v = iszero(m) ? h : -expm1(-FT(2)*z)/(FT(2)*m)
    denominator = (one(FT)+attenuation^2)/FT(2)+a*v
    r, t = b*v/denominator, attenuation/denominator
    # Third column of exp(h*[-a b sd; -b a -su; 0 0 -k]).
    td, tu, tb = zero(FT), zero(FT), one(FT)
    md, mu = zero(FT), zero(FT)
    for j in
        1:(iszero(beam_up) && iszero(beam_down) ? 0 : numerics.source_terms)

        f = h/FT(j)
        td, tu, tb =
            f*(-a*td+b*tu+beam_down*tb), f*(-b*td+a*tu-beam_up*tb), -f*k*tb
        md += td
        mu += tu
        # The thin-slab generator is bounded: later terms decay factorially.
        # Stop once all three coupled increments are below source roundoff;
        # this also avoids costly Float32 subnormal arithmetic on CPUs.
        if max(abs(td), abs(tu), abs(tb)) <= eps(FT)*max(abs(md), abs(mu))
            break
        end
    end
    u = -mu*t
    d = md+b*(iszero(m) ? h : sinh(z)/m)*u
    beam = exp(-k*h)
    for _ in 1:doublings
        inverse = inv(one(FT)-r*r)
        r, t, u, d, beam = r+t*t*r*inverse,
        t*t*inverse,
        u+t*(r*d+u*beam)*inverse,
        d*beam+t*(d+r*u*beam)*inverse,
        beam*beam
    end
    return (u, d, beam, r, t)
end

@inline function canopy_layer_coeffs(
    canopy,
    layer,
    band,
    column,
    mu0::FT,
) where {FT}
    @inbounds begin
        omega = canopy.leaf_r[band, column]+canopy.leaf_t[band, column]
        diffuse_extinction = FT(2)*canopy.G_hemi[column]
        k = mu0>zero(FT) ? canopy.G_dir[column]/mu0 : zero(FT)
        beta = canopy.beta_dir[band, column]
        return canopy_layer_coeffs(
            (one(FT)-omega)*diffuse_extinction,
            omega*canopy.beta_diffuse[band, column]*diffuse_extinction,
            omega*beta*k,
            omega*(one(FT)-beta)*k,
            k,
            canopy.lai_layer[layer, column],
            canopy.numerics,
        )
    end
end
