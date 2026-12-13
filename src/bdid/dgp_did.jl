# Data Generating Processes for Semiparametric Bayesian DiD validation,
# reproducing Sections 6.1 and 7.1 of Breunig, Liu, & Yu (2024, v4) and
# Sant'Anna & Zhao (2020), plus a synthetic staggered-adoption panel generator.

"""
    make_did_SZ2020(n; dgp=1, tau=0.0, clustered=false, cluster_size=10,
                    rho=0.5, rng=Random.default_rng())

Generate synthetic two-period panel DiD data following DGPs 1–4 of Sant'Anna
and Zhao (2020) and Sections 6.1 & 7.1 of Breunig, Liu, and Yu (2024, v4).

Covariates `X` are nonlinear transformations of `V ~ N(0, I_4)` standardized to
zero mean and unit variance:
- `dgp = 1`: both propensity and outcome trend linear in `X`
- `dgp = 2`: propensity nonlinear in `X` (linear in `V`), outcome trend linear in `X`
- `dgp = 3`: propensity linear in `X`, outcome trend nonlinear in `X` (linear in `V`)
- `dgp = 4`: both propensity and outcome trend nonlinear in `X` (linear in `V`)

When `clustered = true`, outcome error terms `(ε_1, ε_2(0), ε_2(1))` follow the
equi-correlated Moulton block-diagonal structure with cluster size
`cluster_size` and intra-cluster correlation `rho` (Section 7.1).

Returns a `DataFrame` with columns `:y0`, `:y1`, `:dy`, `:d`, `:X1..:X4` (and
`:cluster` when `clustered = true`). The true ATT is `tau`.
"""
function make_did_SZ2020(
        n::Int = 1000;
        dgp::Int = 1,
        tau::Real = 0.0,
        clustered::Bool = false,
        cluster_size::Int = 10,
        rho::Real = 0.5,
        rng::AbstractRNG = Random.default_rng(),
    )
    dgp in 1:4 || throw(ArgumentError("dgp must be 1, 2, 3, or 4; got $dgp"))
    n >= 4 || throw(ArgumentError("n must be at least 4"))
    if clustered
        cluster_size >= 2 || throw(ArgumentError("cluster_size must be at least 2"))
        0.0 <= rho < 1.0 || throw(ArgumentError("rho must lie in [0, 1)"))
    end

    V = randn(rng, n, 4)
    X_raw = Matrix{Float64}(undef, n, 4)
    @inbounds for i in 1:n
        v1, v2, v3, v4 = V[i, 1], V[i, 2], V[i, 3], V[i, 4]
        X_raw[i, 1] = exp(0.5 * v1)
        X_raw[i, 2] = 10.0 + v2 / (1.0 + exp(0.5 * v1))
        X_raw[i, 3] = (0.6 + v1 * v3 / 25.0)^3
        X_raw[i, 4] = (20.0 + v2 + v4)^2
    end
    X = (X_raw .- mean(X_raw; dims = 1)) ./ std(X_raw; dims = 1)

    g_fn(W) = @. 0.75 * (-W[:, 1] + 0.5 * W[:, 2] - 0.25 * W[:, 3] - 0.1 * W[:, 4])
    mu_fn(W) = @. 210.0 + 27.4 * W[:, 1] + 13.7 * (W[:, 2] + W[:, 3] + W[:, 4])

    W_ps = (dgp == 1 || dgp == 3) ? X : V
    W_or = (dgp == 1 || dgp == 2) ? X : V

    logits = g_fn(W_ps)
    probs = _bdid_sigmoid.(logits)
    D = Float64.(rand(rng, n) .< probs)

    mu = mu_fn(W_or)
    alpha_fe = randn(rng, n)

    if !clustered
        eps1 = randn(rng, n)
        eps2_0 = randn(rng, n)
        eps2_1 = randn(rng, n)
        cluster_ids = nothing
    else
        n_clusters = cld(n, cluster_size)
        cluster_ids = [cld(i, cluster_size) for i in 1:n]
        s_common = sqrt(Float64(rho))
        s_idio = sqrt(1.0 - Float64(rho))
        function _moulton_error()
            c_shocks = randn(rng, n_clusters)
            e = Vector{Float64}(undef, n)
            @inbounds for i in 1:n
                e[i] = s_common * c_shocks[cluster_ids[i]] + s_idio * randn(rng)
            end
            return e
        end
        eps1 = _moulton_error()
        eps2_0 = _moulton_error()
        eps2_1 = _moulton_error()
    end

    Y0 = @. mu + D * mu + alpha_fe + eps1
    Y1_0 = @. 2.0 * mu + D * mu + alpha_fe + eps2_0
    Y1_1 = @. Y1_0 + Float64(tau) + (eps2_1 - eps2_0)
    Y1 = @. D * Y1_1 + (1.0 - D) * Y1_0
    dY = Y1 .- Y0

    df = DataFrame(
        y0 = Y0,
        y1 = Y1,
        dy = dY,
        d = D,
        X1 = X[:, 1],
        X2 = X[:, 2],
        X3 = X[:, 3],
        X4 = X[:, 4],
    )
    if cluster_ids !== nothing
        df.cluster = cluster_ids
    end
    return df
end

"""
    make_staggered_did(n=600; periods=1:4, cohorts=[2, 3],
                       effects=Dict((2,2)=>1.0, (2,3)=>1.5, (2,4)=>2.0,
                                    (3,3)=>2.5, (3,4)=>3.0),
                       rng=Random.default_rng())

Generate a balanced multi-period panel dataset with staggered treatment entry,
covariate-dependent nonlinear trends, and heterogeneous cohort-time ATT(g, t)
for testing [`StaggeredBayesDiDModel`](@ref).

Returns a long-format `DataFrame` with columns `:id`, `:time`, `:cohort` (`0`
for never-treated), `:y`, `:X1`, `:X2`.
"""
function make_staggered_did(
        n::Int = 600;
        periods::AbstractVector{Int} = 1:4,
        cohorts::Vector{Int} = [2, 3],
        effects::Dict{Tuple{Int, Int}, Float64} = Dict(
            (2, 2) => 1.0, (2, 3) => 1.5, (2, 4) => 2.0,
            (3, 3) => 2.5, (3, 4) => 3.0,
        ),
        rng::AbstractRNG = Random.default_rng(),
    )
    T = length(periods)
    X = randn(rng, n, 2)
    alpha_fe = randn(rng, n)

    # Assign cohorts depending on X (creating selection on observables)
    cohort = zeros(Int, n)
    n_c = length(cohorts)
    for i in 1:n
        logits = vcat(0.0, [0.4 * k * X[i, 1] - 0.3 * X[i, 2] for k in 1:n_c])
        m = maximum(logits)
        probs = exp.(logits .- m)
        probs ./= sum(probs)
        u = rand(rng)
        cum = probs[1]
        assigned = 0
        for k in 1:n_c
            if u <= cum
                break
            end
            cum += probs[k + 1]
            assigned = cohorts[k]
        end
        cohort[i] = assigned
    end

    rows = n * T
    id_col = Vector{Int}(undef, rows)
    time_col = Vector{Int}(undef, rows)
    cohort_col = Vector{Int}(undef, rows)
    y_col = Vector{Float64}(undef, rows)
    x1_col = Vector{Float64}(undef, rows)
    x2_col = Vector{Float64}(undef, rows)

    pos = 0
    for i in 1:n
        g = cohort[i]
        x1, x2 = X[i, 1], X[i, 2]
        trend_slope = 0.8 * x1 + 0.5 * x2^2
        for (t_idx, t) in enumerate(periods)
            pos += 1
            id_col[pos] = i
            time_col[pos] = t
            cohort_col[pos] = g
            x1_col[pos] = x1
            x2_col[pos] = x2
            tau_gt = (g > 0 && t >= g) ? get(effects, (g, t), 0.0) : 0.0
            y_col[pos] = alpha_fe[i] + 0.5 * t_idx + (t_idx - 1) * trend_slope + tau_gt + randn(rng)
        end
    end

    return DataFrame(
        id = id_col,
        time = time_col,
        cohort = cohort_col,
        y = y_col,
        X1 = x1_col,
        X2 = x2_col,
    )
end
