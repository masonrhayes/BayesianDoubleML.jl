# Fitting routines for Semiparametric Bayesian Difference-in-Differences:
# - Algorithm 1 (OR Bayes, i.i.d.)
# - Algorithm 2 (DR Bayes, full sample)
# - Algorithm 3 (Clustered OR/DR Bayes)
# - Algorithm 4 (DR Bayes, K-fold cross-fitted)
# - Section 7.2 / Corollary 7.1 (Staggered entry group-time ATT(g, t))

function _equal_tailed_interval(samples::Vector{Float64}, level::Float64)
    tail = (1.0 - level) / 2.0
    qs = quantile(samples, [tail, 1.0 - tail])
    return (qs[1], qs[2])
end

"""
Create `K` stratified folds (at the observation level, or at the cluster level
when `clusters !== nothing`, following Footnote 9 of Breunig et al., 2024, v4).
"""
function _make_did_folds(
        rng::AbstractRNG,
        D::Vector{Float64},
        clusters::Union{Nothing, Vector{Int}},
        K::Int,
    )
    n = length(D)
    folds = [Int[] for _ in 1:K]

    if clusters === nothing
        trt_idx = findall(==(1.0), D)
        ctrl_idx = findall(==(0.0), D)
        length(trt_idx) >= K || throw(
            ArgumentError("n_folds=$K exceeds the number of treated units ($(length(trt_idx)))"),
        )
        length(ctrl_idx) >= 2 * K || throw(
            ArgumentError("n_folds=$K requires at least $(2 * K) control units, got $(length(ctrl_idx))"),
        )
        shuffle!(rng, trt_idx)
        shuffle!(rng, ctrl_idx)
        for (pos, idx) in enumerate(trt_idx)
            push!(folds[mod1(pos, K)], idx)
        end
        for (pos, idx) in enumerate(ctrl_idx)
            push!(folds[mod1(pos, K)], idx)
        end
    else
        # Group observation indices by cluster
        cluster_obs = Dict{Int, Vector{Int}}()
        for i in 1:n
            c = clusters[i]
            vec_c = get!(cluster_obs, c, Int[])
            push!(vec_c, i)
        end
        n_cl = length(cluster_obs)
        n_cl >= K || throw(
            ArgumentError("n_folds=$K exceeds the number of clusters ($n_cl)"),
        )
        groups = shuffle!(rng, collect(values(cluster_obs)))
        arms = [(count(i -> D[i] == 1, rows), count(i -> D[i] == 0, rows)) for rows in groups]
        # Place mixed clusters first; assign pure clusters largest first to
        # the fold shortest on their arm. Random order breaks cluster ties.
        function priority(i)
            nt, nc = arms[i]
            return (nt > 0 && nc > 0, min(nc, 2), length(groups[i]))
        end
        order = sortperm(eachindex(groups); by = priority, rev = true)
        treated = zeros(Int, K)
        controls = zeros(Int, K)
        for i in order
            nt, nc = arms[i]
            k = argmin(1:K) do j
                gain = min(nt, max(0, 1 - treated[j])) + min(nc, max(0, 2 - controls[j]))
                load = nt * treated[j] + nc * controls[j]
                return (-gain, load, length(folds[j]))
            end
            append!(folds[k], groups[i])
            treated[k] += nt
            controls[k] += nc
        end
    end

    for k in 1:K
        sort!(folds[k])
        n_t_k = count(i -> D[i] == 1.0, folds[k])
        n_c_k = length(folds[k]) - n_t_k
        (n_t_k >= 1 && n_c_k >= 2) || throw(
            ArgumentError(
                "Fold $k has too few treated ($n_t_k) or control ($n_c_k) units; " *
                    "reduce n_folds (currently $K)",
            ),
        )
    end
    return folds
end

function _standardize_control_outcome(y0::AbstractVector{Float64})
    y_mean = mean(y0)
    y_sd = std(y0)
    scale = (isfinite(y_sd) && y_sd > 1.0e-12) ? y_sd : 1.0
    y0_s = (y0 .- y_mean) ./ scale
    return y0_s, y_mean, scale
end

"""
Evaluate the OR Bayes (Algorithm 1 / Algorithm 3) ATT posterior draws.
"""
function _fit_bayes_did_or(
        model::BayesDiDModel,
        method::BayesDiDORMethod,
        n_samples::Int,
        level::Float64,
        rng::AbstractRNG;
        use_threads::Bool = true,
    )
    ctrl_idx = findall(==(0.0), model.D)
    trt_idx = findall(==(1.0), model.D)
    X0 = model.X[ctrl_idx, :]
    X1 = model.X[trt_idx, :]
    y0 = model.delta_Y[ctrl_idx]
    y1 = model.delta_Y[trt_idx]

    y0_s, y_mean, y_scale = _standardize_control_outcome(y0)
    gp = _fit_gp(
        X0, y0_s;
        use_threads,
        n_restarts = method.n_restarts,
        max_iter = method.max_iter,
        rng = rng,
    )

    mean_1_s, factor_1_s = _gp_posterior_treated(gp, X0, y0_s, X1)

    residual = @. y1 - (y_mean + y_scale * mean_1_s)
    draws = _att_draws(rng, residual, factor_1_s, y_scale, model.clusters, trt_idx, n_samples)
    return _did_result(model, draws, level, :or_bayes, [gp.hp])
end

"""
Run the DR Bayes posterior draw step on one fold (or full sample) given pilot
propensities `pi_hat`, treated proportion `pi_bar`, and pilot outcome mean
`m_pilot` (on the original outcome scale) evaluated on the active indices.
"""
function _dr_fold_posterior_draws(
        delta_Y::AbstractVector{Float64},
        D::AbstractVector{Float64},
        X::AbstractMatrix{Float64},
        clusters::Union{Nothing, AbstractVector{Int}},
        pi_hat::Vector{Float64},
        pi_bar::Float64,
        m_pilot::Vector{Float64},
        method::BayesDiDDRMethod,
        n_samples::Int,
        warm_theta::Union{Nothing, Vector{Float64}},
        rng::AbstractRNG;
        gp::Union{Nothing, _GPFit} = nothing,
    )
    n_k = length(D)
    ctrl_idx = findall(==(0.0), D)
    trt_idx = findall(==(1.0), D)
    n_c = length(ctrl_idx)

    X0 = X[ctrl_idx, :]
    X1 = X[trt_idx, :]
    y0 = delta_Y[ctrl_idx]
    y1 = delta_Y[trt_idx]

    y0_s, y_mean, y_scale = _standardize_control_outcome(y0)
    if gp === nothing
        gp = _fit_gp(
            X0, y0_s;
            n_restarts = warm_theta === nothing ? method.n_restarts : 1,
            max_iter = method.max_iter,
            warm_start = warm_theta,
            rng = rng,
        )
    end
    hp = gp.hp

    gamma_0, gamma_D = _riesz_representer(D, pi_hat, pi_bar)
    g0 = gamma_0[ctrl_idx]
    g1 = gamma_0[trt_idx]

    # Prior adjustment scale (Algorithm 2 / Algorithm 4, Appendix G):
    # ς_n = c_ς * ν * log(n_c) / (sqrt(n_c) * Γ_n)
    Gamma_n = mean(abs, g0)
    varsigma = if method.prior_scale > 0.0 && Gamma_n > 0.0 && n_c > 1
        method.prior_scale * hp.nu * log(float(n_c)) / (sqrt(float(n_c)) * Gamma_n)
    else
        0.0
    end

    u0 = g0 ./ float(n_k)
    mean_phi_s, factor_phi_s = _gp_posterior_dr_subspace!(
        gp, X0, y0_s, X1, g0, g1, u0, varsigma,
    )

    # Back-transform the (n_t + 1)-dimensional posterior to original outcome scale:
    # ϕ_0 = u0' * (y_mean * 1 + y_scale * m0_s) = y_mean * sum(u0) + y_scale * ϕ_{0,s}
    # m_{1,j} = y_mean + y_scale * m_{1,j,s}
    phi0_shift = y_mean * sum(u0) + y_scale * mean_phi_s[1]
    mean_1 = @views y_mean .+ y_scale .* mean_phi_s[2:end]

    # Scalar pilot correction term: c_pilot = (1/n_k) ∑_i γ̂(D_i, X_i) m̂(X_i)
    c_pilot = dot(gamma_D, m_pilot) / float(n_k)
    trt_gamma_weight = inv(float(n_k) * pi_bar)

    # τ̌_η^s = w_1^s' ΔY_1 - c_pilot + ϕ_0^s + ∑_j (1/(n_k π̄̂) - w_{1,j}^s) m_{1,j}^s
    F = @view factor_phi_s[2:end, :]
    correction = vec(sum(F; dims = 1))
    correction .= view(factor_phi_s, 1, :) .+ trt_gamma_weight .* correction
    offset = phi0_shift - c_pilot + trt_gamma_weight * sum(mean_1)
    att_draws = _att_draws(rng, y1 .- mean_1, F, y_scale, clusters, trt_idx, n_samples; offset, correction)
    return att_draws, hp, varsigma * y_scale
end

function _did_fold_pilot(X, D, X_sd, in_idx, method)
    in_mask = falses(length(D))
    in_mask[in_idx] .= true
    off_idx = findall(!, in_mask)
    X_off = X[off_idx, :]
    D_off = D[off_idx]
    X_in = X[in_idx, :]

    # Fit both transformations on the complement. Constant columns retain
    # their original measurement units.
    center = mean(X_off; dims = 1)
    scale = std(X_off; dims = 1)
    for j in axes(X_off, 2)
        if allequal(view(X_off, :, j))
            scale[j] = inv(X_sd[j])
        end
    end
    X_off .= (X_off .- center) ./ scale
    X_in .= (X_in .- center) ./ scale
    bounds = (method.propensity_lower, method.propensity_upper)
    pi_hat_in, clip_k = _estimate_propensity(method.propensity, X_off, D_off, X_in, bounds)
    off_ctrl = findall(==(0.0), D_off)
    return (;
        X_in, X0_off = X_off[off_ctrl, :], controls = off_idx[off_ctrl],
        pi_hat_in, clip_k, pi_bar_off = mean(D_off),
    )
end

"""
Fit DR Bayes (Algorithm 2 when `n_folds == 1`, or K-fold cross-fitted
Algorithm 4 when `n_folds >= 2`).
"""
function _fit_bayes_did_dr(
        model::BayesDiDModel,
        method::BayesDiDDRMethod,
        n_samples::Int,
        level::Float64,
        rng::AbstractRNG;
        use_threads::Bool = true,
        pilots = nothing,
    )
    bounds = (method.propensity_lower, method.propensity_upper)
    if model.clusters !== nothing
        sizes = zeros(Int, model.n_clusters)
        for c in model.clusters
            sizes[c] += 1
        end
        allequal(sizes) || throw(ArgumentError("Clustered DR requires equal cluster sizes in the estimation sample; use BayesDiDOR() for unequal cluster sizes."))
    end

    if method.n_folds == 1
        # Algorithm 2 (full sample)
        pi_bar = mean(model.D)
        pi_hat, clipped_frac = pilots === nothing ? _estimate_propensity(
                method.propensity, model.X, model.D, model.X, bounds,
            ) : pilots

        # Pilot outcome regression m̂(x): exact closed-form GP posterior mean (Eq. 3.8)
        ctrl_idx = findall(==(0.0), model.D)
        X0 = model.X[ctrl_idx, :]
        y0 = model.delta_Y[ctrl_idx]
        y0_s, y_mean, y_scale = _standardize_control_outcome(y0)
        gp = _fit_gp(
            X0, y0_s;
            use_threads,
            n_restarts = method.n_restarts,
            max_iter = method.max_iter,
            rng = rng,
        )
        m_pilot = y_mean .+ y_scale .* _gp_posterior_mean(gp, X0, y0_s, model.X)

        att_samples, hp_adj, varsigma_orig = _dr_fold_posterior_draws(
            model.delta_Y, model.D, model.X, model.clusters,
            pi_hat, pi_bar, m_pilot, method, n_samples, nothing, rng; gp,
        )
        return _did_result(
            model, att_samples, level, :dr_bayes, [hp_adj];
            clipped_fraction = clipped_frac, varsigma = [varsigma_orig]
        )
    end

    # Algorithm 4 (K-fold cross-fitting)
    K = method.n_folds
    folds = pilots === nothing ? _make_did_folds(rng, model.D, model.clusters, K) : pilots.folds

    # Deterministic per-fold RNGs ensure thread-count-independent reproducibility
    fold_rngs = [MersenneTwister(rand(rng, UInt64)) for _ in 1:K]
    fold_draws = Vector{Vector{Float64}}(undef, K)
    fold_hps = Vector{GPHyperparameters}(undef, K)
    pilot_converged = Vector{Bool}(undef, K)
    fold_clipped = Vector{Float64}(undef, K)
    fold_varsigma = Vector{Float64}(undef, K)
    fold_sizes = [length(f) for f in folds]

    function _run_fold(k::Int)
        frng = fold_rngs[k]
        in_idx = folds[k]
        pilot = pilots === nothing ? _did_fold_pilot(model.X, model.D, model.stats.X_sd, in_idx, method) : pilots.fitted[k]
        (; X_in, X0_off, controls, pi_hat_in, clip_k, pi_bar_off) = pilot
        D_in = model.D[in_idx]
        dY_in = model.delta_Y[in_idx]
        clusters_in = model.clusters === nothing ? nothing : model.clusters[in_idx]

        # Off-fold pilot GP posterior mean m̂^{(-k)}(X_in)
        y0_off_s, y_off_mean, y_off_scale = _standardize_control_outcome(view(model.delta_Y, controls))
        pilot_gp = _fit_gp(
            X0_off, y0_off_s;
            n_restarts = method.n_restarts,
            max_iter = method.max_iter,
            rng = frng,
        )
        m_pilot_in = y_off_mean .+ y_off_scale .* _gp_posterior_mean(pilot_gp, X0_off, y0_off_s, X_in)

        draws_k, hp_k, vs_k = _dr_fold_posterior_draws(
            dY_in, D_in, X_in, clusters_in,
            pi_hat_in, pi_bar_off, m_pilot_in, method, n_samples, method.warm_start_folds ? pilot_gp.theta : nothing, frng,
        )
        fold_draws[k] = draws_k
        fold_hps[k] = hp_k
        pilot_converged[k] = pilot_gp.hp.converged
        fold_clipped[k] = clip_k
        fold_varsigma[k] = vs_k
        return nothing
    end

    if use_threads && Threads.nthreads() > 1
        Threads.@threads for k in 1:K
            _run_fold(k)
        end
    else
        for k in 1:K
            _run_fold(k)
        end
    end

    # Algorithm 4 averages draws by fold; clipping is a fraction of observations.
    att_samples = zeros(Float64, n_samples)
    total_clipped = 0.0
    inv_n = inv(float(model.n))
    for k in 1:K
        wk = fold_sizes[k] * inv_n
        @. att_samples += fold_draws[k] / K
        total_clipped += wk * fold_clipped[k]
    end

    return _did_result(
        model, att_samples, level, :dr_bayes, fold_hps;
        pilot_converged, clipped_fraction = total_clipped, varsigma = fold_varsigma
    )
end

function _did_result(
        model, draws, level, variant, hps;
        pilot_converged = Bool[], clipped_fraction = 0.0, varsigma = Float64[]
    )
    hpd = hpd_interval(draws; level)
    return BayesDiDResult(
        draws, mean(draws), std(draws), _equal_tailed_interval(draws, level),
        (hpd.lower, hpd.upper), level, variant, length(hps),
        model.n_treated, model.n_control, model.n_clusters, hps,
        pilot_converged, clipped_fraction, varsigma,
    )
end

_did_cells(r::BayesDiDResult) = (r,)
_did_cells(r::StaggeredBayesDiDResult) = r.cell_results

function _gp_counts(result)
    cells = _did_cells(result)
    pilots = sum(r -> length(r.pilot_converged), cells)
    posterior = sum(r -> length(r.gp_hyperparams), cells)
    pilot_ok = sum(r -> count(r.pilot_converged), cells)
    posterior_ok = sum(r -> count(h -> h.converged, r.gp_hyperparams), cells)
    return (; pilots, posterior, pilot_ok, posterior_ok)
end

function _check_gp_convergence(result)
    c = _gp_counts(result)
    if c.pilot_ok < c.pilots || c.posterior_ok < c.posterior
        @warn "Some DiD GP fits did not converge. Inspect summary(model.result) and consider increasing max_iter." pilot_failures = c.pilots - c.pilot_ok posterior_failures = c.posterior - c.posterior_ok
    end
    return result
end

function _validate_did_fit_args(n_samples::Int, level::Real)
    n_samples > 1 || throw(ArgumentError("n_samples must exceed 1"))
    0.0 < level < 1.0 || throw(ArgumentError("level must lie in (0, 1)"))
    return Float64(level)
end

function _fit_impl(
        model::BayesDiDModel,
        method::BayesDiDORMethod;
        n_samples::Int = 5000,
        level::Real = 0.95,
        rng::AbstractRNG = Random.default_rng(),
    )
    lvl = _validate_did_fit_args(n_samples, level)
    return _check_gp_convergence(_fit_bayes_did_or(model, method, n_samples, lvl, rng))
end

function _fit_impl(
        model::BayesDiDModel,
        method::BayesDiDDRMethod;
        n_samples::Int = 5000,
        level::Real = 0.95,
        rng::AbstractRNG = Random.default_rng(),
    )
    lvl = _validate_did_fit_args(n_samples, level)
    return _check_gp_convergence(_fit_bayes_did_dr(model, method, n_samples, lvl, rng))
end

# Staggered Entry (Section 7.2, Corollary 7.1)

function _prepare_cohort_design(model, method, g, never_idx, rng)
    trt_g = findall(==(g), model.cohort)
    sub_idx = vcat(trt_g, never_idx)
    D_g = vcat(ones(Float64, length(trt_g)), zeros(Float64, length(never_idx)))
    X_sub = model.X[sub_idx, :]
    clusters_sub = model.clusters === nothing ? nothing : model.clusters[sub_idx]
    cl_ids, n_cl_cell = _encode_clusters(clusters_sub, length(sub_idx))
    pilots = if method isa BayesDiDORMethod
        nothing
    elseif method.n_folds == 1
        bounds = (method.propensity_lower, method.propensity_upper)
        _estimate_propensity(method.propensity, X_sub, D_g, X_sub, bounds)
    else
        folds = _make_did_folds(rng, D_g, cl_ids, method.n_folds)
        fitted = [_did_fold_pilot(X_sub, D_g, model.stats.X_sd, idx, method) for idx in folds]
        (; folds, fitted)
    end
    return (; sub_idx, D_g, X_sub, cl_ids, n_cl_cell, pilots)
end

function _fit_cohort_cell(model, design, method, pre_idx, t_idx, n_samples, lvl, rng, use_threads)
    (; sub_idx, D_g, X_sub, cl_ids, n_cl_cell, pilots) = design
    dY_gt = @views model.Y[sub_idx, t_idx] .- model.Y[sub_idx, pre_idx]

    # X_sub is already globally standardized; construct the cell model
    # directly so a covariate constant within one cohort subsample does not
    # fail cell-level re-standardization.
    n_cell = length(dY_gt)
    n_ctrl_cell = count(iszero, D_g)
    n_trt_cell = n_cell - n_ctrl_cell
    cell_stats = StandardizationStats(
        mean(dY_gt), std(dY_gt), mean(D_g), std(D_g),
        model.stats.X_mean, model.stats.X_sd,
    )
    cell_model = BayesDiDModel(
        dY_gt, D_g, X_sub, cl_ids, cell_stats, n_cell, model.p,
        n_trt_cell, n_ctrl_cell, n_cl_cell, nothing, false, nothing,
    )
    return if method isa BayesDiDORMethod
        _fit_bayes_did_or(cell_model, method, n_samples, lvl, rng; use_threads)
    else
        _fit_bayes_did_dr(cell_model, method, n_samples, lvl, rng; use_threads, pilots)
    end
end

function _fit_impl(
        model::StaggeredBayesDiDModel,
        method::AbstractBayesDiDMethod;
        n_samples::Int = 5000,
        level::Real = 0.95,
        include_pretrends::Bool = false,
        rng::AbstractRNG = Random.default_rng(),
    )
    lvl = _validate_did_fit_args(n_samples, level)
    time_to_idx = Dict(t => j for (j, t) in enumerate(model.times))

    cells = Tuple{Int, Int}[]
    for g in model.cohorts
        g_idx = time_to_idx[g]
        pre_t = model.times[g_idx - 1]
        for t in model.times
            if t >= g || (include_pretrends && t < pre_t)
                push!(cells, (g, t))
            end
        end
    end
    isempty(cells) && throw(ArgumentError("No valid (g, t) cells found in StaggeredBayesDiDModel"))

    n_cells = length(cells)
    cell_rngs = [MersenneTwister(rand(rng, UInt64)) for _ in 1:n_cells]
    cell_results = Vector{BayesDiDResult}(undef, n_cells)

    never_idx = findall(==(0), model.cohort)

    # Periods in a cohort share treatment, covariates and fold assignments.
    # Prepare read-only pilots before parallel outcome fits.
    designs = map(model.cohorts) do g
        _prepare_cohort_design(model, method, g, never_idx, rng)
    end

    function _run_cell(c_idx)
        g, t = cells[c_idx]
        design = designs[searchsortedfirst(model.cohorts, g)]
        cell_results[c_idx] = _fit_cohort_cell(
            model, design, method, time_to_idx[g] - 1, time_to_idx[t],
            n_samples, lvl, cell_rngs[c_idx], n_cells == 1
        )
        return nothing
    end

    if n_cells > 1 && Threads.nthreads() > 1
        Threads.@threads for c_idx in 1:n_cells
            _run_cell(c_idx)
        end
    else
        for c_idx in 1:n_cells
            _run_cell(c_idx)
        end
    end

    variant = method isa BayesDiDORMethod ? :or_bayes : :dr_bayes
    return _check_gp_convergence(StaggeredBayesDiDResult(cells, cell_results, lvl, variant))
end

# Convenience fit! overloads matching BayesDRModel (default method & explicit RNG)

function fit!(model::BayesDiDModel; force::Bool = false, kwargs...)
    return fit!(model, BayesDiDDR(); force, kwargs...)
end

function fit!(
        rng::AbstractRNG, model::BayesDiDModel, method::AbstractBayesDiDMethod;
        force::Bool = false, kwargs...,
    )
    return fit!(model, method; force, rng, kwargs...)
end

function fit!(rng::AbstractRNG, model::BayesDiDModel; force::Bool = false, kwargs...)
    return fit!(rng, model, BayesDiDDR(); force, kwargs...)
end

function fit!(model::StaggeredBayesDiDModel; force::Bool = false, kwargs...)
    return fit!(model, BayesDiDDR(); force, kwargs...)
end

function fit!(
        rng::AbstractRNG, model::StaggeredBayesDiDModel, method::AbstractBayesDiDMethod;
        force::Bool = false, kwargs...,
    )
    return fit!(model, method; force, rng, kwargs...)
end

function fit!(rng::AbstractRNG, model::StaggeredBayesDiDModel; force::Bool = false, kwargs...)
    return fit!(rng, model, BayesDiDDR(); force, kwargs...)
end
