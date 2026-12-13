# Model, method, and result types for Semiparametric Bayesian
# Difference-in-Differences (Breunig, Liu, & Yu, 2024, v4).

function _encode_clusters(clusters, n::Int)
    clusters === nothing && return nothing, nothing
    length(clusters) == n || throw(
        DimensionMismatch("clusters must have length $n, got $(length(clusters))"),
    )
    any(ismissing, clusters) && throw(ArgumentError("clusters must not contain missing values"))
    id_map = Dict{eltype(clusters), Int}()
    encoded = Vector{Int}(undef, n)
    next_id = 0
    for i in 1:n
        c = clusters[i]
        id = get(id_map, c, 0)
        if id == 0
            next_id += 1
            id_map[c] = next_id
            id = next_id
        end
        encoded[i] = id
    end
    next_id >= 2 || throw(ArgumentError("clusters must contain at least two distinct clusters"))
    return encoded, next_id
end

function _validate_bayes_did_inputs(delta_Y, D, X)
    n = length(delta_Y)
    n >= 4 || throw(ArgumentError("BayesDiDModel requires at least 4 observations"))
    length(D) == n || throw(DimensionMismatch("D must have the same length as delta_Y"))
    size(X, 1) == n || throw(DimensionMismatch("X must have one row per observation"))
    size(X, 2) > 0 || throw(ArgumentError("BayesDiDModel requires at least one covariate"))
    all(isfinite, delta_Y) || throw(ArgumentError("delta_Y must contain only finite values"))
    all(isfinite, D) || throw(ArgumentError("D must contain only finite values"))
    all(isfinite, X) || throw(ArgumentError("X must contain only finite values"))
    all(d -> d == 0 || d == 1, D) || throw(ArgumentError("D must be binary (coded as 0/1)"))
    n_treated = count(==(1), D)
    n_control = n - n_treated
    n_treated >= 2 || throw(ArgumentError("BayesDiDModel requires at least 2 treated observations"))
    n_control >= 2 || throw(ArgumentError("BayesDiDModel requires at least 2 control observations"))
    return n, size(X, 2), n_treated, n_control
end

function _standardize_did_covariates(X_raw)
    X_f = Matrix{Float64}(X_raw)
    X_mean = vec(mean(X_f; dims = 1))
    X_sd = vec(std(X_f; dims = 1))
    all(isfinite, X_sd) && all(>(0), X_sd) ||
        throw(ArgumentError("X must not contain constant columns"))
    X_f .= (X_f .- X_mean') ./ X_sd'
    return X_f, X_mean, X_sd
end

"""
    BayesDiDResult <: AbstractBDMLResult

Posterior result from fitting a [`BayesDiDModel`](@ref) via [`BayesDiDOR`](@ref)
or [`BayesDiDDR`](@ref).

OR draws condition on fitted GP hyperparameters. DR draws include the pilot
bias correction; with cross-fitting they are averages of fold-specific draws,
rather than draws from a single full-data posterior. `credible_interval` and
`hpd_interval` summarize the resulting ATT draws.
"""
struct BayesDiDResult <: AbstractBDMLResult
    att_samples::Vector{Float64}
    estimate::Float64
    standard_error::Float64
    credible_interval::Tuple{Float64, Float64}
    hpd_interval::Tuple{Float64, Float64}
    level::Float64
    variant::Symbol
    n_folds::Int
    n_treated::Int
    n_control::Int
    n_clusters::Union{Nothing, Int}
    gp_hyperparams::Vector{GPHyperparameters}
    pilot_converged::Vector{Bool}
    propensity_clipped_fraction::Float64
    varsigma::Vector{Float64}
end

"""
    BayesDiDModel(delta_Y, D, X; clusters=nothing)
    BayesDiDModel(Y0, Y1, D, X; clusters=nothing)
    BayesDiDModel(df::DataFrame, y_diff::Symbol, treatment::Symbol;
                  x_cols, cluster_col=nothing)
    BayesDiDModel(df::DataFrame, y0::Symbol, y1::Symbol, treatment::Symbol;
                  x_cols, cluster_col=nothing)

Semiparametric Bayesian Difference-in-Differences model for the Average
Treatment Effect on the Treated (ATT) following Breunig, Liu, and Yu
(2024, v4).

In the canonical two-period panel DiD setup (no units treated at baseline
`t = 0`, binary treatment `D ∈ {0, 1}` realized at `t = 1`), the differenced
outcome is `ΔY_i = Y_{i,1} - Y_{i,0}` and the target estimand is

```math
\\tau_0 = \\mathbb{E}[Y_1(1) - Y_1(0) \\mid D = 1]
        = \\mathbb{E}[\\Delta Y - m_0(X) \\mid D = 1],
```

where ``m_0(x) = \\mathbb{E}[\\Delta Y \\mid D = 0, X = x]`` is modeled
nonparametrically via an ARD Squared Exponential Gaussian Process prior and the
empirical distribution is modeled with a Dirichlet Process (Bayesian bootstrap)
prior.

For DataFrames, supply pre-treatment covariates explicitly in `x_cols`.
Exclude both outcomes and their difference, even when only one form is used.

Fit with [`BayesDiDOR`](@ref) (Algorithm 1 / Algorithm 3 when clustered) or
[`BayesDiDDR`](@ref) (Algorithm 2 full-sample / Algorithm 4 K-fold
cross-fitted).

# Reference

Breunig, C., Liu, R., & Yu, Z. (2024). *Semiparametric Bayesian
Difference-in-Differences*. arXiv:2412.04605v4.
https://doi.org/10.48550/arxiv.2412.04605
"""
mutable struct BayesDiDModel <: AbstractBDMLModel
    delta_Y::Vector{Float64}
    D::Vector{Float64}
    X::Matrix{Float64}
    clusters::Union{Nothing, Vector{Int}}
    stats::StandardizationStats
    n::Int
    p::Int
    n_treated::Int
    n_control::Int
    n_clusters::Union{Nothing, Int}
    result::Union{Nothing, BayesDiDResult}
    is_fitted::Bool
    last_method::Union{Nothing, AbstractInferenceMethod}
end

function BayesDiDModel(delta_Y, D, X; clusters = nothing)
    n, p, n_treated, n_control = _validate_bayes_did_inputs(delta_Y, D, X)
    dY_f = Vector{Float64}(delta_Y)
    D_f = Vector{Float64}(D)
    X_s, X_mean, X_sd = _standardize_did_covariates(X)
    cluster_ids, n_clusters = _encode_clusters(clusters, n)

    stats = StandardizationStats(mean(dY_f), std(dY_f), mean(D_f), std(D_f), X_mean, X_sd)
    return BayesDiDModel(
        dY_f, D_f, X_s, cluster_ids, stats, n, p, n_treated, n_control,
        n_clusters, nothing, false, nothing,
    )
end

function BayesDiDModel(Y0, Y1, D, X; clusters = nothing)
    length(Y0) == length(Y1) || throw(DimensionMismatch("Y0 and Y1 must have the same length"))
    delta_Y = Float64.(Y1) .- Float64.(Y0)
    return BayesDiDModel(delta_Y, D, X; clusters)
end

function _did_columns(x_cols, reserved...)
    x_cols isa Union{AbstractVector, Tuple} && !isempty(x_cols) ||
        throw(ArgumentError("Supply pre-treatment covariates, e.g. x_cols = [:X1, :X2]"))
    columns = Symbol[Symbol(c) for c in x_cols]
    allunique(columns) || throw(ArgumentError("x_cols must be unique"))
    for c in columns
        c in reserved && throw(ArgumentError("Column :$c already has another role; remove it from x_cols"))
    end
    return columns
end

function BayesDiDModel(
        df::DataFrame,
        y_diff::Symbol,
        treatment::Symbol;
        x_cols = nothing,
        cluster_col::Union{Nothing, Symbol} = nothing,
    )
    columns = _did_columns(x_cols, y_diff, treatment, cluster_col)
    clusters = cluster_col === nothing ? nothing : df[!, cluster_col]
    return BayesDiDModel(df[!, y_diff], df[!, treatment], Matrix(df[!, columns]); clusters)
end

function BayesDiDModel(
        df::DataFrame,
        y0::Symbol,
        y1::Symbol,
        treatment::Symbol;
        x_cols = nothing,
        cluster_col::Union{Nothing, Symbol} = nothing,
    )
    columns = _did_columns(x_cols, y0, y1, treatment, cluster_col)
    clusters = cluster_col === nothing ? nothing : df[!, cluster_col]
    return BayesDiDModel(
        df[!, y0], df[!, y1], df[!, treatment], Matrix(df[!, columns]); clusters,
    )
end

model_type(::BayesDiDModel) = :bayes_did

function Base.show(io::IO, model::BayesDiDModel)
    fitted = isfitted(model) ? "fitted" : "not fitted"
    println(io, "BayesDiDModel ($fitted)")
    println(io, "  Estimand: ATT (canonical 2-period DiD)")
    println(io, "  Observations: $(model.n) (treated: $(model.n_treated), control: $(model.n_control))")
    println(io, "  Covariates: $(model.p)")
    if model.n_clusters !== nothing
        println(io, "  Clusters: $(model.n_clusters)")
    end
    return nothing
end

Base.show(io::IO, ::MIME"text/plain", model::BayesDiDModel) = show(io, model)

"""
    BayesDiDORMethod <: AbstractInferenceMethod

Inference configuration for Semiparametric Bayesian Outcome Regression DiD
(Algorithms 1 and 3 of Breunig, Liu, & Yu, 2024, v4). Use [`BayesDiDOR`](@ref)
to construct.
"""
struct BayesDiDORMethod <: AbstractInferenceMethod
    n_restarts::Int
    max_iter::Int
end

"""
    BayesDiDOR(; n_restarts=2, max_iter=150)

Construct the Semiparametric Bayesian Outcome Regression (OR Bayes) inference
method for [`BayesDiDModel`](@ref) and [`StaggeredBayesDiDModel`](@ref),
implementing Algorithms 1 and 3 of Breunig, Liu, and Yu (2024, v4).

Uses an ARD Squared Exponential Gaussian Process prior on the control-arm
outcome trend combined with a Dirichlet Process (Bayesian bootstrap) prior.
Requires no propensity score estimation and no MCMC.
"""
function BayesDiDOR(; n_restarts::Int = 2, max_iter::Int = 150)
    n_restarts >= 1 || throw(ArgumentError("n_restarts must be at least 1"))
    max_iter >= 1 || throw(ArgumentError("max_iter must be at least 1"))
    return BayesDiDORMethod(n_restarts, max_iter)
end

"""
    BayesDiDDRMethod{P} <: AbstractInferenceMethod

Inference configuration for Semiparametric Doubly Robust Bayesian DiD
(Algorithms 2 and 4 of Breunig, Liu, & Yu, 2024, v4). Use [`BayesDiDDR`](@ref)
to construct.
"""
struct BayesDiDDRMethod{P} <: AbstractInferenceMethod
    propensity::P
    n_folds::Int
    prior_scale::Float64
    propensity_lower::Float64
    propensity_upper::Float64
    n_restarts::Int
    max_iter::Int
    warm_start_folds::Bool
end

"""
    BayesDiDDR(; propensity=:logit, n_folds=5, prior_scale=1.0,
               propensity_bounds=(0.01, 0.99), n_restarts=2, max_iter=150,
               warm_start_folds=true)

Construct the Doubly Robust Semiparametric Bayesian DiD (DR Bayes) inference
method for [`BayesDiDModel`](@ref) and [`StaggeredBayesDiDModel`](@ref),
implementing Algorithm 2 (`n_folds = 1`, full sample) and Algorithm 4
(`n_folds >= 2`, K-fold cross-fitted) of Breunig, Liu, and Yu (2024, v4).

# Keywords

- `propensity`: Propensity score pilot estimator. Built-in options are `:logit`
  (L2-regularized Newton-IRLS logistic regression, fast default) and `:gp_logit`
  (Laplace-approximated isotropic SE GP logistic regression, nonlinear). You may
  also pass any callable `(X_train, D_train, X_eval) -> Vector{Float64}`.
- `n_folds`: Number of cross-fitting folds. `n_folds = 1` runs the full-sample
  Algorithm 2; `n_folds >= 2` (default `5`) runs K-fold cross-fitted Algorithm 4
  with equally weighted fold draws. With clusters, folds contain whole clusters
  and DR requires equal cluster sizes within each estimation sample. Staggered
  fits reuse fold assignments and propensity predictions across periods of
  the same cohort.
- `prior_scale`: Nonnegative multiplier ``c_\\varsigma`` on the prior-adjustment
  scale ``\\varsigma_n = c_\\varsigma \\nu \\log(n_c) / (\\sqrt{n_c} \\Gamma_n)``
  (Appendix G; default `1.0`; sensitivity analysis in H.2).
- `propensity_bounds`: Clamping interval `(lower, upper)` applied to estimated
  propensity scores to guard against extreme Riesz-representer weights.
- `n_restarts`: Number of L-BFGS-B restarts for GP marginal likelihood tuning.
- `max_iter`: Maximum L-BFGS-B iterations per restart.
- `warm_start_folds`: Run one in-fold GP optimization starting from its
  off-fold pilot. Set to `false` to use `n_restarts` independent starts.
  Pilots themselves are always trained independently on the fold complement.
"""
function BayesDiDDR(;
        propensity = :logit,
        n_folds::Int = 5,
        prior_scale::Real = 1.0,
        propensity_bounds::Tuple{<:Real, <:Real} = (0.01, 0.99),
        n_restarts::Int = 2,
        max_iter::Int = 150,
        warm_start_folds::Bool = true,
    )
    if propensity isa Symbol
        propensity in (:logit, :gp_logit) || throw(
            ArgumentError("propensity symbol must be :logit or :gp_logit, got $(repr(propensity))"),
        )
    elseif !hasmethod(propensity, Tuple{Matrix{Float64}, Vector{Float64}, Matrix{Float64}})
        throw(ArgumentError("propensity must be :logit, :gp_logit, or a callable"))
    end
    n_folds >= 1 || throw(ArgumentError("n_folds must be at least 1"))
    prior_scale >= 0 || throw(ArgumentError("prior_scale must be nonnegative"))
    lower, upper = Float64.(propensity_bounds)
    0.0 < lower < upper < 1.0 || throw(
        ArgumentError("propensity_bounds must satisfy 0 < lower < upper < 1"),
    )
    n_restarts >= 1 || throw(ArgumentError("n_restarts must be at least 1"))
    max_iter >= 1 || throw(ArgumentError("max_iter must be at least 1"))
    return BayesDiDDRMethod(
        propensity, n_folds, Float64(prior_scale), lower, upper,
        n_restarts, max_iter, warm_start_folds,
    )
end

const AbstractBayesDiDMethod = Union{BayesDiDORMethod, BayesDiDDRMethod}

uses_sampling(::AbstractBayesDiDMethod) = true
supports_subsampling(::AbstractBayesDiDMethod) = false
default_n_samples(::AbstractBayesDiDMethod) = 5000
default_n_iterations(m::AbstractBayesDiDMethod) = m.max_iter

"""
    StaggeredBayesDiDResult <: AbstractBDMLResult

Cohort-time posterior results for [`StaggeredBayesDiDModel`](@ref), containing
one [`BayesDiDResult`](@ref) per `(g, t)` pair (Corollary 7.1 of Breunig, Liu,
& Yu, 2024, v4).

Note: Per Section 7.2 of Breunig et al. (2024, v4), Bernstein-von Mises
validity applies marginally to each cohort-time cell `ATT(g, t)`; joint
aggregation across cohorts/periods requires a joint multi-period likelihood and
is not computed automatically.
"""
struct StaggeredBayesDiDResult <: AbstractBDMLResult
    cells::Vector{Tuple{Int, Int}}
    cell_results::Vector{BayesDiDResult}
    level::Float64
    variant::Symbol
end

"""
    StaggeredBayesDiDModel(Y, times, cohort, X; clusters=nothing)
    StaggeredBayesDiDModel(df::DataFrame, id_col::Symbol, time_col::Symbol,
                           cohort_col::Symbol, y_col::Symbol;
                           x_cols, cluster_col=nothing)

Multi-period staggered-adoption Semiparametric Bayesian DiD model implementing
Section 7.2 (Corollary 7.1) of Breunig, Liu, and Yu (2024, v4).

Estimates cohort-time ATTs

```math
\\tau_0^{g,t} = \\mathbb{E}[Y_t(g) - Y_t(0) \\mid D_g = 1]
              = \\mathbb{E}[(Y_t - Y_{g-1}) - m_0^{g,t}(X) \\mid D_g = 1]
```

for every treated cohort `g` and post-treatment period `t ≥ g` using the
never-treated cohort (`cohort == 0`, `Inf`, or `missing`) as the control group.

`Y` is a balanced panel matrix of size `(n_units, n_periods)` aligned with
sorted period values `times`. Pre-treatment covariates `X` have size
`(n_units, p)`.
"""
mutable struct StaggeredBayesDiDModel <: AbstractBDMLModel
    Y::Matrix{Float64}
    times::Vector{Int}
    cohort::Vector{Int}
    cohorts::Vector{Int}
    X::Matrix{Float64}
    clusters::Union{Nothing, Vector{Int}}
    stats::StandardizationStats
    n::Int
    p::Int
    n_clusters::Union{Nothing, Int}
    result::Union{Nothing, StaggeredBayesDiDResult}
    is_fitted::Bool
    last_method::Union{Nothing, AbstractInferenceMethod}
end

function _normalize_cohort_vector(cohort_raw, times::Vector{Int})
    n = length(cohort_raw)
    time_set = Set(times)
    t_min = first(times)
    cohort = Vector{Int}(undef, n)
    for i in 1:n
        v = cohort_raw[i]
        if ismissing(v) || v === nothing || (v isa AbstractFloat && isinf(v)) || v == 0
            cohort[i] = 0
        else
            g = Int(v)
            g in time_set || throw(
                ArgumentError("cohort value $g is not present in times=$times"),
            )
            g > t_min || throw(
                ArgumentError(
                    "cohort $g is always-treated (must exceed first period $t_min so pre-period g-1 exists)",
                ),
            )
            cohort[i] = g
        end
    end
    return cohort
end

function StaggeredBayesDiDModel(Y, times, cohort_raw, X; clusters = nothing)
    Y_f = Matrix{Float64}(Y)
    n, T = size(Y_f)
    T >= 2 || throw(ArgumentError("StaggeredBayesDiDModel requires at least 2 time periods"))
    length(times) == T || throw(DimensionMismatch("times length must match size(Y, 2)"))
    times_int = Int.(times)
    issorted(times_int) && length(unique(times_int)) == T ||
        throw(ArgumentError("times must be strictly increasing unique integers"))
    length(cohort_raw) == n || throw(DimensionMismatch("cohort must have length size(Y, 1)"))
    size(X, 1) == n || throw(DimensionMismatch("X must have one row per unit"))
    size(X, 2) > 0 || throw(ArgumentError("StaggeredBayesDiDModel requires at least one covariate"))
    all(isfinite, Y_f) || throw(ArgumentError("Y must contain only finite values"))
    all(isfinite, X) || throw(ArgumentError("X must contain only finite values"))

    cohort = _normalize_cohort_vector(cohort_raw, times_int)
    n_never = count(==(0), cohort)
    n_never >= 2 || throw(
        ArgumentError("StaggeredBayesDiDModel requires at least 2 never-treated units (cohort=0/Inf/missing)"),
    )
    treated_cohorts = sort!(unique(filter(>(0), cohort)))
    isempty(treated_cohorts) && throw(
        ArgumentError("StaggeredBayesDiDModel requires at least one treated cohort"),
    )
    for g in treated_cohorts
        count(==(g), cohort) >= 2 || throw(
            ArgumentError("cohort $g must contain at least 2 units"),
        )
    end

    X_s, X_mean, X_sd = _standardize_did_covariates(X)
    cluster_ids, n_clusters = _encode_clusters(clusters, n)
    stats = StandardizationStats(mean(Y_f), std(Y_f), mean(cohort .> 0), std(cohort .> 0), X_mean, X_sd)
    return StaggeredBayesDiDModel(
        Y_f, times_int, cohort, treated_cohorts, X_s, cluster_ids, stats,
        n, size(X_s, 2), n_clusters, nothing, false, nothing,
    )
end

function StaggeredBayesDiDModel(
        df::DataFrame,
        id_col::Symbol,
        time_col::Symbol,
        cohort_col::Symbol,
        y_col::Symbol;
        x_cols = nothing,
        cluster_col::Union{Nothing, Symbol} = nothing,
    )
    x_syms = _did_columns(x_cols, id_col, time_col, cohort_col, y_col, cluster_col)

    Y, times, baseline = _panel_indices(df[!, id_col], Int.(df[!, time_col]), df[!, y_col])
    cohort_raw = df[baseline, cohort_col]
    clusters = cluster_col === nothing ? nothing : df[baseline, cluster_col]
    X_mat = Matrix{Float64}(view(df, baseline, x_syms))
    return StaggeredBayesDiDModel(Y, times, cohort_raw, X_mat; clusters)
end

function _panel_indices(ids, periods, outcomes)
    times = sort!(unique(periods))
    time_to_idx = Dict(t => j for (j, t) in enumerate(times))
    T = length(times)

    unit_ids = unique(ids)
    n = length(unit_ids)
    unit_to_idx = Dict(u => i for (i, u) in enumerate(unit_ids))

    Y = fill(NaN, n, T)
    baseline = Vector{Int}(undef, n)
    for r in eachindex(ids)
        i = unit_to_idx[ids[r]]
        t = periods[r]
        j = time_to_idx[t]
        isnan(Y[i, j]) || throw(ArgumentError("Duplicate (id, time) entry for unit $(ids[r]), time $t"))
        Y[i, j] = outcomes[r]
        j == 1 && (baseline[i] = r)
    end

    any(isnan, Y) && throw(
        ArgumentError("StaggeredBayesDiDModel requires a balanced panel (every unit observed at every period)"),
    )
    return Y, times, baseline
end

model_type(::StaggeredBayesDiDModel) = :staggered_bayes_did

function Base.show(io::IO, model::StaggeredBayesDiDModel)
    fitted = isfitted(model) ? "fitted" : "not fitted"
    println(io, "StaggeredBayesDiDModel ($fitted)")
    println(io, "  Estimand: Group-time ATT(g, t) vs. never-treated controls")
    println(io, "  Units: $(model.n), Periods: $(length(model.times)) ($(first(model.times))..$(last(model.times)))")
    println(io, "  Treated cohorts: $(model.cohorts), Never-treated: $(count(==(0), model.cohort))")
    println(io, "  Covariates: $(model.p)")
    if model.n_clusters !== nothing
        println(io, "  Clusters: $(model.n_clusters)")
    end
    return nothing
end

Base.show(io::IO, ::MIME"text/plain", model::StaggeredBayesDiDModel) = show(io, model)
