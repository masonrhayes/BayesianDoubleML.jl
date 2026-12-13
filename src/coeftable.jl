# Coeftable implementation following StatsAPI conventions
# Provides statistical summaries for BDML results with HPD intervals

using StatsAPI
using Printf

# Helper function for formatting numbers with fixed width
to_s(x, width = 12, digits = 4) = lpad(round(x, digits = digits), width)

# Helper function to avoid closures in filter operations
isfinite_and_positive(x) = isfinite(x) && x > 0

"""
    hpd_interval(samples::Vector{Float64}; level::Real=0.95)

Compute the Highest Posterior Density (HPD) interval for a vector of samples.
HPD intervals are the shortest intervals containing the specified probability mass.
"""
function hpd_interval(samples::Vector{Float64}; level::Real = 0.95)
    n = length(samples)
    sorted_samples = sort(samples)

    # Number of samples in the interval
    interval_n = max(1, floor(Int, level * n))

    # Find the shortest interval
    min_width = Inf
    hpd_lower = sorted_samples[1]
    hpd_upper = sorted_samples[interval_n]

    for i in 1:(n - interval_n + 1)
        width = sorted_samples[i + interval_n - 1] - sorted_samples[i]
        if width < min_width
            min_width = width
            hpd_lower = sorted_samples[i]
            hpd_upper = sorted_samples[i + interval_n - 1]
        end
    end

    return (lower = hpd_lower, upper = hpd_upper)
end

"""
    compute_pvalue(samples::Vector{Float64})

Compute two-sided p-value for testing H0: α = 0.
Uses P(α > 0) and P(α < 0) from the posterior.
"""
function compute_pvalue(samples::Vector{Float64})
    n = length(samples)

    # Count samples on each side of zero
    n_positive = sum(samples .> 0)
    n_negative = sum(samples .< 0)
    n_zero = n - n_positive - n_negative

    # Compute proportions (including half of zeros on each side)
    p_positive = (n_positive + 0.5 * n_zero) / n
    p_negative = (n_negative + 0.5 * n_zero) / n

    # Two-sided p-value
    pval = 2 * min(p_positive, p_negative)

    # Cap at 1.0
    return min(pval, 1.0)
end

"""
    BDMLCoeftable

Coefficient table following StatsAPI conventions for regression results.

Stores parameter estimates, standard errors, credible intervals, and diagnostics
for Bayesian Double Machine Learning models.

# Fields
- `coefnames::Vector{String}`: Parameter names
- `coef::Vector{Float64}`: Point estimates
- `stderror::Vector{Float64}`: Standard errors
- `mcse::Vector{Float64}`: Monte Carlo standard errors
- `cilower::Vector{Float64}`: Lower interval bound
- `ciupper::Vector{Float64}`: Upper interval bound
- `pvalue::Vector{Float64}`: Two-sided p-values
- `ess::Vector{Float64}`: Effective sample sizes (MCMC only)
- `elbo::Union{Float64, Nothing}`: Final ELBO value (VI only)
- `level::Float64`: Interval level (e.g., 0.95)
- `nsamples::Int`: Number of posterior samples
- `model_type::Symbol`: :basic or :hier
- `method_type::Symbol`: :mcmc or :vi
- `interval_type::Symbol`: :credible or :confidence

# Usage
```julia
result = fit(problem, MCMCNUTS())
ct = coeftable(result)
println(ct)  # Pretty-printed table
```

See also: [`coeftable`](@ref), [`coef`](@ref), [`stderror`](@ref)
"""
struct BDMLCoeftable
    coefnames::Vector{String}
    coef::Vector{Float64}
    stderror::Vector{Float64}
    mcse::Vector{Float64}
    cilower::Vector{Float64}
    ciupper::Vector{Float64}
    pvalue::Vector{Float64}
    ess::Vector{Float64}
    elbo::Union{Float64, Nothing}
    level::Float64
    nsamples::Int
    model_type::Symbol
    method_type::Symbol
    interval_type::Symbol
end

function BDMLCoeftable(
        coefnames, coef, stderror, mcse, cilower, ciupper, pvalue, ess,
        elbo, level, nsamples, model_type, method_type,
    )
    return BDMLCoeftable(
        coefnames, coef, stderror, mcse, cilower, ciupper, pvalue, ess,
        elbo, level, nsamples, model_type, method_type, :credible,
    )
end

"""
    coeftable(result::BDMLMCMCResult; level=0.95)

Compute coefficient table for MCMC results with HPD credible intervals.
Uses FlexiChains for ESS and MCSE calculations.
"""
function coeftable(result::BDMLMCMCResult; level = 0.95)
    samples = result.alpha_samples

    # Basic statistics
    coef_est = mean(samples)
    std_error = std(samples)

    # HPD interval
    hpd = hpd_interval(samples; level = level)

    # P-value
    pval = compute_pvalue(samples)

    # ESS from chain (get minimum across all parameters as conservative estimate)
    ess_summary = FlexiChains.ess(result.chain)
    ess_values = Array(ess_summary)
    finite_ess = filter(isfinite_and_positive, ess_values)
    ess_val = length(finite_ess) > 0 ? minimum(finite_ess) : 0.0

    # MCSE from chain (get maximum across all parameters as conservative estimate)
    mcse_summary = FlexiChains.mcse(result.chain)
    mcse_values = Array(mcse_summary)
    finite_mcse = filter(isfinite_and_positive, mcse_values)
    mcse_val = length(finite_mcse) > 0 ? maximum(finite_mcse) : std(samples) / sqrt(length(samples))

    # For MCMC, no ELBO
    elbo_val = nothing

    return BDMLCoeftable(
        ["α"],
        [coef_est],
        [std_error],
        [mcse_val],
        [hpd.lower],
        [hpd.upper],
        [pval],
        [ess_val],
        elbo_val,
        level,
        length(samples),
        result.model_type,
        :MCMC,
        :credible,
    )
end

"""
    coeftable(result::BDMLVIResult; level=0.95)

Compute coefficient table for VI results with HPD credible intervals.
Note: ESS and MCSE are not computed for VI results as samples are drawn independently.
"""
function coeftable(result::BDMLVIResult; level = 0.95)
    samples = result.alpha_samples

    # Basic statistics
    coef_est = mean(samples)
    std_error = std(samples)

    # HPD interval
    hpd = hpd_interval(samples; level = level)

    # P-value
    pval = compute_pvalue(samples)

    # For VI, no ESS or MCSE (samples are independent)
    ess_val = 0.0
    mcse_val = 0.0

    # ELBO from VI
    elbo_val = result.final_elbo

    return BDMLCoeftable(
        ["α"],
        [coef_est],
        [std_error],
        [mcse_val],
        [hpd.lower],
        [hpd.upper],
        [pval],
        [ess_val],
        elbo_val,
        level,
        length(samples),
        result.model_type,
        :VI,
        :credible,
    )
end

"""
    coeftable(result::BDMLVMPResult; level=0.95)

Compute coefficient table for VMP results with HPD credible intervals.
"""
function coeftable(result::BDMLVMPResult; level = 0.95)
    samples = result.alpha_samples

    coef_est = mean(samples)
    std_error = std(samples)
    hpd = hpd_interval(samples; level = level)
    pval = compute_pvalue(samples)

    ess_val = 0.0
    mcse_val = 0.0
    diag_val = result.final_diagnostic

    return BDMLCoeftable(
        ["α"],
        [coef_est],
        [std_error],
        [mcse_val],
        [hpd.lower],
        [hpd.upper],
        [pval],
        [ess_val],
        diag_val,
        level,
        length(samples),
        result.model_type,
        :VMP,
        :credible,
    )
end

"""
    coeftable(result::BayesDRResult; level=result.level)

Return the posterior-corrected frequentist ATE summary for a Bayes-DR fit.
"""
function coeftable(result::BayesDRResult; level = result.level)
    0 < level < 1 || throw(ArgumentError("level must lie in (0, 1)"))
    interval = if level == result.level
        result.confidence_interval
    else
        _bayes_dr_interval(
            result.estimate, result.posterior_effects, result.bootstrap_estimates,
            Float64(level),
        )
    end
    z = if result.standard_error > 0
        result.estimate / result.standard_error
    elseif iszero(result.estimate)
        0.0
    else
        sign(result.estimate) * Inf
    end
    pvalue = 2 * ccdf(Normal(), abs(z))
    return BDMLCoeftable(
        ["ATE"],
        [result.estimate],
        [result.standard_error],
        [0.0],
        [interval[1]],
        [interval[2]],
        [pvalue],
        [0.0],
        nothing,
        Float64(level),
        length(result.posterior_effects),
        :bayes_dr,
        :BayesDR,
        :confidence,
    )
end

function coeftable(result::BayesDRCurveResult; level = result.level)
    0 < level < 1 || throw(ArgumentError("level must lie in (0, 1)"))
    interval = if level == result.level
        result.confidence_interval
    else
        computed = Matrix{Float64}(undef, length(result.estimate), 2)
        for location in eachindex(result.estimate)
            limits = _bayes_dr_interval(
                result.estimate[location], view(result.posterior_curves, :, location),
                view(result.bootstrap_curves, :, location), Float64(level),
            )
            computed[location, 1] = limits[1]
            computed[location, 2] = limits[2]
        end
        computed
    end
    z = result.estimate ./ result.standard_error
    pvalue = 2 .* ccdf.(Normal(), abs.(z))
    names = ["E[Y($(round(t; digits = 4)))]" for t in result.treatment_grid]
    return BDMLCoeftable(
        names,
        result.estimate,
        result.standard_error,
        zeros(length(result.estimate)),
        interval[:, 1],
        interval[:, 2],
        pvalue,
        zeros(length(result.estimate)),
        nothing,
        Float64(level),
        size(result.posterior_curves, 1),
        :bayes_dr_curve,
        :BayesDR,
        :confidence,
    )
end

"""
    exposure_response_curve(result::BayesDRCurveResult; level=result.level)
    exposure_response_curve(model::BayesDRModel; level=model.result.level)

Return the continuous-treatment exposure-response curve as a `DataFrame`.
`lower` and `upper` are pointwise posterior-corrected confidence limits.
"""
function exposure_response_curve(result::BayesDRCurveResult; level = result.level)
    interval = confint(result; level)
    return DataFrame(
        treatment = copy(result.treatment_grid),
        estimate = copy(result.estimate),
        standard_error = copy(result.standard_error),
        lower = interval[:, 1],
        upper = interval[:, 2],
    )
end

function exposure_response_curve(::BayesDRResult; kwargs...)
    throw(
        ArgumentError(
            "exposure_response_curve is only available for continuous-treatment " *
                "BayesDR models; use coef and confint for the binary-treatment ATE",
        )
    )
end

function exposure_response_curve(model::BayesDRModel; kwargs...)
    isfitted(model) || error("Model has not been fitted. Call fit!() first.")
    return exposure_response_curve(model.result; kwargs...)
end

"""
    plot_exposure_response_curve(fitted::Union{BayesDRModel,BayesDRCurveResult}; kwargs...)

Plot the continuous-treatment exposure-response curve `E[Y(t)]` with pointwise
confidence band, posterior-mean line, and observed grid points.

This function is implemented in the `BayesianDoubleMLMakieExt` package
extension and requires a Makie backend to be loaded, e.g.
`using CairoMakie` (headless/static output) or `using GLMakie` (interactive).
Calling it without a Makie backend errors with instructions.

# Arguments
- `fitted`: A fitted continuous-treatment `BayesDRModel`, or a
  `BayesDRCurveResult` directly.

# Keyword Arguments
- `level=nothing`: Confidence level for the band; defaults to the result's level.
- `color=:steelblue`: Base color for band, curve, and points.
- `title="Bayes-DR Exposure-Response Curve"`: Axis title.
- `xlabel="Treatment"`, `ylabel="Expected outcome E[Y(t)]"`: Axis labels.
- `figure_size=(900, 600)`: Figure size in pixels.
- `show_points::Bool=true`: Scatter the posterior-mean grid estimates.
- `linewidth=3`: Line width for the curve (and trend overlay).
- `trend_degree::Union{Nothing,Integer}=nothing`: If an integer `d`, fit a
  degree-`d` polynomial to the grid estimates with `Polynomials.jl` and overlay
  it as a dashed trend line (e.g. `trend_degree=3` for a cubic).
- `trend_color=:darkorange`: Color of the trend overlay.
- `trend_linestyle=:dash`: Linestyle of the trend overlay.
- `show_trend_equation::Bool=true`: Annotate the fitted polynomial, e.g.
  `E[Y(t)] ≈ 1.02 + 0.58t - 0.15t² + 0.04t³`, in the top-left of the axis.
  Only applies when `trend_degree` is given.
- `equation_digits::Integer=2`: Decimals shown per polynomial coefficient.
- `legend_position=:rt`: Legend position.

# Returns
A `Makie.Figure`.

# Examples
```julia
using CairoMakie
fig = plot_exposure_response_curve(model; trend_degree = 3)
save("exposure_response_curve.png", fig)
```

See also: [`exposure_response_curve`](@ref).
"""
function plot_exposure_response_curve end

# Fallback when no Makie backend is loaded. Takes an untyped argument on
# purpose: the extension method (typed on `Union{BayesDRModel,
# BayesDRCurveResult}`) must be strictly more specific, since redefining an
# identical method signature from an extension is not permitted.
function plot_exposure_response_curve(fitted; kwargs...)
    return error(
        "plot_exposure_response_curve requires a Makie backend to be loaded " *
            "(e.g. `using CairoMakie` or `using GLMakie`).",
    )
end

"""
    average_derivative(result::BayesDRCurveResult;
                       treatment_interval=extrema(result.treatment_grid),
                       level=result.level)
    average_derivative(model::BayesDRModel; kwargs...)

Estimate the average derivative of the exposure-response curve over
`treatment_interval`. By the fundamental theorem of calculus, this is the
secant slope between the two interval endpoints. Endpoints must occur exactly
in the fitted treatment grid.

The returned named tuple contains the estimate, standard error,
posterior-corrected confidence interval, treatment interval, confidence level,
and the naive and posterior variance components.
"""
function average_derivative(
        result::BayesDRCurveResult;
        treatment_interval = extrema(result.treatment_grid),
        level = result.level,
    )
    0 < level < 1 || throw(ArgumentError("level must lie in (0, 1)"))
    length(treatment_interval) == 2 ||
        throw(ArgumentError("treatment_interval must contain exactly two endpoints"))
    lower, upper = Float64.(treatment_interval)
    lower < upper ||
        throw(ArgumentError("treatment_interval must satisfy lower < upper"))

    lower_index = findfirst(==(lower), result.treatment_grid)
    upper_index = findfirst(==(upper), result.treatment_grid)
    lower_index === nothing && throw(
        ArgumentError(
            "lower endpoint $lower is not in the fitted treatment grid",
        )
    )
    upper_index === nothing && throw(
        ArgumentError(
            "upper endpoint $upper is not in the fitted treatment grid",
        )
    )

    inverse_width = inv(upper - lower)
    posterior_derivatives =
        (
        result.posterior_curves[:, upper_index] .-
            result.posterior_curves[:, lower_index]
    ) .* inverse_width
    bootstrap_derivatives =
        (
        result.bootstrap_curves[:, upper_index] .-
            result.bootstrap_curves[:, lower_index]
    ) .* inverse_width
    estimate = (result.estimate[upper_index] - result.estimate[lower_index]) * inverse_width
    naive_variance = var(bootstrap_derivatives)
    posterior_variance = var(posterior_derivatives)
    standard_error = sqrt(naive_variance + posterior_variance)
    confidence_interval = _bayes_dr_interval(
        estimate, posterior_derivatives, bootstrap_derivatives, Float64(level),
    )

    return (
        estimate = estimate,
        standard_error = standard_error,
        confidence_interval = confidence_interval,
        treatment_interval = (lower, upper),
        level = Float64(level),
        naive_variance = naive_variance,
        posterior_variance = posterior_variance,
    )
end

function average_derivative(::BayesDRResult; kwargs...)
    throw(
        ArgumentError(
            "average_derivative is only available for continuous-treatment BayesDR " *
                "models; use coef for the binary-treatment ATE",
        )
    )
end

function average_derivative(model::BayesDRModel; kwargs...)
    isfitted(model) || error("Model has not been fitted. Call fit!() first.")
    return average_derivative(model.result; kwargs...)
end

# Allow generic AbstractBDMLResult dispatch
function coeftable(result::AbstractBDMLResult; level = 0.95)
    if result isa BDMLMCMCResult
        return coeftable(result::BDMLMCMCResult; level = level)
    elseif result isa BDMLVIResult
        return coeftable(result::BDMLVIResult; level = level)
    elseif result isa BDMLVMPResult
        return coeftable(result::BDMLVMPResult; level = level)
    else
        error("Unknown result type: $(typeof(result))")
    end
end

# StatsAPI interface functions
StatsAPI.coefnames(ct::BDMLCoeftable) = ct.coefnames
StatsAPI.coef(ct::BDMLCoeftable) = ct.coef
StatsAPI.stderror(ct::BDMLCoeftable) = ct.stderror

# Pretty printing for BDMLCoeftable
function Base.show(io::IO, ct::BDMLCoeftable)
    println(io, "Bayesian Double ML Coefficient Table")
    println(io, "="^70)
    parameter_label = if ct.coefnames == ["ATE"]
        "ATE (average treatment effect)"
    elseif ct.coefnames == ["ATT"]
        "ATT (average treatment effect on the treated)"
    elseif all(name -> startswith(name, "ATT("), ct.coefnames)
        "Group-time ATT(g, t)"
    elseif all(name -> startswith(name, "E[Y("), ct.coefnames)
        "Exposure-response curve E[Y(t)]"
    else
        "α (treatment effect)"
    end
    println(io, "Parameter: $parameter_label")
    println(io, "Model type: $(ct.model_type)")
    println(io, "Inference method: $(ct.method_type)")
    interval_label = ct.interval_type === :confidence ? "Confidence interval level" : "Credible interval level"
    interval_suffix = if ct.interval_type === :credible
        " (HPD)"
    elseif ct.interval_type === :credible_quantile
        " (equal-tailed)"
    else
        ""
    end
    println(io, "$interval_label: $(round(ct.level * 100, digits = 1))%$interval_suffix")
    println(io, "Number of posterior samples: $(ct.nsamples)")
    println(io, "")

    # Header - using Printf for consistent alignment
    Printf.@printf(
        io, "  %-9s %12s %12s %12s %12s\n",
        "Parameter", "Estimate", "Std. Error", "MCSE", ct.model_type in (:bayes_did, :staggered_bayes_did) ? "2× min tail" : "P-value"
    )
    Printf.@printf(
        io, "  %-9s %12s %12s %12s %12s\n",
        "---------", "--------", "----------", "----", "-------"
    )

    # Data rows - using Printf for consistent alignment
    for i in 1:length(ct.coef)
        Printf.@printf(
            io, "  %-9s %12.4f %12.4f %12.4f %12.4f\n",
            ct.coefnames[i], ct.coef[i], ct.stderror[i],
            ct.mcse[i], ct.pvalue[i]
        )
    end

    println(io, "")
    heading = if ct.interval_type === :confidence
        "Confidence Intervals:"
    elseif ct.interval_type === :credible_quantile
        "Credible Intervals (Equal-Tailed):"
    else
        "HPD Credible Intervals:"
    end
    println(io, heading)
    for i in 1:length(ct.coef)
        println(io, "  $(ct.coefnames[i]): [$(round(ct.cilower[i], digits = 4)), $(round(ct.ciupper[i], digits = 4))]")
    end

    # Diagnostic information
    println(io, "")
    println(io, "Diagnostics:")
    return if ct.method_type == :MCMC
        println(io, "  Effective Sample Size (ESS): $(round(ct.ess[1], digits = 1))")
    elseif ct.method_type == :VMP && ct.elbo !== nothing
        println(io, "  Final Diagnostic: $(round(ct.elbo, digits = 2))")
    elseif ct.method_type == :VI && ct.elbo !== nothing
        println(io, "  Final ELBO: $(round(ct.elbo, digits = 2))")
    end
end

function Base.show(io::IO, result::BayesDRResult)
    println(io, "BayesDRResult (binary-treatment ATE)")
    return show(io, coeftable(result))
end

Base.show(io::IO, ::MIME"text/plain", result::BayesDRResult) = show(io, result)

function Base.show(io::IO, result::BayesDRCurveResult)
    println(io, "BayesDRCurveResult (continuous-treatment exposure-response curve)")
    return show(io, coeftable(result))
end

Base.show(io::IO, ::MIME"text/plain", result::BayesDRCurveResult) = show(io, result)

function Base.show(io::IO, ::MIME"text/plain", ct::BDMLCoeftable)
    return show(io, ct)
end

# Pretty printing for BDMLMCMCResult using coeftable
function Base.show(io::IO, r::BDMLMCMCResult)
    # First show the basic info
    println(io, "BDMLMCMCResult ($(r.model_type))")

    # Then show the coeftable
    ct = coeftable(r)
    return show(io, ct)
end

function Base.show(io::IO, ::MIME"text/plain", r::BDMLMCMCResult)
    return show(io, r)
end

# Pretty printing for BDMLVIResult using coeftable
function Base.show(io::IO, r::BDMLVIResult)
    # First show the basic info with method type
    method_name = r.vi_method == :collapsed ? "CollapsedVI" : string(r.vi_method)
    println(io, "BDMLVIResult ($(r.model_type), $(method_name), $(r.variational_family))")

    # Then show the coeftable
    ct = coeftable(r)
    return show(io, ct)
end

function Base.show(io::IO, ::MIME"text/plain", r::BDMLVIResult)
    return show(io, r)
end

# Pretty printing for BDMLVMPResult using coeftable
function Base.show(io::IO, r::BDMLVMPResult)
    method_name = r.backend == :rxinfer ? "VMP (RxInfer)" : "VMP (Manual)"
    println(io, "BDMLVMPResult ($(r.model_type), $(method_name))")
    ct = coeftable(r)
    return show(io, ct)
end

function Base.show(io::IO, ::MIME"text/plain", r::BDMLVMPResult)
    return show(io, r)
end

# Convenience accessors for BDMLCoeftable
"""
    confint(ct::BDMLCoeftable)

Return confidence/credible intervals as matrix [lower upper].
"""
function confint(ct::BDMLCoeftable)
    return hcat(ct.cilower, ct.ciupper)
end

"""
    ess(ct::BDMLCoeftable)

Return effective sample size.
"""
ess(ct::BDMLCoeftable) = ct.ess

"""
    pvalues(ct::BDMLCoeftable)

Return p-values.
"""
pvalues(ct::BDMLCoeftable) = ct.pvalue

"""
    ess(result::BDMLMCMCResult)

Compute effective sample size from MCMC chain.
Uses FlexiChains for proper multi-chain ESS calculation.
Returns the minimum ESS across all parameters as conservative estimate.
"""
function ess(result::BDMLMCMCResult)
    # Extract ESS from chain using FlexiChains
    ess_summary = FlexiChains.ess(result.chain)
    # Get minimum ESS across all parameters (conservative estimate)
    ess_values = Array(ess_summary)
    finite_ess = filter(isfinite_and_positive, ess_values)
    return length(finite_ess) > 0 ? minimum(finite_ess) : 0.0
end

"""
    rhat(result::BDMLMCMCResult)

Compute R-hat (potential scale reduction factor) from MCMC chain.
R-hat ≈ 1.0 indicates good convergence. Values > 1.05 suggest non-convergence.
Returns the maximum R-hat across all parameters as conservative estimate.
"""
function rhat(result::BDMLMCMCResult)
    # Get R-hat diagnostic from FlexiChains
    rhat_summary = FlexiChains.rhat(result.chain)
    # Get maximum R-hat across all parameters (conservative estimate)
    rhat_values = Array(rhat_summary)
    finite_rhat = filter(isfinite_and_positive, rhat_values)
    return length(finite_rhat) > 0 ? maximum(finite_rhat) : missing
end

"""
    mcse(result::BDMLMCMCResult)

Compute Monte Carlo Standard Error from MCMC chain.
Uses FlexiChains for proper multi-chain MCSE calculation.
Returns the maximum MCSE across all parameters as conservative estimate.
"""
function mcse(result::BDMLMCMCResult)
    mcse_summary = FlexiChains.mcse(result.chain)
    mcse_values = Array(mcse_summary)
    finite_mcse = filter(isfinite_and_positive, mcse_values)
    return length(finite_mcse) > 0 ? maximum(finite_mcse) : std(result.alpha_samples) / sqrt(length(result.alpha_samples))
end

function _nuisance_diagnostic(posterior::BayesDRNuisancePosterior, diagnostic, reduction)
    samples = _posterior_chain_array(posterior)
    size(samples, 1) >= 10 || return missing
    values = Float64[]
    for parameter in axes(samples, 3)
        value = diagnostic(view(samples, :, :, parameter))
        value isa Real && isfinite(value) && value > 0 && push!(values, Float64(value))
    end
    return isempty(values) ? missing : reduction(values)
end

"""Return the minimum effective sample size across nuisance parameters."""
function ess(posterior::BayesDRNuisancePosterior)
    return _nuisance_diagnostic(posterior, FlexiChains.ess, minimum)
end

"""Return the maximum R-hat across nuisance parameters."""
function rhat(posterior::BayesDRNuisancePosterior)
    length(unique(posterior.chain_id)) > 1 || return missing
    return _nuisance_diagnostic(posterior, FlexiChains.rhat, maximum)
end

"""Return the maximum Monte Carlo standard error across nuisance parameters."""
function mcse(posterior::BayesDRNuisancePosterior)
    return _nuisance_diagnostic(posterior, FlexiChains.mcse, maximum)
end

function _combine_nuisance_diagnostic(result, diagnostic, reduction)
    values = (
        diagnostic(result.treatment_posterior),
        diagnostic(result.outcome_posterior),
    )
    finite_values = Float64[
        value for value in values if value isa Real && isfinite(value)
    ]
    return isempty(finite_values) ? missing : reduction(finite_values)
end

const BayesDRAnyResult = Union{BayesDRResult, BayesDRCurveResult}

ess(result::BayesDRAnyResult) = _combine_nuisance_diagnostic(result, ess, minimum)
rhat(result::BayesDRAnyResult) = _combine_nuisance_diagnostic(result, rhat, maximum)
mcse(result::BayesDRAnyResult) = _combine_nuisance_diagnostic(result, mcse, maximum)

function chain_info(posterior::BayesDRNuisancePosterior)
    chain_ids = unique(posterior.chain_id)
    isempty(chain_ids) && throw(ArgumentError("nuisance posterior contains no chains"))
    samples_per_chain = count(==(first(chain_ids)), posterior.chain_id)
    all(count(==(chain), posterior.chain_id) == samples_per_chain for chain in chain_ids) ||
        throw(ArgumentError("all nuisance-posterior chains must contain the same number of draws"))
    return (
        n_chains = length(chain_ids),
        n_samples_per_chain = samples_per_chain,
        total_samples = length(posterior.chain_id),
    )
end

chain_info(result::BayesDRAnyResult) = chain_info(result.treatment_posterior)

"""
    confint(result::AbstractBDMLResult; level=0.95)

Return confidence/credible intervals for the treatment effect from a BDML result.
Computes HPD credible intervals at the specified level.
"""
function confint(result::AbstractBDMLResult; level = 0.95)
    ct = coeftable(result; level = level)
    return hcat(ct.cilower, ct.ciupper)
end

"""
    pvalues(result::AbstractBDMLResult)

Return p-value for testing H0: α = 0 from a BDML result.
"""
function pvalues(result::AbstractBDMLResult)
    ct = coeftable(result)
    return ct.pvalue[1]
end

"""
    rhat_statistic(result::BDMLMCMCResult)

Alias for `rhat(result)` - compute R-hat convergence diagnostic.
R-hat ≈ 1.0 indicates good convergence.
"""
function rhat_statistic(result::BDMLMCMCResult)
    return rhat(result)
end

rhat_statistic(result::BayesDRAnyResult) = rhat(result)

"""
    chain_info(result::BDMLMCMCResult)

Get chain summary information: (n_chains, n_samples_per_chain, total_samples)
"""
function chain_info(result::BDMLMCMCResult)
    n_samples_per_chain, n_chains = size(result.chain)
    total_samples = n_chains * n_samples_per_chain
    return (n_chains = n_chains, n_samples_per_chain = n_samples_per_chain, total_samples = total_samples)
end

"""
    coef(result::AbstractBDMLResult)

Return coefficient estimates from a BDML result.

This function extracts the point estimates for all parameters from the fitted model.
For BDML models, this primarily returns the causal effect α.

# Arguments
- `result::AbstractBDMLResult`: A fitted BDML result (MCMC or VI)

# Returns
- `Vector{Float64}`: Coefficient estimates

# Examples
```julia
result = fit(problem, MCMCNUTS())
estimates = coef(result)
```

See also: [`stderror`](@ref), [`vcov`](@ref), [`coeftable`](@ref)
"""
function StatsAPI.coef(result::AbstractBDMLResult)
    ct = coeftable(result)
    return ct.coef
end

# Module-level wrapper with docstring
"""
    coef(result::AbstractBDMLResult)

Module-level wrapper for `StatsAPI.coef`. See `StatsAPI.coef` for details.
"""
function coef(result::AbstractBDMLResult)
    return StatsAPI.coef(result)
end

"""
    stderror(result::AbstractBDMLResult)

Return standard errors from a BDML result.

Computes the standard errors for all parameter estimates. For MCMC results,
this is based on the posterior standard deviation. For VI results, this is
based on the variational posterior approximation.

# Arguments
- `result::AbstractBDMLResult`: A fitted BDML result (MCMC or VI)

# Returns
- `Vector{Float64}`: Standard errors for each parameter

# Examples
```julia
result = fit(problem, MCMCNUTS())
se = stderror(result)
```

See also: [`coef`](@ref), [`vcov`](@ref), [`coeftable`](@ref)
"""
function StatsAPI.stderror(result::AbstractBDMLResult)
    ct = coeftable(result)
    return ct.stderror
end

# Module-level wrapper with docstring
"""
    stderror(result::AbstractBDMLResult)

Module-level wrapper for `StatsAPI.stderror`. See `StatsAPI.stderror` for details.
"""
function stderror(result::AbstractBDMLResult)
    return StatsAPI.stderror(result)
end

"""
    vcov(result::AbstractBDMLResult)

Return variance-covariance matrix from a BDML result.

For BDML models with a single causal effect parameter α, returns a 1×1 diagonal
matrix containing the variance. For models with multiple parameters, returns
the full variance-covariance matrix.

# Arguments
- `result::AbstractBDMLResult`: A fitted BDML result (MCMC or VI)

# Returns
- `Diagonal{Float64}`: Variance-covariance matrix

# Examples
```julia
result = fit(problem, MCMCNUTS())
varcov = vcov(result)
```

See also: [`coef`](@ref), [`stderror`](@ref), [`coeftable`](@ref)
"""
function StatsAPI.vcov(result::AbstractBDMLResult)
    ct = coeftable(result)
    # For single parameter, return diagonal matrix
    return Diagonal(ct.stderror .^ 2)
end

function StatsAPI.vcov(result::BayesDRCurveResult)
    return result.naive_covariance + result.posterior_covariance
end

# Module-level wrapper with docstring
"""
    vcov(result::AbstractBDMLResult)

Module-level wrapper for `StatsAPI.vcov`. See `StatsAPI.vcov` for details.
"""
function vcov(result::AbstractBDMLResult)
    return StatsAPI.vcov(result)
end

# Model delegation - allow calling result extraction functions directly on fitted models

"""
    coeftable(model::AbstractBDMLModel; level=0.95)

Compute coefficient table for a fitted BDML model.

Delegates to the stored result. Throws an error if the model has not been fitted.
"""
function coeftable(model::AbstractBDMLModel; level = 0.95)
    model.is_fitted || error("Model has not been fitted. Call fit!() first.")
    return coeftable(model.result; level = level)
end

"""
    extract_alpha(model::AbstractBDMLModel)

Extract alpha samples from a fitted BDML model.

Delegates to the stored result. Throws an error if the model has not been fitted.
"""
function extract_alpha(model::AbstractBDMLModel)
    model.is_fitted || error("Model has not been fitted. Call fit!() first.")
    result = model.result::AbstractBDMLResult  # Type assertion after is_fitted check
    return extract_alpha(result)
end

"""
    coef(model::AbstractBDMLModel)

Return coefficient estimates from a fitted BDML model.

Delegates to the stored result. Throws an error if the model has not been fitted.
"""
function StatsAPI.coef(model::AbstractBDMLModel)
    model.is_fitted || error("Model has not been fitted. Call fit!() first.")
    result = model.result::AbstractBDMLResult
    return StatsAPI.coef(result)
end

function coef(model::AbstractBDMLModel)
    return StatsAPI.coef(model)
end

"""
    stderror(model::AbstractBDMLModel)

Return standard errors from a fitted BDML model.

Delegates to the stored result. Throws an error if the model has not been fitted.
"""
function StatsAPI.stderror(model::AbstractBDMLModel)
    model.is_fitted || error("Model has not been fitted. Call fit!() first.")
    result = model.result::AbstractBDMLResult
    return StatsAPI.stderror(result)
end

function stderror(model::AbstractBDMLModel)
    return StatsAPI.stderror(model)
end

"""
    vcov(model::AbstractBDMLModel)

Return variance-covariance matrix from a fitted BDML model.

Delegates to the stored result. Throws an error if the model has not been fitted.
"""
function StatsAPI.vcov(model::AbstractBDMLModel)
    model.is_fitted || error("Model has not been fitted. Call fit!() first.")
    result = model.result::AbstractBDMLResult
    return StatsAPI.vcov(result)
end

function vcov(model::AbstractBDMLModel)
    return StatsAPI.vcov(model)
end

"""
    confint(model::AbstractBDMLModel; level=0.95)

Return confidence/credible intervals from a fitted BDML model.

Delegates to the stored result. Throws an error if the model has not been fitted.
"""
function confint(model::AbstractBDMLModel; level = 0.95)
    model.is_fitted || error("Model has not been fitted. Call fit!() first.")
    result = model.result::AbstractBDMLResult
    return confint(result; level = level)
end

"""
    credible_interval(model::AbstractBDMLModel; level=0.95)

Return credible intervals from a fitted BDML model.

Delegates to the stored result. Throws an error if the model has not been fitted.
"""
function credible_interval(model::AbstractBDMLModel; level = 0.95)
    model.is_fitted || error("Model has not been fitted. Call fit!() first.")
    result = model.result::AbstractBDMLResult
    return credible_interval(extract_alpha(result); level = level)
end

"""
    pvalues(model::AbstractBDMLModel)

Return p-values from a fitted BDML model.

Delegates to the stored result. Throws an error if the model has not been fitted.
"""
function pvalues(model::AbstractBDMLModel)
    model.is_fitted || error("Model has not been fitted. Call fit!() first.")
    result = model.result::AbstractBDMLResult
    return pvalues(result)
end

# MCMC-specific functions
"""
    ess(model::AbstractBDMLModel)

Return effective sample size from a fitted BDML model (MCMC only).

Delegates to the stored result. Throws an error if the model has not been fitted
or if the model was fitted with VI.
"""
function ess(model::AbstractBDMLModel)
    model.is_fitted || error("Model has not been fitted. Call fit!() first.")
    result = model.result::AbstractBDMLResult
    result isa Union{BDMLMCMCResult, BayesDRAnyResult} ||
        error("ESS only available for MCMC results.")
    return ess(result)
end

"""
    mcse(model::AbstractBDMLModel)

Return Monte Carlo standard error from a fitted BDML model (MCMC only).

Delegates to the stored result. Throws an error if the model has not been fitted
or if the model was fitted with VI.
"""
function mcse(model::AbstractBDMLModel)
    model.is_fitted || error("Model has not been fitted. Call fit!() first.")
    result = model.result::AbstractBDMLResult
    result isa Union{BDMLMCMCResult, BayesDRAnyResult} ||
        error("MCSE only available for MCMC results.")
    return mcse(result)
end

"""
    rhat(model::AbstractBDMLModel)

Return R-hat convergence diagnostic from a fitted BDML model (MCMC only).

Delegates to the stored result. Throws an error if the model has not been fitted
or if the model was fitted with VI.
"""
function rhat(model::AbstractBDMLModel)
    model.is_fitted || error("Model has not been fitted. Call fit!() first.")
    result = model.result::AbstractBDMLResult
    result isa Union{BDMLMCMCResult, BayesDRAnyResult} ||
        error("R-hat only available for MCMC results.")
    return rhat(result)
end

"""
    rhat_statistic(model::AbstractBDMLModel)

Alias for `rhat(model)` - compute R-hat convergence diagnostic (MCMC only).
"""
function rhat_statistic(model::AbstractBDMLModel)
    return rhat(model)
end

"""
    chain_info(model::AbstractBDMLModel)

Return chain summary information from a fitted BDML model (MCMC only).

Delegates to the stored result. Throws an error if the model has not been fitted
or if the model was fitted with VI.
"""
function chain_info(model::AbstractBDMLModel)
    model.is_fitted || error("Model has not been fitted. Call fit!() first.")
    result = model.result::AbstractBDMLResult
    result isa Union{BDMLMCMCResult, BayesDRAnyResult} ||
        error("Chain info only available for MCMC results.")
    return chain_info(result)
end

# Export additional StatsAPI functions
export coef, stderror, vcov
