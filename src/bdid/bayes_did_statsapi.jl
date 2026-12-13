# StatsAPI, coeftable, summary, credible_interval, and posterior extraction
# for Semiparametric Bayesian DiD results.

"""
    extract_att(result::BayesDiDResult)
    extract_att(model::BayesDiDModel)

Return the stored ATT draws. For staggered models and results, return a
dictionary keyed by `(cohort, time)`. Treat the vectors as read-only; use
`copy` before modifying them.
"""
extract_att(result::BayesDiDResult) = result.att_samples

function extract_att(model::BayesDiDModel)
    isfitted(model) || error("Model has not been fitted. Call fit!() first.")
    return extract_att(model.result)
end

function extract_att(result::StaggeredBayesDiDResult)
    return Dict(cell => r.att_samples for (cell, r) in zip(result.cells, result.cell_results))
end

function extract_att(model::StaggeredBayesDiDModel)
    isfitted(model) || error("Model has not been fitted. Call fit!() first.")
    return extract_att(model.result)
end

function extract_alpha(::BayesDiDResult)
    return error(
        "BayesDiDResult estimates the DiD ATT, not posterior samples of α. " *
            "Use extract_att(result), coef(result), stderror(result), or credible_interval(result).",
    )
end

function extract_alpha(::StaggeredBayesDiDResult)
    return error(
        "StaggeredBayesDiDResult estimates group-time ATT(g, t), not α. " *
            "Use extract_att(result), coeftable(result), or group_time_table(result).",
    )
end

"""
    credible_interval(result::BayesDiDResult; level=result.level, method=:quantile)
    credible_interval(model::BayesDiDModel; level=..., method=:quantile)

Compute the Bayesian credible interval for the ATT posterior draws.

- `method = :quantile` (default): equal-tailed credible interval
  `[q(α/2), q(1 - α/2)]` as in Equation 3.3 of Breunig, Liu, & Yu (2024, v4).
- `method = :hpd`: shortest Highest Posterior Density interval.
"""
function credible_interval(
        result::BayesDiDResult;
        level::Real = result.level,
        method::Symbol = :quantile,
    )
    0.0 < level < 1.0 || throw(ArgumentError("level must lie in (0, 1)"))
    lvl = Float64(level)
    if method === :quantile
        return lvl == result.level ? result.credible_interval :
            _equal_tailed_interval(result.att_samples, lvl)
    elseif method === :hpd
        if lvl == result.level
            return result.hpd_interval
        end
        hpd = hpd_interval(result.att_samples; level = lvl)
        return (hpd.lower, hpd.upper)
    else
        throw(ArgumentError("method must be :quantile or :hpd, got $(repr(method))"))
    end
end

function credible_interval(model::BayesDiDModel; level = nothing, method::Symbol = :quantile)
    isfitted(model) || error("Model has not been fitted. Call fit!() first.")
    lvl = level === nothing ? model.result.level : level
    return credible_interval(model.result; level = lvl, method = method)
end

"""
    coeftable(result::BayesDiDResult; level=result.level, interval_method=:quantile)

Return a `BDMLCoeftable` summarizing the ATT draw mean, SD, Monte Carlo
standard error, two-sided posterior tail area about zero, and interval.
"""
function coeftable(
        result::BayesDiDResult;
        level::Real = result.level,
        interval_method::Symbol = :quantile,
    )
    ci = credible_interval(result; level = level, method = interval_method)
    samples = result.att_samples
    pval = compute_pvalue(samples)
    mcse_val = result.standard_error / sqrt(length(samples))
    method_sym = result.variant === :or_bayes ? :BayesDiDOR : :BayesDiDDR
    itype = interval_method === :hpd ? :credible : :credible_quantile
    return BDMLCoeftable(
        ["ATT"],
        [result.estimate],
        [result.standard_error],
        [mcse_val],
        [ci[1]],
        [ci[2]],
        [pval],
        [float(length(samples))],
        nothing,
        Float64(level),
        length(samples),
        :bayes_did,
        method_sym,
        itype,
    )
end

function coeftable(
        result::StaggeredBayesDiDResult;
        level::Real = result.level,
        interval_method::Symbol = :quantile,
    )
    m = length(result.cells)
    names = ["ATT($g,$t)" for (g, t) in result.cells]
    coefs = Vector{Float64}(undef, m)
    ses = Vector{Float64}(undef, m)
    mcses = Vector{Float64}(undef, m)
    lows = Vector{Float64}(undef, m)
    highs = Vector{Float64}(undef, m)
    pvals = Vector{Float64}(undef, m)
    esses = Vector{Float64}(undef, m)
    for i in 1:m
        r = result.cell_results[i]
        ci = credible_interval(r; level = level, method = interval_method)
        coefs[i] = r.estimate
        ses[i] = r.standard_error
        mcses[i] = r.standard_error / sqrt(length(r.att_samples))
        lows[i] = ci[1]
        highs[i] = ci[2]
        pvals[i] = compute_pvalue(r.att_samples)
        esses[i] = float(length(r.att_samples))
    end
    method_sym = result.variant === :or_bayes ? :BayesDiDOR : :BayesDiDDR
    itype = interval_method === :hpd ? :credible : :credible_quantile
    return BDMLCoeftable(
        names,
        coefs,
        ses,
        mcses,
        lows,
        highs,
        pvals,
        esses,
        nothing,
        Float64(level),
        isempty(result.cell_results) ? 0 : length(result.cell_results[1].att_samples),
        :staggered_bayes_did,
        method_sym,
        itype,
    )
end

function coeftable(model::Union{BayesDiDModel, StaggeredBayesDiDModel}; kwargs...)
    isfitted(model) || error("Model has not been fitted. Call fit!() first.")
    return coeftable(model.result; kwargs...)
end

function confint(
        result::Union{BayesDiDResult, StaggeredBayesDiDResult};
        level::Real = result.level, interval_method::Symbol = :quantile
    )
    cells = _did_cells(result)
    intervals = Matrix{Float64}(undef, length(cells), 2)
    for (i, cell) in enumerate(cells)
        intervals[i, 1], intervals[i, 2] = credible_interval(cell; level, method = interval_method)
    end
    return intervals
end

function confint(model::Union{BayesDiDModel, StaggeredBayesDiDModel}; kwargs...)
    isfitted(model) || error("Model has not been fitted. Call fit!() first.")
    return confint(model.result; kwargs...)
end

pvalues(result::StaggeredBayesDiDResult) = [compute_pvalue(r.att_samples) for r in result.cell_results]

function StatsAPI.vcov(result::StaggeredBayesDiDResult)
    length(result.cells) == 1 && return StatsAPI.vcov(only(result.cell_results))
    throw(ArgumentError("No joint covariance is estimated across cohort-time cells. Use stderror(result).^2 for marginal variances."))
end

credible_interval(model::StaggeredBayesDiDModel; method::Symbol = :quantile, kwargs...) =
    confint(model; interval_method = method, kwargs...)
credible_interval(result::StaggeredBayesDiDResult; method::Symbol = :quantile, kwargs...) =
    confint(result; interval_method = method, kwargs...)

"""
    group_time_table(result::StaggeredBayesDiDResult; level=result.level, interval_method=:quantile)
    group_time_table(model::StaggeredBayesDiDModel; kwargs...)

Return marginal cohort-time `ATT(g, t)` estimates and intervals as a `DataFrame`.
`pvalue` is the two-sided posterior tail area about zero.
"""
function group_time_table(
        result::StaggeredBayesDiDResult;
        level::Real = result.level,
        interval_method::Symbol = :quantile,
    )
    ct = coeftable(result; level = level, interval_method = interval_method)
    return DataFrame(
        cohort = [c[1] for c in result.cells],
        time = [c[2] for c in result.cells],
        event_time = [c[2] - c[1] for c in result.cells],
        estimate = ct.coef,
        std_error = ct.stderror,
        lower = ct.cilower,
        upper = ct.ciupper,
        pvalue = ct.pvalue,
        n_treated = [r.n_treated for r in result.cell_results],
        n_control = [r.n_control for r in result.cell_results],
    )
end

function group_time_table(model::StaggeredBayesDiDModel; kwargs...)
    isfitted(model) || error("Model has not been fitted. Call fit!() first.")
    return group_time_table(model.result; kwargs...)
end

function Base.show(io::IO, result::BayesDiDResult)
    label = result.variant === :or_bayes ? "OR Bayes" : "DR Bayes"
    println(io, "BayesDiDResult ($label, ATT)")
    return show(io, coeftable(result))
end

Base.show(io::IO, ::MIME"text/plain", result::BayesDiDResult) = show(io, result)

function Base.show(io::IO, result::StaggeredBayesDiDResult)
    label = result.variant === :or_bayes ? "OR Bayes" : "DR Bayes"
    println(io, "StaggeredBayesDiDResult ($label, $(length(result.cells)) cohort-time cells)")
    return show(io, coeftable(result))
end

Base.show(io::IO, ::MIME"text/plain", result::StaggeredBayesDiDResult) = show(io, result)

function _show_gp_convergence(io, result)
    c = _gp_counts(result)
    if c.pilots > 0
        println(io, "  Pilot GP fits converged:     $(c.pilot_ok) / $(c.pilots)")
    end
    return println(io, "  Posterior GP fits converged: $(c.posterior_ok) / $(c.posterior)")
end

function Base.summary(io::IO, result::BayesDiDResult)
    print_title_box(io)
    print_section_header(io, COLOR_BLUE, "Model Information")
    @printf io "  Model Type:       Semiparametric Bayesian DiD (Breunig, Liu, & Yu)\n"
    @printf io "  Estimand:         ATT (Average Treatment Effect on the Treated)\n"
    @printf io "  Observations:     %d (treated: %d, control: %d)\n" (result.n_treated + result.n_control) result.n_treated result.n_control
    if result.n_clusters !== nothing
        @printf io "  Clusters:         %d (cluster-level Bayesian bootstrap)\n" result.n_clusters
    end

    print_section_header(io, COLOR_GREEN, "Inference Method")
    if result.variant === :or_bayes
        @printf io "  Method:           OR Bayes (ARD SE GP + Bayesian Bootstrap)\n"
    else
        mode = result.n_folds == 1 ? "Full-Sample, Alg. 2" : "$(result.n_folds)-Fold Cross-Fitted, Alg. 4"
        @printf io "  Method:           DR Bayes (%s)\n" mode
        @printf io "  Propensities Clipped: %.2f%%\n" (100 * result.propensity_clipped_fraction)
        if !isempty(result.varsigma)
            @printf io "  Prior Scale ς_n:  mean %.4f\n" mean(result.varsigma)
        end
    end
    @printf io "  Posterior Draws:  %d (exact GP, no MCMC)\n" length(result.att_samples)
    _show_gp_convergence(io, result)

    print_section_header(io, COLOR_YELLOW, "Causal Effect (ATT)")
    @printf io "  Estimate:         %s%.4f%s\n" COLOR_BOLD result.estimate COLOR_RESET
    @printf io "  Posterior SD:     %.4f\n" result.standard_error
    @printf io "  %.0f%% CrI (Eq.3.3): [%s%.4f%s, %s%.4f%s]\n" (100 * result.level) COLOR_BOLD result.credible_interval[1] COLOR_RESET COLOR_BOLD result.credible_interval[2] COLOR_RESET
    @printf io "  %.0f%% HPD CrI:      [%s%.4f%s, %s%.4f%s]\n" (100 * result.level) COLOR_BOLD result.hpd_interval[1] COLOR_RESET COLOR_BOLD result.hpd_interval[2] COLOR_RESET
    return nothing
end

Base.summary(result::BayesDiDResult) = Base.summary(stdout, result)

function Base.summary(io::IO, result::StaggeredBayesDiDResult)
    print_title_box(io)
    print_section_header(io, COLOR_BLUE, "Model Information")
    @printf io "  Model Type:       Staggered Semiparametric Bayesian DiD (Section 7.2)\n"
    @printf io "  Cells Estimated:  %d cohort-time ATT(g, t) pairs\n" length(result.cells)
    _show_gp_convergence(io, result)
    print_section_header(io, COLOR_YELLOW, "Cohort-Time ATT(g, t)")
    show(io, coeftable(result))
    return nothing
end

Base.summary(result::StaggeredBayesDiDResult) = Base.summary(stdout, result)
