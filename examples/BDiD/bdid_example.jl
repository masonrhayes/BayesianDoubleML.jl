### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 356b6e9e-0a09-4822-95d4-0f7841db7855
begin
    import Pkg
    Pkg.activate(joinpath(@__DIR__, ".."))
    Pkg.instantiate()
end

# ╔═╡ 4242ed4f-39bc-4e86-8b55-ec22231d6a31
begin
    using BayesianDoubleML
    using CairoMakie
    using DataFrames
    using PlutoUI
    using Random
    using StableRNGs
    using Statistics
end

# ╔═╡ a677da4c-eb54-11f1-9382-65204f6e9d73
md"""
# Semiparametric Bayesian Difference-in-Differences (`BayesDiDModel`)

This notebook demonstrates the **Semiparametric Bayesian Difference-in-Differences** methods of **Breunig, Liu, and Yu (2024, v4)** ([arXiv:2412.04605v4](https://arxiv.org/abs/2412.04605v4)):

- **`BayesDiDOR()`** (Algorithms 1 & 3): ARD Squared Exponential Gaussian Process prior on the control-group outcome trend $m_0(x) = \mathbb{E}[\Delta Y \mid D = 0, X = x]$ combined with a Dirichlet Process (Bayesian bootstrap) prior.
- **`BayesDiDDR()`** (Algorithms 2 & 4): Doubly robust Bayesian DiD with propensity-score Riesz-representer prior adjustment ($K_c$) and posterior recentering (full-sample or $K$-fold cross-fitted).
- **`StaggeredBayesDiDModel`** (Section 7.2): Multi-period staggered adoption estimating cohort-time $\text{ATT}(g, t)$.
"""

# ╔═╡ 4197e03e-6ca4-4c90-8c9a-3a0f035b33df
begin
    SEED = 123
    TRUE_ATT = 0.5
    N_OBS = 1000
    df = make_did_SZ2020(N_OBS; dgp = 1, tau = TRUE_ATT, rng = StableRNG(SEED))
    first(df, 5)
end

# ╔═╡ d0cacea0-4b50-49c8-bb17-d1f8e1febf25
md"""
## 1. Two-Period Panel DiD (Sant'Anna & Zhao 2020 Simulation Design)

We generate data from **DGP 1** of Sant'Anna & Zhao (2020) / Breunig et al. (Section 6.1) with **$(N_OBS) observations**, four covariates, and a true average treatment effect on the treated (**ATT**) of **$(TRUE_ATT)**.
"""

# ╔═╡ e2abb32c-d86d-4d62-a892-65048e589de7
begin
    # Fit OR Bayes (Algorithm 1) and 5-Fold Cross-Fitted DR Bayes (Algorithm 4)
    model_or = BayesDiDModel(df, :y0, :y1, :d; x_cols = [:X1, :X2, :X3, :X4])
    fit!(StableRNG(SEED), model_or, BayesDiDOR(); n_samples = 5000)

    model_dr = BayesDiDModel(df, :y0, :y1, :d; x_cols = [:X1, :X2, :X3, :X4])
    fit!(StableRNG(SEED), model_dr, BayesDiDDR(; propensity = :logit, n_folds = 5); n_samples = 5000)

    coeftable(model_dr)
end

# ╔═╡ 9eaeb38e-82ee-40f5-8b4d-f8fdf4c289ab
with_terminal() do
    summary(model_dr)
end

# ╔═╡ 9eb15c31-bb91-4978-9d44-1276f2de7cab
begin
    # Plot posterior ATT densities for OR Bayes vs DR Bayes
    samples_or = extract_att(model_or)
    samples_dr = extract_att(model_dr)
    ci_dr = credible_interval(model_dr; level = 0.95)

    fig1 = Figure(size = (800, 420))
    ax1 = Axis(
        fig1[1, 1];
        title = "ATT draws (n = $(nrow(df)), S = $(length(samples_dr)))",
        xlabel = "ATT (τ)",
        ylabel = "Posterior Density",
    )
    density!(ax1, samples_or; label = "OR Bayes (Alg. 1)", color = (:steelblue, 0.35), strokecolor = :steelblue, strokewidth = 2)
    density!(ax1, samples_dr; label = "DR Bayes 5-Fold (Alg. 4)", color = (:darkorange, 0.35), strokecolor = :darkorange, strokewidth = 2)
    vlines!(ax1, [TRUE_ATT]; label = "True ATT = $(TRUE_ATT)", color = :black, linestyle = :dash, linewidth = 2)
    vlines!(ax1, [ci_dr[1], ci_dr[2]]; label = "DR 95% Credible Interval", color = :darkorange, linestyle = :dot, linewidth = 2)
    axislegend(ax1; position = :rt)
    fig1
end

# ╔═╡ 2a1fda27-ea60-4768-b4bd-84014d726e79
begin
    df_cl = make_did_SZ2020(600; dgp = 1, tau = TRUE_ATT, clustered = true, cluster_size = 10, rho = 0.5, rng = StableRNG(SEED))
    model_cl = BayesDiDModel(df_cl, :y0, :y1, :d; x_cols = [:X1, :X2, :X3, :X4], cluster_col = :cluster)
    fit!(StableRNG(SEED), model_cl, BayesDiDDR(; n_folds = 5); n_samples = 5000)
    coeftable(model_cl)
end

# ╔═╡ 298b2c1c-19b4-4518-a8c2-7efa1cc9f5cc
md"""
## 2. Clustered Panel Data

This simulation uses **$(nrow(df_cl)) observations** in clusters of 10, with a true ATT of **$(TRUE_ATT)**. Pass `cluster_col = :cluster` to keep whole clusters together in the bootstrap and cross-fitting. The current DR implementation requires equal cluster sizes; `BayesDiDOR()` also accepts unequal sizes.
"""

# ╔═╡ 74f14723-3006-478e-8eda-b75b84fc6bc7
md"""
## 3. Staggered Treatment Adoption: Group-Time $\text{ATT}(g, t)$ (Section 7.2)

For multi-period panels with staggered treatment adoption, `StaggeredBayesDiDModel` estimates cohort-time treatment effects $\tau_0^{g,t} = \mathbb{E}[Y_t(g) - Y_t(0) \mid D_g = 1]$ against never-treated controls (plus optional pre-treatment placebo checks):

The table reports marginal intervals for individual cohort-time effects. Its `pvalue` column is the two-sided tail area labeled **2× min tail** in `coeftable`.
"""

# ╔═╡ 62b9318c-8edd-417b-a857-013d13e3d7e4
begin
    true_gt = Dict(
        (2, 2) => 1.0, (2, 3) => 1.6, (2, 4) => 2.2,
        (3, 3) => 2.0, (3, 4) => 2.8,
    )
    df_stag = make_staggered_did(N_OBS; periods = 1:4, cohorts = [2, 3], effects = true_gt, rng = StableRNG(SEED))
    smodel = StaggeredBayesDiDModel(df_stag, :id, :time, :cohort, :y; x_cols = [:X1, :X2])
    fit!(StableRNG(SEED), smodel, BayesDiDDR(; n_folds = 3); n_samples = 3000, include_pretrends = true)
    gt_df = group_time_table(smodel)
end

# ╔═╡ 48859e77-e91b-407b-a42b-8fc87fc5966a
begin
    fig2 = Figure(size = (800, 420))
    ax2 = Axis(
        fig2[1, 1];
        title = "Staggered DiD: Group-time estimates and 95% marginal intervals",
        xlabel = "Time Period (t)",
        ylabel = "ATT(g, t)",
        xticks = 1:4,
    )
    hlines!(ax2, [0.0]; color = :gray, linestyle = :dash)
    for (g, color, offset) in ((2, :steelblue, -0.06), (3, :firebrick, 0.06))
        sub = filter(r -> r.cohort == g, gt_df)
        ts = sub.time .+ offset
        rangebars!(ax2, ts, sub.lower, sub.upper; color = color, whiskerwidth = 8, linewidth = 2)
        post = sub.time .>= g
        scatterlines!(ax2, ts[post], sub.estimate[post]; color = color, label = "Cohort $g", markersize = 10)
        truth = [true_gt[(g, t)] for t in sub.time[post]]
        scatter!(ax2, ts[post], truth; marker = :xcross, color = :black, label = g == 2 ? "Simulated ATT" : nothing)
        if any(.!post)
            scatter!(ax2, ts[.!post], sub.estimate[.!post]; marker = :circle, color = :white, strokecolor = color, strokewidth = 2, label = "Placebo")
        end
    end
    axislegend(ax2; position = :lt)
    fig2
end

# ╔═╡ Cell order:
# ╟─a677da4c-eb54-11f1-9382-65204f6e9d73
# ╠═356b6e9e-0a09-4822-95d4-0f7841db7855
# ╠═4242ed4f-39bc-4e86-8b55-ec22231d6a31
# ╟─d0cacea0-4b50-49c8-bb17-d1f8e1febf25
# ╠═4197e03e-6ca4-4c90-8c9a-3a0f035b33df
# ╠═e2abb32c-d86d-4d62-a892-65048e589de7
# ╠═9eaeb38e-82ee-40f5-8b4d-f8fdf4c289ab
# ╠═9eb15c31-bb91-4978-9d44-1276f2de7cab
# ╟─298b2c1c-19b4-4518-a8c2-7efa1cc9f5cc
# ╠═2a1fda27-ea60-4768-b4bd-84014d726e79
# ╟─74f14723-3006-478e-8eda-b75b84fc6bc7
# ╠═62b9318c-8edd-417b-a857-013d13e3d7e4
# ╠═48859e77-e91b-407b-a42b-8fc87fc5966a
