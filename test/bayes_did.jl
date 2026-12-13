using BayesianDoubleML
using DataFrames
using Distributions
using LinearAlgebra
using Random
using Statistics
using Test

struct CountingDiDPilot
    calls::Threads.Atomic{Int}
end

function (pilot::CountingDiDPilot)(X, D, X_eval)
    Threads.atomic_add!(pilot.calls, 1)
    return fill(mean(D), size(X_eval, 1))
end

function gradient_allocations(g, theta, X, y, ws)
    BayesianDoubleML._gp_nlml_and_grad!(g, theta, X, y, ws)
    return @allocated BayesianDoubleML._gp_nlml_and_grad!(g, theta, X, y, ws)
end

@testset "GP analytical gradient vs central finite differences" begin
    rng = MersenneTwister(101)
    for p in (2, 5)
        n = 25
        X = randn(rng, n, p)
        y = sin.(X[:, 1]) .+ 0.5 .* X[:, 2] .+ 0.2 .* randn(rng, n)
        theta = vcat(0.2, -0.7, collect(range(-0.4, 0.3; length = p)))

        # Independent reference profiled NLML
        function nlml_ref(th)
            nu = exp(th[1])
            sigma = exp(th[2])
            a = exp.(th[3:(p + 2)])
            K = [
                nu^2 * exp(-0.5 * sum(abs2, a .* (X[i, :] .- X[j, :])))
                    for i in 1:n, j in 1:n
            ]
            C = K + (sigma^2 + BayesianDoubleML._GP_JITTER) * I
            F = cholesky(Symmetric(C))
            v1 = F \ ones(n)
            vy = F \ y
            mu = sum(vy) / sum(v1)
            r = y .- mu
            alpha = vy .- mu .* v1
            return 0.5 * dot(r, alpha) + sum(log, diag(F.L)) + 0.5 * n * log(2π)
        end

        ws = BayesianDoubleML._GPWorkspace(n, p)
        fill!(ws.K, NaN)
        fill!(ws.W, NaN)
        grad_analytic = zeros(p + 2)
        val_analytic, _ = BayesianDoubleML._gp_nlml_and_grad!(
            grad_analytic, theta, X, y, ws; compute_grad = true,
        )
        val_ref = nlml_ref(theta)
        h = 1.0e-6
        grad_fd = zeros(p + 2)
        for j in 1:(p + 2)
            th_p = copy(theta)
            th_m = copy(theta)
            th_p[j] += h
            th_m[j] -= h
            grad_fd[j] = (nlml_ref(th_p) - nlml_ref(th_m)) / (2h)
        end

        @test val_analytic ≈ val_ref rtol = 1.0e-10 atol = 1.0e-10
        @test grad_analytic ≈ grad_fd rtol = 1.0e-7 atol = 1.0e-7
        @test gradient_allocations(grad_analytic, theta, X, y, ws) == 0
    end
end

@testset "GP optimization at active bounds" begin
    X = reshape(collect(range(-1.0, 1.0; length = 12)), :, 1)
    y = zeros(size(X, 1))
    (; hp, theta) = BayesianDoubleML._fit_gp(X, y; n_restarts = 1)
    @test hp.converged
    @test theta[1] ≈ first(BayesianDoubleML._GP_LOG_NU_BOUNDS)
    @test theta[2] ≈ first(BayesianDoubleML._GP_LOG_SIGMA_BOUNDS)
    @test isfinite(hp.log_marginal_likelihood)

    limited = BayesianDoubleML._fit_gp(X, y; n_restarts = 1, max_iter = 1).hp
    @test limited.iterations == 1
    @test limited.log_marginal_likelihood <= hp.log_marginal_likelihood

    # A flat lengthscale direction distinguishes the warm start from the heuristic.
    warm = [4.0, 3.0, 2.0]
    warm_fit = BayesianDoubleML._fit_gp(zeros(size(X)), y; n_restarts = 1, warm_start = warm, max_iter = 1)
    @test warm_fit.theta[3] ≈ warm[3]
end

@testset "GP restart order and reusable control factor" begin
    rng = MersenneTwister(111)
    X, y = randn(rng, 30, 4), randn(rng, 30)
    fits = map((false, true)) do use_threads
        BayesianDoubleML._fit_gp(X, y; n_restarts = 3, use_threads, rng = MersenneTwister(13))
    end
    @test fits[1].theta == fits[2].theta
    (; hp, kernel, factor) = fits[2]
    @test factor.L * factor.L' ≈ kernel + (hp.sigma^2 + BayesianDoubleML._GP_JITTER) * I
end

function fixed_gp(X, hp)
    K = Symmetric(BayesianDoubleML._se_cross_kernel(X, X, hp.nu, hp.scales), :L)
    F = cholesky(Symmetric(Matrix(K) + (hp.sigma^2 + BayesianDoubleML._GP_JITTER) * I, :L))
    return BayesianDoubleML._GPFit(hp, Float64[], K, F)
end

@testset "Batched ATT draws preserve RNG order" begin
    rng = Xoshiro(55)
    for clusters in (nothing, [1, 1, 2, 3, 3, 3]), rank in (0, 3)
        F = randn(rng, 4, rank)
        residual = randn(rng, 4)
        correction = randn(rng, rank)
        draws = map((7, 31)) do batch_size
            BayesianDoubleML._att_draws(
                Xoshiro(9), residual, F, 2.0, clusters, [1, 2, 3, 6], 31;
                offset = 0.25, correction, batch_size
            )
        end
        @test draws[1] ≈ draws[2]
    end
end

@testset "Exact (n_t+1) subspace posterior equivalence and rank deficiency" begin
    rng = MersenneTwister(202)
    n, p = 40, 4
    X = randn(rng, n, p)
    D = vcat(ones(15), zeros(25))
    ctrl_idx = findall(==(0.0), D)
    trt_idx = findall(==(1.0), D)
    n_c, n_t = length(ctrl_idx), length(trt_idx)

    # Nonzero location & scale to test standardization invariance
    y_all = 125.0 .+ 10.0 .* sin.(X[:, 1]) .- 4.0 .* X[:, 2] .+ 2.0 .* randn(rng, n)
    y0 = y_all[ctrl_idx]
    y0_s, y_mean, y_scale = BayesianDoubleML._standardize_control_outcome(y0)

    X0 = X[ctrl_idx, :]
    X1 = X[trt_idx, :]
    hp = GPHyperparameters(0.15, 1.3, [0.5, 0.8, 0.3, 1.1], 0.4, -10.0, true, 10)

    pi_hat = clamp.(BayesianDoubleML._bdid_sigmoid.(0.4 .* X[:, 1]), 0.05, 0.95)
    pi_bar = mean(D)
    gamma_0, _ = BayesianDoubleML._riesz_representer(D, pi_hat, pi_bar)
    g0 = gamma_0[ctrl_idx]
    g1 = gamma_0[trt_idx]
    varsigma = 0.25
    u0 = g0 ./ n

    # Fast (n_t+1) subspace posterior on standardized scale, then back-transformed
    mean_phi_s, factor_phi_s = BayesianDoubleML._gp_posterior_dr_subspace!(
        fixed_gp(X0, hp), X0, y0_s, X1, g0, g1, u0, varsigma,
    )
    mean_phi_fast = similar(mean_phi_s)
    mean_phi_fast[1] = y_mean * sum(u0) + y_scale * mean_phi_s[1]
    mean_phi_fast[2:end] .= y_mean .+ y_scale .* mean_phi_s[2:end]
    V_phi_fast = (y_scale^2) .* (factor_phi_s * factor_phi_s')

    # Replay the GP and bootstrap draws and compute (E.3) minus (E.4)
    # separately. The first projection is the control contribution to E.4.
    S = 32
    # One heuristic start consumes no random numbers before the posterior draws.
    model = BayesDiDModel(y_all, D, X)
    fit!(MersenneTwister(17), model, BayesDiDOR(; n_restarts = 1); n_samples = S)
    mu, F = BayesianDoubleML._gp_posterior_treated(
        fixed_gp(model.X[ctrl_idx, :], only(model.result.gp_hyperparams)),
        model.X[ctrl_idx, :], y0_s, model.X[trt_idx, :],
    )
    or_rng = MersenneTwister(17)
    dense = y_mean .+ y_scale .* (mu .+ F * randn(or_rng, size(F, 2), S))
    weights = [randexp(or_rng) for _ in 1:n_t, _ in 1:S]
    weights ./= sum(weights; dims = 1)
    @test extract_att(model) ≈ vec(sum(weights .* (y_all[trt_idx] .- dense); dims = 1))

    pilot = cos.(X[:, 1])
    prior_scale = varsigma * sqrt(n_c) * mean(abs, g0) / (hp.nu * log(n_c))
    method = BayesDiDDR(; prior_scale)
    actual, _, _ = BayesianDoubleML._dr_fold_posterior_draws(
        y_all, D, X, nothing, pi_hat, pi_bar, pilot, method, S, nothing, MersenneTwister(17); gp = fixed_gp(X0, hp),
    )
    replay = MersenneTwister(17)
    phi = mean_phi_fast .+ y_scale .* (factor_phi_s * randn(replay, size(factor_phi_s, 2), S))
    for s in 1:S
        w = [randexp(replay) for _ in trt_idx]
        raw = dot(w, y_all[trt_idx] - phi[2:end, s]) / sum(w)
        bias = dot(g0, pilot[ctrl_idx]) / n - phi[1, s] +
            sum(pilot[trt_idx] - phi[2:end, s]) / (n * pi_bar)
        @test actual[s] ≈ raw - bias
    end

    # Naive full n×n unstandardized calculation
    nu_o = hp.nu * y_scale
    sigma_o = hp.sigma * y_scale
    mu_o = y_mean + y_scale * hp.mu
    vs_o = varsigma * y_scale

    X_ord = vcat(X0, X1)
    g_ord = vcat(g0, g1)
    Kc_full = [
        nu_o^2 * exp(-0.5 * sum(abs2, hp.scales .* (X_ord[i, :] .- X_ord[j, :]))) +
            vs_o^2 * g_ord[i] * g_ord[j]
            for i in 1:n, j in 1:n
    ]
    Kc_00 = Kc_full[1:n_c, 1:n_c]
    Kc_n0 = Kc_full[:, 1:n_c]
    C_0 = Kc_00 + (sigma_o^2 + BayesianDoubleML._GP_JITTER * y_scale^2) * I
    m_bar_full = mu_o .+ Kc_n0 * (C_0 \ (y0 .- mu_o))
    V_full = Kc_full - Kc_n0 * (C_0 \ Kc_n0')

    A = zeros(n_t + 1, n)
    A[1, 1:n_c] .= u0
    for j in 1:n_t
        A[j + 1, n_c + j] = 1.0
    end
    mean_phi_naive = A * m_bar_full
    V_phi_naive = A * V_full * A'

    @test mean_phi_fast ≈ mean_phi_naive rtol = 1.0e-10 atol = 1.0e-10
    @test V_phi_fast ≈ V_phi_naive rtol = 1.0e-9 atol = 1.0e-9

    # Duplicate covariates produce exact rank-deficient V(m_1); _psd_factor! must recover it
    X_dup = vcat(X1[1:5, :], X1[1:5, :])
    mean_dup, factor_dup = BayesianDoubleML._gp_posterior_treated(fixed_gp(X0, hp), X0, y0_s, X_dup)
    @test size(factor_dup, 2) <= 5
    @test mean_dup[1:5] ≈ mean_dup[6:10] atol = 1.0e-12
    V_dup = factor_dup * factor_dup'
    @test V_dup[1:5, 1:5] ≈ V_dup[6:10, 6:10] atol = 1.0e-10
end

@testset "Propensity pilot estimators" begin
    rng = MersenneTwister(303)
    n = 300
    X = randn(rng, n, 3)
    p_true = BayesianDoubleML._bdid_sigmoid.(0.8 .* X[:, 1] .- 0.5 .* X[:, 2])
    D = Float64.(rand(rng, n) .< p_true)

    p_logit, clip_l = BayesianDoubleML._estimate_propensity(:logit, X, D, X, (0.01, 0.99))
    @test length(p_logit) == n
    @test cor(p_logit, p_true) > 0.95
    @test 0.0 <= clip_l <= 1.0

    # Nonlinear propensity score for :gp_logit
    p_nl_true = BayesianDoubleML._bdid_sigmoid.(1.2 .* (X[:, 1] .^ 2 .- 1.0) .- 0.5 .* X[:, 2])
    D_nl = Float64.(rand(rng, n) .< p_nl_true)
    p_gp, _ = BayesianDoubleML._estimate_propensity(:gp_logit, X, D_nl, X, (0.01, 0.99))
    @test cor(p_gp, p_nl_true) > 0.75

    # Custom callable learner + clipping
    custom_fn = (Xtr, Dtr, Xev) -> fill(0.999, size(Xev, 1))
    p_cust, clip_c = BayesianDoubleML._estimate_propensity(custom_fn, X, D, X, (0.05, 0.95))
    @test all(==(0.95), p_cust)
    @test clip_c == 1.0
end

@testset "BayesDiDModel construction and validation" begin
    rng = MersenneTwister(404)
    df = make_did_SZ2020(60; dgp = 1, tau = 1.5, rng = rng)

    original = copy(df)
    @test_throws ArgumentError BayesDiDModel(df, :dy, :d)
    @test_throws ArgumentError BayesDiDModel(df, :y0, :y1, :d; x_cols = [:y1])
    @test_throws ArgumentError BayesDiDModel(df, :dy, :d; x_cols = [:d])
    @test_throws ArgumentError BayesDiDModel(df, :dy, :d; x_cols = [:X1], cluster_col = :X1)
    m1 = BayesDiDModel(df, :dy, :d; x_cols = [:X1, :X2, :X3, :X4])
    m2 = BayesDiDModel(df, :y0, :y1, :d; x_cols = [:X1, :X2, :X3, :X4])
    @test m1.delta_Y ≈ m2.delta_Y
    @test model_type(m1) == :bayes_did
    @test nobs(m1) == 60
    @test ncovariates(m1) == 4
    @test !isfitted(m1)

    @test_throws ArgumentError BayesDiDModel(df.dy, fill(0.0, 60), Matrix(df[:, [:X1]]))
    @test_throws ArgumentError BayesDiDModel(df.dy, df.d, ones(60, 1))
    @test_throws ArgumentError BayesDiDDR(; n_folds = 0)
    @test_throws ArgumentError BayesDiDDR(; propensity = :unknown)
    @test_logs (:warn, r"Some DiD GP fits") fit!(Xoshiro(1), m1, BayesDiDDR(; n_folds = 2, max_iter = 1); n_samples = 30)
    @test !all(m1.result.pilot_converged)
    @test occursin("Pilot GP fits", sprint(summary, m1.result))
    @test df == original

    X = Matrix(df[:, [:X1, :X2]])
    fixed = BayesDiDModel(fill(3.0, length(df.d)), df.d, X)
    fit!(Xoshiro(3), fixed, BayesDiDOR(); n_samples = 50)
    @test all(isfinite, extract_att(fixed))
    @test X == Matrix(original[:, [:X1, :X2]])
    @test_throws ArgumentError BayesDiDDR(; propensity_bounds = (0.9, 0.1))
    @test_throws ArgumentError BayesDiDOR(; n_restarts = 0)
end

@testset "OR Bayes and DR Bayes estimation on Sant'Anna & Zhao DGPs" begin
    # DGP 1 (linear) with true ATT = 2.0
    rng = MersenneTwister(505)
    df1 = make_did_SZ2020(400; dgp = 1, tau = 2.0, rng = rng)

    m_or = BayesDiDModel(df1, :y0, :y1, :d; x_cols = [:X1, :X2, :X3, :X4])
    fit!(MersenneTwister(11), m_or, BayesDiDOR(); n_samples = 2000, level = 0.8)
    @test (@inferred coeftable(m_or)).level == 0.8
    @test (@inferred credible_interval(m_or)) == m_or.result.credible_interval
    @test (@inferred extract_att(m_or)) == m_or.result.att_samples
    @test vec(confint(m_or)) == collect(credible_interval(m_or))
    @test isfitted(m_or)
    @test abs(coef(m_or)[1] - 2.0) < 0.5
    ci_or = credible_interval(m_or; level = 0.95)
    @test ci_or[1] < 2.0 < ci_or[2]

    # Full-sample DR Bayes (Algorithm 2)
    m_dr_fs = BayesDiDModel(df1, :dy, :d; x_cols = [:X1, :X2, :X3, :X4])
    fit!(MersenneTwister(12), m_dr_fs, BayesDiDDR(; n_folds = 1); n_samples = 2000)
    @test abs(coef(m_dr_fs)[1] - 2.0) < 0.5
    @test m_dr_fs.result.n_folds == 1

    # K-fold cross-fitted DR Bayes (Algorithm 4)
    m_dr_cf = BayesDiDModel(df1, :dy, :d; x_cols = [:X1, :X2, :X3, :X4])
    fit!(MersenneTwister(13), m_dr_cf, BayesDiDDR(; n_folds = 5); n_samples = 2000)
    @test abs(coef(m_dr_cf)[1] - 2.0) < 0.5
    @test m_dr_cf.result.n_folds == 5
    @test length(extract_att(m_dr_cf)) == 2000

    # Deterministic reproducibility with explicit RNG
    m_dr_cf2 = BayesDiDModel(df1, :dy, :d; x_cols = [:X1, :X2, :X3, :X4])
    fit!(MersenneTwister(13), m_dr_cf2, BayesDiDDR(; n_folds = 5); n_samples = 2000)
    @test extract_att(m_dr_cf) == extract_att(m_dr_cf2)

    # DGP 4 (both propensity and outcome nonlinear in X) with :gp_logit
    df4 = make_did_SZ2020(350; dgp = 4, tau = 1.5, rng = MersenneTwister(606))
    m_dgp4 = BayesDiDModel(df4, :dy, :d; x_cols = [:X1, :X2, :X3, :X4])
    fit!(MersenneTwister(14), m_dgp4, BayesDiDDR(; propensity = :gp_logit, n_folds = 3); n_samples = 1500)
    @test isfinite(coef(m_dgp4)[1])
    @test stderror(m_dgp4)[1] > 0.0

    # StatsAPI, coeftable, summary, and extract_alpha guard
    ct = coeftable(m_dr_cf)
    @test ct.coefnames == ["ATT"]
    @test coef(m_dr_cf) == [m_dr_cf.result.estimate]
    @test stderror(m_dr_cf) == [m_dr_cf.result.standard_error]
    @test size(vcov(m_dr_cf)) == (1, 1)
    @test size(confint(m_dr_cf)) == (1, 2)
    hpd = credible_interval(m_dr_cf; level = 0.95, method = :hpd)
    @test hpd[1] < m_dr_cf.result.estimate < hpd[2]
    @test 0.0 <= pvalues(m_dr_cf.result) <= 1.0
    @test_throws ErrorException extract_alpha(m_dr_cf.result)

    io = IOBuffer()
    summary(io, m_dr_cf.result)
    s_out = String(take!(io))
    @test occursin("Semiparametric Bayesian DiD", s_out)
    @test occursin("5-Fold Cross-Fitted", s_out)
end

@testset "Equal fold weights with unequal fold sizes" begin
    D = vcat(ones(5), zeros(8))
    rng = MersenneTwister(2)
    X = randn(rng, length(D), 2)
    dy = randn(rng, length(D))
    folds = BayesianDoubleML._make_did_folds(MersenneTwister(19), D, nothing, 2)
    @test length(folds[1]) != length(folds[2])
    shifted = copy(dy)
    shifted[folds[1]] .+= D[folds[1]]
    # Changing only treated outcomes shifts every ATT draw in one fold by 1;
    # neither the GP fits nor the off-fold pilots should change.
    draws = map((dy, shifted)) do outcomes
        model = BayesDiDModel(outcomes, D, X)
        fit!(MersenneTwister(19), model, BayesDiDDR(; n_folds = 2); n_samples = 100)
        return extract_att(model)
    end
    @test draws[2] - draws[1] ≈ fill(0.5, 100)
end

@testset "Clustered Data (Algorithm 3 & cluster-level cross-fitting)" begin
    rng = MersenneTwister(707)
    df_cl = make_did_SZ2020(300; dgp = 1, tau = 1.0, clustered = true, cluster_size = 10, rho = 0.6, rng = rng)

    m_iid = BayesDiDModel(df_cl, :dy, :d; x_cols = [:X1, :X2, :X3, :X4])
    m_cl = BayesDiDModel(df_cl, :dy, :d; x_cols = [:X1, :X2, :X3, :X4], cluster_col = :cluster)
    @test m_cl.n_clusters == 30

    fit!(MersenneTwister(21), m_iid, BayesDiDOR(); n_samples = 2000)
    fit!(MersenneTwister(21), m_cl, BayesDiDOR(); n_samples = 2000)
    # Cluster Bayesian bootstrap should inflate posterior SD under positive ICC (ρ=0.6)
    @test stderror(m_cl)[1] > stderror(m_iid)[1]

    m_cl_dr = BayesDiDModel(df_cl, :dy, :d; x_cols = [:X1, :X2, :X3, :X4], cluster_col = :cluster)
    fit!(MersenneTwister(22), m_cl_dr, BayesDiDDR(; n_folds = 3); n_samples = 1500)
    @test m_cl_dr.result.n_clusters == 30
    @test abs(coef(m_cl_dr)[1] - 1.0) < 0.75

    D = [1.0, 0, 1, 1, 0, 0, 0]
    clusters = [1, 1, 2, 2, 3, 3, 4]
    for seed in 1:8
        folds = BayesianDoubleML._make_did_folds(MersenneTwister(seed), D, clusters, 2)
        @test isempty(intersect(clusters[folds[1]], clusters[folds[2]]))
        @test all(f -> sum(D[f]) >= 1 && count(iszero, D[f]) >= 2, folds)
    end
    unequal = BayesDiDModel(randn(rng, 7), D, randn(rng, 7, 1); clusters)
    for K in (1, 2)
        @test_throws ArgumentError fit!(rng, unequal, BayesDiDDR(; n_folds = K))
    end
    fit!(rng, unequal, BayesDiDOR(); n_samples = 100)
    @test isfinite(only(coef(unequal)))
end

@testset "Quasi-Bayesian binary outcomes (ΔY ∈ {-1, 0, 1})" begin
    rng = MersenneTwister(808)
    n = 400
    X = randn(rng, n, 2)
    D = Float64.(rand(rng, n) .< BayesianDoubleML._bdid_sigmoid.(0.5 .* X[:, 1]))
    p0 = BayesianDoubleML._bdid_sigmoid.(-0.5 .+ 0.6 .* X[:, 1] .+ 0.3 .* D)
    # Additive probability-scale trend + true ATT = +0.15
    trend = 0.15 .* BayesianDoubleML._bdid_sigmoid.(X[:, 2])
    p1 = clamp.(p0 .+ trend .+ 0.15 .* D, 0.01, 0.99)
    Y0 = Float64.(rand(rng, n) .< p0)
    Y1 = Float64.(rand(rng, n) .< p1)

    m_bin = BayesDiDModel(Y0, Y1, D, X)
    fit!(MersenneTwister(31), m_bin, BayesDiDDR(; n_folds = 3); n_samples = 2000)
    @test abs(coef(m_bin)[1] - 0.15) < 0.15
    ci = credible_interval(m_bin; level = 0.95)
    @test ci[1] < 0.15 < ci[2]
end

@testset "Staggered Entry Group-Time ATT(g, t) (Section 7.2)" begin
    rng = MersenneTwister(909)
    true_effects = Dict(
        (2, 2) => 1.0, (2, 3) => 1.8, (2, 4) => 2.5,
        (3, 3) => 2.2, (3, 4) => 3.0,
    )
    df_stag = make_staggered_did(450; periods = 1:4, cohorts = [2, 3], effects = true_effects, rng = rng)

    smodel = StaggeredBayesDiDModel(df_stag, :id, :time, :cohort, :y; x_cols = [:X1, :X2])
    @test model_type(smodel) == :staggered_bayes_did
    @test smodel.cohorts == [2, 3]
    @test smodel.times == [1, 2, 3, 4]
    @test_throws ArgumentError StaggeredBayesDiDModel(df_stag, :id, :time, :cohort, :y; x_cols = [:time])
    for never in (missing, Inf)
        shuffled = df_stag[randperm(Xoshiro(8), nrow(df_stag)), :]
        shuffled.cohort = replace(shuffled.cohort, 0 => never)
        other = StaggeredBayesDiDModel(shuffled, :id, :time, :cohort, :y; x_cols = [:X1, :X2])
        order = sortperm(unique(shuffled.id))
        @test other.cohort[order] == smodel.cohort
        @test other.Y[order, :] == smodel.Y
        @test other.X[order, :] ≈ smodel.X
    end

    fit!(MersenneTwister(41), smodel, BayesDiDDR(; n_folds = 3); n_samples = 1500, level = 0.8, include_pretrends = true)
    @test isfitted(smodel)

    tbl = group_time_table(smodel)
    # 5 post-treatment cells + 1 pre-treatment placebo cell (3, 1)
    @test nrow(tbl) == 6
    for row in eachrow(tbl)
        key = (row.cohort, row.time)
        expected = get(true_effects, key, 0.0)
        @test abs(row.estimate - expected) < 0.7
    end

    ct = coeftable(smodel)
    @test ct.level == 0.8
    @test confint(smodel) == credible_interval(smodel) == hcat(tbl.lower, tbl.upper)
    @test pvalues(smodel) == tbl.pvalue
    @test_throws ArgumentError vcov(smodel)
    @test length(coef(smodel)) == 6
    io = IOBuffer()
    summary(io, smodel.result)
    @test occursin("ATT(2,2)", String(take!(io)))

    for k in (1, 3)
        pilot = CountingDiDPilot(Threads.Atomic{Int}(0))
        method = BayesDiDDR(; propensity = pilot, n_folds = k, max_iter = 2, n_restarts = 1)
        @test_logs (:warn, r"Some DiD GP fits") fit!(MersenneTwister(41), smodel, method; force = true, n_samples = 20, include_pretrends = true)
        @test pilot.calls[] == k * length(smodel.cohorts)
        @test length(@inferred extract_att(smodel)) == 6
    end
end
