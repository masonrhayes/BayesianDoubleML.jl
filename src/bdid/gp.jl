# Exact ARD Squared Exponential Gaussian Process engine for Semiparametric
# Bayesian Difference-in-Differences (Breunig, Liu, & Yu, 2024, v4).
#
# Key exact speedups:
# 1. Constant prior mean μ is profiled out analytically in closed form.
# 2. Exact analytical BLAS3 gradients of the log marginal likelihood (one
#    Cholesky + potri! + symm! per step; zero n×n×p tensors).
# 3. Exact rank-1 Cholesky update for the Riesz-adjusted kernel K_c.
# 4. Exact (n_t + 1)-dimensional subspace posterior for DR Bayes (and n_t for
#    OR Bayes), avoiding O(n³) posterior covariance factorization.

"""
    GPHyperparameters

Fitted hyperparameters of the ARD Squared Exponential Gaussian Process:

```math
K(x, x') = \\nu^2 \\exp\\!\\left(-\\frac{1}{2} \\sum_{l=1}^{p} a_l^2 (x_l - x'_l)^2\\right),
```

with constant mean `mu` and observation noise standard deviation `sigma` on the
internal standardized outcome scale.
"""
struct GPHyperparameters
    mu::Float64
    nu::Float64
    scales::Vector{Float64}
    sigma::Float64
    log_marginal_likelihood::Float64
    converged::Bool
    iterations::Int
end

# Transient: only hp is retained in public results. DR consumes the factor.
struct _GPFit
    hp::GPHyperparameters
    theta::Vector{Float64}
    kernel::Symmetric{Float64, Matrix{Float64}}
    factor::Cholesky{Float64, Matrix{Float64}}
end

struct _GPWorkspace
    X_scaled::Matrix{Float64}
    sq_norms::Vector{Float64}
    K::Matrix{Float64}
    C::Matrix{Float64}
    W::Matrix{Float64}
    scales::Vector{Float64}
    QX::Matrix{Float64}
    q_row::Vector{Float64}
    v_one::Vector{Float64}
    v_y::Vector{Float64}
    alpha::Vector{Float64}
    residual::Vector{Float64}
end

function _GPWorkspace(n::Int, p::Int)
    return _GPWorkspace(
        Matrix{Float64}(undef, n, p),
        Vector{Float64}(undef, n),
        Matrix{Float64}(undef, n, n),
        Matrix{Float64}(undef, n, n),
        Matrix{Float64}(undef, n, n),
        Vector{Float64}(undef, p),
        Matrix{Float64}(undef, n, p),
        Vector{Float64}(undef, n),
        Vector{Float64}(undef, n),
        Vector{Float64}(undef, n),
        Vector{Float64}(undef, n),
        Vector{Float64}(undef, n),
    )
end

const _GP_JITTER = 1.0e-9
const _GP_LOG_NU_BOUNDS = (-6.0, 4.0)
const _GP_LOG_SIGMA_BOUNDS = (-5.5, 3.0)
const _GP_LOG_SCALE_BOUNDS = (-6.0, 4.0)

"""
Fill only the lower triangle of the squared-exponential kernel `K` on `X`
(n × p) with amplitude `nu` and inverse lengthscales `scales` (length p).
"""
function _se_kernel!(
        K::StridedMatrix{Float64},
        X::AbstractMatrix{Float64},
        nu::Float64,
        scales::AbstractVector{Float64},
        X_scaled::Matrix{Float64},
        sq_norms::Vector{Float64},
    )
    n, p = size(X)
    nu2 = nu * nu
    if p >= 4
        fill!(sq_norms, 0.0)
        @inbounds for l in 1:p
            al = scales[l]
            for i in 1:n
                v = al * X[i, l]
                X_scaled[i, l] = v
                sq_norms[i] += v * v
            end
        end
        BLAS.syrk!('L', 'N', -2.0, X_scaled, 0.0, K)
        @inbounds for j in 1:n
            sj = sq_norms[j]
            K[j, j] = nu2
            for i in (j + 1):n
                d2 = K[i, j] + sq_norms[i] + sj
                K[i, j] = nu2 * exp(-0.5 * max(d2, 0.0))
            end
        end
    else
        @inbounds for j in 1:n
            K[j, j] = nu2
            _se_column!(K, j, (j + 1):n, X, X, scales, nu2)
        end
    end
    return K
end

function _se_column!(K, j, rows, X1, X2, scales, nu2)
    @inbounds for i in rows
        K[i, j] = 0.0
    end
    @inbounds for l in eachindex(scales)
        for i in rows
            K[i, j] += abs2(scales[l] * (X1[i, l] - X2[j, l]))
        end
    end
    @inbounds for i in rows
        K[i, j] = nu2 * exp(-0.5 * K[i, j])
    end
    return nothing
end

"""
Compute cross-covariance matrix `K(X1, X2)` of size `(n1, n2)` using the ARD SE
kernel.
"""
function _se_cross_kernel(
        X1::AbstractMatrix{Float64},
        X2::AbstractMatrix{Float64},
        nu::Float64,
        scales::AbstractVector{Float64},
    )
    K = Matrix{Float64}(undef, size(X1, 1), size(X2, 1))
    return _se_cross_kernel!(K, X1, X2, nu, scales)
end

function _se_cross_kernel!(K, X1, X2, nu, scales)
    n1, p = size(X1)
    n2 = size(X2, 1)
    nu2 = nu * nu
    if p >= 4
        X1s = X1 .* reshape(scales, 1, p)
        X2s = X2 .* reshape(scales, 1, p)
        s1 = vec(sum(abs2, X1s; dims = 2))
        s2 = vec(sum(abs2, X2s; dims = 2))
        mul!(K, X1s, transpose(X2s), -2.0, 0.0)
        @inbounds for j in 1:n2
            s2j = s2[j]
            for i in 1:n1
                d2 = K[i, j] + s1[i] + s2j
                K[i, j] = nu2 * exp(-0.5 * (d2 > 0.0 ? d2 : 0.0))
            end
        end
    else
        for j in 1:n2
            _se_column!(K, j, 1:n1, X1, X2, scales, nu2)
        end
    end
    return K
end

"""
Evaluate the negative profiled GP log marginal likelihood and its exact
analytical gradient with respect to `theta = [log(nu), log(sigma), log.(scales)...]`.

Returns `(nlml, mu_hat)`. Writes the gradient into `grad` when `compute_grad=true`.
"""
function _gp_nlml_and_grad!(
        grad::Union{Nothing, Vector{Float64}},
        theta::AbstractVector{Float64},
        X::AbstractMatrix{Float64},
        y::AbstractVector{Float64},
        ws::_GPWorkspace;
        compute_grad::Bool = true,
    )
    n, p = size(X)
    nu = exp(theta[1])
    sigma = exp(theta[2])
    sigma2 = sigma * sigma
    scales = @view theta[3:(p + 2)]
    a = ws.scales
    @inbounds for l in 1:p
        a[l] = exp(scales[l])
    end

    _se_kernel!(ws.K, X, nu, a, ws.X_scaled, ws.sq_norms)
    LAPACK.lacpy!(ws.C, ws.K, 'L')
    diag_add = sigma2 + _GP_JITTER
    @inbounds for i in 1:n
        ws.C[i, i] += diag_add
    end

    # Cholesky factorization C = L * L' in-place
    _, chol_info = LAPACK.potrf!('L', ws.C)
    if chol_info != 0
        if compute_grad && grad !== nothing
            fill!(grad, 0.0)
        end
        return Inf, 0.0
    end

    L = LowerTriangular(ws.C)
    # Solve C * v_one = 1 and C * v_y = y
    fill!(ws.v_one, 1.0)
    ldiv!(L, ws.v_one)
    ldiv!(transpose(L), ws.v_one)

    copyto!(ws.v_y, y)
    ldiv!(L, ws.v_y)
    ldiv!(transpose(L), ws.v_y)

    denom = sum(ws.v_one)
    mu_hat = denom > 0.0 ? sum(ws.v_y) / denom : mean(y)

    @inbounds for i in 1:n
        ws.residual[i] = y[i] - mu_hat
        ws.alpha[i] = ws.v_y[i] - mu_hat * ws.v_one[i]
    end

    logdet_half = 0.0
    @inbounds for i in 1:n
        logdet_half += log(ws.C[i, i])
    end
    quad = dot(ws.residual, ws.alpha)
    nlml = 0.5 * quad + logdet_half + 0.5 * n * log(2π)

    if !compute_grad || grad === nothing
        return nlml, mu_hat
    end

    # Compute C^{-1} in-place in ws.W from lower Cholesky factor ws.C
    LAPACK.lacpy!(ws.W, ws.C, 'L')
    LAPACK.potri!('L', ws.W)
    # Overwrite W with Q. Each off-diagonal entry contributes to two row sums.
    tr_W = 0.0
    fill!(ws.q_row, 0.0)
    @inbounds for j in 1:n
        aj = ws.alpha[j]
        w = ws.W[j, j] - aj * aj
        tr_W += w
        ws.W[j, j] = w * ws.K[j, j]
        row = ws.q_row[j] + ws.W[j, j]
        @simd for i in (j + 1):n
            q_ij = (ws.W[i, j] - ws.alpha[i] * aj) * ws.K[i, j]
            ws.W[i, j] = q_ij
            row += q_ij
            ws.q_row[i] += q_ij
        end
        ws.q_row[j] = row
    end

    grad[1] = sum(ws.q_row)
    grad[2] = sigma2 * tr_W

    # ARD lengthscale gradients via a single BLAS3 symm!:
    # ∂f/∂log(a_l) = -a_l² * (∑_i q_i X_{il}² - ∑_i X_{il} (Q X)_{il})
    mul!(ws.QX, Symmetric(ws.W, :L), X)
    @inbounds for l in 1:p
        s_diag = 0.0
        s_quad = 0.0
        for i in 1:n
            x_il = X[i, l]
            s_diag += ws.q_row[i] * x_il * x_il
            s_quad += x_il * ws.QX[i, l]
        end
        grad[2 + l] = -(a[l] * a[l]) * (s_diag - s_quad)
    end

    return nlml, mu_hat
end

"""
Fit the ARD Squared Exponential GP hyperparameters on standardized control data
`(X0, y0)` by maximizing the profiled log marginal likelihood.
"""
function _fit_gp(
        X0::AbstractMatrix{Float64},
        y0::AbstractVector{Float64};
        use_threads::Bool = false,
        n_restarts::Int = 2,
        max_iter::Int = 150,
        warm_start::Union{Nothing, Vector{Float64}} = nothing,
        rng::AbstractRNG = Random.default_rng(),
    )
    n, p = size(X0)
    lower = vcat(_GP_LOG_NU_BOUNDS[1], _GP_LOG_SIGMA_BOUNDS[1], fill(_GP_LOG_SCALE_BOUNDS[1], p))
    upper = vcat(_GP_LOG_NU_BOUNDS[2], _GP_LOG_SIGMA_BOUNDS[2], fill(_GP_LOG_SCALE_BOUNDS[2], p))

    options = Optim.Options(iterations = max_iter, g_abstol = 1.0e-5, f_abstol = 1.0e-10, f_reltol = 1.0e-10)

    y_sd = std(y0)
    base_nu = y_sd > 1.0e-8 ? log(y_sd) : 0.0
    base_sigma = y_sd > 1.0e-8 ? log(0.5 * y_sd) : -2.0
    base_scale = -0.5 * log(float(p))

    starts = Vector{Vector{Float64}}()
    if warm_start !== nothing && length(warm_start) == p + 2
        push!(starts, warm_start)
    end
    n_restarts >= 1 || throw(ArgumentError("n_restarts must be positive"))
    if length(starts) < n_restarts
        push!(starts, vcat(base_nu, base_sigma, fill(base_scale, p)))
    end
    while length(starts) < n_restarts
        perturb = vcat(
            base_nu + 0.5 * randn(rng),
            base_sigma + 0.5 * randn(rng),
            base_scale .+ 0.5 .* randn(rng, p),
        )
        push!(starts, perturb)
    end

    # Bound workspace memory by the worker count; select ties in start order.
    workers = use_threads ? min(Threads.nthreads(), n_restarts) : 1
    spaces = [_GPWorkspace(n, p) for _ in 1:workers]
    results = Vector{Tuple{Float64, Vector{Float64}, Bool, Int}}(undef, n_restarts)
    function run_starts(worker)
        space = spaces[worker]
        f(th) = first(_gp_nlml_and_grad!(nothing, th, X0, y0, space; compute_grad = false))
        fg!(g, th) = first(_gp_nlml_and_grad!(g, th, X0, y0, space))
        for i in worker:workers:n_restarts
            initial = clamp.(starts[i], lower, upper)
            objective = Optim.OnceDifferentiable(f, fg!, fg!, initial)
            fit = Optim.optimize(objective, lower, upper, initial, Optim.LBFGSB(), options)
            results[i] = (Optim.minimum(fit), Optim.minimizer(fit), Optim.converged(fit), Optim.iterations(fit))
        end
        return
    end
    if workers == 1
        run_starts(1)
    else
        Threads.@threads for worker in 1:workers
            run_starts(worker)
        end
    end
    best_nlml, best_theta, best_conv, best_iter = argmin(r -> isfinite(first(r)) ? first(r) : Inf, results)
    isfinite(best_nlml) || error("GP hyperparameter optimization found no finite marginal likelihood")
    ws = first(spaces)
    _, best_mu = _gp_nlml_and_grad!(nothing, best_theta, X0, y0, ws; compute_grad = false)
    hp = GPHyperparameters(
        best_mu,
        exp(best_theta[1]),
        exp.(best_theta[3:(p + 2)]),
        exp(best_theta[2]),
        -best_nlml,
        best_conv,
        best_iter,
    )
    return _GPFit(hp, best_theta, Symmetric(ws.K, :L), Cholesky(ws.C, 'L', 0))
end

function _gp_posterior_mean(gp::_GPFit, X0, y0, X_eval)
    hp = gp.hp
    alpha = gp.factor \ (y0 .- hp.mu)
    K_eval_0 = _se_cross_kernel(X_eval, X0, hp.nu, hp.scales)
    return hp.mu .+ K_eval_0 * alpha
end

"""
Construct a sampling factor `U` (dim × r) such that `U * U' ≈ V` for a positive
semidefinite symmetric matrix `V`, using pivoted Cholesky to handle duplicate or
discrete covariates cleanly without large artificial jitter.
"""
function _psd_factor!(V::Matrix{Float64})
    d = size(V, 1)
    avg_diag = max(tr(V) / d, 1.0)
    tol = 1.0e-12 * avg_diag
    F = cholesky!(Symmetric(V, :L), RowMaximum(); tol = tol, check = false)
    r = F.rank
    if r == 0
        return zeros(Float64, d, 0)
    end
    # F.L[1:d, 1:r] satisfies V[F.p, F.p] ≈ L_r * L_r'
    L_r = F.L
    U = Matrix{Float64}(undef, d, r)
    @inbounds for col in 1:r, row in 1:d
        U[F.p[row], col] = L_r[row, col]
    end
    return U
end

"""
Compute the exact GP posterior distribution of `m(X_1)` at treated covariates
`X1` (OR Bayes, Algorithm 1), returning `(mean_1, factor_1)` where
`factor_1 * factor_1' ≈ V(m_1)` (size `n_t × r`).
"""
function _gp_posterior_treated(
        gp::_GPFit,
        X0::AbstractMatrix{Float64},
        y0::AbstractVector{Float64},
        X1::AbstractMatrix{Float64},
    )
    hp = gp.hp
    p = size(X0, 2)
    nt = size(X1, 1)

    K10 = _se_cross_kernel(X1, X0, hp.nu, hp.scales)
    K11 = Matrix{Float64}(undef, nt, nt)
    _se_kernel!(K11, X1, hp.nu, hp.scales, Matrix{Float64}(undef, nt, p), Vector{Float64}(undef, nt))

    alpha = gp.factor \ (y0 .- hp.mu)
    mean_1 = hp.mu .+ K10 * alpha

    factor_1 = _gp_conditional_factor!(K11, K10, gp.factor)
    return mean_1, factor_1
end

function _gp_conditional_factor!(prior_cov, cross_cov, F)
    # Both covariance blocks are disposable once the mean is computed.
    B = rdiv!(cross_cov, F.U)
    BLAS.syrk!('L', 'N', -1.0, B, 1.0, prior_cov)
    return _psd_factor!(prior_cov)
end

"""
Compute the exact prior-adjusted GP posterior distribution of the `(n_t + 1)`-
dimensional projection `ϕ = [u0' * m0; m1]` for DR Bayes (Algorithms 2 & 4),
where `K_c(x, x') = K(x, x') + ς² * g(x) * g(x')` with `g(x) = γ̂(0, x)` and
`u0 = g0 / n_fold`.

Returns `(mean_phi, factor_phi)` where `factor_phi * factor_phi' ≈ V(ϕ)`.
"""
function _gp_posterior_dr_subspace!(
        gp::_GPFit,
        X0::AbstractMatrix{Float64},
        y0::AbstractVector{Float64},
        X1::AbstractMatrix{Float64},
        g0::Vector{Float64},
        g1::Vector{Float64},
        u0::Vector{Float64},
        varsigma::Float64,
    )
    n0, p = size(X0)
    nt = size(X1, 1)
    vs2 = varsigma * varsigma

    # Base control kernel K(X0, X0) and base Cholesky C0 = K00 + σ² I
    # Consume the factor only after the unadjusted pilot has been computed.
    hp, K00, F_c0 = gp.hp, gp.kernel, gp.factor

    # Rank-1 Cholesky update for C_{c,0} = C0 + ς² g0 g0'
    if varsigma > 0.0
        lowrankupdate!(F_c0, varsigma .* g0)
    end

    # Form adjusted kernel blocks implicitly/explicitly
    # K_c(X0, X0) * u0 = K00 * u0 + ς² (g0' * u0) * g0
    g0_dot_u0 = dot(g0, u0)
    Kc00_u0 = K00 * u0
    @. Kc00_u0 += (vs2 * g0_dot_u0) * g0

    # K_c(X1, X0) = K10 + ς² g1 g0'
    K_phi_0 = Matrix{Float64}(undef, nt + 1, n0)
    Kc10 = @view K_phi_0[2:end, :]
    _se_cross_kernel!(Kc10, X1, X0, hp.nu, hp.scales)
    if vs2 > 0.0
        BLAS.ger!(vs2, g1, g0, Kc10)
    end

    # K_c(X1, X1) = K11 + ς² g1 g1'
    K_phi_phi = Matrix{Float64}(undef, nt + 1, nt + 1)
    Kc11 = @view K_phi_phi[2:end, 2:end]
    _se_kernel!(Kc11, X1, hp.nu, hp.scales, Matrix{Float64}(undef, nt, p), Vector{Float64}(undef, nt))
    if vs2 > 0.0
        BLAS.syr!('L', vs2, g1, Kc11)
    end

    # Assemble K_{ϕ, 0} (nt+1 × n0) and K_{ϕ, ϕ} (nt+1 × nt+1)
    K_phi_0[1, :] .= Kc00_u0

    K_phi_phi[1, 1] = dot(u0, Kc00_u0)
    mul!(view(K_phi_phi, 2:(nt + 1), 1), Kc10, u0)

    # Posterior mean of ϕ
    alpha = F_c0 \ (y0 .- hp.mu)
    mean_phi = K_phi_0 * alpha
    mean_phi[1] += hp.mu * sum(u0)
    @inbounds for i in 2:(nt + 1)
        mean_phi[i] += hp.mu
    end

    # Posterior covariance V(ϕ) = K_{ϕ,ϕ} - B' B,  B = L_{c,0} \ K_{ϕ,0}'
    factor_phi = _gp_conditional_factor!(K_phi_phi, K_phi_0, F_c0)
    return mean_phi, factor_phi
end
