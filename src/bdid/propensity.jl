# Propensity score pilot estimators and ATT Riesz representer for Semiparametric
# Doubly Robust Bayesian DiD (Breunig, Liu, & Yu, 2024, v4).

@inline function _bdid_sigmoid(x::Float64)
    return if x >= 0.0
        inv(1.0 + exp(-x))
    else
        ex = exp(x)
        ex / (1.0 + ex)
    end
end

"""
Fit an L2-regularized logistic regression via Newton-IRLS (unpenalized
intercept) and return predicted probabilities on `X_eval`.
"""
function _fit_predict_logit(
        X_train::AbstractMatrix{Float64},
        D_train::AbstractVector{Float64},
        X_eval::AbstractMatrix{Float64};
        ridge::Float64 = 1.0e-4,
        max_iter::Int = 50,
        tol::Float64 = 1.0e-9,
    )
    n, p = size(X_train)
    q = p + 1
    Z = Matrix{Float64}(undef, n, q)
    @views Z[:, 1] .= 1.0
    @views Z[:, 2:q] .= X_train

    beta = zeros(Float64, q)
    p_bar = clamp(mean(D_train), 1.0e-4, 1.0 - 1.0e-4)
    beta[1] = log(p_bar / (1.0 - p_bar))

    eta = Vector{Float64}(undef, n)
    residual = similar(eta)
    beta_try = similar(beta)
    w = Vector{Float64}(undef, n)
    grad = Vector{Float64}(undef, q)
    H = Matrix{Float64}(undef, q, q)
    WZ = Matrix{Float64}(undef, n, q)

    for _ in 1:max_iter
        mul!(eta, Z, beta)
        @inbounds for i in 1:n
            pi_i = _bdid_sigmoid(eta[i])
            residual[i] = pi_i - D_train[i]
            w[i] = max(pi_i * (1.0 - pi_i), 1.0e-12)
        end

        # Gradient of negative penalized log-likelihood: Z' (prob - D) + ridge * beta_slopes
        mul!(grad, transpose(Z), residual)
        @inbounds for j in 2:q
            grad[j] += ridge * beta[j]
        end

        # Hessian: Z' diag(w) Z + diag(0, ridge, ..., ridge)
        @inbounds for j in 1:q, i in 1:n
            WZ[i, j] = w[i] * Z[i, j]
        end
        mul!(H, transpose(Z), WZ)
        H[1, 1] += 1.0e-10
        @inbounds for j in 2:q
            H[j, j] += ridge
        end

        step_vec = ldiv!(cholesky!(Symmetric(H)), grad)
        # Backtracking line search if step diverges
        step_size = 1.0
        cur_obj = _logit_objective(eta, D_train, beta, ridge)
        for _ in 1:15
            @. beta_try = beta - step_size * step_vec
            mul!(eta, Z, beta_try)
            if _logit_objective(eta, D_train, beta_try, ridge) <= cur_obj + 1.0e-12
                break
            end
            step_size *= 0.5
        end
        max_diff = maximum(i -> abs(beta_try[i] - beta[i]), eachindex(beta))
        copyto!(beta, beta_try)
        max_diff < tol && break
    end

    n_eval = size(X_eval, 1)
    eta_eval = Vector{Float64}(undef, n_eval)
    mul!(eta_eval, X_eval, view(beta, 2:q))
    b0 = beta[1]
    @. eta_eval = _bdid_sigmoid(b0 + eta_eval)
    return eta_eval
end

function _logit_objective(eta, D, beta, ridge)
    obj = 0.0
    @inbounds for i in eachindex(D)
        ei = eta[i]
        # log(1 + exp(ei)) - D[i] * ei stably
        obj += (ei > 0.0 ? ei + log1p(exp(-ei)) : log1p(exp(ei))) - D[i] * ei
    end
    @inbounds for j in 2:length(beta)
        obj += 0.5 * ridge * beta[j]^2
    end
    return obj
end

"""
Fit a Laplace-approximated isotropic SE Gaussian Process binary classifier
(Rasmussen & Williams, 2006, Algorithms 3.1 & 3.2) and return predicted
probabilities on `X_eval`.
"""
function _laplace_gp_mode(K::Matrix{Float64}, D::AbstractVector{Float64}; max_iter::Int = 25, tol::Float64 = 1.0e-7)
    n = length(D)
    f = zeros(Float64, n)
    b = similar(f)
    tmp = similar(f)
    f_new = similar(f)
    kernel = Symmetric(K, :L)
    sqrt_w = Vector{Float64}(undef, n)
    B = Matrix{Float64}(undef, n, n)
    a = zeros(Float64, n)

    for _ in 1:max_iter
        @inbounds for i in 1:n
            p_i = _bdid_sigmoid(f[i])
            sqrt_w[i] = sqrt(max(p_i * (1.0 - p_i), 1.0e-12))
            b[i] = sqrt_w[i]^2 * f[i] + (D[i] - p_i)
        end
        # B = I + W^{1/2} K W^{1/2}
        L = _laplace_factor!(B, K, sqrt_w)
        # a = b - W^{1/2} L' \ (L \ (W^{1/2} K b))
        mul!(tmp, kernel, b)
        tmp .*= sqrt_w
        ldiv!(L, tmp)
        ldiv!(transpose(L), tmp)
        @. a = b - sqrt_w * tmp
        mul!(f_new, kernel, a)
        diff = maximum(i -> abs(f_new[i] - f[i]), eachindex(f))
        copyto!(f, f_new)
        diff < tol && break
    end

    # Recompute final B and Laplace log marginal likelihood
    log_lik = 0.0
    @inbounds for i in 1:n
        fi = f[i]
        p_i = _bdid_sigmoid(fi)
        sqrt_w[i] = sqrt(max(p_i * (1.0 - p_i), 1.0e-12))
        log_lik += D[i] * fi - (fi > 0.0 ? fi + log1p(exp(-fi)) : log1p(exp(fi)))
    end
    L = _laplace_factor!(B, K, sqrt_w)
    logdet_half = 0.0
    @inbounds for i in 1:n
        logdet_half += log(L[i, i])
    end
    lml = -0.5 * dot(a, f) + log_lik - logdet_half
    return f, a, sqrt_w, L, lml
end

function _laplace_factor!(B, K, sqrt_w)
    n = length(sqrt_w)
    @inbounds for j in 1:n
        for i in j:n
            B[i, j] = sqrt_w[i] * K[i, j] * sqrt_w[j]
        end
        B[j, j] += 1.0
    end
    return cholesky!(Symmetric(B, :L)).L
end

function _fit_predict_gp_logit(
        X_train::AbstractMatrix{Float64},
        D_train::AbstractVector{Float64},
        X_eval::AbstractMatrix{Float64},
    )
    n, p = size(X_train)
    K_buf = Matrix{Float64}(undef, n, n)
    Xs = Matrix{Float64}(undef, n, p)
    sqn = Vector{Float64}(undef, n)

    base_scale = 1.0 / sqrt(float(p))
    nu_grid = (1.0, 2.5)
    scale_grid = (0.3 * base_scale, base_scale, 2.5 * base_scale)

    best_lml = -Inf
    best_nu = 1.0
    best_scale = base_scale
    best = nothing

    for nu in nu_grid, sc in scale_grid
        scales = fill(sc, p)
        _se_kernel!(K_buf, X_train, nu, scales, Xs, sqn)
        @inbounds for i in 1:n
            K_buf[i, i] += _GP_JITTER
        end
        _, a, sw, L, lml = _laplace_gp_mode(K_buf, D_train)
        if lml > best_lml
            best_lml = lml
            best_nu = nu
            best_scale = sc
            best = (a, sw, L)
        end
    end

    best === nothing && error("GP propensity fit found no valid marginal likelihood")
    best_a, best_sw, best_L = best
    scales_best = fill(best_scale, p)
    K_star = _se_cross_kernel(X_eval, X_train, best_nu, scales_best)
    f_mean = K_star * best_a

    # Probit-approximation predictive integral over latent variance (R&W Eq. 3.25)
    # v_i = K(x_i, x_i) - ||L \ (sqrt_w .* k_i)||²
    V_mat = Matrix(transpose(K_star))
    @inbounds for j in axes(V_mat, 2), i in axes(V_mat, 1)
        V_mat[i, j] *= best_sw[i]
    end
    ldiv!(best_L, V_mat)
    nu2 = best_nu * best_nu
    n_eval = size(X_eval, 1)
    preds = Vector{Float64}(undef, n_eval)
    @inbounds for i in 1:n_eval
        v_i = max(nu2 - sum(abs2, view(V_mat, :, i)), 0.0)
        # MacKay approximation: ∫ σ(f) N(f; μ, v) df ≈ σ(μ / sqrt(1 + π v / 8))
        preds[i] = _bdid_sigmoid(f_mean[i] / sqrt(1.0 + (π / 8.0) * v_i))
    end
    return preds
end

"""
Dispatch propensity score estimation to `:logit`, `:gp_logit`, or a custom
callable `(X_train, D_train, X_eval) -> Vector{Float64}`, then clamp to
`bounds` and return `(pi_hat, clipped_fraction)`.
"""
function _estimate_propensity(
        propensity,
        X_train::AbstractMatrix{Float64},
        D_train::AbstractVector{Float64},
        X_eval::AbstractMatrix{Float64},
        bounds::Tuple{Float64, Float64},
    )
    raw = if propensity === :logit
        _fit_predict_logit(X_train, D_train, X_eval)
    elseif propensity === :gp_logit
        _fit_predict_gp_logit(X_train, D_train, X_eval)
    elseif applicable(propensity, X_train, D_train, X_eval)
        Vector{Float64}(propensity(X_train, D_train, X_eval))
    else
        throw(
            ArgumentError(
                "propensity must be :logit, :gp_logit, or a callable " *
                    "(X_train, D_train, X_eval) -> Vector{Float64}",
            ),
        )
    end

    n_eval = size(X_eval, 1)
    length(raw) == n_eval || throw(
        DimensionMismatch("propensity learner returned $(length(raw)) predictions for $n_eval rows"),
    )
    all(isfinite, raw) || throw(ArgumentError("propensity predictions must be finite"))

    lower, upper = bounds
    clipped = 0
    pi_hat = Vector{Float64}(undef, n_eval)
    @inbounds for i in 1:n_eval
        val = raw[i]
        if val < lower || val > upper
            clipped += 1
        end
        pi_hat[i] = clamp(val, lower, upper)
    end
    return pi_hat, clipped / n_eval
end

"""
Compute the ATT Riesz representer (Breunig, Liu, & Yu, Eq. 3.7):

- `gamma_0[i] = γ̂(0, X_i) = -π̂(X_i) / (π̄̂ * (1 - π̂(X_i)))` (for the adjusted
  prior kernel `K_c` at all observations `i`), and
- `gamma_D[i] = γ̂(D_i, X_i)` (equal to `1 / π̄̂` if `D_i == 1`, else `gamma_0[i]`,
  for the posterior bias correction in Eq. 3.10).
"""
function _riesz_representer(
        D::AbstractVector{Float64},
        pi_hat::Vector{Float64},
        pi_bar::Float64,
    )
    n = length(D)
    inv_pi_bar = inv(pi_bar)
    gamma_0 = Vector{Float64}(undef, n)
    gamma_D = Vector{Float64}(undef, n)
    @inbounds for i in 1:n
        p_i = pi_hat[i]
        g0 = -inv_pi_bar * p_i / (1.0 - p_i)
        gamma_0[i] = g0
        gamma_D[i] = D[i] == 1.0 ? inv_pi_bar : g0
    end
    return gamma_0, gamma_D
end
