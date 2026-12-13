# One exponential per treated cluster, divided by its total size (eq. 7.1).
# Prepare the mapping once per fold, not once per draw batch.
function _bootstrap_clusters(clusters, treated)
    clusters === nothing && return nothing
    sizes = zeros(Int, maximum(clusters))
    for c in clusters
        sizes[c] += 1
    end
    ids = clusters[treated]
    groups = unique(ids)
    index = Dict(c => i for (i, c) in enumerate(groups))
    return (; group = [index[c] for c in ids], scale = 1.0 ./ sizes[groups], draws = zeros(length(groups)))
end

function _bootstrap_weights!(W, rng, clusters)
    @inbounds for s in axes(W, 2)
        if clusters !== nothing
            for i in eachindex(clusters.draws)
                clusters.draws[i] = randexp(rng) * clusters.scale[i]
            end
        end
        total = 0.0
        for j in axes(W, 1)
            w = clusters === nothing ? randexp(rng) : clusters.draws[clusters.group[j]]
            W[j, s] = w
            total += w
        end
        inv_total = inv(total)
        for j in axes(W, 1)
            W[j, s] *= inv_total
        end
    end
    return W
end

# ATT = offset + w' residual + scale * (correction - F'w)' z.
# OR has no correction. DR adds the control projection and treated Riesz term.
function _att_draws(
        rng, residual, F, scale, clusters, treated, n_samples;
        offset = 0.0, correction = zeros(size(F, 2)), batch_size = 512
    )
    rank = size(F, 2)
    # Draw all Gaussian innovations first so batching preserves the RNG stream.
    Z = randn(rng, rank, n_samples)
    mapping = _bootstrap_clusters(clusters, treated)
    width = min(batch_size, n_samples)
    weights = Matrix{Float64}(undef, length(treated), width)
    projected = Matrix{Float64}(undef, rank, width)
    samples = Vector{Float64}(undef, n_samples)
    for batch in Iterators.partition(1:n_samples, width)
        W = view(weights, :, 1:length(batch))
        P = view(projected, :, 1:length(batch))
        _bootstrap_weights!(W, rng, mapping)
        mul!(view(samples, batch), transpose(W), residual)
        rank > 0 && mul!(P, transpose(F), W)
        for (j, s) in enumerate(batch)
            noise = 0.0
            @inbounds @simd for i in 1:rank
                noise += (correction[i] - P[i, j]) * Z[i, s]
            end
            samples[s] += offset + scale * noise
        end
    end
    return samples
end
