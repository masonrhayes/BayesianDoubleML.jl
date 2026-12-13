# Semiparametric Bayesian Difference-in-Differences (Breunig, Liu, & Yu, 2024, v4)
# ARD SE GP with BLAS3 analytical gradients, propensity pilot learners,
# exact (n_t+1) subspace posterior sampling,
# clustered Bayesian bootstrap, and staggered group-time ATT(g, t).

include("gp.jl")
include("propensity.jl")
include("bayes_did_types.jl")
include("sampling.jl")
include("bayes_did_fit.jl")
include("bayes_did_statsapi.jl")
include("dgp_did.jl")

export BayesDiDModel, BayesDiDORMethod, BayesDiDOR, BayesDiDDRMethod, BayesDiDDR,
    BayesDiDResult, GPHyperparameters,
    StaggeredBayesDiDModel, StaggeredBayesDiDResult,
    extract_att, group_time_table,
    make_did_SZ2020, make_staggered_did
