module BayesianDoubleML

using StatsAPI

# Core exports - dispatch-based API with mutating fit!
export fit!, BDMLModel,
    AbstractBDMLModel, BDMLBasicModel, BDMLHierarchicalModel,
    BayesDRModel, BayesDRMCMCMethod, BayesDRMCMC, BayesDRResult, BayesDRCurveResult,
    AbstractInferenceMethod, MCMCMethod, CollapsedMCMCMethod, VMPMethod,
    CollapsedVIMethod,
    MCMCNUTS, CollapsedMCMC, VMP, CollapsedVI,
    # VMP backends
    AbstractVMPBackend, RxInferVMP, ManualCoordinateAscentVMP,
    # Method traits
    uses_sampling, supports_subsampling, is_deterministic, default_n_samples, default_n_iterations,
    # Accessors
    nobs, ncovariates, model_type, standardization_stats, isfitted,
    # Results
    extract_alpha, BDMLData, AbstractBDMLResult, BDMLMCMCResult, BDMLVIResult, BDMLVMPResult,
    # Coeftable
    coeftable, BDMLCoeftable, confint, exposure_response_curve, average_derivative,
    plot_exposure_response_curve,
    ess, pvalues, hpd_interval, mcse, rhat, rhat_statistic, chain_info,
    # StatsAPI functions
    coef, stderror, vcov,
    # Summary
    summary,
    # Utilities
    credible_interval,
    # AD backends for VI configuration
    AutoReverseDiff, AutoForwardDiff, AutoZygote, AutoMooncake,
    # DGP
    make_plr_DTL2025, make_irm_APD2022, make_er_APD2022, make_plr_LML2025

using Turing
using AdvancedVI
using ADTypes
using DataFrames
using Distributions
using LinearAlgebra
using FlexiChains
using DifferentiationInterface
using Random
using ReverseDiff
using Statistics
using NaNMath
import Optim
using Optimisers
using LogDensityProblems
using UnicodePlots
using Printf


include("types.jl")
include("utils.jl")
include("alpha.jl")                   # Basic extract_alpha for MCMC, VI, VMP results

# Multiple Dispatch System for BDML
# Provides unified fit!() interface that dispatches on model type and method type
include("methods.jl")       # Method types: MCMCMethod, VMPMethod, CollapsedVIMethod
include("models.jl")      # Model types: BDMLBasicModel, BDMLHierarchicalModel
include("collapsed/collapsed.jl")
include("mcmc/mcmc_model.jl")          # Full and collapsed MCMC model specifications
include("collapsed/collapsed_vi_model.jl")
include("collapsed/vi_diagnostics.jl")  # ELBO convergence checking (shared by CollapsedVI)
include("fit.jl")  # Dispatch-based fit!() functions
include("bdr/bayes_dr.jl")
include("vmp/vmp_manual_coordinate_ascent.jl")
include("collapsed/collapsed_vi_fit.jl")

include("coeftable.jl")    # StatsAPI-compliant coeftable with HPD intervals

# Summary and visualization
include("summary.jl")

# Semiparametric Bayesian Difference-in-Differences (Breunig, Liu, & Yu, 2024/2026)
include("bdid/bayes_did.jl")

# Data Generating Processes (for simulations)
include("datasets/dgp.jl")
using .DGP

end
