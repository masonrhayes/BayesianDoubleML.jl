# BayesianDoubleML.jl Test Suite
# Entry point with SafeTestsets for proper test isolation
# Optimized for CI - minimal smoke tests, no timing comparisons
#
using SafeTestsets

# Explicitly import AD backends for DifferentiationInterface compatibility
import Mooncake

# Phase 1: Core functionality tests (fast, no inference)
# These tests verify basic types, constructors, and utilities
println("\n=== Phase 1: Core Functionality ===")

@safetestset "Core Types and Utilities" begin
    include("core.jl")
end

@safetestset "Data Generating Processes" begin
    include("dgp.jl")
end

@safetestset "BDMLModel Constructors" begin
    include("models.jl")
end

@safetestset "Inference Methods" begin
    include("methods.jl")
end

@safetestset "Experimental Bayes-DR" begin
    include("bayes_dr.jl")
end

@safetestset "Semiparametric Bayesian DiD" begin
    include("bayes_did.jl")
end

# Phase 2: Inference method tests (slower, involves sampling)
# These tests verify MCMC, CollapsedVI, and VMP inference work correctly
println("\n=== Phase 2: Inference Methods ===")

@safetestset "MCMC Inference" begin
    include("mcmc.jl")
end
@safetestset "Collapsed VI" begin
    include("collapsed_vi.jl")
end
@safetestset "VMP Manual without Extension" begin
    include("vmp_manual_no_ext.jl")
end
@safetestset "VMP" begin
    include("vmp.jl")
end

# Phase 3: Feature tests (smoke tests only for CI)
# Extended tests available in test/extended/
println("\n=== Phase 3: Feature Tests ===")

@safetestset "AD Backends (Smoke Test)" begin
    include("ad_backends_smoke.jl")
end
@safetestset "Diagnostics" begin
    include("diagnostics.jl")
end
@safetestset "Alpha Extraction" begin
    include("alpha_extraction.jl")
end

# Phase 4: Integration tests (slowest, real data)
# These tests verify real data handling
println("\n=== Phase 4: Integration Tests ===")

@safetestset "Real Data (MCMC and CollapsedVI)" begin
    include("real_data.jl")
end
