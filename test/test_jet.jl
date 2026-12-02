using JET
using AshDieback
using Test

@testset "JET static analysis" begin
    JET.test_package(AshDieback; target_modules = (AshDieback,), toplevel_logger = nothing)
end
