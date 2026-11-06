using Reactant, Microfloats, Test
using Reactant: TracedRNumber

const MICROFLOATS = (
    Float8_E5M2,
    Float8_E4M3,
    Float8_E3M4,
    Float8_E4M3FN,
    Float8_E8M0FNU,
    Float6_E2M3FN,
    Float6_E3M2FN,
    Float4_E2M1FN,
)

# every finite encoding of T
function finite_encodings(T)
    xs = [reinterpret(T, UInt8(i)) for i in 0:(2^Microfloats.bitwidth(T) - 1)]
    return filter(x -> isfinite(Float32(x)), xs)
end

@testset "Microfloats: $T" for T in MICROFLOATS
    R = Reactant.reactant_primitive(T)
    x = finite_encodings(T)
    x_ra = Reactant.to_rarray(x)

    @test eltype(x_ra) == R
    @test reinterpret(UInt8, Array(x_ra)) == reinterpret.(UInt8, x)

    maxall(x) = TracedRNumber{Float32}(maximum(x))
    minall(x) = TracedRNumber{Float32}(minimum(x))

    # XLA has no FP6 literals (lowering one aborts the process) and no FP6 codegen, so FP6
    # arrays can only be moved, and Reactant refuses FP6 constants
    if T in (Float6_E2M3FN, Float6_E3M2FN)
        @test_throws ArgumentError @jit(maxall(x_ra))
    else
        widen(x) = TracedRNumber{Float32}.(x)
        @test Array(@jit(widen(x_ra))) == Float32.(x)

        narrow(y) = TracedRNumber{R}.(y)
        @test reinterpret(UInt8, Array(@jit(narrow(Reactant.to_rarray(Float32.(x)))))) ==
            reinterpret.(UInt8, x)

        # F8E8M0FNU reaches 2^127, where the sum's overflow depends on reduction order
        small = filter(v -> abs(Float32(v)) <= 2.0f0^64, x)
        sumall(x) = TracedRNumber{Float32}(sum(TracedRNumber{Float32}.(x)))
        @test @jit(sumall(Reactant.to_rarray(small))) ≈ sum(Float32.(small))
        @test @jit(maxall(x_ra)) == maximum(Float32.(x))
        @test @jit(minall(x_ra)) == minimum(Float32.(x))
    end
end

@testset "Microfloats: bits above a sub-byte value are cleared" begin
    for (T, mask) in ((Float4_E2M1FN, 0x0f), (Float6_E2M3FN, 0x3f), (Float6_E3M2FN, 0x3f))
        bytes = UInt8[0x01, 0x02, 0x03, 0x04] .| ~mask
        x_ra = Reactant.to_rarray(reinterpret.(T, bytes))
        @test reinterpret(UInt8, Array(x_ra)) == bytes .& mask
    end
end
