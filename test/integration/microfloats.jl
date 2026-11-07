using Reactant, Microfloats, Test, Random
using Microfloats: raw_bits, from_raw_bits
using Reactant: Ops, TracedRNumber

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
    xs = [from_raw_bits(T, UInt8(i)) for i in 0:(2^Microfloats.bitwidth(T) - 1)]
    return filter(x -> isfinite(Float32(x)), xs)
end

@testset "Microfloats: $T" for T in MICROFLOATS
    R = Reactant.reactant_primitive(T)
    x = finite_encodings(T)
    x_ra = Reactant.to_rarray(x)

    @test eltype(x_ra) == R
    @test reinterpret(UInt8, Array(x_ra)) == raw_bits.(x)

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
            raw_bits.(x)

        # F8E8M0FNU reaches 2^127, where the sum's overflow depends on reduction order
        small = filter(v -> abs(Float32(v)) <= 2.0f0^64, x)
        sumall(x) = TracedRNumber{Float32}(sum(TracedRNumber{Float32}.(x)))
        @test @jit(sumall(Reactant.to_rarray(small))) ≈ sum(Float32.(small))
        @test @jit(maxall(x_ra)) == maximum(Float32.(x))
        @test @jit(minall(x_ra)) == minimum(Float32.(x))
    end
end

# Only a type stored in a whole byte has bits above its value: on Julia 1.14 FP6 and FP4
# declare their real width.
stores_unused_bits(T) = !isdefined(Core, :bitsizeof) || Core.bitsizeof(T) == 8

@testset "Microfloats: bits above a sub-byte value are cleared" begin
    for (T, mask) in ((Float4_E2M1FN, 0x0f), (Float6_E2M3FN, 0x3f), (Float6_E3M2FN, 0x3f))
        stores_unused_bits(T) || continue
        bytes = UInt8[0x01, 0x02, 0x03, 0x04] .| ~mask
        x_ra = Reactant.to_rarray(reinterpret.(T, bytes))
        @test reinterpret(UInt8, Array(x_ra)) == bytes .& mask
    end
end

@testset "Microfloats arrays inside a struct" begin
    x = Float4_E2M1FN.(Float32[0.5, -1, 6])
    s = Float8_E8M0FNU.(Float32[2])
    x_ra = Reactant.to_rarray((; x, s))
    @test x_ra.x isa ConcreteRArray{Reactant.F4E2M1FN,1}
    @test x_ra.s isa ConcreteRArray{Reactant.F8E8M0FNU,1}
    @test reinterpret(UInt8, Array(x_ra.x)) == raw_bits.(x)
end

@testset "scaled_dot" begin
    rng = Random.MersenneTwister(0)

    # scales repeated over blocks along `dims`, times the elements, in Float32
    function dequantize(x, scale)
        return Float32.(x) .* repeat(Float32.(scale); inner=size(x) .÷ size(scale))
    end

    function random_scales(S, dims...)
        if S === Float8_E8M0FNU
            return Float8_E8M0FNU.(2.0f0 .^ rand(rng, -3:3, dims...))
        else
            return S.(rand(rng, Float32, dims...) .+ 0.5f0)
        end
    end

    matmul(a, b, sa, sb) = Ops.scaled_dot(a, b, sa, sb; contracting_dimensions=([1], [1]))

    @testset "$name" for (name, T, S, block) in (
        ("MXFP8 E4M3", Float8_E4M3FN, Float8_E8M0FNU, 32),
        ("MXFP8 E5M2", Float8_E5M2, Float8_E8M0FNU, 32),
        ("MXFP4", Float4_E2M1FN, Float8_E8M0FNU, 32),
        ("NVFP4", Float4_E2M1FN, Float8_E4M3FN, 16),
    )
        K, M, N = 128, 8, 4
        a = T.(randn(rng, Float32, K, M))
        b = T.(randn(rng, Float32, K, N))
        sa = random_scales(S, K ÷ block, M)
        sb = random_scales(S, K ÷ block, N)
        args = Reactant.to_rarray.((a, b, sa, sb))

        @test Array(@jit(matmul(args...))) ≈
            transpose(dequantize(a, sa)) * dequantize(b, sb)

        hlo = repr(@code_hlo(matmul(args...)))
        @test occursin("stablehlo.composite \"xla.scaled_dot\"", hlo)
        @test occursin("dimension_numbers = [[[0], [0]], [[], []]]", hlo)
    end

    @testset "batched" begin
        K, M, N, B = 64, 4, 3, 2
        a = Float8_E4M3FN.(randn(rng, Float32, K, M, B))
        b = Float8_E4M3FN.(randn(rng, Float32, B, K, N))
        sa = random_scales(Float8_E8M0FNU, K ÷ 32, M, B)
        sb = random_scales(Float8_E8M0FNU, B, K ÷ 32, N)
        batched(a, b, sa, sb) = Ops.scaled_dot(
            a,
            b,
            sa,
            sb;
            contracting_dimensions=([1], [2]),
            batching_dimensions=([3], [1]),
        )
        da, db = dequantize(a, sa), dequantize(b, sb)
        expected = stack((transpose(da[:, :, i]) * db[i, :, :] for i in 1:B); dims=1)
        @test Array(@jit(batched(Reactant.to_rarray.((a, b, sa, sb))...))) ≈ expected
    end

    @testset "result type" begin
        a = Float8_E4M3FN.(randn(rng, Float32, 32, 2))
        s = random_scales(Float8_E8M0FNU, 1, 2)
        square(a, s) = Ops.scaled_dot(
            a, a, s, s; contracting_dimensions=([1], [1]), result_type=Reactant.BFloat16
        )
        res = @jit(square(Reactant.to_rarray(a), Reactant.to_rarray(s)))
        @test eltype(res) == Reactant.BFloat16
        @test Float32.(Array(res)) ≈ transpose(dequantize(a, s)) * dequantize(a, s) rtol =
            1e-2
    end

    # XLA's GPU compiler gets other formats wrong, so they run the decomposition everywhere
    @testset "other formats: $(nameof(T)) with $(nameof(S)) per $block" for (T, S, block) in
                                                                            (
        (Float8_E4M3FN, Float8_E4M3FN, 16),
        (Float4_E2M1FN, Float8_E8M0FNU, 16),
        (Float4_E2M1FN, Float8_E4M3FN, 32),
    )
        a = T.(randn(rng, Float32, 64, 4))
        b = T.(randn(rng, Float32, 64, 3))
        sa = random_scales(S, 64 ÷ block, 4)
        sb = random_scales(S, 64 ÷ block, 3)
        args = Reactant.to_rarray.((a, b, sa, sb))
        @test Array(@jit(matmul(args...))) ≈
            transpose(dequantize(a, sa)) * dequantize(b, sb)
        @test !occursin("xla.scaled_dot", repr(@code_hlo(matmul(args...))))
    end

    # XLA's GPU compiler gets NVFP4 wrong unless the batching dimension comes first
    @testset "batching dimension last" begin
        K, M, N, B = 64, 4, 3, 2
        a = Float4_E2M1FN.(randn(rng, Float32, K, M, B))
        b = Float4_E2M1FN.(randn(rng, Float32, K, N, B))
        sa = random_scales(Float8_E4M3FN, K ÷ 16, M, B)
        sb = random_scales(Float8_E4M3FN, K ÷ 16, N, B)
        batched(a, b, sa, sb) = Ops.scaled_dot(
            a,
            b,
            sa,
            sb;
            contracting_dimensions=([1], [1]),
            batching_dimensions=([3], [3]),
        )
        args = Reactant.to_rarray.((a, b, sa, sb))
        da, db = dequantize(a, sa), dequantize(b, sb)
        expected = stack((transpose(da[:, :, i]) * db[:, :, i] for i in 1:B); dims=1)
        @test Array(@jit(batched(args...))) ≈ expected
        hlo = repr(@code_hlo(batched(args...)))
        @test occursin("dimension_numbers = [[[1], [1]], [[0], [0]]]", hlo)
    end

    # XLA's GPU compiler aborts on an operand without a free dimension
    @testset "vector operands" begin
        a = Float8_E4M3FN.(randn(rng, Float32, 64, 4))
        v = Float8_E4M3FN.(randn(rng, Float32, 64))
        sa = random_scales(Float8_E8M0FNU, 2, 4)
        sv = random_scales(Float8_E8M0FNU, 2)
        args = Reactant.to_rarray.((a, v, sa, sv))
        res = @jit(matmul(args...))
        @test size(res) == (4,)
        @test Array(res) ≈ transpose(dequantize(a, sa)) * dequantize(v, sv)
        vv(v, sv) = Ops.scaled_dot(v, v, sv, sv; contracting_dimensions=([1], [1]))
        res = @jit(vv(args[2], args[4]))
        @test size(res) == ()
        @test only(Array(res)) ≈ dequantize(v, sv)' * dequantize(v, sv)
    end

    @testset "argument checks" begin
        a = Reactant.to_rarray(Float8_E4M3FN.(randn(rng, Float32, 64, 4)))
        s2 = Reactant.to_rarray(random_scales(Float8_E8M0FNU, 2, 4))
        s3 = Reactant.to_rarray(random_scales(Float8_E8M0FNU, 3, 4))
        s2x5 = Reactant.to_rarray(random_scales(Float8_E8M0FNU, 2, 5))
        @test_throws DimensionMismatch @jit(matmul(a, a, s3, s3))
        @test_throws DimensionMismatch @jit(matmul(a, a, s2x5, s2x5))
        two_contracting(a, s) =
            Ops.scaled_dot(a, a, s, s; contracting_dimensions=([1, 2], [1, 2]))
        @test_throws ArgumentError @jit(two_contracting(a, s2))
    end
end
