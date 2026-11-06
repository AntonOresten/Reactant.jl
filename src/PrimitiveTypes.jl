# The types listed in this file are the ones present in StableHLO specification.

# These only exist for the purpose of lowering. Since `ReactantPrimitive` is a fixed set of
# types, users can use these to convert their types to the primitive types supported by
# Reactant.
#
# The 6- and 4-bit types take one byte each, value in the low bits: the host layout PJRT
# packs from and unpacks to.
for T in (
    :F8E5M2,
    :F8E4M3FN,
    :F8E4M3B11FNUZ,
    :F8E5M2FNUZ,
    :F8E4M3FNUZ,
    :F8E4M3,
    :F8E3M4,
    :F8E8M0FNU,
    :F6E2M3FN,
    :F6E3M2FN,
    :F4E2M1FN,
)
    @eval begin
        primitive type $(T) <: AbstractFloat 8 end

        Base.promote_rule(::Type{$(T)}, ::Type{Float16}) = Float16
        Base.promote_rule(::Type{Float16}, ::Type{$(T)}) = Float16

        Base.promote_rule(::Type{$(T)}, ::Type{Float32}) = Float32
        Base.promote_rule(::Type{Float32}, ::Type{$(T)}) = Float32

        Base.promote_rule(::Type{$(T)}, ::Type{Float64}) = Float64
        Base.promote_rule(::Type{Float64}, ::Type{$(T)}) = Float64

        Base.promote_rule(::Type{$(T)}, ::Type{<:Integer}) = $(T)
        Base.promote_rule(::Type{$(T)}, ::Type{BigInt}) = BigFloat
        Base.promote_rule(::Type{<:Integer}, ::Type{$(T)}) = $(T)
        Base.promote_rule(::Type{BigInt}, ::Type{$(T)}) = BigFloat

        Base.promote_rule(::Type{Bool}, ::Type{$(T)}) = $(T)
        Base.promote_rule(::Type{$(T)}, ::Type{Bool}) = $(T)

        Base.promote_rule(::Type{$(T)}, ::Type{BFloat16}) = BFloat16
        Base.promote_rule(::Type{BFloat16}, ::Type{$(T)}) = BFloat16
    end
end

primitive type TF32 <: AbstractFloat 32 end # currently only used to set precision

const ReactantFloat8 = Union{
    F8E5M2,F8E4M3FN,F8E4M3B11FNUZ,F8E5M2FNUZ,F8E4M3FNUZ,F8E4M3,F8E3M4,F8E8M0FNU
}

# Floats narrower than 16 bits, with no arithmetic of their own on the host
const ReactantNarrowFloat = Union{
    Base.uniontypes(ReactantFloat8)...,F6E2M3FN,F6E3M2FN,F4E2M1FN
}

function Base.convert(::Type{T}, x::inT) where {T<:ReactantNarrowFloat,inT<:Number}
    @assert MLIR.IR.has_context() "currently only supported inside compiled functions"
    return promote_to(TracedRNumber{T}, x)
end
function Base.convert(::Type{inT}, x::T) where {T<:ReactantNarrowFloat,inT<:Number}
    @assert MLIR.IR.has_context() "currently only supported inside compiled functions"
    return promote_to(TracedRNumber{inT}, x)
end
function Base.convert(
    ::Type{inT}, x::T
) where {T<:ReactantNarrowFloat,inT<:ReactantNarrowFloat}
    @assert MLIR.IR.has_context() "currently only supported inside compiled functions"
    return promote_to(TracedRNumber{inT}, x)
end
Base.convert(::Type{T}, x::T) where {T<:ReactantNarrowFloat} = x

# `typemax` and `typemin` of a narrow type, as Float64: infinite where the type has
# infinities, else its finite extremes. F8E8M0FNU is unsigned and has no zero.
narrow_typemax(::Type{<:Union{F8E5M2,F8E4M3,F8E3M4}}) = Inf
narrow_typemax(::Type{F8E4M3FN}) = 448.0
narrow_typemax(::Type{F8E4M3B11FNUZ}) = 30.0
narrow_typemax(::Type{F8E5M2FNUZ}) = 57344.0
narrow_typemax(::Type{F8E4M3FNUZ}) = 240.0
narrow_typemax(::Type{F8E8M0FNU}) = 2.0^127
narrow_typemax(::Type{F6E2M3FN}) = 7.5
narrow_typemax(::Type{F6E3M2FN}) = 28.0
narrow_typemax(::Type{F4E2M1FN}) = 6.0

narrow_typemin(::Type{T}) where {T<:ReactantNarrowFloat} = -narrow_typemax(T)
narrow_typemin(::Type{F8E8M0FNU}) = 2.0^-127

# TODO(#2254): Quantized types

const ReactantFloat = Union{
    Float16,BFloat16,Float32,Float64,Base.uniontypes(ReactantNarrowFloat)...
}

const ReactantComplexFloat = Union{Complex{Float32},Complex{Float64}}

const ReactantSInt = Union{Int8,Int16,Int32,Int64}

const ReactantUInt = Union{UInt8,UInt16,UInt32,UInt64}

const ReactantInt = Union{Base.uniontypes(ReactantSInt)...,Base.uniontypes(ReactantUInt)...}

const ReactantComplexInt = Union{[Complex{T} for T in Base.uniontypes(ReactantInt)]...}

const ReactantFloatInt = Union{
    Base.uniontypes(ReactantInt)...,Base.uniontypes(ReactantFloat)...
}

const ReactantPrimitive = Union{
    Bool,
    Base.uniontypes(ReactantFloatInt)...,
    Base.uniontypes(ReactantComplexInt)...,
    Base.uniontypes(ReactantComplexFloat)...,
}

@inline to_reactant_primitive(v::T) where {T} = reinterpret(reactant_primitive(T), v)
@inline reactant_primitive(::Type{T}) where {T} = nothing

for T in Base.uniontypes(ReactantPrimitive)
    @eval @inline to_reactant_primitive(val::$(T)) = val
    @eval @inline reactant_primitive(::Type{$(T)}) = $(T)
end
