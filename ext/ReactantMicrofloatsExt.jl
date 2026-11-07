module ReactantMicrofloatsExt

using Microfloats:
    Float8_E5M2,
    Float8_E4M3,
    Float8_E3M4,
    Float8_E4M3FN,
    Float8_E8M0FNU,
    Float6_E2M3FN,
    Float6_E3M2FN,
    Float4_E2M1FN,
    raw_bits
using Reactant: Reactant

# Microfloats' types share the bit layout of the StableHLO types: one byte each, value in
# the low bits. On Julia 1.14 FP6 and FP4 declare their real width, but still take a byte.
# Float8_E5M3FNU has no XLA counterpart.
for (T, R) in (
    (Float8_E5M2, Reactant.F8E5M2),
    (Float8_E4M3, Reactant.F8E4M3),
    (Float8_E3M4, Reactant.F8E3M4),
    (Float8_E4M3FN, Reactant.F8E4M3FN),
    (Float8_E8M0FNU, Reactant.F8E8M0FNU),
    (Float6_E2M3FN, Reactant.F6E2M3FN),
    (Float6_E3M2FN, Reactant.F6E3M2FN),
    (Float4_E2M1FN, Reactant.F4E2M1FN),
)
    @eval Reactant.reactant_primitive(::Type{$T}) = $R
end

# The bits above a sub-byte value are not part of it and need not be zero, and on Julia 1.14
# `reinterpret` refuses to widen the value to a byte. `raw_bits` gives the value bits with
# the rest cleared, as PJRT needs before it packs two values into a byte.
for (T, R) in (
    (Float6_E2M3FN, Reactant.F6E2M3FN),
    (Float6_E3M2FN, Reactant.F6E3M2FN),
    (Float4_E2M1FN, Reactant.F4E2M1FN),
)
    @eval Reactant.to_reactant_primitive(x::$T) = reinterpret($R, raw_bits(x))
end

end
