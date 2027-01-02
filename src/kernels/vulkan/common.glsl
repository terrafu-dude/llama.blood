// Shared types, buffer references, GGML block decoders, and reductions for Vulkan compute shaders.
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require

layout(buffer_reference, scalar, buffer_reference_align = 1) readonly buffer U8Buf { uint8_t d[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) readonly buffer U16Buf { uint16_t d[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer U32Buf { uint d[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) writeonly buffer U32BufW { uint d[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) readonly buffer F16Buf { float16_t d[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) writeonly buffer F16BufW { float16_t d[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) writeonly buffer U16BufW { uint16_t d[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer F32Buf { float d[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer F32BufRW { float d[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer Vec2Buf { vec2 d[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) writeonly buffer Vec2BufW { vec2 d[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer Vec4Buf { vec4 d[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer Vec4BufRW { vec4 d[]; };

// Quant type IDs matching GGML
#define QT_F16  1
#define QT_Q4_0 2
#define QT_Q4_1 3
#define QT_Q8_0 8
#define QT_Q4_K 12
#define QT_Q6_K 14
#define QT_BF16 30

// Unaligned 2-byte and 4-byte loads from a uint64_t device address.
float load_half_at(uint64_t addr) {
    uint16_t bits = U16Buf(addr).d[0];
    return unpackHalf2x16(uint(bits)).x;
}

uint load_u32_at(uint64_t addr) {
    U16Buf p = U16Buf(addr);
    return uint(p.d[0]) | (uint(p.d[1]) << 16);
}

uint load_u8_at(uint64_t addr) {
    return uint(U8Buf(addr).d[0]);
}

int load_i8_at(uint64_t addr) {
    uint v = uint(U8Buf(addr).d[0]);
    return (v >= 128u) ? int(v) - 256 : int(v);
}

// Decode 8 weights starting at input k + 8 * part of weight row at `row_addr`.
// k is a multiple of 32, part is 0..3.
void decode8_q4_0(uint64_t row_addr, uint k, uint part, out float v[8]) {
    uint64_t b = row_addr + uint64_t(k >> 5) * 18ul;
    uint64_t q = b + 2ul + uint64_t(8u * (part & 1u));
    uint shift = 4u * (part >> 1);
    float d = load_half_at(b);
    uint c0 = (load_u32_at(q) >> shift) & 0x0F0F0F0Fu;
    uint c1 = (load_u32_at(q + 4ul) >> shift) & 0x0F0F0F0Fu;
    v[0] = (float(c0 & 255u) - 8.0) * d;
    v[1] = (float((c0 >> 8) & 255u) - 8.0) * d;
    v[2] = (float((c0 >> 16) & 255u) - 8.0) * d;
    v[3] = (float((c0 >> 24) & 255u) - 8.0) * d;
    v[4] = (float(c1 & 255u) - 8.0) * d;
    v[5] = (float((c1 >> 8) & 255u) - 8.0) * d;
    v[6] = (float((c1 >> 16) & 255u) - 8.0) * d;
    v[7] = (float((c1 >> 24) & 255u) - 8.0) * d;
}

void decode8_q4_1(uint64_t row_addr, uint k, uint part, out float v[8]) {
    uint64_t b = row_addr + uint64_t(k >> 5) * 20ul;
    uint64_t q = b + 4ul + uint64_t(8u * (part & 1u));
    uint shift = 4u * (part >> 1);
    float d = load_half_at(b);
    float m = load_half_at(b + 2ul);
    uint c0 = (load_u32_at(q) >> shift) & 0x0F0F0F0Fu;
    uint c1 = (load_u32_at(q + 4ul) >> shift) & 0x0F0F0F0Fu;
    v[0] = float(c0 & 255u) * d + m;
    v[1] = float((c0 >> 8) & 255u) * d + m;
    v[2] = float((c0 >> 16) & 255u) * d + m;
    v[3] = float((c0 >> 24) & 255u) * d + m;
    v[4] = float(c1 & 255u) * d + m;
    v[5] = float((c1 >> 8) & 255u) * d + m;
    v[6] = float((c1 >> 16) & 255u) * d + m;
    v[7] = float((c1 >> 24) & 255u) * d + m;
}

void decode8_q4_K(uint64_t row_addr, uint k, uint part, out float v[8]) {
    uint64_t b = row_addr + uint64_t(k >> 8) * 144ul;
    uint j = (k & 255u) >> 5;
    uint shift = 4u * (j & 1u);
    U32Buf ub = U32Buf(b);
    vec2 d_dm = unpackHalf2x16(ub.d[0]);
    uint sc0 = ub.d[1];
    uint sc1 = ub.d[2];
    uint sc2 = ub.d[3];
    uint ls, lm;
    if (j < 4u) {
        ls = (sc0 >> (8u * j)) & 63u;
        lm = (sc1 >> (8u * j)) & 63u;
    } else {
        uint jj = j - 4u;
        uint s_j4 = (sc2 >> (8u * jj)) & 255u;
        ls = (s_j4 & 15u) | (((sc0 >> (8u * jj + 6u)) & 3u) << 4);
        lm = (s_j4 >> 4) | (((sc1 >> (8u * jj + 6u)) & 3u) << 4);
    }
    float d = d_dm.x * float(ls);
    float m = d_dm.y * float(lm);
    uint qidx = 4u + 8u * (j >> 1) + 2u * part;
    uint c0 = (ub.d[qidx] >> shift) & 0x0F0F0F0Fu;
    uint c1 = (ub.d[qidx + 1u] >> shift) & 0x0F0F0F0Fu;
    v[0] = float(c0 & 255u) * d - m;
    v[1] = float((c0 >> 8) & 255u) * d - m;
    v[2] = float((c0 >> 16) & 255u) * d - m;
    v[3] = float((c0 >> 24) & 255u) * d - m;
    v[4] = float(c1 & 255u) * d - m;
    v[5] = float((c1 >> 8) & 255u) * d - m;
    v[6] = float((c1 >> 16) & 255u) * d - m;
    v[7] = float((c1 >> 24) & 255u) * d - m;
}

void decode8_q6_K(uint64_t row_addr, uint k, uint part, out float v[8]) {
    uint64_t b = row_addr + uint64_t(k >> 8) * 210ul;
    uint h = (k & 255u) >> 7;
    uint s = (k & 127u) >> 5;
    uint lshift = 4u * (s >> 1);
    uint hshift = 2u * s;
    uint64_t lo = b + uint64_t(64u * h + 32u * (s & 1u) + 8u * part);
    uint64_t hi = b + 128ul + uint64_t(32u * h + 8u * part);
    float d = load_half_at(b + 208ul) * float(load_i8_at(b + 192ul + uint64_t(8u * h + 2u * s + (part >> 1))));
    uint l0 = load_u32_at(lo) >> lshift;
    uint u0 = load_u32_at(hi) >> hshift;
    uint c0 = (l0 & 0x0F0F0F0Fu) | ((u0 & 0x03030303u) << 4);
    uint l1 = load_u32_at(lo + 4ul) >> lshift;
    uint u1 = load_u32_at(hi + 4ul) >> hshift;
    uint c1 = (l1 & 0x0F0F0F0Fu) | ((u1 & 0x03030303u) << 4);
    v[0] = (float(c0 & 255u) - 32.0) * d;
    v[1] = (float((c0 >> 8) & 255u) - 32.0) * d;
    v[2] = (float((c0 >> 16) & 255u) - 32.0) * d;
    v[3] = (float((c0 >> 24) & 255u) - 32.0) * d;
    v[4] = (float(c1 & 255u) - 32.0) * d;
    v[5] = (float((c1 >> 8) & 255u) - 32.0) * d;
    v[6] = (float((c1 >> 16) & 255u) - 32.0) * d;
    v[7] = (float((c1 >> 24) & 255u) - 32.0) * d;
}

void decode8_q8_0(uint64_t row_addr, uint k, uint part, out float v[8]) {
    uint64_t b = row_addr + uint64_t(k >> 5) * 34ul;
    float d = load_half_at(b);
    uint q0 = load_u32_at(b + 2ul + uint64_t(8u * part));
    uint q1 = load_u32_at(b + 6ul + uint64_t(8u * part));
    v[0] = float(bitfieldExtract(int(q0), 0, 8)) * d;
    v[1] = float(bitfieldExtract(int(q0), 8, 8)) * d;
    v[2] = float(bitfieldExtract(int(q0), 16, 8)) * d;
    v[3] = float(bitfieldExtract(int(q0), 24, 8)) * d;
    v[4] = float(bitfieldExtract(int(q1), 0, 8)) * d;
    v[5] = float(bitfieldExtract(int(q1), 8, 8)) * d;
    v[6] = float(bitfieldExtract(int(q1), 16, 8)) * d;
    v[7] = float(bitfieldExtract(int(q1), 24, 8)) * d;
}

void decode8_f16(uint64_t row_addr, uint k, uint part, out float v[8]) {
    uint64_t p = row_addr + 2ul * uint64_t(k + 8u * part);
    for (uint i = 0u; i < 8u; i++) {
        v[i] = load_half_at(p + 2ul * uint64_t(i));
    }
}

void decode8_bf16(uint64_t row_addr, uint k, uint part, out float v[8]) {
    uint64_t p = row_addr + 2ul * uint64_t(k + 8u * part);
    U16Buf b = U16Buf(p);
    for (uint i = 0u; i < 8u; i++) {
        v[i] = uintBitsToFloat(uint(b.d[i]) << 16);
    }
}

#ifdef QTYPE
void decode8_q(uint64_t row_addr, uint k, uint part, out float v[8]) {
#if QTYPE == QT_Q4_0
    decode8_q4_0(row_addr, k, part, v);
#elif QTYPE == QT_Q4_1
    decode8_q4_1(row_addr, k, part, v);
#elif QTYPE == QT_Q4_K
    decode8_q4_K(row_addr, k, part, v);
#elif QTYPE == QT_Q6_K
    decode8_q6_K(row_addr, k, part, v);
#elif QTYPE == QT_Q8_0
    decode8_q8_0(row_addr, k, part, v);
#elif QTYPE == QT_F16
    decode8_f16(row_addr, k, part, v);
#elif QTYPE == QT_BF16
    decode8_bf16(row_addr, k, part, v);
#endif
}
#endif

// Cody-Waite cos/sin matching NumPy 2.3 and Metal/CUDA ops.cu for |x| <= 71476.
vec2 np_cos_sin(float x) {
    float q = roundEven(x * uintBitsToFloat(0x3f22f983u));
    // q is integral. Go through int for the middle FMA so RADV cannot fold the
    // three Cody-Waite steps into one FMA with rounded summed constants.
    int iq = int(q);
    float r = fma(q, uintBitsToFloat(0xbfc90fd8u), x);
    r = fma(float(iq), uintBitsToFloat(0xb4a8885au), r);
    r = fma(q, uintBitsToFloat(0xa7c234c4u), r);
    float r2 = r * r;
    float cp = fma(uintBitsToFloat(0x37cc730bu), r2, uintBitsToFloat(0xbab6036eu));
    cp = fma(cp, r2, uintBitsToFloat(0x3d2aaa9eu));
    cp = fma(cp, r2, -0.5);
    cp = fma(cp, r2, 1.0);
    float sp = fma(uintBitsToFloat(0x363e9ddeu), r2, uintBitsToFloat(0xb95035ddu));
    sp = fma(sp, r2, uintBitsToFloat(0x3c0888cdu));
    sp = fma(sp, r2, uintBitsToFloat(0xbe2aaaabu));
    sp = sp * r2;
    sp = fma(sp, r, r);
    int ic = iq + 1;
    float s = ((iq & 1) == 0) ? sp : cp;
    float c = ((ic & 1) == 0) ? sp : cp;
    if ((iq & 2) == 2) s = -s;
    if ((ic & 2) == 2) c = -c;
    return vec2(c, s);
}

vec2 rot_pair(float a, float b, float f, uint pos) {
    vec2 cs = np_cos_sin(float(pos) * f);
    precise float p0 = a * cs.x;
    precise float p1 = b * cs.y;
    precise float p2 = a * cs.y;
    precise float p3 = b * cs.x;
    precise float k0 = p0 - p1;
    precise float k1 = p2 + p3;
    return vec2(k0, k1);
}

// Round a float to IEEE binary16 (nearest even) and return its 16 bits. RADV fuses a
// float16_t() conversion with the subtraction before it into one mixed-precision rounding.
uint f32_to_f16_rne(float f) {
    uint x = floatBitsToUint(f);
    uint sign = (x >> 16) & 0x8000u;
    uint abs = x & 0x7fffffffu;
    if (abs > 0x7f800000u) return sign | 0x7e00u;
    int exp = int((abs >> 23) & 0xffu) - 127;
    if (exp > 15) return sign | 0x7c00u;
    uint mant = abs & 0x007fffffu;
    if (exp >= -14) {
        uint m = mant >> 13;
        uint rem = mant & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (m & 1u) != 0u)) m++;
        uint h_exp = uint(exp + 15);
        if (m == 0x400u) { m = 0u; h_exp++; }
        if (h_exp >= 31u) return sign | 0x7c00u;
        return sign | (h_exp << 10) | m;
    }
    if (exp < -25) return sign;
    uint sig = (1u << 23) | mant;
    uint shift = uint(-exp - 1);
    uint m = sig >> shift;
    uint rem = sig & ((1u << shift) - 1u);
    uint halfway = 1u << (shift - 1u);
    if (rem > halfway || (rem == halfway && (m & 1u) != 0u)) m++;
    return sign | m;
}
