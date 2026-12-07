constant bool FC_flash_attn_ext_vec_has_mask  [[function_constant(FC_FLASH_ATTN_EXT_VEC + 0)]];
constant bool FC_flash_attn_ext_vec_has_sinks [[function_constant(FC_FLASH_ATTN_EXT_VEC + 1)]];
constant bool FC_flash_attn_ext_vec_has_bias  [[function_constant(FC_FLASH_ATTN_EXT_VEC + 2)]];
constant bool FC_flash_attn_ext_vec_has_scap  [[function_constant(FC_FLASH_ATTN_EXT_VEC + 3)]];
constant bool FC_flash_attn_ext_vec_has_kvpad [[function_constant(FC_FLASH_ATTN_EXT_VEC + 4)]];

//constant float FC_flash_attn_ext_vec_scale         [[function_constant(FC_FLASH_ATTN_EXT_VEC + 10)]];
//constant float FC_flash_attn_ext_vec_max_bias      [[function_constant(FC_FLASH_ATTN_EXT_VEC + 11)]];
//constant float FC_flash_attn_ext_vec_logit_softcap [[function_constant(FC_FLASH_ATTN_EXT_VEC + 12)]];

constant int32_t FC_flash_attn_ext_vec_ns10 [[function_constant(FC_FLASH_ATTN_EXT_VEC + 20)]];
constant int32_t FC_flash_attn_ext_vec_ns20 [[function_constant(FC_FLASH_ATTN_EXT_VEC + 21)]];
constant int32_t FC_flash_attn_ext_vec_nsg  [[function_constant(FC_FLASH_ATTN_EXT_VEC + 22)]];
constant int32_t FC_flash_attn_ext_vec_nwg  [[function_constant(FC_FLASH_ATTN_EXT_VEC + 23)]];
constant bool    FC_flash_attn_ext_vec_has_sparse [[function_constant(FC_FLASH_ATTN_EXT_VEC + 5)]];
constant bool    FC_flash_attn_ext_vec_has_rows   [[function_constant(FC_FLASH_ATTN_EXT_VEC + 6)]];

template<typename T, typename block_q, void (*deq_t4)(device const block_q *, short, thread T &)>
struct fa_vec_dequant {
    static inline void apply(device const block_q * x, short il, thread T & reg, threadgroup const half * lut) {
        (void) lut;
        deq_t4(x, il, reg);
    }
};

template<void (*deq_t4)(device const block_f8_e4m3 *, short, thread half4 &)>
struct fa_vec_dequant<half4, block_f8_e4m3, deq_t4> {
    static inline void apply(device const block_f8_e4m3 * x, short il, thread half4 & reg, threadgroup const half * lut) {
        device const uint8_t * q = x->qs + 4*il;
        reg = half4(lut[q[0]], lut[q[1]], lut[q[2]], lut[q[3]]);
    }
};

template<
    typename q_t,   // query types in shared memory
    typename k_t,   // key types in shared memory
    typename v_t,   // value types in shared memory
    typename qk_t,  // Q*K types
    typename s_t,   // soft-max types
    typename o_t,   // attention accumulation types
    typename kd4_t, // key type in device memory
    short nl_k,
    void (*deq_k_t4)(device const kd4_t *, short, thread typename value_type_4<k_t>::type &),
    typename vd4_t, // value type in device memory
    short nl_v,
    void (*deq_v_t4)(device const vd4_t *, short, thread typename value_type_4<v_t>::type &),
    short DK,       // K head size
    short DV,       // V head size
    short NE = 4,   // head elements per thread
    short Q  = OP_FLASH_ATTN_EXT_VEC_NQPSG,  // queries per threadgroup
    short C  = OP_FLASH_ATTN_EXT_VEC_NCPSG>  // cache items per threadgroup

kernel void kernel_flash_attn_ext_vec(
        constant ggml_metal_kargs_flash_attn_ext_vec & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const char * sinks,
        device const char * pad,
        device       char * dst,
        device const char * idx,
        threadgroup  half * shmem_f16 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    using q4_t = typename value_type_4<q_t>::type;
    using k4_t = typename value_type_4<k_t>::type;
    using v4_t = typename value_type_4<v_t>::type;
    using s4_t = typename value_type_4<s_t>::type;
    using o4_t = typename value_type_4<o_t>::type;

    static_assert(DK % 32 == 0, "DK must be divisible by 32");
    static_assert(DV % 32 == 0, "DV must be divisible by 32");

#define NWG  (FC_flash_attn_ext_vec_nwg)
#define NSG  (FC_flash_attn_ext_vec_nsg)

#define NS10 (FC_flash_attn_ext_vec_ns10)
#define NS20 (FC_flash_attn_ext_vec_ns20)

    const short iwg = tgpig[2]%NWG;

    const ushort iq3 = tgpig[2]/NWG;
    const ushort iq2 = tgpig[1];
    const ushort iq1 = tgpig[0];

    constexpr short DK4 = DK/4;
    constexpr short DV4 = DV/4;

    constexpr short PK  = PAD2(DK, 128);
    constexpr short PK4 = PK/4;

    constexpr short PV  = PAD2(DV, 128);
    constexpr short PV4 = PV/4;

    constexpr short NW  = N_SIMDWIDTH;
    constexpr short NL  = NW/NE; // note: this can be adjusted to support different head sizes and simdgroup work loads
    constexpr short SH  = 4*Q*C; // shared memory per simdgroup

    const int SMEM_Q = Q*NSG*PK;
    const int SMEM_S = NSG*SH;
    const int SMEM_O = 2*NSG*Q*PV;
    const int SMEM   = SMEM_Q + SMEM_S + SMEM_O;

    static_assert(DK4 % NL == 0, "DK4 must be divisible by NL");
    static_assert(DV4 % NL == 0, "DV4 must be divisible by NL");

    threadgroup q4_t  * sq4 = (threadgroup q4_t  *) shmem_f16; // holds the query data
    threadgroup s_t   * ss  = (threadgroup s_t   *) (shmem_f16 + SMEM_Q + sgitg*SH); // scratch buffer for attention
    threadgroup s4_t  * ss4 = (threadgroup s4_t  *) (shmem_f16 + SMEM_Q + sgitg*SH); // same as above but in s4_t
    threadgroup half  * sm  = (threadgroup half  *) (shmem_f16 + SMEM_Q + sgitg*SH + 2*Q*C); // scratch buffer for mask
    threadgroup o4_t  * so4 = (threadgroup o4_t  *) (shmem_f16 + SMEM_Q + SMEM_S + 2*sgitg*Q*PV); // scratch buffer for the results

    // sparse indices for the current block
    // note: with kv_rows, the buffer holds the row list of the current slice instead
    threadgroup int * spidx = (FC_flash_attn_ext_vec_has_sparse || FC_flash_attn_ext_vec_has_rows)
        ? (threadgroup int *) (shmem_f16 + SMEM) + sgitg*C
        : nullptr;

    constexpr bool use_f8_lut =
        (is_same<kd4_t, block_f8_e4m3>::value && is_same<k_t, half>::value) ||
        (is_same<vd4_t, block_f8_e4m3>::value && is_same<v_t, half>::value);

    const int SMEM_SPIDX = (FC_flash_attn_ext_vec_has_sparse || FC_flash_attn_ext_vec_has_rows) ? 2*NSG*C : 0;
    threadgroup half * f8_lut = use_f8_lut ? (shmem_f16 + SMEM + SMEM_SPIDX) : nullptr;

    // store the result for all queries in shared memory (the O matrix from the paper)
    so4 += tiisg;

    {
        q += iq1*Q*args.nb01 + iq2*args.nb02 + iq3*args.nb03;

        const short ikv2 = iq2/(args.ne02/args.ne_12_2);
        const short ikv3 = iq3/(args.ne03/args.ne_12_3);

        k += ikv2*args.nb12 + ikv3*args.nb13;
        v += ikv2*args.nb22 + ikv3*args.nb23;
    }

    // load Q query rows to shared memory
    {
        for (short qq = 0; qq < Q; ++qq) {
            const int iq1_q = iq1*Q + qq;
            device const float4 * q4 = (device const float4 *) ((device const char *) q + qq*args.nb01);
            if (iq1_q < args.ne01) {
                for (short i = tiisg; i < PK4; i += NW) {
                    if (i < DK4) {
                        sq4[qq*PK4 + i] = (q4_t) q4[i];
                    } else {
                        sq4[qq*PK4 + i] = (q4_t) ((float4) 0.0f);
                    }
                }
            } else {
                for (short i = tiisg; i < PK4; i += NW) {
                    sq4[qq*PK4 + i] = (q4_t) ((float4) 0.0f);
                }
            }
        }
    }

    // zero out so
    if ((DV4/NL % NW == 0) || tiisg < NL) {
        for (short qq = 0; qq < Q; ++qq) {
            for (short i = 0; i < DV4/NL; ++i) {
                so4[qq*DV4 + i*NL] = (o4_t) 0.0f;
            }
        }
    }

    // zero out shared memory SH
    for (short i = tiisg; i < SH/4; i += NW) {
        ss4[i] = (s4_t) 0.0f;
    }

    if (use_f8_lut) {
        for (short i = sgitg*NW + tiisg; i < 256; i += NSG*NW) {
            f8_lut[i] = f8_e4m3_to_fp16((uint8_t) i);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        float S[Q];
        float M[Q];
        FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
            S[qq] = 0.0f;
            M[qq] = -FLT_MAX/2;
        }

        // thread indices inside the simdgroup
        const short tx = tiisg%NL;
        const short ty = tiisg/NL;

        // pointer to the mask
        device const half * pm_base = (device const half *) (mask + iq1*Q*args.nb31 + (iq2%args.ne32)*args.nb32 + (iq3%args.ne33)*args.nb33);

        // sparse indices: the list of finite mask entries per query row
        // the sparse path requires Q == 1 (enforced by the host)
        device const int * pidx = nullptr;
        if (FC_flash_attn_ext_vec_has_sparse) {
            pidx = (device const int *) idx +
                ((int64_t)(iq3%args.ne33)*args.ne32 + (iq2%args.ne32))*args.ne31*args.n_kv_max_padded + (iq1%args.ne31)*args.n_kv_max_padded;
        }

        // K/V row list of the current slice (ggml_flash_attn_ext_rows)
        // with kv_rows, the loop below runs over the mask columns (args.ne11) and the K/V cache rows
        // are read indirectly through the list. negative entries are padding, their mask is -INF
        device const int * rows_list = FC_flash_attn_ext_vec_has_rows ?
            (device const int *) idx + (int64_t)(iq3%args.ne33)*args.ne11 : nullptr;

        float slope = 1.0f;

        // ALiBi
        if (FC_flash_attn_ext_vec_has_bias) {
            const short h = iq2;

            const float base = h < args.n_head_log2 ? args.m0 : args.m1;
            const short exph = h < args.n_head_log2 ? h + 1 : 2*(h - args.n_head_log2) + 1;

            slope = pow(base, exph);
        }

        // loop over the KV cache
        // each simdgroup handles blocks of Q rows and C columns
        for (int ic0 = iwg*NSG + sgitg; ; ic0 += NWG*NSG) {
            int ic = ic0*C;
            if (ic >= args.ne11) {
                break;
            }

            device const half * pm[Q];
            FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                // padded query rows clamp to row 0 of the mask to avoid OOB; their scores
                // are forced to -inf below, so the values never affect the result.
                pm[qq] = pm_base + ((iq1*Q + qq) < args.ne01 ? qq*(args.nb31/sizeof(half)) : -iq1*Q*(args.nb31/sizeof(half)));
            }

            // the last partial chunk uses the pad buffer as source
            const bool use_pad = FC_flash_attn_ext_vec_has_kvpad && ic + C > args.ne11;

            if (use_pad) {
                k    = pad;
                v    = k + args.nb11*C*args.ne_12_2*args.ne_12_3;
                mask = v + args.nb21*C*args.ne_12_2*args.ne_12_3;

                const short ikv2 = iq2/(args.ne02/args.ne_12_2);
                const short ikv3 = iq3/(args.ne03/args.ne_12_3);

                k += (ikv2 + ikv3*args.ne_12_2)*args.nb11*C;
                v += (ikv2 + ikv3*args.ne_12_2)*args.nb21*C;

                if (!FC_flash_attn_ext_vec_has_mask) {
                    FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                        if (ic + tiisg >= args.ne11) {
                            sm[qq*C + tiisg] = -MAXHALF;
                        }
                    }
                } else {
                    FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                        pm[qq] = (device const half *) (mask) +
                            (iq1*Q + qq)*C +
                            (iq2%args.ne32)*(C*args.ne31) +
                            (iq3%args.ne33)*(C*args.ne31*args.ne32);
                    }
                }

                ic = 0;
            }

            // load the KV row indices for the current block into shared memory
            // note: with kv_rows the pad buffer holds the gathered rows in column order, so no list is needed
            if (FC_flash_attn_ext_vec_has_sparse || (FC_flash_attn_ext_vec_has_rows && !use_pad)) {
                FOR_UNROLL (short ii = 0; ii < C/NW; ++ii) {
                    const short i = ii*NW + tiisg;

                    spidx[i] = FC_flash_attn_ext_vec_has_rows ? rows_list[ic + i] : pidx[ic + i];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (FC_flash_attn_ext_vec_has_mask) {
                if (FC_flash_attn_ext_vec_has_sparse) {
                    FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                        const int i11 = spidx[tiisg];
                        if ((iq1*Q + qq) < args.ne01 && i11 >= 0) {
                            sm[qq*C + tiisg] = pm[qq][i11];
                        } else {
                            sm[qq*C + tiisg] = -MAXHALF;
                        }
                    }
                } else if (FC_flash_attn_ext_vec_has_rows) {
                    // the mask is compact: column ic maps to cache row spidx[tiisg]
                    FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                        if ((iq1*Q + qq) < args.ne01) {
                            sm[qq*C + tiisg] = pm[qq][ic + tiisg];
                        } else {
                            sm[qq*C + tiisg] = -MAXHALF;
                        }
                    }
                } else {
                    FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                        if ((iq1*Q + qq) < args.ne01) {
                            sm[qq*C + tiisg] = pm[qq][ic + tiisg];
                        } else {
                            sm[qq*C + tiisg] = -MAXHALF;
                        }
                    }
                }
            } else {
                FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                    if ((iq1*Q + qq) >= args.ne01) {
                        sm[qq*C + tiisg] = -MAXHALF;
                    }
                }
            }

            // skip -INF mask
            {
                bool any_finite = false;
                FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                    if (simd_max(sm[qq*C + tiisg]) > -MAXHALF) {
                        any_finite = true;
                    }
                }
                if (!any_finite) {
                    continue;
                }
            }

            // Q*K^T
            {
                device      const k4_t * pk4 = nullptr;

                if (!FC_flash_attn_ext_vec_has_sparse && !FC_flash_attn_ext_vec_has_rows) {
                    pk4 = (device const k4_t *) (k + ic*args.nb11);

                    pk4 += ty*NS10/4 + tx;
                }

                qk_t mqk[Q][C/NE];
                FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                    FOR_UNROLL (short cc = 0; cc < C/NE; ++cc) {
                        mqk[qq][cc] = 0.0f;
                    }
                }

                // each simdgroup processes Q queries and NE (NW/NL) cache elements
                FOR_UNROLL (short cc = 0; cc < C/NE; ++cc) {
                    if (FC_flash_attn_ext_vec_has_sparse || FC_flash_attn_ext_vec_has_rows) {
                        // the KV rows are gathered from the index list; -1 entries are padding
                        const int i11 = (FC_flash_attn_ext_vec_has_rows && use_pad) ? (ic + NE*cc + ty) : spidx[NE*cc + ty];
                        if (i11 >= 0) {
                            if (is_same<kd4_t, k4_t>::value) {
                                device const k4_t * pk4s = (device const k4_t *) (k + i11*args.nb11) + tx;
                                FOR_UNROLL (short ii = 0; ii < DK4/NL; ++ii) {
                                    const k4_t k_elem = pk4s[ii*NL];
                                    FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                                        mqk[qq][cc] += dot((float4) k_elem, (float4) sq4[qq*PK4 + ii*NL + tx]);
                                    }
                                }
                            } else {
                                device const kd4_t * pk = (device const kd4_t *) (k + i11*args.nb11);

                                k4_t mk;

                                FOR_UNROLL (short ii = 0; ii < DK4/NL; ++ii) {
                                    const short i = ii*NL + tx;

                                    fa_vec_dequant<k4_t, kd4_t, deq_k_t4>::apply(pk + i/nl_k, i%nl_k, mk, f8_lut);

                                    FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                                        mqk[qq][cc] += dot((float4) mk, (float4) sq4[qq*PK4 + i]);
                                    }
                                }
                            }
                        }
                    } else if (is_same<kd4_t, k4_t>::value) {
                        FOR_UNROLL (short ii = 0; ii < DK4/NL; ++ii) {
                            const k4_t k_elem = pk4[cc*NE*NS10/4 + ii*NL];
                            FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                                mqk[qq][cc] += dot((float4) k_elem, (float4) sq4[qq*PK4 + ii*NL + tx]);
                            }
                        }
                    } else {
                        device const kd4_t * pk = (device const kd4_t *) (k + ((ic + NE*cc + ty)*args.nb11));

                        k4_t mk;

                        FOR_UNROLL (short ii = 0; ii < DK4/NL; ++ii) {
                            const short i = ii*NL + tx;

                            fa_vec_dequant<k4_t, kd4_t, deq_k_t4>::apply(pk + i/nl_k, i%nl_k, mk, f8_lut);

                            FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                                mqk[qq][cc] += dot((float4) mk, (float4) sq4[qq*PK4 + i]);
                            }
                        }
                    }

                    FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                        if (NE == 1) {
                            mqk[qq][cc] = simd_sum(mqk[qq][cc]);
                        } else {
                            // simdgroup reduce (NE = 4)
                            // [ 0 ..  7] -> [ 0]
                            // [ 8 .. 15] -> [ 8]
                            // [16 .. 23] -> [16]
                            // [24 .. 31] -> [24]
                            if (NE <= 1) {
                                mqk[qq][cc] += simd_shuffle_down(mqk[qq][cc], 16);
                            }
                            if (NE <= 2) {
                                mqk[qq][cc] += simd_shuffle_down(mqk[qq][cc],  8);
                            }
                            if (NE <= 4) {
                                mqk[qq][cc] += simd_shuffle_down(mqk[qq][cc],  4);
                            }
                            if (NE <= 8) {
                                mqk[qq][cc] += simd_shuffle_down(mqk[qq][cc],  2);
                            }
                            if (NE <= 16) {
                                mqk[qq][cc] += simd_shuffle_down(mqk[qq][cc],  1);
                            }

                            // broadcast
                            mqk[qq][cc] = simd_shuffle(mqk[qq][cc], NL*ty);
                        }
                    }
                }

                FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                    if (FC_flash_attn_ext_vec_has_mask &&
                       !FC_flash_attn_ext_vec_has_scap &&
                       !FC_flash_attn_ext_vec_has_bias) {
                        ss[qq*C + NE*tx + ty] = fma(mqk[qq][tx], args.scale, (qk_t) sm[qq*C + NE*tx + ty]);
                    } else {
                        mqk[qq][tx] *= args.scale;

                        if (FC_flash_attn_ext_vec_has_scap) {
                            mqk[qq][tx] = args.logit_softcap*precise::tanh(mqk[qq][tx]);
                        }

                        if (FC_flash_attn_ext_vec_has_bias) {
                            mqk[qq][tx] += (qk_t) sm[qq*C + NE*tx + ty]*slope;
                        } else {
                            mqk[qq][tx] += (qk_t) sm[qq*C + NE*tx + ty];
                        }

                        ss[qq*C + NE*tx + ty] = mqk[qq][tx];
                    }
                }
            }

            simdgroup_barrier(mem_flags::mem_threadgroup);

            // online softmax
            {
                FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                    const float m = M[qq];
                    const float s = ss[qq*C + tiisg];

                    M[qq] = simd_max(max(M[qq], s));

                    const float ms = exp(m - M[qq]);
                    const float vs = exp(s - M[qq]);

                    S[qq] = S[qq]*ms + simd_sum(vs);

                    // the P matrix from the paper (Q rows, C columns)
                    ss[qq*C + tiisg] = vs;

                    // O = diag(ms)*O
                    if ((DV4/NL % NW == 0) || ty == 0) {
                        FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
                            so4[qq*DV4 + ii*NL] *= ms;
                        }
                    }
                }
            }

            simdgroup_barrier(mem_flags::mem_threadgroup);

            // O = O + (Q*K^T)*V
            {
                o4_t lo[Q][DV4/NL];
                FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                    FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
                        lo[qq][ii] = 0.0f;
                    }
                }

                if (FC_flash_attn_ext_vec_has_sparse || FC_flash_attn_ext_vec_has_rows) {
                    FOR_UNROLL (short cc = 0; cc < C/NE; ++cc) {
                        // the KV rows are gathered from the index list; -1 entries are padding
                        const int i11 = (FC_flash_attn_ext_vec_has_rows && use_pad) ? (ic + NE*cc + ty) : spidx[NE*cc + ty];
                        if (i11 >= 0) {
                            if (is_same<vd4_t, v4_t>::value) {
                                device const v4_t * pv4 = (device const v4_t *) (v + i11*args.nb21);

                                pv4 += tx;

                                FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
                                    const v4_t v_elem = pv4[ii*NL];
                                    FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                                        lo[qq][ii] += o4_t(float4(v_elem)*float4(ss[qq*C + cc*NE + ty]));
                                    }
                                }
                            } else {
                                device const vd4_t * pv4 = (device const vd4_t *) (v + i11*args.nb21);

                                FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
                                    const short i = ii*NL + tx;

                                    v4_t mv;

                                    fa_vec_dequant<v4_t, vd4_t, deq_v_t4>::apply(pv4 + i/nl_v, i%nl_v, mv, f8_lut);

                                    FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                                        lo[qq][ii] += o4_t(float4(mv)*float4(ss[qq*C + cc*NE + ty]));
                                    }
                                }
                            }
                        }
                    }
                } else if (is_same<vd4_t, v4_t>::value) {
                    device const v4_t * pv4 = (device const v4_t *) (v + ic*args.nb21);

                    pv4 += ty*NS20/4 + tx;

                    FOR_UNROLL (short cc = 0; cc < C/NE; ++cc) {
                        FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
                            const v4_t v_elem = pv4[cc*NE*NS20/4 + ii*NL];
                            FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                                lo[qq][ii] += o4_t(float4(v_elem)*float4(ss[qq*C + cc*NE + ty]));
                            }
                        }
                    }
                } else {
                    FOR_UNROLL (short cc = 0; cc < C/NE; ++cc) {
                        device const vd4_t * pv4 = (device const vd4_t *) (v + ((ic + NE*cc + ty)*args.nb21));

                        FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
                            const short i = ii*NL + tx;

                            v4_t mv;
                            fa_vec_dequant<v4_t, vd4_t, deq_v_t4>::apply(pv4 + i/nl_v, i%nl_v, mv, f8_lut);

                            FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                                lo[qq][ii] += o4_t(float4(mv)*float4(ss[qq*C + NE*cc + ty]));
                            }
                        }
                    }
                }

                FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                    FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
                        if (NE > 1) {
                            lo[qq][ii][0] += simd_shuffle_down(lo[qq][ii][0], 16);
                            lo[qq][ii][1] += simd_shuffle_down(lo[qq][ii][1], 16);
                            lo[qq][ii][2] += simd_shuffle_down(lo[qq][ii][2], 16);
                            lo[qq][ii][3] += simd_shuffle_down(lo[qq][ii][3], 16);
                        }

                        if (NE > 2) {
                            lo[qq][ii][0] += simd_shuffle_down(lo[qq][ii][0],  8);
                            lo[qq][ii][1] += simd_shuffle_down(lo[qq][ii][1],  8);
                            lo[qq][ii][2] += simd_shuffle_down(lo[qq][ii][2],  8);
                            lo[qq][ii][3] += simd_shuffle_down(lo[qq][ii][3],  8);
                        }

                        if (NE > 4) {
                            lo[qq][ii][0] += simd_shuffle_down(lo[qq][ii][0],  4);
                            lo[qq][ii][1] += simd_shuffle_down(lo[qq][ii][1],  4);
                            lo[qq][ii][2] += simd_shuffle_down(lo[qq][ii][2],  4);
                            lo[qq][ii][3] += simd_shuffle_down(lo[qq][ii][3],  4);
                        }

                        if (NE > 8) {
                            lo[qq][ii][0] += simd_shuffle_down(lo[qq][ii][0],  2);
                            lo[qq][ii][1] += simd_shuffle_down(lo[qq][ii][1],  2);
                            lo[qq][ii][2] += simd_shuffle_down(lo[qq][ii][2],  2);
                            lo[qq][ii][3] += simd_shuffle_down(lo[qq][ii][3],  2);
                        }

                        if (NE > 16) {
                            lo[qq][ii][0] += simd_shuffle_down(lo[qq][ii][0],  1);
                            lo[qq][ii][1] += simd_shuffle_down(lo[qq][ii][1],  1);
                            lo[qq][ii][2] += simd_shuffle_down(lo[qq][ii][2],  1);
                            lo[qq][ii][3] += simd_shuffle_down(lo[qq][ii][3],  1);
                        }
                    }
                }

                if ((DV4/NL % NW == 0) || ty == 0) {
                    FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                        FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
                            so4[qq*DV4 + ii*NL] += lo[qq][ii];
                        }
                    }
                }
            }
        }

        if (FC_flash_attn_ext_vec_has_sinks && sgitg == 0 && iwg == 0) {
            FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                const float m = M[qq];
                const float s = tiisg == 0 ? ((device const float *) sinks)[iq2] : -FLT_MAX/2;

                M[qq] = simd_max(max(M[qq], s));

                const float ms = exp(m - M[qq]);
                const float vs = exp(s - M[qq]);

                S[qq] = S[qq]*ms + simd_sum(vs);

                if ((DV4/NL % NW == 0) || ty == 0) {
                    FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
                        so4[qq*DV4 + ii*NL] *= ms;
                    }
                }
            }
        }

        // these are needed for reducing the results from the simdgroups (reuse the ss buffer)
        if (tiisg == 0) {
            FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                ss[2*qq + 0] = (s_t) S[qq];
                ss[2*qq + 1] = (s_t) M[qq];
            }
        }
    }

    so4 -= tiisg;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // parallel reduce
    for (short r = NSG/2; r > 0; r >>= 1) {
        if (sgitg < r) {
            FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                const float S0 = ss[                2*qq + 0];
                const float S1 = ss[r*(SH/2) +      2*qq + 0];

                const float M0 = ss[                2*qq + 1];
                const float M1 = ss[r*(SH/2) +      2*qq + 1];

                const float Mx  = max(M0, M1);

                const float ms0 = exp(M0 - Mx);
                const float ms1 = exp(M1 - Mx);

                const float Sx  = S0*ms0 + S1*ms1;

                if (tiisg == 0) {
                    ss[2*qq + 0] = Sx;
                    ss[2*qq + 1] = Mx;
                }

                // O_0 = diag(ms0)*O_0 + diag(ms1)*O_1
                for (short i = tiisg; i < DV4; i += NW) {
                    so4[qq*DV4 + i] = so4[qq*DV4 + i]*ms0 + so4[qq*DV4 + i + r*Q*PV4]*ms1;
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // final rescale with 1/S and store to global memory
    if (sgitg == 0) {
        const int64_t nrows = args.ne3*args.ne2*args.ne1;

        device float4 * dst4 = (device float4 *) dst;
        device float  * dst1 = (device float  *) dst + nrows*DV*NWG; // the S and M are stored after the results

        FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
            const int iq1_q = iq1*Q + qq;
            if (iq1_q >= args.ne01) {
                continue;
            }

            const int64_t rid = iq3*args.ne2*args.ne1 + iq2 + iq1_q*args.ne1;

            const float Sval = NWG == 1 ? (ss[2*qq + 0] == 0.0f ? 0.0f : 1.0f/ss[2*qq + 0]) : 1.0f;

            // interleave the workgroup data
            for (short i = tiisg; i < DV4; i += NW) {
                dst4[rid*DV4*NWG + NWG*i + iwg] = (float4) so4[qq*DV4 + i]*Sval;
            }

            // store S and M
            if (NWG > 1) {
                if (tiisg == 0) {
                    dst1[rid*(2*NWG) + 2*iwg + 0] = ss[2*qq + 0];
                    dst1[rid*(2*NWG) + 2*iwg + 1] = ss[2*qq + 1];
                }
            }
        }
    }

#undef NWG
#undef NSG
#undef NS10
#undef NS20
}

// single-token decode over a quantized KV cache
//
// a variant of the vec kernel above for a single query row (ne01 == 1) and a quantized KV cache. with a
// quantized KV most of the time goes into the dequantization, the rest of the work per cache row has to be
// as small as possible:
//
// - Q*K^T: as in the vec kernel, NL = 32/NE threads hold a slice of the head elements and process NE cache
//          rows at a time. each thread keeps only the score of the one row of the block that it owns
// - (Q*K^T)*V: each thread owns DV/32 elements of the result and runs over all rows of the block: there is no
//          reduction over the simdgroup and the results of the thread stay in registers for the whole loop
//
// the dequantized values are rounded to half, as in the vec kernel, so the results differ from it only by the
// order of the summations. the workgroups are reduced by kernel_flash_attn_ext_vec_reduce
//
// a threadgroup handles Q consecutive query heads, which have to share their K/V head and their mask. only Q = 1
// is instantiated: in this form, sharing the dequantization between heads does not pay for the per-thread state
// that it needs (measured on Apple10), see kernel_flash_attn_ext_decg below for the query heads that share a K/V
// head. note that the generated code is sensitive to the form of this kernel, check the head sizes 256 and 512
// when changing it
//
// requires (enforced by the host): ne01 == 1, ne11 % 32 == 0, no ALiBi bias, no K/V row lists
constant bool FC_flash_attn_ext_dec_has_mask   [[function_constant(FC_FLASH_ATTN_EXT_DEC + 0)]];
constant bool FC_flash_attn_ext_dec_has_sinks  [[function_constant(FC_FLASH_ATTN_EXT_DEC + 1)]];
constant bool FC_flash_attn_ext_dec_has_scap   [[function_constant(FC_FLASH_ATTN_EXT_DEC + 2)]];
constant bool FC_flash_attn_ext_dec_has_sparse [[function_constant(FC_FLASH_ATTN_EXT_DEC + 3)]]; // kernel_flash_attn_ext_decg only

constant int32_t FC_flash_attn_ext_dec_nsg [[function_constant(FC_FLASH_ATTN_EXT_DEC + 10)]];
constant int32_t FC_flash_attn_ext_dec_nwg [[function_constant(FC_FLASH_ATTN_EXT_DEC + 11)]];

template<
    typename kd_t,  // key type in device memory
    short nl_k,
    void (*deq_k_t4)(device const kd_t *, short, thread half4 &),
    typename vd_t,  // value type in device memory
    short nl_v,
    void (*deq_v_t4)(device const vd_t *, short, thread half4 &),
    short DK,       // K head size
    short DV,       // V head size
    short Q,        // query heads per threadgroup
    short NE>       // cache rows processed at a time in Q*K^T
kernel void kernel_flash_attn_ext_dec(
        constant ggml_metal_kargs_flash_attn_ext_vec & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const char * sinks,
        device       char * dst,
        threadgroup  half * shmem_f16 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
#define NWG (FC_flash_attn_ext_dec_nwg)
#define NSG (FC_flash_attn_ext_dec_nsg)

    constexpr short NW  = N_SIMDWIDTH;
    constexpr short NL  = NW/NE;  // threads per cache row in Q*K^T
    constexpr short C   = NW;     // cache rows per block

    constexpr short DK4 = DK/4;
    constexpr short DV4 = DV/4;

    constexpr short NKT = DK4/NL; // K elements (x4) per thread and row
    constexpr short NVT = DV4/NW; // V elements (x4) per thread and row

    // keep the results of the thread in registers during the loop over the KV cache when there are few of them,
    // in shared memory otherwise
    constexpr bool OREG = Q*NVT <= 8;

    static_assert(DK4 % NL == 0, "DK4 must be divisible by NL");
    static_assert(DV4 % NW == 0, "DV4 must be divisible by the simdgroup size");

    const short iwg = tgpig[2]%NWG;

    const ushort iq3 = tgpig[2]/NWG;
    const ushort iq2 = tgpig[1]*Q; // first query head of the threadgroup
    const ushort iq1 = tgpig[0];

    // shared memory (in halfs): the queries, followed by the P matrix and the results of each simdgroup
    constexpr int SMEM_Q  = Q*DK;
    constexpr int SMEM_SG = 2*Q*C + 2*Q*DV;

    threadgroup half4  * sq4 = (threadgroup half4  *) shmem_f16;
    threadgroup float  * sp  = (threadgroup float  *) (shmem_f16 + SMEM_Q + sgitg*SMEM_SG);
    threadgroup float4 * sp4 = (threadgroup float4 *) (shmem_f16 + SMEM_Q + sgitg*SMEM_SG);
    threadgroup float4 * so4 = (threadgroup float4 *) (shmem_f16 + SMEM_Q + sgitg*SMEM_SG + 2*Q*C);

    {
        q += iq1*args.nb01 + iq2*args.nb02 + iq3*args.nb03;

        const short ikv2 = iq2/(args.ne02/args.ne_12_2);
        const short ikv3 = iq3/(args.ne03/args.ne_12_3);

        k += ikv2*args.nb12 + ikv3*args.nb13;
        v += ikv2*args.nb22 + ikv3*args.nb23;
    }

    // load the Q query heads to shared memory
    if (sgitg == 0) {
        FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
            device const float4 * q4 = (device const float4 *) (q + qq*args.nb02);
            for (short i = tiisg; i < DK4; i += NW) {
                sq4[qq*DK4 + i] = (half4) q4[i];
            }
        }
    }

    // zero out the results
    FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
        FOR_UNROLL (short jj = 0; jj < NVT; ++jj) {
            so4[qq*DV4 + jj*NW + tiisg] = 0.0f;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        float S[Q];
        float M[Q];
        FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
            S[qq] = 0.0f;
            M[qq] = -FLT_MAX/2;
        }

        // thread indices inside the simdgroup
        const short tx = tiisg%NL;
        const short ty = tiisg/NL;

        // the row of the block whose scores this thread keeps
        const short rown = NE*tx + ty;

        // the results of this thread (OREG)
        float4 ro[Q][NVT];
        FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
            FOR_UNROLL (short jj = 0; jj < NVT; ++jj) {
                ro[qq][jj] = 0.0f;
            }
        }

        // the mask (shared by the Q query heads)
        device const half * pm = (device const half *) (mask + iq1*args.nb31 + (iq2%args.ne32)*args.nb32 + (iq3%args.ne33)*args.nb33);

        // loop over the KV cache, each simdgroup handles blocks of C rows
        for (int ic0 = iwg*NSG + sgitg; ; ic0 += NWG*NSG) {
            const int ic = ic0*C;
            if (ic >= args.ne11) {
                break;
            }

            float mown = 0.0f;

            // skip -INF mask
            if (FC_flash_attn_ext_dec_has_mask) {
                mown = pm[ic + rown];

                if (simd_max(mown) <= -MAXHALF) {
                    continue;
                }
            }

            // Q*K^T
            float sown[Q];
            FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                sown[qq] = 0.0f;
            }

            // the rows of the block (32-bit offsets from the first row)
            device const char * kb = k + ic*args.nb11;
            device const char * vb = v + ic*args.nb21;

            const int nb11 = args.nb11;
            const int nb21 = args.nb21;

            FOR_UNROLL (short cc = 0; cc < C/NE; ++cc) {
                device const kd_t * pk = (device const kd_t *) (kb + (NE*cc + ty)*nb11);

                float mqk[Q];
                FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                    mqk[qq] = 0.0f;
                }

                FOR_UNROLL (short ii = 0; ii < NKT; ++ii) {
                    const short i = ii*NL + tx;

                    half4 mk;
                    deq_k_t4(pk + i/nl_k, i%nl_k, mk);

                    const float4 mkf = (float4) mk;

                    FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                        mqk[qq] += dot(mkf, (float4) sq4[qq*DK4 + i]);
                    }
                }

                FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                    if (NE == 1) {
                        mqk[qq] = simd_sum(mqk[qq]);
                    } else {
                        // reduce over the NL threads of the row, then broadcast
                        if (NE <= 1) {
                            mqk[qq] += simd_shuffle_down(mqk[qq], 16);
                        }
                        if (NE <= 2) {
                            mqk[qq] += simd_shuffle_down(mqk[qq],  8);
                        }
                        if (NE <= 4) {
                            mqk[qq] += simd_shuffle_down(mqk[qq],  4);
                        }
                        if (NE <= 8) {
                            mqk[qq] += simd_shuffle_down(mqk[qq],  2);
                        }
                        if (NE <= 16) {
                            mqk[qq] += simd_shuffle_down(mqk[qq],  1);
                        }

                        mqk[qq] = simd_shuffle(mqk[qq], NL*ty);
                    }

                    sown[qq] = tx == cc ? mqk[qq] : sown[qq];
                }
            }

            // online softmax, the P matrix (Q rows, C columns) goes to shared memory
            float MS[Q];
            FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                float s;
                if (!FC_flash_attn_ext_dec_has_scap) {
                    s = fma(sown[qq], args.scale, mown);
                } else {
                    s = args.logit_softcap*precise::tanh(sown[qq]*args.scale) + mown;
                }

                const float m = M[qq];

                M[qq] = simd_max(max(M[qq], s));

                const float ms = exp(m - M[qq]);
                const float vs = exp(s - M[qq]);

                S[qq] = S[qq]*ms + simd_sum(vs);

                sp[qq*C + rown] = vs;

                MS[qq] = ms;
            }

            simdgroup_barrier(mem_flags::mem_threadgroup);

            // O = diag(ms)*O + (Q*K^T)*V
            {
                float4 lo[Q][NVT];
                FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                    FOR_UNROLL (short jj = 0; jj < NVT; ++jj) {
                        lo[qq][jj] = (OREG ? ro[qq][jj] : so4[qq*DV4 + jj*NW + tiisg])*MS[qq];
                    }
                }

                // 4 rows of the block at a time, their elements of the P matrix are loaded together
                FOR_UNROLL (short c4 = 0; c4 < C/4; ++c4) {
                    float4 p4[Q];
                    FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                        p4[qq] = sp4[qq*(C/4) + c4];
                    }

                    FOR_UNROLL (short c1 = 0; c1 < 4; ++c1) {
                        device const vd_t * pv = (device const vd_t *) (vb + (4*c4 + c1)*nb21);

                        FOR_UNROLL (short jj = 0; jj < NVT; ++jj) {
                            const short j = jj*NW + tiisg;

                            half4 mv;
                            deq_v_t4(pv + j/nl_v, j%nl_v, mv);

                            const float4 mvf = (float4) mv;

                            FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                                lo[qq][jj] += mvf*p4[qq][c1];
                            }
                        }
                    }
                }

                FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                    FOR_UNROLL (short jj = 0; jj < NVT; ++jj) {
                        if (OREG) {
                            ro[qq][jj] = lo[qq][jj];
                        } else {
                            so4[qq*DV4 + jj*NW + tiisg] = lo[qq][jj];
                        }
                    }
                }
            }
        }

        if (OREG) {
            FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                FOR_UNROLL (short jj = 0; jj < NVT; ++jj) {
                    so4[qq*DV4 + jj*NW + tiisg] = ro[qq][jj];
                }
            }
        }

        if (FC_flash_attn_ext_dec_has_sinks && sgitg == 0 && iwg == 0) {
            FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                const float m = M[qq];
                const float s = tiisg == 0 ? ((device const float *) sinks)[iq2 + qq] : -FLT_MAX/2;

                M[qq] = simd_max(max(M[qq], s));

                const float ms = exp(m - M[qq]);
                const float vs = exp(s - M[qq]);

                S[qq] = S[qq]*ms + simd_sum(vs);

                FOR_UNROLL (short jj = 0; jj < NVT; ++jj) {
                    so4[qq*DV4 + jj*NW + tiisg] *= ms;
                }
            }
        }

        // these are needed for reducing the results from the simdgroups (reuse the P buffer)
        if (tiisg == 0) {
            FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                sp[2*qq + 0] = S[qq];
                sp[2*qq + 1] = M[qq];
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // parallel reduce over the simdgroups
    for (short r = NSG/2; r > 0; r >>= 1) {
        if (sgitg < r) {
            FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                const float S0 = sp[                  2*qq + 0];
                const float S1 = sp[r*(SMEM_SG/2) +   2*qq + 0];

                const float M0 = sp[                  2*qq + 1];
                const float M1 = sp[r*(SMEM_SG/2) +   2*qq + 1];

                const float Mx  = max(M0, M1);

                const float ms0 = exp(M0 - Mx);
                const float ms1 = exp(M1 - Mx);

                const float Sx  = S0*ms0 + S1*ms1;

                if (tiisg == 0) {
                    sp[2*qq + 0] = Sx;
                    sp[2*qq + 1] = Mx;
                }

                // O_0 = diag(ms0)*O_0 + diag(ms1)*O_1
                FOR_UNROLL (short jj = 0; jj < NVT; ++jj) {
                    const short j = qq*DV4 + jj*NW + tiisg;

                    so4[j] = so4[j]*ms0 + so4[j + r*(SMEM_SG/8)]*ms1;
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // store the result of the workgroup, to be reduced by kernel_flash_attn_ext_vec_reduce
    if (sgitg == 0) {
        const int64_t nrows = args.ne3*args.ne2*args.ne1;

        device float4 * dst4 = (device float4 *) dst;
        device float  * dst1 = (device float  *) dst + nrows*DV*NWG; // the S and M are stored after the results

        FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
            const int64_t rid = iq3*args.ne2*args.ne1 + (iq2 + qq) + iq1*args.ne1;

            // interleave the workgroup data
            FOR_UNROLL (short jj = 0; jj < NVT; ++jj) {
                const short j = jj*NW + tiisg;

                dst4[rid*DV4*NWG + NWG*j + iwg] = so4[qq*DV4 + j];
            }

            // store S and M
            if (tiisg == 0) {
                dst1[rid*(2*NWG) + 2*iwg + 0] = sp[2*qq + 0];
                dst1[rid*(2*NWG) + 2*iwg + 1] = sp[2*qq + 1];
            }
        }
    }

#undef NWG
#undef NSG
}

// single-token decode over a quantized KV cache, G query heads per threadgroup
//
// a threadgroup handles G query heads that share their K/V head (and their mask), so that each cache row is
// dequantized once for all of them instead of once per query head. the 32 threads of a simdgroup process one
// cache row at a time:
//
// - Q*K^T: each thread holds DK/32 elements of the G queries in registers, the row is reduced over the simdgroup
// - the softmax is updated after each row (all threads of the simdgroup have the scores of the row)
// - (Q*K^T)*V: each thread owns DV/32 elements of the G results, in registers
//
// notes (measured on Apple10):
// - the loop over the rows of a block has to be a real loop: fully unrolled, the kernel is 2-4x slower
// - the per-thread state (the queries, the results, S and M: G*(DK + DV)/32 + 8*((G + 3)/4) floats) has to
//   stay below ~96 32-bit registers together with everything else, beyond that the kernel is several times
//   slower: 72 floats (G = 4 with a head size of 256, G = 2 with 512) work, 112 (G = 6 with 256) do not.
//   instantiate only group sizes that fit, the host splits the query heads of a K/V head into several
//   threadgroups
// - check all instantiated head sizes and group sizes when changing this kernel
//
// the dequantized values are rounded to half, as in the kernels above, so the results differ from them only by
// the order of the summations. the workgroups are reduced by kernel_flash_attn_ext_vec_reduce
//
// sparse (FC_flash_attn_ext_dec_has_sparse, the n_kv_max hint): the rows are read through the list of the finite
// mask entries of the query row that kernel_flash_attn_ext_vec_idx builds (ascending, padded with -1 at the end),
// args.ne11 is then the padded length of the list. a block of C list entries takes the place of a block of C cache
// rows, each thread loads one entry and its mask value, and the rows of the block are passed around the simdgroup.
// the rows are visited in the order of the cache, as in the dense form, so the two give the same results
//
// requires (enforced by the host): ne01 == 1 (or the sparse path, where each query row reads its own list),
//                                  ne11 % 32 == 0, G divides ne02/ne12, a mask shared by the heads,
//                                  no ALiBi bias, no K/V row lists
#define FOR_ROWS(x) _Pragma("clang loop unroll(disable)") for (x)

// the x4 element of a head that a thread of kernel_flash_attn_ext_decg handles as its ii-th one (NT per thread)
// a thread takes its elements from a single block of 32 values, half of them from the low and half from the high
// nibbles of the same bytes when the cache is 4-bit, so that its dequantizations share the loads of the block
// header and of the bytes (64k rows of q4_1 with a head size of 512 on Apple10: 18% less time than with the
// elements ii*N_SIMDWIDTH + tiisg)
static inline short fa_decg_idx(short ii, short tiisg, short NT) {
    if (NT < 2) {
        return ii*N_SIMDWIDTH + tiisg;
    }

    const short tpb = 8/NT; // threads per block of 32 values
    const short nh  = NT/2;

    return (tiisg/tpb)*8 + (tiisg%tpb)*nh + (ii%nh) + 4*(ii/nh);
}

template<
    typename kd_t,  // key type in device memory
    short nl_k,
    void (*deq_k_t4)(device const kd_t *, short, thread half4 &),
    typename vd_t,  // value type in device memory
    short nl_v,
    void (*deq_v_t4)(device const vd_t *, short, thread half4 &),
    short DK,       // K head size
    short DV,       // V head size
    short G>        // query heads per threadgroup
kernel void kernel_flash_attn_ext_decg(
        constant ggml_metal_kargs_flash_attn_ext_vec & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const char * sinks,
        device       char * dst,
        device const char * idx,
        threadgroup  half * shmem_f16 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
#define NWG (FC_flash_attn_ext_dec_nwg)
#define NSG (FC_flash_attn_ext_dec_nsg)

    constexpr short NW  = N_SIMDWIDTH;
    constexpr short C   = NW;     // cache rows (or list entries) per block

    constexpr short DK4 = DK/4;
    constexpr short DV4 = DV/4;

    constexpr short NKT = DK4/NW; // K elements (x4) per thread
    constexpr short NVT = DV4/NW; // V elements (x4) per thread

    constexpr short G4  = (G + 3)/4; // the G heads in float4

    static_assert(DK4 % NW == 0, "DK4 must be divisible by the simdgroup size");
    static_assert(DV4 % NW == 0, "DV4 must be divisible by the simdgroup size");
    static_assert(NKT == 1 || NKT == 2 || NKT == 4, "see fa_decg_idx");
    static_assert(NVT == 1 || NVT == 2 || NVT == 4, "see fa_decg_idx");

    const short iwg = tgpig[2]%NWG;

    const ushort iq3 = tgpig[2]/NWG;
    const ushort iq2 = tgpig[1]*G; // first query head of the threadgroup
    const ushort iq1 = tgpig[0];

    // shared memory of each simdgroup (in halfs): the S and M of the G heads, followed by the G results
    // only used for reducing the simdgroups at the end
    constexpr int SMEM_SM = 2*2*4*G4;
    constexpr int SMEM_SG = SMEM_SM + 2*G*DV;

    threadgroup float  * ss  = (threadgroup float  *) (shmem_f16 + sgitg*SMEM_SG);
    threadgroup float4 * so4 = (threadgroup float4 *) (shmem_f16 + sgitg*SMEM_SG + SMEM_SM);

    {
        q += iq1*args.nb01 + iq2*args.nb02 + iq3*args.nb03;

        const short ikv2 = iq2/(args.ne02/args.ne_12_2);
        const short ikv3 = iq3/(args.ne03/args.ne_12_3);

        k += ikv2*args.nb12 + ikv3*args.nb13;
        v += ikv2*args.nb22 + ikv3*args.nb23;
    }

    {
        // the elements of the G queries of this thread (rounded to half as in the kernels above)
        float4 qr[G][NKT];
        FOR_UNROLL (short g = 0; g < G; ++g) {
            device const float4 * q4 = (device const float4 *) (q + g*args.nb02);
            FOR_UNROLL (short ii = 0; ii < NKT; ++ii) {
                qr[g][ii] = (float4) ((half4) q4[fa_decg_idx(ii, tiisg, NKT)]);
            }
        }

        // the results of this thread
        float4 ro[G][NVT];
        FOR_UNROLL (short g = 0; g < G; ++g) {
            FOR_UNROLL (short jj = 0; jj < NVT; ++jj) {
                ro[g][jj] = 0.0f;
            }
        }

        float4 S4[G4];
        float4 M4[G4];
        FOR_UNROLL (short x = 0; x < G4; ++x) {
            S4[x] = 0.0f;
            M4[x] = -FLT_MAX/2;
        }

        // the mask (shared by the G query heads)
        device const half * pm = (device const half *) (mask + iq1*args.nb31 + (iq2%args.ne32)*args.nb32 + (iq3%args.ne33)*args.nb33);

        // sparse: the list of the cache rows of this query row (shared by the G query heads, as the mask)
        device const int * pidx = (device const int *) idx;
        if (FC_flash_attn_ext_dec_has_sparse) {
            pidx += ((int64_t) (iq3%args.ne33)*args.ne32 + (iq2%args.ne32))*args.ne31*args.n_kv_max_padded +
                     (int64_t) (iq1%args.ne31)*args.n_kv_max_padded;
        }

        const int nb11 = args.nb11;
        const int nb21 = args.nb21;

        // loop over the KV cache (sparse: over the list), each simdgroup handles blocks of C rows
        for (int ic0 = iwg*NSG + sgitg; ; ic0 += NWG*NSG) {
            const int ic = ic0*C;
            if (ic >= args.ne11) {
                break;
            }

            // sparse: the list entry of this thread and its mask value. the padding (-1) is at the end of the list,
            // so the rows of the block are its first nrb entries
            int   irt = 0;
            float mrt = 0.0f;
            short nrb = C;

            if (FC_flash_attn_ext_dec_has_sparse) {
                irt = pidx[ic + tiisg];
                mrt = irt >= 0 ? (float) pm[irt] : -MAXHALF;

                // skip -INF mask
                if (simd_max(mrt) <= -MAXHALF) {
                    continue;
                }

                nrb = simd_sum(irt >= 0 ? 1 : 0);
            } else if (FC_flash_attn_ext_dec_has_mask) {
                // skip -INF mask
                if (simd_max((float) pm[ic + tiisg]) <= -MAXHALF) {
                    continue;
                }
            }

            // the rows of the block (32-bit offsets from the first row)
            device const char * kb = k + ic*args.nb11;
            device const char * vb = v + ic*args.nb21;

            FOR_ROWS (short cc = 0; cc < nrb; ++cc) {
                device const char * kr;
                device const char * vr;
                float mrow;

                if (FC_flash_attn_ext_dec_has_sparse) {
                    const int ir = simd_shuffle(irt, (ushort) cc);

                    kr   = k + (uint64_t) ir*args.nb11;
                    vr   = v + (uint64_t) ir*args.nb21;
                    mrow = simd_shuffle(mrt, (ushort) cc);
                } else {
                    kr   = kb + cc*nb11;
                    vr   = vb + cc*nb21;
                    mrow = FC_flash_attn_ext_dec_has_mask ? (float) pm[ic + cc] : 0.0f;
                }

                // Q*K^T
                device const kd_t * pk = (device const kd_t *) kr;

                float mqk[4*G4];
                FOR_UNROLL (short g = 0; g < 4*G4; ++g) {
                    mqk[g] = 0.0f;
                }

                FOR_UNROLL (short ii = 0; ii < NKT; ++ii) {
                    const short i = fa_decg_idx(ii, tiisg, NKT);

                    half4 mk;
                    deq_k_t4(pk + i/nl_k, i%nl_k, mk);

                    const float4 mkf = (float4) mk;

                    FOR_UNROLL (short g = 0; g < G; ++g) {
                        mqk[g] += dot(mkf, qr[g][ii]);
                    }
                }

                // online softmax
                float4 ms[G4];
                float4 vs[G4];
                FOR_UNROLL (short x = 0; x < G4; ++x) {
                    float4 s = simd_sum(float4(mqk[4*x + 0], mqk[4*x + 1], mqk[4*x + 2], mqk[4*x + 3]));

                    if (!FC_flash_attn_ext_dec_has_scap) {
                        s = s*args.scale + mrow;
                    } else {
                        s = args.logit_softcap*precise::tanh(s*args.scale) + mrow;
                    }

                    const float4 m = M4[x];

                    M4[x] = max(m, s);

                    ms[x] = exp(m - M4[x]);
                    vs[x] = exp(s - M4[x]);

                    S4[x] = S4[x]*ms[x] + vs[x];
                }

                // O = diag(ms)*O + (Q*K^T)*V
                device const vd_t * pv = (device const vd_t *) vr;

                FOR_UNROLL (short jj = 0; jj < NVT; ++jj) {
                    const short j = fa_decg_idx(jj, tiisg, NVT);

                    half4 mv;
                    deq_v_t4(pv + j/nl_v, j%nl_v, mv);

                    const float4 mvf = (float4) mv;

                    FOR_UNROLL (short g = 0; g < G; ++g) {
                        ro[g][jj] = ro[g][jj]*ms[g/4][g%4] + mvf*vs[g/4][g%4];
                    }
                }
            }
        }

        if (FC_flash_attn_ext_dec_has_sinks && sgitg == 0 && iwg == 0) {
            FOR_UNROLL (short g = 0; g < G; ++g) {
                const float m = M4[g/4][g%4];
                const float s = tiisg == 0 ? ((device const float *) sinks)[iq2 + g] : -FLT_MAX/2;

                const float mx = simd_max(max(m, s));

                const float ms = exp(m - mx);
                const float vs = exp(s - mx);

                M4[g/4][g%4] = mx;
                S4[g/4][g%4] = S4[g/4][g%4]*ms + simd_sum(vs);

                FOR_UNROLL (short jj = 0; jj < NVT; ++jj) {
                    ro[g][jj] *= ms;
                }
            }
        }

        // the results of the simdgroup, the S and M are needed for reducing them
        FOR_UNROLL (short g = 0; g < G; ++g) {
            FOR_UNROLL (short jj = 0; jj < NVT; ++jj) {
                so4[g*DV4 + fa_decg_idx(jj, tiisg, NVT)] = ro[g][jj];
            }

            if (tiisg == 0) {
                ss[2*g + 0] = S4[g/4][g%4];
                ss[2*g + 1] = M4[g/4][g%4];
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // parallel reduce over the simdgroups
    for (short r = NSG/2; r > 0; r >>= 1) {
        if (sgitg < r) {
            FOR_UNROLL (short g = 0; g < G; ++g) {
                const float S0 = ss[                  2*g + 0];
                const float S1 = ss[r*(SMEM_SG/2) +   2*g + 0];

                const float M0 = ss[                  2*g + 1];
                const float M1 = ss[r*(SMEM_SG/2) +   2*g + 1];

                const float Mx  = max(M0, M1);

                const float ms0 = exp(M0 - Mx);
                const float ms1 = exp(M1 - Mx);

                const float Sx  = S0*ms0 + S1*ms1;

                if (tiisg == 0) {
                    ss[2*g + 0] = Sx;
                    ss[2*g + 1] = Mx;
                }

                // O_0 = diag(ms0)*O_0 + diag(ms1)*O_1
                FOR_UNROLL (short jj = 0; jj < NVT; ++jj) {
                    const short j = g*DV4 + jj*NW + tiisg;

                    so4[j] = so4[j]*ms0 + so4[j + r*(SMEM_SG/8)]*ms1;
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // store the result of the workgroup, to be reduced by kernel_flash_attn_ext_vec_reduce
    if (sgitg == 0) {
        const int64_t nrows = args.ne3*args.ne2*args.ne1;

        device float4 * dst4 = (device float4 *) dst;
        device float  * dst1 = (device float  *) dst + nrows*DV*NWG; // the S and M are stored after the results

        FOR_UNROLL (short g = 0; g < G; ++g) {
            const int64_t rid = iq3*args.ne2*args.ne1 + (iq2 + g) + iq1*args.ne1;

            // interleave the workgroup data
            FOR_UNROLL (short jj = 0; jj < NVT; ++jj) {
                const short j = jj*NW + tiisg;

                dst4[rid*DV4*NWG + NWG*j + iwg] = so4[g*DV4 + j];
            }

            // store S and M
            if (tiisg == 0) {
                dst1[rid*(2*NWG) + 2*iwg + 0] = ss[2*g + 0];
                dst1[rid*(2*NWG) + 2*iwg + 1] = ss[2*g + 1];
            }
        }
    }

#undef NWG
#undef NSG
}

#undef FOR_ROWS
