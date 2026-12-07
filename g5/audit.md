# AltiVec / G5 audit of the forge-llm port (f90e765 + port patches 0001-0020)

Runtime-weighted AltiVec coverage: ~55% for dense models, ~40-45% for Qwen3.5.
Measured baseline (2-core 970MP, 12 GB, Leopard): Qwen2.5-0.5B Q8_0 3.4 tok/s
decode, ~4.5 tok/s prefill; Qwen3.5-4B Q4_K_M 0.7 / 0.9 tok/s. Effective
weight stream ~1.8 GB/s vs ~3-3.5 GB/s practical bus ceiling.

## Planned work, in order

1. Per-block epilogue stays in vector registers (load-hit-store). Every
   Q8_0/Q4_x/K-quant block moves VR->GPR (vec_extract), decodes fp16 via
   memcpy and converts int->float through memory: ~5-6 LSU rejects/block on
   the 970 (gemv.h:146,161,176,211; gemm.h:95-123,177-182,245-251,268).
   Fix: vec_ctf + vec_madd into float accumulators, one hsum per row.
2. Q8_0 signed x signed MAC -> vmsummbm with (w^0x80) and -128*sum(a)
   (gemv.h:207-210).
3. Prefill: gemv_q32_transB_ppc loops M outside (gemv.h:220), re-streaming all
   weights per prompt token. Quantize all rows, loop N outside, 2-4 row tiles.
4. dcbt prefetch in row loops (none in arch/ppc64; HW prefetch stops at 4 KB).
5. Load-time repack to 16-byte-aligned qs + fp32 scales (removes lvsl/vperm
   and fp16 decode).
6. Qwen3.5 GDN step scalar/column-strided (qwen35_linear_attention.cpp:79-110);
   RoPE recomputes pow/cos/sin per head (rope_executor.cpp:21-27).
7. Prefill attention simd_gemm scalar (attn_kernels.h:127-137); scalar exp.
8. F16/BF16 GEMV scalar with double accumulation (matmul.cpp:1093-1107).
9. Smaller: -mcpu=970, 128-byte alignment/padding, spin instead of
   sched_yield, vectorised activation quantisation, IQ kernels.

Big-endian GGUF (llama.cpp gguf_convert_endian.py) loads zero-copy; little-
endian files are byte-swapped into private copy-on-write pages at load.
