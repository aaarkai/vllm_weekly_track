## Weekly Summary for vllm-project/vllm (2026-12-11)

* [Bugfix][Kernel] Fix TMA and mbarrier synchronization in cooperative_topk (#73607) by @simon-veitner-redhat
* [Rust Frontend] Report no output for echo-only completions like Python (#73591) by @BugenZhao
* [Rust Frontend] Log `/v1/responses` stream output as its frames are sent (#73590) by @BugenZhao
* [Rust Frontend] Export `vllm:kv_offload_dropped_chunks` (#73589) by @BugenZhao
* [Rust Frontend] Accept `--tokenizer-mode hy_v4` as the HF renderer (#73571) by @BugenZhao
* [Model] Ergo: fuse the online MXFP8 shared expert into MegaMoE (#73564) by @jeejeelee
* [MM] Support mm_device_do_normalize for Cosmos3-Edge (#73561) by @yarikama
* [Bugfix][Config] Treat draft runner_type as generate in resolve_unchunked_prefill (#73540) by @gau-nernst
* [Bugfix][CI] Stub vllm_config in test_process_input_sockets_waits_for_dp_coordinator_ready (#73461) by @stoivonen-amd
* [Model][Hardware] Qwen4Exp: enable the NVFP4 KV cache on SM80/SM86 (#73459) by @avesed
* [Bugfix][CI] Pass experts_cls in the Humming MXFP4 QAT activation test (#73452) by @xsxszab
* [CI][ROCm] Add nightly GPQA steps for Strix Halo and R9700 (#73448) by @aarushjain29
* [Bugfix][MM] Exclude image layout tokens from the remaining PPL tests (#73442) by @guan404ming
* [KV Transfer] Keep transfer polling with KV checksums (#73434) by @njhill
* [Recipe] Add Zyphra/ZAYA1.5-8B-Diffusion (#73429) by @zixi-qi
* [Recipe] Kimi-K3.1-Pro: move the GB300 AgentX presets to kimi-k31-cbadf19, align with InferenceX#5466 (#73428) by @mispa-ms
* [Governance] Add @gcanlin to reviewers and CODEOWNERS (#73424) by @gcanlin
* [CI] Run test_dummy_maverick in a spawned process (#73416) by @Thangnguyenvn98
* [Security] Replace orjson with meteorjson (#73410) by @jperezdealgaba
* [Doc] Add tool calling sections for Ergo, DeepSeek-V3.2/V4/V4.1, Kimi-K3 and GLM-5 (#73408) by @xe69iqjU5D
* [Bugfix] Update Ergo MegaMoE to the new MXFP4 weight conversion signature (#73402) by @mirza-halilcevic
* [Bugfix][CI] Wait for KV checksum copies in test_kv_checksum_scheduler (#73399) by @mirza-halilcevic
* [CI] Encode the OmniEVIE prefix test requests separately so they run with the same batch shape (#73364) by @stefankoncarevic
* [Perf][Qwen4Exp] Use the Triton HC up+gate-mix kernel on SM120 above 32 tokens (#73348) by @heewonlee-ai
* [Docs] Add Phi-4-mini to batch invariance tested models (#73345) by @Ocean3tar
* [Rust Frontend] Fall back to the Python frontend for Mistral tokenizers under auto (#73338) by @NickLucche
* [Recipe] Drop `rust_frontend: unsupported` from Flint and ERNIE-5.5-Flash (#73336) by @BugenZhao
* [Bugfix][KV Offload] Release NIXL OBJ handles and fail job on submission exception (#73333) by @TongLiu678
* [Deprecation] Deprecate LLM(chat_template=...) in favor of ChatTemplateConfig (#73329) by @noooop
* [Rust Frontend] Locate malformed fields behind flattened request members (#73325) by @BugenZhao
* [Rust Frontend] Refuse an answer constraint that needs calls without a tool grammar (#73313) by @BugenZhao
* [Rust Frontend] Run decision reads on the requested data parallel rank (#73312) by @BugenZhao
* [Rust Frontend] Record `vllm:request_render_duration_seconds` on the `/render` routes (#73311) by @BugenZhao
* [Rust Frontend] Log each streamed delta under its request on a client disconnect (#73310) by @BugenZhao
* [LoRA][Model] Enable LoRA for Kimi K2.5 and K2.6 (#73274) by @linitra24
* [Recipe] Muse Spark Open: keep prefix caching on for AMD (#73273) by @mpashkovskii
* [ROCm] Add include/hipccl to the LMCache HIP build (#73270) by @AndreasKaratzas
* [Perf][Qwen4Exp] Add SM89 TP=1 skinny GEMM plans for Qwen4-35B-A3B (#73269) by @Zinc-ion
* [CI][Test] Allow fp32 accumulation error in the block Hadamard product test (#73255) by @khluu
* [Bugfix][Batch Invariance] Make the early-return FP32 logits contiguous (#73249) by @Mazukiri
* [Bugfix][MoE][LoRA] Defer TritonExperts activation quant under DP without EP (#73244) by @nodelike
* [CI] Fix decode inputs in DCP routed-expert comparisons (#73234) by @hlin99
* [Bugfix][Core] Wait for DP coordinator READY before registering on input sockets (#73196) by @JulienDarve
* [Recipe] Add MiniMax M3.1 MI355X UMBP SSD preset (#73195) by @ivanium
* [CI] Run DGX Spark smoke and GSM8K steps from repository root (#73193) by @Thangnguyenvn98
* [Model] Inkling 2: make weight updates reload directly (#73186) by @hao-aaron
* [MoE][Quantization] MXFP4 oracle follow-ups: reject explicit MXFP8 on Hopper Humming, validate AutoRound act_bits (#73179) by @mgoin
* [Bugfix][Ergo] Update ErgoResidual coefficients in place on reload (#73175) by @hao-aaron
* [ROCm][CI] Add Attention Kernels steps for Strix Halo and R9700 (#73171) by @aarushjain29
* [Qwen4][ROCm] Remove torch.compile (#73162) by @simondanielsson
* [Bugfix] Fail in-flight requests from AsyncLLM.shutdown() instead of the cancelled output handler (#73157) by @stefankoncarevic
* [Bugfix][KV Offload] Measure tier store latency to completion, not to the next poll (#73152) by @Ankit1478
* [Bugfix] Mark `skip_mm_cache` renders so the engine's multimodal cache skips them too (#73147) by @simon-veitner-redhat
* [Bugfix][LoRA] Fix lm_head-only LoRA warmup and enable lm_head LoRA on Qwen4Exp (#73121) by @meanwo
* [KV Offload][P2P] Pin the P2P tier's host memory on Grace CPUs (#73113) by @liranschour
* [Perf][Frontend] Serialize /pooling float responses from ndarrays (#73112) by @PRANAV16181
* [Bugfix][KV Offload] Skip invalidated chunks when granting retention leases (#73105) by @Huxc2020
* [CI] Auto-apply nemotron-shortcut label to PRs touching the model (#73099) by @tomeras91
* [Perf] Cut per-request CPU work in audio chunking and EncoderDecoderModelState (#73096) by @ekagra-ranjan
* [Bugfix][LoRA] Propagate adapter loading failures (#73095) by @hlin99
* [Model] Add Cohere Transcribe 2.0 (#73094) by @ekagra-ranjan
* [Bugfix] Fail in-flight requests when shutdown cancels the AsyncLLM output handler (#73092) by @stefankoncarevic
* [CI] Hold reserved test ports on the wildcard address (#73086) by @bogdan-petkovic
* [Bugfix][LoRA] Support LoRA on embeddings smaller than the vocab (#73078) by @hmellor
* [LoRA] Automatically enable LoRA with --enable-tower-connector-lora (#73075) by @linitra24
* [CI] Move the OmniEVIE tests into their own module so the ColQwen3.5 … (#73071) by @stefankoncarevic
* [Perf][Model] Ergo: specialized decode for several requests (#73069) by @gau-nernst
* [Bugfix][Rust Frontend] Track decision requests in server load (#73067) by @bzsuni
* [Perf][Qwen4Exp] Enable CuTe-DSL skinny GEMM on SM80 and add Qwen4-35B-A3B plans (#73057) by @QAQtina
* [Rust Frontend] Fix flaky `abort_by_request_id_between_beam_steps_ends_the_search` test (#73047) by @BugenZhao
* [XPU][CI] Initialize checkpoint weights in the LiLiCorr loading test (#73043) by @yma11
* [Rust Frontend] Return aux object listings on /inference/v1/generate (#73040) by @BugenZhao
* [Rust Frontend] Write the Inkling soft media placeholders in the native renderer (#73038) by @BugenZhao
* [Rust Frontend] Kimi K3: return a skipped think channel's reply as content (#73037) by @BugenZhao
* [Rust Frontend] Refuse a positive `--video-pruning-rate` at startup (#73036) by @BugenZhao
* [XPU][CI] Run Intel Examples step on k8s B70 runners (#73023) by @chaojun-zhang
* [CI] Run the API server tests on both frontends from `tests/entrypoints/e2e` (#73017) by @BugenZhao
* [Bugfix][Frontend] Align echoed completion logprobs with the returned text when return_token_ids is set (#73015) by @Woolgathererer
* [Recipe] Add Tencent WeVisOne-VL-4B on RTX 4090 (#73012) by @yiminghub2024
* [Rust Frontend] Decode compressed request bodies (#73009) by @BugenZhao
* [XPU] Honor explicit ViT attention backend for float32 (#73004) by @chaojun-zhang
* [Kernel][MoE] Add RTX 4090 FP8 fused MoE configs for Qwen3-30B-A3B (TP1/TP2) (#73003) by @Sjtale
* [Perf][Qwen3.5] Fuse dynamic per-token INT8 input quant into Gemma add-RMSNorm (#72990) by @MRmast
* [Kernel] Tune batch-invariant matmul configs for Gemma-4 on Hopper (#72989) by @HangruiCao2000
* [Perf][Model] Ergo: specialized global decode attention (#72980) by @gau-nernst
* [CI][XPU] Use platform block size in Mooncake packed MLA test config (#72971) by @chaojun-zhang
* [Bugfix][Frontend] Stop reporting the internal sample of echo-only completions (#72965) by @Woolgathererer
* [XPU][CI] Add retry for docker pull (#72963) by @zxd1997066
* [CI/Build] Lock cuda-bindings and cuda-python to the CUDA 13 image's versions (#72956) by @Thangnguyenvn98
* [Bugfix][DeepSeek] Don't report other EP ranks' experts as loaded (#72955) by @hao-aaron
* [Perf][GDN] Run FlashInfer GDN prefill on the state cache in place (#72950) by @vadiklyutiy
* [Bugfix][KV Offload] Stop pinning uncommitted promotions in Tiering (#72944) by @Heman10x-NGU
* [ROCm][Docs] DeepSeek-V4.1-Flash: MI300X and MI325X AgentX presets from InferenceX #5046 and #5395 (#72941) by @maeehart
* [Rust Frontend][gRPC] Report the hash lookahead in ServerInfo (#72932) by @karen-sy
* [Performance] Ergo: run MXFP4xBlockFP8 experts with Humming on Hopper (#72928) by @mgoin
* [Scheduler] Allow prefill hold with prefill_schedule_interval when DP=1 (#72925) by @seungrokj
* [Rust Frontend] Support pre-v11 Mistral tool calling with Python parity (#72919) by @JulienDarve
* [Build] Search the CUDA PyTorch index before PyPI in Docker installs (#72916) by @khluu
* [Bugfix][KV Offload] Release an unscheduled plan's pins when nothing is in flight (#72908) by @Ankit1478
* [Misc] Use canonical Hugging Face model and dataset IDs (#72904) by @jperezdealgaba
* [Bugfix][MRV2] Set the current stream before the model runner caches it (#72893) by @bogdan-petkovic
* [Bugfix][Kernel] Fix barrier_error in moe_align_block_size_small_batch_expert_kernel (#72887) by @MatthewBonanni
* [KV Offload] Build CPU manager arguments once for CPU and tiering specs (#72873) by @orozery
* [ROCm] Drop the block-table wipe now that AITER bounds its page gather (#72867) by @stefankoncarevic
* [Bugfix][Rust Frontend] Serialize logprobs as their float64 widening, like Python (#72862) by @devshah-cohere
* [Perf][Qwen] Fuse attention gating with block FP8 quantization (#72853) by @schopde-nvidia
* [ROCm][CI] Give the R9700 GPQA steps their own config so the server starts (#72852) by @aarushjain29
* [Bugfix][Spec Decode][Qwen4Exp] Avoid temporary MTP vocab allocations (#72846) by @edrethardo
* Enable KV offloading for Qwen3.6-35B-A3B (#72834) by @michalmalka
* [Doc] Granite Docling V2: released checkpoint names and MTP example (#72824) by @nassarofficial
* [Perf][Qwen4Exp] Enable fused hc_up_gate_mix_small_m on SM80 (#72822) by @QAQtina
* [CI] Bump Transformers version to 5.27.0 (#72820) by @hmellor
* [ROCm] Use the file:// rendezvous again now that AITER accepts FileStore (#72799) by @stefankoncarevic
* [Model] Enable manual activation quantization fusion for LFM3 (#72798) by @schopde-nvidia
* [Rust Frontend] Serve /metrics and HTTP metrics on the render server (#72795) by @vMaroon
* [CI] Fix Kimi Linear generation test hang after CPU thread-pool initialization (#72794) by @hlin99
* [CI][ROCm] Run the MI300 DPX groups broken by #71717 on MI300 (#72791) by @bogdan-petkovic
* [Rust Frontend] Keep tool calls of a final assistant turn on /v1/messages (#72779) by @vMaroon
* [Bugfix][KV Offload] Descend past ineligible shared T1 chunks in ARC (#72778) by @Heman10x-NGU
* [Bugfix][Rust Frontend] Reject use_beam_search on /v1/*/render (#72777) by @Heman10x-NGU
* [Perf][MoE] Add tuned FP8 [32,32] fused_moe configs for H20-3e and RTX PRO 5000 (Qwen3.8-Flash-Next TP4) (#72775) by @bwhe2000
* [CI] Trim draft model speculative decoding tests (#72766) by @hmellor
* [Quantization] Apply --quantization-config to unquantized checkpoints (#72763) by @kirillbilchenko
* [Bugfix][LoRA] Honor target modules when selecting MoE backends (#72762) by @linitra24
* [Model Refactoring] Move Nemotron-H to vllm/models/nemotron_h/ (#72757) by @askliar
* [Quantization] Warn when online quantization targets match no layer (#72753) by @kirillbilchenko
* [Perf][Model] Ergo: specialized SWA decode attention (#72751) by @gau-nernst
* [Bugfix][EC] Recompute filesystem entries exceeding CPU tier capacity (#72741) by @Akine-Ko
* [Bugfix][Multimodal] Bound async media fetches by the same total deadline as sync (#72732) by @Woolgathererer
* [MM][LoRA] Support tower and connector LoRA for Mistral3 (#72726) by @guan404ming
* [Bugfix][Model Loader] Hold the direct reload cold-start modules weakly (#72722) by @csahithi
* [Bugfix][LoRA] Accept classification adapters with an unused pre_classifier entry (#72712) by @guan404ming
* [Rust Frontend] Reject response_format together with structured_outputs (#72708) by @BugenZhao
* [Bugfix][Rust Frontend] Mark a Responses output item cut by a stream failure incomplete (#72707) by @BugenZhao
* [MISC] Enable nightly Docker and registry tests for MiniCPM5-15B-A2.5B (#72706) by @jeejeelee
* [MM] Support mm_device_do_normalize for the InternVL family (#72703) by @guan404ming
* [Bugfix][ROCm] Stop forcing legacy HSA IPC in ROCm images (#72701) by @tanpinsiang
* [Bugfix][KV Connector] Disable sync loads for Mamba models in OffloadingConnector (#72696) by @linxiLIFE
* [Bugfix][Core] Read prompt embeddings from pinned host memory via UVA (#72685) by @njhill
* [CI] Fix ty failure on MultiModalConfig kwargs in ModelConfig (#72684) by @Johnsonms
* [Bugfix][EC] Drop the P2P keep-alive once engine shutdown is requested (#72683) by @nitsingh2
* [Kernel] Update DeepGEMM commit (#72654) by @jeejeelee
* [Chore] Burn down the ty baseline: Phase 1, PR 1 (Cleanups) (#72653) by @gtkrish85
* [Perf][Model] Ergo: TRT-LLM MoE below 288 tokens, MegaMoE on the same MXFP4 weights above (#72649) by @jeejeelee
* [Bugfix][KV Offload][P2P] Fail symmetric fetch gracefully and isolate failed requests by req_id (#72638) by @baichui2
* [Test] Check FP8 scale count instead of layout in the MXFP8 requantiz… (#72635) by @yma11
* [Bugfix][XPU] Fix draft step routing and local argmax for Qwen3.5 MTP (#72624) by @yma11
* [ROCm][Bugfix][DSv4.1] Keep the amd_kernels indexer route's skip_decode within its own call (#72621) by @okorzh-amd
* [XPU][CI] Enable NixlConnector integration test scripts on XPU (#72620) by @zhenwei-intel
* [Recipe] Qwen4-35B-A3B: support nightly wheels, NVFP4 K/V cache on DGX Spark (#72610) by @gau-nernst
* [KV Offload] Default cpu hint lease ids to the request session id (#72608) by @evan7ang
* [XPU] Make the torch.cuda.Event shim a class so Event annotations evaluate (#72604) by @chaojun-zhang
* [Spec Decode][MRV2] Reuse batch arrays when sizing adaptive verification (#72602) by @zhenwenqi2024
* [XPU][CI] Mock is_xpu in SM120 flattened qlen test (#72584) by @zhenwei-intel
* [Bugfix][Model Loader] Release the NCCL buffers fastsafetensors leaves behind after loading (#72573) by @matteso1
* [Bugfix][Bench] Fix spurious graph_vs_eager at TP>1 with custom all-reduce (#72570) by @rjrock
* [Bugfix][Batch Invariance] Keep the sampler's FP32 logits copy contiguous (#72565) by @czhu-cohere
* [Bugfix][Rust Frontend] Preserve decode options on /v1/*/render (#72564) by @Heman10x-NGU
* [Docs] Note that inproc trainers can pass an iterator to update_weights directly (#72562) by @hao-aaron
* [Perf][Qwen4Exp] SM120 split-K plans for the fused HC down+SiLU kernel (#72560) by @beanscrack
* [CI] Fix ty error in test_endpoint_plugins (#72556) by @simondanielsson
* [Docs] Require a Python without the frame-stack bug for performance work (#72543) by @njhill
* [Perf][Kernel] MegaMoE: pick the SM100 BLOCK_M from the mean tokens per EP rank (#72539) by @roborluo
* [Rust Frontend][Bugfix] Install shutdown signal handlers before spawn and kill the engine's process group on exit (#72530) by @matteso1
* [ROCm] Allocate the sharded-RDT receive arena outside expandable segments (#72525) by @fxmarty-amd
* [Bugfix][ROCm][MiniMax-M3] Turn the glue paths off for packed MXFP4 shared experts (#72521) by @afriedri-amd
* [CI] Upgrade huggingface-hub to 2.6.0 (#72515) by @bogdan-petkovic
* [Bugfix][Model] SDSA: fix the MTP head's union prefill masks (#72514) by @netanel-haber
* [ROCm][CI] Run the Qwen4Exp monokernel tests on a whole MI355 GPU (#72507) by @mirza-halilcevic
* [Rust Frontend] Support media domain and local path allow-lists (#72506) by @vMaroon
* [CI] Amend Automatic CPU labels (#72504) by @fadara01
* [Spec Decode] Enable adaptive verification for FlashInferMLASparseSM120Backend (#72500) by @kirillbilchenko
* [GLM 5.3 Flash Perf] Support hopper tp8 latency specialized kernel, 30% E2E Throughput Improvement (#72496) by @yewentao256
* [CI Bug] Fix multuple ci `ty` error (#72494) by @yewentao256
* [CI] Import quantization.fp8 in test_moe_layer to fix the ty pre-commit hook (#72491) by @askliar
* [Refactor][PCP] Replace hardcoded sparse MLA CUDA graph allowlist with layer capability (#72486) by @wjinxu
* [ROCm][Perf][MiniMax-M3.1] Decode glue: use AITER's fused_shared_w* argument names (#72481) by @ZhengGong-amd
* [Config] Add RuntimeDefault for config fields set at runtime (#72479) by @hickeyma
* [Rust Frontend] Accept function role chat messages like Python (#72473) by @vMaroon
* [Bugfix][KV Connector] Update LMCache MP connector imports (#72469) by @maobaolong
* [ROCm][DSv4.1] Import amd_kernels in akr_experts.post_load only when a layer needs it (#72441) by @stefankoncarevic
* [CI] Process stale items oldest first and stop exempting drafts (#72440) by @hmellor
* [ROCm][CI] Restore the fnuz normalize mock after test_moe_layer_no_parallel (#72432) by @stefankoncarevic
* [CI][Pooling] Fix the PoolingRunner unsupported task test after #56805 (#72430) by @stefankoncarevic
* [Transformers backend] Migrate Param2MoE (#72421) by @hmellor
* [Bugfix][KV Offload] Record partial-tail and bridge event residency on HIT_PENDING (#72419) by @TongLiu678
* [CPU] Support compressed-tensors W8A16 FP8 and MXFP4 W4A16 on CPU (#72418) by @bigPYJ1151
* [Bugfix][Mamba] Handle unaligned Kimi K3 state rows in Triton gather (#72413) by @jeejeelee
* [Perf][Ergo] Fuse strict thinking logits processor into a single Triton kernel (#72412) by @gau-nernst
* [ROCm][CI] Trim the amd-kernels route tests for DeepSeek-V4.1-Flash and run them in CI (#72408) by @shen-shanshan
* [LoRA] Consolidate startup compatibility checks in LoRAConfig (#72405) by @linitra24
* [Rust Frontend] Add `VLLM_USE_RUST_FRONTEND=auto` to choose the frontend per configuration (#72401) by @BugenZhao
* [Rust Frontend] Add `vllm-rs frontend --dry-run` to check whether the frontend can serve a configuration (#72400) by @BugenZhao
* [Rust Frontend] Name `--args-json` rejections as the user set them, and take logging out of it (#72399) by @BugenZhao
* [Docs][KV Offload] Add component-role and code-principle guides (#72395) by @orozery
* [ROCm][Perf][DSv4.1] Support EPLB initial placement for static mode and add expert placement plan for DeepSeek-V4.1-Flash (#72383) by @shen-shanshan
* [Rust Frontend] Support output logging for /v1/responses (#72379) by @reidliu41
* [Lora][EPLB] fast fail when EPLB and LoRA are enabled together (#72374) by @hlin99
* [Perf][Model] Ergo: fuse QK-norm, RoPE and KV insert (#72370) by @jeejeelee
* [Rust Frontend] Take tiktoken options from the effective model config (#72366) by @BugenZhao
* [Perf][LoRA] Clear variable-slice LoRA slots once (#72360) by @guan404ming
* [Perf][Spec Decode] Qwen3 DFlash/DSpark draft: fuse QK-norm/RoPE/KV writes (#72349) by @gau-nernst
* [Bugfix][LoRA] Reject tower/connecter LoRA with --mm-encoder-tp-mode data (#72348) by @jeejeelee
* [XPU][CI/UT] Enable callback serialization in test_tp_sp_generation (#72344) by @RyanMa29
* [Bugfix][GDN] Order s_g_cu reads before the next chunk's stores in the CuteDSL O kernel (#72337) by @bastianhagedorn
* [Bugfix][KV Offload] Track shared running T1 prefixes across concurrent requests in ARC (#72328) by @TongLiu678
* [ROCm] Bump AITER to v0.1.31.post1 (#72322) by @josh-schell-amd
* [KV Transfer] Connector-agnostic KV checksums for P/D disaggregation (#72296) by @lhy-loveworld
* [CI] Size torch CPU threads in spawned test children to the CPU quota (#72295) by @ahsan-ca
* [Bugfix][MRV2] Honor DP CUDA graph agreement during redispatch (#72294) by @SherifWaly
* [Rust][Frontend] Match Muse Spark grid-fit ties to the reference (#72275) by @vMaroon
* [CI] Fix DeepSeek-V2-Lite EPLB and >50GB DeepSeek-V4.1 Xet downloads under pod isolation (#72261) by @khluu
* [Bugfix][KV Offload] Direct FS: forget failed loads and require every rank's file (#72259) by @Ankit1478
* [Perf][Model] Ergo: NVIDIA specialized decode (#72238) by @jeejeelee
* [Bugfix][Multimodal] Validate per-item embedding sizes in chat merge (#72237) by @Xiang-Wang-Panda
* [Rust Frontend] Serve /v1/responses/render (#72236) by @vMaroon
* [Bugfix][ROCm] Octave KV: no scratch in RDNA decode kernels (gfx1151, ROCm 10), test it (#72230) by @JartX
* [Bugfix][Rust Frontend] Replay the assistant refusal field in chat history (#72228) by @Vaibhavtripathi7
* [Bugfix][Multimodal] Normalize negative-stride audio inputs (#72227) by @PRANAV16181
* [Feature] Let models opt into DCP groups spanning KV heads (#72222) by @LUX-ETVERITAS
* [Bugfix][KV Offload] Refresh sliding-window block ids from the scheduler on cache reset (#72220) by @lkhun9311
* [Spec Decode] Add draft temperature scaling (#72219) by @shaunkotek
* [Bugfix][KV Connector][Mooncake] Raise the ZMQ socket limit so many concurrent KV pulls don't fail with EMFILE (#72215) by @whx-sjtu
* [Spec Decode][Nemotron Shortcut] Reuse SDSA indices across MTP drafts (#72213) by @shaunkotek
* [Recipe] Qwen4-35B-A3B: verify RTX PRO 6000 (#72211) by @dkrisman
* [Rust Frontend] Select renderers through a RendererRegistry (#72202) by @BugenZhao
* [Perf][Qwen4Exp] Add SM90 TP=1 skinny GEMM plans for Qwen4-35B-A3B (#72187) by @gau-nernst
* [XPU][CI] Add more case in Intel GPU nightly test (#72179) by @zxd1997066
* [Rust Frontend] Replace the multimodal model tables with a `MultimodalRegistry` (#72174) by @BugenZhao
* [Rust Frontend] Select parsers through a `ModelRegistry` (#72173) by @BugenZhao
* [Rust Frontend] Drop the smg parser comparison from the `vllm-parser` benches (#72172) by @BugenZhao
* [ROCm][Quantization] Run compressed-tensors MXFP4A16 checkpoints weight-only on ROCm (#72165) by @AndreasKaratzas
* [ROCm][Quantization] Add FP8 W8A16 dequant linear kernel for ROCm and CPU (#72164) by @AndreasKaratzas
* [ROCm][Tests] Harden the DSv41 decode kernel tests and run them on MI355 (#72155) by @AndreasKaratzas
* [ROCm][Perf][Qwen4Exp] Add tuned FP8 MoE config for gfx1151 (#72143) by @weimin023
* [PP] Send sequence-parallel shards between stages for DeepSeek-V3.2/V4/V4.1, MiniMax-M3 and Step5 (#72131) by @xsxszab
* [Perf] FlashInferMLA: skip FlashInfer's auto dispatch in eager decode calls (#72126) by @njhill
* [Bugfix][Frontend] Reject `prompt_logprobs` with beam search (#72107) by @orkhan-huseyn
* [Perf][ROCm][Qwen4Exp][4/N] Fused GDN prefill under prefix caching (#72099) by @hongxiayang
* [Refactor][Models] Remove dead code from modeling files (#72092) by @ZJY0516
* [Perf][ROCm] RDNA3 W4A16 MoE: WMMA path for prefill (#72089) by @JartX
* [Qwen4Exp] Support the NVFP4 KV cache for QSA on SM11x-12x (#72087) by @gau-nernst
* [Core][Mamba] Restrict prefix_cache_retention_interval to 0 or None for Mamba models (#72081) by @ZJY0516
* [Perf][Qwen4Exp] Split-K Triton HC down+SiLU for decode batches on SM8x (#72080) by @LDD19
* [Perf][Qwen4Exp] One tile per stream and scalar injection in hc_combine_norm (#72079) by @gau-nernst
* [Bugfix][Multimodal] Apply max_concurrent_reads to the Azure Blob transport (#72077) by @Woolgathererer
* [Docs] Explain how to tune memory settings when the KV cache does not fit (#72072) by @123123213weqw
* [Bugfix][Multimodal] Count the multichannel audio decode in the request budget (#72071) by @Woolgathererer
* [Bugfix][Multimodal][LoRA] Reject encoder CUDA graphs with tower/connector LoRA (#72066) by @shuoyue21
* [ROCm][DSv4.1] Cache compiled launchers in gfx942 large-step MoE (#72065) by @maeehart
* [Rust Frontend] Cut sample logprobs rows to each request's width in the engine-core client (#72059) by @BugenZhao
* [CI] Fix B200 nightly Mooncake PD and Qwen3 EPLB under pod isolation (#72052) by @khluu
* [Bugfix][Rust Frontend] Stop treating an explicit zero repetition_penalty as unset (#72051) by @Woolgathererer
* [Multimodal][CUDA Graph] Add encoder CUDA graph support for Llama-3.1-Nemotron-Nano-VL (#72039) by @arcusbuilds
* [Bugfix][SleepMode] Allocate CPU backups with cudaHostAlloc (#72037) by @matteso1
* [Bugfix][Multimodal] Normalize direct image inputs consistently (#72025) by @Woolgathererer
* [ROCm][Perf][DSv4.1] Faster DSv4.1 mono decode: fp8_e4m3 KV, merged K2+K1, K2 seam, DSpark draft fusions, step glue and fused LM head (#72023) by @Fangzhou-Ai
* [Perf] TritonMLA: allocate decode outputs with torch.empty (#72020) by @njhill
* [Bugfix] Nemotron VL: build the vision final LayerNorm when the config enables it (#72008) by @askliar
* [Recipe] Qwen4-35B-A3B: verify B200 (#72007) by @notch776
* [Bugfix][Qwen4Exp] Pass quant_config to the MTP lm_head (#71999) by @kirillbilchenko
* [XPU][CI] Patch only get_device_capability in MLA FA4 prefill warmup test (#71993) by @chaojun-zhang
* [Perf][ROCm][Qwen4Exp][3/N] No Triton JIT during serving for GDN state gather/scatter and QSA index expand (#71992) by @hongxiayang
* [ROCm][Test] Allow one e4m3 step in the MLA RoPE fused fp8 cache check (#71986) by @AndreasKaratzas
* [Perf][Qwen4Exp] Add SM121 TP=1 and TP=2 skinny GEMM plans for Qwen4-35B-A3B (#71974) by @TimRen01
* [Perf][ROCm][Qwen4Exp][2/N] --monokernel: Qwen4-35B-A3B decode and MTP verify steps as persistent FlyDSL launches (#71973) by @hongxiayang
* [CI][ROCm] Run the watermarking e2e and compatibility tests on AMD (#71971) by @AndreasKaratzas
* [Bugfix][ROCm][Qwen4Exp][1/N] MTP draft inherits the target's --quantization-config (#71967) by @hongxiayang
* [Bugfix] Honor --disable-custom-all-reduce in MiniMax fused MoE finalize (#71959) by @matteso1
* [CI][ROCm] Spawn the HiSparse E2E tests on ROCm (#71949) by @AndreasKaratzas
* [PP] Unify intermediate tensor specs across the model runner and transports (#71947) by @xsxszab
* [CI] Fix flaky test_add_lora on ROCm by measuring the preloaded run more than once (#71941) by @djramic
* [XPU][Qwen4] NVFP4 KV cache, BLOCK_N 8 QSA launch config, pinned PLE and bf16 KV fixes, kernel tests (#71939) by @afierka-intel
* [EC] Request-level capacity admission for ECCPUConnector consumers (#71936) by @grYe99
* [Bugfix][KV Offload] Drop the retained key when a promotion's chunk release is deferred (#71923) by @Ankit1478
* [Perf][Inkling2] Use head-tail block distribution and _tanh_approx in _blend_rms_norm_kernel (2-3% E2E gains on Inkling2 Mini on B200) (#71920) by @rwtarpit
* [Bugfix][CI] Exclude Pixtral image layout tokens from the multimodal PPL (#71915) by @mirza-halilcevic
* [Perf][Qwen4Exp] Use the Triton HC up+gate-mix kernel on SM8x from 32 tokens (#71906) by @LDD19
* [Perf][KV Offload] Stop the stale SWA block scan at the offload limit (#71901) by @vMaroon
* [ROCm][CI] Run the MXFP4 null-activation online test on the AITER Triton backend (#71892) by @stefankoncarevic
* [CI] Spawn LoRA test processes to avoid inherited CUDA caches (#71890) by @hlin99
* [Bugfix] Fix NUMA bindings for external-LB child servers (#71886) by @elvircrn
* [Refactor] Remove dead code in models (#71884) by @yewentao256
* [Bugfix][LoRA] Fix embedding adapter routing for Transformers inputs (#71881) by @waizuichougou
* [CI] Fix flaky encoder CUDA graph check in the Mooncake EC E2E test (#71880) by @gchinora
* [Perf][Qwen4Exp] Optimize SM100 decode hc_down_silu PDL prefetch and H=2048 skinny GEMM plans (#71876) by @LiRunGuo
* [Quantization] ModelOpt: W8A16_FP8, FP8 weights with 16-bit activations (#71875) by @askliar
* [Spec Decode] DFlash: no KV slot for a query position past the context limit (#71874) by @askliar
* [Model] Nemotron VL: load quantized vision tower and projector (#71870) by @askliar
* [Perf][Qwen4Exp] Add SM120 low-latency skinny GEMM plans and lm_head padding (#71869) by @hyudryu
* [Dependency] Bump flashinfer-python to 0.7.6.post1 to restore SM90 AOT MoE on H100 (#71868) by @khluu
* [Qwen4][XPU] Enable Qwen4 MoE (#71866) by @hlin99
* [KV Connector] Add opt-in canonical_kv to SimpleCPUOffloadConnector (#71862) by @whx-sjtu
* [CI] Fix silently skipped Buildkite jobs and right-size mithril-h100-pool steps (#71856) by @ZJY0516
* [Bugfix][CI] Fix CPU Voxtral abort and MI300 RoPE lowering test (#71854) by @hmellor
* [Model] Count Qwen3-VL video patches with the HF video processor (#71853) by @hmellor
* [Bugfix] Resolve --max-model-len auto when the config has no length key (#71852) by @hungnnvidia
* [Bugfix][RL] Lift and restore extensible KV cache allocator cap in release_physical/recommit (#71851) by @aoshen02
* [Misc] Raise the minimum Transformers version to 5.18.0 (#71846) by @hmellor
* [Doc][AMD] Add Kimi-K3.1-Pro MoRI P/D recipe (#71832) by @YukioZzz
* [Rust Frontend] Strip Claude Code billing header from system messages (#71828) by @vMaroon
* [CI] Bump Transformers version to 5.26.0 (#71824) by @hmellor
* [Recipe] Add HY4 MXFP4 deployment recipe (#71822) by @jeejeelee
* [LoRA][Perf] Use grouped LoRA for DeepSeek-V4 wo_a (#71819) by @linitra24
* [Kernel] Update DeepGEMM commit (#71810) by @sawsa307
* [RL] Add an inproc weight transfer backend for in-process trainers (#71809) by @hao-aaron
* [Recipe][ROCm] MiniMax-M3.1-Flash: MI355X PD with native NVFP4 MoE decode (#71808) by @sshlyapn
* [Rust Frontend][gRPC] Remove the Render service (#71801) by @chenzl25
* [Rust Frontend] Match delimited reasoning delimiters as tokens in the output grammar (#71799) by @BugenZhao
* [Rust Frontend] Force Qwen Coder family tool-call markers as tokens in the output grammar (#71798) by @BugenZhao
* [Recipe] Kimi-K3.1-Pro: B200 AgentX preset, align with InferenceX#5279 (#71796) by @abmfy
* [Rust Frontend] Create KV connector and `vllm:kv_block_*` series at startup like Python (#71793) by @BugenZhao
* [CI][ROCm] Run Inkling 2 tests from the repository root (#71792) by @jeejeelee
* [Perf][Qwen4Exp] Use the small-M HC up/gate/mix kernel on SM120 (#71783) by @beanscrack
* [Rust Frontend] Refresh `rust/AGENTS.md` with renderer, parser, and model-support conventions (#71777) by @BugenZhao
* [XPU][CI] Only import ROCm platform on ROCm in DSpark SWA metadata test (#71764) by @zhenwei-intel
* [Recipe] Qwen4-35B-A3B: add DGX Spark (GB10) (#71760) by @kihan-lee
* [Bugfix][Qwen4Exp] Reject the FP8 QSA indexer cache below SM89 (#71748) by @LDD19
* [MM] Support mm_device_do_normalize for Idefics3 (#71746) by @guan404ming
* [Recipe] Enable Qwen4-35B-A3B FP8 on M890 (#71741) by @JiayiYan2001
* [Recipe] Add Qwen4-35B-A3B (#71737) by @gau-nernst
* [LoRA] Support language-backbone LoRA for LFM3-VL (#71736) by @linitra24
* [Bugfix][Compile] Patch backend empty_cache in CUDAGraphWrapper when gc_disable=True (#71735) by @zhenwei-intel
* [Perf][Frontend] Encode Cohere base64 embeddings directly from tensors (#71734) by @Chenlitao1e
* [XPU][CI/Release] Remove find-links for vllm-xpu-kernels (#71720) by @RyanMa29
* [Perf][MoE] Route 256-expert top-8 biased sigmoid with muse_spark_routing (#71718) by @sawsa307
* [Perf][MRV2] Read grammar bitmasks over UVA (#71717) by @njhill
* [Bugfix][Rust Frontend] Default omitted repetition_detection fields (#71714) by @Heman10x-NGU
* [Rust Frontend] Accept null disable_parallel_tool_use on /v1/messages (#71713) by @Heman10x-NGU
* [Model] Support Sirocco-ASR-v1 checkpoints in Cohere ASR (#71707) by @yassienashrafwasfy
* [ROCm][CI] Add GPQA eval entries for gfx1151 (Strix Halo) and gfx1201 (R9700/Navi48) (#71689) by @aarushjain29
* [NIXL][PP] Allow Mamba/SSM hybrids under PP in pull mode (#71685) by @xsxszab
* [ROCm] DSv4.1 mono: merge K2(l) + K1(l+1) at TP4 (#71677) by @okorzh-amd
* [Rust Frontend] Support repetition detection over gRPC (#71663) by @pupeno
* [KV Offload] Drain a finished request's unstored tail (#71660) by @orozery
* [Model] Add Qwen4 MoE (#71659) by @gau-nernst
* [Bugfix][ToolParser] Deduplicate Kimi K3 tool arguments (#71657) by @SherifWaly
* [Bugfix][Rust Frontend] Keep explicit zero penalties over gRPC (#71653) by @shimib
* [KV Offload][Tiering] Add Azure Blob backend to object storage tier (#71646) by @kk-src
* [CI/Build] Drop nixl-cu12 from CUDA 13 release images; verify KV connectors on aarch64/nightly images (#71639) by @johncalesp
* [MM] Support mm_device_do_normalize for the rest of the Qwen-VL family (#71637) by @guan404ming
* [Rust Frontend] Support logprobs and prompt logprobs in GrpcLlm (#71631) by @hickeyma
* [Rust Frontend] Forward structured outputs and stream_interval in GrpcLlm (#71624) by @hickeyma
* [MoE oracle][2/N] Move generic MXFP4 weight conversion onto the experts classes (#71619) by @R3hankhan123
* [Model] Add OmniEVIE-4B support (#71616) by @vcdlk
* [CI][ROCm] Fill the model info cache in the background at AMD job start (#71613) by @stefankoncarevic
* [MM] Support mm_device_do_normalize for DeepSeek-OCR (#71612) by @guan404ming
* [Bugfix][Hy4] Fix PP buffer slicing for M-RoPE positions (#71603) by @anolbn
* [Rust Frontend][gRPC] Let the worker match stop strings for GrpcLlm (#71599) by @chenzl25
* [CI] Require schemathesis 4.27.5 so the schema test keeps streamed line separators in one SSE event (#71593) by @bogdan-petkovic
* [ROCm][Perf][DSv4.1] DSpark context KV: one stacked WKV GEMM and a KV-only insert (#71581) by @shen-shanshan
* [Spec Decode][PCP] Support DFlash and DFlash2 with PCP (#71571) by @wangyicong52
* [Misc][AuxOutput] Warn when missing routed experts refuse KV connector hits (#71566) by @aoshen02
* [Perf][Model Loader] Enable direct weight reload by default in VLLM_RELOAD_MODE=auto (#71565) by @aoshen02
* [Bugfix][Multimodal] Qwen3-VL dummy video and GLM4.1V test: count padded frames in the transformers video budget (#71561) by @ydshieh
* [ROCm][Perf][DSv4.1] Build the SWA decode metadata in one or two launches at any batch size on gfx950 (#71560) by @shen-shanshan
* [Feature][Model] Add ordered Nemotron Shortcut expert sums (#71555) by @TomerBN-Nvidia
* [Feature][PCP] Enable multimodal PCP for Kimi-VL and Kimi-K2.5/K2.6 (#71552) by @wangyicong52
* [Bugfix][Model] Allow bucketed Nemotron Shortcut sparse refits (#71546) by @TomerBN-Nvidia
* [Bugfix][Model Loader] Allow draft-only reloads with shared weights (#71542) by @TomerBN-Nvidia
* [Bugfix][Model] Preserve Nemotron Shortcut MXFP8 scale addresses (#71541) by @TomerBN-Nvidia
* [Bugfix][Model] Track Nemotron Shortcut expert refits (#71540) by @TomerBN-Nvidia
* [CI][Rust Frontend] Run more Python server tests against the Rust frontend (#71534) by @BugenZhao
* [Rust Frontend][gRPC] Report prompt cache counts on the prompt frame (#71527) by @chenzl25
* [ROCm][Perf][DSv4.1] Use MHCPostOp for the DSpark draft's last post-mix (#71525) by @shen-shanshan
* [Rust Frontend] Resolve Hub model files per file over partial HF caches (#71519) by @BugenZhao
* [CI][XPU] Re-enable test_speculators_correctness.py in Intel CI (#71508) by @zhenwei-intel
* [CI] Fix B200 nightly MoE evals: NVSHMEM env for DeepEP-LL and DeepSeek-V4-Flash startup wait (#71504) by @csahithi
* [Bugfix][EC] Stop the idle ECMooncake control client from busy-polling (#71497) by @csahithi
* [Perf][KV Offload] Build offload keys on demand (#71493) by @Etelis
* [XPU][UT] Use current_platform.device_type in single_pp_stage_test_worker (#71491) by @ZhouXiaoya25
* [XPU][UT] Tolerate top-k near-ties in test_fp32_cache_state (#71475) by @ZhouXiaoya25
* [CI][ROCm] Use amd-smi instead of rocm-smi in CI scripts and collect_env (#71470) by @AndreasKaratzas
* [Kimi-Linear/K3][XPU] Isolate Kimi implementations from ROCm (#71469) by @hlin99
* [XPU][CI] Add retry for flaky jobs and remove VLLM_DISABLE_COMPILE_CACHE=1 (#71457) by @zxd1997066
* [Build] Make SM107-only builds work on Rubin (#71444) by @tlrmchlsmth
* [LoRA][MoE] Drop the unused lora_base_layer_prefix from RoutedExperts (#71439) by @hao-aaron
* [Refactor][MoE] Use FlashInfer's public expert-weight accessor (#71431) by @akaashrp
* [Spec Decode] Build LiLiCorr inference buffers in the post-load hook (#71425) by @hao-aaron
* [Bugfix][Spec Decode] Build FULL-replay draft metadata for the captured max_seq_len (#71416) by @MatthewBonanni
* [ROCm][Perf] Add quantized FlyDSL all-reduce for large eager TP collectives (#71402) by @mpashkovskii
* [ROCm][Bugfix] Stop probing Mooncake EP on ROCm and shorten optional-import warnings (#71398) by @afriedri-amd
* [MM] Support mm_device_do_normalize for ColQwen3 (#71390) by @guan404ming
* [KV Offload] Reserve a committed load with pins until it is read (#71363) by @orozery
* [KV Offload] Commit hits with pending chunks instead of deferring the lookup (#71362) by @orozery
* [Model] Gemma4: choose per-layer multimodal-prefix attention at construction (#71351) by @MatthewBonanni
* [Rust Frontend][Test] Fix intermittent handshake-timeout and pause-wait test failures, speed up grammar replay in CI (#71349) by @BugenZhao
* [Perf][DP] Skip the DP coordinator address wait for IPC sockets (#71341) by @SherifWaly
* [MM] Support mm_device_do_normalize for InternVL (#71335) by @gordan12
* [EPD] Support Llama 4 image metadata-only inputs (#71322) by @Xiang-Wang-Panda
* [Bugfix][Model] Nemotron Shortcut: remove GPU syncs from ragged MTP verify in GDP (#71316) by @roikoren755
* [Perf] Packed varlen audio encoder for fixed-window transformer encoder (GLM-ASR) (#71298) by @Zhang9628
* [Perf][PP] Post the sampled-token receive when it is consumed (#71295) by @mpashkovskii
* [Spec Decode] Enable adaptive verification for HY4 Flash DFly (#71287) by @chaunceyjiang
* [Rust Frontend] Add /v1/messages/render (#71286) by @gcanlin
* [Rust Frontend][gRPC] Add prefix cache reset and profiling Control RPCs (#71259) by @chenzl25
* [ROCm][Bugfix] Keep the amd-kernels serving transient free without the extensible KV cache (#71249) by @shen-shanshan
* [ROCm][Disagg][CI] Add DeepSeek-V4.1-Flash to MoRIIO model catalog (#71246) by @avininjamay8
* [KV Offload] [OBJ] Add Infinia obj-store secondary tier (#71244) by @penghb2025
* [Bugfix][Anthropic] Isolate multimodal cache for token counting (#71234) by @123123213weqw
* [Recipe][ROCm] Add Amazon-FMR/Ergo on AMD Instinct MI350X and MI355X (#71232) by @haic0
* [XPU][CI] Enable more misc jobs on Intel CI (tracing, lm_eval, determinism, examples) (#71229) by @chaojun-zhang
* [EC] Reuse ready producer CPU encodings after GPU cache misses (#71228) by @grYe99
* [XPU][CI/Release] Publish vllm-xpu-kernels wheel and unify xpu index (#71211) by @RyanMa29
* [Spec Decode] Pick Gemma4 MTP KV-sharing targets at model construction (#71205) by @MatthewBonanni
* [KV Connector][Mooncake] Add opt-in canonical_kv for only_restores_canonical_kv (#71196) by @whx-sjtu
* [Bugfix][KV Connector][ROCm] Mooncake: tolerate padded KV storage when picking packed rows (#71195) by @whx-sjtu
* [KV Offload] Honor cpu.invalidate hints in the CPU offloading tier (#71189) by @sssqqeer
* [Bugfix][LoRA] Fix adapter initialization for packed embeddings (#71177) by @YueshenZ
* [Bugfix][ROCm] Keep MoE weight padding across a direct weight reload (#71171) by @amd-fuweiy
* [Bugfix][Multimodal] Gemma 4: accept torch.Tensor videos (#71170) by @ziangit
* [Qwen][GDN] Keep fp32 precision in GDN ReplaySSM with an fp32 SSM state (#71166) by @vadiklyutiy
* [Rust Frontend] Export HiSparseConnector metrics (#71156) by @AdvayMonga
* [Perf][Startup] Warm up each MRV2 CUDA graph regime once (#71152) by @matteso1
* [−1.2 min][CI] Build the arm64 CUDA image with a registry layer cache (#71132) by @latioswang
* [Model] Add Ergo support (#71117) by @sawsa307
* [Bugfix][Multimodal] Keep Kimi tool images in rendered call order (#71107) by @liufangqi
* [ROCm][CI] Run seven MI355 2-GPU steps only on the csrc files they use (#71085) by @ahsan-ca
* [CI][Test] Run the multimodal root tests that no job selects (#71081) by @dev-jin
* [Bugfix][CPU] Fix FP16 GDN prefill crash from CUDA-only state gather/scatter (#71064) by @Rakul-Chauhan
* [Perf][Model] Nemotron Shortcut SDSA: block-outer KV cache (#71062) by @roigarnettNvidia
* [ROCm][Kimi-K3.1] Integrate the MI355X disaggregated inference stack (#71055) by @YukioZzz
* [XPU] bump up auto-round-lib to 0.17.0 (#71046) by @Zhenzhong1
* [Model] Run Jina Embeddings v3 and GTE on the Transformers modeling backend (#71035) by @hmellor
* [Spec Decode][PP] Let models declare the dtype of their aux hidden states (#71024) by @olka-amd
* [Bugfix][Tool Parser] Keep HYV3 parser alive on non-dict tool properties (#71020) by @lidoraz
* [Rust Frontend] Add lossless JSON forms for gRPC `Struct` fields (#71018) by @BugenZhao
* [Core][Mamba] Normalize Mamba block-slot semantics with detached prefill checkpoints (#70994) by @ZJY0516
* [Renderer][Entrypoint] Move merging chat_params defaults into renderer. (#70979) by @noooop
* [Bugfix][Core] Apply backend customize_spec to hybrid MLA page sizing (#70960) by @recky-c
* [Feature][AuxOutput] Allow routed experts with decode context parallelism (#70954) by @SherifWaly
* [Bugfix][EC] Invalidate CPU embeddings on encoder cache reset (#70949) by @furionw
* [3/4][Rust Frontend] Skip media fetch and decode on shm mm cache hits (#70942) by @Isotr0py
* [Bugfix][Hy4] Fix out-of-bounds M-RoPE read while capturing breakable CUDA graphs (#70926) by @AndreasKaratzas
* [Perf][PP] Move sampled-token broadcast to copy engines to avoid SM contention on non-last stages (#70919) by @xsxszab
* [Frontend][Multimodal] Support Azure Blob Storage in features.kwargs_refs (#70913) by @johnsonshi
* [Compile] Fix compile warning `csrc/hy_v4_ihc_kernels.cu` (#70894) by @yewentao256
* [ROCm] Support `nvfp4_per_token` quantization on MI350, used by default for `MiniMaxAI/MiniMaxM3.1-Flash` (#70882) by @fxmarty-amd
* [Bugfix][Frontend] Preserve DP rank in generative scoring and decisions (#70847) by @ultramancode
* [Core][Spec Decode] Allow prefill nodes to skip Mamba speculative blocks (#70829) by @peakcrosser7
* [KV Connector] Update FlexKVConnectorV1 to the current connector API (#70788) by @xuhao77
* [KV Offload] Replace create_store_job with claim_hits for serving tiers (#70760) by @orozery
* [Perf][CPU] Only extract required history suffix in CPUBadWords (#70753) by @QRMM
* [Bugfix][Core] Count the external-hit state block in Mamba's allocation predictor (#70743) by @linxiLIFE
* [Kimi K3][Bugfix] Register the MegaMoE layers with EPLB (#70723) by @mispa-ms
* [Perf][CPU] Save Gated DeltaNet checkpoints during BF16 prefill (#70714) by @Sahil170595
* [Feat] [AMD] dflash2: Fit sliding-window draft pages inside the hybrid page (#70677) by @amd-preetesh
* [MM] Support mm_device_do_normalize for LLaVA (#70649) by @guan404ming
* [ROCm][Bugfix] Keep clamped FP8 MoE off AITER builds that drop swiglu_limit (#70626) by @AndreasKaratzas
* [Bugfix][Transformers backend] Offset positions of RoBERTa-style encoders by their padding_idx (#70577) by @GCSimba
* [Perf][CPU] Add fast path for frequency/presence-only penalties in CPUPenalties (#70576) by @QRMM
* [Bugfix] Clear the pending CUDA/HIP error after a failed host (un)registration (#70550) by @AndreasKaratzas
* [Bugfix][Distributed] Support generic PyTorch streams in PyNccl (#70504) by @Ronald1995
* [Bugfix][Inkling2] Defer same-step prefix hits on short-conv state (#70473) by @devanshi-code18
* [Bugfix][Core] Tag MultiprocExecutor RPCs with call_id to discard stale worker replies (#70454) by @aoshen02
* [Bugfix][Quantization] Keep zero inside the INT4 per-token-head KV cache quantization range (#70427) by @AndreasKaratzas
* [Bugfix][Benchmark] Default --hf-split to train for the conversation HF datasets (#70423) by @zw-g
* [Perf] Tune cooperative TopK SM100/SM90: 8-CTA clusters for 9-15 rows (#70394) by @LopezCastroRoberto
* [Bugfix] Fix DeepEP JIT kernel loading with CUDA 13.5 (#70393) by @johncalesp
* [ROCm][Perf] Fuse GeluAndMul(tanh) with per-token FP8 quantization of the down_proj input (#70311) by @mpashkovskii
* [Refactor][Fast Start] Reorganize preload daemon implementation layout (#70301) by @Isotr0py
* [Bugfix][Benchmark] Preserve structured prompts in custom JSONL datasets (#70276) by @Aureliohehe
* [KV Offload] Carry Request.session_id into ReqContext (#70251) by @evan7ang
* [Bugfix][Scheduler] Free encoder cache hits on zero-token waiting skip (#70242) by @Heman10x-NGU
* [ROCm][Perf] W4A16: per-dtype dense prefill threshold, bf16 from M=65 (#70209) by @zohaibm-amd
* [Perf][Spec Decode] Refill DSpark verification budget after DP sync (#70191) by @wangyicong52
* [CPU][Sampler] Exact C++ top-k/top-p kernel for x86 (#70150) by @bigPYJ1151
* [ROCm][AITER] Support in-place fused add RMSNorm (#70087) by @lunarwhite
* [Bugfix][ROCm] Skip unavailable all-reduce fusion without AITER (#70085) by @lunarwhite
* [KV Offload] Refactor the CPU offload worker behind a per-platform API (#70073) by @orozery
* [KV Offload] Make ReqContext a frozen, call-scoped value (#70048) by @sssqqeer
* [KV Offload] Make OffloadingEvent serializable without ReqContext (#70047) by @sssqqeer
* [Perf][HY4 Flash] Support asynchronous prefetch for Engram lookups (#70039) by @wxsIcey
* [Perf] Qwen3.5: fuse block-FP8 (group-128) input quant into the input RMSNorm (#70028) by @Johnsonms
* [KV Offload] Keep per-request manager state out of ReqContext (#70021) by @sssqqeer
* [Bugfix][Frontend] Fix Responses input imports on older Python 3.11 (#70015) by @14H034160212
* [KV Offload] Initialize Tiering secondary tiers in the background (#69997) by @AmitEtelis
* [ROCm][Bugfix] Use expandable segments under the extensible KV cache's torch memory cap (#69994) by @AndreasKaratzas
* [ROCm][Kernel] Migrate quick reduce to libtorch stable (#69950) by @giuseppegrossi
* [Perf] Run small-M block-FP8 GEMMs on FlashInfer's TRT-LLM kernel on SM100 and SM103 (#69949) by @Johnsonms
* [Bugfix] Fix NVFP4 weight loading under NVIDIA Confidential Computing (#69945) by @dmitryryabkov
* [CPU] Honour a per-group weight in rms_norm (#69938) by @ganeshr10
* [Bugfix] Measure a step of many short prompts when sizing the extensible KV cache (#69927) by @djramic
* [Core][MRV2] Make the step output wait for the drafter on KV producers and receivers (#69905) by @aijanai
* [Bugfix][Core] Track unmaterialized blocks in BlockPool to prevent same-step CoW hazards (#69899) by @ZJY0516
* [Model][HY4 Flash] Load compressed-tensors W4A16 expert shape metadata (#69861) by @123123213weqw
* [XPU] Implement pyzes-based ZesXPUPlatform and enable auto NUMA binding (#69845) by @xinyu-intel
* [ZenCPU][CI] Re-land the zen5 CPU tests as optional steps (#69834) by @Chinmay-Kulkarni-AMD
* [Feature] Report engine idle state with iteration metrics (#69821) by @tedzhouhk
* [MoE][FT] Add --all2all-timeout-seconds to set the all2all GPU kernel timeout (#69792) by @tzulingk
* [Model] Nemotron Shortcut: EVS video token pruning for frames and tubelets (#69772) by @milesial
* [RL] Aux outputs: release the samples that share a cache salt one by one (#69771) by @aoshen02
* [Config] Skip compiler source hashing when compilation is disabled (#69748) by @matteso1
* [ROCm][Perf][MiniMax-M3.1] Mono decode over the NVFP4 K/V and index caches (#69734) by @micah-wil
* [Model] Add NemotronForDecision: bidirectional decision reads, one per question or packed (#69723) by @vanshilshah97
* [ROCm][CI] Add an aiter unified attention decode test mirroring FlashInfer XQA (#69719) by @aarushjain29
* [ROCm][CI] Run aiter unified attention tests on RDNA (#69718) by @aarushjain29
* [Bugfix][Structured Output] Fix outlines regex universal start state check (#69708) by @dundysm
* [ROCm][Perf][gfx942] Use AITER's FlyDSL top-k for DSA indexer decode on gfx942 (#69700) by @xaguilar-amd
* [ROCm][CI] Run the per-PR MI355 8-GPU steps only on the csrc files they use (#69685) by @ahsan-ca
