## Weekly Summary for vllm-project/vllm (2026-12-25)

* [Rust Frontend] Bump llm-multimodal to 2.1.0 (#77711) by @chenzl25
* [Bugfix][AuxOutput] Retry Mooncake -703 (REPLICA_IS_NOT_READY) in get_batch_into_mr (#77691) by @aoshen02
* [Bugfix][Kimi K3] Fix PDL race between the RecoverSSM flush and the KDA verify (#77681) by @gau-nernst
* [Bugfix][Frontend] Reject `<decide_streaming>` in Qwen-Audio-Jev decision requests (#77664) by @HangruiCao2000
* [Docs] Explain spec-driven TP slicing for KV cache transfers (#77603) by @ZJY0516
* [CI][ROCm] Drop the attention backend sweep from online vision scoring tests (#77570) by @djramic
* [Bugfix][CI] Pin Muse-Glimmer PPL reference per platform (#77528) by @stefankoncarevic
* [KV Offload] Check CPU cache capacity before tier lookups (#77508) by @guan404ming
* [Recipe] GLM-5.4: add H200, FP8 default on Hopper, NVFP4 on Blackwell (#77499) by @JaredforReal
* [Metrics][EC] Export filesystem queue pressure and I/O failures for ECTieringConnector (#77497) by @grYe99
* [Bugfix][EC] Write republished GPU encoder outputs through to the filesystem (#77488) by @grYe99
* [CI] Disable transparent huge pages for the Rust frontend in server tests (#77484) by @BugenZhao
* [Bugfix][RL] Align Python /finish_weight_update and /weight_checker null model validation with Rust (#77481) by @Ronald1995
* [Rust Frontend] Match Python on the RL and dev route edge cases (#77472) by @BugenZhao
* [Rust Frontend] Move the RL dev routes into `routes/rl` (#77471) by @BugenZhao
* [Rust Frontend] Parse and print floats in chat templates as Python does (#77466) by @BugenZhao
* [Rust Frontend] Bump `minijinja` to 3.1.0 (#77465) by @BugenZhao
* [Rust Frontend] Report decoded tokens in generate prompt logprobs (#77464) by @BugenZhao
* [Bugfix][Frontend] Emit assistant header for leading system messages in DeepSeek-V4.1 (#77451) by @QwertyJack
* [Rust Frontend][gRPC] Restore engine errors from a remote worker in `GrpcLlm` (#77445) by @BugenZhao
* [CI][CP] Stabilize DeepSeek-V2-Lite context parallel correctness tests (#77428) by @pisceskkk
* [EPLB][HY4] Enable EPLB for HY4 (#77419) by @hlin99
* [Recipe] GLM-5.4: add GB200 (two trays, TP8) (#77418) by @JaredforReal
* [Bugfix][Perf][Kimi K3] Fix the FP8 indexer's key-scale race and speed up the KDA scans (#77413) by @gau-nernst
* [Recipe] GLM-5.4: add MXFP4-FP8 and INT8 on Zhenwu M890 and 810E (#77384) by @JasonTian1996
* [Model] Support HY4.1 Flash (#77374) by @jeejeelee
* [Recipe] Add HY4.1 Flash (#77372) by @jeejeelee
* [Rust Frontend] Return `prompt_text` for renderers that produce token IDs (#77370) by @BugenZhao
* [Bugfix][AuxOutput] Share resolve_lm_head helper for tied, VLM, and PP-missing heads (#77353) by @aoshen02
* [Perf][MoE] Add RTX 4090 BF16 fused MoE configs for Qwen3-30B-A3B, Gemma 4 and Qwen3.5 (TP4) (#77343) by @Xander-cpu17
* [CI][Mistral5] Add a nightly GSM8K eval for Mistral 5 Nano on one B200 (#77340) by @mgoin
* [Bugfix][KV Offload] Guard sliding-window chunks against shorter prefix hits (#77329) by @SergeevVladislav
* [Model] Support Qwen-Audio-3.1-Jev audio decision models on /v1/systemone (#77316) by @HangruiCao2000
* [Bugfix][Spec Decode] Fix adaptive verification startup crash from stale graph rows (#77311) by @cjackal
* [ROCm][Docker] Set CARGO_HTTP_TIMEOUT for Rust builds (#77302) by @sheralskumar
* [KV Offload] Stop probing the running lookup batch after cache reset (#77293) by @sssqqeer
* [Recipe][ROCm] Muse Glimmer 1.5: use AITER attention on AMD (#77283) by @tanpinsiang
* [Bugfix][ROCm] Keep batch lengths when building ROCM_ATTN capture metadata (#77259) by @mirza-halilcevic
* [Feature][RL] Add model selection to finish_weight_update baseline verification (#77253) by @Ronald1995
* [CI][ROCm] Clean up once per file instead of after every test in pooling (#77245) by @djramic
* [ROCm][Kimi-K3] Pass DSpark aux hidden states across pipeline stages (#77239) by @tjtanaa
* [KV Offload] Test that manager boundary types round-trip through msgpack (#77236) by @sssqqeer
* [Recipes] Add GLM-5.4 (MXFP8) for Blackwell and AMD Instinct MI350X / MI355X (#77221) by @JaredforReal
* [ROCm][Bugfix] Fix Triton MoE warmup for NVFP4 emulation (#77215) by @djramic
* [KV Offload] Skip unused key and spec builds for long prefix loads (#77187) by @guan404ming
* [MM][Perf] Capture exact encoder token budgets for PaddleOCR-VL (#77158) by @DuYves886
* [KV Offload] Refresh reused LRU prefixes in eviction order (#77150) by @guan404ming
* [Bugfix][Test] Match EKA-1's hybrid pattern to the layer count in PP equivalence tests (#77149) by @stefankoncarevic
* [Renderer][Entrypoint] Normalize chat template resolution (#77146) by @noooop
* [Bugfix][PCP][DeepSeek-V4.1] Align sparse SWA decode/prefill split with indexer under PCP (#77145) by @pisceskkk
* [Rust Frontend] Write Harmony assistant history in block order (#77138) by @BugenZhao
* [Recipe] Qwen4-35B-A3B: add official FP8 on Hygon BW1100 144 GB (#77136) by @yiminghub2024
* [Docs][KV Offload] Document the transfer, lookup and tiering metrics (#77133) by @sohom-cs
* [Bugfix][KV Connector] Handle unequal Mamba scratch counts in Mooncake layerwise transfers (#77129) by @yiz-liu
* [Build] Consolidate CUDA and ROCm MoE operators into vllm._C (#77128) by @Harry-Chen
* [CI][Bugfix] Pin block_size in voxtral realtime test for XPU (#77126) by @yisustc
* [3/3][Bugfix][Perf][Blackwell] Fix Zaya SM10x attention mbarrier races and warp-wide mbar_wait (#77118) by @gau-nernst
* [Spec Decode][HY4] Enable adaptive verification for HY4 DFly (#77117) by @hlin99
* [Bugfix][MiniMax-M3] Chunk eager vision tower forward to bound peak activation memory (#77106) by @khluu
* [Rust Frontend] Choose chat content format per message in `auto` mode (#77105) by @BugenZhao
* [Build] Focus Harry Chen’s CODEOWNERS reviews on build and packaging (#77103) by @Harry-Chen
* [Perf][LoRA] Avoid rebuilding the adapter registry for single-ID checks (#77102) by @jiabaoTang
* [Build] Remove unnecessary Torch linkage and consolidate FlashMLA extensions (#77099) by @Harry-Chen
* [Model] Pass embed_tokens prefix to VocabParallelEmbedding across models and MTP heads (#77097) by @wzx0726
* [2/3][Bugfix][Blackwell] Fix 256-col TMEM zero-base trap and missing tcgen05 wait_ld in CuTeDSL kernels (#77095) by @gau-nernst
* [KV Offload] Skip later rank paths after a direct FS miss (#77085) by @guan404ming
* [Bugfix][Kernel] Raise shared memory limit for large top_k_per_row topK (#77076) by @jeejeelee
* [XPU][SP] Move AgGemm/GemmRs to vllm/models/common/ops/xpu (#77075) by @chaojun-zhang
* [Core][Model] Unify custom bidirectional attention ranges via ModelState (#77074) by @Isotr0py
* [1/3][Bugfix][Blackwell] Propagate TMEM base and harden tcgen05 lifecycle across _tcgen05 callers (#77071) by @gau-nernst
* [Rust Frontend][Multimodal] Stamp Muse Spark clips with their source time (#77059) by @chenzl25
* [Bugfix][KV Offload] Store a recomputed suffix after a partial load failure (#77006) by @Alex-ai-future
* [CI][Bugfix] Share the caller stream in SDSA DCP tests (#76994) by @hlin99
* [Kernel][Build] Bump TileLang to 0.1.16 on CUDA (#76969) by @mgoin
* [KV Offload] Reject invalid offload options at startup (#76968) by @guan404ming
* [CI][Bugfix] Fix async KV load failure test after admission change (#76950) by @hmellor
* [CI][Test] Give test_process_exit_from_start's child process time to import vLLM (#76949) by @pdtgct
* [Bugfix][Mistral5] Skip the fused all-reduce wide residual without a shared symmetric-memory fabric (#76948) by @gitbisector
* [Bugfix][Mistral5] Replace B300 MoE tactics that can hang in FlashInfer (#76945) by @mgoin
* [Recipe] Ergo: add the RedHatAI/Ergo-NVFP4 checkpoint (#76939) by @kylesayrs
* [Bugfix][KV Offload] Check capacity for plans that wait on queued promotions (#76928) by @sssqqeer
* [Bugfix][Rust Frontend] Probe typed content in developer messages (#76923) by @EmilienM
* [Bugfix][Distributed] Use one FlashInfer all-reduce workspace per row size (#76901) by @mgoin
* [KV Offload] Discard queued KV lookups on cache reset (#76898) by @guan404ming
* [Build] Consolidate CUDA architecture selection and compilation helpers in cmake/cuda.cmake (#76895) by @Harry-Chen
* [Bugfix][Kernel] Fix width-one Hadacore transforms returning uninitialized values (#76893) by @tlrmchlsmth
* [Perf][GLM-5.3-Flash] Avoid materializing K-pool prefill windows on NVIDIA (#76881) by @zhujiale520
* [KV Offload] Remove key positions from ReqContext (#76877) by @sssqqeer
* [CI] Adjust the Mooncake seeding time limit and disable model share test autotuning (#76874) by @ZJY0516
* [CI][Rust Frontend] Fix flaky handshake, port, pid file and decisions benchmark tests (#76873) by @BugenZhao
* [Build] Trim redundant PTX from Marlin BF16, Hadacore and CUTLASS scaled MM (#76866) by @Harry-Chen
* [Rust Frontend][Multimodal] Replace Qwen3-VL's outer video markers (#76863) by @chenzl25
* [Rust Frontend][Multimodal] Send Pixtral images at their own size (#76862) by @chenzl25
* [Perf][Mistral5] Fuse the TP all-reduce with the wide residual for BF16 streams (#76861) by @mgoin
* [CI] Disable FlashInfer autotuning in the DeepSeek-V4.1 model share test (#76859) by @ZJY0516
* [Spec Decode] Densify small adaptive verification CUDA graphs (#76856) by @hlin99
* [Platform] Expose UVA availability as a platform hook (#76853) by @yzeyu71
* [ROCm] Bump DeepEP to pick up the intranode combine deadlock fix (#76844) by @stefankoncarevic
* [Refactor][Transformers backend] Read `tie_word_embeddings` from the top-level config (#76832) by @lucamotz
* [Attention] Let backends provide their fast prefill backend (#76829) by @R3hankhan123
* [Bugfix][Test] Let the weight transfer reload stub take keyword arguments (#76814) by @stefankoncarevic
* [Rust Frontend][Multimodal] Fill Step3-VL patch windows past the image with black (#76803) by @chenzl25
* [Rust Frontend][Multimodal] Send Qwen2.5-VL the seconds per video grid (#76792) by @chenzl25
* [Bugfix][KV Offload] Report failed KVCR load submissions (#76790) by @Viror-Huang
* [CI][Rust Frontend] Check multimodal inputs against the Python frontend (#76788) by @chenzl25
* [Rust Frontend] Add a `continue_final_message` roundtrip fixture (#76787) by @BugenZhao
* [Bugfix][Multimodal] Recognize CHW uint8 tensors as images (#76768) by @Woolgathererer
* [Rust Frontend][Multimodal] Keep Step3-VL's patch metadata on the CPU (#76767) by @chenzl25
* [Rust Frontend] Ban crypto primitives outside OpenSSL in `deny.toml` (#76728) by @BugenZhao
* [MM] Support mm_device_do_normalize for Isaac (#76726) by @Sh-Gao
* [Bugfix][KV Offload] Anchor DFlash draft lookup at the request end (#76717) by @recutita
* [Core] Simplify prefill progress reporting (#76695) by @njhill
* [Recipe] GLM-5.3: add Hygon Channel INT4 W4A8 on BW1100 (DTK 26.10) (#76688) by @yiminghub2024
* [Rust Frontend][gRPC] Validate data URI media by its header, not a full URL parse (#76673) by @herotai214
* [MM] Support mm_device_do_normalize for Muse Glimmer (#76657) by @subhashpolisetti
* [ROCm][Docker] Bump AMD_KERNELS_TAG to v20261222.00+e6a4e44 (#76654) by @shen-shanshan
* [Bugfix][Transformers backend] Give each image all of its crops (#76641) by @lucamotz
* [Rust Frontend] Drop the duplicate message assembly in `collect_message` (#76638) by @BugenZhao
* [Bugfix][Multimodal] Deinterleave packed audio frames in PyAV decoder (#76635) by @Woolgathererer
* [Perf][Mistral5] FlashInfer MoE tactics for Flash on B200 (#76631) by @mgoin
* [Bugfix][Transformers backend] Refuse layer types that would run as full attention (#76613) by @lucamotz
* [Bugfix][Transformers backend] Load re-saved Sarvam and Param2MoE checkpoints (#76611) by @lucamotz
* [Bugfix][Test] Fix fake kernel in Kimi K3 MLA input quant test (#76609) by @mgoin
* [Bugfix][Kimi K3] Use FlashInfer's warp split-K GEMM instead of a copy (#76602) by @mgoin
* [Perf][Qwen3.5] Quantize MXFP8 inside FlashInfer's fused all-reduce norm (#76590) by @mgoin
* [Bugfix][EC] Free Mooncake receive slots of images the engine caches (#76579) by @subhashpolisetti
* [Perf][Quantization] Fuse activations into Humming's input quantization (#76577) by @mgoin
* [CI] Add a two-node NIXL P/D accuracy test over EFA (#76569) by @Namita-aws
* [Perf][EPLB] Use `cpu_all_reduce_` for the NIXL post-read barrier (#76566) by @tlrmchlsmth
* [Perf] Add SM100 skinny GEMM plans for Muse Spark (#76560) by @xyang16
* [Kernel] Share one support check across the linear kernel selectors (#76558) by @mgoin
* [KV Offload][KV Events] List the blocks of a sliding-window CPU chunk (#76556) by @sohom-cs
* [Frontend] Make `vllm download-kernels` work without a GPU and document it (#76550) by @mgoin
* [Feat][ROCm] Implement get_all_gpu_pci_bus_ids for ROCm platform (#76539) by @rajkiranjoshi
* [Bugfix][Multimodal] Reject reducing audio to more than one channel (#76522) by @YassinNouh21
* [Bugfix][ROCm] Skip requantization sources in MiniMax-M3 gemm route (#76492) by @djramic
* [Kernel] Declare each linear kernel's --linear-backend on the kernel class (#76479) by @mgoin
* [Bugfix][Test] Give the fake worker the model share engine attribute (#76478) by @stefankoncarevic
* [KV Offload] Report keys offered while pending to the cache policy (#76468) by @guan404ming
* [Bugfix][Nemotron Shortcut] Use the aligned block size for the SDSA MTP indexer (#76407) by @roigarnettNvidia
* [Rust Frontend] Write grammar replay snapshots as JSON Lines (#76400) by @BugenZhao
* [CI][Test] Turn off Ray's metrics export in multi_process_parallel clusters (#76349) by @bogdan-petkovic
* [Bugfix][Multimodal] Reject 2-D image arrays instead of splitting them (#76321) by @Woolgathererer
* [Perf][DSv4.1][PCP] Size compressor tail gathers by active segments (#76311) by @wangyicong52
* [Bugfix][KV Offload] Count other plans' unpinned residents in _admit_promotions (#76306) by @ForsakenDelusion
* [Bugfix] Remove `support_torch_compile`'s positional argument check (#76273) by @lucamotz
* [Bugfix][Rust Frontend] Parse Gemma 4 numbers with an exponent (#76272) by @oscar030406
* [Bugfix][CustomOp] Preserve canonical op name in register_oot (#76263) by @kaiw-95
* [Bugfix][KV Offload] Keep serve claims out of store back-pressure (#76257) by @guan404ming
* [MM] Support mm_device_do_normalize for SigLIP2 NaFlex (#76256) by @ys-wu
* [Perf][Kernel] LUT-B SM107: relinquish the TMEM allocation permit right after alloc (#76255) by @Oseltamivir
* [Rust Frontend] Build the Muse output grammar and label Muse commentary (#76246) by @BugenZhao
* [Rust Frontend] Label Responses messages with `phase` and round-trip it (#76245) by @BugenZhao
* [Rust Frontend] Keep the answer constraint on Harmony visible text for every `tool_choice` (#76244) by @BugenZhao
* [Feature][Rust Frontend] Support configurable retries for media URL fetches (#76243) by @bzsuni
* [KV Offload] Share one stored KV event builder across tiers (#76225) by @guan404ming
* [Kernel] Rename IHC ops (#76223) by @jeejeelee
* [Bugfix][Multimodal] Normalize Cohere ASR audio input to mono (#76218) by @Woolgathererer
* [Perf][GDN] Use streaming stores (__stcs) for 16-bit fused MTP state writes (#76217) by @wjinxu
* [CI][XPU] Mock arena host registration directly in shm broadcast tests (#76207) by @chaojun-zhang
* [Bugfix][AuxOutput] Cap per-rank topk_logprobs chunk VRAM for large vocabularies (#76204) by @aoshen02
* [CI][XPU] Fix HiSparse host registration test mocks (#76190) by @hlin99
* [RL][AuxOutput] Drain pending object-store writes on pause, sleep, and checkpoint (#76185) by @aoshen02
* [Bugfix][Utils] Detect cgroup v1 co-mounted cpu,cpuacct and mount-root CPU quotas (#76176) by @htydecode
* [CI][EC] Add ECCPUConnector NIXL P2P integration test to CI (#76175) by @zhenwei-intel
* [Bugfix][KV Offload] Report failed secondary store submissions (#76171) by @Viror-Huang
* [Bugfix][KV Offload] Start the store cursor after own-confirmed offload hits (#76164) by @espace1
* [Rust Frontend] Keep tokenizer-added special tokens when truncating prompts (#76161) by @chenzl25
* [HY4 Flash][EPLB] Support expert load balancing for HY4 Flash (#76153) by @hlin99
* [Model] Honor max_video_tokens in Qwen2-VL memory profiling (#76150) by @CO18326
* [Bugfix][EC] Skip local prompt embeddings in Mooncake consumer waits (#76143) by @BBAAAWWWEEK
* [RL][Model Loader] Allow partial direct-reload weight updates (#76128) by @aoshen02
* [KV Connector][Mooncake] Use spec-driven TP slicing for KV transfers (#76118) by @ZJY0516
* [Quantization][Humming] Support QuantizedActivation fusion for Humming linears and Qwen3.5 norms (#76110) by @gau-nernst
* [Perf][Model] Reduce Muse Glimmer vision peak VRAM by 3.7 GiB via F.rms_norm (#76099) by @gau-nernst
* [Bugfix][Rust Frontend] Bump Tokio to 1.55.0 to prevent ZMQ write stalls (#76092) by @go-bai
* [Perf][KV Offload] Overlap preemption spills with model execution (#76091) by @baichui2
* [Perf][Model] Optimize the Muse Glimmer 1.5 decoder and enable NVFP4 on MI355X (#76086) by @zixi-qi
* [Renderer] Centralize parser management and chat parameter resolution in OnlineRenderer (#76083) by @noooop
* [Recipe][ROCm] DeepSeek-V4.1-Flash: MI355X AgentX DEP8 to 1280 with lpt_2d EPLB and Router 0.1.18.1 (InferenceX #5416) (#76078) by @Fangzhou-Ai
* [Rust Frontend] Register muse_glimmer unified parser (#76077) by @gau-nernst
* [Perf][Mistral5] SM103 Triton tuning, fused routed-expert AR+RMSNorm, and GDP MTP verify glue (#76066) by @NickLucche
* [Bugfix] Accept inference-tensor weights in InterpolatedPosEmbed cache (#76051) by @yunweili3
* [Bugfix][KV Offload] Keep quarantined chunks across a cache reset (#76035) by @guan404ming
* [KV Offload] Remove JobId from the FS thread pool (#76034) by @guan404ming
* [Bugfix][EPD] Declare embedding fields for Muse Glimmer (#76016) by @lly0571
* [Bugfix][KV Offload] Measure promotion latency to completion (#76014) by @guan404ming
* [Test][Config] Add offline test config factories and migrate brittle SimpleNamespace stubs (#76013) by @ziruil-re
* [KV Offload][FS] Publish KV events from direct storage (#75986) by @guan404ming
* [Bugfix][Multimodal] Match Isaac's contiguous M-RoPE sections (#75974) by @Sh-Gao
* [MM] Support mm_device_do_normalize for HyperCLOVA X V2 (#75973) by @GalaxyLu
* [Bugfix][KV Offload] Clear stale async lookups on file cache reset (#75972) by @mikessslx
* [Perf][Model] Limit MoE workspace, keep fusion during offload and simplify GDP and SDSA setup (#75967) by @netanel-haber
* [Recipe] Add RTX 4090 to NVFP4 for Muse-Glimmer-1.5-30B (#75957) by @adamz26
* [Bugfix][KV Offload] Finish stalled KV offload drains (#75956) by @guan404ming
* [Bugfix][EC] Release GPU storage per ECCPU encoder cache entry on eviction (#75950) by @gty111
* [Bugfix][KV Offload] Zero stale R-SWA block ids and fence their pending stores (#75932) by @lkhun9311
* [Recipe] Add RTX 5090 / RTX Pro 6000 and default DGX Spark to NVFP4 for Muse-Glimmer-1.5-30B (#75925) by @gau-nernst
* [CI][Test] Add missing activation clamp field to DeepSeek V4.1 Marlin test config (#75924) by @hlin99
* [Bugfix][LoRA] Fix MoE LoRA on mxfp4 triton and WNA16 triton experts (#75922) by @jeejeelee
* [Perf][KV Offload] Skip the offload commit while GPU blocks cannot hold a readable hit (#75909) by @albertoperdomo2
* [Bugfix][Mistral] Avoid mutating or dumping messages tool_calls in Mistral serving (#75904) by @lesj0610
* [Transformers backend] Fix MLA detection in transformers backend (#75903) by @remi-or
* [Model][Multimodal] Support mm_device_do_normalize for OpenVLA (#75899) by @tryambak2019
* [Recipe] Add meta-models/Muse-Glimmer-1.5-30B (#75897) by @zixi-qi
* [MM] Support mm_device_do_normalize for ColModernVBERT and ColUltraVBERT (#75875) by @ys-wu
* [CI][Test] Add kv_cache_dtype to sparse MLA PCP preallocation test mock (#75858) by @chaojun-zhang
* [Bugfix][Muse Spark] Set _half_elements in AllReduceDualNorm for FlashInfer 0.7.7 (#75857) by @xyang16
* [Perf][MoE] Fuse local FP8 quantization and UE8M0 scatter for DeepGEMM (#75835) by @Heisenberg-Yin
* [Perf][MoE] Count expert tokens with masked bins and one-warp tiles (#75834) by @Heisenberg-Yin
* [Perf][MoE] Compute packed SiLU UE8M0 scales from exponent bits (#75832) by @Heisenberg-Yin
* [Perf][Kernel][DSv4.1] Run the CuTe DSL mHC boundary on SM90 and clean Ampere obsolete kernels  (#75813) by @wtdcode
* [ROCm][MiniMax-M3.1] Add core amd_kernels target routes for single-node TP4/TP1 serving (#75784) by @benenzhu
* [Refactor][Attention] Remove dead code in attention and compilation (#75768) by @ZJY0516
* [ROCm][Docker] Bump AMD_KERNELS_TAG to v20261219.04+092b402 (#75747) by @benenzhu
* [Bugfix][Test] Fix race condition in test_multi_abort by waiting for aborted requests to generate tokens (#75737) by @hlin99
* [Bugfix][Parser] Prevent the Ergo tool grammar from masking a second `<ctrl2>` (#75736) by @TDHSC
* [Feature][Multimodal] Support mm_device_do_normalize for BLIP-2 (#75731) by @nien-hui
* [Bugfix][Model] Fix mixed images and prompt embeddings in Qwen3-VL and Cohere Compass (#75729) by @gty111
* [Refactor] Consolidate leftover pre-MRV2 v1 modules (sample, spec_decode, worker/cp_utils) (#75728) by @njhill
* [Revert] Restore separate GPU/CPU worker utils from #74657 (#75727) by @njhill
* [Bugfix][Core] Unify KV admission and reservation accounting (#75724) by @njhill
* [Bugfix][Test] Inkling 2: compare the SM12x low-latency GEMM with a float32 reference at both shapes (#75723) by @waynehacking8
* [Bugfix][Spec Decode] Mistral 5 MTP: feed the shortcut MoE the pre-attention residual (#75718) by @gitbisector
* [Model] Rename Mistral Large 5 to Mistral 5 (#75716) by @mgoin
* [Docs][Distributed] Explain how PP splits layers and sizes prefill chunks (#75703) by @xsxszab
* [Model] Add Muse Glimmer 1.5 support (#75696) by @ruanslv
* [CI] Fix full-CI image builds with the kernel symbol map on (#75689) by @Thangnguyenvn98
* [Model] Mistral 5 NemoChonk Nano on DGX Spark and RTX Blackwell (#75682) by @mgoin
* [Perf] Add SM90 skinny GEMM plans for Muse Glimmer (#75675) by @xyang16
* [CI][ROCm][DSv4.1] Fix flaky merged-launch check on MI355 with a reproducible top-k (#75666) by @djramic
* [Bugfix][KV Offload] Keep draining after prefixes cascade to secondary tiers (#75630) by @Viror-Huang
* [Perf][MoE][SM12x] Enable cuteDSL ll_fp32w router GEMM on SM12x (#75615) by @pctablet505
* [Core][KVConnector] Migrate SimpleCPUOffload and UMBP off BlockPool (#75614) by @ZJY0516
* [Bugfix][Spec Decode] Avoid a GPU sync when recording early-exit draft counts (#75613) by @Lei9Yang
* [CI][ROCm] Shard the MI355 multimodal PPL group three ways (#75598) by @stefankoncarevic
* [Rust Frontend] Move message tools from `ChatMessage::Developer` to a `ToolDeclaration` variant (#75591) by @BugenZhao
* [MM] Support mm_device_do_normalize for MiniCPM-V 4.6, 4.7 and MiniCPM-OCR (#75585) by @400Ping
* [Model] Remove the remaining GPU<->CPU sync in ERNIE-4.5-VL MoE routing (#75577) by @stefankoncarevic
* [Bugfix][Multimodal] Reject non-uint8 pixels with mm_device_do_normalize (#75564) by @ricky-chaoju
* [Bugfix][RL] Update callers missed by the trainer-managed pause change (#75543) by @csahithi
* [Bugfix][EC] Skip prompt embeddings in CPU encoder cache saves (#75536) by @BBAAAWWWEEK
* [XPU][SP] Probe symmetric memory and fall back from fused all-gather  (#75528) by @chaojun-zhang
* [Renderer][Entrypoint] Separate RawChatParams from ChatParams (#75523) by @noooop
* [Bugfix][Attention] Respect padded KV pages in HPC and TurboQuant (#75522) by @ivanium
* [Bugfix][Rust Frontend] Write no turn for a tools-only developer message in renderers that list tools up front (#75521) by @BugenZhao
* [Bugfix][KV Offload] Fence pending transfers before reusing CPU chunks after reset (#75519) by @baichui2
* [Rust Frontend] Fall back from `reasoning_effort="none"` on models that cannot turn reasoning off (#75518) by @BugenZhao
* [Model][Multimodal] Add mm_device_do_normalize support for Moondream3 (#75516) by @theBestCastle97
* [Bugfix][vLLM IR] Fall back to native RoPE for CPU queries on CUDA (#75498) by @yanbao1217
* [Rust Frontend] Render DeepSeek V4 and V4.1 developer messages as deepseek-recipe does (#75493) by @BugenZhao
* [Rust Frontend] Support `POST /stage_weights` (#75492) by @BugenZhao
* [Recipe] Add PrimeIntellect/INTELLECT-4 (#75484) by @stu-cao
* [Rust Frontend] Name failing sockets and files in startup and loading errors (#75480) by @BugenZhao
* [Bugfix][Rust Frontend] Load tiktoken files with fastokens so long pieces match tiktoken (#75473) by @waynehacking8
* [Feature][KV Offload] Support preemption offload for hybrid Mamba models (#75456) by @guan404ming
* [Bugfix][PCP] Size kernel block tables for rank-local prefill rows (#75453) by @li1how
* [Bugfix][KV Offload] Protect pending shared prefixes during CPU cache drains (#75430) by @guan404ming
* [XPU][CI] Skip NUMA direct-launch test on XPU (#75427) by @chaojun-zhang
* [Bugfix][PCP] Populate positions for sharded dummy prefill batches (#75419) by @pisceskkk
* [Bugfix][KV Cache] Never share warmup KV blocks between cache groups (#75415) by @njhill
* [RL][AuxOutput] Add single-pass multi-field reader read_aux_fields(_batch) (#75410) by @aoshen02
* [Bugfix][SparseMLA] Propagate pcp_partitioned and size _context_lens_cpu for PCP (#75409) by @pisceskkk
* [Recipe][ROCm] Pin Ergo MI355X AgentX to the FP32 ReduceScatter image (#75407) by @chunfangamd
* [Bugfix][Quantization] Honor modules_to_not_convert for MXFP4 MoE layers (#75403) by @jeejeelee
* [CI][XPU] Skip the mxfp4 MLA Triton-route test without a CUDA device (#75401) by @chaojun-zhang
* [Perf][Parser] Stop compiling unused regexes for lexer terminals (#75382) by @mgoin
* [Spec Decode] Allow draft_lm_head_quantization with an fp32 target head (#75378) by @moritzscheele
* [CI] Install the EFA userspace in the CUDA 13 test image (#75371) by @Namita-aws
* [Build][Perf] Compile FlashMLA kernels with `--use_fast_math` (#75355) by @cjackal
* [Bugfix][Qwen4Exp] Don't read the QSA ring from the null block (#75342) by @njhill
* [Bugfix][RL] Resume generation after caller-initiated weight updates in async RLHF example (#75338) by @Concurrensee
* [Bugfix][EC] Keep a failed Mooncake reservation from failing the rest of its batch (#75336) by @subhashpolisetti
* [Rust][Metrics] Decode the CUDA graph runtime mode into an enum (#75333) by @mgoin
* [Spec Decode] Log the mean draft length and document draft_early_exit (#75330) by @tomasruizt
* [Bugfix][Core] Return a retryable error for requests that reach a draining engine (#75328) by @robertgshaw2-redhat
* [Rust Frontend] Match Python's periodic stats log line (#75327) by @mgoin
* [Model] Add Mistral 5 NemoChonk (Nano and Flash) (#75326) by @mgoin
* [ROCm] Refactor and cleanup of torch stable abi migration (#75325) by @giuseppegrossi
* [Bugfix][NIXL] Reject bidirectional KV transfer when use_host_buffer is enabled (#75323) by @arun-khatua
* [Bugfix][CI] Re-pin h2ovl-mississippi-800m PPL reference after #70270 (#75318) by @stefankoncarevic
* [Bugfix][KV Offload] Clear retention tracking and exclude quarantined chunks from CPU stats (#75308) by @Mengmj
* [Bugfix][Kernel] Validate residual and weight shapes in fused_add_rms_norm (#75306) by @Vegetog
* [KV Offload] Pass key positions with the keys to store, load and commit (#75304) by @sssqqeer
* [RL][AuxOutput] Add vocab-parallel top-k logprobs object delivery (return_topk_logprobs) (#75289) by @aoshen02
* [Build] Refactor CUDA architecture selection and require CUDA 12.8+ for source builds (#75285) by @Harry-Chen
* [Bugfix] Resolve MIG devices by UUID instead of by slot index (#75283) by @CO18326
* [Bugfix][Multimodal] Bound video input size (#75282) by @Woolgathererer
* [Bugfix][Transformers backend] Fix placeholder for string-content chat templates (#75281) by @Godmook
* [Docs] Add context parallel architecture design document (#75268) by @pisceskkk
* [CI][CP] Add PR-tier GPU and CPU context parallel tests (#75248) by @pisceskkk
* [Rust Frontend] Declare mid-conversation `additional_tools` at their position (#75246) by @BugenZhao
* [Rust Frontend] Accept `tools` on chat `system` messages (#75245) by @BugenZhao
* [Bugfix][Quantization] Fix Humming WNA16 MoE zero-point repack with one scale group (#75223) by @my-git9
* [Rust Frontend] Sanitize error messages at the HTTP boundary and pass worker errors through gRPC (#75222) by @chenzl25
* [Rust Frontend] Decouple prompt block hashing from engine core request (#75219) by @sagearc
* [Rust Frontend] Bump llm-multimodal to 2.0.2 plus the MiniMax-M3 video fix (#75217) by @chenzl25
* [XPU][Quantization] Support QuantizedActivation in XPUMxFp8LinearKernel (#75209) by @xinyu-intel
* [ROCm][Perf][DSv4.1] Fuse EPLB routes into the amd-kernels router (#75197) by @shen-shanshan
* [MM] Support mm_device_do_normalize for Cohere Compass (#75194) by @ricky-chaoju
* [ROCm][Perf][DSv4.1] Vectorize the MegaMoE EPLB expert placement kernel over top-k (#75188) by @shen-shanshan
* [Bugfix][Multimodal] Enforce VLLM_MAX_EMBED_DECODE_BYTES in embedding payload loaders (#75185) by @Woolgathererer
* [Bugfix][Model] Load Qwen3.5 pooling checkpoints saved by Transformers (#75182) by @nimdrak
* [Model][Perf] Move Bailing V3 to vllm/models and optimize Ling Flash KDA (#75175) by @zexplorerhj
* [KV Connector][Mooncake] Use KVCacheMemory for registration (follow-up to #73203) (#75166) by @xsxszab
* [Bugfix][PP][XPU] Fix PP hang on XPU by posting the sampled-token recv right away (#75165) by @yisustc
* [Rust Frontend] Report ORCA `endpoint-load-metrics` headers (#75160) by @BugenZhao
* [Spec Decode][ROCm][Ergo] Keep the sharded DSpark Markov route under batch-sharded sampling (#75135) by @mawong-amd
* [Bugfix][TieredOffloading][FS] Fix transfer time computation (#75131) by @varun-sundar-rabindranath
* [Quantization][Spec Decode] Fix online fp8_per_channel fallback and lm_head edge cases in drafters (#75120) by @mgoin
* [XPU][Kernel] Add TorchInt4W4A16LinearKernel for --linear-backend=torch (#75111) by @zufangzhu
* [Tests] Add the DecodeNumerics harness: bound a specialized decode by its declared arithmetic, not a hand-picked tolerance (#75083) by @divakar-amd
* [Perf][Kernel] Fixed split-K batch-invariant matmul for decode down/o_proj (#75082) by @HangruiCao2000
* [Bugfix][KV Offload] Preserve per-request counted_keys across CPUOffloadingManager.reset_cache (#75075) by @Young-1231
* [Recipe] Kimi-K3.1-Pro: restore the B300 PD preset to SemiAnalysisAI/InferenceX#5108 (#75066) by @mispa-ms
* [ROCm][Ergo] Support MXFP4 experts on gfx1250 (#75064) by @jpvillam-amd
* [Bugfix][GDN] Stop FlashInfer GDN prefill from leaving NaN in the shared null block (#75056) by @ValeGian
* [Recipe][ROCm] ShardQ on GLM-5.3 (#75046) by @simondanielsson
* [Feature][Spec Decode] Add short-form launch support for LiLiCorr Speculators config-format (#75008) by @fynnsu
* [Core][KV Cache] Delegate placement layout constraints to KVCacheConfigBuilder (#74986) by @Angazenn
* [MM][CG] Support vision encoder CUDA graph for Nemotron-Parse (#74975) by @Lei9Yang
* [MM][CG] Support ViT encoder CUDA Graph for Granite 4 Vision (#74973) by @zhaoyizhang-ai
* [3/N][Fast Start] Synchronize compile caches in engine-to-engine model share (#74968) by @Isotr0py
* [Bugfix][Model] Fix Clef image retries, video sampling and SSM cache dtype (#74967) by @simon-veitner-redhat
* [KV Offload] Report failed loads through block error ids (#74963) by @orozery
* [Test][PCP] Verify Kimi-VL image prefix reuse with APC (#74959) by @JimmyWang6
* [Bugfix][KV Offload][P2P] Give each control connection its own ZMQ routing id (#74946) by @orozery
* [Bugfix][Fast Start] Fix DeepSeek-V4.1 pre-processed weight loading compatibility (#74939) by @Isotr0py
* [XPU][EC] Enable host memory pinning on XPU (#74931) by @zhenwei-intel
* [ROCm][Perf][DSv4.1] Mono: faster TP8 decode layer on gfx942 (MI300X) (#74922) by @amd-Wang-TianLe
* [Refactor][MooncakeConnector] Resolve Mooncake P/D settings once per instance (#74913) by @zhou-yuhan
* [MM][CG] Add encoder CUDA graph support for Isaac (#74911) by @devinhuang2001
* [Multimodal][Deprecation] Deprecate torch.compile for multimodal encoder (#74909) by @Isotr0py
* [Model] Support FP8 indexer in Nemotron Shortcut (#74891) by @roigarnettNvidia
* [KV Connector] MoRIIO WRITE: non-MLA sliding-window groups and D's prefix hit on hybrid models (#74884) by @ChengYM5685
* [MM][CG] Support audio encoder CUDA graph for Qwen2-Audio (#74883) by @Lei9Yang
* [Rust Frontend] Report `output_text` logprobs on the Responses API (#74875) by @BugenZhao
* [Rust Frontend] Attach sampled logprobs to the chat blocks that show each token (#74874) by @BugenZhao
* [Rust Frontend] Carry `DecodedText` through the tool and unified parsers (#74873) by @BugenZhao
* [Bugfix][MoE] Normalize Native B12X W13 weights on each checkpoint load (#74860) by @cjohnston1158
* [Bugfix][EC] Wake ECMooncake ControlClient poller on warm connections (#74832) by @wjinxu
* [KV Connector] MoRIIO WRITE and UMBP: range loads for hybrid KV cache models (#74817) by @ChengYM5685
* [Bugfix] Avoid int32 row-offset overflow in MiniMax-M3 swiglu_oai kernel (#74801) by @hachimitu-6221
* [Perf][GLM-5.3] Enable specialized decode on Hopper, 15.3% E2E Throughput Improvement (#74799) by @yewentao256
* [Bugfix][Qwen4Exp] Serve split-K QSA partials from pre-reserved WorkspaceManager (#74773) by @airbate
* [HiSparse][Qwen4Exp] Give QSA kernels the standard paged inputs under HiSparse (#74770) by @MatthewBonanni
* [Model] Support auxiliary hidden states in Nemotron Shortcut (#74756) by @adamkbaranowski
* [ROCm][Ergo] Ulysses attention on the token-sharded residual stream (#74744) by @cpersson-amd
* [KV Offload][P2P] Pin peer chunks only at fetch (#74689) by @guan404ming
* [Model Loader] Skip target-only checkpoint shards for Qwen4Exp MTP (#74647) by @klamas1
* [KV Offload] Document CPU hint retention and add a default TTL knob (#74639) by @sohom-cs
* [Bugfix][Spec Decode][AuxOutput] Disable aux_output_config for draft runner in VllmConfig (#74617) by @aoshen02
* [Bugfix] Fall back to the default branch when the Hub cannot resolve a revision (#74615) by @bogdan-petkovic
* [Perf][Spec Decode] Price adaptive verification KV reads separately from tokens (#74608) by @fuscof-ibm
* [Benchmark][MooncakeConnector] Support transfer backends and workload profiles for MooncakeConnector bench script (#74606) by @zhou-yuhan
* [Bugfix][Spec Decode] Reject NaN draft logits instead of accepting or collapsing to token 0 (#74588) by @qianlihuang
* [Bugfix][NIXL] Align unsharded SWA blocks in NIXL pull under DCP (#74587) by @qianlihuang
* [Bugfix][KV Offload] Keep a pinned key in its plan when the promotion skips it (#74582) by @sohom-cs
* [Rust Frontend] Align static DP LoRA handling with Python frontend (#74563) by @hlin99
* [Rust Frontend] Add pooling support to engine core client and LLM (#74549) by @chenzl25
* [Multimodal] Default PyNvVideoCodec hw_decoders to the GPU's NVDEC count (#74522) by @brandonpelfrey
* [Model] Support compressed-tensors Ergo checkpoints (RedHatAI/Ergo-NVFP4) (#74510) by @kylesayrs
* [Model] Support Cloudflare/clef-2 on /v1/systemone (#74504) by @cswenor
* [LoRA][Model Loader] Reload LoRA models directly in VLLM_RELOAD_MODE=auto (#74503) by @aoshen02
* [Perf][Model] Reuse vision RoPE tables and rotate Q/K in place for PaddleOCR-VL (#74447) by @DuYves886
* [Bugfix][Distributed] Bound FlashInfer all-reduce rows per input width (#74430) by @milesial
* [Model][Quantization] Support ModelOpt NVFP4 routed experts in Ergo (#74387) by @chadvoegele
* [KV Offload] Pin a request's residents when its promotion claims primary slots (#74367) by @orozery
* [ROCm] Bump AITER to v0.1.32 (#74328) by @afriedri-amd
* [ROCm][gfx1250] rocm attn wmma (#74327) by @danichan-mkm
* [KV Offload] Commit a waiting load plan again instead of re-walking it (#74307) by @orozery
* [Model] Support EAGLE3 speculative decoding for FireRedASR2 (#74274) by @Bany-Zhao
* [Bugfix][Multimodal] Raise ValueError on invalid sampling inputs in dynamic and Clef-Omni video backends (#74273) by @Woolgathererer
* [Quantization] Select the NVFP4 linear kernel by activation key (#74257) by @selimfedakar
* [MM][Perf] Enable encoder CUDA Graphs for PaddleOCR-VL (#74223) by @htydecode
* [Feature][Benchmark] Break down failed bench serve requests by HTTP status (#74205) by @bysdyc
* [KV Offload] Reserve a committed load with pins in the CPU manager (#74198) by @sohom-cs
* [KV Connector][MoRIIO] Optional prefill admission: prefill only after decode allocates (#74184) by @ChengYM5685
* [KV Connector] MoRIIO WRITE and UMBP: load an assigned prompt range for range_aware MultiConnector (#74161) by @ChengYM5685
* [Perf][Kernel] Optimize reshape_and_cache_flash launch config, HND mapping, and FP8 conversion (#74134) by @Thedaiyyds
* [Bugfix] Create sparse-MLA, HiSparse and aux streams outside torch's stream pool (#74126) by @Cecilwang
* [Perf][Qwen 3.5][XPU]  MXFP8 AG+GEMM for residual SP (#74115) by @chaojun-zhang
* [Model] SDSA: indexer cache follows the KV cache dtype; MTP head field (#74061) by @roigarnettNvidia
* [Bugfix][Frontend] Fix Beam parser crash on named custom tool choice (#73973) by @xe69iqjU5D
* [Perf][MoE] Group Nemotron Shortcut BF16 routes for both GEMMs (#73932) by @milesial
* [Bugfix][Model] Drop unused logit_scale scaling in PaliGemma and Gemma3 MM (#73871) by @Banana889
* [Spec Decode][Transformers] Enable local argmax for greedy draft models (#73843) by @tgghzyh
* [Bugfix][Model] Load ColQwen3 projection bias instead of dropping it (#73808) by @Thysrael
* [Bugfix][Transformers backend] Size the M-RoPE position buffer by the model's channel count (#73807) by @ziangit
* [Bugfix][Model] Run Nemotron Colembed with bidirectional attention (#73801) by @Thysrael
* [ROCm][Perf][DSv4.1] Mono: index projections in K1, TP-sharded Markov sampling, TP8 tag-free seam (#73759) by @menghongtao
* [Model] Add EKA-1 (EkaV1ForCausalLM) support (#73742) by @abhik-soket
* [Rust Frontend] Use OpenSSL for prompt-block SHA-256 (#73739) by @tlrmchlsmth
* [Rust Frontend] Use OpenSSL for shared-memory handle authentication (#73738) by @tlrmchlsmth
* [Bugfix][Test][Mooncake] Remove redundant @patch shadowing monkeypatch in unit tests (#73718) by @CAICAIIs
* [ROCm] Lower the extensible KV cache margin floor to 1 GiB (#73673) by @djramic
* [Rust Frontend] Use OpenSSL for API key hashing (#73669) by @tlrmchlsmth
* [Distributed] Auto-enable FlashInfer PCIe IPC all-reduce for small messages on full-P2P PCIe hosts (#73668) by @aagallo
* [ROCm][Perf] Use larger MXFP4 MoE tiles for prefill-sized batches on gfx950 (#73645) by @vllmellm
* [XPU][Bugfix] Fix FlashAttnMLA spec decoding by enabling uniform multi-token paged decode (#73539) by @RyanMa29
* [Docker][Snapshot] Upgrade bundled CRIU from 4.2.1 to 4.3.1 (#73534) by @fuhefei
* [Feature][Batch Invariance] Support all_reduce_batch_invariant fallback on CUDA (#73525) by @brucechen-ux
* [Benchmark] Extract shared random-token and latency-stat helpers (#73454) by @weiwenlan
* [Kernel] Support partial batches in fused SwiGLU FP8 quantization (#73453) by @schopde-nvidia
* [Perf] Use FlashInfer's low-latency MXFP8 GEMM for M <= 8 in the CuTe-DSL linear (#73431) by @Johnsonms
* [Bugfix][MLA] Guard CompressedSlotMappingKernel against writing to reserved null block 0 (#73388) by @zhanglinchen96
* [Test] Handle the E8M0 NaN encoding in the specialized decode reference (#73264) by @islamborghini
* [ROCm][Perf][DSv4.1] Opt-in FP8 target LM head shared with the DSpark (#73133) by @okorzh-amd
* [MM] Support mm_device_do_normalize for LLaVA-OneVision-2, Bee and R-4B (#73127) by @AneeshGidda
* [Bugfix][Inkling2] Rename SM107 expert GEMM kernel keys to the FlashI… (#73119) by @amirkl94
* [Perf] [Qwen 3.5] [XPU] Support sequence parallelism with Fused AG-GEMM/GEMM-RS for MoE (#73110) by @chaojun-zhang
* [Rust Frontend][gRPC] Accept raw media at already-expanded placeholders on Generate (#73097) by @chenzl25
* [ROCm][Perf][Qwen4Exp] QSA sparse attention: stop at the last selected index (#73048) by @bet0x
* [XPU][CI] Expand nightly test coverage for Intel GPUs (#73021) by @zxd1997066
* [CI][Rust Frontend] Triage and enable skipped server tests (#73018) by @BugenZhao
* [XPU] quick fix for mrope (#73011) by @yma11
* [MM] Support mm_device_do_normalize for InternS1 and InternVLForConditionalGeneration (#72993) by @E6B3BD
* [Bugfix] Reuse FlashInfer tuning across launch settings (#72860) by @matteso1
* [KV Offload] Add a prepped multi-peer NIXL copy engine (#72819) by @orozery
* [Bugfix][Frontend] Offload non-streaming chat parsing from the event loop (#72817) by @Viror-Huang
* [MM][CG] Add encoder CUDA graph support for Eagle2.5-VL (#72809) by @ForsakenDelusion
* [Model] Remove BailingMoeForCausalLM (Ling 1.x) (#72793) by @hmellor
* [Bugfix][KV Cache] Write the KV cache sizing warmup's KV to the null block (#72725) by @csahithi
* [Bugfix][Model] Voxtral Realtime: place audio embeddings by is_multimodal (#72689) by @ganeshr10
* [MM] Support mm_device_do_normalize for DeepSeek-OCR-2 (#72680) by @E6B3BD
* [Bugfix][EPLB] Wait for the previous layer's buffer copies before NIXL READs in sync EPLB (#72511) by @sgoshen55
* [Spec Decode] Make DSpark Markov head class overridable (#72467) by @R3hankhan123
* [Attention] Support FP8 queries for sparse MLA prefill (#72447) by @qianlihuang
* [Model][SpecDecode] Enable auxiliary hidden states and DSpark/DFlash speculative decoding for Qwen4Exp (#72364) by @Liuchenbing-2026
* [KV Offload] Export connector and per-tier readiness gauges (#72342) by @sohom-cs
* [Bugfix][Benchmark] Send --chat-template-kwargs to the server on chat backends (#72293) by @beanscrack
* [Bugfix] Accept a dict logging_config in EngineArgs (#72016) by @ankitgala007
* [CI][XPU] Add a pip-compile hook for the XPU KV connector lock (#71983) by @pylaterreur
* [Model][Perf] Support encoder data parallel for Pixtral and Mistral 3+ (#71968) by @subhashpolisetti
* [MoE] Enable EPLB for FlashInfer MegaMoE on SM107 (#71844) by @akaashrp
* [Perf][dsv41] Add native sparse decode for 8, 16, and 32 query heads on SM90 (#71811) by @chaunceyjiang
* [Bugfix][KV Offload] Preserve mixed-width transfer regions in direct filesystem caches (#71800) by @bojiang-li
* [ARM CPU] Optimize MoE combine and update compilation config (#71769) by @sanketkaleoss
* [Bugfix][Model Loader] Don't write CPU offloaded Engram/PLE shards to GPU in fastsafetensors (#71712) by @gvlady-modal
* [Bugfix][EC Connector] Prevent late notifs/ACKs and NIXL releases from corrupting embeddings (#71675) by @omar7550
* [Doc][RL] Clarify rank-local CUDA IPC updates and cross-reference GPUWorker (#71627) by @aoshen02
* [Bugfix] Fix get_device_attribute returning stale cached values (#71609) by @MRmast
* [ROCm][Model] Ergo on MI300X: Model enablement and Recipe (#71315) by @hongxiayang
* [CI/Build] Mirror release images to the Hugging Face container registry (#71253) by @LysandreJik
* [Frontend] Run EngineCore directly in run_headless for single-node DP1 under vllm-rs (#71158) by @matteso1
* [Test][EPLB] Cover the profile-pass hang with an MTP drafter on the last PP stage (#71133) by @yunweili3
* [Perf][MoE] Prefer Humming over Marlin for gpt-oss MXFP4 MoE on SM12x (#71093) by @hclsys
* [Perf][GDN] Slice spec-prefix mixed batches to enable fused MTP decode (#71075) by @wjinxu
* [Feature][LoRA][MoE] Expert LoRA for Humming MoE experts (#71003) by @Abhayrkhot
* [Perf][LoRA] Specialize aligned A loads in fused MoE LoRA (#70898) by @ChenYuHo
* [KV Offload] Store finish-time checkpoints with eager SimpleCPUOffload (#70835) by @SherifWaly
* [Perf][Quantization] Prefer Humming over Marlin for NVFP4 W4A16 on SM121 (#70823) by @hclsys
* [Frontend] Replace VLLM_KEEP_ALIVE_ON_ENGINE_DEATH with --keep-alive-on-engine-death (#70669) by @lidoraz
* [KV Connector][Mooncake] Fix rank-local transfers for multi-component KV caches (#70650) by @LCAIZJ
* [KV Connector][Mooncake] Make Store configuration and initialization extensible (#70562) by @LCAIZJ
* [Perf][Inkling2] Use native MXFP8 for SM12x expert GEMMs (#70465) by @Totoro-qaq
* [Bugfix][Spec Decode] Add barrier to in-place MTP draft-input shift kernels (#70439) by @Ganto12
* [Bugfix][KV Offload] Report failed filesystem stores after a flush (#70282) by @waizuichougou
* [CI/Build] Stamp the vLLM version into the cached vllm-rs instead of relinking (#70218) by @latioswang
* [ROCm][Perf][Qwen4Exp] QSA: FP8 K/V sparse attention launch table for 128-CU gfx950 (MI350P) (#70126) by @mjkvaak-amd
* [Perf][Frontend] Reduce history copies and retention in offline beam search (#70110) by @HaoyangPing0324
* [Models][LoRA] Support Muse Spark packed attention projections (#70094) by @HaoyangPing0324
* [Security] Clear DeepStack scratch before preparing each batch (#70083) by @jperezdealgaba
* [Security] Validate transferred M-RoPE positions (#70082) by @jperezdealgaba
* [Bugfix][Spec Decode] Fix packed_modules_mapping for quantized draft models (#70040) by @kar100ai
* [6/6][CI/Build][Docker] Organize the CUDA Dockerfile into five phases and drop redundant ARGs/ENVs (#69987) by @Thangnguyenvn98
* [5/6][-181M/717M per-commit pull][CI/Build][Docker] Split the CUDA test image into four COPY --link layers (#69986) by @Thangnguyenvn98
* [4/6][-1.7G/10.9G CI test image][CI/Build][Docker] Layer PyTorch, FlashInfer, and runtime deps in vllm-runtime-base (#69985) by @Thangnguyenvn98
* [Perf][KVConnector] Forward-anchored producer send readiness for Mooncake & NIXL Push (#69857) by @wjinxu
* [XPU] add e2e spec decode test for XPU (#69788) by @yma11
* [Kernel][Perf] Inkling2: NVFP4 experts on SM90 DeepGEMM Mega MoE (#69767) by @simon-veitner-redhat
* [Bugfix][Rust Frontend] Accept multimodal parts in Responses function_call_output (#69671) by @leevan
* [GLM 5.3 Flash Perf] TP 8 support for specialized decode kernel on Blackwell, 32.2% E2E Throughput Improvement (#69443) by @yewentao256
* [Fast Start] Support compressed-tensors MXFP8 pre-processed weights (#69429) by @UNIDY2002
* [Bugfix] Fall back from DeepGEMM on SM12x when nvcc is older than 13.0 (#69260) by @kongxinjun
* [Security] Bound Qwen audio preprocessing memory per prompt (#69236) by @jperezdealgaba
* [Bugfix][Quantization] Fix weight-only FP8 lm_head with Humming kernels (#69177) by @14H034160212
* [Bugfix][Attention] TRTLLM prefill with BF16 query and FP8 KV applies k/v scales once (#69049) by @hao-aaron
* [XPU] Accept FLEX_ATTENTION as an explicit attention backend (#69044) by @songhappy
* [Feature][RL] Extend the weight checker to draft models (#68642) by @Ronald1995
* [MoRIIO] Transfer hybrid draft sliding-window KV in READ and WRITE modes (#68621) by @YukioZzz
* [ROCm][PP] MoRI-IO pipeline-parallel transport backend (#68582) by @ChengYM5685
* [Transformers] Use `MMEncoderAttention` for encoders which batch images by `cu_seqlens` (#68530) by @nikhilkulkarni1755
* [Bugfix][Spec Decode] Fail when a Qwen3.5 MTP checkpoint has no mtp.* weights (#68286) by @LantaoJin
* [Feature] Report per-request prefill progress over gRPC (#68044) by @KaisennHu
* [Model] Add Lara Mini support (#67978) by @ValeGian
* [Benchmark] Keep the client prompt length when usage reports zero prompt tokens (#67537) by @dilberx
* [ROCm][Perf][DSv4.1] Compute the indexer head weights inside the MXFP4 Q quant launch (#67368) by @okorzh-amd
* [Bugfix][Model] Fix ERNIE 4.5 VL pipeline startup and visual routing (#67057) by @YueshenZ
* [TPU] Support vllm_jax backend resolution and drop stale tpu-inference pin (#66779) by @meiyeh123
* [CI][XPU] Run Triton unified attention kernel tests on Intel GPU (#66641) by @xuechendi
* [Bugfix][KV Connector] Reconcile local hits when draft attention lags (#66132) by @ygr9237
* [ROCm] Add a FlyDSL MXFP4 linear backend for RDNA4 (#66130) by @big-yellow-duck
* [ROCm][MORI IO] Moriio hybrid load failure (#65923) by @amd-weisun
* [Bugfix] Skip padding rows in dynamic per-tensor FP8 scale (#65734) (#65820) by @bandham-manikanta
* [Quantization] Prefer Humming over Marlin for int4 g128 on SM12x (#65676) by @Totoro-qaq
* [Quantization][MoE] Keep MXFP4 expert scales compressed on B12X (#65240) by @kirillbilchenko
* [Bugfix][MoE] Use the prepared b12x API for compact N64 W4A8 MXFP4 experts (#65233) by @kirillbilchenko
* [Bugfix] Require mistral-common 1.13.1 for `developer` role support (#64861) by @Shawnsuun
* [MM][CG] Support ViT full CUDA graph for Intern-S1 (#64634) by @Baiiiiiiiiii
