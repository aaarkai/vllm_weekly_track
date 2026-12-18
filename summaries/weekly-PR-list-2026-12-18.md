## Weekly Summary for vllm-project/vllm (2026-12-18)

* [Recipe][ROCm] Pin Ergo MI355X AgentX to the FP32 ReduceScatter image (#75407) by @chunfangamd
* [Bugfix][Quantization] Honor modules_to_not_convert for MXFP4 MoE layers (#75403) by @jeejeelee
* [Recipe][ROCm] Ergo MI355X AgentX: add the one-hour InferenceX results of #5737 (#75374) by @Fangzhou-Ai
* [Recipe][ROCm] Ergo MI355X AgentX: image 601890f5, sharded prefill options, per-point retune (#75370) by @Fangzhou-Ai
* [ROCm][CI] Stub num_heads in the merged-cache sparse MLA test (#75343) by @djramic
* [Bugfix][Qwen4Exp] Don't read the QSA ring from the null block (#75342) by @njhill
* [Bugfix][EC] Keep a failed Mooncake reservation from failing the rest of its batch (#75336) by @subhashpolisetti
* [Spec Decode] Log the mean draft length and document draft_early_exit (#75330) by @tomasruizt
* [Rust Frontend] Match Python's periodic stats log line (#75327) by @mgoin
* [Bugfix][CI] Re-pin h2ovl-mississippi-800m PPL reference after #70270 (#75318) by @stefankoncarevic
* [Bugfix][Kernel] Validate residual and weight shapes in fused_add_rms_norm (#75306) by @Vegetog
* [Bugfix][MM] Compute the Qianfan-OCR hf_ppl on the single tile vLLM scores (#75298) by @stefankoncarevic
* [RL][AuxOutput] Add vocab-parallel top-k logprobs object delivery (return_topk_logprobs) (#75289) by @aoshen02
* [Bugfix][CI] Fix CPU-Qwen4Exp Model Tests (#75287) by @bigPYJ1151
* [ROCm][CI] Run the Muse Glimmer sandwich norm fusion test on MI355 (#75284) by @mirza-halilcevic
* [ROCm][CI] Lower the (MI300) PyTorch Compilation Passes timeout to 45 min (#75280) by @mirza-halilcevic
* [Bugfix][Model] Remove GPU<->CPU syncs in ERNIE-4.5-VL (#75270) by @stefankoncarevic
* [Bugfix][Model] ZAYA: match the fused CCA projection in compressed-tensors checkpoints (#75266) by @kylesayrs
* [Model] Nemotron Shortcut: declare the GDP conv state's parts for heterogeneous-TP KV transfer (#75264) by @i-goldberg
* [Bugfix][KV Offload] Preserve replacement chunks on request invalidation (#75262) by @guan404ming
* [Refactor][PCP] Keep sampling metadata on the global batch (#75226) by @chaunceyjiang
* [Bugfix][KV Offload] Keep a drained request's reused prefix in the CPU tier (#75225) by @Ankit1478
* [CI][ROCm] Clean up once per file instead of after every test in model_executor (#75221) by @stefankoncarevic
* Fix/GitHub markdown image rendering (#75218) by @neweyes
* [XPU][Quantization] Support QuantizedActivation in XPUMxFp8LinearKernel (#75209) by @xinyu-intel
* [Rust Frontend] Export `MooncakePullConnector` transfer metrics (#75206) by @BugenZhao
* [Rust Frontend] List developer-message tools in the Qwen4 prompt (#75205) by @BugenZhao
* [Rust Frontend] Accept `agent_message` input items in the Responses API (#75204) by @BugenZhao
* [Rust Frontend] Score `/generative_scoring` labels by ID without top-k `logprobs` (#75203) by @BugenZhao
* [Rust Frontend] Kimi K3: omit null `parameters` from the tool declaration (#75202) by @BugenZhao
* [MM] Support mm_device_do_normalize for Cohere Compass (#75194) by @ricky-chaoju
* [Rust Frontend] Merge consecutive Kimi K3 text parts before encoding (#75187) by @BugenZhao
* [XPU][CI] Run Multi-Modal Models (Standard) 4 on 24 GB+ Intel CI agents (#75174) by @chaojun-zhang
* [Bugfix][KV Offload] Drop a released plan's queued promotions (#75172) by @orozery
* [Test][AuxOutput] Enable routed expert capture in the default capacity test (#75168) by @Lei9Yang
* [Bugfix][PP][XPU] Fix PP hang on XPU by posting the sampled-token recv right away (#75165) by @yisustc
* [XPU][CI] Persist vLLM assets cache across Intel GPU jobs (#75123) by @zxd1997066
* [Bugfix][Rust Frontend] Preserve integer tool arguments outside the i64 range (#75116) by @DogerW666
* [CI][XPU] Align hardware CI KV cache default exclusion (#75104) by @hlin99
* [Bugfix][KV Connector] Transfer the sliding-window blocks that MTP retains (#75094) by @njhill
* [ROCm][Ergo] Fused-EP prefill MoE with MXFP8 replicated shared expert and configurable FP8-KV prefill query limit (#75090) by @andyluo7
* [Core] Send new requests' block IDs to workers as int32 arrays (#75084) by @njhill
* [Perf][Kernel] Fixed split-K batch-invariant matmul for decode down/o_proj (#75082) by @HangruiCao2000
* [Bugfix][EPLB] Relocate expert when all underfilled GPUs hold target in lpt_2d._plan_layer (#75078) by @shangrilar
* [Recipe] Kimi-K3.1-Pro: add B300 AgentX 1P5D points and aggregated Mooncake preset (#75060) by @hshrivastava-droid
* [Bugfix][KV] use sliding_window_reach in offloading connector (#75058) by @walterbm
* [Bugfix][Multimodal] Disable device normalization for Clipstral (#75014) by @djramic
* [Bugfix][KV Offload] Distinguish metrics from multiple secondary tiers (#75010) by @guan404ming
* [ROCm][CI] Cut redundant cases from the RoPE + KV-cache fusion tests (#74979) by @mirza-halilcevic
* [CI][Tests] Give ShardQ sequence-parallel tests a fixed KV cache size (#74977) by @Thangnguyenvn98
* [CI][Tests] Lower ReplaySSM e2e memory gates from 40 GB to 24 GB (#74976) by @Thangnguyenvn98
* [Rust Frontend] Build the HY tool-call grammar on `output_grammar::arguments` (#74956) by @BugenZhao
* [Rust Frontend] Read an object schema's keys through one `ObjectSchema` view (#74955) by @BugenZhao
* [Bugfix][Rust Frontend] Enable native Harmony parsing for GPT-OSS (#74954) by @hlin99
* [Test] Fix RecoverSSM CUDA graph warmup stream ordering (#74953) by @hlin99
* [Bugfix][Frontend] Preserve DeepSeek V4.1 grounding tokens in replayed tool arguments (#74951) by @BugenZhao
* [CI][ROCm] Clean up once per file instead of after every test in v1/attention (#74949) by @stefankoncarevic
* [Bugfix][MLA] Run the MLA memory profile hooks for DeepSeek-V3.2 (#74935) by @bogdan-petkovic
* [Bugfix][CI] Give the MNNVL reduce-scatter test fixtures the symm_mem_group attribute (#74912) by @stefankoncarevic
* [Bugfix][LoRA] Reject load_inplace on generation requests (#74908) by @jeejeelee
* [Docs] Update context parallel deployment user guide (#74894) by @pisceskkk
* [CI] Raise H200 LM Eval Watermarking timeout to 30 min (#74888) by @matteso1
* [Perf][Spec Decode] Skip unreachable dynamic draft decode CUDA graphs (#74881) by @hello-peter-tang
* [Rust Frontend][gRPC] Wrap SubscribeKvEvents batches in a response message (#74864) by @chenzl25
* [MM] Support mm_device_do_normalize for Granite 4 Vision (#74859) by @ricky-chaoju
* [Frontend] Unify chat template kwargs resolution across entrypoints (#74852) by @noooop
* [Build] Bump humming-kernels to 0.1.21.post1 (#74834) by @mgoin
* [Bugfix][EC] Wake ECMooncake ControlClient poller on warm connections (#74832) by @wjinxu
* [Refacor] MR v2 and dead tests clean up (#74811) by @yewentao256
* [Bugfix][KV Offload] Contain copy errors in the preemption flush and cache reset (#74810) by @subhashpolisetti
* [Recipe][ROCm] DeepSeek-V4.1-Flash: MI355X AgentX presets on the main nightly (InferenceX #5603) (#74797) by @whx-sjtu
* [Bugfix][Kimi K3] Allocate all 12 mbarrier slots in warp-specialized KDA (#74769) by @pkuwangh
* [Recipe] Ergo: add GB300 AgentX TP8/EP8 c1 and Dynamo PD presets (#74768) by @sawsa307
* [CI][XPU] Fix device selection in greedy watermark rejection test (#74765) by @hlin99
* [Perf][Frontend] Cache repeated label tokenization for Liquid d1 (#74760) by @taneem-ibrahim
* [Bugfix][EC] Scope ECCPUConnector tombstones to active in-flight readers (#74753) by @Adiiii-i
* [Recipe][ROCm] Ergo MI355X AgentX: amd_kernels routes + monokernel image (#74750) by @Fangzhou-Ai
* [Perf][Quantization] Resolve Humming linear forward arguments once (#74738) by @mgoin
* [Bugfix][MM] Re-pin the Skywork-R1V PPL without the generation prompt (#74737) by @afriedri-amd
* [ROCm][Build] Compress the octave_rdna4 offload bundles so the release arch check sees every arch (#74733) by @micah-wil
* [Metrics] Export CUDA graph step metrics to Prometheus by default (#74732) by @mgoin
* [CI] Recover stale multi-node Docker networks and raise 2-node timeout (#74731) by @Thangnguyenvn98
* [CI][ROCm] Expect DSpark draft EPLB registration on ROCm (#74725) by @njhill
* [Metrics] Summarize CUDA graph coverage per logging interval (#74715) by @mgoin
* [Multimodal] Reserve PyNvVideoCodec decoder memory for its retained frame batches (#74714) by @brandonpelfrey
* [HiSparse][Qwen4Exp] Support HiSparse with the NVFP4 QSA KV cache (#74707) by @MatthewBonanni
* [Recipe] Offer HiSparse on sparse-attention recipes, sized per GPU for the full context (#74702) by @MatthewBonanni
* [ROCm][Kernel] Migrate RDNA kernels to libtorch stable & remove _rocm_C (#74700) by @giuseppegrossi
* [Bugfix][Nemotron Shortcut] Never return the split MoE finish's input (#74692) by @danielafrimi
* [Bugfix][CPU] Fix int32 overflow in fused MoE expert weight offsets (#74683) by @hearth-stone
* [Bugfix][ROCm][DeepSeek-V4.1] Fix the QX8B scratch test on gfx942 (#74682) by @frida-andersson
* [ROCm][Spec Decode] DFlash/DSpark draft fc column-parallel at TP > 1 (#74677) by @mawong-amd
* [Bugfix][KV Offload] Allow sparse Mamba decode checkpoint offload with speculative decoding (#74672) by @Uki1206
* [Rust Frontend] Send data_parallel_rank from GrpcLlm as gRPC metadata (#74667) by @chenzl25
* [Perf][Model] Start experts after the mixer and batch prefill attention calls (#74666) by @netanel-haber
* [Docs][Watermarking] Clarify the dual-key Gumbel p-value approximation (#74663) by @wufei-png
* [CI][ROCm][DSv4.1] Fix flaky mono decode layers test on MI355 by widening the tie band (#74662) by @djramic
* [Frontend] Keep platform plugins on the Python frontend under auto (#74660) by @belonghim
* [Model][DSv4.1] Restore the stock path on SM90 (#74658) by @wtdcode
* [Refactor] Refactor dupulicate functions (#74657) by @yewentao256
* [Model Loader] Skip target-only checkpoint shards for Qwen4Exp MTP (#74647) by @klamas1
* [Test] Reduce GPU memory pressure in FlexAttention and MXFP4 MoE tests (#74633) by @khluu
* [Docs] Add Qwen3.5-4B and Qwen3-VL-8B-Instruct to batch invariance tested models (#74627) by @Aaaabbabsbsbsbsbs
* [Bugfix][Spec Decode][AuxOutput] Disable aux_output_config for draft runner in VllmConfig (#74617) by @aoshen02
* [Bugfix][Kernel] Skip spilling GDN prefill autotune configs that shrink the KV cache on a cold cache (#74616) by @lesj0610
* [ROCm][Ergo] Shard the residual stream by token across TP for large forwards (#74613) by @mjkvaak-amd
* [Bugfix][Multimodal] Keep the video loader's fps when the processor does not resample (#74611) by @Woolgathererer
* [Perf][LoRA] Enable LoRA dual stream by default for small batches (#74600) by @jeejeelee
* [Test][LoRA] Fix OLMoE base-output expectations with EP disabled  (#74598) by @hlin99
* [Perf][Rust Frontend] Decode byte-level tokens incrementally from their raw bytes (#74580) by @BugenZhao
* [Bugfix][Rust Frontend] Report raw token bytes in chat logprobs (#74579) by @BugenZhao
* [XPU] Integrate optional DeepKLOX op bindings for mHC, sparse MLA, and MXFP4 indexer (#74575) by @xinyu-intel
* [Refactor] Deduplicate fused_eh_norm and sparse indexer helpers (#74574) by @jeejeelee
* [Bugfix][Nemotron Shortcut] Drop the prebuilt launchers' runtime bit checks (#74566) by @danielafrimi
* [Test] Support single-GPU hosts in KV offload and EC tiering tests (#74560) by @camianunez
* [Bugfix][Multimodal] Fix GLM-5.3 incorrect video token budgets for encoder cache profiling (#74551) by @Isotr0py
* [Bugfix][Model] Stage SigLIP2 NaFlex cu_seqlens in pinned memory (#74548) by @csahithi
* [Bugfix][EC] Preserve republished filesystem entries after a read miss (#74540) by @BBAAAWWWEEK
* [Core] Remove evict_first and reuse BlockPool.deprioritize_blocks (#74537) by @ZJY0516
* [Core][KVConnector] Encapsulate KVCacheManager and KVCacheBlocks internals (#74533) by @ZJY0516
* [ROCm][Perf][DSv4.1] Let the DSpark draft MoE layers join EPLB on ROCm (#74531) by @shen-shanshan
* [Multimodal] Default PyNvVideoCodec hw_decoders to the GPU's NVDEC count (#74522) by @brandonpelfrey
* [Rust Frontend] Drop file_serial locks from HF-backed tests (#74521) by @chenzl25
* [Rust Frontend][Perf] Pass a single choice's chunk stream through unmerged (#74520) by @Exusiai101
* [Perf][MoE] Tune BF16 Triton fused MoE for H20 at E=256, N=128 (#74509) by @theBestCastle97
* [ROCm][Ergo] Mono decode megakernel for Ergo on ROCm (--monokernel; by Andy Luo, optimized by Matt Wong) (#74493) by @Fangzhou-Ai
* [Bugfix][Qwen4Exp] Fit the QSA indexer prefill tile to shared memory (#74492) by @cswenor
* [ROCm][Docker] Bump AMD_KERNELS_TAG to v20261214.02+a275fea (#74481) by @andyluo7
* [Feature][DSv4.1] Enable PCP with Mooncake P/D on CUDA (#74478) by @wangyicong52
* [Bugfix][Multimodal] Hash video loader metadata for raw-frame items (#74474) by @Woolgathererer
* [Qwen4] Allow the NVFP4 KV cache for any Qwen4Exp architecture name (#74467) by @lesj0610
* [Recipe][ROCm] Qwen4-35B-A3B: capture prefill CUDA graphs up to 8192 tokens on MI355X (#74463) by @ZhengGong-amd
* [XPU] Remove UVA view workaround for empty/non-pinned tensors (#74462) by @chaojun-zhang
* [Bugfix][Rust Frontend] Bound concurrent multimodal preparation with `--renderer-num-workers` (#74458) by @chenzl25
* [ROCm][Ergo] amd_kernels routes for the Ergo TP8/EP8 serving path (draft) (#74450) by @Fangzhou-Ai
* [Bugfix][Multimodal] Restore video metadata on processor cache misses (#74448) by @Woolgathererer
* [CI] Increase default VLLM_IMAGE_FETCH_TIMEOUT for offline examples (#74438) by @zhenwei-intel
* [CI] Route the Torch stable ABI audit to Kubernetes (#74435) by @Thangnguyenvn98
* [Build] Bump vllm-flash-attn to b995998 (flash-attention#234, #230, #223) and fix the SM90 hd512 combine warmup (#74433) by @gau-nernst
* [Rust Frontend] Bump zeromq to published 0.7.0 (#74432) by @jlwass
* [Frontend] return 422 for bad image url inputs (#74428) by @walterbm
* [Perf][Qwen4Exp] Enable Blackwell FP8 QSA sparse attention and tune Split-K on SM121 (#74416) by @TimRen01
* [Rust Frontend] Export HF3FSKVConnector metrics (#74399) by @subhashpolisetti
* [Bugfix][Batch Invariance] Drop redundant sampler FP32 copy and tighten logprob docs and tests (#74398) by @devanshi-code18
* [KV Offload] Refresh deferred P2P lookups off the scheduler step (#74382) by @orozery
* [Perf] Hierarchical shared-memory + Gloo P2P CPU all-reduce with futex waits (#74376) by @njhill
* [KV Offload] Make tiering lookup read-only and admit promotions against shared primary space (#74371) by @orozery
* [Model] Add RedHat NVFP4 Qwen4 recipe (#74366) by @HDCharles
* [Recipe] Kimi-K3.1-Pro: correct the vLLM version in the GB300 c46 preset note (#74349) by @mispa-ms
* [Misc] Record startup phases with kernel compile and autotune time (#74339) by @mgoin
* [Bugfix][Frontend] Accept `agent_message` input items in the Responses API (#74338) by @albertoperdomo2
* [Recipe] Kimi-K3.1-Pro: move the GB300 AgentX presets to kimi-k31-mc-cu132-d72a8848 (#74330) by @mispa-ms
* [ROCm] Bump AITER to v0.1.32 (#74328) by @afriedri-amd
* [Model] Nemotron Shortcut: support LoRA with BF16 experts (language model only) (#74298) by @danisereb
* [Refactor] Remove multiple dead code in models (#74297) by @yewentao256
* [CI][KV Offload] Fix the FS/obj eviction and restart promotion tests after #73187 (#74295) by @sssqqeer
* [Core] Extract SparseSlidingWindowManager from DFlashSlidingWindowManager (#74292) by @albertoperdomo2
* [Bugfix][Rust Frontend] Decode logprob tokens on the chosen history (#74286) by @BugenZhao
* [Bugfix][Rust Frontend] Release each character a straddling token completes (#74285) by @BugenZhao
* [Bugfix][KV Offload] Count a drain's declines only after a completed transfer (#74283) by @Ankit1478
* [Bugfix][Frontend] Treat null `chat_template_kwargs` as unset on every route (#74281) by @BugenZhao
* [Recipe] DeepSeek-V4.1-Flash: add the 1214 checkpoint as an opt-in variant (#74276) by @esmeetu
* [Bugfix][Multimodal] Raise ValueError on invalid sampling inputs in dynamic and Clef-Omni video backends (#74273) by @Woolgathererer
* [CI] Restore B200 GPU sampling and report HAMi memory per job (#74270) by @khluu
* [CI][XPU] Run EC filesystem tiering with Qwen3-VL-2B (#74265) by @hlin99
* [Rust Frontend] Export `vllm:mm_cache_queries` and `vllm:mm_cache_hits` (#74264) by @BugenZhao
* [Rust Frontend] Export `vllm:kv_offload_hint_actions` (#74263) by @BugenZhao
* [Perf][EPLB] Build the EPLB group's device communicator only for the pynccl EPLB communicator (#74259) by @shen-shanshan
* [Feature][AuxOutput] Return routed experts of MoE layers only with compact_layers (#74255) by @TomerBN-Nvidia
* [Perf][EPLB] Add an lpt-2d policy: decode/prefill two-objective placement with incremental moves (#74254) by @shen-shanshan
* [CI] Default isolated pytest cases to spawn (#74246) by @khluu
* [Bugfix][MoE] Match DeepGEMM workspace sizing to Triton fallback dispatch (#74241) by @Lei9Yang
* [LoRA][Model Loader] Reload LoRA-wrapped models by checkpoint names (#74234) by @jeejeelee
* [Test][Frontend] Cover Matryoshka embeddings with Base64 batches (#74206) by @bysdyc
* [Bugfix] Score explicit labels without requesting top-k logprobs (#74204) by @bzsuni
* [Bugfix][EC] Fix keep-mode pause hang while a queued request holds a CPU entry (#74203) by @subhashpolisetti
* [XPU][Kernel] Enable RowWiseTorchFp8LinearKernel on XPU (#74202) by @zufangzhu
* [Tests][KV Offload] Add cross-TP isolation and eviction/restart promotion tests for FS and obj tiers (#74190) by @Gwatermelon
* [CPU] Support Nemotron 3 Nano Omni (#74172) by @bigPYJ1151
* [Perf][UMBP] Avoid quadratic request ID lookups in build_connector_meta (#74171) by @charxwu
* [Bugfix][Benchmark] Pace bench serve probes from each probe's start (#74170) by @xe69iqjU5D
* [Bugfix][EC] Prevent stale filesystem encoder cache hits after reset (#74150) by @BBAAAWWWEEK
* [2/N][Fast Start][Perf] Overlap model share weight loading with profiling and CUDA graph capture (#74149) by @Isotr0py
* [Docs][KV Transfer] Clarify the block checksum formula and its detection limits (#74148) by @lhy-loveworld
* [Doc] Describe Kanana-2-v-decide as its model card does (#74141) by @zealota
* [Bugfix][Model] Inkling 2: back test_bmm operands like production (#74131) by @gau-nernst
* [Perf][Core][KV Connector] Sort allocated KV blocks in ascending order when KV connector is enabled (#74129) by @caozuoba
* [Rust Frontend] Stream JSON tool names before the arguments key (#74122) by @YukioZzz
* [CI] Release libgomp workers before forking test processes (#74108) by @gau-nernst
* [Bugfix][Mooncake] Preserve lookup hits after a late reply (#74104) by @lhy-loveworld
* [XPU][CI] Use platform sleep-mode allocator in runtime-state test (#74103) by @zhenwei-intel
* [Bugfix] Do not initialize CUDA when importing Qwen3.5 models (#74099) by @wooseok-shin
* [Multimodal] PyNvVideoCodec Update to 3.0.0 and decode videos from memory (#74096) by @brandonpelfrey
* [Bugfix][Kimi-K3] Drop None fields from tools before the checkpoint encoder (#74089) by @ikaadil
* [Bugfix][Kimi-K3] Keep dynamic tools declared on system messages (#74088) by @ikaadil
* [Bugfix][KV Offload] Direct FS: remove a short block file so it is stored again (#74075) by @Wh-tjsxi
* [Perf][Batch Invariance] Keep FlashInfer GDN prefill under batch invariance (#74065) by @devanshi-code18
* [Model] Add Clipstral (#74062) by @NickLucche
* [Bugfix][KV Offload] Address every layer's blocks by its tensor stride (#74055) by @javascript-jones
* [Perf][MoE] Tune FP8 W8A8 Mixtral TP1 on RTX PRO 5000 72GB Blackwell (#74040) by @Lei9Yang
* [KV Offload] Extract _SortedEntries and EvictionIndex from LRUCachePolicy (#74033) by @Huxc2020
* [Test] Check that hybrid models' packed block size hook is used (#74028) by @roigarnettNvidia
* [KV Offload] Add an opt-in store trigger for preemption (#74021) by @baichui2
* [Recipe] Add Hygon BW1100 DCU support for GLM-5.3 (#74011) by @yiminghub2024
* [Bugfix][Pooling] Apply --default-chat-template-kwargs to the Jina reranker instruction (#74008) by @hungnnvidia
* [Build] Override nvidia-cublas to 13.8.2.12 in CUDA 13 Docker images (#73986) by @TomerBN-Nvidia
* [Perf][LoRA][MoE] Size MoE-LoRA kernel configs to the (lora, expert) buckets (#73980) by @jeejeelee
* [Bugfix] Don't scale max_model_len by the factor of proportional RoPE (#73977) by @lucamotz
* [Bugfix][Core] Clip computed block ids by the DCP-scaled block size (#73972) by @nien-hui
* [Quantization] Support compressed-tensors MXFP6 MoE experts via Humming (#73950) by @gau-nernst
* [CI] Limit GPU memory requested by the multimodal OOV logprobs test (#73945) by @gau-nernst
* [Bugfix][RL] Apply weight loader transforms to the incoming weight (#73934) by @hao-aaron
* [Perf][MoE] Skip nonlocal Nemotron Shortcut expert projections (#73933) by @milesial
* [Bugfix] Apply the RoPE scaling factor in proportional RoPE (#73930) by @lucamotz
* [Bugfix][EC] Fix KeyError when a filesystem read lands after an encoder cache reset (#73919) by @Wh-tjsxi
* [Bugfix][MM] Drop the trailing generation prompt from the PPL tests (#73891) by @guan404ming
* [Bugfix][Structured Output] Match bitmask stride to worker on P/D prefill (#73889) by @zozo123
* [Rust Frontend] Allow disabling the multimodal processor cache without SHM (#73885) by @darshpatel1052
* [Bugfix][KV Offload] Don't leave the manager locked after a deferred async load (#73862) by @javascript-jones
* [MM] Support mm_device_do_normalize for Skywork-R1V (#73852) by @Lei9Yang
* [Bugfix][Rust Frontend] Read `process_resident_memory_bytes` from `/proc/self/statm` (#73847) by @BugenZhao
* [Bugfix][CI][Rust Frontend] Fix flaky remote_llm_http_routes_match_local (#73844) by @hickeyma
* [KV Offload] Count CPU-tier KV hint key outcomes (#73835) by @sssqqeer
* [Refactor][Weight Transfer] Use torch.accelerator.current_stream directly (#73834) by @Ronald1995
* [Rust Frontend] Support `tool_addition` in Anthropic Messages (#73833) by @bzsuni
* [Spec Decode] Add use_confidence_head to opt out of the confidence head (#73818) by @fuscof-ibm
* [Bugfix][Model] Construct audio and FOPE layers under no_init_weights (#73815) by @Thysrael
* [Bugfix][Parser] Record quotes as the argument scan's last character (#73813) by @vMaroon
* [Recipes] Drop --trust-remote-code from PaddleOCR-VL recipes (#73811) by @Thysrael
* [Bugfix][Model] Load ColQwen3 projection bias instead of dropping it (#73808) by @Thysrael
* [Bugfix][Frontend] Preserve ec_transfer_params in non-streaming derender responses (#73802) by @jfffyy
* [Model] Add Molmo3 multimodal model support (#73788) by @Isotr0py
* [Bugfix][Model] Initialize marker embeddings for Qwen3.5 encoder-only pruning (#73785) by @zhangyh596
* [Recipe] Qwen4-35B-A3B: note the NVFP4 draft lm_head for RTX PRO 6000 (#73784) by @littlebeanhp
* [Rust Frontend] Support client-executed tool search on `/v1/responses` (#73782) by @BugenZhao
* [Rust Frontend] Write `tool_reference` as schema lines where the model has no native form (#73781) by @BugenZhao
* [Bugfix][Multimodal] Serve LRU cache hits before inserting misses (#73780) by @Woolgathererer
* [Bugfix][Rust Frontend] Answer in-flight `/health_generate` requests before exiting on engine death (#73778) by @BugenZhao
* [Bugfix][KV Offload] Size a drain's partial store by the chunks it may evict (#73777) by @chieh006
* [Bugfix] Parse 2-D audio waveforms as one item (#73775) by @Woolgathererer
* [Bugfix][SleepMode] Isolate post-load runtime state from 'weights' memory pool (#73765) by @aoshen02
* [Bugfix] Hash video decode settings in MediaWithBytes.io_config (#73763) by @Woolgathererer
* [CI][Kernel] Avoid ~70 GiB peak VRAM spike in test_cutlass_mla_decode ref_mla (#73758) by @khluu
* [Spec Decode] Support standalone Cohere DSpark drafts (#73757) by @OussamaZekri-cohere
* [Refactor][KV Connector][Mooncake] Register Store tensors in local layer order (#73753) by @ivanium
* [Bugfix][Parser] Scan JSON-wrapped tool arguments incrementally (#73751) by @vMaroon
* [NIXL] Bump NIXL version to 1.6.0 (#73741) by @ovidiusm
* [CI][ROCm] Spawn engine processes in the AMD V1 Attention steps (#73737) by @stoivonen-amd
* [Bugfix][Spec Decode] Fix refill_draft_budget crash on array batch budgets (#73722) by @njhill
* [Bugfix][MM] Exclude chat turn tokens from the Gemma PPL tests (#73713) by @guan404ming
* [Perf][LoRA] Speed up MoE LoRA alignment and skip non-local experts under EP (#73712) by @jeejeelee
* [Bugfix][Rust Frontend] Serve Qwen2.5-VL checkpoints matched by model type (#73697) by @tatimblin
* [Bugfix][Rust Frontend] Stop auto-selecting nemotron_v3 for any model ID containing "nano" (#73696) by @tatimblin
* [Bugfix][Model] Respect default dtype in XIELU activation (#73693) by @Thysrael
* [CI][ROCm] Allow 1.25% PPL tolerance for Qwen2.5-VL-3B with AITER RMSNorm (#73689) by @stefankoncarevic
* [Bugfix][CI] Pass shared_spec to ErgoMegaMoEExperts in the MegaMoE ReLU² test (#73682) by @stoivonen-amd
* [Bugfix][Transformers] Preserve EAGLE3 auxiliary hidden states (#73681) by @ziruil-re
* [Docker][Bugfix] Bump NCCL_VERSION to 2.32.3 for multi-segment VMM IPC fix (NCCL #2362) (#73672) by @gau-nernst
* [MM] Support mm_device_do_normalize for the SigLIP2 NaFlex family (#73662) by @guan404ming
* [Perf][KV Offload] Index evictable chunks in CPU ARC policy to eliminate O(N) eviction scans (#73611) by @Huxc2020
* [Bugfix][Kernel] Fix TMA and mbarrier synchronization in cooperative_topk (#73607) by @simon-veitner-redhat
* [Bugfix][HiSparse] Keep decode top-k rows across ShardQ's token-sharded call (#73601) by @Ankit1478
* [Rust Frontend] Report no output for echo-only completions like Python (#73591) by @BugenZhao
* [Rust Frontend] Log `/v1/responses` stream output as its frames are sent (#73590) by @BugenZhao
* [Rust Frontend] Export `vllm:kv_offload_dropped_chunks` (#73589) by @BugenZhao
* [Frontend] Add INTELLECT-4 chat rendering and output parsing (#73587) by @stu-cao
* [Recipe] Kimi-K3.1-Pro: follow InferenceX#5466's six-point GB300 set (#73580) by @mispa-ms
* [Rust Frontend] Accept `--tokenizer-mode hy_v4` as the HF renderer (#73571) by @BugenZhao
* [CPU][Attention] Support head_size_v != head_size in CPU_ATTN for MiMo-V2 (#73570) by @bigPYJ1151
* [Bugfix][ROCm][MoRIIO] WRITE: select sliding-window prompt spans with speculative decoding (#73566) by @ChangLi811
* [Model] Ergo: fuse the online MXFP8 shared expert into MegaMoE (#73564) by @jeejeelee
* [MM] Support mm_device_do_normalize for Cosmos3-Edge (#73561) by @yarikama
* [CI][XPU] Spawn the CUDA Event shim test process (#73560) by @hlin99
* [CI][Bugfix] Preserve unsigned KV checksum layer addresses (#73558) by @hlin99
* [CPU][Sampler] Size the top-k/top-p row-pass workspace by the splits in use (#73551) by @ganeshr10
* [Bugfix][Rust Frontend] Leave the prompt out of echoed logprobs with return_token_ids (#73545) by @Woolgathererer
* [Bugfix][Config] Treat draft runner_type as generate in resolve_unchunked_prefill (#73540) by @gau-nernst
* [Recipe] Add Qwen4 SlimQuant W8A8 support on Hygon BW1100 (#73519) by @Cranshine
* [Kernel] Replace gptq_gemm and ExllamaLinearKernel with Humming (#73517) by @yewentao256
* [TieriedOffloading][FS] : Cleanup - Consolidate state   (#73467) by @varun-sundar-rabindranath
* [Bugfix][CI] Stub vllm_config in test_process_input_sockets_waits_for_dp_coordinator_ready (#73461) by @stoivonen-amd
* [Model][Hardware] Qwen4Exp: enable the NVFP4 KV cache on SM80/SM86 (#73459) by @avesed
* [Bugfix][MM] Exclude image layout tokens from the remaining PPL tests (#73442) by @guan404ming
* [Feature][Frontend] Support grammar-based and namespaced custom tools in Python Responses API (#73441) by @yzong-rh
* [Bugfix][EC] Assign distinct ECMooncake control ports to PCP shards (#73439) by @HanHan009527
* [KV Transfer] Keep transfer polling with KV checksums (#73434) by @njhill
* [Model][Spec Decode] ZAYA1.5-8B-Diffusion: single- and double-forward self-speculative decoding (#73426) by @zixi-qi
* [Dependency] Upgrade FlashInfer to 0.7.7 (#73425) by @akshaver
* [Governance] Add @gcanlin to reviewers and CODEOWNERS (#73424) by @gcanlin
* [RL][AuxOutput] Add FIELD_BINDERS registry and hidden_states object delivery (#73414) by @aoshen02
* [RL][AuxOutput] Modularize object store with RDMA MR pipeline, row verification, CP range reads, and metrics (#73413) by @aoshen02
* [Doc] Add tool calling sections for Ergo, DeepSeek-V3.2/V4/V4.1, Kimi-K3 and GLM-5 (#73408) by @xe69iqjU5D
* [Bugfix][MM] Match HF image tiling for Eagle2.5-VL and Llama-Nemotron-Nano-VL (#73407) by @guan404ming
* [Bugfix][Core] Evict uncomputed cached blocks on same-step priority preemption (#73405) by @TongLiu678
* [Bugfix][Frontend] Keep the DP rank on Whisper temperature fallback requests (#73394) by @dundysm
* [Bugfix][Scheduler] Preserve encoder budget refunds on preemption (#73393) by @Lodpixel
* [Doc] Document peer-to-peer weight loading and RL rollout fault tolerance (#73389) by @aoshen02
* [MM] Support mm_device_do_normalize for Step-VL family (#73383) by @Lei9Yang
* [CI][CPU] Avoid deferred PP sampled-token broadcast deadlocks (#73381) by @hlin99
* [KV Offload] Count CPU-tier KV hint action outcomes (#73369) by @evan7ang
* [Bugfix][PCP] Partition MRV2 memory profile by moe_gathers_tokens (#73357) by @jianzs
* [Bugfix][KV Offload] Release prior pending commit when lookup returns zero hits (#73351) by @TongLiu678
* [Docs] Add Phi-4-mini to batch invariance tested models (#73345) by @Ocean3tar
* [Bugfix][KV Offload] Release NIXL OBJ handles and fail job on submission exception (#73333) by @TongLiu678
* [Deprecation] Deprecate LLM(chat_template=...) in favor of ChatTemplateConfig (#73329) by @noooop
* [KV Cache] Revert #67941: refuse mixed page sizes in a multi-group layer-compact layout (#73321) by @roigarnettNvidia
* [MM] Support mm_device_do_normalize for ERNIE-4.5-VL (#73308) by @Lei9Yang
* [MM] Support mm_device_do_normalize for Llama 4 (#73302) by @ricky-chaoju
* [Fast Start][1/N] Support direct engine-to-engine model share (#73272) by @Isotr0py
* [Perf][RL] Support LoadPlan in-place GPU scatter for sparse_nccl weight transfer (#73265) by @zqc214
* [ROCm][Perf] Handle missing memory-side cache in skinny GEMM guard (#73256) by @LiRunGuo
* [Bugfix][Batch Invariance] Make the early-return FP32 logits contiguous (#73249) by @Mazukiri
* [Bugfix][KV Offload] Match HiSparse's KV layout for non-MLA models in OffloadingConnector (#73213) by @javascript-jones
* [KVConnector] Fix hybrid MLA cache sharing across PCP and DCP (#73209) by @hj-mistral
* [Refactor][KV Connector] Use KV cache placement and registration ranges from core (#73203) by @xsxszab
* [MoE] Make expert-bias support an opt-in kernel capability (#73188) by @mgoin
* [KV Offload] Move promotion into commit_hits and make lookup discovery-only (#73187) by @orozery
* [ROCm][gfx1250] Pass --python-version to RIXL build-wheel.sh (#73183) by @JadenMathias
* [ROCm][CI] Add non-eager GPT-OSS GSM8K steps for Strix Halo and R9700 (#73172) by @aarushjain29
* [DBO] All-reduce overlap with expert parallelism on one DP rank (#73156) by @andyluo7
* [Bugfix] Mark `skip_mm_cache` renders so the engine's multimodal cache skips them too (#73147) by @simon-veitner-redhat
* [4/4][Rust Frontend] Add multimodal SHM cache hit benchmark to vllm-bench (#73144) by @Isotr0py
* [KV Offload] Contain fatal copy-engine errors in the worker (#73139) by @orozery
* [ROCm][Perf][DSv4.1] Mono: merge K2(l) + K1(l+1) at TP2 (#73132) by @okorzh-amd
* [MM] Support mm_device_do_normalize for LLaVA-OneVision-2, Bee and R-4B (#73127) by @AneeshGidda
* [Bugfix][Transformers backend] Replicate multimodal towers under tensor parallelism (#73126) by @tengomucho
* [Bugfix][LoRA] Fix lm_head-only LoRA warmup and enable lm_head LoRA on Qwen4Exp (#73121) by @meanwo
* [Perf][Frontend] Serialize /pooling float responses from ndarrays (#73112) by @PRANAV16181
* [Perf][GLM-5.3-Flash] Use grouped CuTeDSL MoE for Hopper specialized decode, 4.2% E2E Throughput Improvement (#73101) by @yewentao256
* [Bugfix][XPU][MoE] Fix missing GROUP_SIZE_M and re-tune Intel Arc Pro B60/B70 fused-MoE configs (#73080) by @pmanczak
* [Recipe][ROCm] Qwen4-35B-A3B: prefill CUDA graphs and probabilistic MTP drafts for agentic traffic on MI355X (#73077) by @ZhengGong-amd
* [Perf][Model] Ergo: specialized decode for several requests (#73069) by @gau-nernst
* [KV Connector][Mooncake] Support request-mode PCP on both P and D (#73066) by @nwpu-zxr
* [XPU][CI] Increase hybrid model timeout and remove redundant installs (#73054) by @zxd1997066
* [MRV2] Take main_stream from vLLM's current stream cache (#73039) by @AndreasKaratzas
* [LoRA][DP] Support LoRA for MoE models with data parallelism (#73030) by @hlin99
* [CI] Run the API server tests on both frontends from `tests/entrypoints/e2e` (#73017) by @BugenZhao
* [Bugfix][Frontend] Align echoed completion logprobs with the returned text when return_token_ids is set (#73015) by @Woolgathererer
* [Bugfix][ROCm] Refuse an fp8 KV cache on rope-free sparse MLA models (#72981) by @vllmellm
* [Perf][Model] Ergo: specialized global decode attention (#72980) by @gau-nernst
* [Bugfix][Core] Clear prefill-hold work flag for full prefix hits (#72943) by @Heman10x-NGU
* [Recipe][ROCm] Qwen3.8-Flash-Next: prefill CUDA graphs to 16384 tokens on MI355X (#72942) by @maeehart
* [KV Transfer] Add PCP and DCP context parallelism support to KV checksums (#72934) by @lhy-loveworld
* [KV Transfer] Add Mamba state support to KV checksums (#72933) by @lhy-loveworld
* [CI][ROCm] Give the generated RDNA attention units provenance in the kernel map (#72915) by @AndreasKaratzas
* [Bugfix][Frontend] Honor Cohere v2 thinking.token_budget (#72911) by @CyberRik
* [Bugfix][DSv4] Size the SM120 FlashInfer workspace for split-K decode (#72901) by @bojiang-li
* [Bugfix] Reuse FlashInfer tuning across launch settings (#72860) by @matteso1
* [Bugfix][Transformers backend] Prefer the top-level config's `tie_word_embeddings` over the text config (#72857) by @lucamotz
* [Bugfix][Parser] Stream Ergo tool-call arguments as generated (#72841) by @vMaroon
* [Bugfix][Core] Drain scheduler-side KVConnector completions on 0-token steps (#72823) by @Carrilog
* [KV Offload] Split the CPU offload worker's CPU side into an endpoint (#72818) by @orozery
* [KV Connector] Support LMCacheMPConnector for Step5 Preview (#72808) by @zhengfeihe
* [Model] Enable manual activation quantization fusion for LFM3 (#72798) by @schopde-nvidia
* [Rust Frontend] Export standard process metrics on /metrics (#72792) by @vMaroon
* [Quantization] ModelOpt: PRQ1/PRQ2/PRQ3 random-seed weights on B12X (SM12x) (#72782) by @askliar
* [Frontend] Default `VLLM_USE_RUST_FRONTEND` to `auto` (#72769) by @BugenZhao
* [Bugfix] Preserve MoE routed_experts in non-streaming online derenderer (#72761) by @jfffyy
* [Bugfix][Model] Pin Beam Triton reduction configs under VLLM_BATCH_INVARIANT=1 (#72734) by @MRmast
* [Bugfix][KV Cache] Write the KV cache sizing warmup's KV to the null block (#72725) by @csahithi
* [MM] Support mm_device_do_normalize for DeepSeek-VL2 (#72717) by @E6B3BD
* [Bugfix][KV Offload] Assert on wrong async lookup result counts (#72682) by @bojiang-li
* [Doc] Contract for reload-safe models, layers and kernels (#72669) by @hao-aaron
* [Qwen4Exp] cleanup qwen_sparse_attention layer type (#72647) by @calvin0327
* [Bugfix][PCP][Spec Decode] Keep DSpark draft logits replicated and reset dummy block tables under PCP (#72644) by @wjinxu
* [PP][MRV2] Manage the PP broadcast group through GroupCoordinator (#72636) by @LostFox11
* [Test] Check FP8 scale count instead of layout in the MXFP8 requantiz… (#72635) by @yma11
* [Test] Make LLM repr contract test tolerate HF_HUB_OFFLINE=1 (#72632) by @kunpengW-code
* [Bugfix][XPU] Fix draft step routing and local argmax for Qwen3.5 MTP (#72624) by @yma11
* [Bugfix][Rust Frontend] Release unsent SHM mm cache handles on request failure (#72617) by @Isotr0py
* [ROCm][Mamba] Fix read-after write hazard in convert_rs_fp16x2 causing test_replayssm_standard_decode_stochastic_rounding to fail in Triton 3.9 for ROCm 10.2 (#72609) by @rasmith
* [ROCm][Disagg][CI] Add GLM-5.3 MXFP4 and Kimi-K3.1-Pro to MoRIIO model catalog (#72607) by @avininjamay8
* [Spec Decode][MRV2] Reuse batch arrays when sizing adaptive verification (#72602) by @zhenwenqi2024
* [DeepSeek-V4] Stop runtime JIT of CombineTopkSwaIndicesKernel at offset prefill chunks (#72578) by @HangruiCao2000
* [XPU][Quantization] Use the Triton W4A16 kernel for 8-bit and other WNA16 layers XPUwNa16 cannot run (#72563) by @afierka-intel
* [Build] Bump vllm-flash-attn to cb32b881 (flash-attention#228, flash-attention#219) (#72532) by @jhaotingc
* [Bugfix][ROCm][Qwen4Exp] Pin the offloaded PLE table at its exact size on ROCm (#72527) by @tanpinsiang
* [Build] Warn about missing FlashInfer kernels on Ampere and Ada, and list them in collect_env (#72524) by @mgoin
* [Rust Frontend] Test how GrpcLlm maps worker errors to HTTP (#72499) by @hickeyma
* [Rust Frontend] Test Chat, Responses, Messages and cancellation over GrpcLlm (#72488) by @hickeyma
* [Rust Frontend] Accept function role chat messages like Python (#72473) by @vMaroon
* [RL] Sharded weight transfer: a shared engine and a NIXL transport (`sharded_nixl`) (#72465) by @GalMeiromN
* [Refactor][EEP] Make weight transfer and standby group setup overridable (#72455) by @fangyuchu
* [Frontend][Rust Frontend] No default engine startup deadline (#72438) by @BugenZhao
* [KV Offload] Expose ucx_backend_params on the P2P secondary tier (#72425) by @liranschour
* [Bugfix][Scheduler] Release new encoder cache refs on zero-token running steps (#72409) by @gty111
* [ROCm][CI] Trim the amd-kernels route tests for DeepSeek-V4.1-Flash and run them in CI (#72408) by @shen-shanshan
* [Perf][Attention] Use native small-head FlashMLA on H20, H100 and H200 (#72393) by @zhangxin81
* [Bugfix][Multimodal] Pass layer prefixes to Molmo2 text model and lm_head (#72380) by @Gwatermelon
* [Bugfix] Accept port 0 in split_zmq_path with urllib3 < 2 (#72368) by @TensorRaya
* [Perf][Spec Decode] Qwen3 DFlash/DSpark draft: fuse QK-norm/RoPE/KV writes (#72349) by @gau-nernst
* [Bugfix][Frontend] Hold back one output token when offline generation truncates prompts (#72320) by @xinxuxin
* [Perf][Kernel] Vectorize BF16/FP16 load_state4/store_state4 to 64-bit uint2 in GDN decode (#72290) by @djsaunde
* [Bugfix][ROCm] MoE benchmarks: use the platform fp8 dtype in the quant config (#72285) by @phambinhfin
* [ROCm] Enable Octave KV on gfx1150 (#72214) by @tangzzycc
* [Security] Bound nested checkpoint name matching (#72188) by @jperezdealgaba
* [Frontend] Support up to 100 choices on Liquid d1 (#72180) by @taneem-ibrahim
* [Perf][Model] Ergo: fuse the TEP decode all-reduce with its boundary norms and MXFP8 quant (#72158) by @jeejeelee
* [ROCm][CI] Fix test_rotary_embedding and test_fused_indexer_q_rope_quant on ROCm 10.2 by bounding RoPE outputs by the exact rotation (#72103) by @rasmith
* [Bugfix][SleepMode] Lock CPU backups where the GPU uses host page tables (#72093) by @aoshen02
* [Perf][Nemotron Shortcut] Speed up NVFP4 serving (#72056) by @danielafrimi
* [Bugfix][LoRA] Fix expert selection for uneven MoE partitions (#72050) by @guan404ming
* [Model] Support SigLIP2 NaFlex embedding models (#72034) by @seokmo-yoo-dev
* [Bugfix][EC] Free Mooncake receive slots of requests that finish unscheduled (#72012) by @kchatr
* [ROCm][Test] Cleanup and rename local argmax test (#71978) by @simondanielsson
* [Rust Frontend] Forward extra_args over gRPC (#71961) by @pupeno
* [EC] Request-level capacity admission for ECCPUConnector consumers (#71936) by @grYe99
* [Bugfix][Qwen4Exp][LoRA] Guard fused hc_down_silu path against LoRA-wrapped linear (#71918) by @shangrilar
* [Recipe][ROCm] DeepSeek-V4.1-Flash MI355X AgentX PD disaggregation over Mooncake (main nightly) (#71891) by @whx-sjtu
* [Quantization] ModelOpt: W8A16_FP8, FP8 weights with 16-bit activations (#71875) by @askliar
* [Model] Nemotron VL: load quantized vision tower and projector (#71870) by @askliar
* [Bugfix] Keep the model-info cache per platform (#71838) by @afierka-intel
* [Perf][Model] Inkling 2: add the vision linear bias in the SM12x K-group kernels (#71803) by @Jeremiah-HL
* [ROCm][Muse Spark] Monokernel: FP8 dense weights and FP8 (e4m3) KV cache for the decoder and the DSpark drafter (#71788) by @mawong-amd
* [ROCm][Muse Spark] Monokernel: compile launchers once, fail-stop on peer timeouts, lower HM / HA fixed costs (#71778) by @mawong-amd
* [Rust Frontend][Perf] Decode byte-level tokens from a per-ID byte table (#71766) by @Exusiai101
* [Perf][Model] Nemotron Shortcut: build image prompt token IDs from the patch grid (#71738) by @milesial
* [Refactor][KV Connector][Mooncake] Unify RankLocalStoreLayout and LayerRangeStoreLayout (#71722) by @xsxszab
* [Bugfix][Spec Decode][PP] Keep the target input embedding on the last PP stage for drafters (#71719) by @xsxszab
* [Bugfix][EC Connector] Prevent late notifs/ACKs and NIXL releases from corrupting embeddings (#71675) by @omar7550
* [MM] Support mm_device_do_normalize for the rest of the Qwen-VL family (#71637) by @guan404ming
* [HiSparse][DBO] Support HiSparse with dual batch overlap (#71629) by @Etelis
* [Bugfix][Hy4] Fix PP buffer slicing for M-RoPE positions (#71603) by @anolbn
* [ROCm][DSv4.1] Warm up the MXFP4 indexer's MQA-logits launches at startup (#71572) by @cpersson-amd
* [Security] Bound synchronous media redirect reads (#71563) by @jperezdealgaba
* [Bugfix][EC] Validate ec_cpu_bytes before creating the EC region (#71549) by @Mike-AI-Agent
* [Bugfix][EC] Fall back when a remote encoding exceeds the CPU region (#71548) by @Mike-AI-Agent
* [Bugfix][EC] Count load completion reports from every Ray rank (#71547) by @Mike-AI-Agent
* [HiSparse][HY4 Flash] Fix fp8_ds_mla KV cache with HiSparse (#71530) by @yeshihai
* [ROCm][Perf][DSv4.1] Mono: TP4/TP8 decode seam mailbox, fused LM-head tail and step glue (#71505) by @chao-xu-spec
* [Frontend] Replace `VLLM_SKIP_MODEL_NAME_VALIDATION` with `--skip-model-name-validation` (#71501) by @Prateekshit73
* [Perf][V1] Avoid filling ones tensor in single-token sampler count kernel (#71490) by @QRMM
* [ROCm] Fit the Muse Spark router's 257-1024 token tile in LDS on Triton 3.9 for ROCm 10.2 (#71458) by @rasmith
* [Build] Pin CUTLASS 4.8.1 and enable native SM107 kernels (#71453) by @tlrmchlsmth
* [Feature][KV Offload][ROCm] Add hipFile backend to FSOffloadingSpec (#71409) by @sbates130272
* [Bugfix][Frontend] Fix echo for text-only prompts on encoder-decoder … (#71408) by @dmerc31
* [Bugfix][Responses] Accept MCP tools without a description (#71381) by @yunweili3
* [Frontend] Route structured-decisions (systemone) API through SageMaker /invocations (#71350) by @amanichopra
* [KV offload] Don't time CPU offload transfers under Confidential Computing (#71308) by @chizuchizu
* [Perf][KV Offload] Take store copies off the host critical path (#71301) by @amirfr3
* [Bugfix][AuxOutput][R3] Size the default routed-experts store for local CPU offload tiers (#71296) by @TomerBN-Nvidia
* [CI/Build] Mirror nightly images to the Hugging Face container registry (#71251) by @LysandreJik
* [ROCm][Model] Add Amazon-FMR Ergo for TP8+EP8 and DP8+EP8. (#71245) by @haic0
* [CI][XPU][kv offload] Add Intel jobs for Extract Hidden States and EC Filesystem Tiering (#71208) by @chaojun-zhang
* [Bugfix][Frontend] Don't start structured outputs at the first token when include_reasoning=false (#71180) by @laviier
* [Core][PP] Plan the KV cache config across all pipeline stages (#71176) by @xsxszab
* [Frontend] Run EngineCore directly in run_headless for single-node DP1 under vllm-rs (#71158) by @matteso1
* [Perf][ROCm] Skip KV tiles before the sliding window in paged decode (#71151) by @matti-palomaki-amd
* [Bugfix][XPU][Quantization] Honour UE8M0 activation scales in XPU block-FP8 linears (#71145) by @afierka-intel
* [CPU][MoE] Apply top-k weights in float32 in the FP8 W8A16 / MXFP4 fused MoE (#71108) by @nkuhn-vmw
* [Bugfix][Core] Preserve deferred sampling before DP dummy forwards (#71073) by @Crzax
* [Bugfix][CPU] Fix FP16 GDN prefill crash from CUDA-only state gather/scatter (#71064) by @Rakul-Chauhan
* [Bugfix][Batch Invariance] Sum logprobs over FP32 logits on every path (#70920) by @devanshi-code18
* [ROCm][Model] Inkling 2 mini (#70848) by @GodRishUniverse
* [Bugfix][Quantization] Respect explicit quantization methods on Inkling2 checkpoints (#70799) by @yiz-liu
* [Performance][Multimodal] Fuse Triton kernel for `InterpolatedPosEmbedCache` and cleanup  (#70768) by @Isotr0py
* [RL][Perf] Speed up compute_tensor_digests with threaded pinned chunked copies (#70719) by @aoshen02
* [Bugfix][KV Connector] Include model revision in NIXL compatibility hash (#70676) by @amit70
* [Perf][Qwen 3.5][XPU] Support Sequence Parallel with Fused AG+GEMM/GEMM-RS for block FP8(w8a8,w8a16) (#70557) by @chaojun-zhang
* [Bugfix][CPU] Handle 3D query/key in the CPU rotary embedding kernel (#70524) by @XiaoyuanWang111
* [Bugfix][Perf][KV Connector][Mooncake] Unblock ready KV sends from sender worker HoL (#70461) by @wjinxu
* [XPU][Bugfix] Repack ARK int4 weights into presized qweight storage (#70446) by @adithyaarvind-intel
* [ROCm][Kernel] Migrate Octave ops to libtorch stable and remove _C on ROCm (#70436) by @giuseppegrossi
* [Perf] Tune cooperative TopK SM100/SM90: 8-CTA clusters for 9-15 rows (#70394) by @LopezCastroRoberto
* [ROCm][Kernel] Migrate rocm paged attention to torch stable abi (#70391) by @giuseppegrossi
* [Bugfix][Batch Invariance] Make CUDA reduce-scatter independent of destination rank (#70371) by @brucechen-ux
* [ROCm][Perf] Fuse GeluAndMul(tanh) with per-token FP8 quantization of the down_proj input (#70311) by @mpashkovskii
* [Bugfix][Parser] Return 400 for malformed Cohere tool schemas (#70304) by @denelbjohn18
* [Bugfix][Multimodal] Reject text fallback matches that change special tokens (#70270) by @AndreasKaratzas
* [ROCm] ShardQ in ROCM_AITER_MLA_SPARSE (#70230) by @simondanielsson
* [Perf] Add a CuTe DSL skinny block-FP8 GEMM to the small-M dispatch on SM103 (#70205) by @Johnsonms
* [Perf][XPU] Expose per-token FP8 input quant key in XPU W8A8 kernel (#70189) by @tzielinski-habana
* [Fast Start][ROCm] Share AITER's compiled kernels through one store bundle (#70176) by @gchinora
* [ROCm][Kernel] Run W4A16 linear layers on hipBLASLt through AITER (#70148) by @roberteg16
* [Bugfix][KV Offload] Cover the MTP-retained tail in sliding-window hits and retention (#70117) by @jongukc
* [Bugfix][Frontend] Fix Unicode logprob offsets for echoed prompts (#70050) by @waizuichougou
* [Perf][HY4 Flash] Support asynchronous prefetch for Engram lookups (#70039) by @wxsIcey
* [ROCm][Kernel] Migrate skinny gemms to libtorch stable (#70002) by @giuseppegrossi
* [4/6][-1.7G/10.9G CI test image][CI/Build][Docker] Layer PyTorch, FlashInfer, and runtime deps in vllm-runtime-base (#69985) by @Thangnguyenvn98
* [3/6][CI/Build][Docker] Restructure CUDA build stages around PyTorch and source pins (#69984) by @Thangnguyenvn98
* [Security] Add a deadline for online pooling preprocessing (#69966) by @jperezdealgaba
* [ROCm] Replace deprecated __hip_atomic_load with __scoped_atomic_load_n (#69919) by @roberteg16
* [KV Offload] Offload the last retained Mamba/GDN decode state to CPU (#69873) by @Alex-ai-future
* [Security] Harden decoded image size checks (#69846) by @jperezdealgaba
* [2/6][-178M/11G CI test image][CI/Build][Docker] Extract KV connector, EFA, and CUDA uv install scripts (#69760) by @Thangnguyenvn98
* [1/6][-1G/11G CI test image][CI/Build][Docker] Drop unused CUDA static archives and .git from CUDA images (#69759) by @Thangnguyenvn98
* [ROCm][CI] Add an aiter unified attention decode test mirroring FlashInfer XQA (#69719) by @aarushjain29
* [ROCm][CI] Run the per-PR MI355 8-GPU steps only on the csrc files they use (#69685) by @ahsan-ca
* [ROCm][Bugfix][MoE] Keep fused shared experts computed once per token under DP + EP with AG/RS dispatch (#69616) by @llying-001
* [Quantization][Online] Add `quantization_config.lm_head` and `draft_lm_head` (#69574) by @riceharvest
* [Perf][Attention] Apply the causal sliding window in the V load at head size 256 in Triton unified attention (#69538) by @devanshi-code18
* [Feature] Batch invariance for the Qwen GatedDeltaNet (GDN_ATTN) layers (#69488) by @bfoing
* [Bugfix][DSv3.2] Fix DCP ShardQ crash and keep models with shared indexer layers on the DCP path (#69465) by @cjackal
* [Frontend] Compute and serve render_fingerprint (rf1) (#69460) by @shimib
* [Core][Inkling2] Back only readable conv history in the KV cache (#69444) by @albertoperdomo2
* [Platform] Make accelerator UVA tensor views platform-extensible (#69406) by @wxsIcey
* [Bugfix][Kernel] Report only compiled CUTLASS FP8 scaled_mm archs (#69393) by @billyae
* [Security] Handle invalid strftime formats in Rust chat templates (#69270) by @jperezdealgaba
* [Quantization] Power-of-two block scales for MXFP4 to block-FP8 MoE requantization; DeepSeek DSpark draft inherits the target's quantization config (#69240) by @yuzhouo7
* [Spec Decode][Mamba] GDN ReplaySSM for Qwen3.5/3.6 speculative decoding (#69180) by @jhaotingc
