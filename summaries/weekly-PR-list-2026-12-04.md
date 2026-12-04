## Weekly Summary for vllm-project/vllm (2026-12-04)

* [Dependency] Bump flashinfer-python to 0.7.6.post1 to restore SM90 AOT MoE on H100 (#71868) by @khluu
* [Doc][AMD] Add Kimi-K3.1-Pro MoRI P/D recipe (#71832) by @YukioZzz
* [Rust Frontend] Force Qwen Coder family tool-call markers as tokens in the output grammar (#71798) by @BugenZhao
* [Recipe] Kimi-K3.1-Pro: B200 AgentX preset, align with InferenceX#5279 (#71796) by @abmfy
* [CI][ROCm] Run Inkling 2 tests from the repository root (#71792) by @jeejeelee
* [Rust Frontend] Refresh `rust/AGENTS.md` with renderer, parser, and model-support conventions (#71777) by @BugenZhao
* [Recipe] Enable Qwen4-35B-A3B FP8 on M890 (#71741) by @1195343015
* [Recipe] Add Qwen4-35B-A3B (#71737) by @gau-nernst
* [LoRA] Support language-backbone LoRA for LFM3-VL (#71736) by @linitra24
* [Perf][Frontend] Encode Cohere base64 embeddings directly from tensors (#71734) by @Chenlitao1e
* [Governance] Add Fangzhou-Ai as committer for AMD GPU / ROCm (#71683) by @Fangzhou-Ai
* [ROCm] DSv4.1 mono: merge K2(l) + K1(l+1) at TP4 (#71677) by @okorzh-amd
* [ROCm][CI] Build ci-selector's ROCm kernel recorder in the AMD Docker Build Metadata step (#71664) by @AndreasKaratzas
* [Rust Frontend] Support repetition detection over gRPC (#71663) by @pupeno
* [Bugfix][Rust Frontend] Keep explicit zero penalties over gRPC (#71653) by @shimib
* [CI] Skip failing inkling2 test on ROCm requiring humming until #67685 lands (#71640) by @fxmarty-amd
* [Rust Frontend] Support logprobs and prompt logprobs in GrpcLlm (#71631) by @hickeyma
* [CI] Fix a cross-stream race in the SimpleCPUOffload round-trip test (#71628) by @djramic
* [Build] Declare CUDA kernel sources with per-compiler arch lists (#71625) by @LucasWilkinson
* [CI][ROCm] Fill the model info cache in the background at AMD job start (#71613) by @stefankoncarevic
* [Bugfix][Multimodal] Charge the stacked output of video/jpeg frame sequences (#71608) by @Woolgathererer
* [CI] Allow time for cold MoE kernel compilation (#71601) by @itayalroy
* [Bugfix][Rust Frontend] Keep the continued DeepSeek V3.2 assistant turn's reasoning (#71597) by @BugenZhao
* [Rust Frontend] Export KVCR secondary-tier metrics (#71596) by @BugenZhao
* [Rust Frontend] Accept top_k -1 on /v1/messages (#71595) by @BugenZhao
* [CI] Fix check-dead-code failures on main (#71579) by @ZJY0516
* [Rust Frontend] Match Qwen3 Coder tool-call wrappers by token identity (#71578) by @BugenZhao
* [MoE] Route compressed-tensors MXFP4 W4A16 MoE through the MXFP4 oracle (#71570) by @jeejeelee
* [Misc][AuxOutput] Warn when missing routed experts refuse KV connector hits (#71566) by @aoshen02
* [ROCm][Perf][DSv4.1] Build the SWA decode metadata in one or two launches at any batch size on gfx950 (#71560) by @shen-shanshan
* [CI][ROCm] Keep vLLM out of the spawned HIP memory probe in tests (#71538) by @stefankoncarevic
* [MM] Support mm_device_do_normalize for DiffusionGemma (#71535) by @guan404ming
* [Rust Frontend] Rename parser `SpecialToken` to `MarkerToken` (#71533) by @BugenZhao
* [Rust Frontend][gRPC] Report prompt cache counts on the prompt frame (#71527) by @chenzl25
* [ROCm][Perf][DSv4.1] Use MHCPostOp for the DSpark draft's last post-mix (#71525) by @shen-shanshan
* [Rust Frontend] Resolve Hub model files per file over partial HF caches (#71519) by @BugenZhao
* [KV Connector][Mooncake] Make the Mamba checkpoint backoff opt-in (#71513) by @specture724
* [CI][XPU] Re-enable test_speculators_correctness.py in Intel CI (#71508) by @zhenwei-intel
* [Perf][EC Connector] Build NIXL transfer descriptors as an Nx3 array (#71498) by @grYe99
* [CI] Enforce banned torch.cuda APIs with Ruff (#71496) by @LUX-ETVERITAS
* [XPU][UT] Use current_platform.device_type in single_pp_stage_test_worker (#71491) by @ZhouXiaoya25
* [Rust Frontend] Join runtime workers on a reaper thread instead of detaching them (#71481) by @BugenZhao
* [CI/Build] Fix `set_dummy_context` call in `test_gpu_input_batch_v2` after #67084 and #64878 (#71473) by @BugenZhao
* [XPU][CI]Fix (BMG) Qwen3-30B + V1 KV Connector path issue (#71451) by @zxd1997066
* [Bugfix] Fix ModernBertDecoder on middle pipeline parallel stages (#71442) by @hmellor
* [Elastic EP] Fix CuteDSL accuracy after scaling (#71423) by @itayalroy
* [MM] Support mm_device_do_normalize for EmbeddingGemma2 (#71389) by @guan404ming
* [RL] Use shared load plans for NCCL M2N (#71384) by @pkousha
* [KV Connector][NIXL] Make the Mamba checkpoint backoff opt-in (#71368) by @aarnphm
* [Bugfix][Transformers backend] Trace through modules outside the traced module (#71358) by @hmellor
* [ROCm] Fix `hipccl` include path for `ROCm 10.3`  (#71357) by @NguyenNhuDi
* [Bugfix] Fix top_k_per_row_decode row ends for (B, 1) seq_lens under MTP (#71343) by @stefankoncarevic
* [Bugfix][Rust Frontend] Send a vLLM User-Agent on media URL fetches (#71337) by @tatimblin
* [MM] Support mm_device_do_normalize for InternVL (#71335) by @gordan12
* [Model] Nemotron Shortcut: support batch-sharded sampling (#71333) by @roikoren755
* [CI] Send test_load's DP requests as one burst (#71330) by @djramic
* [Transformers backend] Infer the attention layer of modules without `layer_idx` (#71323) by @hmellor
* [Perf][Model Loader] Stream runai_streamer weights to the GPU on one rank (#71321) by @viktorkou
* [Misc] Ignore docstring backtick reformatting in `git blame` (#71319) by @hmellor
* [Perf][EC Connector] Send compact NIXL memory descriptors in transfer ACKs (#71317) by @h-avsha
* [Bugfix][Model] Nemotron Shortcut: remove GPU syncs from ragged MTP verify in GDP (#71316) by @roikoren755
* [Bugfix][Elastic EP] Pass defer_finalize when rebuilding Triton experts on scale (#71302) by @stefankoncarevic
* [Bugfix][MoE] Support Nemotron Shortcut BF16 without an explicit backend flag (#71285) by @shaunkotek
* [Rust Frontend] Forward transfer params on /v1/messages for disaggregated serving (#71279) by @gcanlin
* [Feature][Nemotron Shortcut] Long-context BF16 serving: bounded SDSA workspaces and SDSA decode context parallelism (#71276) by @danielafrimi
* [Rust Frontend] Generalize `Tokenizer` encoding over an added-token policy (#71270) by @BugenZhao
* [Bugfix][HiSparse] Keep residency scatter inputs contiguous (#71267) by @Esir98
* [XPU][UT] Skip CUDA-only Inkling2 MNNVL allreduce tests on non-CUDA platforms (#71266) by @ZhouXiaoya25
* [Bugfix][Multimodal] Fix MiniCPM-V 4.7 startup crash (cuda/cpu mismatch) in varlen vit_merger (#71257) by @johnsonshi
* [Rust Frontend] Fit the shm mm cache name within macOS's limit (#71252) by @chenzl25
* [Bugfix][Multimodal] Add image/video patch features to token embeddings in Molmo2 (#71250) by @KrystalRay
* [Rust Frontend] Classify unfetchable media as `ErrorKind::Unprocessable` (#71243) by @BugenZhao
* [Bugfix][Qwen4Exp] Align QSA raw-key ring capacity to a power of two (#71242) by @peakcrosser7
* [Quantization] Support pre-processed AutoRound MXFP8 weights (#71237) by @UNIDY2002
* [CI][XPU][Test] Cap max_num_seqs for the watermarked function-calling server (#71227) by @chaojun-zhang
*  [Model][Muse Spark] Run online-quantized experts on TRT-LLM MoE under MegaMoE (#71226) by @jeejeelee
* [Spec Decode] Give HY-V4 DFly draft layers a construction-time writable KV alias (#71212) by @MatthewBonanni
* [CI][Multimodal] Re-enable the Ultravox audio comparison on Transformers v5 (#71207) by @SyaOtiLan
* [Bugfix][LoRA] Avoid leaking CPU cache pin when GPU pin_adapter fails (#71201) by @Mayalevich
* [Rust Frontend] Check composed structured-output constraints against xgrammar (#71194) by @BugenZhao
* [Frontend] Support min_tokens in Responses API (#71191) by @wangxiaoteng888
* [Inkling2] Warn when sharing KV across loop passes (#71190) by @zhangyh596
* [KV Offload] Expose CPU cache resident and retained gauges (#71179) by @liteboy-bit
* [Rust Frontend] Export HiSparseConnector metrics (#71156) by @AdvayMonga
* [Spec Decode] Keep Laguna DFlash SWA layers on a sliding-window KV cache (#71155) by @MatthewBonanni
* [ROCm][Misc] Keep the indexer gather despecialization to the per-chunk sizes (#71149) by @AndreasKaratzas
* [CI][ROCm] Clean up once per file instead of after every test in compile/passes (#71138) by @stefankoncarevic
* [Bugfix][Tracing] Make is_tracing_available() call the backend checks (#71137) by @jilay
* [−1.2 min][CI] Build the arm64 CUDA image with a registry layer cache (#71132) by @latioswang
* [CI] Run tests from the repository root (#71130) by @hmellor
* [CI] Bump Transformers version to 5.25.1 (#71120) by @hmellor
* [Recipe] Ergo: use the official vllm/vllm-openai:amazon-fmr-ergo image (#71118) by @ivanium
* [Model] Add Ergo support (#71117) by @sawsa307
* [Recipe] Add Ergo (#71113) by @sawsa307
* [Rust Frontend] Parse gpt-oss output with a Harmony unified parser and drop `oss-harmony` (#71095) by @BugenZhao
* [Rust Frontend] Render gpt-oss Harmony prompts with a native token writer (#71094) by @BugenZhao
* [Bugfix][Mistral] Skip KV-cache quantization params in the Mistral Large 4 loader check (#71088) by @afierka-intel
* [Perf][EPLB] Avoid duplicate profile buffer allocation and skip NCCL profile reservation for `torch_gloo` (#71076) by @Heisenberg-Yin
* [Bugfix][Perf] Ignore non-shape EPLB config fields in FlashInfer autotune cache hash (#71072) by @Heisenberg-Yin
* [Bugfix][Frontend] Reject out-of-range top_k and stream_interval with 400, bound n in the OpenAPI schema test (#71061) by @bogdan-petkovic
* [ROCm][Bugfix][MoRIIO] Allow circular-buffer groups without mamba in WRITE mode (#71056) by @avininjamay8
* [Bugfix][Rust Frontend] Match rendered video markers in tokenized prompts (#71039) by @sunil1511
* [KV Offload] Allow fine-grained CPU hits with lazy SimpleCPUOffload (#71032) by @acisseJZhong
* [Rust Frontend] Accept metadata-only generate features with remote prefill KV (#71029) by @BugenZhao
* [Attention] Add --attention-backend CAKE (FlashInfer Cake FMHA) (#71023) by @roigarnettNvidia
* [Refactor][OpenAI] Extract shared integer input validation helper (#71022) by @QRMM
* [Rust Frontend][DeepSeek V4] Encode special-token spellings in client text as plain text (#71019) by @BugenZhao
* [Rust Frontend] Add lossless JSON forms for gRPC `Struct` fields (#71018) by @BugenZhao
* [Bugfix][UMA] Read the corrected free memory at capacity-dependent call sites (#71005) by @Woolgathererer
* [Bugfix][LoRA] Let platforms defer row-parallel bias until after all-reduce (#70996) by @jeejeelee
* [XPU][CI] Add authorized Intel CI commands for pull requests (#70991) by @zxd1997066
* [Recipe] Add MiniCPM5-15B-A2.5B deployment recipe (#70990) by @cyxu0401
* [MM] Support mm_device_do_normalize for SigLIP (#70985) by @guan404ming
* [Recipe][XPU] Exclude unsupported AMD GPT-OSS-120B variant from Intel Arc GPUs (#70982) by @louie-tsai
* [ROCm][Docker] Install amd-kernels v20261201.00+f59db57 in the vllm-openai image (#70981) by @shen-shanshan
* [XPU][UT] Skip test_basic_cumem on XPU (#70978) by @RyanMa29
* [MM] Support mm_device_do_normalize for CLIP (#70974) by @guan404ming
* [Misc] Add @pisceskkk to context parallel CODEOWNERS and Active Reviewers (#70972) by @pisceskkk
* [CI][ROCm] Fix mypy in Muse Spark Ulysses tests (#70963) by @pisceskkk
* [Bugfix][Attention] Avoid invalid or draft-inherited skip_page_size_padded on SWA (#70961) by @recky-c
* [CI/Build] Install `libturbojpeg` and `libwebp` for `vllm-rs` in Docker images (#70957) by @BugenZhao
* [Feature][LoRA] Add SupportsLoRA and tower/connector LoRA for PaddleOCR-VL (#70955) by @ytknzw
* [Bugfix][EC] Invalidate CPU embeddings on encoder cache reset (#70949) by @furionw
* [KV Connector][Mooncake] Cut P/D loads at the Mamba prefix-cache checkpoint (#70941) by @specture724
* [Bugfix][KV Offload] Pin shared-prefix junction from SimpleCPUOffload hits (#70936) by @SherifWaly
* [CI][Test] Stub _pop_done_transfers in test_moriio_dcp_write (#70934) by @Thangnguyenvn98
* [Feature][EC] Publish CPU-tier encoder cache events from ECCPUConnector (#70932) by @furionw
* [Bugfix][KV Offload] Warn and skip unregistered Prometheus metrics (#70930) by @mkhazraee
* [Docs] Fix griffe indentation warning in SimpleCPUOffloadWorker docstring (#70925) by @hmellor
* [MyPy] Replace `tools/pre_commit/mypy.py` with the `mirrors-mypy` hook (#70922) by @hmellor
* [Perf][PP] Move sampled-token broadcast to copy engines to avoid SM contention on non-last stages (#70919) by @xsxszab
* [Frontend][Multimodal] Support Azure Blob Storage in features.kwargs_refs (#70913) by @johnsonshi
* [Doc][Test] Add Azure Blob Storage LoRAResolver example and az:// profiler URI test (#70912) by @johnsonshi
* [Core] PP microbatch cap: count waiting requests' computed tokens (#70906) by @njhill
* [ROCm][MoE] Support routed-experts capture on monolithic MXFP4 experts (#70889) by @Rohan138
* [Bugfix][Cohere] Select RMSNorm for EAGLE drafts (#70888) by @ganeshjcs-cohere
* [Docs] Rework PR template (#70884) by @njhill
* [Doc] Import each AGENTS.md from a CLAUDE.md stub (#70869) by @njhill
* [Docs] Rework `AGENTS.md` (#70868) by @njhill
* [Bugfix][DeepSeek-V4.1] Use Rubin's K=64 block-scaled MMA in specialized-decode routed-expert GEMMs (#70867) by @johncalesp
* [ROCm][Bugfix] Fix RDNA4 Octave build with a GCC host compiler (#70859) by @micah-wil
* [CI] Add pre-commit dead code check using unref (#70858) by @ZJY0516
* [Core][Mamba] Retain decode states at common cache-block boundaries (#70838) by @SherifWaly
* [Bugfix] Include PCP rank in profiler worker names (#70837) by @li1how
* [Bugfix][CPU] Allow DeepSeekV3 routing in CPUExpertsMxfp4 (#70836) by @raistefintel
* [XPU][CI] Enable ViT CUDA graph tests on XPU (#70828) by @zhenwei-intel
* [Misc] Narrow @aoshen02 frontend CODEOWNERS to RL generate paths (#70825) by @aoshen02
* [Docs] Clarify reviewer review-request routing via CODEOWNERS (#70822) by @aoshen02
* [Recipe] Beam 1.0: add Iris Cyber Probe and Content Guard (#70814) by @esmeetu
* [XPU] Refactor XPU_MLA_SPARSE onto the common sparse MLA classes (#70801) by @faaany
* [Model] Remove `JinaEmbeddingsV5Model` and the `jina_task` override (#70800) by @hmellor
* [Rust Frontend] Merge chat_template_kwargs like Python (#70798) by @BugenZhao
* [Rust Frontend] Resolve tool argument $refs into the property tree (#70797) by @BugenZhao
* [Rust Frontend] Share one special-token prompt writer between GLM-5 and DeepSeek (#70796) by @BugenZhao
* [Bugfix] Force spawn in a process forked from one with CUDA initialized (#70792) by @khluu
* [Bugfix][LoRA] Fix MoE LoRA batch invariance (#70791) by @hlin99
* [KV Connector] Update FlexKVConnectorV1 to the current connector API (#70788) by @xuhao77
* [Fast Start] Support DP-shared pinned Qwen4Exp PLE tables in preload daemon (#70786) by @Isotr0py
* [Bugfix][Model] Initialize video pruning state for Qwen3.5 (#70784) by @NickLucche
* [Perf][UMBP] Copy a block-outer page as one range per block (#70775) by @ChengYM5685
* [KV Offload] Replace get_load_source with commit_hits (#70759) by @orozery
* [XPU][CI] Reenable two cases in test_derender_parity for Intel CI (#70756) by @RyanMa29
* [Perf][Qwen4Exp] Fuse small-M HC up-projection and gate mix in CuTe-DSL (#70750) by @gau-nernst
* [Benchmark][Rust] Support `--prompt-token-ids` for the speed-bench dataset (#70748) by @gau-nernst
* [XPU][Docker] Install Python from deadsnakes PPA to match the main Dockerfile (#70738) by @mayuyuace
* [Rust Frontend] Encode ordinary text with fastokens' own encode_ordinary (#70737) by @chenzl25
* [Fix] Use current_platform instead of torch.cuda for device abstraction (#70710) by @hlin99
* [Docs] Mark ExampleConnector as testing only (#70699) by @jperezdealgaba
* [Rust Frontend] Return weight-version spans over gRPC (#70674) by @pupeno
* [Perf][KDA] Export internal prefill checkpoints for FlashInfer KDA (#70664) by @ZJY0516
* [Rust Frontend] Support per-request stream_interval over gRPC (#70662) by @pupeno
* [MM] Support mm_device_do_normalize for LLaVA (#70649) by @guan404ming
* [Bugfix][Frontend] Support image_pil chat content in MistralTokenizer (#70646) by @IshaGarg1103
* [Bugfix][KV Offload] Reject canonical_layout for specs that don't support it (#70637) by @Ankit1478
* [Bugfix][LoRA] Rewire module aliases before target filtering so LoRA is applied (#70634) by @my-git9
* [MM] Support mm_device_do_normalize for LLaVA-NeXT (#70615) by @guan404ming
* [Bugfix][Config] Apply GQA/MQA DCP TP checks only when DCP > PCP (#70610) by @pisceskkk
* [Recipes][XPU] Fix Qwen3.5 GPTQ-Int4 serving configurations on Intel Arc Pro B70 (#70598) by @louie-tsai
* [Bugfix] Keep the leading space in logprob tokens for normalizer-marked SentencePiece tokenizers (#70583) by @Baiiiiiiiiii
* [Model][Hardware] Inkling 2: enable FP8 (E4M3) KV cache on Ampere and Ada (SM80/SM86/SM89) (#70581) by @johnsonshi
* [Bugfix][Transformers backend] Offset positions of RoBERTa-style encoders by their padding_idx (#70577) by @GCSimba
* [Perf][MoE] Bootstrap FlashInfer's CuTeDSL megakernels over the EP group's CPU process group (#70564) by @ruoqianguo
* [CI] Fix flaky DeepCLIP and Step3 position embedding cache test (#70558) by @gty111
* [Bugfix][Kimi K3] Fix a shared-memory race in the native AttnRes kernel (#70553) by @mispa-ms
* [ROCm][Misc] Report AITER untuned GEMM shapes once at startup (#70551) by @AndreasKaratzas
* [ROCm][Bugfix] Stop post-warmup Triton recompiles and bound kpool tail indices in the GLM sparse indexer (#70549) by @AndreasKaratzas
* [ROCm][Perf] Launch the per-token-head KV cache write with one wave on gfx950 (#70540) by @AndreasKaratzas
* [Preload][Refactor] Remove internal peer_cache load format in favor of load_peer_model (#70534) by @Isotr0py
* [Preload][Refactor] Simplify compile-cache bundling and deduplicate atomic writes (#70533) by @Isotr0py
* [Preload][Refactor] Simplify rank placement and launcher readiness (#70532) by @Isotr0py
* [XPU][KV Offload] Allow async_init on XPU (#70522) by @chaojun-zhang
* [Bugfix] Qwen3-VL video: replace the placeholder transformers replaces (huggingface/transformers#51229) (#70521) by @ydshieh
* [Bugfix][OpenAI] Validate integer logprobs across Chat and Responses APIs (#70512) by @QRMM
* [Bugfix][Frontend] Render image_pil parts in the Inkling chat renderers (#70511) by @Heman10x-NGU
* [Bugfix][Rust Frontend] Reject Responses max_output_tokens above max_model_len, like Python (#70493) by @Pushkal-Gupta
* [Bugfix][Rust Frontend] Keep dotted Kimi K2 tool names whole, like Python (#70489) by @Pushkal-Gupta
* [XPU][BI] Enable block-wise FP8 W8A8 batch invariance (#70488) by @hlin99
* [Bugfix][Multimodal] Keep placeholders in item order when items match out of order (#70480) by @BachNg311
* [LoRA][XPU] Select Triton automatically for batch invariance (#70474) by @hlin99
* [Bugfix][EC] Bound Mooncake control connections and evict disconnected peers (#70459) by @hossiendehghan989
* [ROCm][CI] Allow for BF16 reference rounding in scheduling accuracy checks (#70456) by @AndreasKaratzas
* [Bugfix][MLA] Return fp32 decode LSE from TRITON_MLA (#70435) by @PCTEJA
* [Bugfix][Core] Keep the multimodal processor cache across a keep pause (#70421) by @hivaze
* [CI] Make the DGX Spark MoE Kernels step optional (#70412) by @mgoin
* [Bugfix][Multimodal] Preserve dtype promotion when batching tensor fields (#70397) by @LTX129
* [Misc] Move Hugging Face references from `vllm-project` to `vllm` org (#70374) by @hmellor
* [EPD] Partition per-video kwargs in the multimodal processor (#70365) by @grYe99
* [CI][KV Events] Hold test ports until the publishers bind them (#70363) by @bogdan-petkovic
* [Cleanup] Remove unused MiniMaxText01 linear attention code (#70362) by @ZJY0516
* [Rust Frontend] Support /health_generate (#70361) by @BugenZhao
* [CI]  Size torch CPU threads in tests to the container CPU quota (#70356) by @stefankoncarevic
* [CI] Skip the MoE entry cleanup after tests that skipped themselves (#70355) by @stefankoncarevic
* [Perf][Qwen4Exp] Use FP8 Q for QSA attention with an FP8 KV cache (#70349) by @gau-nernst
* [CI] Use SingleRankGroup instead of dist_init in single-GPU kernel tests (#70348) by @stefankoncarevic
* [Bugfix][Metrics] Keep stat logger settings on elastic EP scale-up (#70347) by @orkhan-huseyn
* [Bugfix][Transformers backend] Load quantized checkpoints of modules the converters split (#70345) by @lucamotz
* [XPU][CI] Run Intel V1 test on 24+ GiB GPUs (#70344) by @zhenwei-intel
* [ROCm][Bugfix] Gate EPLB rearrangement on per-layer rank load imbalance (#70343) by @shen-shanshan
* [Model] Inkling2: support batch-sharded sampling (#70342) by @simon-veitner-redhat
* [Refactor][Weight Transfer] Expose transport hooks on sparse NCCL engines (#70341) by @Windfeng8
* [Doc] Be less strict with Documenting User-Visible Changes (#70340) by @DarkLight1337
* [CI][Kimi-K3] Expect prefiller prefix hits one unit lower under P/D (#70333) by @bogdan-petkovic
* [Rust Frontend] Refuse env-only settings the Rust frontend does not implement (#70332) by @BugenZhao
* [Perf][Qwen4Exp] HC up-gate kernel restructure, early PDL trigger, SM100 down from M = 9 (#70329) by @gau-nernst
* [CI][LoRA] Enable embedding module LoRA in test_mixtral_lora (#70327) by @bogdan-petkovic
* [Rust Frontend] Prefix /inference/v1/generate request IDs with generate-tokens- like Python (#70325) by @BugenZhao
* [Rust Frontend] Classify output stream errors like submit errors (#70323) by @BugenZhao
* [Rust Frontend] Name the engine's device in the KV cache usage log lines (#70322) by @BugenZhao
* [Rust Frontend] Log --enable-logging-iteration-details records like Python (#70321) by @BugenZhao
* [Rust Frontend] Report a malformed message content part's own error (#70320) by @BugenZhao
* [Rust Frontend] Reject media the prompt has no placeholder for as a request error (#70319) by @BugenZhao
* [Renderer] Move merging model-level media I/O defaults into renderer. (#70307) by @noooop
* [ROCm][CI] Fix HY4 sequence parallel test on the ROCm decoder layer (#70305) by @stefankoncarevic
* [Model] HY4 Flash: support pipeline parallelism and DFly with PD disaggregation (#70300) by @jeejeelee
* [MoE oracle][1/N] Move weight conversion onto the experts classes for the FP8 oracle (#70295) by @R3hankhan123
* [Bugfix][Frontend] Return 400 for non-iterable message tool_calls (#70293) by @bantianyue
* [Refactor][Mamba] Unify MambaBase prefill checkpoint alignment interface (#70289) by @specture724
* [LoRA] Support a separate slot rank for MoE experts (#70286) by @RichealYoung
* [Recipe] Kimi-K3.1-Pro: GB200 AgentX presets, align with InferenceX#5199 (#70285) by @abmfy
* [Bugfix][CuTe DSL] Use inline PTX in cute_utils.mbarrier (#70277) by @TorinLi
* [Rust Frontend][DeepSeek V4.1] Encode special-token spellings in client text as plain text (#70271) by @AndreasKaratzas
* [ROCm][Perf][DSv4.1] Support dynamic EPLB with AITER MegaMoE (#70258) by @shen-shanshan
* [Kernel][Perf] Fused GDN MTP: support 16-token verify windows (#70253) by @tanish-malekar
* [Bugfix][Inkling2] Read the conv cache in short_conv prefill tiles that end in padding (#70246) by @gau-nernst
* [Bugfix][Attention] Use Triton for Gemma 4 batch invariance (#70234) by @HangruiCao2000
* [Rust Frontend] Build ServerConfig before choosing the LLM (#70228) by @sagearc
* [Rust Frontend] Make LlmInfo.fingerprint optional (#70226) by @sagearc
* [Rust Frontend] Add `GrpcLlm` (#70224) by @sagearc
* [Frontend] Honor return_documents in rerank responses (#70216) by @bnkaiteam
* [Model][Qwen4Exp] Apply an online quantization target to the lm_head (#70214) by @avifenesh
* [Bugfix][Model] Inkling 2: observe every mbarrier phase in SM100 decode attention (#70200) by @spectrometerHBH
* Title: [Test] Fix Kimi MLA TokenSpeed comparison capacity on Rubin (#70198) by @johncalesp
* [LoRA] Add --lora-split-k-reduction for LoRA BI (#70197) by @jeejeelee
* [KV Offload] Report pending work, events and stats from on_step_end (#70192) by @sssqqeer
* [Refactor][MRV2] Remove the unused warmup flag and separate graph warmup (#70190) by @yiz-liu
* [Recipe] Kimi-K3.1-Pro: B300 PD preset points 64, 264 and 640, align with InferenceX#5175 (#70188) by @mispa-ms
* [Perf][Qwen4Exp] Split-K, fused tiny-M slots, PDL, and cvt.rn.bf16x2.e4m3x2 for Blackwell FP8 QSA (#70187) by @gau-nernst
* [Bugfix][Model] Enable Inkling 2 expert GEMMs on Rubin (SM107) (#70185) by @johncalesp
* [Quantization] Forward pre-processed support for INC FP8 (#70179) by @UNIDY2002
* [Bugfix][EPD] Preserve per-video processor kwargs during encoder fan-out (#70167) by @grYe99
* [Bugfix][Frontend] Clear AsyncMultiModalItemTracker callbacks in resolve_items to break reference cycle (#70166) by @jkiczka-nvidia
* [Quantization] Add pre-processed support for compressed W8A8 INT8 (#70161) by @UNIDY2002
* [Perf][Qwen4Exp] Add SM100 tcgen05 fused HC down+inject+SiLU kernel (#70160) by @gau-nernst
* [Misc] Explain the non-Linux early return in collect_env.get_pkg_version (#70152) by @Cross2pro
* [KV Offload] Add best-effort CPU KV hint retention leases (#70151) by @sssqqeer
* [Bugfix][Transformers backend] Count image rows with the request's processor kwargs (#70140) by @lucamotz
* [Performance][Multimodal] Cache interpolated get_abs_pos embeddings in vision encoders (#70136) by @QwertyJack
* [Bugfix][Frontend] Rebuild echoed text when the tokenizer truncates the prompt (#70121) by @Ankit1478
* [ROCm][Qwen4Exp] Declare and test UMBP KV offloading support for Qwen3.8-Flash-Next (#70114) by @haoshan98
* [Bench] Add PrefillBenchConnector for long-prefix prefill (#70109) by @qianlihuang
* [Perf][HY V4] Make iHC sequence parallelism threshold configurable (#70108) by @chaunceyjiang
* [ROCm][CI] Wake the ROCm image cache bot on its two jobs' statuses (#70086) by @AndreasKaratzas
* [Rust Frontend] Serve /v1/systemone with next-token reads (#70077) by @chenzl25
* [Dependency] Upgrade FlashInfer to 0.7.6 (#70075) by @amirkl94
* [Bugfix][HARDWARE][POWER] Restore fp16 dispatch on VSX, block it for INT8 W8A8 MoE (#70069) by @Rukhaiya2004
* [Bugfix][DSv4.1] Avoid GPU<->CPU sync in eager _build_image_span (#70067) by @pisceskkk
* [Perf][KV Offload][P2P] Release unused prefiller stores on local decoder hits (#70052) by @waizuichougou
* [MyPy][7/N] Enforce mypy for remaining standalone test directories (#70036) by @luyixiao95
* [Bugfix] Correct /v1/decisions score probabilities (#70020) by @taneem-ibrahim
* [Bugfix][MoE] Skip non-local experts before parameter lookup during EP requantization (#70018) by @yma11
* [Frontend][EPD] Allow KV-only decode through Python Generate (#70011) by @gty111
* [Perf][GLM-5.3-Flash] Enable full specialized decode on Hopper, 11.8%~12.0% E2E Throughput Improvement (#70003) by @yewentao256
* [Kimi K3][Specialized decode] Low-latency TP8 x DCP8 and DCP16 decode paths, wide steps to 480 rows, hybrid EpMoe schedule (#69998) by @mispa-ms
* [CI] Leave the shard coverage check out of /ci retry on a new commit (#69996) by @lucamotz
* [Bugfix][Transformers backend] Apply checkpoint converters to the renamed weights (#69995) by @lucamotz
* [Bugfix] Resolve automatic NUMA binding before starting workers concurrently (#69978) by @amasin2111
* [Model][Hardware] Inkling: relative attention on SM8x via Inkling 2's Triton kernel (#69960) by @amasin2111
* [Security] Bound scoring text before tokenization (#69939) by @jperezdealgaba
* [Kernel][Perf] Add fused MoE FP8 config for Kimi-VL-A3B-Thinking-2506/Moonlight-16B-A3B/DeepSeek-V2-Lite/DeepSeek-OCR on Spark (#69936) by @wtdcode
* [Transformers backend] Use the flat `get_*_embeddings` when models have them (#69934) by @IlyasMoutawwakil
* [Bugfix][Frontend] Honor reasoning_effort and documents in /tokenize (#69917) by @GCSimba
* [CPU] Support DeepSeekV3 routing in x86 int4/int8 MoE experts (#69889) by @aadwived
* [KV Offload] Support the LHBNC KV cache layout in OffloadingConnector (#69883) by @almogtavor
* [Renderer] Pass media_io_kwargs to renderer via prompt_extras (#69842) by @noooop
* [Kimi K3][Bugfix] Honor indexer_logits_dtype in the DSA indexer (#69838) by @mispa-ms
* [XPU][MoE][GDN]  bump up kernel to 0.1.18 and change API interface (#69826) by @xinyu-intel
* [Bugfix][MoRIIO] Support grouped 4D KV cache blocks (#69819) by @maralbahari
* [Bugfix] Reject boolean values for model loader num_threads (#69793) by @QRMM
* [Perf] Fuse SiLU-and-mul with group-128 FP8 input quant for the CUTLASS block-FP8 linear (#69778) by @Johnsonms
* [RL] Aux outputs: release the samples that share a cache salt one by one (#69771) by @aoshen02
* [KV Connector] Poll for finished KV transfers between steps (#69701) by @njhill
* [Perf][Model] FireRedASR2: pad audio features to the batch's longest audio instead of 30 s (#69678) by @Bany-Zhao
* [Bugfix] Use the public Gluon reinterpret API for Inkling 2 (#69666) by @nv-fszarwacki
* [Bugfix][Frontend] Kimi K3: accept strict tool schemas with a `$ref` into their own property tree (#69622) by @AndreasKaratzas
* [ROCm][CI] Bound the logprob shift in the per-token-head KV accuracy test; run all prompts for int4 (#69603) by @gchinora
* [CI][XPU] Re-enable KV and EC connector tests in Intel GPU CI (#69581) by @zxd1997066
* [Bugfix][Model] Hy4 VL: emit encoder graph axis keys only with video (#69573) by @AndreasKaratzas
* [ROCm][Perf] Skip chunked-context metadata in ROCM_AITER_FA builders whose layers are all sliding-window (#69541) by @dorado269
* [KV Offload] Remove O(n) heap compaction stalls in CPU LRU policy (#69540) by @dorado269
* [Rust Frontend][gRPC] Stream KV cache events (#69539) by @JulienDarve
* [Perf][ROCm][Attention] gfx115x: 16-token tiles for wide heads in kernel_paged_attention_2d (#69521) by @lijipeng787
* [Perf][MoE] Cut per-layer host overhead in Humming MoE experts (#69504) by @Abhayrkhot
* [Bugfix][Model] Inkling 2: stop Triton %16 recompiles in prefill attention (#69452) by @simon-veitner-redhat
* [Bugfix][Model] MiMo-V2.6: apply ViT attention sink as a softmax-only logit (#69436) by @laszkiewiczp
* [LoRA][Perf] Route absorbed MLA kv_b_proj through Punica (#69435) by @linitra24
* [Perf][Gemma4] Run attention and FFN only for logit rows in the last KV-producing layer (#69422) by @rubenmarias
* [Bugfix] Hy4-flash Engram: hash padded-vocab ids as pad, reject microbatching (#69404) by @simon-veitner-redhat
* [Bugfix][MM] Bypass receiver MM cache for pre-rendered features items (#69392) by @noooop
* [Bugfix][ROCm][Quantization] Use kFp8StaticChannelSym for FBGEMM & ModelOpt per-channel FP8 (#69390) by @gwokhou
* [ROCm][Perf] AITER FA: build the chunk token-to-row table with a search (#69380) by @amd-mghanimi
* [ROCm][Perf] AITER FA: build the extend metadata without a host sync (#69378) by @amd-mghanimi
* [NIXL] Allow Mamba/SSM hybrids under PP and DCP in push mode (#69369) by @abmfy
* [Frontend] Add multimodal options to offline pooling APIs. (#69357) by @noooop
* [LoRA] Make embedding and lm_head LoRA opt-in (#69354) by @linitra24
* [Bugfix][KV Offloading] Size CPU offload chunks by the largest pipeline stage (#69348) by @xsxszab
* [Bugfix][Frontend] Reject non-integer logprobs values in CompletionRequest (#69334) by @QRMM
* [KV Offload] Register KVCR's kvcr_unserved_blocks metric (#69317) by @djangoz-nv
* [Perf][Model] Export Bailing V2.5 linear attention prefill checkpoints (#69244) by @JaredforReal
* [Frontend][Responses] Support client-executed tool search (#69211) by @YaashuDave
* [Perf][MoE] Tune batch-invariant Qwen3-30B FP8 on Blackwell (#69184) by @yifanFengg
* [ROCm][MoE] Support MiniMax MXFP4 checkpoints in the AITER Triton W4A16 backend (#69179) by @ZhengGong-amd
* [Model][Hardware] Inkling 2: run on Ampere and Ada (SM80/SM86/SM89) (#69165) by @Ar4ikov
* [Bugfix] Defer Nemotron diffusion prompt logprobs until first token output (#69143) by @hlin99
* [ROCm][Perf] wvSplitK: packed bf16 dot on gfx950, YTILE=2 fallback for partial tiles (#69142) by @mawong-amd
* [Tool Parser] Fix MiniCPM5 XML tool calls (#69128) by @cyxu0401
* [Model] Add MiniCPM5-15B-A2.5B support (#69127) by @cyxu0401
* [Perf][Attention] Enable ShardQ for Hopper native sparse FA3 (#69125) by @wjinxu
* [ROCm][Perf][DSv4] gfx942 sparse MLA decode: one workgroup per 32 heads (#69090) by @ZhengGong-amd
* [Bugfix][Multimodal] Validate image file sizes before loading (#69078) by @Woolgathererer
* [Feature][Spec Decode] Enable VLM hidden states extraction (#69064) by @HangruiCao2000
* [Perf] Use Humming instead of per-forward dequantization for WNA16 linear layers, 1.1~3.4x E2E throughput improvement (#69020) by @sfeng33
* [Bugfix][Rust Frontend] Cap batched completion prompts at VLLM_MAX_COMPLETION_PROMPTS, like Python (#68988) by @Pushkal-Gupta
* [LoRA][MoE] Match plain checkpoint names on LoRA-wrapped experts (#68978) by @aoshen02
* [MoE][FP8] Let out-of-tree platforms register FP8 MoE experts (#68968) by @R3hankhan123
* [CPU][Zen] Pass f32 weight scales to zentorch dynamic qlinear (#68918) by @Rakul-Chauhan
* [Perf][KV Offload] Avoid unnecessary store fences during async loads (#68860) by @Alex-ai-future
* [Perf][KV Offload] Coalesce adjacent hit source ranges (#68845) by @Alex-ai-future
* [Bugfix][SM120][MLA] Enable dense prefill for FlashInfer sparse MLA (#68818) by @lingxling
* [Bugfix][ROCm][MiniMax-M3] Drop the gfx942 native QK-norm/RoPE fallback (#68806) by @afriedri-amd
* [XPU][Tests] Enable 4 new tests on XPU (#68753) by @pmanczak
* [ROCm][Recipe] Add Qwen3-30B-A3B-Thinking-2507 with an AMD PTPC FP8 variant (MI300X/MI325X/MI350X/MI355X, TP1) (#68682) by @mjkvaak-amd
* [ROCm][Recipe] Qwen3-235B-A22B-Instruct-2507: add AMD MXFP4 variant (MI350X/MI355X, TP1) (#68681) by @mjkvaak-amd
* [ROCm][Recipe] Llama-3.3-70B-Instruct: add AMD FP8 variant (MI300X/MI325X/MI350X/MI355X, TP1) (#68680) by @mjkvaak-amd
* [ROCm][Recipe] Mistral Large 4: MI325X block-FP8 path with greedy DSpark (#68666) by @xaguilar-amd
* [Bugfix][Pooling] Apply --default-chat-template-kwargs to pooling chat requests (#68664) by @hungnnvidia
* [ROCm][MiniMax] Enable UMBP KV offloading with M3 and M3.1 mono decode (#68646) by @maralbahari
* [Feature][DP] Make coordinator startup timeout configurable (#68635) by @Ronald1995
* [Bugfix][Quantization][Model] Apply the quantization checkpoint mapper in the DeepSeek-V3.2 MTP loaders (#68632) by @liuyumoye
* [Bugfix][Multimodal] Match multimodal token counts to the processor for Unlimited-OCR, DeepSeek-OCR, MiniCPM-V 4.6 and MiniCPM-OCR (#68623) by @subhashpolisetti
* [Feature][EPLB] Run async policy computation in a persistent subprocess (#68606) by @freyfwt
* [XPU] Enable DSpark batch-sharded sequential sampling (#68598) by @yma11
* [Bugfix][Multimodal] Size video placeholders from the processor's sampled output in LLaVA, Qwen3-VL, Molmo2 and GLM-4.1V (#68583) by @Jaeyeong-CHOI
* [RL][Weight Transfer] IPC: sync the trainer before an unpacked send on one rank (#68578) by @hao-aaron
* [Model][LoRA] Enable LoRA for Nomic BERT embedding models (#68577) by @LantaoJin
* [Bugfix][Rust Frontend] Keep the most likely candidate's logprob when /v1/completions top_logprobs keys collide (#68488) by @spped2000
* [Frontend][Multimodal] Load processed multimodal tensors from S3 in /inference/v1/generate (#68477) by @zhxchen17
* [2/4][Rust Frontend] Add basic shm mm cache support (#68476) by @Isotr0py
* [Bugfix][DeepSeek v4.1] Align with `deepseek-recipe`: treat special tokens as plain text when part of user message or content read (#68468) by @fxmarty-amd
* [Perf][BatchInvariant] Use breakable CUDA graphs for MXFP4 models (#68467) by @imthomp
* [CI][Test] Make Inductor deterministic in the PP equivalence test (Cohere norms) (#68396) by @khluu
* [Bugfix][ROCm][MoRIIO] Skip layers sharing another layer's KV cache in WRITE mode (#68374) by @kliuae
* [Refactor] Allow worker subclasses to override Triton validation (#68320) by @Ronald1995
* [Feature][Rust Frontend] Support mm_payload "metadata" in render and metadata-only features in generate (#68274) by @subhashpolisetti
* [KV Connector][Bugfix] Mooncake store: do not count scheduled spec-decode drafts in a new request's save length (#68262) by @stu-cao
* [Bugfix][ROCm][DSv4.1] Fix online fp8_per_channel on gfx942 with and without --monokernel (#68189) by @frida-andersson
* [KV Offload] Report CPU chunk eviction metrics (#68178) by @Etelis
* [ROCm][Quantization] Re-quantize block-FP8 MoE experts to int4 on gfx942 (#68150) by @xaguilar-amd
* [Bugfix][Multimodal] Pass FlashInfer metadata in the Qwen3-Omni audio encoder (#68083) by @Jaeyeong-CHOI
* [RL] Sharded RDT on the load plan (#68038) by @hao-aaron
* [ROCm][DSv4.1] gfx942 large-step MoE for decode steps above the mono limit (#68033) by @maeehart
* [Perf][UMBP] Default the embedded DRAM pool to 0.99/0.97 eviction watermarks (#67944) by @isytwu
* [Perf][UMBP] Ask the other ranks only about objects the first rank holds (#67943) by @isytwu
* [Bugfix][UMBP] Restore Mamba hybrid prefixes at boundaries inside attention blocks (#67942) by @isytwu
* [Doc][ROCm] DeepSeek-V4.1-Flash: enable adaptive DSpark verification on MI300X, MI325X, MI350X and MI355X (#67930) by @tuukkjs
* [XPU] Prefer W8A8 FP8 linear kernel on Xe3p, W8A16 elsewhere (non-block and block FP8) (#67891) by @zufangzhu
* [Bugfix] Run FlexAttention on hybrid models with large KV blocks (#67859) by @ldkhang1201
* [ROCm] Enable Octave KV on RDNA4 with native HIP kernels (#67844) by @big-yellow-duck
* [Bugfix][CPU] Skip unused embedding packs and refresh tied LM heads (#67782) by @Totoro-qaq
* [ROCm][Spec Decode] Add get_top_tokens to the GLM-5.2 / DeepSeek-V3.2 AMD MTP drafter (#67704) by @phambinhfin
* [Bugfix][Compile] Keep instances built before support_torch_compile decoration callable (#67686) by @JonSnow1807
* [ROCm][Model] Add Inkling 2 Small support on ROCm (#67685) by @indivats
* [Bugfix][Rust Frontend] Accept LoRA adapter IDs for tokenization (#67616) by @ItsM0rty
* [Model] Add Alpamayo 2 Edge (reasoning model) (#67585) by @whitesscott
* [ROCm][Perf][Muse Spark] Add MI350P fused-MoE config for E=64,N=4096 (#67580) by @mpashkovskii
* [KV Offload] Add tiering lookup sync time counters, deprecate the sync delay histogram (#67535) by @AdvayMonga
* [KV Connector][Mooncake] Support KV cache reuse across different PP sizes or layer partitions (#67532) by @xsxszab
* [Bugfix][Spec Decode] Isolate Mistral EAGLE draft configuration (#67515) by @sragrawal
* [Perf] Batch per-output sample logprobs in EngineCoreOutputs for transport (#67506) by @snivertynv
* [XPU][CI] Build and reuse XPU base image across CI runs (#67428) by @RyanMa29
* [ROCm][Perf][Muse Spark] Run the PTPC FP8 routed experts through AITER with `--moe-backend aiter` (#67392) by @mjkvaak-amd
* [ROCm][Muse Spark] Ulysses sequence parallelism for TEP prefill (#67380) by @mawong-amd
* [Spec Decode] Hierarchical LM head for drafters (#67300) by @jiaji-huang
* [Bugfix][Docker] Keep vLLM's OpenTelemetry versions when installing KV connectors (#67274) by @YaashuDave
* [Bugfix][ROCm][MoRIIO] WRITE mode free prefill blocks released during prefill or under reused transfer id (#67218) by @kliuae
* [ROCm][Attention] AITER FA: FP8-query prefill attention (use_prefill_query_quantization) (#67145) by @mawong-amd
* [Bugfix][Multimodal] Size the Gemma 4 profiling dummies to their token budgets (#67112) by @subhashpolisetti
* [Bugfix] Keep warmup block IDs within each KV block pool (#67084) by @MatthewBonanni
* [Bugfix] Fix FlashAttention DiffKV DCP output shape (#66993) by @bzsuni
* [Bugfix][KV Offload] Keep shared sliding-window blocks offloadable (#66959) by @Alex-ai-future
* [Docs][Multimodal] Point the UUID docs at the security guidance and fix a stale note (#66923) by @Eliaaazzz
* [Perf] Packed varlen audio encoder for fixed-window audio encoder (Qwen2-Audio) (#66820) by @Zhang9628
* [Perf][Sampler] Exact Triton top-k/top-p kernel, ~3x faster (#66792) by @tomasruizt
* [ROCm][Perf][Kimi-K3] Merge the MoE router, latent, and shared gate_up bf16 GEMMs (#66736) by @nsusanto
* [Kernel][Perf] Add fused MoE FP8 config for DeepSeek-V2-Lite on RTX 5090 (#66621) by @rajJayakumar
* [Perf][MoE] Raise the SM100 Triton fallback bound in TritonOrCutlassExperts to 32 tokens (#66562) by @DemisEom
* [Feature][KV Connector][Mooncake] Support HiSparse host-pool imports (#66502) by @wjinxu
* [ROCm][Perf] Use 64 split-KV segments for small decode batches on gfx942 (#66485) by @tc3oliver
* [ROCm][Perf] Tune MXFP4 MoE tiles on gfx942 (#66484) by @tc3oliver
* [−0.2 min][CI] Speed up image builds: arm64 CPU registry cache + sccache, uncapped Rust relink (#66438) by @latioswang
* [Perf][DSA] Rank BF16 prefill indexer logits with DeepSelect by default on SM100 (#66352) by @guanzheh
* [Bugfix] Use 64-bit row offsets in the block-FP8 Triton GEMM (#66200) by @waynehacking8
* [Perf][DSA] Keep ShardQ projections sequence-sharded under SP (#66041) by @pisceskkk
* [Bugfix][EPLB] Fix startup hangs with a pipeline stage that has no MoE layers (#66013) by @mrn3088
* [Recipe] Kimi-K3.1-Pro: add MI325X (gfx942) single-node TP8 with DCP8 (#65958) by @xaguilar-amd
* [Docs] Prepare PaddleOCR-VL recipe for the Ascend owner overlay (#65894) by @Miiikuuu
* [Recipe] Update Zhenwu Kimi-K3.1-Pro settings (#65865) by @1195343015
* [Bugfix][MM] Do not offer cuDNN FP8 ViT attention on SM 12x (#65783) by @hclsys
* [Model] Add LoRA support for Reflection Beam (#65764) by @SumanthRH
* [Triton] Enable tunable BLOCK_SIZEs based on current plarform (#65708) by @fadara01
* [Bugfix][ROCm][MoRIIO] READ: fail only the requests of a failed handshake, not the decode engine (#65690) by @amd-weisun
* [Mamba] Store ReplaySSM ring trackers in the Mamba page for Mamba2 and GDN; put the dt ring last (#65510) by @tomeras91
* [Kernel][Perf] Do not split rows no longer than k in `top_k_per_row_decode` (#65427) by @xaguilar-amd
* [Bugfix][Distributed] Raise a clear error when FlashInfer PCIe IPC all-reduce lacks CUDA peer access (#65192) by @aagallo
* [Perf][MRV2][Mamba2] Fuse aligned metadata CUDA graph inputs (#65182) by @RishiParsai01
* [Doc][ROCm] Add verified MI300X and MI325X entries to Qwen3.8-27B recipe (#65021) by @phambinhfin
* [Rust Frontend] Add `/v1/messages` support (#64998) by @sagearc
* [Bugfix][MRV2] Preserve MTP query lengths in idle DP batches (#64878) by @xie-tj
* [XPU] Add tests for DCP and cache op (#64847) by @yma11
* [ROCm] Skip RTLD_GLOBAL libtorch_cpu.so promotion when HSA_TOOLS_LIB is set (#64752) by @gurpreet-dhami
* [ROCm][MoRIIO] Support DCP for decode instance in PD disaggregated serving with MoRI WRITE mode (#64722) by @kliuae
* [Bugfix][UMBP] Reject DRAM watermarks that keep MORI from evicting (#64676) by @AndreasKaratzas
* [ROCm][Perf] Add MI325X TP4 FP8 fused MoE config for Qwen3.8-Flash-Next (#64662) by @tc3oliver
* [Perf][GDN] Use FlashInfer's regular prefill route for short batches (#64621) by @emmericp
* [Bugfix][Tokenizer] Honor generation controls in DeepSeek V3.2 (#64493) by @Alex-ai-future
* [DSv4.1][PCP] Support image input (#64435) by @xijiaat
* [Bugfix][RL] Destroy the previous NCCL communicator when the weight-transfer engine is re-initialized (#64335) by @hivaze
* [ROCm][Kernel] Add AITER Triton MXFP8 linear kernel for CDNA4 (#64089) by @afriedri-amd
* [Bugfix] Preserve FlexAttention block masks across compiled builds (#63985) by @maithilijoshi20
* [Bugfix][Multimodal] Return 422 when a media URL is unreachable after retries (#63916) by @davidjpyu
* [ROCm][Muse Spark] Support EPLB with FP8 and BF16 experts (#63729) by @mjkvaak-amd
* [Feature][ROCm] Add MoRI-IO data transport for the EC CPU connector (#63674) by @nitsingh2
* [Bugfix] Honor child engine IDs in MultiConnector (#63353) by @bzsuni
* [Model] dots.ocr: support encoder CUDA graph (#63074) by @LLBeYourself
* [MyPy][9/N] Parent rollups and enable `tests/` (#62891) by @hickeyma
* [Test][KV Offload] Cover sliding-window canonical TP round trips (#62861) by @AmitEtelis
* [ROCm][Perf] Extend ROCM_SEGMENTED_ATTN to D=512 for Gemma 4 (#62666) by @big-yellow-duck
* [ROCm] Update ROCm to 10.1 and MORI to v1.2.4 and amd-smi fixes (#62536) by @rasmith
* [ROCm][CI] Bump the ROCm 10.1 image to torch 2.14 (#62530) by @Rohan138
* [Bugfix][KV Offload] Deduplicate replicated GQA heads in canonical storage (#62160) by @xiaoba17
* [AMD][DSV4.1Flash] Quantize MoE activations to MXFP8 before the MoRI dispatch (#61962) by @heachary
* [Bugfix][LoRA] Account for CLIP CLS rows in LLaVA tower mappings (#61799) by @YaoleWu
* [Bugfix] Apply the missing prefill decay step in lightning attention (#61735) by @maithilijoshi20
* [Bugfix] Reserve peer microbatch workspaces after profiling (#61584) by @maithilijoshi20
* [Bugfix][Kernel] MXFP4 cutlass MoE: fix experts quant out-of-bounds read for expert counts not divisible by 4 or 16 (#61336) by @jlqibm
* [XPU][LoRA] Support FP8 and W4A16 MoE LoRA via XpuFusedMoe hooks (#61310) by @gc-fu
* [Transformers backend] Run the output head of causal models (#61276) by @hmellor
* [Bugfix][Spec Decode] Preserve target-only tokens with narrower draft vocabularies (#61152) by @maithilijoshi20
* [ROCm] [Feat] Enable HiSparse on ROCm (#60358) by @tjtanaa
* [ROCm] gfx950: use aiter.mqa_logits for the sparse indexer prefill (#60294) by @amd-sriram
* [ROCm] Use aiter.paged_mqa_logits for the sparse indexer decode logits (#60042) by @amd-sriram
* [XPU] Enable UCX ze_ipc for NIXL KV transfer (#60025) by @zhenwei-intel
* [Bugfix][KV Offload] Preserve other writers temporary files on open failure (#59573) by @bojiang-li
* [Spec Decode][Qwen3.8] Enable fused draft metadata updates for the QSA side cache (#58449) by @bilikaz
* Add Mooncake EP all-to-all backend (#58375) by @UNIDY2002
* [RL] Deliver routed experts through shared objects scoped by cache_salt (#57968) by @aoshen02
* [Doc] Fix security endpoint inventory: dev-only RL routes, fault_tolerance, metrics (#57153) by @Sravanjangam
* [CI/Build] Broaden model-family labeling and add regression checks (#56350) by @jcotant-inferact
* [ROCm] W4A16: add group size and sym/asym to profiler scope labels (#55742) by @mgehre-amd
* [ROCm][Perf] Enable AITER fuse_qk_norm_rope_kvcache for Gemma4 (head_dim 512 + V-norm) (#53918) by @mpashkovskii
* [Model][Gemma4] Fuse post-attention residual add into pre-FFN RMSNorm (#53273) by @mpashkovskii
* [Bugfix] Fix common_broadcastable_dtype returning a lossy dtype (#51626) by @UgaTheDev
* [Misc] Remove stale level reference from CompilationConfig validator (#51621) by @UgaTheDev
* [Bugfix][Benchmarks] Count tokens, not chunks, in peak output throughput (#50677) by @decajoin
