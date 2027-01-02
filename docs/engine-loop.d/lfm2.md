routes: LfmAr LfmSpec
auto gfx1151: lfm2_text

- **LFM2.5 and LFM2-VL** (arch 11):
  the allowlisted routes are LFM2.5 dense and MoE text AR and n-gram, and
  LFM2-VL image AR. With `serve.vmm_batch`, LFM2.5 text stages engine lanes. On
  gfx1151 only, `auto` runs single-device LFM2.5 text loads (dense and MoE, no
  vision tower) on the engine loop. Such a load also needs the checks of
  `engine_auto_formats_supported`: the checks of `engine_lane_formats_supported`
  (model geometry, MoE config and lane formats), then Q8_0 embeddings, LM head
  and MoE router, Q8_0 or MQ4G256 mixer projections and dense FFN weights, and
  MQ4G256 MoE experts. An LFM2.5 load on another arch, on several devices or
  with other weight formats keeps its legacy loop. LFM2-VL keeps its legacy loop
  under `auto`: its image requests require explicit `engine`.
