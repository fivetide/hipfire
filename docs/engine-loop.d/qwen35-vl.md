routes: QwenAr

- **Qwen3.5-VL** (Qwen3.5 with a vision tower):
  the allowlisted route is image turns on one device without a drafter:
  singleton, and with `serve.vmm_batch` on the N-request scheduler, where an
  image conversation parks in a lane with its 3D M-RoPE phases. Image requests
  require explicit `engine` and keep the legacy loop under `auto`.
