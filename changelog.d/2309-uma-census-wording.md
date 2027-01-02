### Internal

- **Docs:** the "Free device memory on unified memory" paragraph of `docs/CONFIG.md` states the GTT census rule of #1595: the pool credit needs every existing amdgpu `mem_info_gtt_used` counter read, and the census skips a card that has no such counter, for example an i915 or xe card (HIPF-2309).
