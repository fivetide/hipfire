routes: RaonAr RaonSpec
auto gfx1151: raon_routes

- **Raon-1-mini** (arch 19):
  the allowlisted routes are AR and DFlash2 on one device. On gfx1151 only,
  `auto` runs single-device loads (AR, or DFlash2 with its speculator) on the
  engine loop. Raon-1-mini on another arch, with another speculator or on
  several devices keeps its legacy loop.
