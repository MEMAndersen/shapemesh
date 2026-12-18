# Gmsh version policy

- `shapemesh` requires **Gmsh 4.12 or later**. Older releases lack
  `occ.addCircleArc(..., center=False)`, which circular arcs and paths use.
- It is tested against **Gmsh 4.15.2**.
- CI runs the suite with Gmsh 4.15.2 on Python 3.12–3.15 across Linux, macOS,
  and Windows, and with the lowest supported Gmsh (4.12.0) on Linux and
  Python 3.12.
- Newer 4.x releases are expected to work.
- The supported element types are a static, curated enum. A Gmsh release that
  introduces a **new element type** requires a `shapemesh` update; unknown types
  are tolerated on read (skipped) but rejected by the writer.
