# How MSFS airport packages differ (fork notes)

Each developer lays out jetways, ground and night lighting their own way. A converter fix for one package must name which
style it handles. Found while converting Jetbeam KPHX, inibuilds KDFW, Sim Design Group HECA and FSimStudios CYYC (2026-12).

| | Jetbeam KPHX | inibuilds KDFW | FSimStudios CYYC (via Orbx) |
|---|---|---|---|
| Sim / airport record | MSFS 2024, 0x0113 | MSFS 2024, 0x0113 | MSFS 2020, 0x0056 |
| Model library | modelLib.BGL | modelLib BGLs | `yyc-modelib.BGL` (found by its 0x2B section, not its name) |
| Jetways | 0x00DE, 128 bytes, lat/lon doubles at 0x3E, title at 0x64 | same as KPHX (156) | 0x00DE, 96/104 bytes: gate/number at 6, then an embedded 0x0019 SimObject placement at 18 (lon/lat dwords at +4/+8, heading u16 at +22, scale f32, title length u32, title, zero padding). No doubles. |
| Jetway models | SimObjects with rigged XML | SimObjects, 16 models for 227 gate titles | 2 SimObjects (`FSS-CYYC-JW`: plain and with stairs) |
| Ground | vertex colour/alpha blend in GP_LAYER1..5 (COLOR_0 varies) | texture-alpha layers `ini_KDFW_GP_*_Layer<n>`: an OPAQUE `Main_Layer0` (4x4 asphalt, 8x8 concrete), then grunge, tile, oil, marking decals | texture-alpha layers built with ModelConverterX (every vertex colour 1, no ASOBO material extensions): `SAT_DIRT_Layer` (opaque 4096 px satellite photo of the whole field), `Sat_AO_Layer` (black, 84 % over grass), `Cement_Base` (opaque concrete), `AsphaltBase` (40 % asphalt wash), then `Cement_Overlay1/2`, `Edges`, `DirtandDetails`, paint |
| Interior night | emissive maps, dimmed to 15 % by xp_rules | emissive maps | no emissive at all; `TerminalNewLighting` is a mesh-less model of 90 omni `ASOBO_macro_light` points at 9-19 m, intensity 15-25 |
| Light intensity scale | 3000-10000 | 200-2000 | 15-25 |

## What the converter does with each (commit d8ad2bb)

- **Jetways**: `airport_layout._parse_jetway` reads the 2024 form, else `_parse_jetway_2020`. CYYC: 0 -> 51 working jetways.
- **Ground**: `ground_bake.ground_model` takes vertex-blend layers (bake, as before). `ground_bake.layer_model` takes
  texture-blend layers that are flat (height spread under 0.15 % of length) and cover 50,000 m2 or more of non-paint triangles.
  When one has pavement or photo materials, in overlay mode:
  - pavement base materials (`material_class` concrete/asphalt; a model named `*Base` with asphalt/cement/concrete; an OPAQUE
    material named asphalt/concrete) are dropped and traced into apt.dat pavement, by coverage at any alpha for a base model;
  - photo materials (`sat`, `satellite`, `ortho`, `aerial` in model, material or texture name) are dropped: X-Plane's own
    terrain or orthophoto stands for them;
  - detail materials stay as the converted draped OBJs.
  Clutter areas (CYYC `Clutter_Area_*`, under 40,000 m2), sky-train dummies and bridges (not flat) are not layers.
- **Room lights**: steady omni lights of intensity 10-1000 reach `sqrt(intensity / 0.1)` m (6-30 m) at HDR 1.5, so the
  floors light up. Smaller fixtures and the 1000+ lights of the newer packages keep their old reach.

## Checks for the next package

1. List the 0x00DE records and their size; if `layout.jetways` is empty, look for a new form.
2. For every flat model over 300 m: does COLOR_0 vary? Which materials are opaque? Is there a photo layer?
3. Do the interiors have emissive maps? If not, look for mesh-less models of `ASOBO_macro_light` nodes, and note their
   intensity scale.
