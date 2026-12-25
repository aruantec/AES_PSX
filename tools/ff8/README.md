# FFVIII Disc 1 pack builder

Use a local US Final Fantasy VIII Disc 1 (SLUS-00892) raw MODE2/2352 BIN.
The tool supports the 732,271,680-byte layout only. It reads the image and
writes a new staging folder. Keep at least 16 GB free during generation.
No game data belongs in the source tree.

```powershell
cargo run --release --locked --manifest-path tools/ff8/Cargo.toml -- "D:\Games\Final Fantasy VIII (USA) (Disc 1).bin" "D:\FF8-stage"
```

With the game closed, merge the contents of the resulting `replacements`
folder into the game's **Open replacements** folder in AES. Keep existing
custom PNGs when names match. Enable **Texture replacement** and select
GPU rendering at 2× or above. Use **Compare HD textures** to drag a split
across the image. Display shaders resume after leaving comparison.

## What the tool does

* Reads the field directory inside FIELD.BIN and decompresses MIM and
  map data. Reconstructs texture-page identifiers from packed pixels and
  palettes in PSX order. Resamples each referenced field tile at 3× with
  cubic interpolation, bounded overshoot, and neighbor pixels from the
  same map layer and animation state where available. Copies coverage
  from the original mask. Unreferenced UVs keep their native appearance.
* Scans the image and candidate sector-aligned LZS payloads for PlayStation
  TIMs with valid block dimensions. Expands palette variants, handles
  direct 16-bit color, and builds 2× blocks from complete 16×16 regions.
  The library also covers field pages that extend into unrelated VRAM.
* Writes `fields.tsv` and `images.tsv` for auditing. The raw TIM offsets
  refer to the 2048-byte data stream, excluding sector headers and ECC.
  Compressed offsets refer to the decoded stream. Counts include repeated
  references. Blank maps contribute no textures.
* AruanPSX loads the optional `tiles-2x.psxt` index on the pack worker at
  game startup. It matches SHA-256 prefixes of native RGBA blocks. Full
  PNGs take priority. The worker fills the gaps on partially matched
  pages with a 2× filter. Wholly unmatched pages use the GPU fallback
  when available. Removing the library and reopening the game restores
  ordinary PNG-only matching.

## Optional offline enhancement

The default build uses local resampling. For neural enhancement, prepare
field sheets from the same disc. Each 16×16 tile includes eight pixels of
context per side. Process the sheets with a local 3× RGB upscaler and
import them into a new staging folder. For example, with Real-ESRGAN
and the anime video v3 model already installed, run the following from
the directory containing the tools.

```powershell
$disc = 'D:\Games\Final Fantasy VIII (USA) (Disc 1).bin'
.\ff8-pack.exe $disc prep --prepare
New-Item -ItemType Directory sr-out
.\realesrgan-ncnn-vulkan.exe -i prep/sheets -o sr-out -s 3 -n realesr-animevideov3 -t 256 -f png
.\ff8-pack.exe $disc fields --apply sr-out
.\signage.ps1 .\fields\replacements .\signs
```

The import blends overlapping predictions within the same layer and
animation state and retains original transparency. Merge the field PNGs
over the default stage, keeping any hand-edited pages. The optional
Windows script uses Segoe UI to typeset the Infirmary sign. Copy the
single PNG from `signs` over the matching 3× field replacement last.
Keep the tile library from the default stage.

For additional dumped pages, build the `pages` example and supply a list
of native PNG filenames, one per line. Group horizontally overlapping
pages on a single line separated by spaces only if each starts 128 texels
after the last. Each RGB sheet uses its first page's filename.

```powershell
cargo build --release --locked --manifest-path tools/ff8/Cargo.toml --example pages
.\tools\ff8\target\release\examples\pages.exe dump pages.txt sheets
# Enlarge the sheets to exactly 4× RGB PNGs in sr-pages before importing.
.\tools\ff8\target\release\examples\pages.exe dump pages.txt imported sr-pages
```

The neural upscaler runs offline. Runtime texture coverage depends on
page and tile matches.

## Optional higher polygon field models

Use Python 3.10+ and the same USA Disc 1 image. The output directory must
be new. Model extraction does not require the neural upscaler.

```powershell
python tools/ff8/models.py $disc .\field-models
```

Copy `field-models/models.psxm` into the game's existing `replacements`
folder beside the PNG pages. Reopen the game with GPU rendering, a scale
of at least 2× and **Texture replacement** enabled. **Compare HD textures**
uses original geometry on the original side. To keep the HD textures and
compare just the meshes, move `models.psxm` out of the folder and reopen
the game. Keep `geometry.tsv` for reference. Parts can appear multiple
times when different scenes reuse the same mesh.

The generator extracts MCH and field archive geometry, bone membership
and face UVs. It estimates smooth edge points using corner-angle weighted
normals in bone space. The hardware renderer matches visible UV groups
and estimates a local projection per bone from the game's animated
corners. It evaluates curved triangles in quarter steps, retaining draw
order and original materials. The counts in the report are upper bounds.
Uncertain UVs, poorly constrained poses, creases, mixed-bone edges and
flat regions can keep original geometry. There is no new skeleton,
battle mesh replacement, movie enhancement or 3D conversion of the
painted backdrops. The game image, game logic and saves are unchanged.

Format references for [MCH](https://qhimm.ifcaro.net/qhimm/index.php/FF8/FileFormat_MCH/)
and [field model archives](https://qhimm.ifcaro.net/qhimm/index.php/FF8/FileFormat_ONE/).

Field structure reference: [Qhimm FFVIII PlayStation media notes](https://qhimm.ifcaro.net/qhimm/index.php/FF8/PlaystationMedia/).
The US sector offsets and page layout were checked against this disc.

