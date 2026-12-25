# Optional FFVIII field skins

Use Blender 3.6 in an offline staging directory with the two supplied archives
extracted as `squall/` and `quistis/`. The Blender files and PNGs sit directly
inside those folders. Keep the source files and generated pack local.

```powershell
& $blender --factory-startup --disable-autoexec -b --python-exit-code 1 --python "$repo/tools/ff8/import_models.py"
```

Copy the contents of `export/` to the game's `replacements/cast/imports/`
alongside the existing cast pack. The base `models.psxm`, matched
`cast/cast.psxc`, and `cast/faces.png` must stay installed. In the PlayStation capture settings select GPU
rendering, Auto or 2× and above, then enable **Character models** under
**HD Textures & Models**. It starts off for new and existing settings. The
setting is saved independently of **Texture replacement**. Turn it off
and on again to reload changes to existing model packs. Restart the game
when adding the first rig to an installation that had none at launch.

## Additional actors

Extract the four supplied Blender archives into sibling folders named
`seifer`, `rinoa`, `zell` and `edea` inside the same staging directory.
Place `modelstage3` (geometry.tsv and the installed models.psxm) and
`caststage` (faces.png) alongside that staging directory. From staging run

```powershell
& $blender --factory-startup --disable-autoexec -b --python-exit-code 1 --python "$repo/tools/ff8/import_cast.py"
& $blender --factory-startup --disable-autoexec -b --python-exit-code 1 --python "$repo/tools/ff8/kadowaki.py"
```

Install each matching `.rig` and `.png` pair from `export/actors/` under
`replacements/cast/imports/actors/`. The rig includes the SHA-256 of its
base pack, the atlas size and the matching part numbers. Each pair loads
independently. Duplicate bindings and mismatched packs are rejected.
Edea uses the field skeleton and omits the battle-only effects. Dr. Kadowaki
uses a custom mesh and the existing doctor portrait material. For other
armatures with one UV atlas, see `export_actor.py` for the required bone
names, units and selection.

## How it works

The converter writes two triangle lists with UVs and up to four local joint
influences per corner. The four PNGs stay unchanged. Only the body meshes
are included. The Blender actions and separate weapon meshes are omitted.

The renderer reads candidate camera-space poses from the emulated field
actor cache. It uses the parent sequence and checks projected vertices
against visible PSX polygons to identify each actor. The extra geometry is
presentation-only and falls back to the existing model path on an uncertain
match. The original game still controls the skeleton, including head turns.
The imported materials use their own faces and do not inherit the procedural
portrait expressions. One outfit per character is used across matching field
variants. Battles and movies are unchanged.

