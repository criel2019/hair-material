**English** · [日本語](README.ja.md) · [한국어](README.ko.md)

# Hair Material Baker

Give it a hair mesh and one image of the finished hairstyle. You get back an opaque, game-ready GLB with colour, root-to-tip gradient, strand grain and clump shading baked into a single texture.

- **The mesh sets the shape.** No geometry is added or moved, and the triangle count stays the same.
- **The image sets the look.** Any colour layout works on the same mesh: split two-tone, inner colour, coloured tips, a single colour.
- **Unseen surfaces are filled in.** The back, inner layers and undersides continue the colours of the front view. A different back can be given as a second image.
- **One material, one draw call.** One primitive, one opaque material, one texture up to 2048 px.

## Install

Python 3 (tested with 3.13).

```powershell
git clone https://github.com/criel2019/hair-material
cd hair-material
pip install -r requirements.txt
```

## Quick start

Run from the repository root.

```powershell
python -m hair_material.bake_hair "hair.glb" "hairstyle.png" --output "baked" --strand-finish clean --size 2048
```

The result is `baked/hair.glb`. Attach it to your character's head bone. The output folder must not already exist. Add `--authoring` to also export review GLBs of the separated parts and the strand card.

## Preparing the inputs

**Mesh**
- Binary glTF 2.0 (`.glb`), Y-up, static opaque triangles.
- If the scene contains more than hair, select the hair nodes by exact name: `--node "Hair Front" --node "Hair Back"`.
- A mesh already fitted to a character is fine; it is read as a static part.

**Hairstyle image**
- Make it from this mesh: render the plain mesh from the front, then paint (or have an image model paint) the colours and strands while keeping the silhouette.
- Show the whole hairstyle: crown, bangs, sides and ends. No face. Transparent or single flat-colour background.
- The default view is from glTF +Z. For another orthographic view use `--reference-view X Y Z`. Trim margins with `--crop LEFT TOP RIGHT BOTTOM`.
- If the back looks different (a streak on the back, for example), add a back image made from the same mesh: `--extra-reference back.png 0 0 -1`. Repeat the option for more views; each surface takes its colour from the view that faces it.
- If hidden surfaces have a colour of their own (an inner colour, a coloured lining), analyse the mesh first: `python -m hair_material.analyze_hair hair.glb --output analysis`. It renders each hidden layer (`base_layer_*.png`) with its layer file (`layer_*.json`). Paint over each render the same way and pass the pair: `--layer-reference layer.png analysis/layer_front_lining.json`.
- Check an image before baking: `python -m hair_material.check_reference hair.glb hairstyle.png` (add `--view X Y Z` or `--layer LAYER_JSON`). It prints the silhouette IoU and fails below 0.90.

## Let an agent do it

[AGENTS.md](AGENTS.md) is a workflow for coding agents (Claude Code, Codex and others). Give the agent the mesh and a short design such as "ash blonde bob with a hot pink inner colour and a red bow". It analyses the mesh, decides which parts are accessories and which hidden layers need their own image, paints and checks the images with an image model, then bakes and decorates without further questions.

## Options

| Option | Default | Effect |
| --- | --- | --- |
| `--strand-finish` | `legacy` | `clean` uses the image's broad colour with generated tapered strokes and fills unseen surfaces. Recommended. |
| `--size` | `1024` | Texture size: 512, 1024 or 2048. |
| `--grain` | `1.3` | Strand contrast. |
| `--gradient` | `1.0` | Root-to-tip and colour contrast. `0` gives one flat colour. |
| `--density` | `1.0` | Strand frequency across the hair. |
| `--grain-card` | | Your own strand card instead of the generated one. |
| `--reference-detail` | `auto` | `off` uses card strands only, without strokes read from the image. |
| `--layer-reference IMAGE LAYER_JSON` | | A painted hidden layer from `analyze_hair`. Repeatable. Needs `--strand-finish clean`. |
| `--root X Y Z` | estimated | Crown position in glTF coordinates. |
| `--authoring` | off | Also export review GLBs. |

Settings and measurements are written to `hair_bake.json`.

## Outputs

| File | Contents |
| --- | --- |
| `hair.glb` | Final mesh with the embedded texture. Input triangles and positions are kept; vertices are split only at UV seams. |
| `hair_base_color.png` | The baked texture. RGB = colour, grain and shading. A = highlight strength. |
| `grain_card.png` | The strand card used for the bake. |
| `hair_highlights.gdshader`, `hair_highlights.gd` | Godot strand highlights. |
| `colored_hair_parts.glb`, `hair_parts_and_card.glb` | With `--authoring`: coloured parts, and parts laid out on the strand card. |

## Engine support and limits

`hair.glb` is a standard glTF 2.0 file with an opaque metallic-roughness material, so any glTF importer shows the baked colour, grain and shading.

| Engine | Baked texture | Strand highlights |
| --- | --- | --- |
| Godot 4 (tested on 4.7.1) | Yes | Yes, with the included shader |
| Unity | Yes, through a glTF import package (Unity has no built-in glTF import) | Not included |
| Unreal, Blender, three.js and other glTF viewers | Yes | Not included |

- **Highlights outside Godot.** The file carries what a port needs: the texture's alpha channel is the highlight strength and the `TANGENT` attribute is the strand direction. The material also declares `KHR_materials_anisotropy`; importers that read it show anisotropic reflection along the strands, others ignore it.
- **Static meshes only.** Input with skinning, morph targets, Draco or meshopt compression, external buffers or transparent materials is rejected. The output has no skin weights: parent it to the head bone. Hair physics is not part of this tool.
- **One-sided and two-sided parts** cannot be mixed in one bake.
- **The image must match the mesh.** If an image's silhouette differs a lot from the mesh (IoU below 0.65), its colours are not used and a warning is printed. A background that is neither transparent nor one flat colour stops the bake with an error.

## Godot highlights

Apply to the `MeshInstance3D` inside the imported `hair.glb`. The second argument is the highlight strength.

```gdscript
const HairHighlights = preload("res://hair/hair_highlights.gd")
@export var hair_mesh: MeshInstance3D

func _ready() -> void:
    HairHighlights.apply(hair_mesh, 0.27)
```

It draws two narrow highlights along the strand tangents, tinted by the hair colour. Tune `secondary_color`, `broadness` and `band_shift` on the resulting ShaderMaterial.

## Advanced

Rule files use normalized glTF XYZ: the origin is the centre of the mesh bounding box and the longest side is 1.

### Accessories (flowers, ribbons, hairpins)

```powershell
python -m hair_material.decorate_hair "baked/hair.glb" "accessories.json" --output "baked-accessories"
```

Each rule selects connected components of the source mesh (`components`, numbered from 0) and sets `name`, RGB `color` (0–255), `roughness` and `metalness` (0–1). Accessories joined to the hair can be limited with `min` / `max` boxes. The output keeps the same vertices, UVs and single primitive.

```json
{
  "accessories": [
    {"name": "Satin bow", "components": [4, 5], "color": [156, 40, 68], "roughness": 0.49, "metalness": 0}
  ]
}
```

### Splitting welded locks: `--parts rules.json`

Separate pieces are split automatically. For braids or locks welded together, give boxes: a triangle whose centre lies in a box joins that part, and earlier rules win. `fit` is `auto`, `surface`, `ribbon` or `coil`. A `path` with descending Y sets the root-to-tip centre line.

```json
{
  "parts": [
    {"name": "Left braid", "min": [-0.30, -0.17, 0.13], "max": [-0.14, 0.30, 0.38], "fit": "surface"}
  ]
}
```

### Parting: `--crown-guide crown.json`

For hair that spreads from a parting. `root` is the parting point. Select the surface with `components` or a nearby `surface_anchor`. The guide fades in from the bottom to the top of `fade_height`.

```json
{"components": [0], "root": [-0.12, 0.355, 0.19], "fade_height": [0.065, 0.185]}
```

### Per-lock UV and hand-placed strokes: `--lock-layout locks.json`

For welded surfaces, mark each lock with a root-to-tip `path` (descending Y), a half-`width` per point and a search `depth`. `facing` is 1 for the outer +Z side and -1 for the opposite side. Each lock is unwrapped on its own and straightened along its average strand direction.

```json
{
  "locks": [{
    "name": "Central fringe",
    "path": [[-0.13, 0.337, 0.302], [-0.15, 0.24, 0.428], [-0.135, 0.025, 0.461]],
    "width": [0.018, 0.042, 0.032],
    "depth": 0.064,
    "strokes": [
      [-0.32, 0.05, 0.98, 0.076, 0.135, 0.13],
      [0.25, 0.19, 0.98, 0.082, 0.103, -0.09]
    ]
  }]
}
```

A stroke is **across position (-1 to 1), start, end (root 0 to tip 1), half-width, brightness change (negative is darker), bend**. The image still sets the colour; strokes only add light and shade. `--lock-detail` is `authored` (default), `legacy` or `soft`.

### Strand joins: `finish_surfaces`

```powershell
python -m hair_material.finish_surfaces "baked/hair.glb" "finish_rules.json" --output "finished"
```

Blends the colour and normals of the surrounding bangs into the strand nearest `lock_anchor`, inside the part nearest `cap_anchor`. Optional `root_blend` takes `center`, `half_extent`, `normal_strength` and `sheen_scale`. Geometry, UVs and accessory materials are kept.

## References

- [Johan Lithvall, hair card production](https://lithvall.artstation.com/projects/n03aB4): separating volume, top-layer strands and flyaway cards. This baker covers the case where the mesh already provides the volume.
- [Thorsten Scheuermann, Practical Real-Time Hair Rendering and Shading (SIGGRAPH 2004)](https://history.siggraph.org/wp-content/uploads/2022/12/2004-Talks-Scheuermann_Practical-Real-Time-Hair-Rendering-and-Shading.pdf): two shifted highlights along the strand tangent.
