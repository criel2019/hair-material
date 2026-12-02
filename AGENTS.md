# Agent workflow: from a hair mesh and a design to a finished GLB

An agent working in this repository can take a hair mesh and a short design ("ash blonde bob
with a hot pink inner colour and a red satin bow") to a finished, decorated GLB without asking
the user anything. It decides which parts are accessories and which hidden surfaces need
their own reference image, paints those images with an image model, checks them and bakes.

Ask the user only when the design itself is missing. Do not ask which component is a bow,
which views to paint or whether an inner layer needs an image: decide from the analysis below
and say what you decided in the final report.

Run all commands from the repository root. Put work files in `work/` (ignored by git) or a
folder outside the repository, for example `work/analysis/`, `work/front.png`,
`work/layer_front_lining.png`, `work/accessories.json`, `work/baked/`, `work/final/`. Output
folders of `analyze_hair`, `bake_hair` and `decorate_hair` must not exist yet; use a new name
for each run (`work/baked2`) and keep the old ones until the new result is better.

## 1. Analyse the mesh

```powershell
python -m hair_material.analyze_hair "hair.glb" --output "work/analysis"
```

Add `--node NAME` (repeatable) when the scene holds more than hair. The folder then holds:

| File | Use |
| --- | --- |
| `base_front.png`, `base_back.png`, `base_left.png`, `base_right.png` | Plain renders. Paint outer references over these. |
| `components_*.png` | The same views (front, back, left, right), each connected component in its own colour with its number. Very small components may have no number; find them in `analysis.json`. |
| `hidden_*.png` | Hidden surfaces drawn through the hair: red = inner lining, blue = hair covered by other hair. A surface counts as hidden only when no camera around and above the head sees the side a renderer shows (its winding; on a double-sided mesh, either side). |
| `base_layer_*.png`, `layer_*.json` | One render (on black) and one layer file per hidden layer. Paint layer references over these. |
| `analysis.json` | Component features, `accessory_shortlist`, `hidden` area shares, `layers`, self-test IoUs. |

Every `self_test_iou` should be about 0.95 or higher. A lower value means the mesh renders
badly from that camera; mention it in the report.

## 2. Decide the accessories

Look at `components_front.png` and `components_back.png` and read `accessory_shortlist`. The
shortlist is a hint from shape only (closed, thick, compact pieces); it cannot tell a bow from
a hair bun. Decide from the images and the design:

- A component is an accessory when it does not read as hair: a bow, flower, pin, band, clip or bead.
- Buns, braids, ahoge and separate locks are hair even when the shortlist names them.
- An accessory welded to the hair has no component of its own. Find its normalized bounds from
  `analysis.json` (`centre`, `size` of the hair component it sits in, and the images) and use a
  `min` / `max` box in the rule.

Decide the accessories before painting, and name them with their colour in `DESIGN` so the
image model does not paint them as hair. Write `work/accessories.json` for `decorate_hair`
(format in the README, "Accessories"); it recolours the accessories after the bake, so their
colour in the painted images does not matter. A box rule keeps the
component it sits in and adds both corners in the same normalized coordinates as `centre`:
`{"name": "Bow", "components": [0], "min": [x, y, z], "max": [x, y, z], "color": [r, g, b]}`. Take
colours from the design; when it names none, use a colour that suits the hair colour, and
`roughness` 0.45–0.6 for fabric, 0.25–0.35 with `metalness` 1 for metal.

## 3. Decide the reference images

Always paint the **front** image. Add others only when the design needs them. Whether the back
needs its own image often shows only after a bake: when front colours run onto the back where
the design does not put them (an inner colour reaching the outside of a ponytail), paint the
back and bake again.

| Image | Paint it when |
| --- | --- |
| Back (`base_back.png`, `--extra-reference IMAGE 0 0 -1`) | The back looks different from what the front continues to: a streak or bridge on the back, a back-only colour, a ribbon tail. |
| Side (`base_left.png` `1 0 0`, `base_right.png` `-1 0 0`) | A side is designed differently from front and back, such as a split two-tone along the side. |
| Hidden layers (`base_layer_*.png` + `layer_*.json`) | Hidden surfaces have a colour of their own: inner colour, coloured underside or lining, a hidden layer that shows when the hair moves. |

Skip the hidden layers when the hidden surfaces should look like the hair around them (one
colour, a plain gradient, coloured tips only): the bake already continues the outer colours
through. When you paint layers, paint every layer of the kind the design colours. In
`analysis.json`, `kind` is `lining` (inner side of the hair, facing the head) or `under`
(outer side of hair covered by another lock). An inner colour (the hair under the top layer
is dyed) colours both kinds; a coloured lining or cap inside alone colours only `lining`. A
partial set of one kind leaves patches.

An inner colour is a dyed under-layer, as hairdressers place it: it starts around ear or
temple level and runs to the tips, and shows only as glimpses between and under the outer
locks. The outer locks, the crown and the inside of the crown stay the base colour. Write
`DESIGN` that way: base colour on every outer lock, the inner colour only below ear level
(about the upper 40 % of a front or back image stays base colour), and on a layer image the
base colour above ear level. Skip a layer that lies above ear level (the inside of the
crown seen from below). Do not colour the whole inside of the hair.

Paint the outer images first and give the layers the same start and shade. On the painted
front (or back) image, note where the inner colour starts as a share of the hair's height and
which shade it has (inner colour glimpsed between dark locks is usually muted). Put both in
each layer's `COLOUR`: "base colour on the upper N % of every piece; below that, SHADE, the same
muted shade as the glimpses on the outside". A layer that starts the inner colour higher or
brighter than the outer images shows as a separate block of colour from the side.

## 4. Paint the images

Edit each base render with an image model that can edit an image and keep its framing. With
Codex, run it in the folder where the image should land:

```bash
printf "%s" "Use \$imagegen built-in image_gen edit. PROMPT Save the result as PNG with alpha to ./NAME.png and print the saved path." \
  | codex exec --skip-git-repo-check -s workspace-write -C . -i "/absolute/path/to/BASE_RENDER.png"
```

Pass `-i` as an absolute path: Codex resolves it from its own working folder. Keep the base
render's square canvas; a different square size (1254 instead of 1024) is fine. When the tool
fails (capacity, network, no file written), run the same prompt again; that is not a repaint
and does not count below.

Outer reference prompt (`VIEW` is `front`, `back`, `left-side` or `right-side`):

> Edit the attached orthographic VIEW 3D render (an untextured white hair mesh) into a
> full-hairstyle, hand-painted anime game texture reference, isolated on a fully transparent
> background. Treat the input as a fixed geometry template: preserve the exact silhouette,
> camera, every clump, tip, layer and opening at the same positions. Show the entire hair in
> the same single VIEW view. Color design: DESIGN Use groups of fine tapered strokes flowing
> with each existing clump, restrained soft lighting and no glossy streaks. No head, face,
> neck, text or border.

Layer reference prompt (`VIEW` is `front`, `back`, `left-side`, `right-side`, or `low front,
looking up` for `below`; `COLOUR` is the hidden colour from the design):

> The attached image is an orthographic VIEW render of only the hidden inner surfaces of an
> anime hair mesh (the parts normally covered by the outer hair), shown as untextured white
> pieces. Paint it into a hand-painted anime game texture reference, isolated on a fully
> transparent background. Treat the input as a fixed geometry template: preserve the exact
> silhouette, camera, every piece, tip and opening at the same positions, and do not fill the
> gaps between pieces. Colour of these surfaces: COLOUR Use groups of fine tapered strokes
> running from the top of each piece to its tips, restrained soft lighting and no glossy
> streaks. No head, face, text or border.

Put only colours and their placement in `DESIGN` (which part is which colour, where a streak
or gradient runs); keep the template's lighting words even when the design says "glossy",
because the shader adds the highlights. Write `DESIGN` for each view: describe what that view
shows, and say for a back or side image which colours must not appear there.

Describe colours in words; do not paste the user's reference images or other people's art
into the prompt unless the user supplied them for this purpose. Paint independent images in
parallel.

## 5. Check every image

```powershell
python -m hair_material.check_reference "hair.glb" "work/front.png"
python -m hair_material.check_reference "hair.glb" "work/back.png" --view 0 0 -1
python -m hair_material.check_reference "hair.glb" "work/layer_left_lining.png" --layer "work/analysis/layer_left_lining.json"
```

It prints the silhouette IoU and exits with 2 below 0.90. Repaint a failing image, adding
"keep every piece exactly where it is; do not add, merge or extend hair" to the prompt, up to
three repaints after the first attempt. Then use the best attempt if it reaches 0.80 and name
it in the report; below 0.80, leave that image out (the bake fills its surfaces from the
others) and say so. The bake itself still uses images down to 0.65, but such an image puts
colour on the wrong strands.
Also look at each image: it must follow the design, have no face or text, and keep the
background transparent. Check where each colour lies, not only that it appears: an outer
lock painted in the inner colour, or an inner colour filling most of the lower hair, is a
failed image even at a high IoU. Repaint it with the placement spelled out. Put each layer
image beside the outer image of the same view: the inner colour must start at the same height
and have the same shade on both. A layer image belongs to the analysis it was painted over; after
running `analyze_hair` again, check it against the new layer file and repaint when it fails.

## 6. Bake and decorate

```powershell
python -m hair_material.bake_hair "hair.glb" "work/front.png" --output "work/baked" --strand-finish clean --size 2048 `
  --extra-reference "work/back.png" 0 0 -1 `
  --layer-reference "work/layer_left_lining.png" "work/analysis/layer_left_lining.json" `
  --layer-reference "work/layer_right_lining.png" "work/analysis/layer_right_lining.json"
python -m hair_material.decorate_hair "work/baked/hair.glb" "work/accessories.json" --output "work/final"
```

Pass one `--extra-reference` per extra outer image and one `--layer-reference` per layer image.
Use the same `--node` options as the analysis. Skip `decorate_hair` when there are no
accessories. `hair_bake.json` lists each reference with its IoU; every image you passed must
appear there. A bake takes a few minutes and about 6 MB at `--size 2048`.

## 7. Report

Start with the path of the final GLB. Then list, briefly: the accessories you chose (with
component numbers), the images you painted and their IoUs, the layers you skipped and why.
Before reporting, render the GLB (Godot, Blender or a glTF viewer) from the front, back, side
and below with back faces culled, as a game shows it, and look at where each colour lies; a
passing IoU does not show that. Fix what a new image can fix before reporting: an outer colour in the wrong place (repaint or add that view) or a missing
layer colour (add the layer image). A layer colour showing on the outside of the hair is not
fixed by another image: compare `hidden_*.png` with the render and name it in the report.
Thin glimpses of a colour between outer locks (a few pixels wide in the outer image, near the
lock tips) do not survive the clean bake when they fall on outer faces rather than layer faces;
another image does not fix them either, so name them in the report.

## Thresholds

| Value | Where | Meaning |
| --- | --- | --- |
| 0.30 | `analyze_hair` `FACING` | A view faces a surface when the normal's cosine with the view exceeds this. |
| 0.25 | `analyze_hair` `HIDDEN_SEEN` | A facing surface is hidden when neither an outer view nor an exposure camera (every 22.5° around, at 0°, 30° and 60° up) sees it more than this. |
| 0.90 | `analyze_hair` `HEAD_SCALE` | Head sphere for the exposure cameras, as a share of the radius fitted to the crown. |
| 0.1 % | `analyze_hair` `REGION_SHARE` | Hidden regions smaller than this share of the hair area go back to the outer hair; smaller holes inside a hidden region join it. |
| 3 % | `analyze_hair` `LAYER_SHARE` | Layers of a kind are offered when its hidden faces cover 3 % of the hair area. |
| 0.5 %, 7 % | `analyze_hair` `VIEW_SHARE`, `LAYER_FILL` | A view gets its own layer from 0.5 % of the area and 7 % render fill; smaller groups join their next best view. |
| 0.90 | `check_reference` | Silhouette IoU a painted image must reach. |
| 0.65 | `bake_hair` | Below this IoU an image's colours are not used. |
