[English](README.md) · **日本語** · [한국어](README.ko.md)

# Hair Material Baker

髪のメッシュと、完成したヘアスタイルの画像を1枚用意するだけで、色・根元から毛先へのグラデーション・毛流れ・毛束の陰影を1枚のテクスチャに焼き込んだ、不透明のゲーム用 GLB を出力します。

- **形はメッシュのまま。** ジオメトリの追加・移動はなく、三角形数も入力と同じです。
- **見た目は画像で決まります。** 同じメッシュにどんな配色でも使えます（左右ツートン、インナーカラー、毛先カラー、単色など）。
- **見えない面も自動で埋めます。** 後ろ・内側の層・下側は、正面画像の色が自然につながります。後ろ姿が違う場合は2枚目の画像を追加できます。
- **マテリアル1つ、ドローコール1回。** プリミティブ1つ、不透明マテリアル1つ、最大 2048 px のテクスチャ1枚です。

## インストール

Python 3（3.13 で動作確認）。

```powershell
git clone https://github.com/criel2019/hair-material
cd hair-material
pip install -r requirements.txt
```

## クイックスタート

リポジトリのルートで実行します。

```powershell
python -m hair_material.bake_hair "hair.glb" "hairstyle.png" --output "baked" --strand-finish clean --size 2048
```

結果は `baked/hair.glb` です。キャラクターの頭ボーンに取り付けてください。出力フォルダは存在しない名前にしてください。`--authoring` を付けると、分割したパーツと毛流れカードの確認用 GLB も出力します。

## 入力の準備

**メッシュ**
- バイナリ glTF 2.0（`.glb`）、Y-up、静的な不透明三角形メッシュ。
- シーンに髪以外が含まれる場合は、髪のノードを正確な名前で指定します：`--node "Hair Front" --node "Hair Back"`
- キャラクターに合わせ済みのメッシュも使えます（静的パーツとして読み込みます）。

**ヘアスタイル画像**
- このメッシュから作ります。無地のメッシュを正面からレンダリングし、シルエットを保ったまま色と毛流れを描き込みます（画像生成モデルに描かせても構いません）。
- 頭頂部・前髪・横髪・毛先まで髪全体が見えること。顔は入れません。背景は透明または単色。
- 標準の視点は glTF +Z 方向です。別方向の正投影画像には `--reference-view X Y Z`、余白の切り取りには `--crop LEFT TOP RIGHT BOTTOM` を使います。
- 後ろ姿が違う髪（後ろだけ入ったメッシュカラーなど）は、同じメッシュから作った後ろ画像を追加します：`--extra-reference back.png 0 0 -1`。複数指定でき、各面は自分の方を向いた画像の色を使います。
- 見えない面に独自の色がある場合（インナーカラー、色付きの内側）は、先にメッシュを解析します：`python -m hair_material.analyze_hair hair.glb --output analysis`。隠れた層ごとのレンダー（`base_layer_*.png`）と層ファイル（`layer_*.json`）を出力します。各レンダーに同じように描き込み、組で渡します：`--layer-reference layer.png analysis/layer_front_lining.json`。
- 焼き込む前に画像を確認できます：`python -m hair_material.check_reference hair.glb hairstyle.png`（`--view X Y Z` または `--layer LAYER_JSON`）。シルエットの IoU を表示し、0.90 未満なら失敗します。

## エージェントに任せる

[AGENTS.md](AGENTS.md) はコーディングエージェント（Claude Code、Codex など）向けの作業手順です。メッシュと「アッシュブロンドのボブ、ホットピンクのインナーカラー、赤いリボン」のような短いデザインを渡すと、エージェントがメッシュを解析し、どれがアクセサリーか、どの隠れた層に専用の画像が要るかを判断し、画像生成モデルで描いて確認し、質問なしで焼き込みと装飾まで行います。

## オプション

| オプション | 既定値 | 内容 |
| --- | --- | --- |
| `--strand-finish` | `legacy` | `clean` は画像の大まかな色と、毛先が細くなる生成ストロークを使い、見えない面も埋めます。推奨。 |
| `--size` | `1024` | テクスチャサイズ：512、1024、2048。 |
| `--grain` | `1.3` | 毛流れのコントラスト。 |
| `--gradient` | `1.0` | 根元〜毛先と色のコントラスト。`0` で単色。 |
| `--density` | `1.0` | 毛流れの密度。 |
| `--grain-card` | | 生成カードの代わりに自作の毛流れカードを使用。 |
| `--reference-detail` | `auto` | `off` で画像から読んだストロークを使わず、カードの毛流れのみ使用。 |
| `--layer-reference IMAGE LAYER_JSON` | | `analyze_hair` の隠れた層に描いた画像。複数指定可。`--strand-finish clean` が必要。 |
| `--root X Y Z` | 自動推定 | 頭頂部の位置（glTF 座標）。 |
| `--authoring` | オフ | 確認用 GLB も出力。 |

設定と計測値は `hair_bake.json` に保存されます。

## 出力

| ファイル | 内容 |
| --- | --- |
| `hair.glb` | テクスチャを内蔵した最終メッシュ。入力の三角形と位置を保持し、UV の継ぎ目でのみ頂点を分けます。 |
| `hair_base_color.png` | 焼き込んだテクスチャ。RGB = 色・毛流れ・陰影、A = ハイライト強度。 |
| `grain_card.png` | 焼き込みに使った毛流れカード。 |
| `hair_highlights.gdshader`、`hair_highlights.gd` | Godot 用の毛流れハイライト。 |
| `colored_hair_parts.glb`、`hair_parts_and_card.glb` | `--authoring` 時：色付きパーツと、毛流れカード上に並べたパーツ。 |

## エンジン対応と制限

`hair.glb` は不透明の metallic-roughness マテリアルを持つ標準 glTF 2.0 ファイルです。どの glTF インポーターでも、焼き込んだ色・毛流れ・陰影はそのまま表示されます。

| エンジン | 焼き込みテクスチャ | 毛流れハイライト |
| --- | --- | --- |
| Godot 4（4.7.1 で確認） | 対応 | 付属シェーダーで対応 |
| Unity | glTF インポートパッケージ経由で対応（Unity 本体に glTF インポート機能はありません） | 付属なし |
| Unreal、Blender、three.js ほか glTF ビューア | 対応 | 付属なし |

- **Godot 以外のハイライト。** 移植に必要なデータはファイルに入っています。テクスチャの A チャンネルがハイライト強度、`TANGENT` 属性が毛流れ方向です。マテリアルには `KHR_materials_anisotropy` も記述しているので、これを読むインポーターでは毛流れに沿った異方性反射が出ます。読まないインポーターでは無視されます。
- **静的メッシュのみ。** スキン・モーフターゲット・Draco / meshopt 圧縮・外部バッファ・半透明マテリアルを含む入力はエラーになります。出力にスキンウェイトはないので、頭ボーンの子にしてください。髪の揺れ（物理）はこのツールの範囲外です。
- **片面パーツと両面パーツ**は1回の焼き込みで混在できません。
- **画像はメッシュと合っている必要があります。** シルエットがメッシュと大きく違う画像（IoU 0.65 未満）は色を使わず、警告を出します。背景が透明でも単色でもない場合はエラーで止まります。

## Godot でのハイライト

インポートした `hair.glb` 内の `MeshInstance3D` に適用します。2番目の引数がハイライト強度です。

```gdscript
const HairHighlights = preload("res://hair/hair_highlights.gd")
@export var hair_mesh: MeshInstance3D

func _ready() -> void:
    HairHighlights.apply(hair_mesh, 0.27)
```

毛流れの接線に沿って、髪色を反映した細いハイライトを2本描きます。`secondary_color`、`broadness`、`band_shift` は適用後の ShaderMaterial で調整できます。

## 応用

ルールファイルの座標は正規化した glTF XYZ です。メッシュのバウンディングボックス中心が原点、最も長い辺が 1 です。

### アクセサリー（花・リボン・ヘアピン）

```powershell
python -m hair_material.decorate_hair "baked/hair.glb" "accessories.json" --output "baked-accessories"
```

各ルールで元メッシュの連結成分（`components`、0 始まり）を選び、`name`、RGB の `color`（0–255）、`roughness`・`metalness`（0–1）を指定します。髪とつながったアクセサリーは `min` / `max` の範囲で絞り込めます。出力の頂点・UV・単一プリミティブは変わりません。

```json
{
  "accessories": [
    {"name": "Satin bow", "components": [4, 5], "color": [156, 40, 68], "roughness": 0.49, "metalness": 0}
  ]
}
```

### つながった毛束の分割：`--parts rules.json`

離れた部品は自動で分割します。三つ編みなど溶接された毛束は範囲で指定します。三角形の中心が範囲内ならそのパーツに入り、先に書いたルールが優先です。`fit` は `auto`、`surface`、`ribbon`、`coil` から選びます。Y が下がる順の `path` で根元から毛先への中心線を指定できます。

```json
{
  "parts": [
    {"name": "Left braid", "min": [-0.30, -0.17, 0.13], "max": [-0.14, 0.30, 0.38], "fit": "surface"}
  ]
}
```

### 分け目：`--crown-guide crown.json`

分け目から広がる髪向けです。`root` が分け目の位置です。対象面は `components` か、近くの点 `surface_anchor` で選びます。`fade_height` の下端から上端にかけてガイドの影響が強くなります。

```json
{"components": [0], "root": [-0.12, 0.355, 0.19], "fade_height": [0.065, 0.185]}
```

### 毛束ごとの UV と手描きストローク：`--lock-layout locks.json`

溶接された面では、毛束ごとに根元→毛先の `path`（Y が下がる順）、各点の半幅 `width`、探索幅 `depth` を指定します。`facing` は外側 +Z 面が 1、反対側は -1 です。各毛束を個別に展開し、平均の毛流れ方向に沿ってまっすぐに並べます。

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

ストロークは **横位置（-1〜1）、始点、終点（根元 0〜毛先 1）、半幅、明るさの差（負は暗い）、曲がり** の順です。色は画像が決め、ストロークは明暗だけを加えます。`--lock-detail` は `authored`（既定）、`legacy`、`soft` です。

### 毛束のつなぎ目：`finish_surfaces`

```powershell
python -m hair_material.finish_surfaces "baked/hair.glb" "finish_rules.json" --output "finished"
```

`cap_anchor` に最も近いパーツの中で、`lock_anchor` に最も近い毛束に周りの前髪の色と法線をなじませます。任意の `root_blend` には `center`、`half_extent`、`normal_strength`、`sheen_scale` を指定できます。形状・UV・アクセサリーのマテリアルはそのままです。

## 参考

- [Johan Lithvall のヘアカード制作](https://lithvall.artstation.com/projects/n03aB4)：ボリューム、上層の毛流れ、アホ毛カードの役割分担。このベイカーはメッシュがボリュームを担う場合を扱います。
- [Thorsten Scheuermann, Practical Real-Time Hair Rendering and Shading（SIGGRAPH 2004）](https://history.siggraph.org/wp-content/uploads/2022/12/2004-Talks-Scheuermann_Practical-Real-Time-Hair-Rendering-and-Shading.pdf)：毛流れの接線に沿ってずらした2本のハイライト。
