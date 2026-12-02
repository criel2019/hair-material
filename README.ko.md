[English](README.md) · [日本語](README.ja.md) · **한국어**

# Hair Material Baker

머리 메시와 완성된 헤어스타일 그림 한 장을 넣으면, 색·뿌리에서 끝으로 가는 그라데이션·가닥 결·다발 음영을 텍스처 한 장에 구운 불투명 게임용 GLB가 나옵니다.

- **모양은 메시 그대로.** 지오메트리를 더하거나 옮기지 않고, 삼각형 수도 입력과 같습니다.
- **외형은 그림이 정합니다.** 같은 메시에 어떤 컬러 배치든 쓸 수 있습니다(반반 투톤, 이너 컬러, 끝 색, 단색 등).
- **안 보이는 면도 채웁니다.** 뒷면·안쪽 층·아랫면이 정면 그림의 색과 자연스럽게 이어집니다. 뒷모습이 다르면 두 번째 그림을 더할 수 있습니다.
- **머티리얼 1개, 드로콜 1회.** 프리미티브 1개, 불투명 머티리얼 1개, 최대 2048 px 텍스처 1장입니다.

## 설치

Python 3 (3.13에서 확인).

```powershell
git clone https://github.com/criel2019/hair-material
cd hair-material
pip install -r requirements.txt
```

## 빠른 시작

저장소 루트에서 실행합니다.

```powershell
python -m hair_material.bake_hair "hair.glb" "hairstyle.png" --output "baked" --strand-finish clean --size 2048
```

결과는 `baked/hair.glb`입니다. 캐릭터의 머리 본에 붙이면 됩니다. 출력 폴더는 아직 없는 이름이어야 합니다. `--authoring`을 붙이면 분리한 파츠와 결 카드를 확인하는 GLB도 함께 나옵니다.

## 입력 준비

**메시**
- 바이너리 glTF 2.0(`.glb`), Y-up, 정적인 불투명 삼각형 메시.
- 씬에 머리 말고 다른 것도 있으면 머리 노드를 정확한 이름으로 지정합니다: `--node "Hair Front" --node "Hair Back"`
- 캐릭터에 맞춰 둔 메시도 됩니다(정적 파츠로 읽습니다).

**헤어스타일 그림**
- 이 메시로 만듭니다. 무채색 메시를 정면에서 렌더하고, 실루엣을 유지한 채 색과 결을 그립니다(이미지 생성 모델에 맡겨도 됩니다).
- 정수리·앞머리·옆머리·끝까지 머리 전체가 보여야 합니다. 얼굴은 넣지 않습니다. 배경은 투명 또는 단색.
- 기본 시점은 glTF +Z 방향입니다. 다른 방향의 정투영 그림은 `--reference-view X Y Z`, 여백 자르기는 `--crop LEFT TOP RIGHT BOTTOM`을 씁니다.
- 뒷모습이 다른 머리(뒤쪽 브릿지 등)는 같은 메시로 만든 뒤 그림을 더합니다: `--extra-reference back.png 0 0 -1`. 여러 번 줄 수 있고, 각 면은 자기를 향한 그림의 색을 씁니다.
- 안 보이는 면에 따로 색이 있으면(속 염색, 색 있는 안쪽) 먼저 메시를 분석합니다: `python -m hair_material.analyze_hair hair.glb --output analysis`. 가려진 층마다 렌더(`base_layer_*.png`)와 층 파일(`layer_*.json`)을 만듭니다. 각 렌더에 같은 방법으로 칠하고 짝으로 넘깁니다: `--layer-reference layer.png analysis/layer_front_lining.json`.
- 굽기 전에 그림을 확인할 수 있습니다: `python -m hair_material.check_reference hair.glb hairstyle.png`(`--view X Y Z` 또는 `--layer LAYER_JSON`). 실루엣 IoU를 출력하고 0.90 미만이면 실패합니다.

## 에이전트에게 맡기기

[AGENTS.md](AGENTS.md)는 코딩 에이전트(Claude Code, Codex 등)용 작업 절차입니다. 메시와 "애시 블론드 단발, 핫핑크 속 염색, 빨간 리본" 같은 짧은 디자인을 주면, 에이전트가 메시를 분석해 어느 부분이 장식이고 어느 가려진 층에 따로 그림이 필요한지 스스로 정하고, 이미지 모델로 그려 확인한 뒤 더 묻지 않고 굽기와 장식까지 마칩니다.

## 옵션

| 옵션 | 기본값 | 내용 |
| --- | --- | --- |
| `--strand-finish` | `legacy` | `clean`은 그림의 넓은 색과 끝이 가늘어지는 생성 획을 쓰고, 안 보이는 면도 채웁니다. 권장. |
| `--size` | `1024` | 텍스처 크기: 512, 1024, 2048. |
| `--grain` | `1.3` | 결 대비. |
| `--gradient` | `1.0` | 뿌리–끝과 색 대비. `0`이면 단색. |
| `--density` | `1.0` | 결 밀도. |
| `--grain-card` | | 생성 카드 대신 직접 만든 결 카드 사용. |
| `--reference-detail` | `auto` | `off`면 그림에서 읽은 획 없이 카드 결만 사용. |
| `--layer-reference IMAGE LAYER_JSON` | | `analyze_hair`의 가려진 층에 칠한 그림. 여러 번 가능. `--strand-finish clean` 필요. |
| `--root X Y Z` | 자동 추정 | 정수리 위치(glTF 좌표). |
| `--authoring` | 끔 | 검수용 GLB도 출력. |

설정과 측정값은 `hair_bake.json`에 저장됩니다.

## 출력

| 파일 | 내용 |
| --- | --- |
| `hair.glb` | 텍스처가 들어간 최종 메시. 입력 삼각형과 위치를 유지하고, UV 경계에서만 정점을 나눕니다. |
| `hair_base_color.png` | 구운 텍스처. RGB = 색·결·음영, A = 하이라이트 강도. |
| `grain_card.png` | 베이크에 쓴 결 카드. |
| `hair_highlights.gdshader`, `hair_highlights.gd` | Godot용 가닥 하이라이트. |
| `colored_hair_parts.glb`, `hair_parts_and_card.glb` | `--authoring` 사용 시: 색을 입힌 파츠, 결 카드 위에 펼친 파츠. |

## 엔진 지원과 제한

`hair.glb`는 불투명 metallic-roughness 머티리얼을 쓰는 표준 glTF 2.0 파일입니다. 어떤 glTF 임포터에서도 구운 색·결·음영은 그대로 보입니다.

| 엔진 | 구운 텍스처 | 가닥 하이라이트 |
| --- | --- | --- |
| Godot 4 (4.7.1에서 확인) | 지원 | 포함된 셰이더로 지원 |
| Unity | glTF 임포트 패키지로 지원 (Unity 자체에는 glTF 가져오기가 없음) | 미포함 |
| Unreal, Blender, three.js 등 glTF 뷰어 | 지원 | 미포함 |

- **Godot 밖의 하이라이트.** 옮겨 구현하는 데 필요한 데이터는 파일에 들어 있습니다. 텍스처 A 채널이 하이라이트 강도, `TANGENT` 속성이 가닥 방향입니다. 머티리얼에 `KHR_materials_anisotropy`도 적어 두어서, 이를 읽는 임포터에서는 가닥 방향 이방성 반사가 나오고, 읽지 않는 임포터는 무시합니다.
- **정적 메시만.** 스킨·모프 타깃·Draco/meshopt 압축·외부 버퍼·반투명 머티리얼이 있는 입력은 오류로 멈춥니다. 출력에는 스킨 웨이트가 없으니 머리 본의 자식으로 붙입니다. 머리카락 흔들림(물리)은 이 도구의 범위 밖입니다.
- **단면 파츠와 양면 파츠**는 한 번의 베이크에 섞을 수 없습니다.
- **그림은 메시와 맞아야 합니다.** 실루엣이 메시와 많이 다른 그림(IoU 0.65 미만)은 색을 쓰지 않고 경고를 냅니다. 배경이 투명도 단색도 아니면 오류로 멈춥니다.

## Godot 하이라이트

가져온 `hair.glb` 안의 `MeshInstance3D`에 적용합니다. 두 번째 인수가 하이라이트 강도입니다.

```gdscript
const HairHighlights = preload("res://hair/hair_highlights.gd")
@export var hair_mesh: MeshInstance3D

func _ready() -> void:
    HairHighlights.apply(hair_mesh, 0.27)
```

가닥 접선을 따라 머리색을 반영한 좁은 하이라이트 두 줄을 그립니다. `secondary_color`, `broadness`, `band_shift`는 적용된 ShaderMaterial에서 조절합니다.

## 고급 기능

규칙 파일의 좌표는 정규화한 glTF XYZ입니다. 메시 경계 상자 중심이 원점이고 가장 긴 변이 1입니다.

### 장식(꽃·리본·머리핀)

```powershell
python -m hair_material.decorate_hair "baked/hair.glb" "accessories.json" --output "baked-accessories"
```

규칙마다 원본 메시의 연결 성분(`components`, 0부터)을 고르고 `name`, RGB `color`(0–255), `roughness`·`metalness`(0–1)를 정합니다. 머리와 붙은 장식은 `min` / `max` 범위로 좁힐 수 있습니다. 출력의 정점·UV·단일 프리미티브는 그대로입니다.

```json
{
  "accessories": [
    {"name": "Satin bow", "components": [4, 5], "color": [156, 40, 68], "roughness": 0.49, "metalness": 0}
  ]
}
```

### 붙어 있는 다발 나누기: `--parts rules.json`

떨어진 조각은 자동으로 나눕니다. 땋은 머리처럼 용접된 다발은 범위로 지정합니다. 삼각형 중심이 범위 안에 있으면 그 파츠에 들어가고, 먼저 적은 규칙이 우선입니다. `fit`은 `auto`, `surface`, `ribbon`, `coil` 중 고릅니다. Y가 내려가는 순서의 `path`로 뿌리→끝 중심선을 지정할 수 있습니다.

```json
{
  "parts": [
    {"name": "Left braid", "min": [-0.30, -0.17, 0.13], "max": [-0.14, 0.30, 0.38], "fit": "surface"}
  ]
}
```

### 가르마: `--crown-guide crown.json`

가르마에서 퍼지는 머리용입니다. `root`가 가르마 위치입니다. 대상 면은 `components`나 가까운 점 `surface_anchor`로 고릅니다. `fade_height` 아래쪽에서 위쪽으로 갈수록 가이드 영향이 커집니다.

```json
{"components": [0], "root": [-0.12, 0.355, 0.19], "fade_height": [0.065, 0.185]}
```

### 다발 단위 UV와 손으로 그린 획: `--lock-layout locks.json`

용접된 면에서 다발마다 뿌리→끝 `path`(Y가 내려가는 순서), 점마다의 반폭 `width`, 검색 폭 `depth`를 지정합니다. `facing`은 바깥 +Z 면이 1, 반대쪽이 -1입니다. 다발마다 따로 펼치고 평균 결 방향을 따라 곧게 맞춥니다.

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

획 하나는 **가로 위치(-1~1), 시작, 끝(뿌리 0~끝 1), 반폭, 밝기 차(음수는 어둡게), 휨** 순서입니다. 색은 그림이 정하고 획은 명암만 더합니다. `--lock-detail`은 `authored`(기본), `legacy`, `soft`입니다.

### 가닥 접합부: `finish_surfaces`

```powershell
python -m hair_material.finish_surfaces "baked/hair.glb" "finish_rules.json" --output "finished"
```

`cap_anchor`에 가장 가까운 파츠 안에서 `lock_anchor`에 가장 가까운 가닥에 주변 앞머리의 색과 노멀을 섞습니다. 선택 항목 `root_blend`에는 `center`, `half_extent`, `normal_strength`, `sheen_scale`을 줄 수 있습니다. 형상·UV·장식 머티리얼은 그대로입니다.

## 참고

- [Johan Lithvall의 헤어 카드 제작](https://lithvall.artstation.com/projects/n03aB4): 볼륨, 상층 결, 잔머리 카드의 역할 분담. 이 베이커는 메시가 볼륨을 맡는 경우를 다룹니다.
- [Thorsten Scheuermann, Practical Real-Time Hair Rendering and Shading (SIGGRAPH 2004)](https://history.siggraph.org/wp-content/uploads/2022/12/2004-Talks-Scheuermann_Practical-Real-Time-Hair-Rendering-and-Shading.pdf): 가닥 접선을 따라 위치를 어긋나게 한 하이라이트 두 줄.
