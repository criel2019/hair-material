# 헤어 머티리얼 베이커

기본 머리 메시와 헤어 전체가 보이는 레퍼런스 이미지에서 컬러, 뿌리–끝 그라데이션, 가닥 결을 베이크한다. 레퍼런스에서 결을 추출하거나, 같은 레퍼런스를 바탕으로 만든 별도 결 텍스처를 넣을 수 있다. 메시가 볼륨과 실루엣을 결정한다. 큰 카드는 제작 과정에 사용하고, 런타임 GLB는 불투명 머티리얼 하나와 베이크된 UV를 사용한다.

## 실행

기존 Python 환경에 `numpy`, `scipy`, `opencv-python`, `Pillow`, `numba`, `xatlas`가 필요하다.

```powershell
python -m tools.hair_material.bake_hair "base hair.glb" "whole hairstyle.png" --grain-card "strand texture.png" --output "finished-hair" --authoring
```

- 저장소 루트에서 실행한다. 기본 메시는 glTF Y-up 기준의 불투명 정적 GLB다. 씬에 머리 외 메시가 들어 있으면 `--node "Hair Front" --node "Hair Back"`처럼 필요한 노드의 정확한 이름을 지정한다. 스킨·모프가 걸린 메시 및 압축·투명 입력은 이 버전의 지원 범위 밖이다. 이미 캐릭터에 맞춘 메시도 정적 헤어 파츠로 입력할 수 있다.
- **전체 이미지**는 메시에 맞는 각도의 헤어 디자인이다. 정수리, 앞머리, 옆머리, 끝단을 모두 포함한다. 얼굴을 제외한 헤어와 장식이 투명 또는 균일한 단색 배경에 있어야 한다. GPT 이미지 제작 시 무채색 기본 메시의 정면 렌더를 주고, 형상은 유지하면서 원하는 색 배치와 결을 그리도록 요청할 수 있다. 기본 시점은 glTF +Z다. 다른 방향의 정투영 이미지에는 `--reference-view X Y Z`를 쓴다. `--crop LEFT TOP RIGHT BOTTOM`은 불필요한 여백을 자른다.
- **결 텍스처**는 해당 디자인의 가닥만 길이 방향으로 펴 놓은 카드다. `--grain-card`를 함께 넣으면 이미지의 색 배치를 전체 디자인에서, 세부 스트로크를 카드에서 읽는다. 옵션을 생략하면 전체 디자인에서 방향이 일정한 결을 찾아 큰 카드를 구성한다. 카드만 사용하는 예전 입력에는 `--reference-kind card`를 지정한다.
- `--grain`은 결의 대비, `--gradient`는 뿌리와 끝 색 차이, `--density`는 결의 빈도, `--size`는 출력 텍스처의 해상도를 조절한다. `--root X Y Z`로 기본 정수리 추정을 바꿀 수 있다. 옵션과 측정값은 `hair_bake.json`에 저장된다.

| 결과 | 사용처 |
| --- | --- |
| `hair.glb` | 컬러 텍스처가 내장된 최종 메시. 1개 프리미티브, 원본 삼각형·코너 노멀 유지, UV 경계에서 정점 복제. |
| `hair_base_color.png` | 512/1024/2048 베이크. RGB는 색과 결, A는 하이라이트 강도다. 불투명 머티리얼로 가져온다. |
| `grain_card.png` | 베이크에 실제 사용한 결 카드 이미지. |
| `lock_strand_card.png` | `--lock-layout`과 `--authoring`을 함께 쓸 때 생성. 회색을 기준으로 다발마다 그린 밝고 어두운 획을 확인할 수 있다. |
| `colored_hair_parts.glb` | `--authoring`으로 생성. 분리한 파츠에 레퍼런스 색과 그라데이션을 입힌 중간 결과다. |
| `hair_parts_and_card.glb` | `--authoring`으로 생성. 각 파츠를 큰 결 카드 위에 펼친 중간 결과다. 어두운 오버레이가 파츠가 실제로 샘플링하는 카드 영역이다. |
| `hair_highlights.gdshader`, `hair_highlights.gd` | 라이트·시선에 반응하는 Godot용 가닥 방향 하이라이트. |

## Godot에서 하이라이트 적용

가져온 `hair.glb` 안의 MeshInstance3D에 적용한다. `apply`의 두 번째 인수로 강도를 조절한다.

```gdscript
const HairHighlights = preload("res://hair/hair_highlights.gd")
@export var hair_mesh: MeshInstance3D

func _ready() -> void:
    HairHighlights.apply(hair_mesh, 0.27)
```

GLB는 일반 glTF 머티리얼과 `KHR_materials_anisotropy`를 포함한다. Godot에서 위 코드를 사용하면 가닥 접선을 따라 머리색을 반영한 좁은 하이라이트 두 개를 계산한다. 하이라이트는 같은 텍스처의 A 채널로 조절한다. `secondary_color`, `broadness`, `band_shift`는 적용 후 ShaderMaterial에서 조절한다.

## 꽃, 리본, 머리핀

```powershell
python -m tools.hair_material.decorate_hair "finished-hair/hair.glb" "accessory_rules.json" --output "finished-with-accessories"
```

각 장식 규칙에 원본 메시의 연결 성분 번호 `components`, 이름 `name`, 0–255의 RGB `color`, 0–1의 `roughness`와 `metalness`를 지정한다. 연결 성분 번호는 0부터 시작하는 `split_parts` 순서다. 머리와 붙어 있는 장식은 `min`, `max`로 정규화 XYZ의 삼각형 중심 범위를 제한할 수 있다. 이 단계는 기존 GLB의 정점, UV와 머리 텍셀을 재사용한다. 장식에 맞는 표면 반사는 같은 프리미티브의 재질 텍스처로 저장한다. Godot에서는 결과 폴더에 들어 있는 셰이더와 스크립트를 적용한다.

```json
{
  "accessories": [
    {"name": "Satin bow", "components": [4, 5], "color": [156, 40, 68], "roughness": 0.49, "metalness": 0}
  ]
}
```

### 형태 및 레퍼런스 제약

원본 노드·프리미티브와 떨어진 연결 성분을 파츠로 나눈다. 열린 나선은 축을 따라 펼치고, 길고 좁은 리본은 표면을 따라 뿌리와 끝 사이의 좌표를 구한다. 넓게 용접된 표면은 카드 위의 작은 구역으로 나눠 곡률과 보이는 결 방향에 맞춘다. 각 파츠가 카드에서 차지하는 좌표로 결을 샘플링해 최종 UV에 베이크한다. 전체 이미지가 잘 맞는 보이는 면에는 위치별 색을 쓰고, 가려진 면에는 헤어 전체의 그라데이션을 쓴다.

붙어 있는 땋은 머리나 독립 가닥의 경계는 `--parts rules.json`으로 지정할 수 있다. 좌표는 메시 경계 상자의 중심을 원점으로 하고 가장 긴 변을 1로 정규화한 glTF XYZ다. 삼각형 중심이 박스에 포함되면 해당 파츠에 배정한다. 겹치는 규칙은 위쪽 규칙이 우선하며, 같은 박스 안에서도 떨어진 덩어리는 따로 펼친다. `fit`은 `auto`, `surface`, `ribbon`, `coil` 중 선택한다. 세로로 내려오는 파츠에는 Y가 내림차순인 `path` 좌표를 넣어 뿌리에서 끝까지 결이 따라갈 중심선을 지정할 수 있다.

정수리에 결이 모이는 스타일은 `--crown-guide crown.json`으로 가르마에서 퍼지는 방향을 지정할 수 있다. `root`는 가르마의 정규화 XYZ 좌표다. `components`로 연결 성분을 지정하거나, 같은 정규화 좌표의 `surface_anchor`로 가장 가까운 표면의 성분 하나를 선택한다. `fade_height`의 아래부터 위까지 가이드의 영향이 0에서 1로 커진다. 예를 들어 `{"components":[0],"root":[-0.12,0.355,0.19],"fade_height":[0.065,0.185]}`처럼 설정한다.

정수리의 넓은 다발, 중간 굵기의 결, 카드의 잔결은 같은 각도 좌표를 따른다. GLB의 하이라이트 접선도 이 좌표에서 계산되며 뿌리 부근과 기존 흐름으로 넘어가는 구간에서 점진적으로 섞인다. `hair_bake.json`의 `crown_grain_alignment`는 가이드 영향이 85%를 넘는 정수리 표면에서 두 방향의 면적 가중 평균 일치도를 기록한다.

```json
{
  "parts": [
    {"name": "Left braid", "min": [-0.30, -0.17, 0.13], "max": [-0.14, 0.30, 0.38], "fit": "surface"}
  ]
}
```

### 다발 단위 UV와 손맵 결

`--lock-layout locks.json`으로 용접된 머리 표면의 다발을 지정한다. 좌표계는 `--parts`와 같다.
`path`는 머리 표면 위의 뿌리→끝 중심선이며, Y가 내려가는 순서로 지정한다.
`width`는 각 점에서 가이드가 잡는 좌우 반폭이다. `depth`는 중심선 앞뒤의 검색 허용 폭이다.
`facing`은 바깥쪽 +Z면의 기본값이 1이고, 반대쪽을 따로 펼치려면 -1을 쓴다.
가이드가 차지한 섬을 별도로 전개하고, 섬의 형태를 유지한 채 평균 결 방향을 세로축으로 맞춘다.
겹치는 표면층과 가이드에서 벗어난 면은 일반 전개된다. 원본 삼각형과 노멀은 그대로 내보낸다.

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

한 획은 순서대로 **가로 위치, 시작과 끝, 반폭, 밝기 차, 휨**을 지정한다.
가로 위치는 -1~1, 세로 위치는 뿌리 0부터 끝 1까지다. 밝기 차의 음수는 어두운 획이다.
다발별 카드 획을 표면 위치로 샘플링하므로 UV 심 양쪽에서 같은 표면 좌표가 같은 결을 읽는다.
기존 전체 이미지가 색을 결정하고, 다발의 새 결에는 그 색을 유지한 채 명암만 더한다.
가닥 방향 하이라이트의 접선에도 같은 다발 가이드를 쓴다.

`--lock-detail legacy`는 새 UV에 예전 카드를 굽는다. `--lock-detail soft`는 같은 UV에서
예전 결의 대비를 낮춘 대조군을 만든다. 기본값 `authored`는 위 JSON의 획을 베이크한다.
단면 선택이 어려운 용접 메시에서 가이드의 위치와 폭은 모델마다 지정한다.

### 참고

- Anime Girl 제작 코드 `hair-finish/bake_hair_flow.py`의 표면 곡률 기반 흐름 계산을 입력 크기에 맞게 일반화했다. UV 베이크에 앞서 그 방향을 카드 좌표로 적분한다.
- [Johan Lithvall의 헤어 카드 제작 과정](https://lithvall.artstation.com/projects/n03aB4)은 볼륨, 상층 결, 잔머리 카드의 역할을 나눠 다룬다. 이 베이커는 기본 메시가 볼륨을 이미 제공하는 경우를 처리한다.
- [Thorsten Scheuermann의 실시간 가닥 방향 하이라이트](https://developer.nvidia.com/gpugems/gpugems/part-i-natural-effects/chapter-5-rendering-hair-using-programmable-graphics-hardware)처럼 표면의 가닥 접선으로 폭과 위치가 다른 두 하이라이트를 계산한다.
