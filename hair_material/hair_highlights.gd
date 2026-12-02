extends RefCounted
## Build a single opaque material using the textures and strand tangents in hair.glb.

const HIGHLIGHTS: Shader = preload("hair_highlights.gdshader")
static var double_sided: Shader

static func shader_for(base: BaseMaterial3D) -> Shader:
	if base.cull_mode != BaseMaterial3D.CULL_DISABLED:
		return HIGHLIGHTS
	if double_sided == null:
		double_sided = Shader.new()
		double_sided.code = HIGHLIGHTS.code.replace("render_mode specular_disabled;",
			"render_mode specular_disabled, cull_disabled;")
	return double_sided

static func apply(mesh: MeshInstance3D, strength: float = 0.27) -> ShaderMaterial:
	if mesh.mesh == null or mesh.mesh.get_surface_count() != 1:
		return null
	var active := mesh.get_active_material(0)
	if active is ShaderMaterial and (active.shader == HIGHLIGHTS or active.shader == double_sided):
		active.set_shader_parameter("highlight_strength", strength)
		return active
	var base := active as BaseMaterial3D
	if base == null or base.albedo_texture == null:
		return null
	var material := ShaderMaterial.new()
	material.shader = shader_for(base)
	material.set_shader_parameter("base_color", base.albedo_texture)
	if base.resource_name.begins_with("Hair - Clean Strand Bake"):
		material.set_shader_parameter("soft_hair_diffuse", true)
	if base.resource_name.ends_with(" and Accessories") and base.roughness_texture != null:
		material.set_shader_parameter("material_map", base.roughness_texture)
		material.set_shader_parameter("use_material_map", true)
	material.set_shader_parameter("highlight_strength", strength)
	mesh.set_surface_override_material(0, material)
	return material
