shader_type spatial;
render_mode specular_disabled;

uniform sampler2D base_color : source_color, filter_linear_mipmap_anisotropic;
uniform sampler2D material_map : filter_linear_mipmap_anisotropic;
uniform bool use_material_map = false;
uniform vec4 secondary_color : source_color = vec4(1.0, 0.94, 0.90, 1.0);
uniform float highlight_strength : hint_range(0.0, 1.5) = 0.27;
uniform float broadness : hint_range(8.0, 90.0) = 61.0;
uniform float band_shift : hint_range(-0.45, 0.45) = -0.12;
uniform bool soft_hair_diffuse = false;
varying vec3 hair_axis;
varying float strand_sheen;
varying vec3 accessory;

void fragment() {
	vec4 baked = texture(base_color, UV);
	ALBEDO = baked.rgb;
	strand_sheen = baked.a;
	hair_axis = normalize(TANGENT);
	ROUGHNESS = 0.7;
	accessory = vec3(0.0);
	if (use_material_map) {
		accessory = texture(material_map, UV).rgb;
		ROUGHNESS = mix(0.7, accessory.g, accessory.r);
	}
}

float sheen(vec3 axis, vec3 half_vector, float exponent) {
	float alignment = dot(axis, half_vector);
	return pow(sqrt(max(0.0, 1.0 - alignment * alignment)), exponent);
}

void light() {
	float facing = max(dot(NORMAL, LIGHT), 0.0);
	vec3 incident = LIGHT_COLOR * ATTENUATION / PI;
	float hair_diffuse = soft_hair_diffuse ? mix(facing, 0.08 + 0.74 * facing, 1.0 - accessory.r) : facing;
	DIFFUSE_LIGHT += incident * hair_diffuse * (1.0 - accessory.r * accessory.b * 0.38);
	vec3 half_vector = normalize(LIGHT + VIEW);
	vec3 axis = normalize(hair_axis - NORMAL * dot(hair_axis, NORMAL));
	// A narrow band and a softer offset band travel across the strands as light moves.
	float primary = sheen(axis, half_vector, broadness);
	float secondary = sheen(normalize(axis + band_shift * NORMAL), half_vector, broadness * 0.76);
	float spread = smoothstep(0.09, 0.62, facing) * smoothstep(0.08, 0.45, dot(NORMAL, VIEW));
	spread *= smoothstep(0.36, 0.88, dot(NORMAL, half_vector));
	vec3 tint = mix(sqrt(max(ALBEDO, vec3(0.0))), vec3(1.0), 0.12);
	SPECULAR_LIGHT += incident * tint * (primary + secondary * secondary_color.rgb * 0.23) *
		spread * highlight_strength * strand_sheen;
	if (accessory.r > 0.0) {
		float falloff = mix(90.0, 8.0, accessory.g);
		float highlight = pow(max(dot(NORMAL, half_vector), 0.0), falloff);
		vec3 surface_color = mix(vec3(0.38), sqrt(ALBEDO), accessory.b);
		float peak = mix(0.65, 0.30, smoothstep(0.70, 0.88, accessory.g));
		SPECULAR_LIGHT += incident * surface_color * highlight * facing * accessory.r * peak;
	}
}
