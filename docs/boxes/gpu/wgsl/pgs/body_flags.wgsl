// shared/body_properties.h's flags: a body the solver leaves where it is, and one that moves by its own velocity
const BODY_FLAG_KINEMATIC: u32 = 1u;
const BODY_FLAGS_ASLEEP: u32 = 4u | 8u | 32u;   // DISABLED, DELETED, SLEEPING
const DOF_ALL: u32 = 0x3fu;

// (B4_DOF_TRANSLATION_X, _Y, _Z are bits 0 to 2, B4_DOF_ROTATION_X, _Y, _Z bits 3 to 5)
fn freeAxes(dofs: u32) -> vec3<f32> { return vec3<f32>(vec3<u32>(dofs, dofs >> 1u, dofs >> 2u) & vec3<u32>(1u)); }
