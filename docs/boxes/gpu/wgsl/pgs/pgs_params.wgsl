// The by-value b4_cuda::pgsmanifold::Params of the kernels that take it as `p` (P.p_<field>, see kernels_pgs.js). Of
// its pointers only bodyProps is bound (`embedded`), by the kernels that read it; the options the host never sets are
// left out where they would be read: splitPush, frictionAnchors, persistentContacts, contact recycling, anisotropic
// friction, rolling resistance and surface velocities.
#include "pgs/pgs_common.wgsl"

fn contactSoftness() -> Softness {
  return Softness(P.p_contactSoftness_biasRate, P.p_contactSoftness_massScale, P.p_contactSoftness_impulseScale, 0.0);
}
fn staticSoftness() -> Softness {
  return Softness(P.p_staticSoftness_biasRate, P.p_staticSoftness_massScale, P.p_staticSoftness_impulseScale, 0.0);
}
