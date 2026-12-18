struct Material
{
  vec4 diffuse, emissive, specular;
  vec4 parameters;
};

struct Light
{
  vec4 direction;
  vec4 color;
};

layout(binding = 1, std430) buffer MaterialBuffer
{
  Material materials[];
};

layout(binding = 2, std430) buffer LightBuffer
{
  Light lights[];
};

layout(binding = 3, std430) buffer CountBuffer
{
  uint maxDepth;
  uint count[];
};

layout(binding = 4, std430) buffer OffsetBuffer
{
  uint offset[];
};

layout(binding = 5, std430) buffer FragmentBuffer
{
  vec4 fragment[];
};

layout(binding = 6, std430) buffer DepthBuffer
{
  float depth[];
};

layout(binding = 7, std430) buffer OpaqueBuffer
{
  vec4 opaqueColor[];
};

layout(binding = 8, std430) buffer OpaqueDepthBuffer
{
  float opaqueDepth[];
};

#ifdef GPUCOMPRESS
layout(binding=9, std430) buffer indexBuffer
{
  uint index[];
};
#define INDEX(pixel) index[pixel]
#else
#define INDEX(pixel) pixel
#endif

#ifdef NORMAL
layout(location = 1) in vec3 viewPosition;
layout(location = 2) in vec3 norm;
layout(location = 5) in vec4 diffuse;
layout(location = 6) in vec3 specular;
layout(location = 7) in vec3 params; // roughness, metallic, fresnel0
layout(location = 8) in vec4 emissive;
#endif

// PBR material parameters (used by BRDF functions)
vec3 Diffuse;
vec3 Specular;
float Metallic;
float Fresnel0;
float Roughness2;
float Roughness;

layout(location = 0) in vec3 position;

#ifdef MATERIAL
layout(location = 4) flat in int materialIndex;
#endif

layout(push_constant) uniform PushConstants
{
  uvec4 constants;
  // constants[0] = nlights
  // constants[1] = width
  // constants[2] = height
  // constants[3] = flags; bit 0: orthographic projection
  //                        bit 1: sRGB (perceptual) output
  //                        bit 2: IBL shading (bindings 11-13 are
  //                               placeholders when the bit is clear)
  //                        bit 3: FXAA (force perceptual output for the
  //                               post-process pass)
  vec4 background;
} push;

#ifdef TRANSPARENT
vec4 outColor;
#else
layout(location = 0) out vec4 outColor;
#endif

#ifdef OPAQUECAPTURE
// Second colour attachment of subpass 0 (see nointerlock3.md).  Carries the
// captured opaque base to the blend pass as an input attachment: linear colour
// in rgb, and gl_FragCoord.z in alpha.  Opaque fragments always have
// linearColor.a == 1, so the alpha channel is free to carry depth; blend
// rebuilds the base as vec4(cap.rgb, 1.0).  Cleared to alpha=0 each frame,
// which is the "no opaque geometry here" sentinel -- gl_FragCoord.z == 0 would
// mean a fragment exactly on the near plane, which Asymptote never generates.
layout(location = 1) out vec4 captureOut;
#endif

vec3 Emissive;

vec3 normal;

const float gamma=2.2;
const float invGamma=1.0/gamma;

/**
 * @brief Converts linear color (measuring photon count) to srgb (what our brain thinks
 * is the brightness
 * example linearToPerceptual(vec3(0.5)) is approximately vec3(0.729)
 */
vec3 linearToPerceptual(vec3 inColor)
{
  // an actual 0.5 brightness (half amount of photons) would
  // look brighter than what our eyes think is "half" light
  return pow(inColor, vec3(invGamma));
}

// IBL samplers are always declared (binding 11-13); they are only sampled
// when the IBL push-constant flag (constants[3] bit 2) is set. When IBL is
// off the descriptors hold small placeholder images.
layout(binding=11) uniform sampler2D diffuseSampler;
layout(binding=12) uniform sampler2D reflBRDFSampler;
layout(binding=13) uniform sampler3D reflImgSampler;

const float pi=acos(-1.0);
const float piInv=1.0/pi;
const float twopi=2.0*pi;
const float twopiInv=1.0/twopi;

// (x,y,z) -> (r,theta,phi);
// theta -> [0,pi]: colatitude
// phi -> [-pi,pi]: longitude
vec3 cart2sphere(vec3 cart)
{
  float x=cart.x;
  float y=cart.z;
  float z=cart.y;

  float r=length(cart);
  float theta=r > 0.0 ? acos(z/r) : 0.0;
  float phi=atan(y,x);

  return vec3(r,theta,phi);
}

vec2 normalizedAngle(vec3 cartVec)
{
  vec3 sphericalVec=cart2sphere(cartVec);
  sphericalVec.y=sphericalVec.y*piInv;
  sphericalVec.z=0.75-sphericalVec.z*twopiInv;

  return sphericalVec.zy;
}

vec3 IBLColor(vec3 viewDir)
{
  //
  // based on the split sum formula approximation
  // L(v)=\int_\Omega L(l)f(l,v) \cos \theta_l
  // which, by the split sum approiximation (assuming independence+GGX distrubition),
  // roughly equals (within a margin of error)
  // [\int_\Omega L(l)] * [\int_\Omega f(l,v) \cos \theta_l].
  // the first term is the reflectance irradiance integral

  vec3 IBLDiffuse=Diffuse*texture(diffuseSampler,normalizedAngle(normal)).rgb;
  vec3 reflectVec=normalize(reflect(-viewDir,normal));
  vec2 reflCoord=normalizedAngle(reflectVec);
  vec3 IBLRefl=texture(reflImgSampler,vec3(reflCoord,Roughness)).rgb;
  vec2 IBLbrdf=texture(reflBRDFSampler,vec2(dot(normal,viewDir),Roughness)).rg;
  float specularMultiplier=Fresnel0*IBLbrdf.x+IBLbrdf.y;
  vec3 dielectric=IBLDiffuse+specularMultiplier*IBLRefl;
  vec3 metal=Diffuse*IBLRefl;
  return mix(dielectric,metal,Metallic);
}

float NDF_TRG(vec3 h)
{
  float ndoth=max(dot(normal,h),0.0);
  float alpha2=Roughness2*Roughness2;
  float denom=ndoth*ndoth*(alpha2-1.0)+1.0;
  return denom != 0.0 ? alpha2/(denom*denom) : 0.0;
}

float GGX_Geom(vec3 v)
{
  float ndotv=max(dot(v,normal),0.0);
  float ap=1.0+Roughness2;
  float k=0.125*ap*ap;
  return ndotv/((ndotv*(1.0-k))+k);
}

float Geom(vec3 v, vec3 l)
{
  return GGX_Geom(v) * GGX_Geom(l);
}

float Fresnel(vec3 h, vec3 v, float fresnel0)
{
  float a=1.0-max(dot(h,v),0.0);
  float b=a*a;
  return fresnel0+(1.0-fresnel0)*b*b*a;
}

vec3 BRDF(vec3 viewDirection, vec3 lightDirection)
{
  vec3 lambertian=Diffuse;
  // Cook-Torrance model
  vec3 h=normalize(lightDirection+viewDirection);

  float omegain=max(dot(viewDirection,normal),0.0);
  float omegaln=max(dot(lightDirection,normal),0.0);

  float D=NDF_TRG(h);
  float G=Geom(viewDirection,lightDirection);
  float F=Fresnel(h,viewDirection,Fresnel0);

  float denom=4.0*omegain*omegaln;
  float rawReflectance=denom > 0.0 ? (D*G)/denom : 0.0;

  vec3 dielectric=mix(lambertian,rawReflectance*Specular,F);
  vec3 metal=rawReflectance*Diffuse;

  return mix(dielectric,metal,Metallic);
}

void main() {
  uint nlights = push.constants[0];

#ifdef NORMAL
  outColor = emissive;

  Diffuse = diffuse.rgb;
  Specular = specular.rgb;
  Roughness = params.x;
  Metallic = params.y;
  Fresnel0 = params.z;
  Roughness2 = Roughness * Roughness;

  // Orthographic mode is handled by the vertex shader, which writes
  // viewPosition=(0,0,-1); -normalize(viewPosition) is then (0,0,1).
  vec3 viewDirection=-normalize(viewPosition);
  normal = normalize(norm);

  if (!gl_FrontFacing)
      normal = -normal;

  // The IBL flag (push.constants[3] bit 2) selects the shading model; it can
  // change within a session, so this is a runtime branch, not a #define.
  if ((push.constants[3] & 4u) != 0u) {
    outColor=vec4(IBLColor(viewDirection), diffuse.a);
  } else {
    for (int i = 0; i < nlights; i++)
    {
        Light light = lights[i];

        vec3 radiance = max(dot(normal, light.direction.xyz), 0.0) * light.color.rgb;
        outColor += vec4(BRDF(viewDirection, light.direction.xyz) * radiance, 0.0);
    }

    outColor = vec4(outColor.rgb, diffuse.a);
  }
#else
  Material mat = materials[materialIndex];
  outColor = mat.emissive;
#endif /*NORMAL*/

  // for reasons, the swapchain/FXAA shader expects a "perceptual" color,
  // while all of our calculations have been linear (i.e. by measuring photon counts)
  // (e.g. our 0.5 is much much brighter than what swap chain/monitor thinks 0.5 is)
  // need to give the output image the color our brain perceives with the same photon count
  // as the original pixel
  vec4 linearColor=outColor;

  // Convert to perceptual space if the sRGB flag (push.constants[3] bit 1)
  // or the FXAA flag (bit 3) is set: FXAA always operates on perceptual values
  if((push.constants[3] & (2u | 8u)) != 0u) {
    vec3 outColorInPerceptualSpace=linearToPerceptual(linearColor.rgb);
    outColor=vec4(outColorInPerceptualSpace,linearColor.a);
  } else {
    outColor=linearColor;
  }

#ifndef WIDTH
#if defined(TRANSPARENT) || (!defined(HAVE_INTERLOCK) && !defined(OPAQUECAPTURE) && !defined(OPAQUE))
  uint pixel=uint(gl_FragCoord.y)*push.constants[1]+uint(gl_FragCoord.x);
  uint element=INDEX(pixel);
  uint listIndex=atomicAdd(offset[element],-1u)-1u;
  fragment[listIndex]=linearColor;
  depth[listIndex]=gl_FragCoord.z;
  discard;
#else
#if defined(OPAQUECAPTURE) && !defined(OPAQUE)
  // Capture without interlock (see nointerlock3.md).  This pipeline draws with
  // depthCompareOp=LESS and depth write ON, so the hardware depth test does all
  // of the winner selection for us: a fragment that loses writes neither depth
  // nor either colour attachment, and the winner writes all three from the same
  // invocation.  The captured base therefore lands in a framebuffer attachment,
  // whose writes are gated by the depth test on every implementation -- unlike
  // a storage buffer store, which is not discardable and so defeats early-Z and
  // degenerates to last-writer-wins (the bug this replaces).  Nearest wins with
  // no critical section and no atomics; equal-depth ties go to the first arrival,
  // exactly as the interlock path's strict < does.
  captureOut=vec4(linearColor.rgb,gl_FragCoord.z);
#elif defined(HAVE_INTERLOCK) && !defined(OPAQUE)
  uint pixel=uint(gl_FragCoord.y)*push.constants[1]+uint(gl_FragCoord.x);
  beginInvocationInterlockARB();
  if(opaqueDepth[pixel] == 0.0 || gl_FragCoord.z < opaqueDepth[pixel])
    {
    opaqueDepth[pixel]=gl_FragCoord.z;
    opaqueColor[pixel]=linearColor;
  }
  endInvocationInterlockARB();
#endif
#endif
#endif
}
