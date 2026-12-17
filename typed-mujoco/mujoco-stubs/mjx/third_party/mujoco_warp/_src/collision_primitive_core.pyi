# Copyright 2025 The Newton Developers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Core analytic collision functions for primitive geom pairs."""

import warp as wp

from mujoco.mjx.third_party.mujoco_warp._src.types import (
  mat23,
  mat43,
  mat83,
  vec8,
  vec8i,
)

@wp.func
def plane_sphere(
  plane_normal: wp.vec3,
  plane_pos: wp.vec3,
  sphere_pos: wp.vec3,
  sphere_radius: float,
) -> tuple[float, wp.vec3]: ...
@wp.func
def sphere_sphere(
  pos1: wp.vec3,
  radius1: float,
  pos2: wp.vec3,
  radius2: float,
  axis1: wp.vec3,
  axis2: wp.vec3,
) -> tuple[float, wp.vec3, wp.vec3]: ...
@wp.func
def sphere_capsule(
  sphere_pos: wp.vec3,
  sphere_axis: wp.vec3,
  sphere_radius: float,
  capsule_pos: wp.vec3,
  capsule_axis: wp.vec3,
  capsule_radius: float,
  capsule_half_length: float,
) -> tuple[float, wp.vec3, wp.vec3]: ...
@wp.func
def capsule_capsule(
  cap1_pos: wp.vec3,
  cap1_axis: wp.vec3,
  cap1_radius: float,
  cap1_half_length: float,
  cap2_pos: wp.vec3,
  cap2_axis: wp.vec3,
  cap2_radius: float,
  cap2_half_length: float,
) -> tuple[wp.vec2, mat23, mat23]: ...
@wp.func
def plane_capsule(
  plane_normal: wp.vec3,
  plane_pos: wp.vec3,
  capsule_pos: wp.vec3,
  capsule_axis: wp.vec3,
  capsule_radius: float,
  capsule_half_length: float,
) -> tuple[wp.vec2, mat23, wp.mat33]: ...
@wp.func
def plane_ellipsoid(
  plane_normal: wp.vec3,
  plane_pos: wp.vec3,
  ellipsoid_pos: wp.vec3,
  ellipsoid_rot: wp.mat33,
  ellipsoid_size: wp.vec3,
) -> tuple[float, wp.vec3, wp.vec3]: ...
@wp.func
def plane_box(
  plane_normal: wp.vec3,
  plane_pos: wp.vec3,
  box_pos: wp.vec3,
  box_rot: wp.mat33,
  box_size: wp.vec3,
) -> tuple[vec8, mat83, wp.vec3]: ...
@wp.func
def sphere_cylinder(
  sphere_pos: wp.vec3,
  sphere_axis: wp.vec3,
  sphere_radius: float,
  cylinder_pos: wp.vec3,
  cylinder_axis: wp.vec3,
  cylinder_radius: float,
  cylinder_half_height: float,
) -> tuple[float, wp.vec3, wp.vec3]: ...
@wp.func
def plane_cylinder(
  plane_normal: wp.vec3,
  plane_pos: wp.vec3,
  cylinder_center: wp.vec3,
  cylinder_mat: wp.mat33,
  cylinder_radius: float,
  cylinder_half_height: float,
) -> tuple[wp.vec4, mat43, wp.vec3]: ...
@wp.func
def box_box(
  box1_pos: wp.vec3,
  box1_rot: wp.mat33,
  box1_size: wp.vec3,
  box2_pos: wp.vec3,
  box2_rot: wp.mat33,
  box2_size: wp.vec3,
  margin: float,
) -> tuple[int, vec8, mat83, wp.vec3]: ...
@wp.func
def box_box_witness(
  box1_pos: wp.vec3,
  box1_rot: wp.mat33,
  box1_size: wp.vec3,
  box2_pos: wp.vec3,
  box2_rot: wp.mat33,
  box2_size: wp.vec3,
  margin: float,
) -> tuple[int, vec8, mat83, wp.vec3, vec8i, wp.vec3i]: ...
@wp.func
def sphere_box(
  sphere_pos: wp.vec3,
  sphere_radius: float,
  box_pos: wp.vec3,
  box_rot: wp.mat33,
  box_size: wp.vec3,
) -> tuple[float, wp.vec3, wp.vec3]: ...
@wp.func
def capsule_box_shift(
  capsule_pos: wp.vec3,
  capsule_axis: wp.vec3,
  capsule_radius: float,
  capsule_half_length: float,
  box_pos: wp.vec3,
  box_rot: wp.mat33,
  box_size: wp.vec3,
) -> tuple[wp.vec3, float, wp.vec3]: ...
@wp.func
def capsule_box_witness(
  capsule_pos: wp.vec3,
  capsule_axis: wp.vec3,
  capsule_half_length: float,
  box_pos: wp.vec3,
  box_rot: wp.mat33,
  box_size: wp.vec3,
) -> tuple[wp.vec2, wp.vec3i]: ...
@wp.func
def capsule_box(
  capsule_pos: wp.vec3,
  capsule_axis: wp.vec3,
  capsule_radius: float,
  capsule_half_length: float,
  box_pos: wp.vec3,
  box_rot: wp.mat33,
  box_size: wp.vec3,
) -> tuple[wp.vec2, mat23, mat23]: ...
@wp.func
def sphere_triangle(
  sphere_pos: wp.vec3,
  sphere_radius: float,
  t1: wp.vec3,
  t2: wp.vec3,
  t3: wp.vec3,
  tri_radius: float,
  margin: float,
) -> tuple[float, wp.vec3, wp.vec3]: ...
@wp.func
def tri_weights(p: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3) -> wp.vec3: ...
@wp.func
def box_triangle_sat(
  v0: wp.vec3,
  v1: wp.vec3,
  v2: wp.vec3,
  box_size: wp.vec3,
  tri_radius: float,
  margin: float,
  nbr_mask: int,
) -> tuple[bool, bool, bool, bool, float, float, wp.vec3, int, int]: ...
@wp.func
def box_triangle_vertex(
  v: wp.vec3,
  vert_world: wp.vec3,
  box_rot: wp.mat33,
  box_size: wp.vec3,
  tri_radius: float,
  rbound: float,
) -> tuple[float, wp.vec3, wp.vec3]: ...
@wp.func
def box_triangle_corner(
  corner_idx: int,
  box_pos: wp.vec3,
  box_rot: wp.mat33,
  box_size: wp.vec3,
  v0: wp.vec3,
  v1: wp.vec3,
  v2: wp.vec3,
  tri_radius: float,
  rbound: float,
) -> tuple[float, wp.vec3, wp.vec3]: ...
@wp.func
def box_triangle_edge_pair(
  a: int,
  k: int,
  box_pos: wp.vec3,
  box_rot: wp.mat33,
  box_rotT: wp.mat33,
  box_size: wp.vec3,
  v0: wp.vec3,
  v1: wp.vec3,
  v2: wp.vec3,
  tri_radius: float,
  rbound: float,
  touch: float,
  valid_tri: bool,
  plane_straddles: bool,
  has_nbr: bool,
  nbr_world: wp.vec3,
) -> tuple[int, wp.vec2, mat23, mat23]: ...
@wp.func
def box_triangle_regime2(
  v0: wp.vec3,
  v1: wp.vec3,
  v2: wp.vec3,
  t1: wp.vec3,
  t2: wp.vec3,
  t3: wp.vec3,
  box_pos: wp.vec3,
  box_rot: wp.mat33,
  box_size: wp.vec3,
  tri_radius: float,
  margin: float,
  touch: float,
  best_gap: float,
  best_axis: wp.vec3,
  best_kind: int,
  best_idx: int,
) -> tuple[int, vec8, mat83, wp.vec3]: ...
@wp.func
def capsule_triangle(
  capsule_pos: wp.vec3,
  capsule_axis: wp.vec3,
  capsule_radius: float,
  capsule_half_length: float,
  t1: wp.vec3,
  t2: wp.vec3,
  t3: wp.vec3,
  tri_radius: float,
  margin: float,
  nbr_mask: int,
  edge_own: int,
  nbr_active: int,
  nbr0: wp.vec3,
  nbr1: wp.vec3,
  nbr2: wp.vec3,
) -> tuple[int, vec8, mat83, mat83]: ...
@wp.func
def capsule_tetrahedron(
  pa: wp.vec3,
  pb: wp.vec3,
  radius: float,
  v0: wp.vec3,
  v1: wp.vec3,
  v2: wp.vec3,
  v3: wp.vec3,
  tet_radius: float,
) -> tuple[bool, float, wp.vec3, wp.vec3]: ...
@wp.func
def box_tetrahedron(
  box_pos: wp.vec3,
  box_rot: wp.mat33,
  box_size: wp.vec3,
  v0: wp.vec3,
  v1: wp.vec3,
  v2: wp.vec3,
  v3: wp.vec3,
  tet_radius: float,
  margin: float,
) -> tuple[bool, float, wp.vec3, wp.vec3]: ...
@wp.func
def triangle_triangle(
  a0_in: wp.vec3,
  a1_in: wp.vec3,
  a2_in: wp.vec3,
  r1_in: float,
  b0_in: wp.vec3,
  b1_in: wp.vec3,
  b2_in: wp.vec3,
  r2_in: float,
  margin_in: float,
) -> tuple[bool, float, wp.vec3, wp.vec3]: ...
