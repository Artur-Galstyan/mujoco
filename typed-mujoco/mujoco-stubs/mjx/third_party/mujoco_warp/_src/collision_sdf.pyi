# Copyright 2025 The Physics-Next Project Developers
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
"""Signed distance field collision functions and narrowphase kernel."""

import warp as wp

from mujoco.mjx.third_party.mujoco_warp._src.collision_core import (
  CollisionContext,
)
from mujoco.mjx.third_party.mujoco_warp._src.types import (
  Data,
  Model,
  vec8,
  vec8i,
  vec_pluginattr,
)

class VolumeData:
  center: wp.vec3
  half_size: wp.vec3
  oct_aabb: wp.array[wp.vec3]
  oct_child: wp.array[vec8i]
  oct_coeff: wp.array[vec8]
  root: int
  valid: bool

class MeshData:
  nmeshface: int
  mesh_vertadr: wp.array[int]
  mesh_vert: wp.array[wp.vec3]
  mesh_faceadr: wp.array[int]
  mesh_face: wp.array[wp.vec3i]
  data_id: int
  size: wp.vec3
  valid: bool

class SdfGeom:
  g: int
  geom_type: int
  meshid: int
  plugin_id: int
  octadr: int
  bvhadr: int
  attr: vec_pluginattr
  pos: wp.vec3
  rot: wp.mat33
  aabb_center: wp.vec3
  aabb_half: wp.vec3
  rbound: float

class BoxCull:
  rot: wp.mat33
  trans: wp.vec3
  smin: wp.vec3
  smax: wp.vec3
  dmin: wp.vec3
  dmax: wp.vec3
  active: int

@wp.func
def get_sdf_params(
  oct_child: wp.array[vec8i],
  oct_aabb: wp.array[wp.vec3],
  oct_coeff: wp.array[vec8],
  mesh_octadr: wp.array[int],
  plugin: wp.array[int],
  plugin_attr: wp.array[vec_pluginattr],
  g_type: int,
  g_size: wp.vec3,
  plugin_id: int,
  mesh_id: int,
) -> tuple[vec_pluginattr, int, VolumeData, MeshData]: ...
@wp.func
def radial_field(a: wp.vec3, x: wp.vec3, size: wp.vec3) -> wp.vec3: ...
@wp.func
def sphere(p: wp.vec3, size: wp.vec3) -> float: ...
@wp.func
def box(p: wp.vec3, size: wp.vec3) -> float: ...
@wp.func
def ellipsoid(p: wp.vec3, size: wp.vec3) -> float: ...
@wp.func
def capsule(p: wp.vec3, size: wp.vec3) -> float: ...
@wp.func
def cylinder(p: wp.vec3, size: wp.vec3) -> float: ...
@wp.func
def grad_sphere(p: wp.vec3) -> wp.vec3: ...
@wp.func
def grad_box(p: wp.vec3, size: wp.vec3) -> wp.vec3: ...
@wp.func
def grad_ellipsoid(p: wp.vec3, size: wp.vec3) -> wp.vec3: ...
@wp.func
def grad_capsule(p: wp.vec3, size: wp.vec3) -> wp.vec3: ...
@wp.func
def grad_cylinder(p: wp.vec3, size: wp.vec3) -> wp.vec3: ...
@wp.func
def user_sdf(p: wp.vec3, attr: vec_pluginattr, sdf_type: int) -> float: ...
@wp.func
def user_sdf_grad(
  p: wp.vec3, attr: vec_pluginattr, sdf_type: int
) -> wp.vec3: ...
@wp.func
def find_oct(
  oct_child: wp.array[vec8i],
  oct_aabb: wp.array[wp.vec3],
  p: wp.vec3,
  grad: bool,
  root: int,
) -> tuple[int, tuple[vec8, vec8, vec8]]: ...
@wp.func
def box_project(
  center: wp.vec3, half_size: wp.vec3, xyz: wp.vec3
) -> tuple[float, wp.vec3]: ...
@wp.func
def sample_volume_sdf(xyz: wp.vec3, volume_data: VolumeData) -> float: ...
@wp.func
def sample_volume_grad(xyz: wp.vec3, volume_data: VolumeData) -> wp.vec3: ...
@wp.func
def sdf(
  type: int,
  p: wp.vec3,
  attr: vec_pluginattr,
  sdf_type: int,
  volume_data: VolumeData,
  mesh_data: MeshData,
) -> float: ...
@wp.func
def sdf_grad(
  type: int,
  p: wp.vec3,
  attr: vec_pluginattr,
  sdf_type: int,
  volume_data: VolumeData,
  mesh_data: MeshData,
) -> wp.vec3: ...
def sdf_narrowphase(m: Model, d: Data, ctx: CollisionContext) -> None: ...
def prepare_sdf_context(m: Model, d: Data, ctx: CollisionContext) -> None: ...
