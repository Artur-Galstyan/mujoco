# Copyright 2026 DeepMind Technologies Limited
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

from enum import IntEnum

import warp as wp

from mujoco.mjx.third_party.mujoco_warp._src.ipc import IpcWorkspace
from mujoco.mjx.third_party.mujoco_warp._src.types import Data, Model

class FlexPairType(IntEnum):
  FLEX_VERT_TRI = 0
  FLEX_EDGE_EDGE = 1
  FLEX_VERT_GEOM = 2
  GEOM_CORNER_TRI = 3
  GEOM_EDGE_EDGE = 4

@wp.func
def ipc_owns_flex_flex(flex_dim: wp.array[int], f1: int, f2: int) -> bool: ...
@wp.func
def ipc_owns_flex_geom(
  body_weldid: wp.array[int],
  geom_type: wp.array[int],
  geom_bodyid: wp.array[int],
  geom_dataid: wp.array2d[int],
  flex_dim: wp.array[int],
  worldid: int,
  f: int,
  gi: int,
) -> bool: ...
@wp.func
def standoff(band: float, cap: float) -> float: ...
@wp.func
def pair_vert_range(pt: int) -> tuple[int, int]: ...
@wp.func
def eval_pair_gap(
  geom_type: wp.array[int],
  geom_dataid: wp.array2d[int],
  geom_size: wp.array2d[wp.vec3],
  mesh_vertadr: wp.array[int],
  mesh_vert: wp.array[wp.vec3],
  mesh_polynum: wp.array[int],
  mesh_polyadr: wp.array[int],
  mesh_polynormal: wp.array[wp.vec3],
  mesh_polyvertadr: wp.array[int],
  mesh_polyvertnum: wp.array[int],
  mesh_polyvert: wp.array[int],
  geom_xpos_in: wp.array2d[wp.vec3],
  geom_xquat_in: wp.array2d[wp.quat],
  geom_corners: wp.array2d[wp.vec3],
  geom_edges: wp.array3d[wp.vec3],
  worldid: int,
  pt: int,
  idx: wp.vec4i,
  gi: int,
  p0: wp.vec3,
  p1: wp.vec3,
  p2: wp.vec3,
  p3: wp.vec3,
) -> tuple[float, wp.vec3, wp.vec4i, wp.vec4, int]: ...

ipc_init_geom_features_kernel: wp.Kernel

def ipc_update_geom_features(m: Model, d: Data, ws: IpcWorkspace): ...
def ipc_discover_candidates(
  m: Model,
  d: Data,
  ws: IpcWorkspace,
  x: wp.array2d[wp.vec3],
  dfrom: wp.array2d[wp.vec3],
  dto: wp.array2d[wp.vec3],
  thresh: float,
  thresh_geom: float,
  ghat: float = ...,
  use_bvh: bool = ...,
): ...
def ipc_advance(m: Model, d: Data, ws: IpcWorkspace): ...
