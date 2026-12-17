# Copyright 2026 The Newton Developers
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
"""Core collision types and utilities shared across collision modules."""

import dataclasses
from typing import TypeVar

import warp as wp

from mujoco.mjx.third_party.mujoco_warp._src.types import (
  GeomType,
  Model,
  mat63,
  vec5,
  vec12,
)

_T = TypeVar('_T')

class Geom:
  """Geom properties for pairwise collision detection."""

  pos: wp.vec3
  rot: wp.mat33
  normal: wp.vec3
  size: wp.vec3
  margin: float
  polyvert: mat63
  vertadr: int
  vertnum: int
  vert: wp.array[wp.vec3]
  graphadr: int
  graph: wp.array[int]
  graphvert: wp.array[wp.vec3]
  hullvertadr: int
  dataid: int
  extrema: wp.array2d[int]
  hullblk: wp.array[wp.vec2i]
  hulledge_vert: wp.array[vec12]
  hulledge_id: wp.array[wp.vec4i]
  mesh_polynum: int
  mesh_polyadr: int
  mesh_polynormal: wp.array[wp.vec3]
  mesh_polyvertadr: wp.array[int]
  mesh_polyvertnum: wp.array[int]
  mesh_polyvert: wp.array[int]
  mesh_polymapadr: wp.array[int]
  mesh_polymapnum: wp.array[int]
  mesh_polymap: wp.array[int]
  index: int

def speculative_enabled(m: Model) -> bool: ...
@wp.func
def mesh_extrema_index(local_dir: wp.vec3) -> int: ...
@wp.func
def mesh_outline_support(
  geom: Geom, local_dir: wp.vec3, vertid: int
) -> int: ...
@wp.func
def hillclimb_hull(
  geom: Geom, local_dir: wp.vec3, imax: int, max_dist: float
) -> int: ...
@wp.func
def make_gjk_geom(
  geom_dataid: wp.array2d[int],
  geom_size: wp.array2d[wp.vec3],
  mesh_vertadr: wp.array[int],
  mesh_vertnum: wp.array[int],
  mesh_graphadr: wp.array[int],
  mesh_hullvertadr: wp.array[int],
  mesh_extrema: wp.array2d[int],
  mesh_vert: wp.array[wp.vec3],
  mesh_graph: wp.array[int],
  mesh_hullblk: wp.array[wp.vec2i],
  mesh_hulledge_vert: wp.array[vec12],
  mesh_hulledge_id: wp.array[wp.vec4i],
  mesh_polynum: wp.array[int],
  mesh_polyadr: wp.array[int],
  mesh_polyvertadr: wp.array[int],
  mesh_polyvertnum: wp.array[int],
  mesh_polyvert: wp.array[int],
  mesh_polymapadr: wp.array[int],
  mesh_polymapnum: wp.array[int],
  mesh_polymap: wp.array[int],
  mesh_graphvert: wp.array[wp.vec3],
  geom_xpos_in: wp.array2d[wp.vec3],
  geom_xquat_in: wp.array2d[wp.quat],
  geomtype: int,
  geomid: int,
  worldid: int,
) -> Geom: ...
@wp.func
def geom_collision_pair_from_types(
  geom_dataid: wp.array2d[int],
  geom_size: wp.array2d[wp.vec3],
  mesh_vertadr: wp.array[int],
  mesh_vertnum: wp.array[int],
  mesh_graphadr: wp.array[int],
  mesh_hullvertadr: wp.array[int],
  mesh_extrema: wp.array2d[int],
  mesh_vert: wp.array[wp.vec3],
  mesh_graph: wp.array[int],
  mesh_hullblk: wp.array[wp.vec2i],
  mesh_hulledge_vert: wp.array[vec12],
  mesh_hulledge_id: wp.array[wp.vec4i],
  mesh_polynum: wp.array[int],
  mesh_polyadr: wp.array[int],
  mesh_polynormal: wp.array[wp.vec3],
  mesh_polyvertadr: wp.array[int],
  mesh_polyvertnum: wp.array[int],
  mesh_polyvert: wp.array[int],
  mesh_polymapadr: wp.array[int],
  mesh_polymapnum: wp.array[int],
  mesh_polymap: wp.array[int],
  mesh_graphvert: wp.array[wp.vec3],
  geom_xpos_in: wp.array2d[wp.vec3],
  geom_xquat_in: wp.array2d[wp.quat],
  geom_type1: int,
  geom_type2: int,
  geoms: wp.vec2i,
  worldid: int,
) -> tuple[Geom, Geom]: ...
@wp.func
def geom_collision_pair(
  geom_type: wp.array[int],
  geom_dataid: wp.array2d[int],
  geom_size: wp.array2d[wp.vec3],
  mesh_vertadr: wp.array[int],
  mesh_vertnum: wp.array[int],
  mesh_graphadr: wp.array[int],
  mesh_hullvertadr: wp.array[int],
  mesh_extrema: wp.array2d[int],
  mesh_vert: wp.array[wp.vec3],
  mesh_graph: wp.array[int],
  mesh_hullblk: wp.array[wp.vec2i],
  mesh_hulledge_vert: wp.array[vec12],
  mesh_hulledge_id: wp.array[wp.vec4i],
  mesh_polynum: wp.array[int],
  mesh_polyadr: wp.array[int],
  mesh_polynormal: wp.array[wp.vec3],
  mesh_polyvertadr: wp.array[int],
  mesh_polyvertnum: wp.array[int],
  mesh_polyvert: wp.array[int],
  mesh_polymapadr: wp.array[int],
  mesh_polymapnum: wp.array[int],
  mesh_polymap: wp.array[int],
  mesh_graphvert: wp.array[wp.vec3],
  geom_xpos_in: wp.array2d[wp.vec3],
  geom_xquat_in: wp.array2d[wp.quat],
  geoms: wp.vec2i,
  worldid: int,
) -> tuple[Geom, Geom]: ...
@wp.func
def mix_friction(f1: wp.vec3, f2: wp.vec3, fricmix: int) -> wp.vec3: ...
@wp.func
def mix_solref(solref1: wp.vec2, solref2: wp.vec2, solmix: int) -> wp.vec2: ...
@wp.func
def mix_solimp(solimp1: vec5, solimp2: vec5, solmix: int) -> vec5: ...
@wp.func
def write_contact_entry(
  naconmax_in: int,
  id_: int,
  dist_in: float,
  pos_in: wp.vec3,
  frame_in: wp.mat33,
  margin_in: float,
  condim_in: int,
  friction_in: vec5,
  solref_in: wp.vec2,
  solreffriction_in: wp.vec2,
  solimp_in: vec5,
  adhesion_in: float,
  geoms_in: wp.vec2i,
  worldid_in: int,
  ctype_in: int,
  contact_dist_out: wp.array[float],
  contact_pos_out: wp.array[wp.vec3],
  contact_frame_out: wp.array[wp.mat33],
  contact_includemargin_out: wp.array[float],
  contact_friction_out: wp.array[vec5],
  contact_solref_out: wp.array[wp.vec2],
  contact_solreffriction_out: wp.array[wp.vec2],
  contact_solimp_out: wp.array[vec5],
  contact_dim_out: wp.array[int],
  contact_geom_out: wp.array[wp.vec2i],
  contact_efc_address_out: wp.array2d[int],
  contact_worldid_out: wp.array[int],
  contact_type_out: wp.array[int],
  contact_geomcollisionid_out: wp.array[int],
  contact_adhesion_out: wp.array[float],
  nacon_out: wp.array[int],
) -> bool: ...
@wp.func
def write_contact(
  naconmax_in: int,
  id_: int,
  dist_in: float,
  pos_in: wp.vec3,
  frame_in: wp.mat33,
  margin_in: float,
  gap_in: float,
  condim_in: int,
  friction_in: vec5,
  solref_in: wp.vec2,
  solreffriction_in: wp.vec2,
  solimp_in: vec5,
  adhesion_in: float,
  geoms_in: wp.vec2i,
  pairid_in: wp.vec2i,
  worldid_in: int,
  contact_dist_out: wp.array[float],
  contact_pos_out: wp.array[wp.vec3],
  contact_frame_out: wp.array[wp.mat33],
  contact_includemargin_out: wp.array[float],
  contact_friction_out: wp.array[vec5],
  contact_solref_out: wp.array[wp.vec2],
  contact_solreffriction_out: wp.array[wp.vec2],
  contact_solimp_out: wp.array[vec5],
  contact_dim_out: wp.array[int],
  contact_geom_out: wp.array[wp.vec2i],
  contact_efc_address_out: wp.array2d[int],
  contact_worldid_out: wp.array[int],
  contact_type_out: wp.array[int],
  contact_geomcollisionid_out: wp.array[int],
  contact_adhesion_out: wp.array[float],
  nacon_out: wp.array[int],
) -> int: ...
@wp.func
def contact_margin(
  geom_margin: wp.array2d[float],
  pair_margin: wp.array2d[float],
  geoms: wp.vec2i,
  pairid: int,
  worldid: int,
) -> float: ...
@wp.func
def contact_margin_gap(
  geom_margin: wp.array2d[float],
  geom_gap: wp.array2d[float],
  pair_margin: wp.array2d[float],
  pair_gap: wp.array2d[float],
  geoms: wp.vec2i,
  pairid: int,
  worldid: int,
) -> tuple[float, float]: ...
@wp.func
def contact_material_params(
  opt_fricmix: int,
  opt_solmix: int,
  geom_condim: wp.array[int],
  geom_priority: wp.array[int],
  geom_solref: wp.array2d[wp.vec2],
  geom_solimp: wp.array2d[vec5],
  geom_friction: wp.array2d[wp.vec3],
  geom_adhesion: wp.array2d[float],
  pair_dim: wp.array[int],
  pair_solref: wp.array2d[wp.vec2],
  pair_solreffriction: wp.array2d[wp.vec2],
  pair_solimp: wp.array2d[vec5],
  pair_adhesion: wp.array2d[float],
  pair_friction: wp.array2d[vec5],
  geoms: wp.vec2i,
  pairid: int,
  worldid: int,
) -> tuple[int, vec5, wp.vec2, wp.vec2, vec5, float]: ...
@wp.func
def contact_params(
  opt_fricmix: int,
  opt_solmix: int,
  geom_condim: wp.array[int],
  geom_priority: wp.array[int],
  geom_solref: wp.array2d[wp.vec2],
  geom_solimp: wp.array2d[vec5],
  geom_friction: wp.array2d[wp.vec3],
  geom_margin: wp.array2d[float],
  geom_gap: wp.array2d[float],
  geom_adhesion: wp.array2d[float],
  pair_dim: wp.array[int],
  pair_solref: wp.array2d[wp.vec2],
  pair_solreffriction: wp.array2d[wp.vec2],
  pair_solimp: wp.array2d[vec5],
  pair_margin: wp.array2d[float],
  pair_gap: wp.array2d[float],
  pair_adhesion: wp.array2d[float],
  pair_friction: wp.array2d[vec5],
  collision_pair_in: wp.array[wp.vec2i],
  collision_pairid_in: wp.array[wp.vec2i],
  cid: int,
  worldid: int,
) -> tuple[
  wp.vec2i, float, float, int, vec5, wp.vec2, wp.vec2, vec5, float
]: ...

@dataclasses.dataclass
class CollisionContext:
  """Collision driver intermediate arrays."""

  collision_pair: wp.array[wp.vec2i]
  collision_pairid: wp.array[wp.vec2i]
  collision_worldid: wp.array[int]
  ncollision_inc: wp.array | None = ...
  woke: wp.array | None = ...
  awake_prev: wp.array | None = ...
  sap_sort_index: wp.array | None = ...
  sap_cumulative_sum: wp.array | None = ...
  nsdf: wp.array | None = ...
  sdf_collisionid: wp.array | None = ...
  sdf_nseed: wp.array | None = ...
  sdf_seed_pos: wp.array | None = ...
  sdf_seed_normal: wp.array | None = ...
  sdf_seed_dist: wp.array | None = ...
  sdf_seed_xsrc: wp.array | None = ...
  sdf_seed_nsrc: wp.array | None = ...
  sdf_seed_h: wp.array | None = ...
  sdf_seed_mind2: wp.array | None = ...
  sdf_total_cand: wp.array | None = ...
  sdf_cand_start: wp.array | None = ...
  sdf_ncand: wp.array | None = ...
  sdf_cand_idx: wp.array | None = ...
  sdf_cand_pair: wp.array | None = ...
  nccd: wp.array | None = ...
  epa_vert: wp.array | None = ...
  epa_vert_index: wp.array | None = ...
  epa_face: wp.array | None = ...
  epa_pr: wp.array | None = ...
  epa_norm2: wp.array | None = ...
  epa_horizon: wp.array | None = ...
  multiccd_polygon: wp.array | None = ...
  multiccd_clipped: wp.array | None = ...
  multiccd_pnormal: wp.array | None = ...
  multiccd_pdist: wp.array | None = ...
  multiccd_idx1: wp.array | None = ...
  multiccd_idx2: wp.array | None = ...
  multiccd_n1: wp.array | None = ...
  multiccd_n2: wp.array | None = ...
  multiccd_edge: wp.array | None = ...
  multiccd_endvert: wp.array | None = ...
  multiccd_face1: wp.array | None = ...
  multiccd_face2: wp.array | None = ...
  geom_dx: wp.array | None = ...
  geom_dw: wp.array | None = ...
  geom_sweep: wp.array | None = ...
  spec_pair_table: wp.array | None = ...
  spec_fast_cid: wp.array | None = ...
  spec_pair_state: wp.array | None = ...
  spec_state: wp.array | None = ...
  sensor_collision_due: wp.array | None = ...
  packed_candidate_indices: wp.array | None = ...
  bucket_offsets: wp.array | None = ...
  bucket_block_offsets: wp.array | None = ...
  nepa: wp.array | None = ...
  epa_collisionid: wp.array | None = ...
  epa_meta: wp.array | None = ...
  epa_dist: wp.array | None = ...
  epa_x1: wp.array | None = ...
  epa_x2: wp.array | None = ...
  epa_simplex1: wp.array | None = ...
  epa_simplex2: wp.array | None = ...
  epa_simplex_index1: wp.array | None = ...
  epa_simplex_index2: wp.array | None = ...

@wp.func
def sap_binary_search(
  values: wp.array[_T], value: _T, lower: int, upper: int
) -> int: ...

sap_range: wp.Kernel

def multiccd_scratch_dims(
  m: Model,
  convex_pairs: list[tuple[GeomType, GeomType]] | None = None,
  speculative: bool = False,
) -> tuple[int, int]: ...
def allocate_multiccd_scratch(
  ctx: CollisionContext, naccdmax: int, npolygonmax: int, nmeshdegmax: int
) -> None: ...

flex_bvh_refit: wp.Kernel

def create_collision_context(naconmax: int) -> CollisionContext: ...
