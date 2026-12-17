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

import dataclasses

import warp as wp

from mujoco.mjx.third_party.mujoco_warp._src.types import (
  Data,
  Model,
  SolverContext,
)

IPC_ASET_AGE: int
IPC_EVICT: int
IPC_DECAY: float
IPC_ALPHA_LB: float
IPC_STALL_MAX: int
IPC_WS_TOL: float
IPC_DELTACAP: float
IPC_GHAT: float
IPC_VEL_TOL: float
IPC_FRIC_REST: float
IPC_FRIC_VSLIP: float
FLEXCONTACT_OMEGA2: float
IPC_WS_ROUNDS: int
IPC_WS_ROUNDS_WHILE: int
IPC_LS_ITERATIONS: int
IPC_OUTER_ITERATIONS: int
IPC_STATIC_OUTER_ITERATIONS: int

@dataclasses.dataclass
class IpcWorkspace:
  w: wp.array2d
  wfree: wp.array2d
  wtil: wp.array2d
  ddw: wp.array2d
  da: wp.array2d
  M_da: wp.array2d
  wn: wp.array2d
  xold: wp.array2d
  x: wp.array2d
  xtil: wp.array2d
  xfree: wp.array2d
  xn: wp.array2d
  pvel: wp.array2d
  beta: wp.array
  world_done: wp.array
  stall: wp.array
  saved_nefc: wp.array
  saved_jtdaj_nblock: wp.array
  active_count: wp.array
  active_nnz: wp.array
  total_solver_niter: wp.array
  newton_converged: wp.array
  last_ls_alpha: wp.array
  ls_done: wp.array
  ls_accept: wp.array
  merit_energy: wp.array
  merit_energy_trial: wp.array
  nvertbody: wp.array
  isflexvert_body: wp.array
  npin: wp.array
  apinned: wp.array
  dofadr: wp.array
  fidx: wp.array
  mass: wp.array2d
  rad: wp.array
  pbody: wp.array
  own: wp.array
  isflexdof: wp.array
  isartictree: wp.array
  is_throttled: wp.array
  pin_has_chain: wp.array
  pin_num_chain: wp.array
  pin_chain_adr: wp.array
  pin_chain_dof: wp.array
  npin_dofs: wp.array
  pin_dof_axis: wp.array2d
  max_ngv: int
  max_nge: int
  ngv: wp.array
  nge: wp.array
  geom_corner_loc: wp.array2d
  geom_corners: wp.array2d
  corner_geom: wp.array2d
  geom_edge_loc: wp.array3d
  geom_edges: wp.array3d
  edge_geom: wp.array2d
  geom_aabb_min: wp.array2d
  geom_aabb_max: wp.array2d
  max_aset: int
  max_cand: int
  naset: wp.array
  aset_type: wp.array2d
  aset_idx: wp.array2d
  aset_geom: wp.array2d
  aset_standoff: wp.array2d
  aset_mu: wp.array2d
  aset_ld0: wp.array2d
  aset_lam: wp.array2d
  aset_cnt: wp.array2d
  nret: wp.array
  ret_type: wp.array2d
  ret_idx: wp.array2d
  ret_geom: wp.array2d
  ret_lam: wp.array2d
  ret_cnt: wp.array2d
  sort_key: wp.array
  sort_val: wp.array
  ncand: wp.array
  cand_type: wp.array2d
  cand_idx: wp.array2d
  cand_geom: wp.array2d
  cand_ld0: wp.array2d
  cand_toi: wp.array2d
  pair_ln: wp.array2d
  pair_lcw: wp.array2d
  pair_liv: wp.array2d
  pair_lniv: wp.array2d
  pair_rownnz: wp.array2d
  pair_in_ws: wp.array2d
  vert_rem: wp.array2d
  vert_wsum: wp.array2d
  vert_nnew: wp.array2d
  pair_eng: wp.array2d
  fric_max_dof: int
  fric_dof: wp.array2d
  fric_val: wp.array2d
  fric_scale: wp.array
  fric_nnz: wp.array
  fric_worldid: wp.array
  fric_nworld: wp.array
  fric_world_skip: wp.array
  efm_c_saved: wp.array2d
  qacc_smooth_saved: wp.array2d
  alpha_min: wp.array
  vmin: wp.array2d
  ws_nadd: wp.array
  ws_done: wp.array
  qfrc_rows: wp.array2d
  outer_cond: wp.array
  outer_iter: wp.array
  ws_cond: wp.array
  ws_iter: wp.array
  ls_cond: wp.array
  ls_iter: wp.array
  ws_entry: wp.array2d
  init_ncand: wp.array
  dl: wp.array2d
  fsweep: wp.array2d
  bvh_lower: wp.array2d
  bvh_upper: wp.array2d
  edge_elem: wp.array
  solver_ctx: SolverContext

def ipc_skip_constraint(m: Model) -> bool: ...
def ipc(m: Model, d: Data, ws: IpcWorkspace | None = ...): ...
