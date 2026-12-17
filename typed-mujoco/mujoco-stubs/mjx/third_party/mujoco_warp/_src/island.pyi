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

import warp as wp

from mujoco.mjx.third_party.mujoco_warp._src import types

SCAN_CHUNK: int
LAYOUT_BLOCK_DIM: int
ROW_CLASSES: int
ROW_OTHER: int
ROW_CONTACT: int
ROW_RECORD: int
ROW_DENSE: int
ROW_DENSE_BASE: int
ROW_DENSE_ROW0: int
MERGE_NV: int
MIN_NV: int
MAX_NV: int

def direct_dsu(
  m: types.Model,
  d: types.Data,
  island_parent: wp.array[int],
  skip_no_sleep: bool = ...,
) -> None: ...
def island(
  m: types.Model, d: types.Data, skip_no_sleep: bool = ...
) -> None: ...
def compute_island_mapping(m: types.Model, d: types.Data) -> None: ...
@wp.func
def dsu_union(
  parent: wp.array2d[int],
  worldid: int,
  tree0: int,
  tree1: int,
  tree_island_out: wp.array2d[int],
) -> None: ...
@wp.func
def is_repeated_fixed_support_efc(
  efc_type_in: wp.array2d[int],
  efc_id_in: wp.array2d[int],
  worldid: int,
  efcid: int,
) -> bool: ...
def layout_block_dim(m: types.Model) -> int: ...
@wp.func
def dense_stride(n: int) -> int: ...
@wp.func
def dense_set(
  worldid: int,
  srow: int,
  k: int,
  dofid: int,
  value: float,
  dof_densecol_in: wp.array2d[int],
  dense_J_out: wp.array3d[float],
) -> None: ...
def create_groups(
  nworld: int, ntree: int, nv: int, njmax: int, width: int
) -> types.IslandGroups: ...
def dense_width(m: types.Model) -> int: ...
def rows_in_island_order(d: types.Data) -> bool: ...
def group_buffers(m: types.Model, d: types.Data) -> types.IslandGroups: ...

island_reset: wp.Kernel

def island_layout(
  m: types.Model,
  d: types.Data,
  island_parent: wp.array2d[int],
  tree_nrow: wp.array2d[int],
  island_rowadr: wp.array2d[int],
  island_cursor: wp.array2d[int],
  efc_nnz: wp.array[int],
) -> types.IslandGroups: ...
def island_rows(m: types.Model) -> bool: ...
@wp.func
def rows_discover(
  worldid: int,
  tree0: int,
  tree1: int,
  nrow: int,
  rowclass: int,
  tree_island_out: wp.array2d[int],
  island_parent_out: wp.array2d[int],
  tree_nrow_out: wp.array2d[int],
) -> None: ...
@wp.func
def rows_awake_tree(
  tree_awake_in: wp.array2d[int], worldid: int, tree: int
) -> int: ...
@wp.func
def rows_tendon_tree(
  dof_treeid: wp.array[int],
  ten_J_rownnz: wp.array[int],
  ten_J_rowadr: wp.array[int],
  ten_J_colind: wp.array[int],
  tree_ok_in: wp.array2d[int],
  ok_min: int,
  worldid: int,
  tenid: int,
) -> int: ...
@wp.func
def rows_discover_tendon(
  dof_treeid: wp.array[int],
  ten_J_rownnz: wp.array[int],
  ten_J_rowadr: wp.array[int],
  ten_J_colind: wp.array[int],
  tree_awake_in: wp.array2d[int],
  worldid: int,
  tree: int,
  tenid: int,
  tree_island_out: wp.array2d[int],
  island_parent_out: wp.array2d[int],
) -> None: ...
@wp.func
def rows_island(
  tree_island_in: wp.array2d[int],
  worldid: int,
  tree0: int,
  tree1: int,
  nrow: int,
  rowclass: int,
  nrow_max: int,
  nefc_out: wp.array[int],
  island_cursor_out: wp.array2d[int],
) -> wp.vec2i: ...
@wp.func
def rows_island_counted(
  tree_island_in: wp.array2d[int],
  worldid: int,
  tree0: int,
  tree1: int,
  nrow: int,
  rowclass: int,
  nrow_max: int,
  nefc_out: wp.array[int],
  island_cursor_out: wp.array2d[int],
  island_count_out: wp.array2d[int],
) -> wp.vec2i: ...
@wp.func
def rows_reserve(
  worldid: int,
  efcid: int,
  nrow: int,
  rownnz: int,
  nrow_max: int,
  nnz_max: int,
  efc_nnz_out: wp.array[int],
) -> int: ...
