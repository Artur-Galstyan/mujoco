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
"""Constraint solvers (CG, Newton) and no-slip post-processing."""

from typing import Any

import warp as wp

from mujoco.mjx.third_party.mujoco_warp._src.types import (
  ConeType,
  Data,
  InverseContext,
  Model,
  SolverContext,
)

def create_inverse_context(m: Model, d: Data) -> InverseContext:
  """Create an InverseContext with allocated workspace arrays."""

def jtdaj_groups_per_world(
  nworld: int, max_groups: int, kernel: wp.Kernel, min_groups: int = ...
) -> int: ...
def solve_hessian(m: Model, d: Data, ctx: SolverContext) -> None: ...
@wp.func
def newton_converged(
  tolerance: float,
  scale: float,
  alpha: float,
  improvement: float,
  grad_dot: float,
  newton_decrement: float,
) -> bool: ...
def update_constraint(m: Model, d: Data, ctx: SolverContext) -> None: ...
def update_qfrc_smooth_eff(m: Model, d: Data, ctx: SolverContext) -> None: ...
def init_context(
  m: Model,
  d: Data,
  ctx: SolverContext | InverseContext,
  grad: bool = ...,
  skip: wp.array | None = ...,
) -> None: ...
def solve(
  m: Model,
  d: Data,
  ctx: SolverContext | None = ...,
  skip: wp.array | None = ...,
  qfrc_smooth_eff_ready: bool = ...,
  efm_con: tuple | None = ...,
) -> None: ...
def noslip(m: Model, d: Data) -> None:
  """Noslip solver: projected Gauss-Seidel over the frictional constraints."""

def create_solver_context(
  m: Model, d: Data, inplace_cholesky: bool = ...
) -> SolverContext: ...
def launch_inertia_scale(
  m: Model,
  M: wp.array2d[float],
  inertia_scale: wp.array[float],
  tree_awake: wp.array | None = ...,
) -> None: ...
def jtdaj_upper_nblock(nv_pad: int) -> int: ...
@wp.func
def jtdaj_upper_add(
  nv_pad: int,
  D: Any,
  J: Any,
  nrow: int,
  nblock: int,
  rank: int,
  lanes: int,
  h_out: Any,
) -> None: ...
def use_eff_solve_newton(
  m: Model, d: Data, has_efm_con: bool = ...
) -> bool: ...
def eff_solve_newton(
  m: Model,
  d: Data,
  qacc: wp.array2d[float],
  efm_con: tuple | None = ...,
  skip: wp.array | None = ...,
  ctx: SolverContext | None = ...,
) -> None: ...

JTDAJ_THREADS_PER_GROUP: int
MEGAKERNEL_THREADS_PER_SM: int
MEGAKERNEL_STAGE_ROWS: int

class IslandProblems:
  ntree: int
  rowadr: wp.array[int]
  dofadr: wp.array[int]
  ndof: wp.array[int]
  frc: wp.array2d[float]
  niter: wp.array[int]
  grad_scale: wp.array[float]
  changed: wp.array[bool]
  state_changed: wp.array[bool]

@wp.func
def eval_elliptic_middle(
  N: float, T: float, D0: float, mu: float, ufrictionj: float, is_normal: bool
) -> wp.vec2: ...
@wp.func
def elliptic_mu_scale(D0: float, D1: float) -> float: ...
@wp.func
def efc_row_cost(efc_type: int, D: float, fl: float, jar: float) -> float: ...
@wp.func
def elliptic_cone_cost(
  jar0: float, D0: float, mu: float, TT: float, quad_tan: float
) -> float: ...
@wp.func
def is_equality_row(constraint_type: int) -> bool: ...
@wp.func
def is_friction_row(constraint_type: int) -> bool: ...
def linesearch_iterative_kernel_func(
  ls_iterations: int,
  cone_type: ConeType,
  fuse_jv: bool,
  is_sparse: bool,
  incremental: bool,
  warn_overflow: int,
  is_discrete: bool,
  update_efc: bool,
  newton: bool,
  island: bool = ...,
) -> wp.Function: ...
def constraint_row(
  cone_rows: bool = ..., is_discrete: bool = ...
) -> wp.Function: ...
def elliptic_curvature_funcs(
  max_condim: int, is_discrete: bool
) -> tuple[wp.Function, wp.Function]: ...
def JTDACJ_sparse(
  cone_type: ConeType,
  max_condim: int,
  block_dim: int = ...,
  pool: int = ...,
  max_records: int = ...,
  is_discrete: bool = ...,
  permuted: bool = ...,
  deterministic: bool = ...,
) -> wp.Kernel: ...
