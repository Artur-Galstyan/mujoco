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

MAX_CAP_BENDS: int
MAX_CAP_PIECES: int
MAX_CAP_WALK: int
BETA_MAX: float

@wp.func
def capstan_pad(
  nbend: int, beta: types.vec8, w: types.vec9, R: types.vec8, x: types.vec8
) -> tuple[
  types.vec8, types.vec8, types.vec8, int, types.vec9, types.vec8, types.vec8
]: ...
@wp.func
def capstan_cost(R: types.vec8, x: types.vec8, f: types.vec8) -> float: ...
@wp.func
def capstan_project_padded(
  up: types.vec8,
  dn: types.vec8,
  em: types.vec8,
  eq: int,
  w: types.vec9,
  c: float,
  R: types.vec8,
  x: types.vec8,
  guess: int,
  use_guess: bool,
) -> tuple[types.vec8, float, int, int]: ...
@wp.func
def capstan_face(
  sig: int,
  up: types.vec8,
  dn: types.vec8,
  em: types.vec8,
  w: types.vec9,
  c: float,
  R: types.vec8,
  x: types.vec8,
) -> tuple[types.vec9, types.vec8, float, types.vec9, bool]: ...
@wp.func
def capstan_multipliers(
  sig: int,
  up: types.vec8,
  dn: types.vec8,
  w: types.vec9,
  R: types.vec8,
  x: types.vec8,
  T: types.vec9,
  f: types.vec8,
  lam: float,
  u: types.vec9,
) -> types.vec8: ...
@wp.func
def capstan_tref(
  ten_tref_in: wp.array2d[float], worldid: int, tenid: int
) -> float: ...
@wp.func
def capstan_line_walk(
  up: types.vec8,
  dn: types.vec8,
  em: types.vec8,
  eq: int,
  w: types.vec9,
  c: float,
  R: types.vec8,
  x0: types.vec8,
  dx: types.vec8,
  a_s: float,
  ds_s: float,
  guess: int,
  alpha: float,
) -> wp.vec3: ...
@wp.func
def capstan_line_piece(
  up: types.vec8,
  dn: types.vec8,
  em: types.vec8,
  w: types.vec9,
  c: float,
  R: types.vec8,
  xa: types.vec8,
  dx: types.vec8,
  sig: int,
  T: types.vec9,
  f: types.vec8,
  lam: float,
  mu: types.vec8,
  u: types.vec9,
) -> tuple[
  float, int, types.vec9, types.vec8, float, types.vec8, types.vec9, types.vec8
]: ...
