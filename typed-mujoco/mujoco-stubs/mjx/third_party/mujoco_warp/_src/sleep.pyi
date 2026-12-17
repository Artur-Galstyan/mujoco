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

K_AWAKE_VAL: int

def update_awake_treepairs(
  m: types.Model,
  d: types.Data,
  woke: wp.array | None = ...,
  if_uninitialized: bool = ...,
) -> None: ...
def update_sleep(
  m: types.Model,
  d: types.Data,
  flg_staticawake: int = ...,
  woke: wp.array[int] | None = ...,
) -> None: ...
def wake(
  m: types.Model, d: types.Data, woke: wp.array[int] | None = ...
) -> None: ...
def wake_collision(
  m: types.Model, d: types.Data, woke: wp.array[int] | None = ...
) -> None: ...
def wake_tendon(
  m: types.Model, d: types.Data, woke: wp.array[int] | None = ...
) -> None: ...
def wake_equality(
  m: types.Model, d: types.Data, woke: wp.array[int] | None = ...
) -> None: ...
def sleep(m: types.Model, d: types.Data) -> None: ...
@wp.func
def sensor_sleep_state(
  body_mass: wp.array2d[float],
  body_subtreemass: wp.array2d[float],
  jnt_bodyid: wp.array[int],
  geom_bodyid: wp.array[int],
  site_bodyid: wp.array[int],
  cam_bodyid: wp.array[int],
  light_bodyid: wp.array[int],
  tendon_treenum: wp.array[int],
  tendon_treeid: wp.array[wp.vec2i],
  actuator_trntype: wp.array[int],
  actuator_trnid: wp.array[wp.vec2i],
  sensor_type: wp.array[int],
  sensor_objtype: wp.array[int],
  sensor_objid: wp.array[int],
  sensor_reftype: wp.array[int],
  sensor_refid: wp.array[int],
  body_subtreenum: wp.array[int],
  tree_awake_in: wp.array2d[int],
  body_awake_in: wp.array2d[int],
  worldid: int,
  sensorid: int,
) -> int: ...
