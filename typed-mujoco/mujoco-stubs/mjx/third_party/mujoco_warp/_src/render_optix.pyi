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

from typing import Any, Tuple

import warp as wp

import mujoco
from mujoco.mjx.third_party.mujoco_warp._src.types import (
  Data,
  Model,
  OptixScene,
  RenderContext,
)

def get_wo() -> Any: ...
@wp.func
def world_offset(worldid: int, grid: int, spacing: float) -> wp.vec3: ...
@wp.func
def cell_range(
  pnt: wp.vec3, vec: wp.vec3, max_dist: float, extent: float
) -> Tuple[bool, float, float]: ...
def build_scene_bvh(
  mjm: mujoco.MjModel, mjd: mujoco.MjData, rc: RenderContext, nworld: int
) -> None: ...
def refit_scene_bvh(m: Model, d: Data, rc: RenderContext) -> None: ...
def create_pipeline(
  scene: OptixScene,
  megakernel: wp.Kernel,
  geom_ray_types: Tuple[int, ...],
  cull_backfaces: bool,
) -> Any: ...
def create_ray_pipeline(
  scene: OptixScene, geom_ray_types: Tuple[int, ...]
) -> Any: ...
