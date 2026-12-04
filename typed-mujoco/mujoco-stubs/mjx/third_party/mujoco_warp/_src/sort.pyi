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

from collections.abc import Callable

import warp as wp

from mujoco.mjx.third_party.mujoco_warp._src import types

@wp.func
def float_key(bits: wp.uint32) -> wp.uint32: ...
def permutation(
  count: wp.array,
  capacity: int,
  keys: wp.array | object,
  compare: Callable,
  inverse: wp.array | None = ...,
) -> wp.array: ...
def row_view(value: wp.array, nworld: int, capacity: int) -> wp.array: ...
def contact_permutation(d: types.Data) -> wp.array: ...
def contacts(d: types.Data) -> None: ...
def constraints(
  m: types.Model, d: types.Data, nnz: wp.array | None = ...
) -> None: ...
