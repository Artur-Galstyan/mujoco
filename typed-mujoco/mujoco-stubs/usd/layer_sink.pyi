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
"""Defines a LayerSink that writes pose data to the edit target layer."""

from collections.abc import Sequence
from typing import Any, TypeAlias

import mujoco

_Stage: TypeAlias = Any
_Path: TypeAlias = Any
_Layer: TypeAlias = Any

class LayerSink:
  def __init__(self, arg0: _Stage, /) -> None: ...
  def update(self, arg0: mujoco.MjData, arg1: Sequence[_Path], /) -> None: ...
  def write_to_layer(
    self, data: mujoco.MjData, layer: _Layer, time_code: float | None = None
  ) -> None: ...
