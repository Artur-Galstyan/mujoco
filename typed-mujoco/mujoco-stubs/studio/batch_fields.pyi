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
"""Model fields shared by the sim side and the viewer side of a batch."""

from collections.abc import Iterable

import mujoco

SUPPORTED_MODEL_FIELDS: frozenset[str]

def clear_sameframe_shortcuts(
  model: mujoco.MjModel, fields: Iterable[str]
) -> None:
  """Make `mj_kinematics` apply the local frames in `fields` in full."""

def update_geom_rbound(model: mujoco.MjModel, fields: Iterable[str]) -> None:
  """Refit `model.geom_rbound` when `fields` overrides geom size or asset ID."""
