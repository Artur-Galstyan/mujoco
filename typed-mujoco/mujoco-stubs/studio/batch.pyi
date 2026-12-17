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
"""Viewer-side state for drawing the simulations of a batch."""

import dataclasses

import numpy as np
from numpy import typing as npt

import mujoco
from mujoco.studio import messages, ux
from mujoco.studio import sim as studio_sim

OthersVisibility = studio_sim.OthersVisibility

@dataclasses.dataclass
class BatchLayout:
  """How the simulations are laid out in the scene."""

  spacing: float = -1.0
  columns: int = 0
  others_visibility: studio_sim.OthersVisibility = ...
  others_decorated: bool = False

@dataclasses.dataclass
class BatchView:
  """One frame's input to `BatchedModelScene`."""

  nsim: int
  active_sim: int
  offsets: npt.NDArray[np.float32]
  state_sig: int
  states: npt.NDArray[np.float64]
  model_fields: dict[str, npt.NDArray[np.generic]]
  fields_seq: int
  others_visibility: studio_sim.OthersVisibility = ...
  others_decorated: bool = False
  status: npt.NDArray[np.int32] | None = None

class Batch:
  """The viewer's mirror of the simulations of a batch."""

  layout: BatchLayout
  nsim: int
  active_sim: int | None
  def __init__(self) -> None: ...
  def reset(self) -> None:
    """Forget the batched simulations, e.g. when the model changes."""
  @property
  def shown_nsim(self) -> int:
    """How many simulations the viewer asks the sim side to show."""
  @shown_nsim.setter
  def shown_nsim(self, value: int) -> None: ...
  @property
  def nstates(self) -> int:
    """Number of simulations the viewer currently has poses for."""
  @property
  def enabled(self) -> bool:
    """Whether there are batched simulations to draw beyond `(model, data)`."""
  def shown_ids(self) -> npt.NDArray[np.int64]:
    """Return the global simulation indices the viewer asks the sim to show."""
  def shown_ids_csv(self) -> str:
    """Return `shown_ids()` formatted as a comma-separated string."""
  def set_shown_ids_csv(
    self, text: str, model: mujoco.MjModel, data: mujoco.MjData
  ) -> bool:
    """Set an explicit list of sim IDs to show; False if none is valid."""
  def failed_sims(self) -> list[tuple[int, int]]:
    """Return `[(sim_id, warning_code), ...]` for sims with status != 0."""
  def apply_snapshot(
    self,
    event: messages.StateSnapshot,
    model: mujoco.MjModel,
    data: mujoco.MjData,
  ) -> bool:
    """Apply a `StateSnapshot` carrying a `BatchStates` payload."""
  def apply_model_fields(
    self,
    event: messages.BatchModelFieldsSnapshot,
    model: mujoco.MjModel,
    data: mujoco.MjData,
  ) -> None:
    """Take the per-sim model fields from a snapshot; no-op if unchanged."""
  def spacing(self, model: mujoco.MjModel) -> float:
    """Return the grid spacing in use, resolving the automatic default."""
  def active_offset(
    self, model: mujoco.MjModel
  ) -> npt.NDArray[np.float32] | None:
    """Return the active simulation's `(3,)` grid offset, or None."""
  def pick(
    self,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    camera: mujoco.MjvCamera,
    x: float,
    y: float,
    aspect_ratio: float,
    vis_options: mujoco.MjvOption,
  ) -> tuple[ux.PickResult, int]:
    """Pick the object under the cursor across the simulations drawn."""
  def set_active_sim(
    self, sim: int, model: mujoco.MjModel, data: mujoco.MjData
  ) -> None:
    """Make `sim` the active one and pose `data` from its last state."""
  def select_snapshot(self) -> messages.BatchSelectSnapshot | None:
    """Return the viewer's request to the sim side, or None before a snapshot."""
  def view(self, model: mujoco.MjModel) -> BatchView | None:
    """Return this frame's input to `BatchedModelScene`, or None."""
