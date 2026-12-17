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
"""Sim-side sources of batched simulations."""

from typing import Protocol, runtime_checkable

import numpy as np
from numpy import typing as npt

import mujoco
from mujoco import batch as mujoco_batch

DEFAULT_NSIM: int

@runtime_checkable
class BatchSource(Protocol):
  """Sim-side source of batched simulations attached to `ViewerHandle.batch`."""

  @property
  def nsim(self) -> int:
    """Total number of simulations in the batch."""
  @property
  def active_sim(self) -> int | None:
    """Global simulation index mirrored into `(model, data)`, or `None`."""
  @property
  def default_shown_nsim(self) -> int:
    """Number of simulations streamed initially, before viewer selection."""
  def states(
    self, model: mujoco.MjModel, ids: npt.NDArray[np.int64]
  ) -> tuple[npt.NDArray[np.float64], int]:
    """Return `(rows, state_sig)` for simulation indices `ids`."""
  def matches(self, model: mujoco.MjModel) -> bool:
    """Return whether the simulations have the layout of `model`."""
  def set_active_sim(
    self, sim: int | None, model: mujoco.MjModel, data: mujoco.MjData
  ) -> None:
    """Switch the active simulation and update `(model, data)`."""
  def model_fields(
    self, model: mujoco.MjModel, ids: npt.NDArray[np.int64]
  ) -> dict[str, npt.NDArray[np.generic]]:
    """Return per-sim model fields sliced to `ids`."""
  def status(self, ids: npt.NDArray[np.int64]) -> npt.NDArray[np.int32] | None:
    """Return `(len(ids),)` int32 `mjtWarning` codes, or `None`."""
  def sync_active(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Copy the active simulation into `(model, data)` after stepping."""
  def apply_state(
    self,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    state: npt.NDArray[np.float64],
    state_sig: int,
  ) -> None:
    """Write a viewer edit or perturbation on `data` into `active_sim`."""
  def reset(
    self,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    key: int | None = None,
  ) -> None:
    """Reset batched simulations (to `key` if given) and sync `(model, data)`."""
  def apply_opt(self, model: mujoco.MjModel, opt: mujoco.MjOption) -> None:
    """Apply viewer-edited physics options to the batch."""
  def set_keyframe(
    self, model: mujoco.MjModel, data: mujoco.MjData, key: int
  ) -> None:
    """Copy saved keyframe `key` from `model` into the batch."""

class MjBatchSource(BatchSource):
  """Adapts a `mujoco.batch.Batch` to `ViewerHandle.batch`."""

  batch: mujoco_batch.Batch
  def __init__(
    self,
    batch: mujoco_batch.Batch,
    *,
    active_sim: int | None = 0,
    default_shown_nsim: int = ...,
  ) -> None:
    """Wrap `batch` as a `BatchSource`."""
  @property
  def nsim(self) -> int:
    """Total number of simulations in the batch."""
  @property
  def active_sim(self) -> int | None:
    """Global simulation index mirrored into `(model, data)`, or `None`."""
  @property
  def default_shown_nsim(self) -> int:
    """Number of simulations streamed initially, before viewer selection."""
  def states(
    self, model: mujoco.MjModel, ids: npt.NDArray[np.int64]
  ) -> tuple[npt.NDArray[np.float64], int]:
    """Return `(rows, state_sig)` for simulation indices `ids`."""
  def matches(self, model: mujoco.MjModel) -> bool:
    """Return whether the simulations have the layout of `model`."""
  def set_active_sim(
    self, sim: int | None, model: mujoco.MjModel, data: mujoco.MjData
  ) -> None:
    """Switch the active simulation and update `(model, data)`."""
  def model_fields(
    self, model: mujoco.MjModel, ids: npt.NDArray[np.int64]
  ) -> dict[str, npt.NDArray[np.generic]]:
    """Return per-sim model fields sliced to `ids`."""
  def status(self, ids: npt.NDArray[np.int64]) -> npt.NDArray[np.int32] | None:
    """Return `(len(ids),)` int32 `mjtWarning` codes, or `None`."""
  def sync_active(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Copy the active simulation into `(model, data)` after stepping."""
  def apply_state(
    self,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    state: npt.NDArray[np.float64],
    state_sig: int,
  ) -> None:
    """Write a viewer edit or perturbation on `data` into `active_sim`."""
  def reset(
    self,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    key: int | None = None,
  ) -> None:
    """Reset batched simulations (to `key` if given) and sync `(model, data)`."""
  def apply_opt(self, model: mujoco.MjModel, opt: mujoco.MjOption) -> None:
    """Apply viewer-edited physics options to the batch."""
  def set_keyframe(
    self, model: mujoco.MjModel, data: mujoco.MjData, key: int
  ) -> None:
    """Copy saved keyframe `key` from `model` into the batch."""
