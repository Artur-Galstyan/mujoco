# Copyright 2026 DeepMind Technologies Limited
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     https://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS.
"""Simulation-agnostic web viewer for MuJoCo models."""

from typing import Any

import mujoco
from mujoco.studio import endpoints, ux, viewer_protocol

class WebViewer(viewer_protocol.Viewer):
  """Simulation-agnostic web viewer for MuJoCo models."""

  def __init__(
    self,
    config: viewer_protocol.ViewerConfig,
    endpoint: endpoints.ViewerEndpoint,
    *,
    model: mujoco.MjModel | None = None,
    plugins: list[Any] | None = None,
    camera: mujoco.MjvCamera | None = None,
    vis_options: mujoco.MjvOption | None = None,
    perturb: mujoco.MjvPerturb | None = None,
    render_flags: ux.RenderFlags | None = None,
    extra_geoms: list[mujoco.MjvGeom] | None = None,
  ) -> None: ...
  @property
  def host(self) -> str:
    """Address bound by this viewer (a loopback address when private)."""
  @property
  def port(self) -> int:
    """Public HTTP/WebSocket port bound by this viewer."""
  @property
  def status_bar_window(self) -> tuple[float, float, float, float] | None:
    """Browser-reported ``(x, y, w, h)`` rect for the remote StatusBar."""
  def prepare_next_frame(self) -> bool:
    """Advance to the next headless frame; return False if disconnected."""
  def sync(self) -> None:
    """Stream state to the browser and end the headless ImGui frame."""
  def sync_idle(self) -> None:
    """Stream state to spectators when no /ui controller drives frames."""
  def close(self) -> None: ...
  def get_drop_file(self) -> str:
    """Return the path of a model file dropped onto the page, or ''."""
  def upload_image(
    self, tex_id: int, img: str | bytes, width: int, height: int, bpp: int
  ) -> int:
    """Upload an image to the browser over the UI stream."""
