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

import dataclasses
from collections.abc import Callable, Sequence

RULES: dict[str, AdjointRule | None]

def get(obj: object, path: str) -> object: ...

@dataclasses.dataclass(frozen=True)
class AdjointRule:
  backward: Callable[..., None] | None = ...
  in_fields: tuple[str, ...] = ...
  out_fields: tuple[str, ...] = ...
  model_fields: tuple[str, ...] = ...
  render_fields: tuple[str, ...] = ...
  array_args: tuple[str, ...] = ...
  supported: Callable[..., Sequence[str] | str | None] | None = ...

def register_adjoint(
  fn: Callable | str,
  backward: Callable[..., None] | None = ...,
  *,
  in_fields: Sequence[str] = ...,
  out_fields: Sequence[str] | None = ...,
  model_fields: Sequence[str] = ...,
  render_fields: Sequence[str] = ...,
  array_args: Sequence[str] = ...,
  supported: Callable[..., Sequence[str] | str | None] | None = ...,
) -> Callable: ...
def differentiable(namespace: dict[str, object]) -> None: ...
