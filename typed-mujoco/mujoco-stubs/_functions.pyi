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

import typing

import numpy
import numpy.typing
import typing_extensions

import mujoco._structs

__all__: list[str] = [
  'mj_Euler',
  'mj_RungeKutta',
  'mj_actuatorInputName',
  'mj_addContact',
  'mj_addM',
  'mj_angmomMat',
  'mj_applyFT',
  'mj_camlight',
  'mj_checkAcc',
  'mj_checkPos',
  'mj_checkVel',
  'mj_clearCache',
  'mj_collision',
  'mj_comPos',
  'mj_comVel',
  'mj_compareFwdInv',
  'mj_constraintUpdate',
  'mj_contactForce',
  'mj_copyData',
  'mj_copyState',
  'mj_crb',
  'mj_defaultLROpt',
  'mj_defaultOption',
  'mj_defaultSolRefImp',
  'mj_defaultVisual',
  'mj_differentiatePos',
  'mj_embedAssets',
  'mj_energyPos',
  'mj_energyVel',
  'mj_extractState',
  'mj_factorM',
  'mj_flex',
  'mj_forward',
  'mj_forwardSkip',
  'mj_fullM',
  'mj_fwdAcceleration',
  'mj_fwdActuation',
  'mj_fwdConstraint',
  'mj_fwdKinematics',
  'mj_fwdPosition',
  'mj_fwdVelocity',
  'mj_geomDistance',
  'mj_getCache',
  'mj_getCacheCapacity',
  'mj_getCacheSize',
  'mj_getState',
  'mj_getTotalmass',
  'mj_id2name',
  'mj_implicit',
  'mj_initCtrlHistory',
  'mj_initSensorHistory',
  'mj_insideSite',
  'mj_integratePos',
  'mj_invConstraint',
  'mj_invPosition',
  'mj_invVelocity',
  'mj_inverse',
  'mj_inverseSkip',
  'mj_isDual',
  'mj_isPyramidal',
  'mj_isSparse',
  'mj_island',
  'mj_jac',
  'mj_jacBody',
  'mj_jacBodyCom',
  'mj_jacDot',
  'mj_jacGeom',
  'mj_jacPointAxis',
  'mj_jacSite',
  'mj_jacSubtreeCom',
  'mj_kinematics',
  'mj_loadAllPluginLibraries',
  'mj_loadPluginLibrary',
  'mj_loadTexture',
  'mj_local2Global',
  'mj_makeConstraint',
  'mj_makeM',
  'mj_maxContact',
  'mj_mulJacTVec',
  'mj_mulJacVec',
  'mj_mulM',
  'mj_mulM2',
  'mj_multiRay',
  'mj_name2id',
  'mj_normalizeQuat',
  'mj_objectAcceleration',
  'mj_objectVelocity',
  'mj_passive',
  'mj_printData',
  'mj_printFormattedData',
  'mj_printFormattedModel',
  'mj_printFormattedScene',
  'mj_printModel',
  'mj_printScene',
  'mj_printSchema',
  'mj_projectConstraint',
  'mj_ray',
  'mj_rayFlex',
  'mj_rayHfield',
  'mj_rayMesh',
  'mj_readCtrl',
  'mj_readSensor',
  'mj_referenceConstraint',
  'mj_resetCallbacks',
  'mj_resetCtrl',
  'mj_resetData',
  'mj_resetDataDebug',
  'mj_resetDataKeyframe',
  'mj_rne',
  'mj_rnePostConstraint',
  'mj_saveLastXML',
  'mj_saveModel',
  'mj_sensorAcc',
  'mj_sensorPos',
  'mj_sensorVel',
  'mj_setCacheCapacity',
  'mj_setConst',
  'mj_setKeyframe',
  'mj_setLengthRange',
  'mj_setState',
  'mj_setTotalmass',
  'mj_sizeModel',
  'mj_solveM',
  'mj_solveM2',
  'mj_stateSize',
  'mj_step',
  'mj_step1',
  'mj_step2',
  'mj_subtreeVel',
  'mj_tendon',
  'mj_transmission',
  'mj_version',
  'mj_versionString',
  'mjd_inverseFD',
  'mjd_quatIntegrate',
  'mjd_subQuat',
  'mjd_transitionFD',
  'mju_Halton',
  'mju_L1',
  'mju_QP',
  'mju_add',
  'mju_add3',
  'mju_addScl',
  'mju_addScl3',
  'mju_addTo',
  'mju_addTo3',
  'mju_addToScl',
  'mju_addToScl3',
  'mju_axisAngle2Quat',
  'mju_band2Dense',
  'mju_bandDiag',
  'mju_bandMulMatVec',
  'mju_boxQP',
  'mju_cholFactor',
  'mju_cholFactorBand',
  'mju_cholSolve',
  'mju_cholSolveBand',
  'mju_cholUpdate',
  'mju_clip',
  'mju_copy',
  'mju_copy3',
  'mju_copy4',
  'mju_cross',
  'mju_d2n',
  'mju_decodePyramid',
  'mju_dense2Band',
  'mju_dense2sparse',
  'mju_derivQuat',
  'mju_dist3',
  'mju_dot',
  'mju_dot3',
  'mju_eig3',
  'mju_encodePyramid',
  'mju_euler2Quat',
  'mju_eye',
  'mju_f2n',
  'mju_fill',
  'mju_getXMLDependencies',
  'mju_insertionSort',
  'mju_insertionSortInt',
  'mju_isBad',
  'mju_isZero',
  'mju_mat2Quat',
  'mju_mat2Rot',
  'mju_max',
  'mju_min',
  'mju_mulMatMat',
  'mju_mulMatMatT',
  'mju_mulMatTMat',
  'mju_mulMatTVec',
  'mju_mulMatTVec3',
  'mju_mulMatVec',
  'mju_mulMatVec3',
  'mju_mulPose',
  'mju_mulQuat',
  'mju_mulQuatAxis',
  'mju_mulVecMatVec',
  'mju_muscleBias',
  'mju_muscleDynamics',
  'mju_muscleGain',
  'mju_n2d',
  'mju_n2f',
  'mju_negPose',
  'mju_negQuat',
  'mju_norm',
  'mju_norm3',
  'mju_normalize',
  'mju_normalize3',
  'mju_normalize4',
  'mju_printMat',
  'mju_printMatSparse',
  'mju_quat2Mat',
  'mju_quat2Vel',
  'mju_quatIntegrate',
  'mju_quatZ2Vec',
  'mju_rayGeom',
  'mju_raySkin',
  'mju_rotVecQuat',
  'mju_round',
  'mju_scl',
  'mju_scl3',
  'mju_sigmoid',
  'mju_sign',
  'mju_sparse2dense',
  'mju_springDamper',
  'mju_sqrMatTD',
  'mju_standardNormal',
  'mju_str2Type',
  'mju_sub',
  'mju_sub3',
  'mju_subFrom',
  'mju_subFrom3',
  'mju_subQuat',
  'mju_sum',
  'mju_sym2dense',
  'mju_symmetrize',
  'mju_threadpool',
  'mju_transformSpatial',
  'mju_transpose',
  'mju_trnVecPose',
  'mju_type2Str',
  'mju_unit4',
  'mju_warningText',
  'mju_writeLog',
  'mju_writeNumBytes',
  'mju_zero',
  'mju_zero3',
  'mju_zero4',
  'mjv_addGeoms',
  'mjv_alignToCamera',
  'mjv_applyPerturbForce',
  'mjv_applyPerturbPose',
  'mjv_cameraFrame',
  'mjv_cameraFrustum',
  'mjv_cameraInModel',
  'mjv_cameraInRoom',
  'mjv_connector',
  'mjv_defaultCamera',
  'mjv_defaultFigure',
  'mjv_defaultFreeCamera',
  'mjv_defaultOption',
  'mjv_defaultPerturb',
  'mjv_frustumHeight',
  'mjv_initGeom',
  'mjv_initPerturb',
  'mjv_makeLights',
  'mjv_model2room',
  'mjv_moveCamera',
  'mjv_moveModel',
  'mjv_movePerturb',
  'mjv_room2model',
  'mjv_select',
  'mjv_updateCamera',
  'mjv_updateScene',
  'mjv_updateSkin',
]

def _realloc_con_efc(
  d: mujoco._structs.MjData,
  ncon: typing.SupportsInt | typing.SupportsIndex,
  nefc: typing.SupportsInt | typing.SupportsIndex,
  nJ: typing.SupportsInt | typing.SupportsIndex = -1,
) -> None: ...
def _realloc_island(
  d: mujoco._structs.MjData,
  nisland: typing.SupportsInt | typing.SupportsIndex,
  nidof: typing.SupportsInt | typing.SupportsIndex,
) -> None: ...
def mj_Euler(m: mujoco._structs.MjModel, d: mujoco._structs.MjData) -> None:
  """
  Euler integrator, semi-implicit in velocity.
  """

def mj_RungeKutta(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  N: typing.SupportsInt | typing.SupportsIndex,
) -> None:
  """
  Runge-Kutta explicit order-N integrator.
  """

def mj_actuatorInputName(
  m: mujoco._structs.MjModel,
  id: typing.SupportsInt | typing.SupportsIndex,
  input: typing.SupportsInt | typing.SupportsIndex,
) -> str:
  """
  Get name of actuator input, determined by the actuator type and input signature; return NULL if the actuator type defines no input names.
  """

def mj_addContact(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  con: mujoco._structs.MjContact,
) -> int:
  """
  Add contact to d->contact list; return 0 if success; 1 if buffer full.
  """

def mj_addM(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  dst: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  rownnz: typing.Annotated[
    numpy.typing.NDArray[numpy.int32], '[m, 1]', 'flags.writeable'
  ],
  rowadr: typing.Annotated[
    numpy.typing.NDArray[numpy.int32], '[m, 1]', 'flags.writeable'
  ],
  colind: typing.Annotated[
    numpy.typing.NDArray[numpy.int32], '[m, 1]', 'flags.writeable'
  ],
) -> None:
  """
  Add inertia matrix to destination matrix (lower triangle only). Destination can be sparse or dense when all int* are NULL.
  """

def mj_angmomMat(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  mat: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  body: typing.SupportsInt | typing.SupportsIndex,
) -> None:
  """
  Compute subtree angular momentum matrix.
  """

def mj_applyFT(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  force: numpy.typing.ArrayLike,
  torque: numpy.typing.ArrayLike,
  point: numpy.typing.ArrayLike,
  body: typing.SupportsInt | typing.SupportsIndex,
  qfrc_target: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
) -> None:
  """
  Apply Cartesian force and torque (outside xfrc_applied mechanism).
  """

def mj_camlight(m: mujoco._structs.MjModel, d: mujoco._structs.MjData) -> None:
  """
  Compute camera and light positions and orientations.
  """

def mj_checkAcc(m: mujoco._structs.MjModel, d: mujoco._structs.MjData) -> None:
  """
  Check qacc, reset if any element is too big or nan.
  """

def mj_checkPos(m: mujoco._structs.MjModel, d: mujoco._structs.MjData) -> None:
  """
  Check qpos, reset if any element is too big or nan.
  """

def mj_checkVel(m: mujoco._structs.MjModel, d: mujoco._structs.MjData) -> None:
  """
  Check qvel, reset if any element is too big or nan.
  """

def mj_clearCache(cache: typing_extensions.CapsuleType) -> None:
  """
  Clear the asset cache.
  """

def mj_collision(m: mujoco._structs.MjModel, d: mujoco._structs.MjData) -> None:
  """
  Run collision detection.
  """

def mj_comPos(m: mujoco._structs.MjModel, d: mujoco._structs.MjData) -> None:
  """
  Map inertias and motion dofs to global frame centered at CoM.
  """

def mj_comVel(m: mujoco._structs.MjModel, d: mujoco._structs.MjData) -> None:
  """
  Compute cvel, cdof_dot.
  """

def mj_compareFwdInv(
  m: mujoco._structs.MjModel, d: mujoco._structs.MjData
) -> None:
  """
  Compare forward and inverse dynamics, save results in fwdinv.
  """

def mj_constraintUpdate(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  jar: numpy.typing.ArrayLike,
  cost: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64]
  | None,
  flg_coneHessian: typing.SupportsInt | typing.SupportsIndex,
) -> None:
  """
  Compute efc_state, efc_force, qfrc_constraint, and (optionally) cone Hessians. If cost is not NULL, set *cost = s(jar) where jar = Jac*qacc-aref.
  """

def mj_contactForce(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  id: typing.SupportsInt | typing.SupportsIndex,
  result: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
) -> None:
  """
  Extract 6D force:torque given contact id, in the contact frame.
  """

def mj_copyData(
  dest: mujoco._structs.MjData,
  m: mujoco._structs.MjModel,
  src: mujoco._structs.MjData,
) -> None:
  """
  Copy mjData. m is only required to contain the size fields from MJMODEL_INTS.
  """

def mj_copyState(
  m: mujoco._structs.MjModel,
  src: mujoco._structs.MjData,
  dst: mujoco._structs.MjData,
  sig: typing.SupportsInt | typing.SupportsIndex,
) -> None:
  """
  Copy state from src to dst.
  """

def mj_crb(m: mujoco._structs.MjModel, d: mujoco._structs.MjData) -> None:
  """
  Run composite rigid body inertia algorithm (CRB).
  """

def mj_defaultLROpt(opt: mujoco._structs.MjLROpt) -> None:
  """
  Set default options for length range computation.
  """

def mj_defaultOption(opt: mujoco._structs.MjOption) -> None:
  """
  Set physics options to default values.
  """

def mj_defaultSolRefImp(
  solref: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64]
  | None,
  solimp: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64]
  | None,
) -> None:
  """
  Set solver parameters to default values.
  """

def mj_defaultVisual(vis: mujoco._structs.MjVisual) -> None:
  """
  Set visual options to default values.
  """

def mj_differentiatePos(
  m: mujoco._structs.MjModel,
  qvel: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  dt: typing.SupportsFloat | typing.SupportsIndex,
  qpos1: numpy.typing.ArrayLike,
  qpos2: numpy.typing.ArrayLike,
) -> None:
  """
  Compute velocity by finite-differencing two positions.
  """

def mj_embedAssets(m: mujoco._structs.MjModel) -> mujoco._structs.MjModel: ...
def mj_energyPos(m: mujoco._structs.MjModel, d: mujoco._structs.MjData) -> None:
  """
  Evaluate position-dependent energy (potential).
  """

def mj_energyVel(m: mujoco._structs.MjModel, d: mujoco._structs.MjData) -> None:
  """
  Evaluate velocity-dependent energy (kinetic).
  """

def mj_extractState(
  m: mujoco._structs.MjModel,
  src: numpy.typing.ArrayLike,
  srcsig: typing.SupportsInt | typing.SupportsIndex,
  dst: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  dstsig: typing.SupportsInt | typing.SupportsIndex,
) -> None:
  """
  Extract a subset of components from a state previously obtained via mj_getState.
  """

def mj_factorM(m: mujoco._structs.MjModel, d: mujoco._structs.MjData) -> None:
  """
  Compute sparse L'*D*L factorizaton of inertia matrix.
  """

def mj_flex(m: mujoco._structs.MjModel, d: mujoco._structs.MjData) -> None:
  """
  Compute flex-related quantities.
  """

def mj_forward(m: mujoco._structs.MjModel, d: mujoco._structs.MjData) -> None:
  """Forward dynamics: same as mj_step but do not integrate in time.

  Refresh derived quantities after changing state, without advancing time.

  >>> import mujoco
  >>> model = mujoco.MjModel.from_xml_string(
  ...     '<mujoco><worldbody><body name="link"><freejoint/>'
  ...     '<geom size=".1" mass="1"/>'
  ...     '</body></worldbody></mujoco>')
  >>> data = mujoco.MjData(model)
  >>> data.qpos[0] = 0.5
  >>> mujoco.mj_forward(model, data)
  >>> float(data.body('link').xpos[0])
  0.5
  """

def mj_forwardSkip(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  skipstage: typing.SupportsInt | typing.SupportsIndex,
  skipsensor: typing.SupportsInt | typing.SupportsIndex,
) -> None:
  """
  Forward dynamics with skip; skipstage is mjtStage.
  """

def mj_fullM(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  dst: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
) -> None:
  """
  Convert sparse inertia matrix into full (i.e. dense) matrix.
  """

def mj_fwdAcceleration(
  m: mujoco._structs.MjModel, d: mujoco._structs.MjData
) -> None:
  """
  Add up all non-constraint forces, compute qacc_smooth.
  """

def mj_fwdActuation(
  m: mujoco._structs.MjModel, d: mujoco._structs.MjData
) -> None:
  """
  Compute actuator force qfrc_actuator.
  """

def mj_fwdConstraint(
  m: mujoco._structs.MjModel, d: mujoco._structs.MjData
) -> None:
  """
  Run selected constraint solver.
  """

def mj_fwdKinematics(
  m: mujoco._structs.MjModel, d: mujoco._structs.MjData
) -> None:
  """
  Run all kinematics-like computations (kinematics, comPos, camlight, flex, tendon).
  """

def mj_fwdPosition(
  m: mujoco._structs.MjModel, d: mujoco._structs.MjData
) -> None:
  """
  Run position-dependent computations.
  """

def mj_fwdVelocity(
  m: mujoco._structs.MjModel, d: mujoco._structs.MjData
) -> None:
  """
  Run velocity-dependent computations.
  """

def mj_geomDistance(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  geom1: typing.SupportsInt | typing.SupportsIndex,
  geom2: typing.SupportsInt | typing.SupportsIndex,
  distmax: typing.SupportsFloat | typing.SupportsIndex,
  fromto: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64]
  | None,
) -> float:
  """
  Return smallest signed distance between two geoms and optionally segment from geom1 to geom2.
  """

def mj_getCache() -> typing_extensions.CapsuleType:
  """
  Get the internal asset cache used by the compiler.
  """

def mj_getCacheCapacity(cache: typing_extensions.CapsuleType) -> int:
  """
  Get the capacity of the asset cache in bytes.
  """

def mj_getCacheSize(cache: typing_extensions.CapsuleType) -> int:
  """
  Get the current size of the asset cache in bytes.
  """

def mj_getState(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  state: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  sig: typing.SupportsInt | typing.SupportsIndex,
) -> None:
  """
  Get state.
  """

def mj_getTotalmass(m: mujoco._structs.MjModel) -> float:
  """
  Sum all body masses.
  """

def mj_id2name(
  m: mujoco._structs.MjModel,
  type: typing.SupportsInt | typing.SupportsIndex,
  id: typing.SupportsInt | typing.SupportsIndex,
) -> str | None:
  """
  Get name of object with the specified mjtObj type and id; return NULL if name not found.
  """

def mj_implicit(m: mujoco._structs.MjModel, d: mujoco._structs.MjData) -> None:
  """
  Implicit-in-velocity integrators.
  """

def mj_initCtrlHistory(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  id: typing.SupportsInt | typing.SupportsIndex,
  times: numpy.typing.ArrayLike | None,
  values: numpy.typing.ArrayLike,
) -> None:
  """
  Initialize history buffer for actuator; if times is NULL, uses existing buffer timestamps.
  """

def mj_initSensorHistory(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  id: typing.SupportsInt | typing.SupportsIndex,
  times: numpy.typing.ArrayLike | None,
  values: numpy.typing.ArrayLike,
  phase: typing.SupportsFloat | typing.SupportsIndex,
) -> None:
  """
  Initialize history buffer for sensor; if times is NULL, uses existing buffer timestamps. phase sets the user slot (last computation time for interval sensors).
  """

def mj_insideSite(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  siteid: typing.SupportsInt | typing.SupportsIndex,
  point: numpy.typing.ArrayLike,
) -> int:
  """
  Return 1 if point is inside a site (convex hull for meshes), 0 otherwise.
  """

def mj_integratePos(
  m: mujoco._structs.MjModel,
  qpos: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  qvel: numpy.typing.ArrayLike,
  dt: typing.SupportsFloat | typing.SupportsIndex,
) -> None:
  """
  Integrate position with given velocity.
  """

def mj_invConstraint(
  m: mujoco._structs.MjModel, d: mujoco._structs.MjData
) -> None:
  """
  Apply the analytical formula for inverse constraint dynamics.
  """

def mj_invPosition(
  m: mujoco._structs.MjModel, d: mujoco._structs.MjData
) -> None:
  """
  Run position-dependent computations in inverse dynamics.
  """

def mj_invVelocity(
  m: mujoco._structs.MjModel, d: mujoco._structs.MjData
) -> None:
  """
  Run velocity-dependent computations in inverse dynamics.
  """

def mj_inverse(m: mujoco._structs.MjModel, d: mujoco._structs.MjData) -> None:
  """
  Inverse dynamics: qacc must be set before calling.
  """

def mj_inverseSkip(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  skipstage: typing.SupportsInt | typing.SupportsIndex,
  skipsensor: typing.SupportsInt | typing.SupportsIndex,
) -> None:
  """
  Inverse dynamics with skip; skipstage is mjtStage.
  """

def mj_isDual(m: mujoco._structs.MjModel) -> int:
  """
  Determine type of solver (PGS is dual, CG and Newton are primal).
  """

def mj_isPyramidal(m: mujoco._structs.MjModel) -> int:
  """
  Determine type of friction cone.
  """

def mj_isSparse(m: mujoco._structs.MjModel) -> int:
  """
  Determine type of constraint Jacobian.
  """

def mj_island(m: mujoco._structs.MjModel, d: mujoco._structs.MjData) -> None:
  """
  Find constraint islands.
  """

def mj_jac(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  jacp: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64]
  | None,
  jacr: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64]
  | None,
  point: numpy.typing.ArrayLike,
  body: typing.SupportsInt | typing.SupportsIndex,
) -> None:
  """Compute 3/6-by-nv end-effector Jacobian of global point attached to given body.

  jacp and jacr are optional writable (3, nv) arrays in MJTNUM_DTYPE.

  Call mj_forward before computing Jacobians for an updated position.

  >>> import mujoco
  >>> import numpy as np
  >>> model = mujoco.MjModel.from_xml_string(
  ...     '<mujoco><worldbody><body name="link"><freejoint/>'
  ...     '<geom size=".1" mass="1"/>'
  ...     '</body></worldbody></mujoco>')
  >>> data = mujoco.MjData(model)
  >>> mujoco.mj_forward(model, data)
  >>> jacp = np.empty((3, model.nv), dtype=mujoco.MJTNUM_DTYPE)
  >>> mujoco.mj_jac(model, data, jacp, None,
  ...               data.body('link').xpos, model.body('link').id)
  >>> float(jacp[0, 0])
  1.0
  """

def mj_jacBody(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  jacp: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64]
  | None,
  jacr: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64]
  | None,
  body: typing.SupportsInt | typing.SupportsIndex,
) -> None:
  """
  Compute body frame end-effector Jacobian.
  """

def mj_jacBodyCom(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  jacp: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64]
  | None,
  jacr: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64]
  | None,
  body: typing.SupportsInt | typing.SupportsIndex,
) -> None:
  """
  Compute body center-of-mass end-effector Jacobian.
  """

def mj_jacDot(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  jacp: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64]
  | None,
  jacr: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64]
  | None,
  point: numpy.typing.ArrayLike,
  body: typing.SupportsInt | typing.SupportsIndex,
) -> None:
  """
  Compute 3/6-by-nv Jacobian time derivative of global point attached to given body.
  """

def mj_jacGeom(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  jacp: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64]
  | None,
  jacr: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64]
  | None,
  geom: typing.SupportsInt | typing.SupportsIndex,
) -> None:
  """
  Compute geom end-effector Jacobian.
  """

def mj_jacPointAxis(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  jacPoint: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64]
  | None,
  jacAxis: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64]
  | None,
  point: numpy.typing.ArrayLike,
  axis: numpy.typing.ArrayLike,
  body: typing.SupportsInt | typing.SupportsIndex,
) -> None:
  """
  Compute translation end-effector Jacobian of point, and rotation Jacobian of axis.
  """

def mj_jacSite(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  jacp: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64]
  | None,
  jacr: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64]
  | None,
  site: typing.SupportsInt | typing.SupportsIndex,
) -> None:
  """Compute site end-effector Jacobian.

  Write the site's translational/rotational Jacobian into (3, nv) arrays.

  Use MJTNUM_DTYPE for outputs; pass None to skip either Jacobian.
  """

def mj_jacSubtreeCom(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  jacp: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64]
  | None,
  body: typing.SupportsInt | typing.SupportsIndex,
) -> None:
  """
  Compute subtree center-of-mass end-effector Jacobian.
  """

def mj_kinematics(
  m: mujoco._structs.MjModel, d: mujoco._structs.MjData
) -> None:
  """
  Run forward kinematics.
  """

def mj_loadAllPluginLibraries(directory: str) -> None:
  """
  Scan a directory and load all dynamic libraries. Dynamic libraries in the specified directory are assumed to register one or more plugins. Optionally, if a callback is specified, it is called for each dynamic library encountered that registers plugins. A library that fails to load is skipped with a warning.
  """

def mj_loadPluginLibrary(path: str) -> None:
  """
  Load a dynamic library. The dynamic library is assumed to register one or more plugins.
  """

def mj_loadTexture(
  m: mujoco._structs.MjModel, id: typing.SupportsInt | typing.SupportsIndex
) -> tuple[numpy.typing.NDArray[numpy.uint8], int]: ...
def mj_local2Global(
  d: mujoco._structs.MjData,
  xpos: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  xmat: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  pos: numpy.typing.ArrayLike,
  quat: numpy.typing.ArrayLike,
  body: typing.SupportsInt | typing.SupportsIndex,
  sameframe: typing.SupportsInt | typing.SupportsIndex,
) -> None:
  """
  Map from body local to global Cartesian coordinates, sameframe takes values from mjtSameFrame.
  """

def mj_makeConstraint(
  m: mujoco._structs.MjModel, d: mujoco._structs.MjData
) -> None:
  """
  Construct constraints.
  """

def mj_makeM(m: mujoco._structs.MjModel, d: mujoco._structs.MjData) -> None:
  """
  Make inertia matrix.
  """

def mj_maxContact(
  m: mujoco._structs.MjModel,
  g1: typing.SupportsInt | typing.SupportsIndex,
  g2: typing.SupportsInt | typing.SupportsIndex,
  has_margin: typing.SupportsInt | typing.SupportsIndex,
) -> int:
  """
  Return the maximum number of contacts that can be generated between two geoms. If has_margin is -1, then the margin is pulled from the model, otherwise if has_margin > 0 indicates that the geoms have a positive margin.
  """

def mj_mulJacTVec(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  vec: numpy.typing.ArrayLike,
) -> None:
  """
  Multiply dense or sparse constraint Jacobian transpose by vector.
  """

def mj_mulJacVec(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  vec: numpy.typing.ArrayLike,
) -> None:
  """
  Multiply dense or sparse constraint Jacobian by vector.
  """

def mj_mulM(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  vec: numpy.typing.ArrayLike,
) -> None:
  """
  Multiply vector by inertia matrix.
  """

def mj_mulM2(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  vec: numpy.typing.ArrayLike,
) -> None:
  """
  Multiply vector by (inertia matrix)^(1/2).
  """

def mj_multiRay(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  pnt: numpy.typing.ArrayLike,
  vec: numpy.typing.ArrayLike,
  geomgroup: typing.Annotated[numpy.typing.NDArray[numpy.uint8], '[6, 1]']
  | None,
  flg_static: bool,
  bodyexclude: typing.SupportsInt | typing.SupportsIndex,
  geomid: typing.Annotated[
    numpy.typing.NDArray[numpy.int32], '[m, 1]', 'flags.writeable'
  ],
  dist: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  normal: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64]
  | None,
  nray: typing.SupportsInt | typing.SupportsIndex,
  cutoff: typing.SupportsFloat | typing.SupportsIndex,
) -> None:
  """
  Intersect multiple rays emanating from a single point, compute normals if given. Similar semantics to mj_ray, but vec, normal and dist are arrays. Geoms further than cutoff are ignored.
  """

def mj_name2id(
  m: mujoco._structs.MjModel,
  type: typing.SupportsInt | typing.SupportsIndex,
  name: str,
) -> int:
  """
  Get id of object with the specified mjtObj type and name; return -1 if id not found.
  """

def mj_normalizeQuat(
  m: mujoco._structs.MjModel,
  qpos: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
) -> None:
  """
  Normalize all quaternions in qpos-type vector.
  """

def mj_objectAcceleration(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  objtype: typing.SupportsInt | typing.SupportsIndex,
  objid: typing.SupportsInt | typing.SupportsIndex,
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  flg_local: typing.SupportsInt | typing.SupportsIndex,
) -> None:
  """
  Compute object 6D acceleration (rot:lin) in object-centered frame, world/local orientation.
  """

def mj_objectVelocity(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  objtype: typing.SupportsInt | typing.SupportsIndex,
  objid: typing.SupportsInt | typing.SupportsIndex,
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  flg_local: typing.SupportsInt | typing.SupportsIndex,
) -> None:
  """
  Compute object 6D velocity (rot:lin) in object-centered frame, world/local orientation.
  """

def mj_passive(m: mujoco._structs.MjModel, d: mujoco._structs.MjData) -> None:
  """
  Compute qfrc_passive from spring-dampers, gravity compensation and fluid forces.
  """

def mj_printData(
  m: mujoco._structs.MjModel, d: mujoco._structs.MjData, filename: str
) -> None:
  """
  Print data to text file.
  """

def mj_printFormattedData(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  filename: str,
  float_format: str,
) -> None:
  """
  Print mjData to text file, specifying format. float_format must be a valid printf-style format string for a single float value.
  """

def mj_printFormattedModel(
  m: mujoco._structs.MjModel, filename: str, float_format: str
) -> None:
  """
  Print mjModel to text file, specifying format. float_format must be a valid printf-style format string for a single float value.
  """

def mj_printFormattedScene(
  s: mujoco._structs.MjvScene, filename: str, float_format: str
) -> None:
  """
  Print scene to text file, specifying format. float_format must be a valid printf-style format string for a single float value.
  """

def mj_printModel(m: mujoco._structs.MjModel, filename: str) -> None:
  """
  Print model to text file.
  """

def mj_printScene(s: mujoco._structs.MjvScene, filename: str) -> None:
  """
  Print scene to text file.
  """

def mj_printSchema(flg_html: bool, flg_pad: bool) -> str:
  """
  Print internal XML schema as plain text or HTML, with style-padding or &nbsp;.
  """

def mj_projectConstraint(
  m: mujoco._structs.MjModel, d: mujoco._structs.MjData
) -> None:
  """
  Compute inverse constraint inertia efc_AR.
  """

def mj_ray(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  pnt: numpy.typing.ArrayLike,
  vec: numpy.typing.ArrayLike,
  geomgroup: typing.Annotated[numpy.typing.NDArray[numpy.uint8], '[6, 1]']
  | None,
  flg_static: bool,
  bodyexclude: typing.SupportsInt | typing.SupportsIndex,
  geomid: typing.Annotated[
    numpy.typing.NDArray[numpy.int32], '[1, 1]', 'flags.writeable'
  ]
  | None,
  normal: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64]
  | None = None,
) -> float:
  """
  Intersect ray (pnt+x*vec, x>=0) with visible geoms, except geoms in bodyexclude. Return distance (x) to nearest surface, or -1 if no intersection. geomgroup, flg_static are as in mjvOption; geomgroup==NULL skips group exclusion.
  """

def mj_rayFlex(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  flex_layer: typing.SupportsInt | typing.SupportsIndex,
  flg_vert: bool,
  flg_edge: bool,
  flg_face: bool,
  flg_skin: bool,
  flexid: typing.SupportsInt | typing.SupportsIndex,
  pnt: numpy.typing.ArrayLike,
  vec: numpy.typing.ArrayLike,
  vertid: typing.Annotated[
    numpy.typing.NDArray[numpy.int32], '[1, 1]', 'flags.writeable'
  ]
  | None = None,
  normal: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64]
  | None = None,
) -> float:
  """
  Intersect ray with flex; return nearest distance or -1 if no intersection, and also output nearest vertex id and surface normal.
  """

def mj_rayHfield(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  geomid: typing.SupportsInt | typing.SupportsIndex,
  pnt: numpy.typing.ArrayLike,
  vec: numpy.typing.ArrayLike,
  normal: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64]
  | None = None,
) -> float:
  """
  Intersect ray with hfield; return nearest distance or -1 if no intersection.
  """

def mj_rayMesh(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  geomid: typing.SupportsInt | typing.SupportsIndex,
  pnt: numpy.typing.ArrayLike,
  vec: numpy.typing.ArrayLike,
  normal: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64]
  | None = None,
) -> float:
  """
  Intersect ray with mesh; return nearest distance or -1 if no intersection.
  """

def mj_readCtrl(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  id: typing.SupportsInt | typing.SupportsIndex,
  time: typing.SupportsFloat | typing.SupportsIndex,
  result: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  interp: typing.SupportsInt | typing.SupportsIndex,
) -> numpy.typing.NDArray[numpy.float32] | numpy.typing.NDArray[numpy.float64]:
  """
  Read ctrl value for actuator at given time. Returns pointer to ctrl (no history) or history buffer (exact match), or NULL if interpolation performed (writes to result). interp: 0=zero-order-hold, 1=linear, 2=cubic spline.
  """

def mj_readSensor(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  id: typing.SupportsInt | typing.SupportsIndex,
  time: typing.SupportsFloat | typing.SupportsIndex,
  result: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  interp: typing.SupportsInt | typing.SupportsIndex,
) -> numpy.typing.NDArray[numpy.float32] | numpy.typing.NDArray[numpy.float64]:
  """
  Read sensor value from history buffer at given time. Returns pointer to sensordata (no history) or history buffer (exact match), or NULL if interpolation performed (writes to result). interp: 0=zero-order-hold, 1=linear, 2=cubic spline.
  """

def mj_referenceConstraint(
  m: mujoco._structs.MjModel, d: mujoco._structs.MjData
) -> None:
  """
  Compute efc_vel, efc_aref.
  """

def mj_resetCallbacks() -> None:
  """
  Reset all callbacks to NULL pointers (NULL is the default).
  """

def mj_resetCtrl(m: mujoco._structs.MjModel, d: mujoco._structs.MjData) -> None:
  """
  Reset ctrl to neutral values: zero, except quaternion inputs which reset to the identity.
  """

def mj_resetData(m: mujoco._structs.MjModel, d: mujoco._structs.MjData) -> None:
  """
  Reset data to defaults.
  """

def mj_resetDataDebug(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  debug_value: typing.SupportsInt | typing.SupportsIndex,
) -> None:
  """
  Reset data to defaults, fill everything else with debug_value.
  """

def mj_resetDataKeyframe(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  key: typing.SupportsInt | typing.SupportsIndex,
) -> None:
  """
  Reset data. If 0 <= key < nkey, set fields from specified keyframe.
  """

def mj_rne(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  flg_acc: typing.SupportsInt | typing.SupportsIndex,
  result: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
) -> None:
  """
  RNE: compute M(qpos)*qacc + C(qpos,qvel); flg_acc=0 removes inertial term.
  """

def mj_rnePostConstraint(
  m: mujoco._structs.MjModel, d: mujoco._structs.MjData
) -> None:
  """
  RNE with complete data: compute cacc, cfrc_ext, cfrc_int.
  """

def mj_saveLastXML(filename: str, m: mujoco._structs.MjModel) -> None:
  """
  Update XML data structures with info from low-level model created with mj_loadXML, save as MJCF. If error is not NULL, it must have size error_sz.
  """

def mj_saveModel(
  m: mujoco._structs.MjModel,
  filename: str | None = None,
  buffer: typing.Annotated[
    numpy.typing.NDArray[numpy.uint8], '[m, 1]', 'flags.writeable'
  ]
  | None = None,
) -> None:
  """
  Save model to binary MJB file or memory buffer; buffer has precedence when given.
  """

def mj_sensorAcc(m: mujoco._structs.MjModel, d: mujoco._structs.MjData) -> None:
  """
  Evaluate acceleration and force-dependent sensors.
  """

def mj_sensorPos(m: mujoco._structs.MjModel, d: mujoco._structs.MjData) -> None:
  """
  Evaluate position-dependent sensors.
  """

def mj_sensorVel(m: mujoco._structs.MjModel, d: mujoco._structs.MjData) -> None:
  """
  Evaluate velocity-dependent sensors.
  """

def mj_setCacheCapacity(
  cache: typing_extensions.CapsuleType,
  size: typing.SupportsInt | typing.SupportsIndex,
) -> int:
  """
  Set the capacity of the asset cache in bytes (0 to disable); return the new capacity.
  """

def mj_setConst(m: mujoco._structs.MjModel, d: mujoco._structs.MjData) -> None:
  """
  Set constant fields of mjModel, corresponding to qpos0 configuration.
  """

def mj_setKeyframe(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  k: typing.SupportsInt | typing.SupportsIndex,
) -> None:
  """
  Copy current state to the k-th model keyframe.
  """

def mj_setLengthRange(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  index: typing.SupportsInt | typing.SupportsIndex,
  opt: mujoco._structs.MjLROpt,
) -> None:
  """
  Set actuator_lengthrange for specified actuator; return 1 if ok, 0 if error.
  """

def mj_setState(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  state: numpy.typing.ArrayLike,
  sig: typing.SupportsInt | typing.SupportsIndex,
) -> None:
  """
  Set state.
  """

def mj_setTotalmass(
  m: mujoco._structs.MjModel,
  newmass: typing.SupportsFloat | typing.SupportsIndex,
) -> None:
  """
  Scale body masses and inertias to achieve specified total mass.
  """

def mj_sizeModel(m: mujoco._structs.MjModel) -> int:
  """
  Return size of buffer needed to hold model.
  """

def mj_solveM(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  x: numpy.typing.NDArray[numpy.float32] | numpy.typing.NDArray[numpy.float64],
  y: numpy.typing.ArrayLike,
) -> None:
  """
  Solve linear system M * x = y using factorization:  x = inv(L'*D*L)*y
  """

def mj_solveM2(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  x: numpy.typing.NDArray[numpy.float32] | numpy.typing.NDArray[numpy.float64],
  y: numpy.typing.ArrayLike,
  sqrtInvD: numpy.typing.ArrayLike,
) -> None:
  """
  Half of linear solve:  x = sqrt(inv(D))*inv(L')*y
  """

def mj_stateSize(
  m: mujoco._structs.MjModel, sig: typing.SupportsInt | typing.SupportsIndex
) -> int:
  """
  Return size of state signature.
  """

def mj_step(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  nstep: typing.SupportsInt | typing.SupportsIndex = 1,
) -> None:
  """Advance simulation, use control callback to obtain external force and control. Optionally, repeat nstep times.

  Advance time by nstep simulation steps using the current state and controls.

  >>> import mujoco
  >>> model = mujoco.MjModel.from_xml_string('<mujoco/>')
  >>> data = mujoco.MjData(model)
  >>> mujoco.mj_step(model, data)
  >>> data.time > 0
  True
  """

def mj_step1(m: mujoco._structs.MjModel, d: mujoco._structs.MjData) -> None:
  """
  Advance simulation in two steps: before external force and control is set by user.
  """

def mj_step2(m: mujoco._structs.MjModel, d: mujoco._structs.MjData) -> None:
  """
  Advance simulation in two steps: after external force and control is set by user.
  """

def mj_subtreeVel(
  m: mujoco._structs.MjModel, d: mujoco._structs.MjData
) -> None:
  """
  Sub-tree linear velocity and angular momentum: compute subtree_linvel, subtree_angmom.
  """

def mj_tendon(m: mujoco._structs.MjModel, d: mujoco._structs.MjData) -> None:
  """
  Compute tendon lengths, velocities and moment arms.
  """

def mj_transmission(
  m: mujoco._structs.MjModel, d: mujoco._structs.MjData
) -> None:
  """
  Compute actuator transmission lengths and moments.
  """

def mj_version() -> int:
  """
  Return version number: 1.0.2 is encoded as 102.
  """

def mj_versionString() -> str:
  """
  Return the current version of MuJoCo as a null-terminated string.
  """

def mjd_inverseFD(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  eps: typing.SupportsFloat | typing.SupportsIndex,
  flg_actuation: bool,
  DfDq: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64]
  | None,
  DfDv: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64]
  | None,
  DfDa: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64]
  | None,
  DsDq: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64]
  | None,
  DsDv: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64]
  | None,
  DsDa: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64]
  | None,
  DmDq: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64]
  | None,
) -> None:
  """
  Finite differenced Jacobians of (force, sensors) = mj_inverse(state, acceleration)   All outputs are optional. Output dimensions (transposed w.r.t Control Theory convention):     DfDq: (nv x nv)     DfDv: (nv x nv)     DfDa: (nv x nv)     DsDq: (nv x nsensordata)     DsDv: (nv x nsensordata)     DsDa: (nv x nsensordata)     DmDq: (nv x nC)   single-letter shortcuts:     inputs: q=qpos, v=qvel, a=qacc     outputs: f=qfrc_inverse, s=sensordata, m=M   notes:     optionally computes mass matrix Jacobian DmDq     flg_actuation specifies whether to subtract qfrc_actuator from qfrc_inverse
  """

def mjd_quatIntegrate(
  vel: numpy.typing.ArrayLike,
  scale: typing.SupportsFloat | typing.SupportsIndex,
  Dquat: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  Dvel: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  Dscale: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
) -> None:
  """
  Derivatives of mju_quatIntegrate.
  """

def mjd_subQuat(
  qa: numpy.typing.ArrayLike,
  qb: numpy.typing.ArrayLike,
  Da: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64]
  | None,
  Db: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64]
  | None,
) -> None:
  """
  Derivatives of mju_subQuat.
  """

def mjd_transitionFD(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  eps: typing.SupportsFloat | typing.SupportsIndex,
  flg_centered: bool,
  A: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64]
  | None,
  B: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64]
  | None,
  C: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64]
  | None,
  D: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64]
  | None,
) -> None:
  """
  Finite differenced transition matrices (control theory notation)   d(x_next) = A*dx + B*du   d(sensor) = C*dx + D*du   required output matrix dimensions:      A: (2*nv+na x 2*nv+na)      B: (2*nv+na x nu)      D: (nsensordata x 2*nv+na)      C: (nsensordata x nu)
  """

def mju_Halton(
  index: typing.SupportsInt | typing.SupportsIndex,
  base: typing.SupportsInt | typing.SupportsIndex,
) -> float:
  """
  Generate Halton sequence.
  """

def mju_L1(
  vec: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
) -> float:
  """
  Return L1 norm: sum(abs(vec)).
  """

def mju_QP(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  dual: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64]
  | None,
  active: typing.Annotated[
    numpy.typing.NDArray[numpy.int32], '[m, 1]', 'flags.writeable'
  ]
  | None,
  work: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64]
  | None,
  H: numpy.typing.ArrayLike,
  g: numpy.typing.ArrayLike,
  lower: numpy.typing.ArrayLike | None,
  upper: numpy.typing.ArrayLike | None,
  A: numpy.typing.ArrayLike | None,
  alower: numpy.typing.ArrayLike | None,
  aupper: numpy.typing.ArrayLike | None,
  threshold: numpy.typing.ArrayLike | None,
  compliance: numpy.typing.ArrayLike | None,
) -> int:
  """
  minimize 0.5*x'*H*x + x'*g  s.t. lower <= x <= upper, alower <= A*x <= aupper   inputs:     n           - number of variables     m           - number of rows of A     H           - PSD matrix                n*n     g           - bias vector               n     lower       - lower bounds on x         n     upper       - upper bounds on x         n     A           - constraint matrix         m*n     alower      - lower bounds on A*x       m     aupper      - upper bounds on A*x       m     threshold   - multiplier thresholds     n+m     compliance  - constraint compliances    n+m     active      - active set warmstart      n+m   return value:     number of active constraints, or     -1: H is not PSD, -2: infeasible, -3: unbounded, -4: iteration limit   outputs (required):     res         - solution                  n   outputs (optional):     dual        - constraint multipliers    n+m     active      - constraint states         n+m   notes:     constraints are the n bounds on x followed by the m rows of A     a bound with absolute value mjMAXVAL or larger is ignored, equal bounds are an equality     a positive multiplier corresponds to an upper bound, a negative one to a lower bound     constraint states are 0: inactive, +-1: holds at upper/lower bound, +-2: yields     a constraint with positive compliance is soft: it holds while the absolute value of     its multiplier is below threshold, and is then violated by compliance*(|dual|-threshold)     nonzero values of active are used to warmstart the solver     only the lower triangle of H is read     a singular H is handled with proximal iterations, H = 0 is a linear program     work (if given) must have allocated size n*n + (n+m)*(2*n+m+13)
  """

def mju_add(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  vec1: numpy.typing.ArrayLike,
  vec2: numpy.typing.ArrayLike,
) -> None:
  """
  Set res = vec1 + vec2.
  """

def mju_add3(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  vec1: numpy.typing.ArrayLike,
  vec2: numpy.typing.ArrayLike,
) -> None:
  """
  Set res = vec1 + vec2.
  """

def mju_addScl(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  vec1: numpy.typing.ArrayLike,
  vec2: numpy.typing.ArrayLike,
  scl: typing.SupportsFloat | typing.SupportsIndex,
) -> None:
  """
  Set res = vec1 + vec2*scl.
  """

def mju_addScl3(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  vec1: numpy.typing.ArrayLike,
  vec2: numpy.typing.ArrayLike,
  scl: typing.SupportsFloat | typing.SupportsIndex,
) -> None:
  """
  Set res = vec1 + vec2*scl.
  """

def mju_addTo(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  vec: numpy.typing.ArrayLike,
) -> None:
  """
  Set res = res + vec.
  """

def mju_addTo3(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  vec: numpy.typing.ArrayLike,
) -> None:
  """
  Set res = res + vec.
  """

def mju_addToScl(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  vec: numpy.typing.ArrayLike,
  scl: typing.SupportsFloat | typing.SupportsIndex,
) -> None:
  """
  Set res = res + vec*scl.
  """

def mju_addToScl3(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  vec: numpy.typing.ArrayLike,
  scl: typing.SupportsFloat | typing.SupportsIndex,
) -> None:
  """
  Set res = res + vec*scl.
  """

def mju_axisAngle2Quat(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  axis: numpy.typing.ArrayLike,
  angle: typing.SupportsFloat | typing.SupportsIndex,
) -> None:
  """
  Convert axisAngle to quaternion.
  """

def mju_band2Dense(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  mat: numpy.typing.ArrayLike,
  ntotal: typing.SupportsInt | typing.SupportsIndex,
  nband: typing.SupportsInt | typing.SupportsIndex,
  ndense: typing.SupportsInt | typing.SupportsIndex,
  flg_sym: bool,
) -> None:
  """
  Convert banded matrix to dense matrix, fill upper triangle if flg_sym>0.
  """

def mju_bandDiag(
  i: typing.SupportsInt | typing.SupportsIndex,
  ntotal: typing.SupportsInt | typing.SupportsIndex,
  nband: typing.SupportsInt | typing.SupportsIndex,
  ndense: typing.SupportsInt | typing.SupportsIndex,
) -> int:
  """
  Address of diagonal element i in band-dense matrix representation.
  """

def mju_bandMulMatVec(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  mat: numpy.typing.ArrayLike,
  vec: numpy.typing.ArrayLike,
  ntotal: typing.SupportsInt | typing.SupportsIndex,
  nband: typing.SupportsInt | typing.SupportsIndex,
  ndense: typing.SupportsInt | typing.SupportsIndex,
  nvec: typing.SupportsInt | typing.SupportsIndex,
  flg_sym: bool,
) -> None:
  """
  Multiply band-diagonal matrix with nvec vectors, include upper triangle if flg_sym>0.
  """

def mju_boxQP(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  R: numpy.typing.NDArray[numpy.float32] | numpy.typing.NDArray[numpy.float64],
  index: typing.Annotated[
    numpy.typing.NDArray[numpy.int32], '[m, 1]', 'flags.writeable'
  ]
  | None,
  H: numpy.typing.ArrayLike,
  g: numpy.typing.ArrayLike,
  lower: numpy.typing.ArrayLike | None,
  upper: numpy.typing.ArrayLike | None,
) -> int:
  """
  minimize 0.5*x'*H*x + x'*g  s.t. lower <= x <= upper; return rank or -1 if failed   inputs:     n           - problem dimension     H           - SPD matrix                n*n     g           - bias vector               n     lower       - lower bounds              n     upper       - upper bounds              n     res         - solution warmstart        n   return value:     nfree <= n  - rank of unconstrained subspace, -1 if failure   outputs (required):     res         - solution                  n     R           - subspace Cholesky factor  nfree*nfree    allocated: n*(n+7)   outputs (optional):     index       - set of free dimensions    nfree          allocated: n   notes:     the initial value of res is used to warmstart the solver     R must have allocatd size n*(n+7), but only nfree*nfree values are used in output     index (if given) must have allocated size n, but only nfree values are used in output     only the lower triangles of H and R and are read from and written to, respectively     the convenience function mju_boxQPmalloc allocates the required data structures
  """

def mju_cholFactor(
  mat: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  mindiag: typing.SupportsFloat | typing.SupportsIndex,
) -> int:
  """
  Cholesky decomposition: mat = L*L'; return rank, decomposition performed in-place into mat.
  """

def mju_cholFactorBand(
  mat: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  ntotal: typing.SupportsInt | typing.SupportsIndex,
  nband: typing.SupportsInt | typing.SupportsIndex,
  ndense: typing.SupportsInt | typing.SupportsIndex,
  diagadd: typing.SupportsFloat | typing.SupportsIndex,
  diagmul: typing.SupportsFloat | typing.SupportsIndex,
) -> float:
  """
  Band-dense Cholesky decomposition.  Return minimum value in the factorized diagonal, or 0 if rank-deficient.  mat has (ntotal-ndense) x nband + ndense x ntotal elements.  The first (ntotal-ndense) x nband store the band part, left of diagonal, inclusive.  The second ndense x ntotal store the band part as entire dense rows.  Add diagadd+diagmul*mat_ii to diagonal before factorization.
  """

def mju_cholSolve(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  mat: numpy.typing.ArrayLike,
  vec: numpy.typing.ArrayLike,
) -> None:
  """
  Solve (mat*mat') * res = vec, where mat is a Cholesky factor.
  """

def mju_cholSolveBand(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  mat: numpy.typing.ArrayLike,
  vec: numpy.typing.ArrayLike,
  ntotal: typing.SupportsInt | typing.SupportsIndex,
  nband: typing.SupportsInt | typing.SupportsIndex,
  ndense: typing.SupportsInt | typing.SupportsIndex,
) -> None:
  """
  Solve (mat*mat')*res = vec where mat is a band-dense Cholesky factor.
  """

def mju_cholUpdate(
  mat: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  x: numpy.typing.NDArray[numpy.float32] | numpy.typing.NDArray[numpy.float64],
  flg_plus: typing.SupportsInt | typing.SupportsIndex,
) -> int:
  """
  Cholesky rank-one update: L*L' +/- x*x'; return rank.
  """

def mju_clip(
  x: typing.SupportsFloat | typing.SupportsIndex,
  min: typing.SupportsFloat | typing.SupportsIndex,
  max: typing.SupportsFloat | typing.SupportsIndex,
) -> float:
  """
  Clip x to the range [min, max].
  """

def mju_copy(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  vec: numpy.typing.ArrayLike,
) -> None:
  """
  Set res = vec.
  """

def mju_copy3(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  data: numpy.typing.ArrayLike,
) -> None:
  """
  Set res = vec.
  """

def mju_copy4(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  data: numpy.typing.ArrayLike,
) -> None:
  """
  Set res = vec.
  """

def mju_cross(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  a: numpy.typing.ArrayLike,
  b: numpy.typing.ArrayLike,
) -> None:
  """
  Compute cross-product: res = cross(a, b).
  """

def mju_d2n(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  vec: numpy.typing.ArrayLike,
) -> None:
  """
  Convert from double to mjtNum.
  """

def mju_decodePyramid(
  force: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  pyramid: numpy.typing.ArrayLike,
  mu: numpy.typing.ArrayLike,
) -> None:
  """
  Convert pyramid representation to contact force.
  """

def mju_dense2Band(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  mat: numpy.typing.ArrayLike,
  ntotal: typing.SupportsInt | typing.SupportsIndex,
  nband: typing.SupportsInt | typing.SupportsIndex,
  ndense: typing.SupportsInt | typing.SupportsIndex,
) -> None:
  """
  Convert dense matrix to banded matrix.
  """

def mju_dense2sparse(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  mat: numpy.typing.ArrayLike,
  rownnz: typing.Annotated[
    numpy.typing.NDArray[numpy.int32], '[m, 1]', 'flags.writeable'
  ],
  rowadr: typing.Annotated[
    numpy.typing.NDArray[numpy.int32], '[m, 1]', 'flags.writeable'
  ],
  colind: typing.Annotated[
    numpy.typing.NDArray[numpy.int32], '[m, 1]', 'flags.writeable'
  ],
) -> int:
  """
  Convert matrix from dense to sparse.  nnz is size of res and colind; return 1 if too small, 0 otherwise.
  """

def mju_derivQuat(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  quat: numpy.typing.ArrayLike,
  vel: numpy.typing.ArrayLike,
) -> None:
  """
  Compute time-derivative of quaternion, given 3D rotational velocity.
  """

def mju_dist3(
  pos1: numpy.typing.ArrayLike, pos2: numpy.typing.ArrayLike
) -> float:
  """
  Return Cartesian distance between 3D vectors pos1 and pos2.
  """

def mju_dot(
  vec1: numpy.typing.ArrayLike, vec2: numpy.typing.ArrayLike
) -> float:
  """
  Return dot-product of vec1 and vec2.
  """

def mju_dot3(
  vec1: numpy.typing.ArrayLike, vec2: numpy.typing.ArrayLike
) -> float:
  """
  Return dot-product of vec1 and vec2.
  """

def mju_eig3(
  eigval: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  eigvec: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  quat: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  mat: numpy.typing.ArrayLike,
) -> int:
  """
  Eigenvalue decomposition of symmetric 3x3 matrix, mat = eigvec * diag(eigval) * eigvec'.
  """

def mju_encodePyramid(
  pyramid: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  force: numpy.typing.ArrayLike,
  mu: numpy.typing.ArrayLike,
) -> None:
  """
  Convert contact force to pyramid representation.
  """

def mju_euler2Quat(
  quat: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  euler: numpy.typing.ArrayLike,
  seq: str,
) -> None:
  """
  Convert sequence of Euler angles (radians) to quaternion. seq[0,1,2] must be in 'xyzXYZ', lower/upper-case mean intrinsic/extrinsic rotations.
  """

def mju_eye(
  mat: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
) -> None:
  """
  Set mat to the identity matrix.
  """

def mju_f2n(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  vec: typing.Annotated[numpy.typing.NDArray[numpy.float32], '[m, 1]'],
) -> None:
  """
  Convert from float to mjtNum.
  """

def mju_fill(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  val: typing.SupportsFloat | typing.SupportsIndex,
) -> None:
  """
  Set res = val.
  """

def mju_getXMLDependencies(filename: str) -> list[str]:
  """
  Given MJCF filename, fills dependencies with a list of all other asset files it depends on. The search is recursive, and the list includes the filename itself.
  """

def mju_insertionSort(
  list: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
) -> None:
  """
  Insertion sort, resulting list is in increasing order.
  """

def mju_insertionSortInt(
  list: typing.Annotated[
    numpy.typing.NDArray[numpy.int32], '[m, 1]', 'flags.writeable'
  ],
) -> None:
  """
  Integer insertion sort, resulting list is in increasing order.
  """

def mju_isBad(x: typing.SupportsFloat | typing.SupportsIndex) -> int:
  """
  Return 1 if nan or abs(x)>mjMAXVAL, 0 otherwise. Used by check functions.
  """

def mju_isZero(
  vec: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
) -> int:
  """
  Return 1 if all elements are 0.
  """

def mju_mat2Quat(
  quat: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  mat: numpy.typing.ArrayLike,
) -> None:
  """
  Convert 3D rotation matrix to quaternion.
  """

def mju_mat2Rot(
  quat: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  mat: numpy.typing.ArrayLike,
) -> int:
  """
  Extract 3D rotation from an arbitrary 3x3 matrix by refining the input quaternion. Return the number of iterations required to converge.
  """

def mju_max(
  a: typing.SupportsFloat | typing.SupportsIndex,
  b: typing.SupportsFloat | typing.SupportsIndex,
) -> float:
  """
  Return max(a,b) with single evaluation of a and b.
  """

def mju_min(
  a: typing.SupportsFloat | typing.SupportsIndex,
  b: typing.SupportsFloat | typing.SupportsIndex,
) -> float:
  """
  Return min(a,b) with single evaluation of a and b.
  """

def mju_mulMatMat(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  mat1: numpy.typing.ArrayLike,
  mat2: numpy.typing.ArrayLike,
) -> None:
  """
  Multiply matrices: res = mat1 * mat2.
  """

def mju_mulMatMatT(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  mat1: numpy.typing.ArrayLike,
  mat2: numpy.typing.ArrayLike,
) -> None:
  """
  Multiply matrices, second argument transposed: res = mat1 * mat2'.
  """

def mju_mulMatTMat(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  mat1: numpy.typing.ArrayLike,
  mat2: numpy.typing.ArrayLike,
) -> None:
  """
  Multiply matrices, first argument transposed: res = mat1' * mat2.
  """

def mju_mulMatTVec(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  mat: numpy.typing.ArrayLike,
  vec: numpy.typing.ArrayLike,
) -> None:
  """
  Multiply transposed matrix and vector: res = mat' * vec.
  """

def mju_mulMatTVec3(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  mat: numpy.typing.ArrayLike,
  vec: numpy.typing.ArrayLike,
) -> None:
  """
  Multiply transposed 3-by-3 matrix by vector: res = mat' * vec.
  """

def mju_mulMatVec(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  mat: numpy.typing.ArrayLike,
  vec: numpy.typing.ArrayLike,
) -> None:
  """
  Multiply matrix and vector: res = mat * vec.
  """

def mju_mulMatVec3(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  mat: numpy.typing.ArrayLike,
  vec: numpy.typing.ArrayLike,
) -> None:
  """
  Multiply 3-by-3 matrix by vector: res = mat * vec.
  """

def mju_mulPose(
  posres: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  quatres: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  pos1: numpy.typing.ArrayLike,
  quat1: numpy.typing.ArrayLike,
  pos2: numpy.typing.ArrayLike,
  quat2: numpy.typing.ArrayLike,
) -> None:
  """
  Multiply two poses.
  """

def mju_mulQuat(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  quat1: numpy.typing.ArrayLike,
  quat2: numpy.typing.ArrayLike,
) -> None:
  """
  Multiply quaternions.
  """

def mju_mulQuatAxis(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  quat: numpy.typing.ArrayLike,
  axis: numpy.typing.ArrayLike,
) -> None:
  """
  Multiply quaternion and axis.
  """

def mju_mulVecMatVec(
  vec1: numpy.typing.ArrayLike,
  mat: numpy.typing.ArrayLike,
  vec2: numpy.typing.ArrayLike,
) -> float:
  """
  Multiply square matrix with vectors on both sides: return vec1' * mat * vec2.
  """

def mju_muscleBias(
  len: typing.SupportsFloat | typing.SupportsIndex,
  lengthrange: numpy.typing.ArrayLike,
  acc0: typing.SupportsFloat | typing.SupportsIndex,
  prm: numpy.typing.ArrayLike,
) -> float:
  """
  Muscle passive force, prm = (range[2], force, scale, lmin, lmax, vmax, fpmax, fvmax).
  """

def mju_muscleDynamics(
  ctrl: typing.SupportsFloat | typing.SupportsIndex,
  act: typing.SupportsFloat | typing.SupportsIndex,
  prm: numpy.typing.ArrayLike,
) -> float:
  """
  Muscle activation dynamics, prm = (tau_act, tau_deact, smoothing_width).
  """

def mju_muscleGain(
  len: typing.SupportsFloat | typing.SupportsIndex,
  vel: typing.SupportsFloat | typing.SupportsIndex,
  lengthrange: numpy.typing.ArrayLike,
  acc0: typing.SupportsFloat | typing.SupportsIndex,
  prm: numpy.typing.ArrayLike,
) -> float:
  """
  Muscle active force, prm = (range[2], force, scale, lmin, lmax, vmax, fpmax, fvmax).
  """

def mju_n2d(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  vec: numpy.typing.ArrayLike,
) -> None:
  """
  Convert from mjtNum to double.
  """

def mju_n2f(
  res: typing.Annotated[
    numpy.typing.NDArray[numpy.float32], '[m, 1]', 'flags.writeable'
  ],
  vec: numpy.typing.ArrayLike,
) -> None:
  """
  Convert from mjtNum to float.
  """

def mju_negPose(
  posres: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  quatres: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  pos: numpy.typing.ArrayLike,
  quat: numpy.typing.ArrayLike,
) -> None:
  """
  Conjugate pose, corresponding to the opposite spatial transformation.
  """

def mju_negQuat(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  quat: numpy.typing.ArrayLike,
) -> None:
  """
  Conjugate quaternion, corresponding to opposite rotation.
  """

def mju_norm(res: numpy.typing.ArrayLike) -> float:
  """
  Return vector length (without normalizing vector).
  """

def mju_norm3(vec: numpy.typing.ArrayLike) -> float:
  """
  Return vector length (without normalizing the vector).
  """

def mju_normalize(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
) -> float:
  """
  Normalize vector; return length before normalization.
  """

def mju_normalize3(
  vec: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
) -> float:
  """
  Normalize vector; return length before normalization.
  """

def mju_normalize4(
  vec: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
) -> float:
  """
  Normalize vector; return length before normalization.
  """

def mju_printMat(mat: numpy.typing.ArrayLike) -> None:
  """
  Print matrix to screen.
  """

def mju_printMatSparse(
  mat: numpy.typing.ArrayLike,
  rownnz: typing.Annotated[numpy.typing.NDArray[numpy.int32], '[m, 1]'],
  rowadr: typing.Annotated[numpy.typing.NDArray[numpy.int32], '[m, 1]'],
  colind: typing.Annotated[numpy.typing.NDArray[numpy.int32], '[m, 1]'],
) -> None:
  """
  Print sparse matrix to screen.
  """

def mju_quat2Mat(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  quat: numpy.typing.ArrayLike,
) -> None:
  """
  Convert quaternion to 3D rotation matrix.
  """

def mju_quat2Vel(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  quat: numpy.typing.ArrayLike,
  dt: typing.SupportsFloat | typing.SupportsIndex,
) -> None:
  """
  Convert quaternion (corresponding to orientation difference) to 3D velocity.
  """

def mju_quatIntegrate(
  quat: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  vel: numpy.typing.ArrayLike,
  scale: typing.SupportsFloat | typing.SupportsIndex,
) -> None:
  """
  Integrate quaternion given 3D angular velocity.
  """

def mju_quatZ2Vec(
  quat: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  vec: numpy.typing.ArrayLike,
) -> None:
  """
  Construct quaternion performing rotation from z-axis to given vector.
  """

def mju_rayGeom(
  pos: numpy.typing.ArrayLike,
  mat: numpy.typing.ArrayLike,
  size: numpy.typing.ArrayLike,
  pnt: numpy.typing.ArrayLike,
  vec: numpy.typing.ArrayLike,
  geomtype: typing.SupportsInt | typing.SupportsIndex,
  normal: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64]
  | None = None,
) -> float:
  """
  Intersect ray with pure geom; return nearest distance or -1 if no intersection.
  """

def mju_raySkin(
  nface: typing.SupportsInt | typing.SupportsIndex,
  nvert: typing.SupportsInt | typing.SupportsIndex,
  face: numpy.typing.ArrayLike,
  vert: numpy.typing.ArrayLike,
  pnt: numpy.typing.ArrayLike,
  vec: numpy.typing.ArrayLike,
  vertid: typing.Annotated[
    numpy.typing.NDArray[numpy.int32], '[1, 1]', 'flags.writeable'
  ]
  | None,
) -> float:
  """
  Intersect ray with skin; return nearest distance or -1 if no intersection, and also output nearest vertex id.
  """

def mju_rotVecQuat(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  vec: numpy.typing.ArrayLike,
  quat: numpy.typing.ArrayLike,
) -> None:
  """
  Rotate vector by quaternion.
  """

def mju_round(x: typing.SupportsFloat | typing.SupportsIndex) -> int:
  """
  Round x to nearest integer.
  """

def mju_scl(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  vec: numpy.typing.ArrayLike,
  scl: typing.SupportsFloat | typing.SupportsIndex,
) -> None:
  """
  Set res = vec*scl.
  """

def mju_scl3(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  vec: numpy.typing.ArrayLike,
  scl: typing.SupportsFloat | typing.SupportsIndex,
) -> None:
  """
  Set res = vec*scl.
  """

def mju_sigmoid(x: typing.SupportsFloat | typing.SupportsIndex) -> float:
  """
  Sigmoid function over 0<=x<=1 using quintic polynomial.
  """

def mju_sign(x: typing.SupportsFloat | typing.SupportsIndex) -> float:
  """
  Return sign of x: +1, -1 or 0.
  """

def mju_sparse2dense(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  mat: numpy.typing.ArrayLike,
  rownnz: typing.Annotated[numpy.typing.NDArray[numpy.int32], '[m, 1]'],
  rowadr: typing.Annotated[numpy.typing.NDArray[numpy.int32], '[m, 1]'],
  colind: typing.Annotated[numpy.typing.NDArray[numpy.int32], '[m, 1]'],
) -> None:
  """
  Convert matrix from sparse to dense.
  """

def mju_springDamper(
  pos0: typing.SupportsFloat | typing.SupportsIndex,
  vel0: typing.SupportsFloat | typing.SupportsIndex,
  Kp: typing.SupportsFloat | typing.SupportsIndex,
  Kv: typing.SupportsFloat | typing.SupportsIndex,
  dt: typing.SupportsFloat | typing.SupportsIndex,
) -> float:
  """
  Integrate spring-damper analytically; return pos(dt).
  """

def mju_sqrMatTD(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  mat: numpy.typing.ArrayLike,
  diag: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64]
  | None,
) -> None:
  """
  Set res = mat' * diag * mat if diag is not NULL, and res = mat' * mat otherwise.
  """

def mju_standardNormal(
  num2: typing.SupportsFloat | typing.SupportsIndex | None,
) -> float:
  """
  Standard normal random number generator (optional second number).
  """

def mju_str2Type(str: str) -> int:
  """
  Convert type name to type id (mjtObj).
  """

def mju_sub(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  vec1: numpy.typing.ArrayLike,
  vec2: numpy.typing.ArrayLike,
) -> None:
  """
  Set res = vec1 - vec2.
  """

def mju_sub3(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  vec1: numpy.typing.ArrayLike,
  vec2: numpy.typing.ArrayLike,
) -> None:
  """
  Set res = vec1 - vec2.
  """

def mju_subFrom(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  vec: numpy.typing.ArrayLike,
) -> None:
  """
  Set res = res - vec.
  """

def mju_subFrom3(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  vec: numpy.typing.ArrayLike,
) -> None:
  """
  Set res = res - vec.
  """

def mju_subQuat(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  qa: numpy.typing.ArrayLike,
  qb: numpy.typing.ArrayLike,
) -> None:
  """
  Subtract quaternions, express as 3D velocity: qb*quat(res) = qa.
  """

def mju_sum(
  vec: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
) -> float:
  """
  Return sum(vec).
  """

def mju_sym2dense(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  mat: numpy.typing.ArrayLike,
  rownnz: typing.Annotated[numpy.typing.NDArray[numpy.int32], '[m, 1]'],
  rowadr: typing.Annotated[numpy.typing.NDArray[numpy.int32], '[m, 1]'],
  colind: typing.Annotated[numpy.typing.NDArray[numpy.int32], '[m, 1]'],
) -> None:
  """
  Convert lower-triangular symmetric CSR matrix to full dense matrix.
  """

def mju_symmetrize(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  mat: numpy.typing.ArrayLike,
) -> None:
  """
  Symmetrize square matrix res = (mat + mat')/2.
  """

def mju_threadpool(
  d: mujoco._structs.MjData, nthread: typing.SupportsInt | typing.SupportsIndex
) -> None:
  """
  Create a thread pool with nthread worker threads.
  """

def mju_transformSpatial(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  vec: numpy.typing.ArrayLike,
  flg_force: typing.SupportsInt | typing.SupportsIndex,
  newpos: numpy.typing.ArrayLike,
  oldpos: numpy.typing.ArrayLike,
  rotnew2old: numpy.typing.ArrayLike,
) -> None:
  """
  Coordinate transform of 6D motion or force vector in rotation:translation format. rotnew2old is 3-by-3, NULL means no rotation; flg_force specifies force or motion type.
  """

def mju_transpose(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  mat: numpy.typing.ArrayLike,
) -> None:
  """
  Transpose matrix: res = mat'.
  """

def mju_trnVecPose(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  pos: numpy.typing.ArrayLike,
  quat: numpy.typing.ArrayLike,
  vec: numpy.typing.ArrayLike,
) -> None:
  """
  Transform vector by pose.
  """

def mju_type2Str(type: typing.SupportsInt | typing.SupportsIndex) -> str:
  """
  Convert type id (mjtObj) to type name.
  """

def mju_unit4(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
) -> None:
  """
  Set res = (1,0,0,0).
  """

def mju_warningText(
  warning: typing.SupportsInt | typing.SupportsIndex,
  info: typing.SupportsInt | typing.SupportsIndex,
) -> str:
  """
  Construct a warning message given the warning type and info.
  """

def mju_writeLog(type: str, msg: str) -> None:
  """
  Write [datetime, type: message] to MUJOCO_LOG.TXT.
  """

def mju_writeNumBytes(nbytes: typing.SupportsInt | typing.SupportsIndex) -> str:
  """
  Return human readable number of bytes using standard letter suffix.
  """

def mju_zero(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
) -> None:
  """
  Set res = 0.
  """

def mju_zero3(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
) -> None:
  """
  Set res = 0.
  """

def mju_zero4(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
) -> None:
  """
  Set res = 0.
  """

def mjv_addGeoms(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  opt: mujoco._structs.MjvOption,
  pert: mujoco._structs.MjvPerturb,
  catmask: typing.SupportsInt | typing.SupportsIndex,
  scn: mujoco._structs.MjvScene,
) -> None:
  """
  Add geoms from selected categories.
  """

def mjv_alignToCamera(
  res: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  vec: numpy.typing.ArrayLike,
  forward: numpy.typing.ArrayLike,
) -> None:
  """
  Rotate 3D vec in horizontal plane by angle between (0,1) and (forward_x,forward_y).
  """

def mjv_applyPerturbForce(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  pert: mujoco._structs.MjvPerturb,
) -> None:
  """
  Set perturb force,torque in d->xfrc_applied, if selected body is dynamic.
  """

def mjv_applyPerturbPose(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  pert: mujoco._structs.MjvPerturb,
  flg_paused: typing.SupportsInt | typing.SupportsIndex,
) -> None:
  """
  Set perturb pos,quat in d->mocap when selected body is mocap, and in d->qpos otherwise. Write d->qpos only if flg_paused and subtree root for selected body has free joint.
  """

def mjv_cameraFrame(
  headpos: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  forward: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  up: numpy.typing.NDArray[numpy.float32] | numpy.typing.NDArray[numpy.float64],
  right: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  d: mujoco._structs.MjData,
  cam: mujoco._structs.MjvCamera,
) -> None:
  """
  Compute camera position and forward, up, and right vectors.
  """

def mjv_cameraFrustum(
  zver: typing.Annotated[
    numpy.typing.NDArray[numpy.float32], '[2, 1]', 'flags.writeable'
  ],
  zhor: typing.Annotated[
    numpy.typing.NDArray[numpy.float32], '[2, 1]', 'flags.writeable'
  ],
  zclip: typing.Annotated[
    numpy.typing.NDArray[numpy.float32], '[2, 1]', 'flags.writeable'
  ],
  m: mujoco._structs.MjModel,
  cam: mujoco._structs.MjvCamera,
) -> None:
  """
  Compute camera frustum: vertical, horizontal, and clip planes.
  """

def mjv_cameraInModel(
  headpos: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  forward: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  up: numpy.typing.NDArray[numpy.float32] | numpy.typing.NDArray[numpy.float64],
  scn: mujoco._structs.MjvScene,
) -> None:
  """
  Get camera info in model space; average left and right OpenGL cameras.
  """

def mjv_cameraInRoom(
  headpos: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  forward: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  up: numpy.typing.NDArray[numpy.float32] | numpy.typing.NDArray[numpy.float64],
  scn: mujoco._structs.MjvScene,
) -> None:
  """
  Get camera info in room space; average left and right OpenGL cameras.
  """

def mjv_connector(
  geom: mujoco._structs.MjvGeom,
  type: typing.SupportsInt | typing.SupportsIndex,
  width: typing.SupportsFloat | typing.SupportsIndex,
  from_: numpy.typing.ArrayLike,
  to: numpy.typing.ArrayLike,
) -> None:
  """
  Set (type, size, pos, mat) for connector-type geom between given points. Assume that mjv_initGeom was already called to set all other properties. Width of mjGEOM_LINE is denominated in pixels.
  """

def mjv_defaultCamera(cam: mujoco._structs.MjvCamera) -> None:
  """
  Set default camera.
  """

def mjv_defaultFigure(fig: mujoco._structs.MjvFigure) -> None:
  """
  Set default figure.
  """

def mjv_defaultFreeCamera(
  m: mujoco._structs.MjModel, cam: mujoco._structs.MjvCamera
) -> None:
  """
  Set default free camera.
  """

def mjv_defaultOption(opt: mujoco._structs.MjvOption) -> None:
  """
  Set default visualization options.
  """

def mjv_defaultPerturb(pert: mujoco._structs.MjvPerturb) -> None:
  """
  Set default perturbation.
  """

def mjv_frustumHeight(scn: mujoco._structs.MjvScene) -> float:
  """
  Get frustum height at unit distance from camera; average left and right OpenGL cameras.
  """

def mjv_initGeom(
  geom: mujoco._structs.MjvGeom,
  type: typing.SupportsInt | typing.SupportsIndex,
  size: numpy.typing.ArrayLike,
  pos: numpy.typing.ArrayLike,
  mat: numpy.typing.ArrayLike,
  rgba: typing.Annotated[numpy.typing.NDArray[numpy.float32], '[4, 1]'],
) -> None:
  """
  Initialize given geom fields when not NULL, set the rest to their default values.
  """

def mjv_initPerturb(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  scn: mujoco._structs.MjvScene,
  pert: mujoco._structs.MjvPerturb,
) -> None:
  """
  Copy perturb pos,quat from selected body; set scale for perturbation.
  """

def mjv_makeLights(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  scn: mujoco._structs.MjvScene,
) -> None:
  """
  Make list of lights.
  """

def mjv_model2room(
  roompos: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  roomquat: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  modelpos: numpy.typing.ArrayLike,
  modelquat: numpy.typing.ArrayLike,
  scn: mujoco._structs.MjvScene,
) -> None:
  """
  Transform pose from model to room space.
  """

def mjv_moveCamera(
  m: mujoco._structs.MjModel,
  action: typing.SupportsInt | typing.SupportsIndex,
  reldx: typing.SupportsFloat | typing.SupportsIndex,
  reldy: typing.SupportsFloat | typing.SupportsIndex,
  cam: mujoco._structs.MjvCamera,
) -> None:
  """
  Move camera with mouse; action is mjtMouse.
  """

def mjv_moveModel(
  m: mujoco._structs.MjModel,
  action: typing.SupportsInt | typing.SupportsIndex,
  reldx: typing.SupportsFloat | typing.SupportsIndex,
  reldy: typing.SupportsFloat | typing.SupportsIndex,
  roomup: numpy.typing.ArrayLike,
  scn: mujoco._structs.MjvScene,
) -> None:
  """
  Move model with mouse; action is mjtMouse.
  """

def mjv_movePerturb(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  action: typing.SupportsInt | typing.SupportsIndex,
  reldx: typing.SupportsFloat | typing.SupportsIndex,
  reldy: typing.SupportsFloat | typing.SupportsIndex,
  scn: mujoco._structs.MjvScene,
  pert: mujoco._structs.MjvPerturb,
) -> None:
  """
  Move perturb object with mouse; action is mjtMouse.
  """

def mjv_room2model(
  modelpos: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  modelquat: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  roompos: numpy.typing.ArrayLike,
  roomquat: numpy.typing.ArrayLike,
  scn: mujoco._structs.MjvScene,
) -> None:
  """
  Transform pose from room to model space.
  """

def mjv_select(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  vopt: mujoco._structs.MjvOption,
  aspectratio: typing.SupportsFloat | typing.SupportsIndex,
  relx: typing.SupportsFloat | typing.SupportsIndex,
  rely: typing.SupportsFloat | typing.SupportsIndex,
  scn: mujoco._structs.MjvScene,
  selpnt: numpy.typing.NDArray[numpy.float32]
  | numpy.typing.NDArray[numpy.float64],
  geomid: typing.Annotated[
    numpy.typing.NDArray[numpy.int32], '[1, 1]', 'flags.writeable'
  ],
  flexid: typing.Annotated[
    numpy.typing.NDArray[numpy.int32], '[1, 1]', 'flags.writeable'
  ],
  skinid: typing.Annotated[
    numpy.typing.NDArray[numpy.int32], '[1, 1]', 'flags.writeable'
  ],
) -> int:
  """
  Select geom, flex or skin with mouse; return bodyid; -1: none selected.
  """

def mjv_updateCamera(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  cam: mujoco._structs.MjvCamera,
  scn: mujoco._structs.MjvScene,
) -> None:
  """
  Update camera.
  """

def mjv_updateScene(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  opt: mujoco._structs.MjvOption,
  pert: mujoco._structs.MjvPerturb | None,
  cam: mujoco._structs.MjvCamera,
  catmask: typing.SupportsInt | typing.SupportsIndex,
  scn: mujoco._structs.MjvScene,
) -> None:
  """
  Update entire scene given model state.
  """

def mjv_updateSkin(
  m: mujoco._structs.MjModel,
  d: mujoco._structs.MjData,
  scn: mujoco._structs.MjvScene,
) -> None:
  """
  Update skins.
  """
