"""变换模型拟合：单应、三维旋转（Kabsch）、全序列联合优化（焦距 + 畸变 + 每帧旋转）。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix, csr_matrix
from scipy.spatial.transform import Rotation

from tentaikansoku.core.align.camera import CameraModel
from tentaikansoku.core.align.transform import HomographyTransform, RotationTransform, Transform
from tentaikansoku.core.errors import InvalidInputError

Float64Array = npt.NDArray[np.float64]

_SHARED = 3  # 焦距缩放、k1、k2
_FOCAL_PRIOR = 0.05  # 焦距先验的相对标准差（EXIF 焦距通常准到几个百分点）
_K_PRIOR = 0.3  # k1 / k2 先验标准差（宽松，只在约束不足时起作用）


@dataclass(frozen=True)
class PointPairs:
    """一帧与基准帧的匹配点：``frame[k]`` 对应 ``ref[k]``，``(N, 2)`` 像素坐标。"""

    frame: Float64Array
    ref: Float64Array


def residuals(transform: Transform, pairs: PointPairs) -> Float64Array:
    """把帧坐标映射到基准帧后与匹配点的距离（像素）。"""
    x, y = transform.to_reference(pairs.frame[:, 0], pairs.frame[:, 1])
    return np.hypot(x - pairs.ref[:, 0], y - pairs.ref[:, 1])


def fit_homography(pairs: PointPairs) -> HomographyTransform:
    if len(pairs.frame) < 4:
        raise InvalidInputError("单应拟合至少需要 4 对点")
    h, _ = cv2.findHomography(pairs.frame, pairs.ref, 0)
    if h is None:
        raise InvalidInputError("单应拟合失败（点共线或退化）")
    return HomographyTransform(np.asarray(h, dtype=np.float64))


def fit_rotation(camera: CameraModel, pairs: PointPairs) -> RotationTransform:
    """已知相机内参，用 Kabsch（SVD）求 ``v_ref = R · v``。"""
    if len(pairs.frame) < 3:
        raise InvalidInputError("旋转拟合至少需要 3 对点")
    v = camera.pixel_to_ray(pairs.frame[:, 0], pairs.frame[:, 1])
    w = camera.pixel_to_ray(pairs.ref[:, 0], pairs.ref[:, 1])
    u, _, vt = np.linalg.svd(w.T @ v)
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1.0, 1.0, d]) @ vt
    return RotationTransform(camera, r)


@dataclass(frozen=True)
class SequenceFit:
    camera: CameraModel
    transforms: list[RotationTransform]
    cost: float


def refine_rotation_sequence(
    camera: CameraModel,
    pairs: Sequence[PointPairs],
    initial: Sequence[RotationTransform] | None = None,
    *,
    fit_focal: bool = True,
    fit_distortion: bool = True,
    loss_scale_px: float = 1.0,
) -> SequenceFit:
    """全序列联合优化：共享的焦距 / 径向畸变 + 每帧旋转，最小化像素重投影误差。

    固定机位下所有帧共用同一镜头，每帧只有 3 个旋转自由度；数百对星点足以把焦距与畸变
    约束住（帧间旋转越大越准）。使用 soft-L1 损失抑制残余误配。

    Args:
        camera: 初始相机（EXIF 焦距估计）。
        pairs: 每帧与基准帧的匹配点。
        initial: 每帧初始旋转；缺省时用 :func:`fit_rotation` 估计。
        fit_focal, fit_distortion: 是否优化焦距 / 畸变。
        loss_scale_px: soft-L1 损失的尺度（像素）。
    """
    n = len(pairs)
    if n == 0:
        return SequenceFit(camera, [], 0.0)
    init = list(initial) if initial is not None else [fit_rotation(camera, p) for p in pairs]
    rotvecs0 = np.concatenate([Rotation.from_matrix(t.r).as_rotvec() for t in init])
    f0 = camera.focal_px
    x0 = np.concatenate([[1.0, camera.k1, camera.k2], rotvecs0])
    counts = [len(p.frame) for p in pairs]
    offsets = np.concatenate([[0], np.cumsum(counts)]) * 2
    n_obs = int(offsets[-1])

    def unpack(params: Float64Array) -> tuple[CameraModel, Float64Array]:
        scale = params[0] if fit_focal else 1.0
        k1 = params[1] if fit_distortion else camera.k1
        k2 = params[2] if fit_distortion else camera.k2
        cam = camera.with_intrinsics(f0 * scale, k1, k2)
        return cam, params[_SHARED:].reshape(n, 3)

    def fun(params: Float64Array) -> Float64Array:
        cam, rv = unpack(params)
        out = np.empty(n_obs + 3)
        for i, p in enumerate(pairs):
            r = Rotation.from_rotvec(rv[i]).as_matrix()
            rays = cam.pixel_to_ray(p.frame[:, 0], p.frame[:, 1]) @ r.T
            x, y = cam.ray_to_pixel(rays)
            res = np.stack([x - p.ref[:, 0], y - p.ref[:, 1]], axis=1).ravel()
            out[offsets[i] : offsets[i + 1]] = np.nan_to_num(res, nan=1e3)
        out[n_obs] = (params[0] - 1.0) / _FOCAL_PRIOR
        out[n_obs + 1] = (params[1] - camera.k1) / _K_PRIOR  # 先验以初值为中心（如 lensfun）
        out[n_obs + 2] = (params[2] - camera.k2) / _K_PRIOR
        return out

    sparsity = _sparsity(offsets, n_obs, x0.size)

    result = least_squares(
        fun,
        x0,
        jac_sparsity=sparsity,
        loss="soft_l1",
        f_scale=loss_scale_px,
        x_scale="jac",
        method="trf",
        max_nfev=200,
    )
    cam, rv = unpack(result.x)
    transforms = [RotationTransform(cam, Rotation.from_rotvec(v).as_matrix()) for v in rv]
    return SequenceFit(cam, transforms, float(result.cost))


def _sparsity(offsets: npt.NDArray[np.int64], n_obs: int, n_params: int) -> csr_matrix:
    """雅可比的稀疏结构：每帧的残差只依赖共享内参与该帧的 3 个旋转参数；末 3 行为内参先验。

    直接按下标构造（帧数上千、残差上百万行时，逐行赋值的 lil 矩阵要几十秒）。
    """
    rows_list, cols_list = [], []
    for i in range(len(offsets) - 1):
        rows = np.arange(int(offsets[i]), int(offsets[i + 1]))
        cols = np.concatenate([np.arange(_SHARED), _SHARED + 3 * i + np.arange(3)])
        rows_list.append(np.repeat(rows, len(cols)))
        cols_list.append(np.tile(cols, len(rows)))
    prior = np.arange(_SHARED)
    rows_list.append(n_obs + prior)
    cols_list.append(prior)
    r = np.concatenate(rows_list)
    c = np.concatenate(cols_list)
    data = np.ones(len(r), dtype=np.int8)
    return coo_matrix((data, (r, c)), shape=(n_obs + 3, n_params)).tocsr()
