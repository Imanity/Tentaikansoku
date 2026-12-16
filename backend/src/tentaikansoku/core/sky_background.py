"""全序列天空的逐帧背景与透明度（algorithms.md §12.7）。

固定机位下，光害、气辉梯度等背景固定在相机坐标里（随时间缓慢变化），星空则绕天极转动。
直接把全部帧按天球位置堆在一起，相机坐标中的背景会随星空被「抹开」，并在覆盖帧数变化处留下
亮度台阶。这里为每帧估计一个相机坐标中的平滑加性背景 ``B_f``，使不同帧在同一天球位置的
背景一致：

``O_f(p) − B_f(p) ≈ O_g(p') − B_g(p')``，``p`` 与 ``p'`` 看到同一天球方向。

只用成对的重叠采样估计 ``B_f`` 之差，不需要先得到天空本身（银河等真实结构在两边相同而抵消）。
绕天极旋转不变的背景分量（只随赤纬变化）无法由序列本身分辨，但它对所有帧相同，不产生接缝，
由岭约束置零，留给后续的去梯度处理。

云的判定用两条线索：星点带通信号相对全序列共识天空的局部回归斜率（透明度，需统计显著），
以及平滑残差的异常亮 / 暗（被光害照亮或遮住银河的云）；两者都相对同一相机位置的时间中值判断
（地平线附近的消光、静止的背景残差不算云），并要求在相邻帧中持续出现、面积不过小。
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt
from scipy.sparse import coo_matrix, csr_matrix

from tentaikansoku.core.align.camera import CameraModel
from tentaikansoku.core.align.transform import RotationTransform
from tentaikansoku.core.align.view import SkyViewTransform, ViewGeometry
from tentaikansoku.core.stack.warp import InverseMap

Float32Array = npt.NDArray[np.float32]
Float64Array = npt.NDArray[np.float64]

_HUBER = 1.5  # 稳健重加权的 Huber 阈值（以残差的 MAD σ 计）


def n_terms(order: int) -> int:
    return (order + 1) * (order + 2) // 2


def poly_design(xn: Float64Array, yn: Float64Array, order: int) -> Float64Array:
    """二元多项式设计矩阵 ``(N, n_terms)``：1, x, y, x², xy, y², …"""
    cols = []
    for total in range(order + 1):
        for j in range(total + 1):
            cols.append(xn ** (total - j) * yn**j)
    return np.stack(cols, axis=1)


def normalize(
    x: npt.ArrayLike, y: npt.ArrayLike, width: int, height: int
) -> tuple[Float64Array, Float64Array]:
    """全分辨率像素 → 以画面中心为原点、半宽为 1 的归一化坐标（两轴同尺度）。"""
    half = width / 2.0
    xn = (np.asarray(x, dtype=np.float64) - (width - 1) / 2.0) / half
    yn = (np.asarray(y, dtype=np.float64) - (height - 1) / 2.0) / half
    return xn, yn


@dataclass(frozen=True)
class BackgroundField:
    """一帧相机坐标中的平滑加性背景：``coefficients (n_terms, 3)``，按全分辨率归一化坐标。"""

    order: int
    width: int
    height: int
    coefficients: Float64Array

    def evaluate(self, x: npt.ArrayLike, y: npt.ArrayLike) -> Float64Array:
        """全分辨率像素坐标处的背景 ``(N, 3)``。"""
        xn, yn = normalize(np.ravel(x), np.ravel(y), self.width, self.height)
        out: Float64Array = poly_design(xn, yn, self.order) @ self.coefficients
        return out

    def image(self, width: int, height: int) -> Float32Array:
        """按像素中心换算到 ``(height, width)`` 分辨率的背景图 ``(h, w, 3)`` float32。"""
        ys, xs = np.mgrid[0:height, 0:width].astype(np.float64)
        fx = (xs + 0.5) * self.width / width - 0.5
        fy = (ys + 0.5) * self.height / height - 0.5
        return self.evaluate(fx, fy).reshape(height, width, 3).astype(np.float32)


def scaled_camera(camera: CameraModel, width: int, height: int) -> CameraModel:
    """全分辨率相机换算到缩小图（像素中心对齐）。两轴缩放差异忽略。"""
    k = width / camera.width
    return CameraModel(
        width,
        height,
        camera.focal_px * k,
        (camera.cx + 0.5) * k - 0.5,
        (camera.cy + 0.5) * (height / camera.height) - 0.5,
        camera.k1,
        camera.k2,
    )


def pair_offsets(n: int) -> list[int]:
    """成对比较的帧距：1, 2, 4, … 直到序列长度——短距连接相邻帧，长距约束空间梯度。"""
    out, k = [], 1
    while k < n:
        out.append(k)
        k *= 2
    return out


def _bilinear(image: Float32Array, x: Float64Array, y: Float64Array) -> Float32Array:
    """``(h, w, C)`` 图像在浮点坐标处的双线性取样；越界为 NaN。"""
    h, w = image.shape[:2]
    inside = (x >= 0) & (y >= 0) & (x <= w - 1) & (y <= h - 1)
    out = np.full((len(x), image.shape[2]), np.nan, dtype=np.float32)
    if not inside.any():
        return out
    xi, yi = x[inside], y[inside]
    x0 = np.minimum(np.floor(xi).astype(np.intp), w - 2)
    y0 = np.minimum(np.floor(yi).astype(np.intp), h - 2)
    fx, fy = (xi - x0)[:, None], (yi - y0)[:, None]
    v = (
        image[y0, x0] * (1 - fx) * (1 - fy)
        + image[y0, x0 + 1] * fx * (1 - fy)
        + image[y0 + 1, x0] * (1 - fx) * fy
        + image[y0 + 1, x0 + 1] * fx * fy
    )
    out[inside] = v.astype(np.float32)
    return out


def _nearest(
    mask: npt.NDArray[np.bool_], x: Float64Array, y: Float64Array
) -> npt.NDArray[np.bool_]:
    h, w = mask.shape
    xi = np.round(x)
    yi = np.round(y)
    inside = np.isfinite(xi) & np.isfinite(yi) & (xi >= 0) & (yi >= 0) & (xi < w) & (yi < h)
    out = np.zeros(len(x), dtype=bool)
    out[inside] = mask[yi[inside].astype(np.intp), xi[inside].astype(np.intp)]
    return out


def smooth_median(image: Float32Array) -> Float32Array:
    """5×5 中值：压掉星点，保留背景与银河等大尺度结构。"""
    return np.asarray(cv2.medianBlur(np.ascontiguousarray(image, dtype=np.float32), 5))


@dataclass(frozen=True)
class Vignetting:
    """径向暗角 ``V(ρ) = exp(a·ρ² + b·ρ⁴)``，``ρ`` 为到主点的距离 / 半对角线（全分辨率）。

    帧 = ``V · (天空 + 背景)``；校正时乘以增益 ``1 / V``（中心为 1，向四角增大）。
    """

    a: float = 0.0
    b: float = 0.0
    cx: float = 0.0
    cy: float = 0.0
    radius: float = 1.0

    @classmethod
    def none(cls, camera: CameraModel) -> Vignetting:
        return cls(0.0, 0.0, camera.cx, camera.cy, math.hypot(camera.width, camera.height) / 2)

    def rho2(self, x: npt.ArrayLike, y: npt.ArrayLike) -> Float64Array:
        dx = np.asarray(x, dtype=np.float64) - self.cx
        dy = np.asarray(y, dtype=np.float64) - self.cy
        out: Float64Array = (dx * dx + dy * dy) / (self.radius * self.radius)
        return out

    def gain(self, x: npt.ArrayLike, y: npt.ArrayLike) -> Float64Array:
        r2 = self.rho2(x, y)
        out: Float64Array = np.exp(-(self.a * r2 + self.b * r2 * r2))
        return out

    def gain_image(self, width: int, height: int, full: tuple[int, int]) -> Float32Array:
        """按像素中心换算到 ``(height, width)`` 的增益图 ``(h, w)`` float32。"""
        fw, fh = full
        xs = (np.arange(width, dtype=np.float64) + 0.5) * fw / width - 0.5
        ys = (np.arange(height, dtype=np.float64) + 0.5) * fh / height - 0.5
        return self.gain(xs[None, :], ys[:, None]).astype(np.float32)

    @property
    def corner_stops(self) -> float:
        """四角相对中心暗了多少档（正数 = 变暗）。"""
        return float(-(self.a + self.b) / math.log(2.0))


@dataclass(frozen=True)
class PairSamples:
    """成对重叠采样：帧 ``f`` 的取样点与帧 ``g`` 中看到同一天球方向的点（全分辨率坐标）。"""

    f: npt.NDArray[np.int64]
    g: npt.NDArray[np.int64]
    xf: Float64Array
    yf: Float64Array
    xg: Float64Array
    yg: Float64Array
    vf: Float64Array
    """``(M, 3)`` 帧 ``f`` 在取样点的平滑值（未校正暗角）。"""
    vg: Float64Array

    @property
    def size(self) -> int:
        return len(self.f)


def collect_pairs(
    load: Callable[[int], Float32Array],
    valid: Callable[[int], npt.NDArray[np.bool_]],
    rotations: Sequence[Float64Array],
    camera: CameraModel,
    full_size: tuple[int, int],
    *,
    grid: tuple[int, int] = (28, 19),
    check: Callable[[], None] | None = None,
) -> PairSamples:
    """在缩小帧上收集成对重叠采样（5×5 中值去掉星点，保留背景与银河）。

    Args:
        load: ``i → (h, w, 3) float32`` 缩小后的线性帧（同一缩放 ``camera``）。
        valid: ``i → (h, w) bool`` 可用于比较的天空像素（已排除地景、云）。
        rotations: 各帧到锚点帧的旋转 ``R_f``（``s = R_f · v``）。
        camera: 缩小分辨率下的相机模型。
        full_size: 全分辨率 ``(width, height)``，坐标按它输出。
    """
    n = len(rotations)
    fw, fh = full_size
    h, w = camera.height, camera.width
    gx = np.linspace(0.04 * w, 0.96 * w, grid[0])
    gy = np.linspace(0.04 * h, 0.96 * h, grid[1])
    px, py = (a.ravel() for a in np.meshgrid(gx, gy))
    rays = camera.pixel_to_ray(px, py)
    full_x, full_y = (px + 0.5) * fw / w - 0.5, (py + 0.5) * fh / h - 0.5

    medians: dict[int, Float32Array] = {}
    masks: dict[int, npt.NDArray[np.bool_]] = {}

    def median(i: int) -> Float32Array:
        if i not in medians:
            medians[i] = smooth_median(load(i))
            # 中值核内混有地景 / 云时不可信：有效区向内收一圈
            m = valid(i).astype(np.uint8)
            masks[i] = cv2.erode(m, np.ones((5, 5), np.uint8)).astype(bool)
        return medians[i]

    parts: dict[str, list[npt.NDArray[np.generic]]] = {
        k: [] for k in ("f", "g", "xf", "yf", "xg", "yg", "vf", "vg")
    }
    offsets = pair_offsets(n)
    for f in range(n):
        if check is not None:
            check()
        mf = median(f)
        here_ok = _nearest(masks[f], px, py)
        vf = _bilinear(mf, px, py)
        s = rays @ np.asarray(rotations[f]).T
        for off in offsets:
            g = f + off
            if g >= n:
                break
            mg = median(g)
            qx, qy = camera.ray_to_pixel(s @ np.asarray(rotations[g]))
            ok = here_ok & _nearest(masks[g], qx, qy)
            if ok.sum() < 6:
                continue
            vg = _bilinear(mg, qx[ok], qy[ok])
            idx = np.flatnonzero(ok)
            finite = np.isfinite(vg).all(axis=1) & np.isfinite(vf[idx]).all(axis=1)
            if finite.sum() < 6:
                continue
            idx = idx[finite]
            parts["f"].append(np.full(len(idx), f))
            parts["g"].append(np.full(len(idx), g))
            parts["xf"].append(full_x[idx])
            parts["yf"].append(full_y[idx])
            parts["xg"].append((qx[idx] + 0.5) * fw / w - 0.5)
            parts["yg"].append((qy[idx] + 0.5) * fh / h - 0.5)
            parts["vf"].append(vf[idx].astype(np.float64))
            parts["vg"].append(vg[finite].astype(np.float64))
        for old in [i for i in medians if i <= f]:
            # 配对只向后取：序号不大于 f 的帧之后不再需要
            del medians[old], masks[old]
    if not parts["f"]:
        empty = np.zeros(0)
        return PairSamples(
            np.zeros(0, np.int64),
            np.zeros(0, np.int64),
            empty,
            empty,
            empty,
            empty,
            np.zeros((0, 3)),
            np.zeros((0, 3)),
        )
    cat = {k: np.concatenate(v) for k, v in parts.items()}
    return PairSamples(
        cat["f"].astype(np.int64),
        cat["g"].astype(np.int64),
        cat["xf"],
        cat["yf"],
        cat["xg"],
        cat["yg"],
        cat["vf"],
        cat["vg"],
    )


def _huber_weights(res: Float64Array) -> Float64Array:
    sigma = 1.4826 * float(np.median(np.abs(res))) + 1e-12
    z = np.abs(res) / (_HUBER * sigma)
    out: Float64Array = np.where(z <= 1.0, 1.0, 1.0 / np.maximum(z, 1e-12))
    return out


def solve_backgrounds(
    pairs: PairSamples,
    n: int,
    full_size: tuple[int, int],
    vignetting: Vignetting | None,
    *,
    order: int = 2,
    temporal: float = 0.3,
    ridge: float = 0.02,
    iterations: int = 4,
) -> tuple[Float64Array, Float64Array]:
    """暗角固定时求各帧背景系数 ``(N, n_terms, 3)``；同时返回最终残差 ``(M, 3)``。

    观测：``vf·u(pf) − B_f(pf) = vg·u(pg) − B_g(pg)``。约束：相邻帧系数平滑、非常数项岭约束、
    常数项总和为 0（规范：整体天光水平留在数据里）。
    """
    k = n_terms(order)
    fw, fh = full_size
    m = pairs.size
    uf = np.ones(m) if vignetting is None else vignetting.gain(pairs.xf, pairs.yf)
    ug = np.ones(m) if vignetting is None else vignetting.gain(pairs.xg, pairs.yg)
    b = pairs.vf * uf[:, None] - pairs.vg * ug[:, None]
    df = poly_design(*normalize(pairs.xf, pairs.yf, fw, fh), order)
    dg = poly_design(*normalize(pairs.xg, pairs.yg, fw, fh), order)
    r_idx = np.repeat(np.arange(m), 2 * k)
    c_idx = np.concatenate(
        [
            (pairs.f[:, None] * k + np.arange(k)[None, :]),
            (pairs.g[:, None] * k + np.arange(k)[None, :]),
        ],
        axis=1,
    ).ravel()
    data = np.concatenate([df, -dg], axis=1).ravel()
    a_obs = coo_matrix((data, (r_idx, c_idx)), shape=(m, n * k)).tocsr()

    reg_rows, reg_cols, reg_data = [], [], []
    row = 0
    for f in range(n - 1):
        for t in range(k):
            reg_rows += [row, row]
            reg_cols += [f * k + t, (f + 1) * k + t]
            reg_data += [temporal, -temporal]
            row += 1
    for f in range(n):
        for t in range(1, k):
            reg_rows.append(row)
            reg_cols.append(f * k + t)
            reg_data.append(ridge)
            row += 1
    gauge = row
    for f in range(n):
        reg_rows.append(gauge)
        reg_cols.append(f * k)
        reg_data.append(10.0)
    a_reg = coo_matrix((reg_data, (reg_rows, reg_cols)), shape=(gauge + 1, n * k)).tocsr()
    reg_normal = (a_reg.T @ a_reg).toarray()

    coefficients = np.zeros((n, k, 3))
    residual = np.array(b, copy=True)
    for c in range(3):
        weights = np.ones(m)
        for _ in range(iterations):
            aw = a_obs.multiply(weights[:, None]).tocsr()
            normal = (a_obs.T @ aw).toarray() + reg_normal
            x = np.linalg.solve(normal + 1e-12 * np.eye(n * k), aw.T @ b[:, c])
            res = b[:, c] - a_obs @ x
            weights = _huber_weights(res)
        coefficients[:, :, c] = x.reshape(n, k)
        residual[:, c] = res
    return coefficients, residual


def fit_static_vignetting(
    background: Float32Array,
    use: npt.NDArray[np.bool_],
    camera: CameraModel,
    full: CameraModel,
    *,
    samples: int = 20000,
    iterations: int = 30,
    max_stops: float = 3.0,
) -> Vignetting | None:
    """「天空自平场」：静止背景 = 径向暗角 × 平滑梯度，Huber 稳健拟合。

    逐帧背景的多项式可以描述任何静止的径向落差，成对比较因此分辨不出暗角（光害被扣成了背景，
    星点与银河在画面边缘仍偏暗）。这里假设天光在大尺度上只有线性 + 竖直二次的梯度，
    左右对称的落差归为暗角。

    Args:
        background: ``(h, w)`` 全序列时间中值后的平滑亮度（缩小分辨率，``camera``）。
        use: ``(h, w)`` 参与拟合的天空像素（排除地平线附近的光害带与画面边缘）。
        camera: 缩小分辨率的相机；``full``：全分辨率相机（结果按它的主点与半对角线表示）。

    Returns:
        暗角；拟合不可信（数据太少、落差反向或超过 ``max_stops``）时为 None。
    """
    ys, xs = np.nonzero(use & np.isfinite(background) & (background > 0))
    if len(xs) < 200:
        return None
    pick = np.random.default_rng(0).choice(len(xs), min(samples, len(xs)), replace=False)
    x, y = xs[pick].astype(np.float64), ys[pick].astype(np.float64)
    radius = math.hypot(camera.width, camera.height) / 2
    dx, dy = (x - camera.cx) / radius, (y - camera.cy) / radius
    r2 = dx * dx + dy * dy
    v = background[ys[pick], xs[pick]].astype(np.float64)
    design = np.stack([np.ones_like(dx), dx, dy, dy * dy], axis=1)
    theta = np.zeros(2)
    weights = np.ones(len(v))
    for _ in range(iterations):
        falloff = np.exp(theta[0] * r2 + theta[1] * r2 * r2)
        a = design * falloff[:, None]
        sw = np.sqrt(weights)
        coeffs = np.linalg.lstsq(a * sw[:, None], v * sw, rcond=None)[0]
        predicted = a @ coeffs
        res = v - predicted
        weights = _huber_weights(res)
        jac = np.stack([predicted * r2, predicted * r2 * r2], axis=1)
        sw = np.sqrt(weights)
        step = np.linalg.lstsq(jac * sw[:, None], res * sw, rcond=None)[0]
        theta = theta + step
        if np.max(np.abs(step)) < 1e-6:
            break
    a_coef, b_coef = (float(t) for t in theta)
    # 拟合得到 log V = a·ρ² + b·ρ⁴，四角变暗时为负
    stops = -(a_coef + b_coef) / math.log(2.0)
    if not np.isfinite(stops) or stops < 0.0 or stops > max_stops:
        return None
    # 画面内必须单调变暗（ρ ∈ [0, 1]）
    rho2 = np.linspace(0.0, 1.0, 50)
    log_v = a_coef * rho2 + b_coef * rho2 * rho2
    if np.any(np.diff(log_v) > 1e-6):
        return None
    return Vignetting(a_coef, b_coef, full.cx, full.cy, math.hypot(full.width, full.height) / 2)


@dataclass(frozen=True)
class SkyBackgroundFit:
    coefficients: Float64Array
    """``(N, n_terms, 3)``，全分辨率归一化坐标，作用在暗角校正后的帧上。"""
    vignetting: Vignetting | None
    equations: int
    rms_before: float
    rms_after: float


def fit_sky_background(
    pairs: PairSamples,
    n: int,
    full_size: tuple[int, int],
    vignetting: Vignetting | None,
    *,
    order: int = 2,
) -> SkyBackgroundFit:
    """暗角校正后，由成对重叠求各帧背景。"""
    k = n_terms(order)
    if pairs.size == 0:
        return SkyBackgroundFit(np.zeros((n, k, 3)), vignetting, 0, 0.0, 0.0)
    uf = np.ones(pairs.size) if vignetting is None else vignetting.gain(pairs.xf, pairs.yf)
    ug = np.ones(pairs.size) if vignetting is None else vignetting.gain(pairs.xg, pairs.yg)
    before = pairs.vf * uf[:, None] - pairs.vg * ug[:, None]
    coefficients, residual = solve_backgrounds(pairs, n, full_size, vignetting, order=order)
    return SkyBackgroundFit(
        coefficients,
        vignetting,
        pairs.size,
        float(np.sqrt(np.mean(before * before))),
        float(np.sqrt(np.mean(residual * residual))),
    )


def bandpass(image: Float32Array, inner: float = 1.0, outer: float = 3.0) -> Float32Array:
    """亮度的带通分量（星点）：两边先用同一核模糊，抵消帧与共识天空的星点锐度差异。"""
    lum = image.mean(axis=2) if image.ndim == 3 else image
    lum = np.nan_to_num(lum.astype(np.float32), nan=0.0)
    small = cv2.GaussianBlur(lum, (0, 0), inner)
    return np.asarray(small - cv2.GaussianBlur(lum, (0, 0), outer), dtype=np.float32)


def robust_sigma(values: Float32Array) -> float:
    v = values[np.isfinite(values)]
    if v.size < 16:
        return 0.0
    return 1.4826 * float(np.median(np.abs(v - np.median(v))))


@dataclass(frozen=True)
class Transparency:
    """局部透明度及其标准误（同形状 float32）；没有星点信息处为 1 与 ``inf``。"""

    value: Float32Array
    error: Float32Array


def transparency(
    frame_bp: Float32Array,
    model_bp: Float32Array,
    valid: npt.NDArray[np.bool_],
    *,
    window: float = 16.0,
    clip: float = 8.0,
) -> Transparency:
    """局部透明度：本帧星点带通对共识天空星点带通的加权回归斜率（无云约为 1，云中趋于 0）。

    两边按本帧噪声的 ``clip`` 倍截断，单颗亮星（可能饱和）不主导一整片窗口。标准误按白噪声
    近似并乘以带通引入的相关面积，用于显著性判断。
    """
    sigma = robust_sigma(frame_bp[valid])
    if sigma <= 0:
        ones = np.ones(frame_bp.shape, dtype=np.float32)
        return Transparency(ones, np.full_like(ones, np.inf))
    limit = clip * sigma
    f = np.clip(frame_bp, -limit, limit) * valid
    m = np.clip(model_bp, -limit, limit) * valid
    a = cv2.GaussianBlur(f * m, (0, 0), window)
    p = cv2.GaussianBlur(m * m, (0, 0), window)
    p_half = cv2.GaussianBlur(m * m, (0, 0), window / math.sqrt(2.0))
    correlation = 4.0 * math.pi * 1.5**2  # 带通后噪声的相关面积（像素）
    var_a = sigma * sigma * p_half / (4.0 * math.pi * window * window) * correlation
    informative = p > 1e-20
    tau = np.where(informative, a / np.maximum(p, 1e-20), 1.0)
    err = np.where(informative, np.sqrt(np.maximum(var_a, 0.0)) / np.maximum(p, 1e-20), np.inf)
    return Transparency(
        np.clip(tau, 0.0, 2.0).astype(np.float32), np.asarray(err, dtype=np.float32)
    )


def drop_small(mask: npt.NDArray[np.bool_], min_area: int) -> npt.NDArray[np.bool_]:
    """去掉面积小于 ``min_area`` 像素的连通块。"""
    if min_area <= 1 or not mask.any():
        return mask
    image = mask.astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(image, connectivity=8)
    keep = np.zeros(count, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    out: npt.NDArray[np.bool_] = keep[labels]
    return out


def cloud_candidates(
    residual: Float32Array,
    tau: Float32Array,
    tau_error: Float32Array,
    valid: npt.NDArray[np.bool_],
    *,
    tau_min: float = 0.6,
    tau_z: float = 4.0,
    k_sigma: float = 5.0,
    smooth: float = 3.0,
    min_area: int = 120,
) -> npt.NDArray[np.bool_]:
    """单帧的云候选：透明度显著偏低，或平滑残差相对全帧稳健噪声异常亮 / 暗。

    ``tau`` 与 ``tau_error`` 已相对同一相机位置的时间中值归一化；``residual`` 已扣除静止部分。
    """
    lum = residual.mean(axis=2) if residual.ndim == 3 else residual
    lum = np.where(valid, np.nan_to_num(lum, nan=0.0), 0.0).astype(np.float32)
    weight = cv2.GaussianBlur(valid.astype(np.float32), (0, 0), smooth)
    smoothed = cv2.GaussianBlur(lum, (0, 0), smooth) / np.maximum(weight, 1e-6)
    inside = valid & (weight > 0.5)
    if inside.sum() < 16:
        return np.zeros_like(valid)
    med = float(np.median(smoothed[inside]))
    sigma = 1.4826 * float(np.median(np.abs(smoothed[inside] - med))) + 1e-9
    dim = (tau < tau_min) & ((1.0 - tau) > tau_z * tau_error)
    odd = np.abs(smoothed - med) > k_sigma * sigma
    return drop_small((dim | odd) & inside, min_area)


def persistent(
    previous: npt.NDArray[np.bool_] | None,
    current: npt.NDArray[np.bool_],
    following: npt.NDArray[np.bool_] | None,
    *,
    reach: int = 4,
) -> npt.NDArray[np.bool_]:
    """只保留相邻帧（相机坐标，允许移动 ``reach`` 像素）中也出现的候选：云不会只存在一帧。"""
    near = np.zeros_like(current)
    kernel = np.ones((2 * reach + 1, 2 * reach + 1), np.uint8)
    for other in (previous, following):
        if other is not None and other.any():
            near |= cv2.dilate(other.astype(np.uint8), kernel).astype(bool)
    out: npt.NDArray[np.bool_] = current & near
    return out


def grow(mask: npt.NDArray[np.bool_], radius: int) -> npt.NDArray[np.bool_]:
    if radius <= 0 or not mask.any():
        return mask
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    out: npt.NDArray[np.bool_] = cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)
    return out


def warp_to_view(
    image: Float32Array, camera: CameraModel, rotation: Float64Array, view: ViewGeometry
) -> Float32Array:
    """帧（相机坐标 ``(h, w, C)``，可含 NaN）重采样到天球视角 ``view``（锚点坐标）；源外为 NaN。

    ``rotation`` 为该帧到锚点的旋转 ``R_f``（``s = R_f · v``），``camera`` 与 ``image`` 同分辨率。
    """
    transform = SkyViewTransform(view, RotationTransform(camera, rotation))
    mx, my = InverseMap(transform, view.width, view.height, step=8).rows(0, view.height)
    return _remap_nan(image, mx, my)


def warp_to_frame(
    image: Float32Array, camera: CameraModel, rotation: Float64Array, view: ViewGeometry
) -> Float32Array:
    """天球视角图 ``(H, W, C)`` 在该帧中的样子（相机坐标 ``camera`` 分辨率）；视角外为 NaN。"""
    ys, xs = np.mgrid[0 : camera.height, 0 : camera.width].astype(np.float64)
    rays = camera.pixel_to_ray(xs.ravel(), ys.ravel())
    qx, qy = view.ray_to_pixel(rays @ np.asarray(rotation, dtype=np.float64).T)
    shape = (camera.height, camera.width)
    return _remap_nan(
        image, qx.reshape(shape).astype(np.float32), qy.reshape(shape).astype(np.float32)
    )


def _remap_nan(
    image: Float32Array, mx: npt.NDArray[np.float32], my: npt.NDArray[np.float32]
) -> Float32Array:
    out = cv2.remap(
        np.ascontiguousarray(image, dtype=np.float32),
        np.nan_to_num(mx, nan=-1e6).astype(np.float32),
        np.nan_to_num(my, nan=-1e6).astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(np.nan, np.nan, np.nan, np.nan),
    )
    return np.asarray(out, dtype=np.float32)


def fill_missing(
    field: Float32Array,
    valid: npt.NDArray[np.bool_],
    sigmas: Sequence[float] = (2.0, 6.0, 18.0, 54.0),
) -> Float32Array:
    """用逐级加宽的归一化高斯卷积把 ``valid`` 之外的位置补成附近有效值的加权平均。

    ``field``：``(h, w)`` 或 ``(h, w, C)``；仍无法补到的位置为 0。有效位置的值不变。
    """
    data = np.where(_expand(valid, field), np.nan_to_num(field), 0.0).astype(np.float32)
    weight = valid.astype(np.float32)
    out = data.copy()
    done = valid.copy()
    for sigma in sigmas:
        if done.all():
            break
        w = cv2.GaussianBlur(weight, (0, 0), sigma)
        v = cv2.GaussianBlur(data, (0, 0), sigma)
        if v.ndim == 2 and data.ndim == 3:  # 单通道时 OpenCV 会去掉通道维
            v = v[..., None]
        ok = (w > 1e-3) & ~done
        filled = v / np.maximum(_expand(w, v), 1e-6)
        out[ok] = filled[ok]
        done |= ok
    return out


def _expand(
    mask: npt.NDArray[np.generic], like: npt.NDArray[np.generic]
) -> npt.NDArray[np.generic]:
    return mask[..., None] if like.ndim == 3 and mask.ndim == 2 else mask


def static_residual(
    load: Callable[[int], Float32Array],
    rotations: Sequence[Float64Array],
    camera: CameraModel,
    view: ViewGeometry,
    *,
    frames: int = 48,
    iterations: int = 8,
    clip: float = 5.0,
    grid: int = 6,
    damping: float = 0.05,
    smooth: float = 1.0,
    min_rotation_deg: float = 1.0,
    check: Callable[[], None] | None = None,
) -> Float32Array:
    """相机坐标中的静止残差 ``S``：扣除逐帧背景后仍固定在相机里的光。

    逐帧背景是低阶多项式，描述不了地平线上方迅速变亮的光害、镜头角落的色偏等；这些成分固定在
    相机坐标里，按星空对齐堆栈时会被转动「抹开」（地平线上方出现随地景轮廓的亮带）。模型：

        ``I_f(p) = C(R_f · p) + S(p)``，``C`` 为天球上的共识天空。

    各帧先用 5×5 中值去掉星点。消去 ``C`` 后 ``S`` 满足线性方程 ``(1 − P) S = b``
    （``P``：相机坐标 → 天球平均 → 回到各帧再平均）。地平线附近的天区只在靠近地平线时被拍到，
    交替估计收敛很慢；这里在网格上以覆盖次数为权重、加阻尼用共轭梯度求解两轮：第一轮后按残差
    剔除偏亮的离群像素（流星、飞机、卫星），第二轮重新求解。
    只随赤纬（到转轴的角距）变化的分量两边都一样（零空间），从结果中投影掉、留在 ``C`` 中：
    相机画面以内加回后抵消，画面以外的全景也不会因此出现台阶。星空转动不足 ``min_rotation_deg``
    时分辨不出（也不会被抹开），返回 0。

    Args:
        load: ``i → (h, w, 3) float32`` 已乘暗角增益、扣除逐帧背景的帧（相机坐标，模型分辨率），
            地景、云等不可用处为 NaN。
        rotations: 各帧到锚点帧的旋转 ``R_f``。
        camera: 与 ``load`` 同分辨率的相机模型。
        view: 共识天空所用的天球视角（锚点坐标，与 ``camera`` 同量级分辨率）。
        frames: 参与估计的帧数（全序列均匀取）。
        iterations: 每轮共轭梯度步数。
        clip: 离群像素阈值（稳健标准差的倍数）；0 表示不剔除（只求解一轮）。
        grid: ``S`` 的网格间距（模型像素），在网格上求解、双线性插值到像素（静止光是平滑的）。
        damping: Tikhonov 阻尼 ``λ‖S‖²``：星空转动很小（天极附近、帧数少、时间短）的方向数据
            分辨不了，向「没有静止光」收缩，不把天空结构当成静止光。
        smooth: 结果的高斯平滑 σ（模型像素）。
        min_rotation_deg: 首尾帧之间星空转动的下限（度）。

    Returns:
        ``(h, w, 3)`` float32；没有任何帧可用处由附近有效值补齐（地景内也有定义，乘蒙版后使用）。
    """
    n = len(rotations)
    h, w = camera.height, camera.width
    axis = _rotation_axis(rotations, min_span=math.radians(min_rotation_deg))
    if n < 3 or axis is None:
        return np.zeros((h, w, 3), dtype=np.float32)
    picks = np.unique(np.linspace(0, n - 1, min(n, frames)).round().astype(int))
    rots = [np.asarray(rotations[int(i)], dtype=np.float64) for i in picks]
    data: list[Float32Array] = []
    for i in picks:
        if check is not None:
            check()
        data.append(_without_stars(np.asarray(load(int(i)), dtype=np.float32)))
    solver = _StaticSolver(data, rots, camera, view, grid, damping, check)
    x = solver.solve(iterations)
    if clip > 0 and x is not None:
        # 第二轮从 0 开始：沿星点运动方向的离群（如顺着周日运动的流星）接近零空间，
        # 若从第一轮的解出发就再也去不掉
        solver = _StaticSolver(solver.reject(x, clip), rots, camera, view, grid, damping, check)
        x = solver.solve(iterations)
    if x is None:
        return np.zeros((h, w, 3), dtype=np.float32)
    x = _remove_declination_part(x, solver.use, solver.weight[..., 0], camera, axis)
    static = fill_missing(np.where(solver.use[..., None], x, np.nan).astype(np.float32), solver.use)
    if smooth > 0:
        static = np.asarray(cv2.GaussianBlur(static, (0, 0), smooth), dtype=np.float32)
    return static


def _without_stars(frame: Float32Array) -> Float32Array:
    """5×5 中值压掉星点（NaN 处先按附近值补齐再滤波，滤波后恢复 NaN）。

    单帧星点比共识天空锐利（共识是多帧插值后的平均），残差在星点处总是同号，相机坐标平均后
    沿星点轨迹留下弧线；静止光是平滑的，去掉星点不影响估计。
    """
    valid = np.isfinite(frame).all(axis=2)
    if not valid.any():
        return frame
    filled = frame if valid.all() else fill_missing(frame, valid)
    out = smooth_median(filled)
    out[~valid] = np.nan
    return out


def _rotation_axis(rotations: Sequence[Float64Array], *, min_span: float) -> Float64Array | None:
    """星空转轴在相机坐标中的方向（由首尾帧的相对旋转求得）；转角小于 ``min_span`` 时为 None。"""
    if len(rotations) < 2:
        return None
    first = np.asarray(rotations[0], dtype=np.float64)
    relative = np.asarray(rotations[-1], dtype=np.float64) @ first.T
    angle = math.acos(float(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0)))
    if angle < min_span:
        return None
    axis = np.array(
        [
            relative[2, 1] - relative[1, 2],
            relative[0, 2] - relative[2, 0],
            relative[1, 0] - relative[0, 1],
        ]
    )
    norm = float(np.linalg.norm(axis))
    if norm <= 0:
        return None
    # 锚点坐标中的转轴 p 不随各帧的旋转而动：相机坐标中为 R_0ᵀ p
    out: Float64Array = first.T @ (axis / norm)
    return out


def _remove_declination_part(
    field: Float32Array,
    use: npt.NDArray[np.bool_],
    weight: Float32Array,
    camera: CameraModel,
    axis: Float64Array,
) -> Float32Array:
    """去掉 ``field`` 中只随到转轴角距变化的分量（按 ``weight`` 加权的同角距平均）。"""
    h, w = camera.height, camera.width
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    rays = camera.pixel_to_ray(xs.ravel(), ys.ravel())
    dec = np.arccos(np.clip(rays @ axis, -1.0, 1.0)).reshape(h, w)
    step = 1.0 / max(camera.focal_px, 1.0)
    bins = np.floor((dec - float(dec.min())) / step).astype(np.intp)
    k = int(bins.max()) + 1
    wt = np.where(use, weight, 0.0).ravel()
    total = np.bincount(bins.ravel(), weights=wt, minlength=k)
    out = field.copy()
    for c in range(field.shape[2]):
        sums = np.bincount(bins.ravel(), weights=wt * field[..., c].ravel(), minlength=k)
        means = np.where(total > 0, sums / np.maximum(total, 1e-12), 0.0)
        out[..., c] = field[..., c] - means[bins].astype(np.float32)
    return out


def _bilinear_matrix(height: int, width: int, step: int) -> tuple[csr_matrix, int, int]:
    """网格 ``(gh, gw)`` → 像素 ``(height, width)`` 的双线性插值矩阵（像素中心对齐、边缘延伸）。"""
    gw = max(2, round(width / step))
    gh = max(2, round(height / step))
    u = np.clip((np.arange(width) + 0.5) * gw / width - 0.5, 0, gw - 1)
    v = np.clip((np.arange(height) + 0.5) * gh / height - 0.5, 0, gh - 1)
    i0 = np.minimum(np.floor(u).astype(np.intp), gw - 2)
    j0 = np.minimum(np.floor(v).astype(np.intp), gh - 2)
    fx, fy = u - i0, v - j0
    jj, ii = np.meshgrid(j0, i0, indexing="ij")
    wy, wx = np.meshgrid(fy, fx, indexing="ij")
    rows = np.repeat(np.arange(height * width), 4)
    cols = np.stack(
        [jj * gw + ii, jj * gw + ii + 1, (jj + 1) * gw + ii, (jj + 1) * gw + ii + 1], axis=-1
    ).ravel()
    vals = np.stack([(1 - wy) * (1 - wx), (1 - wy) * wx, wy * (1 - wx), wy * wx], axis=-1).ravel()
    matrix = csr_matrix((vals, (rows, cols)), shape=(height * width, gh * gw))
    return matrix, gh, gw


class _StaticSolver:
    """网格上的 ``(1 − P) U s = b``：覆盖加权的法方程用共轭梯度求解（见 :func:`static_residual`）。

    ``U`` 为网格到像素的双线性插值；``W(1 − P)`` 对称半正定（``W`` = 覆盖次数），
    故 ``Uᵀ W (1 − P) U`` 也是，可直接用共轭梯度。
    """

    def __init__(
        self,
        data: list[Float32Array],
        rots: Sequence[Float64Array],
        camera: CameraModel,
        view: ViewGeometry,
        grid: int,
        damping: float,
        check: Callable[[], None] | None,
    ) -> None:
        self.rots, self.camera, self.view, self.check = rots, camera, view, check
        self.damping = damping
        self.up, self.gh, self.gw = _bilinear_matrix(camera.height, camera.width, max(1, grid))
        self.masks = [np.isfinite(d).all(axis=2) for d in data]
        # 只用能在共识天空里找到对应的像素（画面最边缘一圈插值后没有共识值）
        consensus = self.view_mean(data)
        for k, rot in enumerate(rots):
            self._tick()
            seen = np.isfinite(warp_to_frame(consensus, camera, rot, view)).all(axis=2)
            self.masks[k] &= seen
        self.data = [
            np.where(m[..., None], d, np.nan).astype(np.float32)
            for d, m in zip(data, self.masks, strict=True)
        ]
        data = self.data
        count = np.sum(self.masks, axis=0).astype(np.float32)
        self.use = count >= 2
        self.weight = (count * self.use)[..., None]
        total = np.zeros_like(data[0])
        for d, m in zip(data, self.masks, strict=True):
            total[m] += d[m]
        self.mean = (total / np.maximum(count, 1.0)[..., None] * self.use[..., None]).astype(
            np.float32
        )

    def _tick(self) -> None:
        if self.check is not None:
            self.check()

    def view_mean(self, fields: Sequence[Float32Array]) -> Float32Array:
        """各帧（相机坐标）在天球视角中的平均；无覆盖处 NaN。"""
        view = self.view
        total = np.zeros((view.height, view.width, 3), dtype=np.float32)
        seen = np.zeros((view.height, view.width), dtype=np.float32)
        for field, rot in zip(fields, self.rots, strict=True):
            self._tick()
            warped = warp_to_view(field, self.camera, rot, view)
            ok = np.isfinite(warped).all(axis=2)
            total[ok] += warped[ok]
            seen += ok
        out: Float32Array = np.full_like(total, np.nan)
        has = seen > 0
        out[has] = total[has] / seen[has][:, None]
        return out

    def camera_mean(self, consensus: Float32Array) -> Float32Array:
        """天球图在各帧（按可用像素）看到的样子的平均，相机坐标；不可用处 0。"""
        h, w = self.camera.height, self.camera.width
        total = np.zeros((h, w, 3), dtype=np.float32)
        seen = np.zeros((h, w), dtype=np.float32)
        for mask, rot in zip(self.masks, self.rots, strict=True):
            self._tick()
            warped = warp_to_frame(consensus, self.camera, rot, self.view)
            ok = mask & np.isfinite(warped).all(axis=2)
            total[ok] += warped[ok]
            seen += ok
        keep = (seen > 0) & self.use
        out: Float32Array = np.zeros_like(total)
        out[keep] = total[keep] / seen[keep][:, None]
        return out

    def apply(self, field: Float32Array) -> Float32Array:
        """``(1 − P) field``。"""
        spread = [np.where(m[..., None], field, np.nan).astype(np.float32) for m in self.masks]
        out: Float32Array = (field - self.camera_mean(self.view_mean(spread))) * self.use[..., None]
        return out

    def _upsample(self, coarse: npt.NDArray[np.float64]) -> Float32Array:
        h, w = self.camera.height, self.camera.width
        out: Float32Array = np.asarray(self.up @ coarse, dtype=np.float32).reshape(h, w, 3)
        return out

    def _project(self, field: Float32Array) -> npt.NDArray[np.float64]:
        """``Uᵀ W field``。"""
        weighted = (self.weight * field).reshape(-1, 3).astype(np.float64)
        out: npt.NDArray[np.float64] = np.asarray(self.up.T @ weighted)
        return out

    def solve(self, iterations: int) -> Float32Array | None:
        if not self.use.any():
            return None
        b = (self.mean - self.camera_mean(self.view_mean(self.data))) * self.use[..., None]
        rhs = self._project(b)
        x = np.zeros_like(rhs)
        r = rhs.copy()
        d = r.copy()
        rr = float(np.sum(r * r))
        tol = 1e-10 * max(rr, 1e-30)
        for _ in range(max(1, iterations)):
            if rr <= tol:
                break
            up = self._upsample(d)
            ad = self._project(self.apply(up) + self.damping * up * self.use[..., None])
            denom = float(np.sum(d * ad))
            if denom <= 0:
                break
            alpha = rr / denom
            x += alpha * d
            r -= alpha * ad
            rr_next = float(np.sum(r * r))
            d = r + (rr_next / rr) * d
            rr = rr_next
        return self._upsample(x) * self.use[..., None]

    def reject(self, static: Float32Array, clip: float) -> list[Float32Array]:
        """按当前解的残差剔除偏亮的离群像素（置 NaN）：``I − S − C > clip · σ``。"""
        consensus = self.view_mean([d - static for d in self.data])
        residuals = []
        for d, rot in zip(self.data, self.rots, strict=True):
            self._tick()
            residuals.append(d - static - warp_to_frame(consensus, self.camera, rot, self.view))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            sample = np.stack([np.abs(r[::4, ::4]) for r in residuals])
            sigma = 1.4826 * np.nanmedian(sample, axis=(0, 1, 2))
            # 下限：天空亮度的 2%（几乎无噪声时不把插值误差当离群）
            level = np.nanmedian(np.stack([np.abs(d[::4, ::4]) for d in self.data]), axis=(0, 1, 2))
            sigma = np.maximum(sigma, 0.02 * np.nan_to_num(level))
        if not np.all(np.isfinite(sigma)) or float(np.max(sigma)) <= 0:
            return self.data
        kernel = np.ones((3, 3), dtype=np.uint8)
        out = []
        for frame, res in zip(self.data, residuals, strict=True):
            with np.errstate(invalid="ignore"):
                bad = (res > clip * sigma).any(axis=2)
            # 只剔除偏亮且成片的（流星、飞机、卫星）：第一轮的解若吸收了离群，其余各帧在同一处
            # 会偏暗，不能当作离群；星点插值误差是零散的 1–4 个像素
            bad = drop_small(bad, 8)
            bad = cv2.dilate(bad.astype(np.uint8), kernel).astype(bool)
            out.append(np.where(bad[..., None], np.nan, frame).astype(np.float32))
        return out


def edge_weight(
    x: npt.ArrayLike, y: npt.ArrayLike, width: int, height: int, margin: float
) -> Float32Array:
    """到画面边缘的平滑渐隐权重：边缘处 0，向内 ``margin`` 像素处到 1（smoothstep）；画面外 0。"""
    xs = np.asarray(x, dtype=np.float64)
    ys = np.asarray(y, dtype=np.float64)
    d = np.minimum.reduce([xs + 0.5, width - 0.5 - xs, ys + 0.5, height - 0.5 - ys])
    t = np.clip(np.nan_to_num(d, nan=-1.0) / max(margin, 1e-9), 0.0, 1.0)
    out: Float32Array = (t * t * (3.0 - 2.0 * t)).astype(np.float32)
    return out
