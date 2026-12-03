"""基于MuJoCo Menagerie UR5e的缺陷复检仿真后端。"""

from __future__ import annotations

import logging
import shutil
import tempfile
from pathlib import Path
from typing import Sequence

import mujoco
import numpy as np
from PIL import Image, ImageDraw


logger = logging.getLogger(__name__)

JOINT_NAMES = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)
MODEL_RELATIVE_PATH = (
    Path("assets") / "robot" / "ur5e" / "inspection_scene.xml"
)


def _point3(name: str, value: Sequence[float]) -> np.ndarray:
    point = np.asarray(value, dtype=float)
    if point.shape != (3,) or not np.all(np.isfinite(point)):
        raise ValueError(f"{name} 必须包含三个有效坐标")
    return point


def _resolve_model_path(model_path: str | Path | None) -> Path:
    path = (
        Path(model_path)
        if model_path is not None
        else Path(__file__).resolve().parent / MODEL_RELATIVE_PATH
    )
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"找不到MuJoCo机械臂模型：{path}")

    # MuJoCo在部分Windows环境中不能直接解析含中文的XML路径。
    # 只在这种情况下复制到系统英文临时目录，原项目文件不变。
    try:
        str(path).encode("ascii")
        return path
    except UnicodeEncodeError:
        cache_dir = Path(tempfile.gettempdir()) / "industrial_robot_agent_ur5e"
        cached_model = cache_dir / path.name
        cache_is_current = (
            cached_model.is_file()
            and cached_model.stat().st_size == path.stat().st_size
            and cached_model.stat().st_mtime_ns == path.stat().st_mtime_ns
        )
        if not cache_is_current:
            try:
                shutil.copytree(path.parent, cache_dir, dirs_exist_ok=True)
            except OSError as exc:
                raise RuntimeError(f"MuJoCo英文路径缓存创建失败：{exc}") from exc
        logger.info("MuJoCo模型使用英文临时缓存：%s", cached_model)
        return cached_model


def _joint_indices(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    joint_ids: list[int] = []
    qpos_indices: list[int] = []
    dof_indices: list[int] = []
    for name in JOINT_NAMES:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint_id < 0:
            raise RuntimeError(f"开源UR5e核心缺少关节：{name}")
        joint_ids.append(joint_id)
        qpos_indices.append(int(model.jnt_qposadr[joint_id]))
        dof_indices.append(int(model.jnt_dofadr[joint_id]))
    return (
        np.asarray(joint_ids, dtype=int),
        np.asarray(qpos_indices, dtype=int),
        np.asarray(dof_indices, dtype=int),
    )


def _clip_joints(
    model: mujoco.MjModel,
    joint_ids: np.ndarray,
    values: np.ndarray,
) -> np.ndarray:
    clipped = values.copy()
    for index, joint_id in enumerate(joint_ids):
        if model.jnt_limited[joint_id]:
            lower, upper = model.jnt_range[joint_id]
        else:
            lower, upper = -2.0 * np.pi, 2.0 * np.pi
        clipped[index] = np.clip(clipped[index], lower, upper)
    return clipped


def solve_position_ik(
    model: mujoco.MjModel,
    target_position: Sequence[float],
    initial_angles: Sequence[float] | None = None,
    tolerance_m: float = 0.0002,
    max_iterations: int = 450,
    damping: float = 0.035,
) -> dict[str, object]:
    """使用MuJoCo末端解析雅可比求解仅位置约束的逆运动学。"""

    target = _point3("target_position", target_position)
    if tolerance_m <= 0 or max_iterations <= 0 or damping <= 0:
        raise ValueError("IK迭代参数必须大于0")

    joint_ids, qpos_indices, dof_indices = _joint_indices(model)
    site_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_SITE,
        "attachment_site",
    )
    if site_id < 0:
        raise RuntimeError("开源UR5e核心缺少末端attachment_site")

    home_data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, home_data, 0)
    home = home_data.qpos[qpos_indices].copy()
    fallback_seeds = [
        home,
        np.array([0.0, -1.35, 1.65, -1.65, -1.57, 0.0]),
        np.array([1.57, -1.35, 1.65, -1.65, -1.57, 0.0]),
        np.array([-1.57, -1.05, 1.35, -1.75, -1.57, 0.0]),
    ]
    if initial_angles is None:
        seeds = fallback_seeds
    else:
        warm_start = np.asarray(initial_angles, dtype=float)
        if warm_start.shape != (6,) or not np.all(np.isfinite(warm_start)):
            raise ValueError("initial_angles必须包含六个有效关节角")
        seeds = [warm_start, *fallback_seeds]

    best: dict[str, object] | None = None
    for seed in seeds:
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, 0)
        data.qpos[qpos_indices] = _clip_joints(model, joint_ids, seed)

        for iteration in range(1, max_iterations + 1):
            mujoco.mj_forward(model, data)
            current = data.site_xpos[site_id].copy()
            error = target - current
            error_norm = float(np.linalg.norm(error))
            if error_norm <= tolerance_m:
                return {
                    "success": True,
                    "joint_angles_rad": data.qpos[qpos_indices].copy(),
                    "joint_angles_deg": np.rad2deg(data.qpos[qpos_indices]),
                    "end_position": current,
                    "position_error_m": error_norm,
                    "iterations": iteration,
                }

            jacobian_position = np.zeros((3, model.nv), dtype=float)
            jacobian_rotation = np.zeros((3, model.nv), dtype=float)
            mujoco.mj_jacSite(
                model,
                data,
                jacobian_position,
                jacobian_rotation,
                site_id,
            )
            jacobian = jacobian_position[:, dof_indices]
            regularized = jacobian @ jacobian.T + (damping**2) * np.eye(3)
            delta = jacobian.T @ np.linalg.solve(regularized, error)
            delta_norm = float(np.linalg.norm(delta))
            if delta_norm > 0.16:
                delta *= 0.16 / delta_norm
            next_angles = data.qpos[qpos_indices] + delta
            data.qpos[qpos_indices] = _clip_joints(model, joint_ids, next_angles)

        mujoco.mj_forward(model, data)
        current = data.site_xpos[site_id].copy()
        error_norm = float(np.linalg.norm(target - current))
        candidate = {
            "success": False,
            "joint_angles_rad": data.qpos[qpos_indices].copy(),
            "joint_angles_deg": np.rad2deg(data.qpos[qpos_indices]),
            "end_position": current,
            "position_error_m": error_norm,
            "iterations": max_iterations,
        }
        if best is None or error_norm < float(best["position_error_m"]):
            best = candidate

    if best is None:
        raise RuntimeError("IK没有生成候选解")
    return best


def _rotation_error_vector(target: np.ndarray, current: np.ndarray) -> np.ndarray:
    return 0.5 * sum(
        np.cross(current[:, axis], target[:, axis])
        for axis in range(3)
    )


def solve_pose_ik(
    model: mujoco.MjModel,
    target_position: Sequence[float],
    target_rotation: np.ndarray,
    initial_angles: Sequence[float],
    position_tolerance_m: float = 0.0002,
    orientation_tolerance_rad: float = 0.008,
    max_iterations: int = 300,
    damping: float = 0.025,
    orientation_weight: float = 0.20,
) -> dict[str, object]:
    """使用六维雅可比同时跟踪位置和固定传感器姿态。"""

    target = _point3("target_position", target_position)
    rotation = np.asarray(target_rotation, dtype=float)
    angles = np.asarray(initial_angles, dtype=float)
    if rotation.shape != (3, 3) or not np.all(np.isfinite(rotation)):
        raise ValueError("target_rotation必须是有效的3x3旋转矩阵")
    if angles.shape != (6,) or not np.all(np.isfinite(angles)):
        raise ValueError("initial_angles必须包含六个有效关节角")

    joint_ids, qpos_indices, dof_indices = _joint_indices(model)
    site_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_SITE,
        "attachment_site",
    )
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    data.qpos[qpos_indices] = _clip_joints(model, joint_ids, angles)

    for iteration in range(1, max_iterations + 1):
        mujoco.mj_forward(model, data)
        current_position = data.site_xpos[site_id].copy()
        current_rotation = data.site_xmat[site_id].reshape(3, 3).copy()
        position_error = target - current_position
        rotation_error = _rotation_error_vector(rotation, current_rotation)
        position_norm = float(np.linalg.norm(position_error))
        rotation_norm = float(np.linalg.norm(rotation_error))
        if (
            position_norm <= position_tolerance_m
            and rotation_norm <= orientation_tolerance_rad
        ):
            return {
                "success": True,
                "joint_angles_rad": data.qpos[qpos_indices].copy(),
                "joint_angles_deg": np.rad2deg(data.qpos[qpos_indices]),
                "end_position": current_position,
                "position_error_m": position_norm,
                "orientation_error_rad": rotation_norm,
                "iterations": iteration,
            }

        jacobian_position = np.zeros((3, model.nv), dtype=float)
        jacobian_rotation = np.zeros((3, model.nv), dtype=float)
        mujoco.mj_jacSite(
            model,
            data,
            jacobian_position,
            jacobian_rotation,
            site_id,
        )
        jacobian = np.vstack(
            (
                jacobian_position[:, dof_indices],
                orientation_weight * jacobian_rotation[:, dof_indices],
            )
        )
        error = np.r_[position_error, orientation_weight * rotation_error]
        regularized = jacobian @ jacobian.T + (damping**2) * np.eye(6)
        delta = jacobian.T @ np.linalg.solve(regularized, error)
        delta_norm = float(np.linalg.norm(delta))
        if delta_norm > 0.12:
            delta *= 0.12 / delta_norm
        data.qpos[qpos_indices] = _clip_joints(
            model,
            joint_ids,
            data.qpos[qpos_indices] + delta,
        )

    mujoco.mj_forward(model, data)
    current_position = data.site_xpos[site_id].copy()
    current_rotation = data.site_xmat[site_id].reshape(3, 3).copy()
    return {
        "success": False,
        "joint_angles_rad": data.qpos[qpos_indices].copy(),
        "joint_angles_deg": np.rad2deg(data.qpos[qpos_indices]),
        "end_position": current_position,
        "position_error_m": float(np.linalg.norm(target - current_position)),
        "orientation_error_rad": float(
            np.linalg.norm(_rotation_error_vector(rotation, current_rotation))
        ),
        "iterations": max_iterations,
    }


def _set_mocap_position(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    body_name: str,
    position: np.ndarray,
) -> None:
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0:
        return
    mocap_id = int(model.body_mocapid[body_id])
    if mocap_id >= 0:
        data.mocap_pos[mocap_id] = position


def render_pose(
    model: mujoco.MjModel,
    joint_angles_rad: Sequence[float],
    surface_target: Sequence[float],
    inspection_target: Sequence[float],
    output_path: str | Path,
) -> Path:
    """渲染逆解姿态、工件和复检目标。"""

    surface = _point3("surface_target", surface_target)
    inspection = _point3("inspection_target", inspection_target)
    _, qpos_indices, _ = _joint_indices(model)
    joint_angles = np.asarray(joint_angles_rad, dtype=float)
    if joint_angles.shape != (6,) or not np.all(np.isfinite(joint_angles)):
        raise ValueError("joint_angles_rad 必须包含六个有效关节角")

    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    data.qpos[qpos_indices] = joint_angles
    _set_mocap_position(model, data, "workpiece_frame", surface)
    _set_mocap_position(model, data, "inspection_target", inspection)
    mujoco.mj_forward(model, data)

    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = (0.08, 0.15, 0.30)
    camera.distance = 1.55
    camera.azimuth = 135
    camera.elevation = -20

    options = mujoco.MjvOption()
    options.geomgroup[3] = 0

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with mujoco.Renderer(model, height=760, width=1100) as renderer:
        renderer.update_scene(data, camera=camera, scene_option=options)
        pixels = renderer.render()
    Image.fromarray(pixels).save(output)
    return output


def _site_state(
    model: mujoco.MjModel,
    joint_angles_rad: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回末端站点的位置、旋转矩阵和平移雅可比。"""

    _, qpos_indices, dof_indices = _joint_indices(model)
    site_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_SITE,
        "attachment_site",
    )
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    data.qpos[qpos_indices] = joint_angles_rad
    mujoco.mj_forward(model, data)
    jacobian_position = np.zeros((3, model.nv), dtype=float)
    jacobian_rotation = np.zeros((3, model.nv), dtype=float)
    mujoco.mj_jacSite(
        model,
        data,
        jacobian_position,
        jacobian_rotation,
        site_id,
    )
    return (
        data.site_xpos[site_id].copy(),
        data.site_xmat[site_id].reshape(3, 3).copy(),
        jacobian_position[:, dof_indices].copy(),
    )


def _orientation_distance_deg(reference: np.ndarray, current: np.ndarray) -> float:
    relative = reference.T @ current
    cosine = float(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0))
    return float(np.rad2deg(np.arccos(cosine)))


def _trajectory_timing(
    cartesian_path: np.ndarray,
    joint_path: np.ndarray,
    scan_speed_m_s: float,
    max_joint_speed_rad_s: float,
) -> tuple[np.ndarray, float]:
    if scan_speed_m_s <= 0 or max_joint_speed_rad_s <= 0:
        raise ValueError("扫描速度和关节速度限制必须大于0")
    cartesian_lengths = np.linalg.norm(np.diff(cartesian_path, axis=0), axis=1)
    joint_steps = np.abs(np.diff(joint_path, axis=0))
    durations = []
    for distance, joint_step in zip(cartesian_lengths, joint_steps):
        cartesian_time = float(distance / scan_speed_m_s)
    # 三次平滑步进函数的最大斜率为1.5。
        joint_time = float(1.5 * np.max(joint_step) / max_joint_speed_rad_s)
        durations.append(max(cartesian_time, joint_time, 0.15))
    duration_array = np.asarray(durations, dtype=float)
    peak_speeds = 1.5 * joint_steps / duration_array[:, None]
    return duration_array, float(np.max(peak_speeds))


def _render_scan_animation(
    model: mujoco.MjModel,
    joint_path: np.ndarray,
    surface_path: np.ndarray,
    inspection_path: np.ndarray,
    segment_durations: np.ndarray,
    output_path: str | Path,
    fps: int = 8,
) -> Path:
    if fps <= 0:
        raise ValueError("fps必须大于0")
    _, qpos_indices, _ = _joint_indices(model)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    surface_center = surface_path.mean(axis=0)
    _set_mocap_position(model, data, "workpiece_frame", surface_center)

    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = (0.14, 0.02, 0.34)
    camera.distance = 1.45
    camera.azimuth = 45
    camera.elevation = -16
    options = mujoco.MjvOption()
    options.geomgroup[3] = 0

    frames: list[Image.Image] = []
    with mujoco.Renderer(model, height=540, width=780) as renderer:
        data.qpos[qpos_indices] = joint_path[0]
        _set_mocap_position(model, data, "inspection_target", inspection_path[0])
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=camera, scene_option=options)
        first_frame = Image.fromarray(renderer.render())
        first_draw = ImageDraw.Draw(first_frame)
        first_draw.rectangle((14, 14, 210, 45), fill=(10, 12, 16))
        first_draw.text((24, 23), f"SCAN 1/{len(joint_path)}", fill=(255, 225, 60))
        frames.append(first_frame)

        for segment_index, duration in enumerate(segment_durations):
            frame_count = max(2, min(10, int(np.ceil(duration * fps))))
            for frame_index in range(1, frame_count + 1):
                alpha = frame_index / frame_count
                smooth = alpha * alpha * (3.0 - 2.0 * alpha)
                data.qpos[qpos_indices] = (
                    joint_path[segment_index] * (1.0 - smooth)
                    + joint_path[segment_index + 1] * smooth
                )
                current_target = (
                    inspection_path[segment_index] * (1.0 - smooth)
                    + inspection_path[segment_index + 1] * smooth
                )
                _set_mocap_position(model, data, "inspection_target", current_target)
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=camera, scene_option=options)
                frame = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(frame)
                draw.rectangle((14, 14, 210, 45), fill=(10, 12, 16))
                draw.text(
                    (24, 23),
                    f"SCAN {segment_index + 2}/{len(joint_path)}",
                    fill=(255, 225, 60),
                )
                frames.append(frame)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame_duration_ms = max(20, int(round(1000 / fps)))
    frames[0].save(
        output,
        save_all=True,
        append_images=frames[1:],
        duration=frame_duration_ms,
        loop=0,
        optimize=False,
    )
    return output


def execute_scan_path(
    inspection_path: Sequence[Sequence[float]],
    surface_path: Sequence[Sequence[float]],
    output_path: str | Path = "outputs/ur5e_scan_latest.gif",
    scan_speed_m_s: float = 0.03,
    max_joint_speed_rad_s: float = 1.2,
    model_path: str | Path | None = None,
) -> dict[str, object]:
    """用热启动逆解求解并渲染连续笛卡尔扫描。"""

    try:
        targets = np.asarray(inspection_path, dtype=float)
        surfaces = np.asarray(surface_path, dtype=float)
        if targets.ndim != 2 or targets.shape[1] != 3 or len(targets) < 2:
            raise ValueError("inspection_path至少需要两个三维扫描点")
        if surfaces.shape != targets.shape:
            raise ValueError("surface_path必须与inspection_path形状一致")
        if not np.all(np.isfinite(targets)) or not np.all(np.isfinite(surfaces)):
            raise ValueError("扫描路径包含NaN或无穷大")

        resolved_model = _resolve_model_path(model_path)
        model = mujoco.MjModel.from_xml_path(str(resolved_model))
        joint_waypoints: list[np.ndarray] = []
        actual_positions: list[np.ndarray] = []
        errors_m: list[float] = []
        iterations: list[int] = []
        minimum_singular_values: list[float] = []
        orientations: list[np.ndarray] = []
        previous_angles: np.ndarray | None = None
        orientation_reference: np.ndarray | None = None

        for index, target in enumerate(targets):
            if previous_angles is None:
                ik_result = solve_position_ik(model, target)
            else:
                assert orientation_reference is not None
                ik_result = solve_pose_ik(
                    model=model,
                    target_position=target,
                    target_rotation=orientation_reference,
                    initial_angles=previous_angles,
                )
            if not bool(ik_result["success"]):
                return {
                    "ok": False,
                    "executed": False,
                    "failed_point_index": index,
                    "completed_point_count": len(joint_waypoints),
                    "position_error_mm": float(ik_result["position_error_m"]) * 1000.0,
                    "error": f"扫描点{index}逆运动学未收敛",
                }
            angles = np.asarray(ik_result["joint_angles_rad"], dtype=float)
            actual, orientation, jacobian = _site_state(model, angles)
            singular_values = np.linalg.svd(jacobian, compute_uv=False)
            joint_waypoints.append(angles)
            actual_positions.append(actual)
            errors_m.append(float(np.linalg.norm(target - actual)))
            iterations.append(int(ik_result["iterations"]))
            minimum_singular_values.append(float(singular_values[-1]))
            orientations.append(orientation)
            if orientation_reference is None:
                orientation_reference = orientation
            previous_angles = angles

        joint_path = np.asarray(joint_waypoints, dtype=float)
        actual_path = np.asarray(actual_positions, dtype=float)
        error_array = np.asarray(errors_m, dtype=float)
        durations, peak_joint_speed = _trajectory_timing(
            targets,
            joint_path,
            scan_speed_m_s,
            max_joint_speed_rad_s,
        )
        orientation_drift = [
            _orientation_distance_deg(orientations[0], orientation)
            for orientation in orientations
        ]
        animation = _render_scan_animation(
            model=model,
            joint_path=joint_path,
            surface_path=surfaces,
            inspection_path=targets,
            segment_durations=durations,
            output_path=output_path,
        )
        rmse_mm = float(np.sqrt(np.mean(error_array**2)) * 1000.0)
        max_error_mm = float(np.max(error_array) * 1000.0)
        return {
            "ok": True,
            "executed": True,
            "scan_point_count": int(len(targets)),
            "completed_point_count": int(len(targets)),
            "failed_point_indices": [],
            "path_rmse_mm": rmse_mm,
            "max_position_error_mm": max_error_mm,
            "position_error_mm": max_error_mm,
            "mean_ik_iterations": float(np.mean(iterations)),
            "max_ik_iterations": int(max(iterations)),
            "minimum_jacobian_singular_value": float(min(minimum_singular_values)),
            "max_orientation_drift_deg": float(max(orientation_drift)),
            "planned_duration_s": float(durations.sum()),
            "max_joint_speed_rad_s": peak_joint_speed,
            "joint_speed_limit_rad_s": float(max_joint_speed_rad_s),
            "scan_speed_m_s": float(scan_speed_m_s),
            "joint_path_deg": np.rad2deg(joint_path).tolist(),
            "planned_path_m": targets.tolist(),
            "actual_path_m": actual_path.tolist(),
            "simulation_image": str(animation),
            "simulation_animation": str(animation),
            "visual_backend": "mujoco_menagerie_ur5e",
            "parameter_source": "Google DeepMind MuJoCo Menagerie UR5e (BSD-3-Clause)",
        }
    except (FileNotFoundError, TypeError, ValueError, np.linalg.LinAlgError) as exc:
        logger.warning("UR5e扫描轨迹参数错误：%s", exc)
        return {"ok": False, "executed": False, "error": str(exc)}
    except Exception as exc:
        logger.exception("UR5e连续扫描失败")
        return {"ok": False, "executed": False, "error": f"UR5e连续扫描失败：{exc}"}


def simulate_reinspection(
    inspection_target: Sequence[float],
    surface_target: Sequence[float],
    output_path: str | Path = "outputs/robot_motion_latest.png",
    model_path: str | Path | None = None,
) -> dict[str, object]:
    """执行逆解、验证末端误差并渲染开源UR5e场景。"""

    try:
        resolved_model = _resolve_model_path(model_path)
        model = mujoco.MjModel.from_xml_path(str(resolved_model))
        target = _point3("inspection_target", inspection_target)
        surface = _point3("surface_target", surface_target)
        ik_result = solve_position_ik(model, target)
        if not bool(ik_result["success"]):
            return {
                **ik_result,
                "ok": False,
                "executed": False,
                "error": (
                    "MuJoCo UR5e逆运动学未收敛，"
                    f"末端误差{float(ik_result['position_error_m']) * 1000.0:.2f} mm"
                ),
            }

        image_path = render_pose(
            model=model,
            joint_angles_rad=ik_result["joint_angles_rad"],
            surface_target=surface,
            inspection_target=target,
            output_path=output_path,
        )
        return {
            **ik_result,
            "ok": True,
            "executed": True,
            "simulation_image": str(image_path),
            "visual_backend": "mujoco_menagerie_ur5e",
            "parameter_source": "Google DeepMind MuJoCo Menagerie UR5e (BSD-3-Clause)",
            "appearance_source": "Google DeepMind MuJoCo Menagerie UR5e visual meshes",
        }
    except (FileNotFoundError, TypeError, ValueError, np.linalg.LinAlgError) as exc:
        logger.warning("MuJoCo机械臂参数或模型错误：%s", exc)
        return {"ok": False, "executed": False, "error": str(exc)}
    except Exception as exc:
        logger.exception("MuJoCo机械臂仿真失败")
        return {
            "ok": False,
            "executed": False,
            "error": f"MuJoCo机械臂仿真失败：{exc}",
        }

