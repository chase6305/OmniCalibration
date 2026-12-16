"""Read existing robot assets without copying or changing the source directory."""

import json
import struct
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import inverse, pose, rotation_error_deg, se3_exp, so3_exp, transform_points
from .kinematics import Robot
from .reporting import environment_versions, file_sha256
from .upper import DepthFrame, Surface, calibrate_upper, model_cloud


def _standalone_mesh(path):
    """Restrict source-based reuse to meshes with no external resources."""
    suffix = path.suffix.lower()
    if suffix == ".stl":
        return True
    if suffix != ".glb":
        return False
    # A GLB container may reference external buffers or images. Fall back to
    # ordinary loading for extensions and unfamiliar or oversized headers.
    with path.open("rb") as stream:
        header = stream.read(20)
        if len(header) != 20:
            return False
        magic, version, _, length, kind = struct.unpack("<4sIII4s", header)
        if (magic, version, kind) != (b"glTF", 2, b"JSON") or length > 2**20:
            return False
        try:
            chunk = stream.read(length)
            if len(chunk) != length:
                return False
            data = json.loads(chunk)
        except (ValueError, RecursionError):
            return False
    if not isinstance(data, dict) or data.get("extensionsUsed") or data.get("extensionsRequired"):
        return False
    for section in ("buffers", "images"):
        resources = data.get(section, [])
        if not isinstance(resources, list):
            return False
        if any(not isinstance(item, dict) or "uri" in item for item in resources):
            return False
    return True


@dataclass(frozen=True)
class _ModelKey:
    urdf: Path
    digest: str
    links: tuple[str, ...]
    geometry: str


def _release_mesh(mesh):
    """Drop large arrays on private meshes before cyclic collection."""
    # Trimesh's helpers refer back to the mesh. Its setters replace None
    # with empty arrays without modifying the storage of any existing views.
    mesh._cache.clear()
    mesh.faces = None
    mesh.vertices = None


class ModelCache:
    """Reuse meshes and triangle indices for one model in sequential calls.

    A hit requires the same URDF, link order, resolved files and content
    digests. The next model replaces the previous one. Use clear() to free
    the geometry and search indices before the end of the batch.
    """

    def __init__(self):
        self.hits = self.misses = 0
        self._geometry = []
        self.clear()

    def clear(self):
        """Release the retained model, leaving lifetime counters intact."""
        for mesh, _ in self._geometry:
            _release_mesh(mesh)
        self._geometry, self._files, self._sources = [], [], []
        self._key = None

    def _remember_geometry(self, surfaces):
        # Each call draws fresh samples into new Surface objects.
        self._geometry = [(s.mesh, s._triangle_index) for s in surfaces]

    def _reuse(self, key, count, rng):
        if self._key != key or any(
            path.resolve() != resolved or file_sha256(resolved) != digest
            for path, resolved, digest in self._files
        ):
            self.clear()
            self.misses += 1
            return None
        self.hits += 1
        surfaces = []
        for link, (mesh, index) in zip(key.links, self._geometry, strict=True):
            surface = _sample_mesh(link, mesh, count, rng)
            surface._triangle_index = index
            surfaces.append(surface)
        return surfaces, [s.copy() for s in self._sources]

    def _store(self, key, files, surfaces, sources):
        # Confirm that the loader saw a stable input before allowing reuse.
        if any(
            digest != source["sha256"] or not _standalone_mesh(resolved)
            for (_, resolved, digest), source in zip(files, sources, strict=True)
        ):
            return
        if file_sha256(key.urdf) != key.digest:
            return
        self._files = files
        self._sources = [s.copy() for s in sources]
        self._remember_geometry(surfaces)
        self._key = key


def sample_urdf_surfaces(urdf_path, links, samples_per_link=100, seed=7, geometry="visual"):
    """Area-weighted triangle samples; honor URDF mesh scales and local origins.

    Relative and absolute mesh paths supported. ROS package:// needs an external
    resolver and is rejected explicitly. Scene-node transforms are loaded by
    trimesh's mesh conversion. No silhouette, occlusion, or sensor simulation.
    """
    return _load_surfaces(urdf_path, links, samples_per_link, seed, geometry, preserve_mesh=True)


def _load_fit_mesh(path):
    """Bake a private scene in node order without copying each unique mesh."""
    import trimesh

    scene = trimesh.load(path, force="scene", process=False)
    instances = [scene.graph[node] for node in scene.graph.nodes_geometry]
    meshes = [scene.geometry[name] for _, name in instances]
    if (
        not meshes
        or len({id(mesh) for mesh in meshes}) != len(meshes)
        or any(type(mesh) is not trimesh.Trimesh for mesh in meshes)
    ):
        # Shared geometry needs an independent transform for each instance.
        # Older trimesh versions implement force="mesh" through Scene.dump.
        if hasattr(scene, "to_mesh"):
            return scene.to_mesh()
        return trimesh.util.concatenate(scene.dump())

    for (transform, _), mesh in zip(instances, meshes, strict=True):
        # Match the empty cache of Scene.dump's copy, including imported normals.
        mesh._cache.clear()
        mesh.apply_transform(transform)
    if len(meshes) == 1:
        return meshes[0]
    vertices, faces = trimesh.util.append_faces(
        [mesh.vertices for mesh in meshes], [mesh.faces for mesh in meshes]
    )
    for mesh in meshes:
        _release_mesh(mesh)
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def _load_surfaces(
    urdf_path, links, samples_per_link, seed, geometry="visual", *, cache=None, preserve_mesh=False
):
    import trimesh

    rng = np.random.default_rng(seed)
    urdf_path = Path(urdf_path)
    if cache is not None:
        links = tuple(links)
        key = _ModelKey(urdf_path.absolute(), file_sha256(urdf_path), links, geometry)
        cached = cache._reuse(key, samples_per_link, rng)
        if cached is not None:
            return cached
        files = []
    root = ET.parse(urdf_path).getroot()
    elements = {e.get("name"): e for e in root.findall("link")}
    surfaces, sources = [], []
    for link in links:
        if link not in elements:
            raise ValueError(f"Unknown surface link: {link}")
        meshes = []
        parts = elements[link].findall(geometry)
        for element in parts:
            mesh_element = element.find("geometry/mesh")
            if mesh_element is None:
                continue
            filename = mesh_element.get("filename")
            if filename.startswith("package://"):
                raise ValueError("Resolve package:// mesh paths before sampling")
            original = urdf_path.parent / filename
            path = original.resolve()
            if cache is not None:
                files.append((original, path, file_sha256(path)))
            # Concatenating several URDF parts can preserve imported face
            # normals on some trimesh versions. Keep that conversion intact.
            if not preserve_mesh and len(parts) == 1 and path.suffix.lower() in (".glb", ".stl"):
                mesh = _load_fit_mesh(path)
            else:
                mesh = trimesh.load(path, force="mesh", process=False)
            mesh.apply_scale(np.fromstring(mesh_element.get("scale", "1 1 1"), sep=" "))
            origin = element.find("origin")
            if origin is not None:
                xyz = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
                rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
                mesh.apply_transform(pose(Rotation.from_euler("xyz", rpy).as_matrix(), xyz))
            meshes.append(mesh)
            sources.append(
                {
                    "link": link,
                    "path": str(path),
                    "sha256": file_sha256(path),
                }
            )
        if not meshes:
            raise ValueError(f"Link {link} has no {geometry} mesh")
        if len(meshes) == 1:
            # We own the freshly loaded mesh. Match concatenate's copy with
            # an empty cache so normals come from the transformed vertices,
            # even if an input file supplied different face normals.
            mesh = meshes[0]
            mesh._cache.clear()
        else:
            mesh = trimesh.util.concatenate(meshes)
            if not preserve_mesh:
                for part in meshes:
                    _release_mesh(part)
        surfaces.append(_sample_mesh(link, mesh, samples_per_link, rng))
        if not preserve_mesh:
            mesh._cache.clear(exclude=("triangles", "face_normals", "area_faces"))
    if cache is not None:
        cache._store(key, files, surfaces, sources)
    return surfaces, sources


def _sample_mesh(link, mesh, samples_per_link, rng):
    """Draw independent points on an already loaded link in source face order."""
    areas = np.asarray(mesh.area_faces)
    total = areas.sum()
    if not np.isfinite(areas).all() or total <= 0:
        raise ValueError(f"Invalid mesh area for {link}")
    indices = rng.choice(len(areas), samples_per_link, p=areas / total)
    triangles = mesh.triangles[indices]
    uv = rng.random((samples_per_link, 2))
    uv[uv.sum(axis=1) > 1] = 1 - uv[uv.sum(axis=1) > 1]
    points = (
        triangles[:, 0]
        + uv[:, :1] * (triangles[:, 1] - triangles[:, 0])
        + uv[:, 1:] * (triangles[:, 2] - triangles[:, 0])
    )
    return Surface(link, points, mesh.face_normals[indices], mesh)


def _fit_asset_surfaces(
    robot,
    surfaces,
    frames,
    camera_nominal,
    *,
    matching,
    model_cache=None,
    discard_meshes=False,
    **options,
):
    """Discard only private meshes once the fit needs no more than the samples."""
    # Drop temporary arrays before fitting. A reusable mesh also needs its
    # areas for independent draws on the next call.
    keep = ("triangles", "face_normals", "bounds", "referenced_vertices")
    retain = model_cache is not None and bool(model_cache._geometry)
    if retain:
        keep += ("area_faces",)
    elif matching != "triangle":
        keep = ()
    for surface in surfaces:
        surface.mesh._cache.clear(exclude=keep)
    try:
        return calibrate_upper(
            robot, surfaces, frames, camera_nominal, matching=matching, **options
        )
    finally:
        if retain:
            # Triangle indices are built lazily on the first search.
            model_cache._remember_geometry(surfaces)
        for surface in surfaces:
            if discard_meshes and not retain:
                _release_mesh(surface.mesh)
                surface.mesh = surface._triangle_index = None
            else:
                surface.mesh._cache.clear(exclude=keep if retain else ())


def load_asset_config(config_path, asset_root=None):
    config_path = Path(config_path).resolve()
    config = json.loads(config_path.read_text())
    # Checked-in configs live in <repo>/configs; asset_root is repo-relative.
    base = (
        Path(asset_root).resolve()
        if asset_root
        else (config_path.parent.parent / config["asset_root"]).resolve()
    )
    urdf = base / config["urdf"]
    model = Robot.from_urdf(urdf)
    selected = model.select(config["joint_names"], config.get("fixed_positions"))
    return config, urdf, selected


def correction_proposal(names, fit, base_frame, camera_frame="synthetic_camera", synthetic=True):
    """Reviewable metadata only; retain the nominal model if a block is weak.

    Rank/conditioning is necessary evidence, not a guarantee about real data.
    This synthetic proposal is never applied to the source URDF or encoders.
    """
    diag = fit.diagnostics
    units = ["rad"] * len(names) + ["m"] * 3 + ["rad"] * 3
    parameters = list(names) + [f"camera_{x}" for x in ("tx", "ty", "tz", "rx", "ry", "rz")]
    estimates = np.r_[fit.offsets, fit.correction]
    camera_estimated = getattr(fit, "estimate_camera", diag.parameters > len(names))
    scale_estimated = getattr(fit, "estimate_depth_scale", False)
    if scale_estimated:
        parameters.append("depth_log_scale")
        units.append("1")
        estimates = np.r_[estimates, np.log(fit.depth_scale)]
    reasons = []
    if not fit.success:
        reasons.append("inner_solver_failed")
    if not fit.converged:
        reasons.append("icp_not_converged")
    if fit.at_bounds:
        reasons.append("parameter_bound_active")
    coverage_passed = getattr(fit, "quality", {}).get("coverage_passed", True)
    if not coverage_passed:
        reasons.append("insufficient_correspondence_coverage")
    if not fit.quality_passed and coverage_passed:
        reasons.append("residual_noise_inconsistent")
    if diag.rank < diag.parameters:
        reasons.append("rank_deficient")
    elif diag.scaled_condition > diag.condition_limit:
        reasons.append("ill_conditioned")
    if diag.rank == diag.parameters and not all(diag.supported) and not reasons:
        reasons.append("uncertainty_limit_exceeded")
    block_supported = not reasons
    decisions = []
    for i, name in enumerate(parameters):
        if i < len(names):
            diagnostic_index = i
        elif i < len(names) + 6:
            diagnostic_index = i if camera_estimated else None
        else:
            diagnostic_index = len(names) + (6 if camera_estimated else 0)
        fixed = diagnostic_index is None
        supported = bool(not fixed and block_supported)
        decisions.append(
            {
                "parameter": name,
                "estimate": float(estimates[i]),
                "proposed_correction": float(estimates[i]) if supported else 0.0,
                "unit": units[i],
                "sigma": None if fixed else diag.sigma[diagnostic_index],
                "frame": base_frame if i < len(names) else camera_frame,
                "composition": (
                    "q_corrected=q_measured+delta"
                    if i < len(names)
                    else (
                        "T_BC_corrected=T_BC_nominal@Exp([v,w])"
                        if i < len(names) + 6
                        else "points_corrected=exp(depth_log_scale)*points_raw"
                    )
                ),
                "decision": "propose" if supported else "retain",
                "reason": "fixed camera extrinsic supplied by caller"
                if fixed
                else (
                    "local rank/conditioning supported"
                    if supported
                    else "solver/convergence/bounds/observability gate failed"
                ),
            }
        )
    return {
        "synthetic_only": synthetic,
        "applied_to_robot": False,
        "block_supported": block_supported,
        "block_reasons": reasons,
        "parameters": decisions,
    }


def _fit_evidence(fit):
    """Keep solver evidence identical in synthetic and observation-only reports."""
    return {
        "depth_scale": fit.depth_scale,
        "point_to_plane_rms_mm": fit.rms_m * 1000,
        "diagnostics": fit.diagnostics.to_dict(),
        "success": fit.success,
        "all_inner_success": fit.all_inner_success,
        "correspondences": fit.correspondences,
        "icp_converged": fit.converged,
        "history": fit.history,
        "at_bounds": fit.at_bounds,
        "frame_match_counts": fit.frame_matches,
        "link_match_counts": fit.link_matches,
        "initialization": fit.initialization,
        "quality_passed": fit.quality_passed,
        "quality": fit.quality,
        "residual_profile": fit.residual_profile,
    }


def _reaching_targets(config, robot):
    """Express configured reaching targets in the nominal root frame."""
    specification = config.get("reaching_targets")
    if not specification:
        raise ValueError("Configure reaching_targets for this robot/root frame")
    zero = robot.fk(np.zeros(len(robot.active_names)))
    return {
        entry["link"]: pose(
            so3_exp([0, 0, np.deg2rad(entry["orientation_z_delta_deg"])])
            @ zero[entry["link"]][:3, :3],
            entry["position"],
        )
        for entry in specification
    }


def run_asset_demo(
    config_path,
    asset_root=None,
    seed=7,
    noise_m=0.0,
    frames_count=10,
    samples_per_link=100,
    include_anchor=True,
    estimate_camera=True,
    matching="sampled",
    independent_sampling=False,
    observation_samples=None,
    rendered=False,
    image_size=(160, 120),
    max_points=2000,
    depth_noise=None,
    trim_fraction=0.0,
    outer_iterations=12,
    dataset_path=None,
    offset_amplitude_deg=0.5,
    residual_sigma_m=0.001,
    solver_options=None,
    selection_count=None,
    selection_strategy="information",
    encoder_noise_deg=0.0,
    camera_position=None,
    camera_target=None,
    observation_mesh_scale=1.0,
    origin_translation_sigma_m=0.0,
    posture_mode="random",
    estimate_depth_scale=False,
    camera_perturbation=None,
    *,
    render_cache=None,
    model_cache=None,
):
    if noise_m < 0 or frames_count < 2 or samples_per_link < 3:
        raise ValueError(
            "Require nonnegative noise, at least two frames and three samples per link"
        )
    config, urdf, robot = load_asset_config(config_path, asset_root)
    links = config["surface_links"].copy()
    if include_anchor:
        links += config.get("anchor_links", [])
    surfaces, sources = _load_surfaces(urdf, links, samples_per_link, seed, cache=model_cache)
    observation_surfaces = surfaces
    if independent_sampling:
        # Independent draws need a separate random stream. Both clouds
        # use the same unmodified mesh, including its transforms and scale.
        rng = np.random.default_rng(seed + 100003)
        observation_surfaces = [
            _sample_mesh(s.link, s.mesh, observation_samples or samples_per_link, rng)
            for s in surfaces
        ]
    if (
        observation_mesh_scale <= 0
        or not np.isfinite(observation_mesh_scale)
        or origin_translation_sigma_m < 0
        or not np.isfinite(origin_translation_sigma_m)
    ):
        raise ValueError("Observation geometry scale/noise must be finite and valid")
    if observation_mesh_scale != 1.0:
        scaled = []
        for surface in observation_surfaces:
            mesh = None
            if rendered:
                mesh = surface.mesh.copy()
                mesh.apply_scale(observation_mesh_scale)
            scaled.append(
                Surface(
                    surface.link, surface.points * observation_mesh_scale, surface.normals, mesh
                )
            )
        observation_surfaces = scaled
    observation_robot = robot
    origin_perturbations = {}
    if origin_translation_sigma_m:
        from dataclasses import replace

        perturb_rng = np.random.default_rng(seed + 210011)
        full = robot.robot
        joints = []
        for joint in full.joints:
            origin = joint.origin.copy()
            if joint.name in robot.active_names:
                perturbation = perturb_rng.normal(0, origin_translation_sigma_m, 3)
                origin[:3, 3] += perturbation
                origin_perturbations[joint.name] = perturbation.tolist()
            joints.append(replace(joint, origin=origin))
        observation_robot = Robot(full.root, joints).select(
            robot.active_names, robot.fixed_positions
        )
    streams = np.random.SeedSequence(seed).spawn(5)
    rng_truth, rng_pose, rng_points, rng_encoder, rng_heldout = map(np.random.default_rng, streams)
    n = len(robot.active_names)
    if not np.isfinite(offset_amplitude_deg) or offset_amplitude_deg <= 0:
        raise ValueError("Injected joint amplitude must be positive and finite")
    if not np.isfinite(encoder_noise_deg) or encoder_noise_deg < 0:
        raise ValueError("Encoder noise must be finite and nonnegative")
    truth = np.deg2rad(rng_truth.uniform(-offset_amplitude_deg, offset_amplitude_deg, n))
    position = (
        config["synthetic_camera_translation"] if camera_position is None else camera_position
    )
    camera_nominal = pose(translation=position)
    intrinsics = None
    if rendered:
        from .render import DepthNoise, Pinhole, look_at

        camera_nominal = look_at(
            position,
            config.get("synthetic_camera_target", [0, 0, 1.0])
            if camera_target is None
            else camera_target,
        )
        width, height = image_size
        intrinsics = Pinhole(
            width, height, width * 0.65, width * 0.65, (width - 1) / 2, (height - 1) / 2
        )
        depth_noise = DepthNoise(sigma_m=noise_m) if depth_noise is None else depth_noise
    camera_perturbation = np.asarray(
        np.r_[0.003, -0.004, 0.002, np.deg2rad([0.3, -0.4, 0.2])]
        if camera_perturbation is None
        else camera_perturbation,
        dtype=float,
    )
    if camera_perturbation.shape != (6,) or not np.isfinite(camera_perturbation).all():
        raise ValueError("Synthetic camera perturbation must contain six finite m/rad coordinates")
    camera_truth = (
        camera_nominal @ se3_exp(camera_perturbation) if estimate_camera else camera_nominal.copy()
    )
    by_name = {j.name: j for j in robot.joints}
    lower = np.array([max(by_name[name].lower + 0.1, -0.65) for name in robot.active_names])
    upper = np.array([min(by_name[name].upper - 0.1, 0.65) for name in robot.active_names])
    if posture_mode == "random" and np.any(lower >= upper):
        raise ValueError(
            "Synthetic joint sampling interval is empty; configure a valid posture range"
        )
    reaching_targets = None
    if posture_mode == "reaching":
        from .motion import sample_reaching_poses

        reaching_targets = _reaching_targets(config, robot)
        reaching_q = sample_reaching_poses(robot, reaching_targets, frames_count, seed=seed + 40009)
    elif posture_mode != "random":
        raise ValueError("Choose random or reaching posture mode")
    frames = []
    actual_q_frames = []
    visibility = []
    render_seconds = 0.0
    if rendered:
        import time

        from .render import _depth_renderer, depth_points

        start = time.perf_counter()
        render_frame = _depth_renderer(
            observation_robot, observation_surfaces, camera_truth, intrinsics, cache=render_cache
        )
        render_seconds += time.perf_counter() - start
    for frame_index in range(frames_count):
        actual_q = (
            rng_pose.uniform(lower, upper) if reaching_targets is None else reaching_q[frame_index]
        )
        if rendered:
            start = time.perf_counter()
            image = render_frame(actual_q)
            render_seconds += time.perf_counter() - start
            observed, pixels = depth_points(
                image,
                intrinsics,
                noise=depth_noise,
                seed=seed * 100003 + frame_index,
                max_points=max_points,
            )
            labels = image.link_ids.ravel()[pixels]
            visibility.append(
                {
                    "visible_pixels": int(np.isfinite(image.depth).sum()),
                    "used_points": len(observed),
                    "per_link": {
                        name: int((labels == i).sum()) for i, name in enumerate(image.link_names)
                    },
                }
            )
        else:
            cloud, _ = model_cloud(observation_robot, actual_q, observation_surfaces)
            observed = transform_points(inverse(camera_truth), cloud)
            observed += rng_points.normal(0, noise_m, observed.shape)
        measured_q = actual_q - truth
        if encoder_noise_deg:
            measured_q += rng_encoder.normal(0, np.deg2rad(encoder_noise_deg), n)
        frames.append(DepthFrame(measured_q, observed))
        actual_q_frames.append(actual_q.copy())
    if rendered and observation_mesh_scale != 1.0:
        for surface in observation_surfaces:
            _release_mesh(surface.mesh)
    candidate_count = len(frames)
    selection_report = None
    if selection_count is not None:
        if not 2 <= selection_count <= candidate_count:
            raise ValueError("Select between two and all candidate frames")
        if selection_strategy == "information":
            from .excitation import select_frames

            scales = (
                np.r_[np.full(n, np.deg2rad(1.0)), [0.01] * 3, [np.deg2rad(1.0)] * 3]
                if estimate_camera
                else np.full(n, np.deg2rad(1.0))
            )
            if estimate_depth_scale:
                scales = np.r_[scales, 0.005]
            selected = select_frames(
                robot,
                surfaces,
                frames,
                camera_nominal,
                selection_count,
                estimate_camera=estimate_camera,
                estimate_depth_scale=estimate_depth_scale,
                sigma=residual_sigma_m,
                matching=matching,
                parameter_scale=scales,
                seed=seed,
            )
            indices = selected.indices
            selection_report = {
                "strategy": selection_strategy,
                "indices": indices,
                "gains": selected.gains,
                "diagnostics": selected.diagnostics.to_dict(),
            }
        elif selection_strategy == "first":
            indices = list(range(selection_count))
        elif selection_strategy == "random":
            indices = sorted(
                np.random.default_rng(seed + 170003)
                .choice(candidate_count, selection_count, replace=False)
                .tolist()
            )
        else:
            raise ValueError("Choose information/first/random frame selection")
        frames = [frames[i] for i in indices]
        actual_q_frames = [actual_q_frames[i] for i in indices]
        if selection_report is None:
            selection_report = {"strategy": selection_strategy, "indices": indices}
    if dataset_path is not None:
        from .dataset import CalibrationDataset, save_dataset

        dataset = CalibrationDataset(
            robot.active_names,
            frames,
            camera_nominal,
            robot.root,
            "synthetic_camera",
            {
                "synthetic": True,
                "seed": seed,
                "robot": config["name"],
                "rendered_depth": rendered,
                "independent_sampling": independent_sampling,
                "intrinsics": asdict(intrinsics) if intrinsics is not None else None,
                "depth_noise": asdict(depth_noise) if rendered else None,
            },
            {
                "offsets": truth.tolist(),
                "camera_transform": camera_truth.tolist(),
                "actual_joint_positions": np.asarray(actual_q_frames).tolist(),
                "depth_correction_scale": 1 / (1 + depth_noise.scale_bias) if rendered else 1.0,
            },
        )
        save_dataset(dataset_path, dataset)
    fit = _fit_asset_surfaces(
        robot,
        surfaces,
        frames,
        camera_nominal,
        estimate_camera=estimate_camera,
        estimate_depth_scale=estimate_depth_scale,
        model_cache=model_cache,
        discard_meshes=True,
        matching=matching,
        trim_fraction=trim_fraction,
        outer_iterations=outer_iterations,
        sigma=residual_sigma_m,
        **({} if solver_options is None else solver_options),
    )
    error = np.rad2deg(fit.offsets - truth)
    # Evaluate on configurations not used in ICP, with no noisy point matching.
    # This measures kinematic propagation of offset error under the exact URDF.
    heldout_errors = []
    heldout_before = []
    heldout_camera_errors, heldout_camera_before = [], []
    reference_surfaces = [
        Surface(s.link, s.points * observation_mesh_scale, s.normals) for s in surfaces
    ]
    heldout_q = (
        [rng_heldout.uniform(lower, upper) for _ in range(10)]
        if reaching_targets is None
        else sample_reaching_poses(robot, reaching_targets, 10, seed=seed + 40013)
    )
    for actual_q in heldout_q:
        actual_points, _ = model_cloud(observation_robot, actual_q, reference_surfaces)
        recovered_points, _ = model_cloud(robot, actual_q - truth + fit.offsets, surfaces)
        nominal_points, _ = model_cloud(robot, actual_q - truth, surfaces)
        heldout_errors.extend(np.linalg.norm(actual_points - recovered_points, axis=1))
        heldout_before.extend(np.linalg.norm(actual_points - nominal_points, axis=1))
        actual_c = transform_points(inverse(camera_truth), actual_points)
        recovered_c = transform_points(inverse(fit.chest_transform), recovered_points)
        nominal_c = transform_points(inverse(camera_nominal), nominal_points)
        heldout_camera_errors.extend(np.linalg.norm(actual_c - recovered_c, axis=1))
        heldout_camera_before.extend(np.linalg.norm(actual_c - nominal_c, axis=1))
    return {
        "module": "asset_upper",
        "synthetic": True,
        "robot": config["name"],
        "mode": config["mode"],
        "seed": seed,
        "noise_m": noise_m,
        "estimate_camera": estimate_camera,
        "estimate_depth_scale": estimate_depth_scale,
        **_fit_evidence(fit),
        "depth_scale_error_ppm": abs(
            fit.depth_scale * (1 + (depth_noise.scale_bias if rendered else 0.0)) - 1
        )
        * 1e6,
        "rng_scheme": "SeedSequence-split-v1",
        "posture_mode": posture_mode,
        "environment": environment_versions(),
        "solver_options": {} if solver_options is None else solver_options,
        "depth_noise_parameters": asdict(depth_noise) if rendered else None,
        "intrinsics": asdict(intrinsics) if intrinsics is not None else None,
        "samples_per_link": samples_per_link,
        "outer_iteration_limit": outer_iterations,
        "trim_fraction": trim_fraction,
        "matching": matching,
        "independent_sampling": independent_sampling,
        "injected_amplitude_deg": offset_amplitude_deg,
        "encoder_noise_deg": encoder_noise_deg,
        "observation_mesh_scale": observation_mesh_scale,
        "origin_translation_sigma_m": origin_translation_sigma_m,
        "origin_perturbations_m": origin_perturbations,
        "camera_nominal": camera_nominal.tolist(),
        "injected_camera_correction": camera_perturbation.tolist()
        if estimate_camera
        else [0.0] * 6,
        "residual_sigma_m": residual_sigma_m,
        "rendered_depth": rendered,
        "visibility": visibility,
        "render_seconds": render_seconds,
        "noise_model": "axial optical-depth perturbation"
        if rendered
        else "isotropic camera point perturbation",
        "urdf": str(urdf),
        "urdf_sha256": file_sha256(urdf),
        "mesh_sources": sources,
        "joint_names": robot.active_names,
        "injected_offsets_deg": np.rad2deg(truth).tolist(),
        "estimated_offsets_deg": np.rad2deg(fit.offsets).tolist(),
        "joint_error_deg": error.tolist(),
        "max_joint_error_deg": float(np.max(np.abs(error))),
        "rms_joint_error_deg": float(np.sqrt(np.mean(error**2))),
        "heldout_model_point_rms_mm": float(
            np.sqrt(np.mean(np.asarray(heldout_errors) ** 2)) * 1000
        ),
        "heldout_model_point_before_rms_mm": float(
            np.sqrt(np.mean(np.asarray(heldout_before) ** 2)) * 1000
        ),
        "heldout_camera_point_rms_mm": float(
            np.sqrt(np.mean(np.asarray(heldout_camera_errors) ** 2)) * 1000
        ),
        "heldout_camera_point_before_rms_mm": float(
            np.sqrt(np.mean(np.asarray(heldout_camera_before) ** 2)) * 1000
        ),
        "chest_translation_error_mm": float(
            np.linalg.norm(fit.chest_transform[:3, 3] - camera_truth[:3, 3]) * 1000
        ),
        "chest_rotation_error_deg": rotation_error_deg(
            fit.chest_transform[:3, :3], camera_truth[:3, :3]
        ),
        "frames": len(frames),
        "candidate_frames": candidate_count,
        "selection": selection_report,
        "rejection_fraction": fit.rejection_fraction,
        "proposal": correction_proposal(robot.active_names, fit, robot.root),
        "assumptions": [
            "real URDF and visual meshes; synthetic observations and camera placement",
            "independent observation samples"
            if independent_sampling
            else "identical surface samples in forward generation and ICP model",
            "pinhole first-hit visibility and self-occlusion"
            if rendered
            else "no camera visibility or occlusion",
            "no collision or motion feasibility filtering",
            "only configured arm joints are estimated; remaining independent joints are frozen",
            f"static base anchor enabled: {include_anchor}",
            "numerical recovery is not physical calibration accuracy",
        ],
    }


def calibrate_dataset(
    config_path,
    dataset_path,
    *,
    asset_root=None,
    matching="triangle",
    samples_per_link=300,
    estimate_camera=True,
    estimate_depth_scale=False,
    include_anchor=True,
    residual_sigma_m=0.001,
    outer_iterations=20,
    trim_fraction=0.0,
    max_sigma=None,
    solver_options=None,
    joint_sigma_limit_deg=None,
    camera_translation_sigma_limit_m=None,
    camera_rotation_sigma_limit_deg=None,
    depth_scale_sigma_limit_pct=None,
    model_cache=None,
):
    """Estimate from observations alone; optional dataset truth is never loaded."""
    from .dataset import load_dataset

    config, urdf, robot = load_asset_config(config_path, asset_root)
    dataset = load_dataset(dataset_path, include_truth=False)
    if dataset.root_frame != robot.root:
        raise ValueError(
            f"Dataset root {dataset.root_frame!r} differs from URDF root {robot.root!r}"
        )
    if set(dataset.joint_names) != set(robot.active_names):
        raise ValueError("Dataset joint names must match configured calibration joints")
    order = [dataset.joint_names.index(name) for name in robot.active_names]
    frames = [
        DepthFrame(frame.q[order], frame.points_camera, frame.fixed_positions)
        for frame in dataset.frames
    ]
    links = config["surface_links"] + (config.get("anchor_links", []) if include_anchor else [])
    surfaces, sources = _load_surfaces(urdf, links, samples_per_link, 7, cache=model_cache)
    if any(
        v is not None
        for v in (
            joint_sigma_limit_deg,
            camera_translation_sigma_limit_m,
            camera_rotation_sigma_limit_deg,
            depth_scale_sigma_limit_pct,
        )
    ):
        if max_sigma is not None:
            raise ValueError("Provide either combined or named uncertainty limits")
        max_sigma = [
            np.deg2rad(joint_sigma_limit_deg) if joint_sigma_limit_deg is not None else np.inf
        ] * len(robot.active_names)
        if estimate_camera:
            max_sigma += [
                camera_translation_sigma_limit_m
                if camera_translation_sigma_limit_m is not None
                else np.inf
            ] * 3
            max_sigma += [
                np.deg2rad(camera_rotation_sigma_limit_deg)
                if camera_rotation_sigma_limit_deg is not None
                else np.inf
            ] * 3
        if estimate_depth_scale:
            max_sigma += [
                depth_scale_sigma_limit_pct / 100
                if depth_scale_sigma_limit_pct is not None
                else np.inf
            ]
    fit = _fit_asset_surfaces(
        robot,
        surfaces,
        frames,
        dataset.camera_nominal,
        sigma=residual_sigma_m,
        model_cache=model_cache,
        discard_meshes=True,
        matching=matching,
        estimate_camera=estimate_camera,
        estimate_depth_scale=estimate_depth_scale,
        outer_iterations=outer_iterations,
        trim_fraction=trim_fraction,
        max_sigma=max_sigma,
        **({} if solver_options is None else solver_options),
    )
    synthetic = dataset.metadata.get("synthetic") is True
    return {
        "module": "dataset_upper",
        "environment": environment_versions(),
        "synthetic": synthetic,
        "dataset": str(Path(dataset_path).resolve()),
        "dataset_sha256": file_sha256(dataset_path),
        "urdf": str(urdf),
        "urdf_sha256": file_sha256(urdf),
        "mesh_sources": sources,
        "matching": matching,
        "solver_options": {} if solver_options is None else solver_options,
        "estimate_camera": estimate_camera,
        "estimate_depth_scale": estimate_depth_scale,
        **_fit_evidence(fit),
        "joint_names": robot.active_names,
        "offsets_rad": fit.offsets.tolist(),
        "offsets_deg": np.rad2deg(fit.offsets).tolist(),
        "camera_transform": fit.chest_transform.tolist(),
        "camera_correction": fit.correction.tolist(),
        "root_frame": dataset.root_frame,
        "camera_frame": dataset.camera_frame,
        "frames": len(frames),
        "proposal": correction_proposal(
            robot.active_names, fit, robot.root, dataset.camera_frame, synthetic
        ),
        "metadata": dataset.metadata,
        "truth_used_for_estimation": False,
    }
