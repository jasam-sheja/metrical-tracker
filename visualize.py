'''
Visualize the per-frame predictions of tracker-gen-dataset.py as a single
concatenated video.

Input: the input video (for the GT panels) and the output directory of a
tracker-gen-dataset.py run (which holds <actor>/<video_stem>.tar per-frame
prediction archives). For each tracked frame the saved parameters
(exp/shape/tex/sh/eyes/eyelids/jaw/camera) are replayed through the exact
forward chain of Tracker.checkpoint() (PerspectiveCameras -> FLAME ->
FLAMETex -> Renderer); no optimization runs. The selected panels are
concatenated into ONE ROW (argument order) and written to mp4 at the input
video's fps.

--panels names (comma-separated, row order = argument order):
  input          input video frame (ground truth)
  color          rendered color, masked, composited over the input
  lmk_in         input + predicted landmarks (red: 105-pt MP set + 17 jaw
                 contour pts); with --lmk-mp: + dense 478-pt target (green);
                 with --lmk-68: + 68-pt target (blue)
  lmk_render     same overlays on the color render
  shape          rendered mesh, flat blue on white
  shape_overlay  rendered mesh blended over the input
  depth          render depth in mm, per-frame min/max normalized, jet
  normals        unit vertex normals as vertex colors (debug shader, black bg)
  heatmap        L2(render, GT) per pixel, per-frame normalized, jet
  curves         per-frame parameter curves (jaw, eyes, eyelids, ||t||,
                 focal, global_step) with a marker at the current frame

Tar frame i corresponds to video frame i (tracking runs with
begin_frames=0; a shorter video aborts before writing).
'''

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger
from pytorch3d.renderer import PerspectiveCameras, BlendParams, TexturesVertex
from pytorch3d.structures import Meshes
from pytorch3d.transforms import rotation_6d_to_matrix

from configs.config import get_cfg_defaults
from datasets import landmarks_io, prediction_io
from tracker import get_shared_models
import util
from tqdm import tqdm

PANELS = ('input', 'color', 'lmk_in', 'lmk_render', 'shape', 'shape_overlay',
          'depth', 'normals', 'heatmap', 'curves')


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--video', required=True, help='input .mp4 (the tracked video)')
    ap.add_argument('--output-dir', default='',
                    help='output dir of a tracker-gen-dataset.py run (holds the .tar)')
    ap.add_argument('--tar', default='',
                    help='prediction .tar (default: <output-dir>/<video parent dir>/<video stem>.tar, '
                         'then <output-dir>/<video stem>.tar)')
    ap.add_argument('--lmk-mp', default='',
                    help='optional MediaPipe-478 .bl2 (TalkVid landmarks_xyz-tensor layout): '
                         'dense 478-pt TARGET landmarks, drawn green on lmk_in/lmk_render')
    ap.add_argument('--lmk-68', default='',
                    help='optional 68-pt .bl2 (insightface landmark_3d_68 layout): '
                         '68-pt TARGET landmarks, drawn blue on lmk_in/lmk_render')
    ap.add_argument('--panels', required=True,
                    help=f'comma-separated panel names, one row in this order; choices: {", ".join(PANELS)}')
    ap.add_argument('--out', default='',
                    help='output .mp4 (default: <output-dir>/<video stem>_viz.mp4)')
    args = ap.parse_args()
    if not args.output_dir and not args.tar:
        logger.error('Either --output-dir or --tar must be given')
        sys.exit(1)
    return args


def resolve_tar(video_path, output_dir, tar_arg):
    if tar_arg:
        p = Path(tar_arg)
    else:
        v = Path(video_path)
        cands = [Path(output_dir) / v.parent.name / f'{v.stem}.tar',
                 Path(output_dir) / f'{v.stem}.tar']
        p = next((c for c in cands if c.is_file()), None)
        if p is None:
            logger.error(f'No prediction .tar for {video_path} under {output_dir}; tried: '
                         + ', '.join(str(c) for c in cands))
            sys.exit(1)
    if not p.is_file():
        logger.error(f'Prediction .tar not found: {p}')
        sys.exit(1)
    return p


def render_shape(assets, cameras, vertices, white=True):
    """Tracker.render_shape logic (flat-vertex-color mesh, white background)."""
    B, V = vertices.shape[:2]
    faces = assets.faces.verts_idx.to(vertices.device)[None].expand(B, -1, -1)
    if white:
        verts_rgb = torch.ones(B, V, 3, device=vertices.device)
    else:
        verts_rgb = (torch.tensor([80, 140, 200], device=vertices.device, dtype=torch.float32) / 255.)
        verts_rgb = verts_rgb[None, None, :].expand(B, V, 3)
    meshes = Meshes(verts=[vertices[i] for i in range(B)], faces=[faces[i] for i in range(B)],
                    textures=TexturesVertex(verts_features=verts_rgb))
    fragments = assets.mesh_rasterizer(meshes, cameras=cameras)
    rendering = assets.debug_renderer.shader(fragments, meshes, cameras=cameras,
                                             blend_params=BlendParams(background_color=(1.0, 1.0, 1.0)))
    rendering = rendering.permute(0, 3, 1, 2).detach()
    return rendering[:, 0:3]


def render_normals(assets, cameras, vertices):
    """Unit vertex normals as vertex colors, rendered through the debug
    shader (the same path as the shape panel)."""
    B = vertices.shape[0]
    faces = assets.faces.verts_idx.to(vertices.device)[None].expand(B, -1, -1)
    meshes = Meshes(verts=[vertices[i] for i in range(B)], faces=[faces[i] for i in range(B)])
    colors = ((meshes.verts_normals_packed() + 1.0) / 2.0)[None].expand(B, -1, -1)
    meshes = Meshes(verts=[vertices[i] for i in range(B)], faces=[faces[i] for i in range(B)],
                    textures=TexturesVertex(verts_features=colors))
    fragments = assets.mesh_rasterizer(meshes, cameras=cameras)
    rendering = assets.debug_renderer.shader(fragments, meshes, cameras=cameras,
                                             blend_params=BlendParams(background_color=(0.0, 0.0, 0.0)))
    rendering = rendering.permute(0, 3, 1, 2).detach()
    return rendering[:, 0:3]


def vis_landmarks(base, pts, color):
    """base: (1, 3, H, W) float 0..1 RGB; pts: (1, N, 2) pixels -> overlaid."""
    return util.tensor_vis_landmarks(base, pts, color)


def draw_curves(curves, n_frames, cur, size):
    """curves: list of (name, (n_frames,) f32 array). Plain-numpy time series,
    BGR uint8, white marker at the current frame."""
    img = np.full((size, size, 3), 24, np.uint8)
    colors = [(255, 215, 0), (0, 255, 0), (0, 255, 255), (255, 128, 0),
              (0, 128, 255), (255, 0, 255), (128, 255, 255), (255, 255, 0), (200, 200, 200)]
    x_max = size - 8
    for idx, (name, arr) in enumerate(curves):
        arr = np.asarray(arr, dtype=np.float64)
        lo, hi = float(arr.min()), float(arr.max())
        if hi - lo < 1e-12:
            hi = lo + 1.0
        y = (size * 0.88) - (arr - lo) / (hi - lo) * (size * 0.78)
        x = 8 + np.arange(n_frames) * (x_max - 8) / max(n_frames - 1, 1)
        poly = np.stack([x, y], axis=1).astype(np.int32)
        c = colors[idx % len(colors)]
        cv2.polylines(img, [poly], False, c, 1, cv2.LINE_AA)
        cv2.putText(img, name, (6, 15 + 17 * idx), cv2.FONT_HERSHEY_SIMPLEX, 0.42, c, 1, cv2.LINE_AA)
    mx = int(8 + cur * (x_max - 8) / max(n_frames - 1, 1))
    cv2.line(img, (mx, 0), (mx, size - 1), (255, 255, 255), 1)
    return img


def to_cell(img, size):
    """(H, W, 3) or (3, H, W) float 0..1 -> (size, size, 3) uint8 BGR."""
    if isinstance(img, torch.Tensor):
        img = img.detach().cpu().numpy()
    if img.ndim == 3 and img.shape[0] == 3 and img.shape[1] != 3:  # (3, H, W) -> (H, W, 3)
        img = img.transpose(1, 2, 0)
    if img.shape[:2] != (size, size):
        img = cv2.resize(img, (size, size))
    img = np.clip(img, 0.0, 1.0)
    return (img[:, :, [2, 1, 0]] * 255).astype(np.uint8)


def label(cell, text):
    cell = np.ascontiguousarray(cell)  # cv2 needs a C-contiguous BGR uint8
    cv2.putText(cell, text, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(cell, text, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return cell


if __name__ == '__main__':
    args = parse_args()
    video_path = Path(args.video)
    if not video_path.is_file():
        logger.error(f'Video not found: {video_path}')
        sys.exit(1)
    tar_path = resolve_tar(video_path, args.output_dir, args.tar)
    out_path = Path(args.out) if args.out else Path(args.output_dir) / f'{video_path.stem}_viz.mp4'

    names = [p.strip() for p in args.panels.split(',') if p.strip()]
    bad = [p for p in names if p not in PANELS]
    if not names or bad:
        logger.error(f'--panels: unknown names {bad}; choices: {", ".join(PANELS)}')
        sys.exit(1)
    if len(set(names)) != len(names):
        logger.error(f'--panels: duplicate names in {names}')
        sys.exit(1)

    # --- inputs ---------------------------------------------------------
    frames = prediction_io.read_frames_tar(tar_path)
    fids = sorted(frames)
    n_frames = len(fids)
    h, w = [int(v) for v in frames[fids[0]]['img_size']]

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        logger.error(f'Cannot open video: {video_path}')
        sys.exit(1)
    vw, vh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if (vw, vh) != (w, h):
        logger.error(f'Video is {vw}x{vh} but the tar says {w}x{h}')
        sys.exit(1)
    if n_vid < n_frames:
        logger.error(f'Video has {n_vid} frames but the tar has {n_frames} (tar frame i = '
                     'video frame i; check begin/end slicing of the tracking run)')
        sys.exit(1)
    fps = fps if fps > 0 else 30.0
    logger.info(f'{n_frames} frames, {w}x{h} @ {fps:.2f} fps, panels: {names} -> {out_path}')

    lmk_mp = None
    if args.lmk_mp:
        lmk_mp = landmarks_io.load_precomputed_landmarks(args.lmk_mp)[:n_frames]
        if lmk_mp.shape[0] < n_frames:
            logger.error(f'--lmk-mp has {lmk_mp.shape[0]} frames, tar has {n_frames}')
            sys.exit(1)
        lmk_mp = (lmk_mp[:, :, :2] * np.array([w, h], dtype=np.float32)).astype(np.float32)
    lmk_68 = None
    if args.lmk_68:
        lmk_68 = landmarks_io.load_68pt_landmarks(args.lmk_68)[:n_frames]
        if lmk_68.shape[0] < n_frames:
            logger.error(f'--lmk-68 has {lmk_68.shape[0]} frames, tar has {n_frames}')
            sys.exit(1)

    # --- curve arrays (from the tar, CPU) --------------------------------
    jaw_n = np.array([float(np.linalg.norm(frames[f]['jaw'].reshape(-1))) for f in fids])
    eyes = np.stack([frames[f]['eyes'] for f in fids]).reshape(n_frames, 2, 6)
    eyeL, eyeR = np.linalg.norm(eyes[:, 0], axis=1), np.linalg.norm(eyes[:, 1], axis=1)
    lids = np.stack([frames[f]['eyelids'] for f in fids]).reshape(n_frames, 2)
    t_n = np.linalg.norm(np.stack([frames[f]['camera_t'].reshape(-1) for f in fids]), axis=1)
    fl = np.array([float(frames[f]['camera_fl'].reshape(-1)[0]) for f in fids])
    gstep = np.array([int(frames[f]['global_step'].item()) for f in fids], dtype=np.float64)
    curves = [('jaw', jaw_n), ('eyeL', eyeL), ('eyeR', eyeR), ('lidL', lids[:, 0]),
              ('lidR', lids[:, 1]), ('||t||', t_n), ('fl', fl), ('step', gstep)]

    # --- model bundle (pure forward replay, no optimization) ------------
    device = 'cuda:0'
    cfg = get_cfg_defaults()
    cfg.image_size = [h, w]
    assets = get_shared_models(cfg, device=device, share=False)
    image_size_t = torch.tensor([[h, w]], device=device)
    dev = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)

    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*'mp4v'), fps,
                             (w * len(names), h))
    if not writer.isOpened():
        logger.error(f'Cannot open writer: {out_path}')
        sys.exit(1)

    need_shape = 'shape' in names or 'shape_overlay' in names
    need_depth = 'depth' in names
    need_norm = 'normals' in names

    for i, fid in enumerate(tqdm(fids, desc='Visualizing frames', unit='f', ncols=80, ascii=True)):
        ret, bgr = cap.read()
        if not ret:
            logger.error(f'Failed to read video frame {i} of {video_path}')
            sys.exit(1)
        gt = torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float().div(255.0)
        gt = gt[None].to(device)

        d = frames[fid]
        exp, shape_p = dev(d['exp']), dev(d['shape'])
        tex, sh = dev(d['tex']), dev(d['sh'])
        eyes_p, eyelids, jaw_p = dev(d['eyes'].numpy()), dev(d['eyelids'].numpy()), dev(d['jaw'].numpy())
        R6, t, fl_v, pp = dev(d['camera_R'].numpy()), dev(d['camera_t'].numpy()), \
                          dev(d['camera_fl'].numpy()), dev(d['camera_pp'].numpy())

        cameras = PerspectiveCameras(device=device, principal_point=pp, focal_length=fl_v,
                                     R=rotation_6d_to_matrix(R6), T=t, image_size=image_size_t)
        vertices, lmk68, lmkMP = assets.flame(
            cameras=torch.inverse(cameras.R),
            shape_params=shape_p, expression_params=exp,
            eye_pose_params=eyes_p, jaw_pose_params=jaw_p, eyelid_params=eyelids)
        lmk68 = cameras.transform_points_screen(lmk68, image_size=image_size_t)
        lmkMP = cameras.transform_points_screen(lmkMP, image_size=image_size_t)

        # render_depth() resets the rasterizer mid-frame but leaves it
        # refreshed with its own (extra-faces) geometry; the stale
        # pix_to_face would poison the next frame's diff_renderer gather
        # (face ids beyond the attribute face count). Start each replayed
        # frame from a fresh rasterizer, as Tracker.checkpoint does
        # (tracker.py L1107).
        assets.diff_renderer.rasterizer.reset()
        albedos = F.interpolate(assets.flametex(tex), (h, w), mode='bilinear')
        ops = assets.diff_renderer(vertices, albedos, sh, cameras=cameras)

        gt0 = gt[0]
        mask = (ops['mask_images'][0] > 0).float()
        color = (ops['images'][0] * mask + gt0 * (1.0 - mask))

        shape = None
        if need_shape or 'shape_overlay' in names:
            shape = render_shape(assets, cameras, vertices, white=False)[0]

        lmk_in = lmk_render = None
        if 'lmk_in' in names or 'lmk_render' in names:
            pred = torch.cat([lmkMP, lmk68[:, :17, :]], dim=1)
            lmk_in = vis_landmarks(gt, pred, 'r')
            if lmk_mp is not None:
                lmk_in = vis_landmarks(lmk_in, torch.from_numpy(lmk_mp[i])[None].to(device), 'g')
            if lmk_68 is not None:
                lmk_in = vis_landmarks(lmk_in, torch.from_numpy(lmk_68[i])[None].to(device), 'b')
            lmk_render = vis_landmarks(color[None], pred, 'r')
            if lmk_mp is not None:
                lmk_render = vis_landmarks(lmk_render, torch.from_numpy(lmk_mp[i])[None].to(device), 'g')
            if lmk_68 is not None:
                lmk_render = vis_landmarks(lmk_render, torch.from_numpy(lmk_68[i])[None].to(device), 'b')

        depth = None
        if need_depth:
            depth_view = assets.diff_renderer.render_depth(
                vertices, cameras=cameras,
                faces=torch.cat([util.get_flame_extra_faces(), assets.diff_renderer.faces], dim=1))
            dview = depth_view[0].permute(1, 2, 0).cpu().numpy()  # (H, W, 3) view-space XYZ
            vis = np.abs(dview).sum(-1) > 0  # background is exactly 0 (masked in render_depth)
            depth_mm = dview[..., 2] * 1000.0  # view-space z in mm
            if vis.any():
                dmin, dmax = float(depth_mm[vis].min()), float(depth_mm[vis].max())
                norm = np.where(vis, (depth_mm - dmin) / max(dmax - dmin, 1e-6), 0.0)
            else:
                norm = np.zeros_like(depth_mm)
            depth = (cv2.applyColorMap((np.clip(norm, 0, 1) * 255).astype(np.uint8),
                                       cv2.COLORMAP_JET) / 255.0)
            depth = np.where(vis[:, :, None], depth, 0.0)

        normals = render_normals(assets, cameras, vertices)[0] if need_norm else None

        heatmap = None
        if 'heatmap' in names:
            l2 = (color - gt0).pow(2)
            l2im = util.tensor2im(l2[None])  # tensor2im indexes the batch dim
            l2im = cv2.normalize(cv2.cvtColor(l2im, cv2.COLOR_RGB2BGR), None, 0, 255, cv2.NORM_MINMAX)
            heat = cv2.applyColorMap(l2im, cv2.COLORMAP_JET)
            heat = cv2.addWeighted(heat, 0.75, l2im, 0.25, 0).astype(np.uint8)
            heatmap = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB) / 255.0

        cells = []
        for name in names:
            if name == 'input':
                cell = to_cell(gt0, h)
            elif name == 'color':
                cell = to_cell(color, h)
            elif name == 'lmk_in':
                cell = to_cell(lmk_in[0], h)
            elif name == 'lmk_render':
                cell = to_cell(lmk_render[0], h)
            elif name == 'shape':
                cell = to_cell(shape, h)
            elif name == 'shape_overlay':
                shape_mask = ((ops['alpha_images'] * ops['mask_images_mesh']) > 0.).int()[0].float()
                blend = gt0 * (1 - shape_mask) + gt0 * shape_mask * 0.3 + shape * 0.7 * shape_mask
                cell = to_cell(blend, h)
            elif name == 'depth':
                cell = to_cell(depth, h)
            elif name == 'normals':
                cell = to_cell(normals, h)
            elif name == 'heatmap':
                cell = to_cell(heatmap, h)
            elif name == 'curves':
                cell = draw_curves(curves, n_frames, i, h)
            cells.append(label(cell, name))

        writer.write(np.concatenate(cells, axis=1))
        del d, gt, cameras, vertices, lmk68, lmkMP, albedos, ops

    cap.release()
    writer.release()
    logger.info(f'Wrote {n_frames} frames to {out_path} '
                f'({w * len(names)}x{h}, {fps:.2f} fps, global_step {gstep[0]:.0f}..{gstep[-1]:.0f})')
