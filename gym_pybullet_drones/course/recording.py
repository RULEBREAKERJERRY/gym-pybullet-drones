"""Headless PyBullet replay and MP4 export for the three course tasks."""

import argparse
import shutil
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pybullet as p
import torch
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from .basic.env import PIDPolicy
from .common import read_rows

SIZE = (1280, 720)
VIEW = (768, 512)
INK, PANEL, LINE = "#0C1D30", "#152D44", "#33516A"
WHITE, MUTED, MINT, GOLD = "#F4F8FC", "#ADBED0", "#60E5C1", "#FFBD70"
CJK = next((f.fname for name in ("Hiragino Sans GB", "PingFang SC", "Noto Sans CJK SC",
                                 "Microsoft YaHei", "Arial Unicode MS")
            for f in font_manager.fontManager.ttflist if f.name == name), None)


def tr(zh, en):
    return zh if CJK else en


@lru_cache(None)
def font(size, chinese):
    if chinese:
        return ImageFont.truetype(CJK, size)
    prop = font_manager.FontProperties(family="DejaVu Sans", weight="bold" if size >= 22 else "normal")
    return ImageFont.truetype(font_manager.findfont(prop), size)


def text(draw, x, y, value, size=20, color=WHITE, anchor="lm"):
    chinese = bool(CJK and any(ord(c) > 255 for c in value))
    draw.text((x, y), value, fill=color, font=font(size, chinese), anchor=anchor,
              stroke_width=int(chinese and size >= 28))


def video_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--output", required=True, type=Path, help="experiment directory")
    parser.add_argument("--video-dir", type=Path, help="destination (default: experiment directory)")
    parser.add_argument("--seed", type=int, default=11, help="training seed")
    parser.add_argument("--fps", type=int, choices=(15, 30), default=15)
    return parser


@dataclass
class Clip:
    env: object
    policy: object
    label: str
    episode: int
    scenario: str = ""
    path: str = ""
    scores: Path | None = None
    trace: Path | None = None

    @property
    def scene(self):
        if self.path:
            return tr("圆形", "Circle") if self.path == "circle" else tr("8 字", "Figure eight")
        return self.scenario or tr(f"初值 {self.episode}", f"Start {self.episode}")


def verify(clip, xyz, ref, steps, score):
    """Match an evaluated episode by key, never by its row number alone."""
    if clip.scores is None:
        return
    if not clip.scores.exists():
        print(f"No evaluation at {clip.scores}, skipping replay verification.", flush=True)
        return
    for index, row in enumerate(read_rows(clip.scores)):
        if int(row["episode_seed"]) != clip.episode or row.get("path", "") != clip.path:
            continue
        metric = "iae_ms" if clip.path else "steady_xyz_mae_m"
        if int(row["steps"]) != steps or not np.isclose(score, float(row[metric]), atol=1e-6, rtol=0):
            raise ValueError(f"Replay disagrees with {clip.scores} at episode {clip.episode}")
        if clip.trace:
            with np.load(clip.trace) as data:
                if clip.path:
                    saved, replay = data["xyz_ref"][index], np.c_[xyz, ref]
                else:
                    saved, replay = data["errors"][index], xyz - ref
                np.testing.assert_allclose(replay, saved, atol=1e-5, rtol=0, err_msg=str(clip.trace))
        return
    raise ValueError(f"Missing episode {clip.episode} in {clip.scores}")


def camera(clip, ref, xyz, step):
    """Project the measured flight and target with the same matrices as TinyRenderer."""
    w, h = VIEW
    if clip.path:
        center, distance, yaw, pitch = [0, 0, 1], 1.78, 0, -53
    else:
        # Ease in after the transient, keeping both vehicle and target in view.
        t = min(1, step / 90)
        distance = max(0.46 + 0.64 * (1 - t*t*(3 - 2*t)), 2.2 * np.linalg.norm(xyz[-1] - ref[step]))
        center = (ref[step] + xyz[-1]) / 2
        yaw, pitch = 32, -38
    view = p.computeViewMatrixFromYawPitchRoll(center, distance, yaw, pitch, 0, 2)
    proj = p.computeProjectionMatrixFOV(48, w / h, .02, 10)
    pixels = p.getCameraImage(w, h, view, proj, renderer=p.ER_TINY_RENDERER,
                              physicsClientId=clip.env.CLIENT)[2]
    img = Image.fromarray(np.asarray(pixels, dtype=np.uint8).reshape(h, w, 4)).convert("RGB")
    draw = ImageDraw.Draw(img)
    matrix = np.array(proj).reshape(4, 4).T @ np.array(view).reshape(4, 4).T

    def project(points):
        z = np.c_[points, np.ones(len(points))] @ matrix.T
        return list(map(tuple, ((z[:, :2] / z[:, 3:]) * [w/2, -h/2] + [w/2, h/2]).astype(int)))

    target = project(ref)
    if clip.path:
        for i in range(0, len(ref)-1, 6):
            draw.line(target[i:i+4], fill="#C15615", width=3)
    x, y = target[step]
    draw.ellipse((x-10, y-10, x+10, y+10), outline="#D65F12", width=3)
    path = project(xyz)
    draw.line(path, fill="#007463", width=3)
    x, y = path[-1]
    draw.ellipse((x-4, y-4, x+4, y+4), fill="#007463", outline="white", width=1)
    return img


def chart(draw, clip, xyz, ref, errors, step):
    if clip.path:
        text(draw, 860, 160, tr("水平轨迹", "Horizontal flight"), 24)
        text(draw, 1212, 160, "XY   /   m", 17, MUTED, "rm")
        for offset in range(-120, 121, 60):
            draw.line((902, 328+offset, 1170, 328+offset), LINE)
            draw.line((1036+offset, 194, 1036+offset, 462), LINE)
        for points, color in ((ref, GOLD), (xyz, MINT)):
            xy = list(map(tuple, (points[:, :2] * [240, -240] + [1036, 328]).astype(int)))
            draw.line(xy, color, 3)
            x, y = xy[step]
            draw.ellipse((x-6, y-6, x+6, y+6), fill=color, outline=INK)
        return
    text(draw, 860, 160, tr("到目标的距离", "Target distance"), 24)
    text(draw, 1212, 160, "cm", 18, MUTED, "rm")
    top = max(40, 10 * np.ceil(errors.max() * 10))
    left, right, base = 902, 1206, 416
    draw.rectangle((left + 228, 205, right, base), fill="#1E4653")
    for cm in (0, 10, 20, top):
        y = base - int(210 * cm / top)
        text(draw, left-12, y, str(int(cm)), 16, MUTED, "rm")
        draw.line((left, y, right, y), GOLD if cm == 10 else LINE, 2)
    for sec in range(0, 9, 2):
        text(draw, left + sec*38, 438, f"{sec}s", 15, MUTED, "mm")
    points = [(left + i * 304 / (len(ref)-1), base-int(e * 21000 / top))
              for i, e in enumerate(errors)]
    draw.line(points, MINT, 3)
    x, y = points[-1]
    draw.ellipse((x-5, y-5, x+5, y+5), fill=MINT)
    text(draw, 860, 473, tr("末 2 秒每步需在 10 cm 内", "Final 2 s must stay within 10 cm"), 17, GOLD)


def frame(clip, title, index, count, seed, ref, xyz, failed_at):
    step, horizon = len(xyz)-1, len(ref)-1
    seconds = step / clip.env.CTRL_FREQ
    errors = np.linalg.norm(xyz - ref[:step+1], axis=1)
    img = Image.new("RGB", SIZE, INK)
    draw = ImageDraw.Draw(img)
    text(draw, 36, 33, f"CF2X     /     PYBULLET     +     {title}", 18, MINT)
    text(draw, 36, 79, f"{clip.scene}    /    {clip.label}", 34)
    text(draw, 1244, 38, f"{index:02d}   /   {count:02d}", 19, MUTED, "rm")
    text(draw, 1244, 80, f"{seconds:4.2f}  /  8.00 s", 26, WHITE, "rm")
    img.paste(camera(clip, ref, xyz, step), (36, 120))
    draw.rounded_rectangle((828, 120, 1244, 632), 16, fill=PANEL)
    chart(draw, clip, xyz, ref, errors, step)
    draw.line((858, 495, 1214, 495), LINE, 2)
    text(draw, 860, 533, tr("三维误差", "3D error"), 20, MUTED)
    text(draw, 1212, 533, f"{100*errors[-1]:.2f} cm", 26, MINT, "rm")
    if clip.path:
        label, value = tr("累计误差积分", "Integrated error"), f"{errors[1:].sum()/clip.env.CTRL_FREQ:.4f} m·s"
    else:
        label, value = tr("当前高度", "Altitude"), f"{xyz[-1, 2]:.3f} m"
    text(draw, 860, 589, label, 20, MUTED)
    text(draw, 1212, 589, value, 26, WHITE, "rm")
    draw.line((36, 648, 1244, 648), LINE, 4)
    draw.line((36, 648, 36+int(1208*step/horizon), 648), MINT, 4)
    if clip.scenario:
        c = clip.env.conditions
        info = tr("质量", "Mass") + f"  {c['mass_kg']*1000:.2f} g     /     "
        info += tr("基础风力", "Base wind") + f"  {c['wind_n']*1000:.2f} mN"
    else:
        info = tr("橙色为目标，绿色为实际航迹", "Orange target   /   Green flight path")
    text(draw, 36, 682, info, 19)
    text(draw, 1244, 682, f"TEST   {clip.episode}      /      TRAIN   {seed}      /      30 Hz", 17, MUTED, "rm")
    if failed_at:
        draw.rectangle((36, 570, 804, 632), fill=INK)
        msg = tr("提前终止，保持末位置", "Terminated, last position held")
        text(draw, 60, 600, f"{failed_at/clip.env.CTRL_FREQ:.2f} s     {msg}", 22, GOLD)
    return img


def replay(clip, fps, emit):
    env, policy = clip.env, clip.policy
    horizon = env.CTRL_FREQ * env.EPISODE_LEN_SEC
    obs, _ = env.reset(seed=clip.episode, options={"path": clip.path} if clip.path else None)
    if isinstance(policy, PIDPolicy):
        policy.reset()
    if clip.path:
        ref = env.tables[clip.path][(env.start + np.arange(horizon+1)) % horizon, :3]
    else:
        ref = np.tile(env.TARGET_POS, (horizon+1, 1))
    xyz = np.empty_like(ref, dtype=float)
    xyz[0] = env.pos[0]
    failed_at = None
    for step in range(1, horizon+1):
        if failed_at is None:
            action, _ = policy.predict(obs, deterministic=True)
            obs, _, failed, _, _ = env.step(action)
            if failed:
                failed_at = step
        xyz[step] = env.pos[0]
        if step % (env.CTRL_FREQ // fps) == 0:
            emit(ref, xyz[:step+1], failed_at)
    err = xyz - ref
    if clip.path:
        score = np.linalg.norm(err[1:], axis=1).sum() / env.CTRL_FREQ
        passed = failed_at is None
    else:
        tail = err[-2*env.CTRL_FREQ:]
        score = np.abs(tail).mean()
        passed = failed_at is None and np.linalg.norm(tail, axis=1).max() <= .10
    verify(clip, xyz, ref, failed_at or horizon, score)
    return score, passed


def summary(title, clips, scores):
    img = Image.new("RGB", SIZE, INK)
    draw = ImageDraw.Draw(img)
    tracking = bool(clips[0].path)
    text(draw, 50, 48, f"CF2X     /     {title}", 20, MINT)
    text(draw, 50, 110, tr("回放结果", "Replay results"), 38)
    text(draw, 1230, 110, "IAE   /   m·s" if tracking else "Steady XYZ MAE   /   cm", 24, WHITE, "rm")
    for i, (clip, (value, passed)) in enumerate(zip(clips, scores)):
        y = 182 + 58*i
        if i % 2 == 0:
            draw.rectangle((48, y-27, 1232, y+27), PANEL)
        text(draw, 68, y, f"{i+1:02d}", 18, MUTED)
        text(draw, 150, y, clip.scene, 21)
        text(draw, 442, y, clip.label, 21)
        text(draw, 991, y, f"{value:.4f}" if tracking else f"{value*100:.3f}", 24, WHITE, "rm")
        status = tr("完成", "Complete") if tracking else tr("达标", "Pass")
        if not passed:
            status = tr("未完成", "Incomplete") if tracking else tr("未达标", "Miss")
        text(draw, 1208, y, status, 21, MINT if passed else GOLD, "rm")
    text(draw, 50, 674, tr("每行对应一个回放回合，数值越低越好。", "One replay per row. Lower error is better."), 19, MUTED)
    return img


def render_movie(args, name, title, clips):
    """Replace final files only after simulation, replay checks and encoding succeed."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError("Install FFmpeg with libx264 support to record the simulation.")
    torch.set_num_threads(1)
    dest = args.video_dir or args.output
    dest.mkdir(parents=True, exist_ok=True)
    video = dest / f"{name}.mp4"
    preview = dest / ("preview.png" if name == "tracking" else f"{name}_preview.png")
    with TemporaryDirectory(dir=dest) as tmp:
        target = Path(tmp) / video.name
        cmd = ["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", "%dx%d" % SIZE, "-framerate", str(args.fps), "-i", "-", "-an",
               "-c:v", "libx264", "-threads", "2", "-pix_fmt", "yuv420p", "-crf", "18",
               "-movflags", "+faststart", str(target)]
        scores = []
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            for number, clip in enumerate(clips, 1):
                def emit(ref, xyz, failed_at):
                    img = frame(clip, title, number, len(clips), args.seed, ref, xyz, failed_at)
                    proc.stdin.write(img.tobytes())
                    if number == 1 and len(xyz)-1 == 5 * clip.env.CTRL_FREQ:
                        img.save(Path(tmp) / preview.name)

                scores.append(replay(clip, args.fps, emit))
                score, passed = scores[-1]
                metric = "IAE (m·s)" if clip.path else "steady XYZ MAE (m)"
                print(clip.scene, clip.label, f"{metric}={score:.6f}", f"passed={passed}", flush=True)
            final = summary(title, clips, scores).tobytes()
            for _ in range(6 * args.fps):
                proc.stdin.write(final)
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, cmd)
        target.replace(video)
        (Path(tmp) / preview.name).replace(preview)
    print(video)
