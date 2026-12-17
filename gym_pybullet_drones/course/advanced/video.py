"""Replay test episode 2000 through PyBullet, checking positions against saved data."""

import argparse
import subprocess
from pathlib import Path

import numpy as np
import pybullet as p
import torch
from matplotlib.font_manager import FontProperties, findfont
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import PPO

from .env import PATHS, CourseTracking, TrackingPID
from .evaluate import RawAttitudeBC

NAVY, MUTED, TEAL, ORANGE = "#10283F", "#4F6879", "#00786A", "#CB501D"
FONT = {
    size: ImageFont.truetype(
        findfont(FontProperties(family="DejaVu Sans", weight="bold" if size > 21 else "normal")), size
    )
    for size in [15, 18, 22, 29]
}


def xy(point):
    return (int(934 + 231 * point[0]), int(305 - 231 * point[1]))


def frame(env, ref, xyz, step, label, number):
    view = p.computeViewMatrixFromYawPitchRoll([0, 0, 1], 1.92, 0, -55, 0, 2)
    proj = p.computeProjectionMatrixFOV(49, 640 / 480, 0.03, 6)
    pixels = p.getCameraImage(
        640, 480, view, proj, renderer=p.ER_TINY_RENDERER, physicsClientId=env.CLIENT
    )[2]
    img = Image.new("RGB", (1152, 648), "#F4F8FA")
    img.paste(
        Image.fromarray(np.array(pixels, dtype=np.uint8).reshape(480, 640, 4)).convert("RGB"), (32, 105)
    )
    draw = ImageDraw.Draw(img)

    def text(x, y, msg, size=18, color=NAVY):
        draw.text((x, y), msg, font=FONT[size], fill=color)

    def mark(pos, color, r):
        u, v = pos
        draw.ellipse((u - r, v - r, u + r, v + r), fill=color, outline="white", width=2)

    transform = np.array(proj).reshape(4, 4).T @ np.array(view).reshape(4, 4).T

    def project(points):
        z = np.c_[points, np.ones(len(points))] @ transform.T
        return [tuple(t) for t in ((z[:, :2] / z[:, 3:]) * [320, -240] + [352, 345]).astype(int)]

    text(
        32,
        19,
        "CF2X    /    TRAJECTORY TRACKING                                      PYBULLET    /    30 Hz CONTROL",
        15,
        MUTED,
    )
    title = "Circle" if env.path == "circle" else "Figure eight"
    text(32, 49, f"{number:02d}   {title}    /    {label}", 29)
    text(986, 55, f"{step / 30:4.2f} / 8 s", 18, TEAL)
    draw.rectangle((32, 93, 1120, 96), fill="#CCDCE2")
    draw.rectangle((32, 93, 32 + int(1088 * step / 240), 96), fill=TEAL)
    draw.rounded_rectangle((692, 105, 1120, 584), 14, fill="white")
    text(721, 124, "XY projection", 22)
    for i in np.arange(-0.5, 0.51, 0.25):
        draw.line([xy([i, -0.55]), xy([i, 0.55])], fill="#E0E9EE")
        draw.line([xy([-0.55, i]), xy([0.55, i])], fill="#E0E9EE")
    for path, actual in [(list(map(xy, ref)), list(map(xy, xyz))), (project(ref), project(xyz))]:
        for j in range(0, 240, 6):
            draw.line(path[j : j + 4], fill=ORANGE, width=3)
        draw.line(actual, fill=TEAL, width=3)
        mark(path[step], ORANGE, 7)
        mark(actual[-1], TEAL, 5)
    err = np.linalg.norm(xyz - ref[: step + 1], axis=1)
    text(721, 461, "3D error", 18, MUTED)
    text(935, 457, f"{err[-1] * 100:6.2f} cm", 22)
    text(721, 500, "Integrated error", 18, MUTED)
    text(935, 496, f"{err[1:].sum() / 30:.4f} m·s", 22)
    text(721, 541, "Reference", 18, ORANGE)
    text(935, 541, "Flight path", 18, TEAL)
    text(
        32,
        606,
        "Test start 2000    /    Training seed 11 for learned models    /    Real-time playback",
        15,
        MUTED,
    )
    return img


def render(root):
    env = CourseTracking()
    torch.set_num_threads(1)
    command = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        "1152x648",
        "-framerate",
        "15",
        "-i",
        "-",
        "-vcodec",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        "-movflags",
        "+faststart",
        str(root / "tracking.mp4"),
    ]
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
            models = [
                ("PID", "Position + velocity PID", TrackingPID(env)),
                (
                    "BC_raw",
                    "BC with raw attitude",
                    RawAttitudeBC(env, root / "sources/seed_11/initial_model.zip"),
                ),
                (
                    "BC",
                    "BC with turn references",
                    PPO.load(root / "BC/seed_11/initial_model", device="cpu"),
                ),
                ("A", "BC + PPO   /   reward A", PPO.load(root / "A/seed_11/best_model", device="cpu")),
            ]
            for j, path in enumerate(PATHS):
                for k, (group, label, model) in enumerate(models):
                    directory = root / group if group == "PID" else root / group / "seed_11"
                    trace = np.load(directory / "trajectories.npz")["xyz_ref"][j * 100]
                    obs, _ = env.reset(seed=2000, options={"path": path})
                    if group == "PID":
                        model.reset()
                    xyz = [env.pos[0].copy()]
                    for i in range(1, 241):
                        obs, _, failed, _, _ = env.step(model.predict(obs, deterministic=True)[0])
                        xyz.append(env.pos[0].copy())
                        assert not failed and np.max(np.abs(xyz[-1] - trace[i, :3])) < 1e-5
                        if i % 2 == 0:
                            img = frame(env, trace[:, 3:], np.array(xyz), i, label, j * 4 + k + 1)
                            proc.stdin.write(img.tobytes())
                            if i == 150 and group == "PID" and not j:
                                img.save(root / "preview.png")
                    print(path, group, flush=True)
        if proc.returncode:
            raise RuntimeError(proc.returncode)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    render(parser.parse_args().output)
