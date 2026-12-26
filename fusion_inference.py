"""Инференс на патчах исходного проекта с сохранением вероятностей точек."""

import time

import numpy as np

from hpo_pointnet import ABOVE_GROUND_THRESHOLD, XYZ, ground_grid, hag_at
from predict_scene import patches


def predict_probabilities(model, arr, features, n_points, seed, device, torch):
    """Средняя вероятность по патчам в порядке строк сцены. NaN означает отсутствие покрытия."""
    xyz = np.asarray(arr[:, XYZ], dtype=np.float32)
    n = len(xyz)
    ground = ground_grid(xyz) if features == "xyz_hag" else None
    prob = np.zeros(n, dtype=np.float32)
    seen = np.zeros(n, dtype=np.float32)
    todo = list(patches(xyz[:, :2], n_points, np.random.default_rng(seed)))
    print(f"=== {n} точек, {len(todo)} патчей, {features}, {device}", flush=True)
    start = time.time()
    with torch.no_grad():
        for i, (idx, center, r) in enumerate(todo, 1):
            p = xyz[idx]
            feat = (
                p - np.array([center[0], center[1], p[:, 2].min()], dtype=np.float32)
            ) / r
            if ground is not None:
                hag = hag_at(p, *ground)
                feat = np.column_stack((feat, hag / r, hag > ABOVE_GROUND_THRESHOLD))
            f = torch.from_numpy(feat.astype(np.float32)).to(device)
            logits = model(
                f,
                f[:, :3].contiguous(),
                torch.zeros(len(idx), dtype=torch.long, device=device),
            )
            prob[idx] += torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            seen[idx] += 1
            if i % 10 == 0 or i == len(todo):
                print(f"патч {i}/{len(todo)} {time.time() - start:.0f}s", flush=True)
    return np.divide(prob, seen, out=np.full_like(prob, np.nan), where=seen > 0)
