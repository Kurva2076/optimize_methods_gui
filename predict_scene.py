#!/usr/bin/env python3
"""Предсказание модели из hpo_pointnet.py на целой сцене (для 3D-превью в ML Studio).

Сцена покрывается сеткой кругов того же радиуса, что патчи обучения (≈patch_points точек при средней
плотности); круг, где точек больше, делится на случайные группы по patch_points. Признаки — как в
PatchDataset. Вероятности перекрывающихся патчей усредняются.

Выход --out: .npy uint8 [N] — 1 целевой класс, 0 нет, 255 точка не покрыта.

python predict_scene.py --checkpoint runs/ground_xyz/trial_0003/best.pt --scene exports/scene_001_cleaned.npy --out pred.npy
python predict_scene.py --checkpoint … --scene exports/scene_00*.npy --out-dir runs/ground_xyz/pred --tag trial3  (метрики по сценам)
"""
import argparse
import hashlib
import json
import math
import re
import time
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import numpy as np

from hpo_pointnet import (ABOVE_GROUND_THRESHOLD, FEATURE_CHANNELS, LABEL_COL, TARGETS, XY, XYZ,
                          binary_metrics, build_model, ground_grid, grow_circle, hag_at,
                          patch_radius)


def patches(xy, n_points, rng):
    """Индексы точек каждого патча: круги радиуса r по сетке с шагом r√2 (покрывают плоскость).

    Как в обучении (PatchDataset), круг с малым числом точек (край, редкие места) расширяется,
    пока в нём не наберётся n_points; координаты патча делятся на итоговый радиус.
    """
    n = len(xy)
    lo, hi = xy.min(0), xy.max(0)
    r = patch_radius(xy, n_points)
    step = r * math.sqrt(2)
    for cx in np.arange(lo[0], hi[0] + step, step):
        for cy in np.arange(lo[1], hi[1] + step, step):
            d2 = ((xy - (cx, cy)) ** 2).sum(1)
            if not (d2 <= r * r).any():
                continue
            idx, rr = grow_circle(d2, r, min(n_points, n))
            groups = max(1, math.ceil(len(idx) / n_points))
            for g in np.array_split(rng.permutation(idx), groups):
                yield np.sort(g), np.array([cx, cy], dtype=np.float32), rr


def predict(model, arr, features, n_points, seed, device, torch, threshold=0.5):
    """Предсказание по всей сцене: uint8 [N] — 1 целевой класс, 0 нет, 255 точка не покрыта.

    Цель — средняя p(цель) >= threshold (порог из чекпоинта, подобран по Val при обучении).
    """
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
            feat = (p - np.array([center[0], center[1], p[:, 2].min()], dtype=np.float32)) / r
            if ground is not None:
                hag = hag_at(p, *ground)
                feat = np.column_stack((feat, hag / r, hag > ABOVE_GROUND_THRESHOLD))
            f = torch.from_numpy(feat.astype(np.float32)).to(device)
            logits = model(f, f[:, :3].contiguous(), torch.zeros(len(idx), dtype=torch.long, device=device))
            prob[idx] += torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            seen[idx] += 1
            if i % 10 == 0 or i == len(todo):
                print(f"патч {i}/{len(todo)} {time.time() - start:.0f}s", flush=True)
    return np.where(seen > 0, (prob / np.maximum(seen, 1)) >= threshold, 255).astype(np.uint8)


def scene_metrics(pred, arr, target):
    y = np.isin(np.asarray(arr[:, LABEL_COL]), TARGETS[target])
    tp = int(((pred == 1) & y).sum())
    fp = int(((pred == 1) & ~y).sum())
    fn = int(((pred == 0) & y).sum())
    m = binary_metrics(tp, fp, fn, int(((pred != 255) & ~y).sum()))
    m.update(points=len(pred), not_covered=int((pred == 255).sum()))
    return m


def prediction_tag():
    return time.strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:8]


def _validate_tag(tag):
    if (not tag or tag != tag.strip() or tag.endswith(".") or tag.startswith("-")
            or re.search(r'[<>:"/\\|?*\x00-\x1f]', tag)
            or re.fullmatch(r"(?:CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])", tag.split(".")[0], re.I)):
        raise ValueError("Недопустимый тег. Укажите имя без разделителей пути и служебных символов Windows.")


def check_prediction_paths(directory, scenes, tag):
    """Общая предварительная проверка для GUI и запуска из командной строки."""
    _validate_tag(tag)
    report = directory / f"scenes__{tag}.json"
    outputs = [report, *(directory / f"{scene.stem}__{tag}.npy" for scene in scenes)]
    names = set()
    for path in outputs:
        name = path.name.casefold()
        if name in names:
            raise ValueError(f"В списке совпадают имена выходных файлов: {path.name}")
        names.add(name)
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Результат {path.name} уже существует. Выберите другой тег.")
    return report


@contextmanager
def _reserve_prediction(directory, scenes, tag):
    _validate_tag(tag)
    directory.mkdir(parents=True, exist_ok=True)
    # Один тег принадлежит одному процессу даже при разных именах сцен.
    lock = directory / f"scenes__{tag}.lock"
    try:
        lock.touch(exist_ok=False)
    except FileExistsError as error:
        raise FileExistsError(f"Тег {tag} занят другим запуском. Выберите другой тег.") from error
    try:
        # Проверяем занятые имена под блокировкой до импорта PyTorch.
        yield check_prediction_paths(directory, scenes, tag)
    finally:
        lock.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", type=Path, required=True, help="best.pt trial-а")
    ap.add_argument("--scene-list", type=Path, help="JSON со списком путей для длинных команд Windows")
    ap.add_argument("--scene", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, help="одна сцена: файл предсказания .npy")
    ap.add_argument("--out-dir", type=Path, help="много сцен: <out-dir>/<сцена>__<tag>.npy и scenes__<tag>.json с метриками")
    ap.add_argument("--tag", default=prediction_tag(), help="суффикс файлов в --out-dir, например trial12")
    ap.add_argument("--print-target", action="store_true", help="только напечатать целевой класс модели и выйти")
    args = ap.parse_args()
    if args.scene_list:
        args.scene = [Path(p) for p in json.loads(args.scene_list.read_text(encoding="utf-8"))]
    if not args.print_target:
        if not args.scene:
            ap.error("нужен --scene")
        if (args.out is None) == (args.out_dir is None):
            ap.error("нужен ровно один из --out (одна сцена) и --out-dir (много сцен)")
        if args.out is not None and len(args.scene) != 1:
            ap.error("--out — для одной сцены; для нескольких используйте --out-dir")

    if args.print_target or args.out_dir is None:
        _run(args, None)
        return
    try:
        with _reserve_prediction(args.out_dir, args.scene, args.tag) as report:
            _run(args, report)
    except (OSError, ValueError) as error:
        ap.error(str(error))


def _run(args, report):
    import torch
    # weights_only — без исполнения кода; run_info хранит torch.__version__ (TorchVersion), его разрешаем явно.
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    params, info = ck["params"], ck["run_info"]
    if args.print_target:
        print(info["target"])
        return
    features = info.get("features", "xyz")
    n_points = int(info.get("patch_points", 16384))
    seed = int(info.get("seed", 42))
    threshold = float(ck.get("threshold", 0.5))  # у чекпоинтов до версии 6 порога нет
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(params, in_channels=FEATURE_CHANNELS[features]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    rows = []
    for k, scene in enumerate(args.scene, 1):
        arr = np.load(scene, mmap_mode="r", allow_pickle=False)
        out = args.out or args.out_dir / f"{scene.stem}__{args.tag}.npy"
        print(f"=== сцена {k}/{len(args.scene)}: {scene.name}", flush=True)
        # У разных моделей и наборов данных могут совпадать имена сцен и теги.
        pred = predict(model, arr, features, n_points, seed, device, torch, threshold)
        out.parent.mkdir(parents=True, exist_ok=True)
        if args.out is not None:
            np.save(out, pred)
        else:
            with out.open("xb") as stream:
                np.save(stream, pred)
        m = scene_metrics(pred, arr, info["target"])
        print(f"=== F1={m['f1']:.4f} precision={m['precision']:.4f} recall={m['recall']:.4f} "
              f"baseline={m['baseline_f1']:.4f} не покрыто={m['not_covered']} → {out}", flush=True)
        if args.out_dir is not None:
            with scene.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            rows.append(dict(scene=scene.name, path=str(scene.resolve()), sha256=digest, **m))
            # После каждой сцены: прерванная оценка уже видна в ML Studio.
            payload = dict(model=dict(target=info["target"], features=features,
                                      checkpoint=str(args.checkpoint), threshold=threshold),
                           done=k, total=len(args.scene), scenes=rows)
            with report.open("x" if k == 1 else "w", encoding="utf-8") as stream:
                json.dump(payload, stream, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
