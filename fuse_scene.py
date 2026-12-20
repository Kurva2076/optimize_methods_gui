"""Объединение бинарных PointNet++ в порядке строк одной исходной сцены."""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np

TARGETS = ("noise", "water", "vegetation", "building", "ground")
# Коды выходных групп. Подклассы шума и растительности объединены.
CODES = np.array([7, 9, 3, 6, 2], dtype=np.uint8)


def find_runs(root):
    runs = {}
    for path in root.glob("*/best.json"):
        info = json.loads(path.read_text(encoding="utf-8"))
        target = info["target"]
        if target in runs or target not in TARGETS:
            raise ValueError(f"Лишняя или повторная модель {target}: {path}")
        if not (path.parent / "best_model.pt").is_file():
            raise ValueError(f"Нет весов для {target} в {path.parent}")
        runs[target] = (path.parent, info)
    if set(runs) != set(TARGETS):
        raise ValueError(f"Нужны модели {TARGETS}, найдены {tuple(runs)}")
    return runs


def validate_priority(priority):
    if len(priority) != len(TARGETS) or set(priority) != set(TARGETS):
        raise ValueError("Укажите каждый из пяти классов ровно один раз.")
    return tuple(priority)


def combine(hits, covered, scores=None, roofs=False, *, priority=TARGETS):
    # Столбцы вероятностей и коды классов всегда в исходном порядке.
    order = np.array([TARGETS.index(name) for name in validate_priority(priority)])
    winner = order[hits[:, order].argmax(axis=1)]
    veg, building = TARGETS.index("vegetation"), TARGETS.index("building")
    both = hits[:, veg] & hits[:, building]
    if scores is not None and roofs:
        # Сравниваем только в случае победы одного из двух спорящих классов.
        pair = both & ((winner == veg) | (winner == building))
        winner[pair & (scores[:, building] > scores[:, veg])] = building
        winner[pair & (scores[:, veg] > scores[:, building])] = veg
    elif scores is not None:
        winner = np.where(hits, scores, -np.inf).argmax(axis=1)
    labels = np.where(hits.any(axis=1), CODES[winner], 0).astype(np.uint8)
    # Пропущенный прогноз мог изменить победителя. Консервативно помечаем точку.
    labels[~covered] = 255
    counts = {str(k): int((labels == k).sum()) for k in (0, 2, 3, 6, 7, 9, 255)}
    return labels, {
        "points": len(labels),
        "counts": counts,
        "conflicts": int(((hits.sum(axis=1) > 1) & covered).sum()),
        "vegetation_building": int((both & covered).sum()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", type=Path, help="Каталог прогонов с best_model.pt")
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--scene", type=Path)
    source.add_argument(
        "--from-probs",
        type=Path,
        help="Повторное объединение вероятностей из результата",
    )
    ap.add_argument(
        "--method", choices=["hierarchy", "margin", "roofs"], default="hierarchy"
    )
    ap.add_argument("--priority", nargs=5, choices=TARGETS, default=TARGETS)
    ap.add_argument("--thresholds", type=Path, help='JSON, например {"noise": 0.32}')
    ap.add_argument("--out", type=Path, required=True, help="Итоговый .npz")
    ap.add_argument(
        "--classified-scene",
        type=Path,
        help="Копия [итоговый класс, x, y, z] для 3D-превью",
    )
    ap.add_argument(
        "--compare-reference",
        type=Path,
        help="Исходная сцена [класс, x, y, z, ...] для сравнения трёх способов",
    )
    args = ap.parse_args()
    rule = partial(combine, priority=validate_priority(args.priority))
    if args.out.suffix != ".npz":
        ap.error("--out должен оканчиваться на .npz")
    outputs = [args.out] + ([args.classified_scene] if args.classified_scene else [])
    if args.classified_scene and args.classified_scene.suffix != ".npy":
        ap.error("Для облака в 3D нужно расширение .npy")
    if any(
        path.resolve() == (args.scene or args.from_probs).resolve() for path in outputs
    ):
        ap.error("Выходные файлы должны отличаться от входного")
    if args.compare_reference and any(
        path.resolve() == args.compare_reference.resolve() for path in outputs
    ):
        ap.error("Выходные файлы должны отличаться от исходной разметки")
    xyz = None
    overrides = (
        json.loads(args.thresholds.read_text(encoding="utf-8"))
        if args.thresholds
        else {}
    )
    if not isinstance(overrides, dict) or set(overrides) - set(TARGETS):
        ap.error("Ожидается JSON-объект с именами классов и порогами")
    if args.from_probs:
        with np.load(args.from_probs, allow_pickle=False) as saved:
            if tuple(saved["targets"]) != TARGETS:
                ap.error("Неверный порядок столбцов вероятностей")
            xyz = saved.get("xyz", None)
            probs = saved["probabilities"]
            thresholds = saved["thresholds"]
            scene_name = str(saved["source"])
    else:
        if args.models is None:
            ap.error("Для исходной сцены нужен --models")
        runs = find_runs(args.models)
        import torch

        from fusion_inference import predict_probabilities
        from hpo_pointnet import FEATURE_CHANNELS, build_model

        scene_name = str(args.scene)
        scene = np.load(args.scene, mmap_mode="r", allow_pickle=False)
        if (
            scene.ndim != 2
            or scene.shape[1] < 4
            or not len(scene)
            or not np.isfinite(scene[:, 1:4]).all()
        ):
            ap.error(
                "Ожидается непустая сцена [метка, x, y, z, ...] с конечными координатами"
            )
        xyz = scene[:, 1:4]
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        probs = np.empty((len(scene), len(TARGETS)), dtype=np.float32)
        thresholds = []
        for i, target in enumerate(TARGETS):
            print(f"Модель {i + 1}/{len(TARGETS)}: {target}", flush=True)
            checkpoint = runs[target][0] / "best_model.pt"
            with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
                ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
            info = ck["run_info"]
            if info["target"] != target:
                raise ValueError(f"Цель чекпоинта не совпадает: {checkpoint}")
            thresholds.append(ck.get("threshold", 0.5))
            features = info.get("features", "xyz")
            model = build_model(
                ck["params"], in_channels=FEATURE_CHANNELS[features]
            ).to(device)
            model.load_state_dict(ck["model"])
            model.eval()
            probs[:, i] = predict_probabilities(
                model,
                scene,
                features,
                int(info["patch_points"]),
                int(info["seed"]),
                device,
                torch,
            )
            del model
    thresholds = np.asarray(thresholds, dtype=np.float32).copy()
    if (
        thresholds.shape != (len(TARGETS),)
        or probs.ndim != 2
        or probs.shape[1] != len(TARGETS)
    ):
        ap.error("Неверная размерность вероятностей или порогов")
    for name, value in overrides.items():
        thresholds[TARGETS.index(name)] = float(value)
    if not ((thresholds >= 0) & (thresholds < 1)).all():
        ap.error("Все пороги должны быть в [0, 1)")
    if np.isinf(probs).any() or ((probs < 0) | (probs > 1)).any():
        ap.error("Значения вероятностей должны быть в [0, 1] или NaN")
    hits = probs >= thresholds
    covered = np.isfinite(probs).all(axis=1)
    scores = (
        None
        if args.method == "hierarchy" and not args.compare_reference
        else (probs - thresholds) / (1 - thresholds)
    )
    if args.classified_scene and xyz is None:
        ap.error("В файле вероятностей нет координат для 3D.")
    if args.compare_reference:
        from compare_scene import compare_scene

        compare_scene(
            args.compare_reference, xyz, hits, covered, scores, rule, args.out.parent
        )
    labels, stats = rule(
        hits,
        covered,
        None if args.method == "hierarchy" else scores,
        args.method == "roofs",
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    extra = {}
    if xyz is not None:
        if xyz.shape != (len(labels), 3) or not np.isfinite(xyz).all():
            ap.error("Координаты в файле не соответствуют прогнозам")
        extra["xyz"] = xyz
        if args.classified_scene:
            args.classified_scene.parent.mkdir(parents=True, exist_ok=True)
            cloud = np.empty((len(labels), 4), dtype="<f4")
            cloud[:, 0], cloud[:, 1:] = labels, xyz
            np.save(args.classified_scene, cloud)
    np.savez_compressed(
        args.out,
        **extra,
        labels=labels,
        targets=TARGETS,
        codes=CODES,
        method=args.method,
        source=scene_name,
        probabilities=probs,
        thresholds=thresholds,
        priority=args.priority,
    )
    args.out.with_suffix(".json").write_text(
        json.dumps(
            dict(
                stats,
                source=scene_name,
                method=args.method,
                priority=args.priority,
                thresholds=dict(zip(TARGETS, thresholds.tolist())),
            ),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
