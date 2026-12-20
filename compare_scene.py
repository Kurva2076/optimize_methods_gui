"""Оценка трёх правил объединения по исходной поточечной разметке."""

import csv
from fractions import Fraction

import numpy as np

METHODS = (
    ("hierarchy", "Иерархия"),
    ("roofs", "Сравнение на крышах"),
    ("margin", "Запас над порогом"),
)
CLASSES = ((2, "Грунт"), (3, "Растительность"), (6, "Здания"), (7, "Шум"), (9, "Вода"))


def compare_scene(reference, xyz, hits, covered, scores, combine, directory):
    scene = np.load(reference, mmap_mode="r", allow_pickle=False)
    if (
        xyz is None
        or scene.ndim != 2
        or scene.shape[1] < 4
        or not len(scene)
        or len(scene) != len(hits)
        or not np.array_equal(scene[:, 1:4], xyz)
    ):
        raise ValueError(
            "Для сравнения нужны совпадающие XYZ всех точек в исходном порядке."
        )
    raw = scene[:, 0]
    if not (
        np.isfinite(raw).all()
        and np.equal(raw, np.floor(raw)).all()
        and np.all((raw >= 0) & (raw <= 255))
    ):
        raise ValueError("В первом столбце ожидаются целые коды классов от 0 до 255.")
    truth = raw.astype(np.uint8)
    truth[np.isin(truth, [4, 5])] = 3
    truth[truth == 18] = 7
    valid = ~np.isin(truth, [0, 1, 255])
    if not any(np.any(truth == code) for code, _ in CLASSES):
        raise ValueError(
            "В исходной разметке нет ни одного из пяти оцениваемых классов."
        )

    target = np.isin(truth, [code for code, _ in CLASSES])
    total = int(target.sum())
    totals = []
    results = {code: [] for code, _ in CLASSES}
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "comparison.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as out:
        writer = csv.writer(out, delimiter=";")
        writer.writerow(
            ["Способ", "Класс", "Точек в разметке", "TP", "FP", "FN", "IoU", "F1"]
        )
        for key, method in METHODS:
            pred, _ = combine(
                hits, covered, None if key == "hierarchy" else scores, key == "roofs"
            )
            np.save(directory / f"labels_{key}.npy", pred)
            np.save(
                directory / f"classified_{key}.npy",
                np.column_stack((pred, xyz)).astype(np.float32),
            )
            errors = int(np.count_nonzero(target & (pred != truth)))
            totals.append((method, total, total - errors, errors, errors / total))
            for code, name in CLASSES:
                actual = truth == code
                positive = (pred == code) & valid
                support = int(actual.sum())
                tp = int((actual & positive).sum())
                fp = int(positive.sum()) - tp
                fn = support - tp
                union = tp + fp + fn
                iou = Fraction(tp, union) if union else None
                results[code].append(iou)
                writer.writerow(
                    [
                        method,
                        name,
                        support,
                        tp,
                        fp,
                        fn,
                        float(iou) if union else "",
                        2 * tp / (union + tp) if union else "",
                    ]
                )
    lines = [
        "Сравнение по IoU · " + reference.name,
        "Порядок оценок: " + " / ".join(name for _, name in METHODS),
        f"Размечено точек: {valid.sum()} из {len(raw)}. Из них без покрытия: {(valid & ~covered).sum()}.",
    ]
    with (directory / "errors.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.writer(out, delimiter=";")
        writer.writerow(
            ["Способ", "Точек пяти классов", "Верно", "Ошибок", "Доля ошибок"]
        )
        writer.writerows(totals)
    lines.append("Ошибки на точках пяти целевых классов (включая пропуски):")
    for method, count, correct, errors, rate in totals:
        lines.append(
            f"{method} — верно {correct}, ошибок {errors} из {count} ({rate:.2%})"
        )
    for code, name in CLASSES:
        values = results[code]
        if not np.any(truth == code):
            lines.append(f"{name} — в разметке отсутствует")
            continue
        best = max(values)
        leaders = [method for (_, method), v in zip(METHODS, values) if v == best]
        leader = "все три способа поровну" if len(leaders) == 3 else " / ".join(leaders)
        cells = " / ".join(f"{float(v):.2%}" for v in values)
        lines.append(f"{name} — {cells} · {leader}")
    lines.append(
        "Коды разметки 0, 1, 255 исключены. Прочие размеченные классы учитываются при подсчёте ложных срабатываний."
    )
    (directory / "comparison.txt").write_text("\n".join(lines), encoding="utf-8")
