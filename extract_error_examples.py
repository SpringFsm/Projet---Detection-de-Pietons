import argparse
import json
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from ultralytics import YOLO
import yaml


def load_split_samples(data_yaml: Path, split: str = "test") -> list[tuple[Path, np.ndarray]]:
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    if split not in cfg:
        raise KeyError(f"Split '{split}' introuvable dans {data_yaml} (disponibles : {list(cfg.keys())})")

    entry = Path(cfg[split])
    if entry.suffix == ".txt":
        img_paths = [
            Path(line.strip())
            for line in entry.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        exts = {".jpg", ".jpeg", ".png", ".bmp"}
        img_paths = sorted(p for p in entry.rglob("*") if p.suffix.lower() in exts)

    if not img_paths:
        raise FileNotFoundError(f"Aucune image trouvée pour le split '{split}' depuis : {entry}")

    samples = []
    for img_p in img_paths:
        parts = list(img_p.parts)
        if "images" in parts:
            idx = len(parts) - 1 - parts[::-1].index("images")
            parts[idx] = "labels"
            lbl_p = Path(*parts).with_suffix(".txt")
        else:
            lbl_p = img_p.with_suffix(".txt")

        gt_boxes = []
        if lbl_p.exists():
            with Image.open(img_p) as im:
                w, h = im.size
            for line in lbl_p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                _, cx, cy, bw, bh = map(float, line.split()[:5])
                x1 = (cx - bw / 2.0) * w
                y1 = (cy - bh / 2.0) * h
                x2 = (cx + bw / 2.0) * w
                y2 = (cy + bh / 2.0) * h
                gt_boxes.append([x1, y1, x2, y2])

        samples.append((img_p, np.array(gt_boxes, dtype=float).reshape(-1, 4)))
    return samples


def box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=float)

    ax1, ay1, ax2, ay2 = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
    bx1, by1, bx2, by2 = boxes_b[:, 0], boxes_b[:, 1], boxes_b[:, 2], boxes_b[:, 3]

    inter_x1 = np.maximum(ax1, bx1)
    inter_y1 = np.maximum(ay1, by1)
    inter_x2 = np.minimum(ax2, bx2)
    inter_y2 = np.minimum(ay2, by2)

    inter = np.maximum(0.0, inter_x2 - inter_x1) * np.maximum(0.0, inter_y2 - inter_y1)
    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = area_a + area_b - inter
    return np.where(union > 0, inter / union, 0.0)


def collect_error_examples(
    model: YOLO,
    samples: list[tuple[Path, np.ndarray]],
    imgsz: int = 640,
    conf_thresh: float = 0.25,
    iou_match: float = 0.50,
    loc_min_iou: float = 0.15,
    max_per_type: int = 2,
) -> dict[str, list[dict]]:
    examples: dict[str, list[dict]] = {"FP": [], "FN": [], "LOC": []}

    for img_p, gt_boxes in samples:
        if all(len(examples[k]) >= max_per_type for k in examples):
            break

        res = model.predict(source=str(img_p), imgsz=imgsz, conf=conf_thresh, verbose=False)[0]
        if res.boxes is not None and len(res.boxes) > 0:
            pred_boxes = res.boxes.xyxy.cpu().numpy()
            pred_scores = res.boxes.conf.cpu().numpy()
        else:
            pred_boxes = np.zeros((0, 4))
            pred_scores = np.zeros((0,))

        ious = box_iou_matrix(pred_boxes, gt_boxes)
        max_iou_per_pred = ious.max(axis=1) if len(gt_boxes) > 0 else np.zeros(len(pred_boxes))
        max_iou_per_gt = ious.max(axis=0) if len(pred_boxes) > 0 else np.zeros(len(gt_boxes))

        fp_idx = np.where(max_iou_per_pred < loc_min_iou)[0]
        loc_idx = np.where((max_iou_per_pred >= loc_min_iou) & (max_iou_per_pred < iou_match))[0]
        fn_idx = np.where(max_iou_per_gt < iou_match)[0]

        checks = [
            ("FP", len(fp_idx) > 0, int(len(fp_idx))),
            ("FN", len(fn_idx) > 0, int(len(fn_idx))),
            ("LOC", len(loc_idx) > 0, int(len(loc_idx))),
        ]
        for err_type, cond, count in checks:
            if cond and len(examples[err_type]) < max_per_type:
                examples[err_type].append({
                    "img_path": img_p,
                    "gt_boxes": gt_boxes,
                    "pred_boxes": pred_boxes,
                    "pred_scores": pred_scores,
                    "error_count": count,
                })

    return examples


def draw_annotated_image(ax, item: dict, title: str):
    with Image.open(item["img_path"]) as im:
        ax.imshow(im)

    for x1, y1, x2, y2 in item["gt_boxes"]:
        ax.add_patch(
            patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1, linewidth=1.8, edgecolor="lime", facecolor="none"
            )
        )

    for (x1, y1, x2, y2), sc in zip(item["pred_boxes"], item["pred_scores"]):
        ax.add_patch(
            patches.Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                linewidth=1.8,
                edgecolor="red",
                facecolor="none",
                linestyle="--",
            )
        )
        ax.text(
            x1,
            max(0, y1 - 4),
            f"{sc:.2f}",
            color="yellow",
            fontsize=8,
            bbox=dict(boxstyle="round,pad=0.15", fc="black", alpha=0.65),
        )

    ax.set_title(title, fontsize=10)
    ax.axis("off")


def save_error_figures(examples: dict[str, list[dict]], out_dir: Path, split: str, max_per_type: int = 2):
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = {
        "FP": "Faux Positif (FP)",
        "FN": "Faux Négatif (FN)",
        "LOC": "Erreur de localisation (LOC)",
    }

    manifest = []
    # 1. Sauvegarde individuelle de chaque image annotée avec un titre clair
    for err_type, items in examples.items():
        for idx, item in enumerate(items, start=1):
            fig, ax = plt.subplots(figsize=(8, 6))
            title = (
                f"{labels[err_type]} — Exemple {idx} ({split} / {item['img_path'].name})\n"
                f"Vert plein = Vérité terrain | Rouge pointillé = Prédiction (n_err={item['error_count']})"
            )
            draw_annotated_image(ax, item, title)
            out_file = out_dir / f"{err_type.lower()}_{split}_ex{idx}_{item['img_path'].stem}.png"
            fig.savefig(out_file, dpi=180, bbox_inches="tight")
            plt.close(fig)
            manifest.append({
                "type": err_type,
                "example_index": idx,
                "source_image": str(item["img_path"]),
                "saved_figure": str(out_file),
                "error_count": item["error_count"],
            })

    # 2. Sauvegarde d'une figure synthèse (grille 3 x max_per_type)
    types = ["FP", "FN", "LOC"]
    fig, axes = plt.subplots(len(types), max_per_type, figsize=(13, 11.5))
    if max_per_type == 1:
        axes = np.expand_dims(axes, axis=1)

    for row_i, t in enumerate(types):
        for col_i in range(max_per_type):
            ax = axes[row_i, col_i]
            if col_i >= len(examples[t]):
                ax.axis("off")
                continue
            item = examples[t][col_i]
            title = f"{labels[t]} — {item['img_path'].name} (vert=GT, rouge=Pred)"
            draw_annotated_image(ax, item, title)

    fig.suptitle(
        f"Analyse qualitative des erreurs ({split}) — Vert : Vérité terrain | Rouge : Prédictions",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    grid_path = out_dir / f"summary_errors_{split}.png"
    fig.savefig(grid_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    manifest_path = out_dir / f"error_examples_{split}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Figures individuelles et planche synthèse enregistrées dans : {out_dir}")
    print(f"Manifest JSON : {manifest_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Extraction visuelle des erreurs FP / FN / Localisation")
    parser.add_argument("--data", type=Path, default=Path("yolo_export/mot15_pedestrian.yaml"))
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path("runs/detect/runs/mot15_pedestrian/initial_seed42/weights/best.pt"),
    )
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou-match", type=float, default=0.50)
    parser.add_argument("--loc-min-iou", type=float, default=0.15)
    parser.add_argument("--max-per-type", type=int, default=2)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/eval_section9/error_examples"))
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.data.exists():
        raise FileNotFoundError(f"YAML introuvable : {args.data}")
    if not args.weights.exists():
        raise FileNotFoundError(f"Checkpoint introuvable : {args.weights}")

    model = YOLO(str(args.weights))
    samples = load_split_samples(args.data, split=args.split)
    examples = collect_error_examples(
        model=model,
        samples=samples,
        imgsz=args.imgsz,
        conf_thresh=args.conf,
        iou_match=args.iou_match,
        loc_min_iou=args.loc_min_iou,
        max_per_type=args.max_per_type,
    )
    save_error_figures(examples, out_dir=args.out_dir, split=args.split, max_per_type=args.max_per_type)


if __name__ == "__main__":
    main()