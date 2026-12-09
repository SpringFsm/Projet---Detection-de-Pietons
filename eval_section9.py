import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import yaml


def get_val_images(data_yaml: Path, limit: int) -> list[Path]:
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    val_entry = Path(cfg["val"])
    if val_entry.suffix == ".txt":
        paths = [
            Path(line.strip())
            for line in val_entry.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        exts = {".jpg", ".jpeg", ".png", ".bmp"}
        paths = sorted(p for p in val_entry.rglob("*") if p.suffix.lower() in exts)
    if not paths:
        raise FileNotFoundError(f"Aucune image trouvée pour val depuis : {val_entry}")
    return paths[:limit]


def measure_latency_batch1(model, val_images: list[Path], imgsz: int, device: str) -> dict:
    # Warm-up sur 5 images pour stabiliser les caches/threads
    for img_path in val_images[: min(5, len(val_images))]:
        model.predict(source=str(img_path), imgsz=imgsz, batch=1, device=device, verbose=False)

    latencies_ms = []
    for img_path in val_images:
        t0 = time.perf_counter()
        model.predict(source=str(img_path), imgsz=imgsz, batch=1, device=device, verbose=False)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "n_images": int(len(arr)),
        "latency_mean_ms": round(mean_ms, 2),
        "latency_median_ms": round(float(np.median(arr)), 2),
        "latency_p95_ms": round(float(np.percentile(arr, 95)), 2),
        "fps_batch1": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
    }


def evaluate_runs(data_yaml: Path, runs_cfg: list[dict], out_dir: Path, max_latency_images: int) -> list[dict]:
    from ultralytics import YOLO

    if not data_yaml.exists():
        raise FileNotFoundError(f"Fichier YAML introuvable : {data_yaml}")

    out_dir.mkdir(parents=True, exist_ok=True)
    val_images = get_val_images(data_yaml, max_latency_images)

    summary_rows = []
    for cfg in runs_cfg:
        run_label = cfg["name"]
        weights_path = Path(cfg["weights"])
        imgsz = int(cfg["imgsz"])
        device = cfg.get("device", "cpu")

        if not weights_path.exists():
            print(f"[Attention] Checkpoint introuvable pour '{run_label}' : {weights_path} (run ignoré)")
            continue

        model = YOLO(str(weights_path))
        val_res = model.val(
            data=str(data_yaml),
            split="val",
            imgsz=imgsz,
            batch=1,
            device=device,
            verbose=False,
        )

        # Ultralytics expose les métriques box dans val_res.box :
        # map50 -> AP50 ; map75 -> AP75 ; map -> mAP50-95 (AP)
        ap50 = float(getattr(val_res.box, "map50", 0.0))
        ap75 = float(getattr(val_res.box, "map75", 0.0))
        ap_50_95 = float(getattr(val_res.box, "map", 0.0))
        precision = float(getattr(val_res.box, "mp", 0.0))
        recall = float(getattr(val_res.box, "mr", 0.0))

        lat = measure_latency_batch1(model, val_images, imgsz=imgsz, device=device)

        row = {
            "run": run_label,
            "weights": str(weights_path.resolve()),
            "imgsz": imgsz,
            "device": device,
            "AP50": round(ap50, 4),
            "AP75": round(ap75, 4),
            "AP_50_95": round(ap_50_95, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            **lat,
        }
        summary_rows.append(row)
        print(
            f"[{run_label}] imgsz={imgsz} | AP50={row['AP50']} | AP75={row['AP75']} | AP(50-95)={row['AP_50_95']} "
            f"| Latence(b=1)={row['latency_mean_ms']} ms ({row['fps_batch1']} FPS)"
        )

    if not summary_rows:
        raise RuntimeError("Aucun checkpoint valide n'a pu être évalué. Vérifie les chemins dans main().")

    json_path = out_dir / "section9_metrics.json"
    csv_path = out_dir / "section9_metrics.csv"
    json_path.write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"Résultats enregistrés dans : {json_path} et {csv_path}")
    return summary_rows


def parse_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--max-latency-images", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    args, _ = parser.parse_known_args()
    return args


def main():
    cli = parse_args()

    # --- Configuration directe des runs à comparer (Partie 9) ---
    data_yaml = cli.data or Path("yolo_export/mot15_pedestrian.yaml")
    device = cli.device or "cpu"
    max_latency_images = cli.max_latency_images or 100
    out_dir = cli.out_dir or Path("runs/eval_section9")

    runs_cfg = [
        {
            "name": "initial",
            "weights": Path("runs/detect/runs/mot15_pedestrian/initial_seed42/weights/best.pt"),
            "imgsz": 640,
            "device": device,
        },
        {
            "name": "modified",
            "weights": Path("runs/detect/runs/mot15_pedestrian/modified_seed42/weights/best.pt"),
            "imgsz": 800,
            "device": device,
        },
    ]

    evaluate_runs(
        data_yaml=data_yaml,
        runs_cfg=runs_cfg,
        out_dir=out_dir,
        max_latency_images=max_latency_images,
    )


if __name__ == "__main__":
    main()