import csv
import json
import time
from pathlib import Path

import numpy as np
from ultralytics import YOLO
import yaml


def get_split_images(data_yaml: Path, split: str, limit: int) -> list[Path]:
  cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
  if split not in cfg:
    raise KeyError(
        f"Le split '{split}' n'est pas défini dans {data_yaml} (clés"
        f" disponibles : {list(cfg.keys())})"
    )
  entry = Path(cfg[split])
  if entry.suffix == ".txt":
    paths = [
        Path(line.strip())
        for line in entry.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
  else:
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    paths = sorted(p for p in entry.rglob("*") if p.suffix.lower() in exts)
  if not paths:
    raise FileNotFoundError(
        f"Aucune image trouvée pour '{split}' depuis : {entry}"
    )
  return paths[:limit]


def measure_latency_batch1(
    model: YOLO, images: list[Path], imgsz: int, device: str
) -> dict:
  for img_path in images[: min(5, len(images))]:
    model.predict(
        source=str(img_path),
        imgsz=imgsz,
        batch=1,
        device=device,
        verbose=False,
    )

  latencies_ms = []
  for img_path in images:
    t0 = time.perf_counter()
    model.predict(
        source=str(img_path),
        imgsz=imgsz,
        batch=1,
        device=device,
        verbose=False,
    )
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


def evaluate_final_test(
    data_yaml: Path,
    weights_path: Path,
    imgsz: int,
    device: str,
    out_dir: Path,
    max_latency_images: int = 100,
    split: str = "test",
) -> dict:
  if not data_yaml.exists():
    raise FileNotFoundError(f"Fichier YAML introuvable : {data_yaml}")
  if not weights_path.exists():
    raise FileNotFoundError(f"Checkpoint introuvable : {weights_path}")

  out_dir.mkdir(parents=True, exist_ok=True)
  model = YOLO(str(weights_path))

  test_res = model.val(
      data=str(data_yaml),
      split=split,
      imgsz=imgsz,
      batch=1,
      device=device,
      verbose=False,
  )

  test_images = get_split_images(data_yaml, split=split, limit=max_latency_images)
  lat = measure_latency_batch1(model, test_images, imgsz=imgsz, device=device)

  row = {
      "run": f"final_{split}_initial",
      "split": split,
      "weights": str(weights_path.resolve()),
      "imgsz": imgsz,
      "device": device,
      "AP50": round(float(getattr(test_res.box, "map50", 0.0)), 4),
      "AP75": round(float(getattr(test_res.box, "map75", 0.0)), 4),
      "AP_50_95": round(float(getattr(test_res.box, "map", 0.0)), 4),
      "precision": round(float(getattr(test_res.box, "mp", 0.0)), 4),
      "recall": round(float(getattr(test_res.box, "mr", 0.0)), 4),
      **lat,
  }

  json_path = out_dir / "section9_final_test.json"
  csv_path = out_dir / "section9_final_test.csv"
  json_path.write_text(json.dumps([row], indent=2), encoding="utf-8")
  with csv_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(row.keys()))
    writer.writeheader()
    writer.writerow(row)

  print(
      f"[{row['run']}] imgsz={imgsz} | AP50={row['AP50']} |"
      f" AP75={row['AP75']} | AP(50-95)={row['AP_50_95']} | P={row['precision']}"
      f" | R={row['recall']} | Latence(b=1)={row['latency_mean_ms']} ms"
      f" ({row['fps_batch1']} FPS)"
  )
  print(f"Résultats enregistrés dans : {json_path} et {csv_path}")
  return row


final_test_row = evaluate_final_test(
    data_yaml=Path("yolo_export/mot15_pedestrian.yaml"),
    weights_path=Path(
        "runs/detect/runs/mot15_pedestrian/initial_seed42/weights/best.pt"
    ),
    imgsz=640,
    device="cpu",
    out_dir=Path("runs/eval_section9"),
    max_latency_images=100,
    split="test",
)