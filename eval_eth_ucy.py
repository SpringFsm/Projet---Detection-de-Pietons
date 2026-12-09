import argparse
import json
from pathlib import Path

import cv2
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from ultralytics import YOLO

# Correspondance entre les noms attendus dans l'énoncé et l'arborescence ETH-UCY
SEQ_MAPPING = {
    "ETH": ["eth"],
    "HOTEL": ["hotel"],
    "UNIV": ["university", "univ"],
    "ZARA1": ["zara_01", "zara1"],
    "ZARA2": ["zara_02", "zara2"],
}

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
VID_EXTS = {".avi", ".mp4", ".mov", ".mkv"}


def find_sequence_media(eth_ucy_root: Path, folder_candidates: list[str]):
  """Cherche un dossier contenant des images (priorité à visual_data) ou une vidéo."""
  for cand in folder_candidates:
    seq_dir = eth_ucy_root / cand
    if not seq_dir.exists() or not seq_dir.is_dir():
      continue

    visual_dir = seq_dir / "visual_data"
    search_dirs = [visual_dir] if visual_dir.exists() else [seq_dir]

    for d in search_dirs:
      imgs = sorted(
          p
          for p in d.rglob("*")
          if p.is_file()
          and p.suffix.lower() in IMG_EXTS
          and "raw" not in p.parts
      )
      if imgs:
        return "images", imgs

    vids = sorted(
        p
        for p in seq_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in VID_EXTS
        and "raw" not in p.parts
    )
    if vids:
      return "video", vids[0]

  raise FileNotFoundError(
      f"Aucun média trouvé pour {folder_candidates} dans {eth_ucy_root}"
  )


def sample_frames(
    media_type: str, media_obj, n_samples: int = 3
) -> list[tuple[str, np.ndarray]]:
  """Échantillonne n_samples images réparties sur la séquence."""
  sampled = []
  if media_type == "images":
    total = len(media_obj)
    idxs = np.linspace(0, total - 1, min(n_samples, total), dtype=int)
    for idx in idxs:
      img_path = media_obj[int(idx)]
      with Image.open(img_path) as im:
        sampled.append((img_path.name, np.array(im.convert("RGB"))))
  else:
    cap = cv2.VideoCapture(str(media_obj))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
      cap.release()
      raise RuntimeError(f"Vidéo illisible ou vide : {media_obj}")
    idxs = np.linspace(0, total - 1, min(n_samples, total), dtype=int)
    for idx in idxs:
      cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
      ok, frame_bgr = cap.read()
      if ok:
        sampled.append((
            f"frame_{int(idx):06d}",
            cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB),
        ))
    cap.release()
  return sampled


def run_qualitative_eth_ucy(
    eth_ucy_root: Path,
    weights_path: Path,
    out_dir: Path,
    imgsz: int = 640,
    conf_thresh: float = 0.25,
    n_samples: int = 3,
):
  out_dir.mkdir(parents=True, exist_ok=True)
  model = YOLO(str(weights_path))

  summary_rows = []
  visual_grid = {}

  for display_name, candidates in SEQ_MAPPING.items():
    media_type, media_obj = find_sequence_media(eth_ucy_root, candidates)
    frames = sample_frames(media_type, media_obj, n_samples=n_samples)

    frame_counts = []
    all_scores = []
    seq_vis = []
    res_label = ""

    for frame_name, img_rgb in frames:
      h, w = img_rgb.shape[:2]
      res_label = f"{w}x{h}"

      pred = model.predict(
          source=img_rgb, imgsz=imgsz, conf=conf_thresh, verbose=False
      )[0]
      if pred.boxes is not None and len(pred.boxes) > 0:
        boxes = pred.boxes.xyxy.cpu().numpy()
        scores = pred.boxes.conf.cpu().numpy()
      else:
        boxes = np.zeros((0, 4))
        scores = np.zeros((0,))

      frame_counts.append(len(boxes))
      all_scores.extend(scores.tolist())
      seq_vis.append({
          "frame_name": frame_name,
          "image": img_rgb,
          "boxes": boxes,
          "scores": scores,
      })

    visual_grid[display_name] = seq_vis
    summary_rows.append({
        "sequence": display_name,
        "folders_checked": candidates,
        "resolution": res_label,
        "n_sampled_frames": len(frames),
        "avg_detections_per_frame": round(float(np.mean(frame_counts)), 2),
        "total_detections_sampled": int(np.sum(frame_counts)),
        "mean_confidence": (
            round(float(np.mean(all_scores)), 4) if all_scores else 0.0
        ),
        "max_confidence": (
            round(float(np.max(all_scores)), 4) if all_scores else 0.0
        ),
    })
    print(
        f"[{display_name}] ({candidates[0]}) res={res_label} | "
        f"det/frame={summary_rows[-1]['avg_detections_per_frame']} | "
        f"conf_moy={summary_rows[-1]['mean_confidence']}"
    )

  stats_path = out_dir / "eth_ucy_qualitative_stats.json"
  stats_path.write_text(
      json.dumps(summary_rows, indent=2, ensure_ascii=False), encoding="utf-8"
  )

  fig, axes = plt.subplots(
      len(SEQ_MAPPING), n_samples, figsize=(4.6 * n_samples, 3.2 * len(SEQ_MAPPING))
  )
  if n_samples == 1:
    axes = np.expand_dims(axes, axis=1)

  for r_idx, seq_name in enumerate(SEQ_MAPPING.keys()):
    for c_idx in range(n_samples):
      ax = axes[r_idx, c_idx]
      if c_idx >= len(visual_grid[seq_name]):
        ax.axis("off")
        continue
      item = visual_grid[seq_name][c_idx]
      ax.imshow(item["image"])
      for (x1, y1, x2, y2), sc in zip(item["boxes"], item["scores"]):
        ax.add_patch(
            patches.Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                linewidth=1.5,
                edgecolor="cyan",
                facecolor="none",
            )
        )
        ax.text(
            x1,
            max(0, y1 - 3),
            f"{sc:.2f}",
            color="yellow",
            fontsize=7,
            bbox=dict(boxstyle="round,pad=0.12", fc="black", alpha=0.65),
        )
      ax.set_title(
          f"{seq_name} — {item['frame_name']} ({len(item['boxes'])} dét.)",
          fontsize=8.5,
      )
      ax.axis("off")

  fig.suptitle(
      "Analyse qualitative ETH/UCY (modèle initial, imgsz=640,"
      f" conf>={conf_thresh})",
      fontsize=12,
      fontweight="bold",
  )
  plt.tight_layout()
  grid_path = out_dir / "eth_ucy_qualitative_grid.png"
  fig.savefig(grid_path, dpi=180, bbox_inches="tight")
  plt.close(fig)
  print(f"Statistiques : {stats_path}")
  print(f"Planche visuelle : {grid_path}")


def parse_args():
  parser = argparse.ArgumentParser(
      description="Inférence qualitative ETH/UCY (Partie 10)"
  )
  parser.add_argument("--eth-ucy-root", type=Path, default=Path("ETH-UCY"))
  parser.add_argument(
      "--weights",
      type=Path,
      default=Path(
          "runs/detect/runs/mot15_pedestrian/initial_seed42/weights/best.pt"
      ),
  )
  parser.add_argument(
      "--out-dir", type=Path, default=Path("runs/eval_section10")
  )
  parser.add_argument("--imgsz", type=int, default=640)
  parser.add_argument("--conf", type=float, default=0.25)
  parser.add_argument("--n-samples", type=int, default=3)
  return parser.parse_args()


if __name__ == "__main__":
  args = parse_args()
  run_qualitative_eth_ucy(
      eth_ucy_root=args.eth_ucy_root,
      weights_path=args.weights,
      out_dir=args.out_dir,
      imgsz=args.imgsz,
      conf_thresh=args.conf,
      n_samples=args.n_samples,
  )