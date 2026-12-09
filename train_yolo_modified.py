import argparse
import csv
import json
import os
import shutil
import time
from pathlib import Path

import yaml


def parse_args():
    """
    Script dédié à la modification contrôlée (Section 8 & 9) :
    - Augmentation de la résolution (--imgsz 800) avec letterbox resizing
      pour préserver la morphologie verticale des piétons et mieux capter
      les cibles de petite surface.
    - Ajustement du seuil d'IoU du NMS (--nms-iou) pour tester l'arbitrage
      entre suppression des doublons et conservation de piétons proches.
    - Nom de run distinct (modified_seed42) pour ne jamais écraser initial_seed42.
    """
    parser = argparse.ArgumentParser(
        description="Entraîne YOLO avec letterbox resizing à plus haute résolution et seuil NMS ajustable."
    )
    parser.add_argument(
        "--export-dir",
        type=Path,
        default=Path("yolo_export"),
        help="Dossier contenant labels/ et splits/ produits par export_yolo.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="Modèle ou poids pré-entraînés COCO (ex: yolov8n.pt).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=800,
        help="Résolution cible en letterbox (ex: 800 au lieu de 640).",
    )
    parser.add_argument(
        "--nms-iou",
        type=float,
        default=0.60,
        help="Seuil d'IoU utilisé pour le NMS (ex: 0.60).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=15,
        help="Nombre d'époques souhaitées.",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Taille de batch.",
    )
    parser.add_argument(
        "--max-time-minutes",
        type=float,
        default=25.0,
        help="Budget temps max en minutes (à garder cohérent avec le plafond global de 60 min).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Graine aléatoire imposée par la consigne.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="",
        help="GPU/CPU (ex: 0, cpu, ou vide pour auto-détection).",
    )
    parser.add_argument(
        "--project",
        type=Path,
        default=Path("runs/mot15_pedestrian"),
        help="Dossier racine des runs.",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="modified_seed42",
        help="Nom du dossier de sortie pour cette modification contrôlée.",
    )
    return parser.parse_args()


def link_or_copy(src: Path, dst: Path):
    """Crée un lien symbolique vers l'image, ou copie en repli si nécessaire."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    try:
        os.symlink(src.resolve(), dst)
    except (OSError, NotImplementedError):
        shutil.copy2(src.resolve(), dst)


def prepare_yolo_dataset(export_dir: Path) -> Path:
    """
    Réutilise les splits et labels exportés en Partie I et crée la passerelle
    yolo_export/images/<split>/<sequence>/ ainsi que mot15_pedestrian.yaml.
    """
    splits_dir = export_dir / "splits"
    labels_dir = export_dir / "labels"
    images_root = export_dir / "images"

    if not splits_dir.exists() or not labels_dir.exists():
        raise FileNotFoundError(
            f"Dossiers 'splits' ou 'labels' introuvables dans {export_dir.resolve()}."
        )

    prepared_lists = {}
    for split_name in ("train", "val", "test"):
        src_list_file = splits_dir / f"{split_name}.txt"
        if not src_list_file.exists():
            raise FileNotFoundError(f"Fichier de split manquant : {src_list_file}")

        raw_paths = [
            Path(line.strip())
            for line in src_list_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

        linked_paths = []
        for img_path in raw_paths:
            if not img_path.exists():
                raise FileNotFoundError(f"Image introuvable : {img_path}")
            sequence_name = img_path.parent.parent.name
            linked_img = images_root / split_name / sequence_name / img_path.name
            link_or_copy(img_path, linked_img)
            linked_paths.append(str(linked_img.resolve()))

        out_list_file = splits_dir / f"{split_name}_linked.txt"
        out_list_file.write_text(
            "\n".join(linked_paths) + ("\n" if linked_paths else ""),
            encoding="utf-8",
        )
        prepared_lists[split_name] = str(out_list_file.resolve())

    yaml_path = export_dir / "mot15_pedestrian.yaml"
    dataset_cfg = {
        "path": str(export_dir.resolve()),
        "train": prepared_lists["train"],
        "val": prepared_lists["val"],
        "test": prepared_lists["test"],
        "nc": 1,
        "names": {0: "pedestrian"},
    }
    yaml_path.write_text(yaml.safe_dump(dataset_cfg, sort_keys=False), encoding="utf-8")
    return yaml_path


def count_parameters(torch_model) -> tuple[int, int]:
    """Compte le nombre total de paramètres et de paramètres entraînables."""
    total = sum(p.numel() for p in torch_model.parameters())
    trainable = sum(p.numel() for p in torch_model.parameters() if p.requires_grad)
    return total, trainable


def main():
    args = parse_args()

    try:
        import torch
        import ultralytics
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError("Les paquets 'ultralytics' et 'torch' sont requis.") from exc

    if args.max_time_minutes <= 0 or args.max_time_minutes > 60:
        raise ValueError("Le budget temps doit être compris entre 1 et 60 minutes.")

    yaml_path = prepare_yolo_dataset(args.export_dir)
    model = YOLO(args.model)
    total_params, trainable_params = count_parameters(model.model)

    print("=== Run MODIFIED (Section 8 & 9) ===")
    print(f"Modèle / poids      : {args.model}")
    print(f"Résolution (letterbox): {args.imgsz}x{args.imgsz} (rect=False -> letterbox)")
    print(f"Seuil NMS IoU       : {args.nms_iou}")
    print(f"Seed                : {args.seed}")
    print(f"Budget max (min)    : {args.max_time_minutes}")
    print(f"Dossier cible       : {args.project / args.name}")

    start_time = time.perf_counter()
    # Dans Ultralytics, imgsz avec rect=False applique un redimensionnement proportionnel
    # (letterbox) avec padding vers un carré imgsz x imgsz, sans déformer le ratio d'aspect.
    train_results = model.train(
        data=str(yaml_path),
        imgsz=args.imgsz,
        rect=False,
        iou=args.nms_iou,
        epochs=args.epochs,
        batch=args.batch,
        time=args.max_time_minutes / 60.0,
        seed=args.seed,
        deterministic=True,
        device=args.device if args.device else None,
        project=str(args.project),
        name=args.name,
        exist_ok=True,
    )
    elapsed_minutes = (time.perf_counter() - start_time) / 60.0

    save_dir = Path(getattr(train_results, "save_dir", args.project / args.name))
    best_ckpt = save_dir / "weights" / "best.pt"
    last_ckpt = save_dir / "weights" / "last.pt"
    history_csv = save_dir / "results.csv"

    metadata = {
        "ultralytics_version": ultralytics.__version__,
        "torch_version": torch.__version__,
        "weights_init": args.model,
        "dataset_yaml": str(yaml_path.resolve()),
        "imgsz": args.imgsz,
        "letterbox_rect": False,
        "nms_iou": args.nms_iou,
        "epochs_requested": args.epochs,
        "batch_size": args.batch,
        "seed": args.seed,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "elapsed_minutes": round(elapsed_minutes, 3),
        "max_time_minutes_budget": args.max_time_minutes,
        "best_checkpoint": str(best_ckpt.resolve()) if best_ckpt.exists() else None,
        "last_checkpoint": str(last_ckpt.resolve()) if last_ckpt.exists() else None,
        "history_csv": str(history_csv.resolve()) if history_csv.exists() else None,
        "save_dir": str(save_dir.resolve()),
    }

    (save_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    with (save_dir / "run_metadata.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(metadata.keys()))
        writer.writeheader()
        writer.writerow(metadata)

    print("=== Entraînement MODIFIED terminé ===")
    print(f"Durée réelle (min)  : {elapsed_minutes:.2f}")
    print(f"Meilleur checkpoint : {best_ckpt}")
    print(f"Métadonnées         : {save_dir / 'run_metadata.json'}")


if __name__ == "__main__":
    main()