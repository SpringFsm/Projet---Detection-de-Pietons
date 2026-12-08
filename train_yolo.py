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
    Pourquoi utiliser argparse ici ?
    Plutôt que de modifier des variables en dur dans le code à chaque essai,
    argparse permet de passer des options en ligne de commande (ex: --model, --imgsz,
    --max-time-minutes, --dry-run). C'est particulièrement utile en Section 8 et 9
    pour lancer le modèle INITIAL puis une MODIFICATION CONTRÔLÉE sans dupliquer
    tout le script, tout en gardant des valeurs par défaut sûres et reproductibles.
    """
    parser = argparse.ArgumentParser(
        description="Prépare le dataset YOLO depuis yolo_export et entraîne le modèle initial."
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
        help="Modèle ou poids pré-entraînés COCO (ex: yolov8n.pt, yolov8s.pt).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Résolution d'entrée (carrée, ex: 640).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
        help="Nombre maximum d'époques.",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Taille de batch pour l'entraînement.",
    )
    parser.add_argument(
        "--max-time-minutes",
        type=float,
        default=45.0,
        help="Budget temps max en minutes (la consigne impose <= 60 min au total).",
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
        help="GPU/CPU (ex: 0, cpu, ou vide pour auto-détection Ultralytics).",
    )
    parser.add_argument(
        "--project",
        type=Path,
        default=Path("runs/mot15_pedestrian"),
        help="Dossier de sortie des runs YOLO.",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="initial_seed42",
        help="Nom de l'expérience.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Prépare uniquement les liens/YAML et vérifie le modèle sans lancer l'entraînement.",
    )
    return parser.parse_args()


def link_or_copy(src: Path, dst: Path):
    """
    Pourquoi créer un lien symbolique (ou copier en repli) ?
    Cela évite de dupliquer lourdement toutes les images .jpg de MOT15 sur le disque,
    tout en permettant de les organiser sous yolo_export/images/<split>/<sequence>/.
    Si l'OS ou le système de fichiers refuse les liens symboliques, on copie le fichier
    en secours pour que le script reste portable.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    try:
        os.symlink(src.resolve(), dst)
    except (OSError, NotImplementedError):
        shutil.copy2(src.resolve(), dst)


def prepare_yolo_dataset(export_dir: Path) -> Path:
    """
    Pourquoi cette étape alors qu'on a déjà les manifests et export_yolo ?
    - Les manifests (.csv) et export_yolo ont déjà nettoyé les données, filtré les frames
      exclues, figé les splits et produit les fichiers de labels (.txt) et listes d'images.
    - En revanche, Ultralytics YOLO retrouve automatiquement le .txt d'une image en
      remplaçant '/images/' par '/labels/' dans le chemin de l'image. Comme les images
      brutes sont dans '.../2DMOT2015/.../img1/', on crée ici une passerelle dans
      yolo_export/images/ ainsi qu'un fichier mot15_pedestrian.yaml pour brancher
      proprement l'export existant sur l'API d'entraînement YOLO.
    """
    splits_dir = export_dir / "splits"
    labels_dir = export_dir / "labels"
    images_root = export_dir / "images"

    if not splits_dir.exists() or not labels_dir.exists():
        raise FileNotFoundError(
            f"Dossiers 'splits' ou 'labels' introuvables dans {export_dir.resolve()}. "
            "Exécute d'abord export_yolo dans ton notebook."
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
        missing_labels = 0
        for img_path in raw_paths:
            if not img_path.exists():
                raise FileNotFoundError(f"Image introuvable : {img_path}")

            # Structure attendue par export_yolo : .../2DMOT2015/<split>/<sequence>/img1/<frame>.jpg
            sequence_name = img_path.parent.parent.name
            linked_img = images_root / split_name / sequence_name / img_path.name
            link_or_copy(img_path, linked_img)
            linked_paths.append(str(linked_img.resolve()))

            expected_label = labels_dir / split_name / sequence_name / f"{img_path.stem}.txt"
            if not expected_label.exists():
                missing_labels += 1

        if missing_labels > 0:
            print(
                f"Attention [{split_name}] : {missing_labels} fichier(s) .txt absent(s) "
                f"sur {len(raw_paths)} image(s)."
            )

        out_list_file = splits_dir / f"{split_name}_linked.txt"
        out_list_file.write_text(
            "\n".join(linked_paths) + ("\n" if linked_paths else ""),
            encoding="utf-8",
        )
        prepared_lists[split_name] = str(out_list_file.resolve())
        print(f"[{split_name}] {len(linked_paths)} images liées -> {out_list_file.name}")

    # mot15_pedestrian.yaml indique à YOLO où trouver train/val/test et qu'il n'y a
    # qu'une seule classe avant-plan (0: pedestrian), conformément à l'export YOLO.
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
    print(f"Fichier YAML généré : {yaml_path.resolve()}")
    return yaml_path


def count_parameters(torch_model) -> tuple[int, int]:
    """
    Pourquoi compter les paramètres ?
    La Section 8 demande d'enregistrer explicitement le nombre de paramètres du modèle
    (en plus de sa version, des poids utilisés et du budget d'entraînement).
    """
    total = sum(p.numel() for p in torch_model.parameters())
    trainable = sum(p.numel() for p in torch_model.parameters() if p.requires_grad)
    return total, trainable


def main():
    """
    Pourquoi séparer l'entraînement dans un script .py hors du notebook ?
    Pour garder le notebook lisible et léger, tout en lançant l'apprentissage réel,
    en respectant les règles de la Section 8 (seed=42, budget <= 60 min, poids COCO
    sans dataset externe) et en sauvegardant automatiquement l'historique, le meilleur
    checkpoint (best.pt) et les métadonnées utiles pour la Section 9.
    """
    args = parse_args()

    try:
        import torch
        import ultralytics
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError(
            "Les paquets 'ultralytics' et 'torch' sont requis pour exécuter ce script."
        ) from exc

    # Sécurité pour respecter la limite stricte de 60 minutes fixée par la Section 8.
    if args.max_time_minutes <= 0 or args.max_time_minutes > 60:
        raise ValueError(
            "La consigne impose un entraînement <= 60 minutes. "
            "Choisis --max-time-minutes entre 1 et 60."
        )

    yaml_path = prepare_yolo_dataset(args.export_dir)

    model = YOLO(args.model)
    total_params, trainable_params = count_parameters(model.model)

    print("=== Informations modèle (Section 8) ===")
    print(f"Ultralytics version : {ultralytics.__version__}")
    print(f"PyTorch version     : {torch.__version__}")
    print(f"Poids / modèle      : {args.model}")
    print(f"Paramètres totaux   : {total_params:,}")
    print(f"Paramètres entraîn. : {trainable_params:,}")
    print(f"Seed                : {args.seed}")
    print(f"Budget max (min)    : {args.max_time_minutes}")

    # --dry-run permet de vérifier les chemins, le YAML et le chargement du modèle
    # avant de mobiliser du temps GPU pour l'entraînement.
    if args.dry_run:
        print("Mode --dry-run actif : préparation terminée sans entraînement.")
        return

    start_time = time.perf_counter()
    train_results = model.train(
        data=str(yaml_path),
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        time=args.max_time_minutes / 60.0,  # Ultralytics attend le budget temps en heures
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

    # On centralise les informations clés du run dans JSON et CSV pour ne rien perdre
    # lors de la comparaison INITIAL vs MODIFIED vs FINAL en Section 9.
    metadata = {
        "ultralytics_version": ultralytics.__version__,
        "torch_version": torch.__version__,
        "weights_init": args.model,
        "dataset_yaml": str(yaml_path.resolve()),
        "imgsz": args.imgsz,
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

    summary_path = save_dir / "run_metadata.json"
    summary_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    summary_csv_path = save_dir / "run_metadata.csv"
    with summary_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(metadata.keys()))
        writer.writeheader()
        writer.writerow(metadata)

    print("=== Entraînement terminé ===")
    print(f"Durée réelle (min)  : {elapsed_minutes:.2f}")
    print(f"Meilleur checkpoint : {best_ckpt}")
    print(f"Historique          : {history_csv}")
    print(f"Métadonnées         : {summary_path}")


if __name__ == "__main__":
    main()