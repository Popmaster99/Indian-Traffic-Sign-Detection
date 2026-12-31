import argparse
from datetime import datetime
from pathlib import Path
import yaml

from detectors import ROOT, RUNS, BEST, checkpoint, device_for, load_yolo, model_options


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune either detector on the same YOLO-format dataset.")
    if (ROOT / "kaggle_collect.py").is_file():
        parser.add_argument("--collect-only", action="store_true", help="Never launch a local training run")
    model_options(parser)
    parser.add_argument("--size", choices=["nano", "small", "medium", "large"], default="nano")
    parser.add_argument("--data", type=Path, default=ROOT / "data.yaml")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--project", type=Path, default=RUNS)
    parser.add_argument("--name", help="New run folder (default: size and timestamp)")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--scratch", action="store_true", help="Initialize randomly without downloading weights")
    args = parser.parse_args()
    if args.scratch and args.weights:
        parser.error("Choose either --weights or --scratch.")
    if args.imgsz is not None and (args.imgsz <= 0 or args.imgsz % 32):
        parser.error("--imgsz must be a positive multiple of 32.")
    if min(args.batch, args.epochs) < 1 or args.workers < 0:
        parser.error("Invalid batch, epochs or worker count.")
    return args


def train(args):
    data = args.data.expanduser().resolve()
    config = yaml.safe_load(data.read_text(encoding="utf-8"))
    root = (data.parent / config.get("path", ".")).resolve()
    for split in ("train", "val"):
        if not (root / config[split]).is_dir():
            raise FileNotFoundError(root / config[split])
    if args.model == "rfdetr" and data != root / "data.yaml":
        raise ValueError("RF-DETR requires data.yaml at the dataset root.")
    if (args.model == "rfdetr" and (ROOT / "kaggle_collect.py").is_file()
            and (ROOT / ".cache/kg-training/kernel-metadata.json").is_file()):
        from kaggle_collect import collect_if_queued
        if collect_if_queued(args, data):
            return
    if getattr(args, "collect_only", False):
        raise RuntimeError("No matching Kaggle job. Local training disabled.")
    weights = checkpoint(args.model, args.weights) if args.weights else None
    device = device_for(args.device)
    name = args.name or f"{args.size}-{datetime.now():%Y%m%d-%H%M%S}"
    if name in (".", "..") or Path(name).name != name:
        raise ValueError("Use a single directory name for --name.")
    run = args.project.resolve() / args.model / name
    run.mkdir(parents=True, exist_ok=False)
    if args.model == "yolo26":
        suffix = "yaml" if args.scratch else "pt"
        model = load_yolo(weights or f"yolo26{args.size[0]}.{suffix}")
        config["path"] = str(root)
        resolved = run / "dataset.yaml"
        resolved.write_text(yaml.safe_dump(config), encoding="utf-8")
        model.train(data=str(resolved), epochs=args.epochs, batch=args.batch, workers=args.workers,
                    imgsz=args.imgsz or 640, device=device, amp=args.amp, project=str(run.parent),
                    name=run.name, exist_ok=True, fliplr=0, flipud=0, hsv_h=0)
    else:
        import rfdetr
        options = dict(device=device, amp=args.amp, gradient_checkpointing=True)
        if weights:
            model = rfdetr.RFDETR.from_checkpoint(str(weights), **options)
        else:
            if args.scratch:
                options.update(pretrain_weights=None, num_classes=len(config["names"]))
            model = getattr(rfdetr, "RFDETR" + args.size.title())(**options)
        resize = {"resolution": args.imgsz} if args.imgsz else {}
        model.train(dataset_dir=str(root), dataset_file="yolo", output_dir=str(run),
                    epochs=args.epochs, batch_size=args.batch, num_workers=args.workers,
                    grad_accum_steps=max(1, 8 // args.batch), device=device, multi_scale=False,
                    tensorboard=False, aug_config={}, progress_bar=None, **resize)
    print("Best checkpoint", checkpoint(args.model, run / BEST[args.model]))


if __name__ == "__main__":
    train(parse_args())
