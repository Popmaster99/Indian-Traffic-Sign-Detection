from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
BEST = {"yolo26": "weights/best.pt", "rfdetr": "checkpoint_best_total.pth"}
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache" / "ultralytics"))
os.environ.setdefault("RF_HOME", str(ROOT / ".cache" / "rfdetr"))
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))


def model_options(parser, default=None):
    parser.add_argument("--model", required=default is None, default=default, choices=BEST)
    parser.add_argument("--weights", type=Path, help="Local checkpoint for the selected architecture")
    parser.add_argument("--device", help="cpu or GPU index, e.g. 0 (automatic by default)")
    parser.add_argument("--imgsz", type=int, help="Square input size, multiple of 32 (default: model native)")


def device_for(device):
    if device is None:
        import torch
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if device.isdigit():
        return f"cuda:{device}"
    if device == "cpu" or (device.startswith("cuda:") and device[5:].isdigit()):
        return device
    raise ValueError("Use cpu or a single GPU index.")


def checkpoint(model, weights=None, runs=RUNS):
    if weights is None:
        candidates = (runs / model).glob("*/" + BEST[model])
        weights = max(candidates, key=lambda p: p.stat().st_mtime_ns, default=None)
        if weights is None:
            raise FileNotFoundError(f"No trained {model} checkpoint. Run python train.py --model {model} first.")
    path = Path(weights).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix.lower() != Path(BEST[model]).suffix:
        raise ValueError(f"Expected {Path(BEST[model]).suffix} for {model}")
    return path


def load_yolo(weights):
    from ultralytics import YOLO
    model = YOLO(str(weights), task="detect")
    config = model.model.yaml
    if model.task != "detect" or "yolo26" not in Path(config.get("yaml_file", "")).name.lower():
        raise ValueError("Use a YOLO26 detection checkpoint.")
    return model


def yolo_replay(predictor, image):
    import torch
    stream = torch.cuda.Stream(device=image.device)
    current = torch.cuda.current_stream(image.device)
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        fixed = image.clone()
        for _ in range(3):
            predictor.inference(fixed)
    current.wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = predictor.inference(fixed)

    def replay(batch):
        fixed.copy_(batch)
        graph.replay()
        return output

    return replay


def detector(args):
    path = checkpoint(args.model, args.weights)
    print(f"Loading {args.model} from {path}")
    device = device_for(args.device)
    fast = device.startswith("cuda") and not getattr(args, "full_precision", False)
    if args.model == "yolo26":
        model = load_yolo(path)
        predictor = replay = geometry = None

        def prepare_graph(batch):
            nonlocal geometry, replay
            import torch
            geometry, replay = batch.shape, None
            try:
                with torch.cuda.device(batch.device):
                    replay = yolo_replay(predictor, batch)
            except RuntimeError as exc:
                print(f"YOLO CUDA graph unavailable: {exc}", flush=True)

        def predict(frame):
            nonlocal predictor, replay, geometry
            if predictor is None:
                result = model.predict(frame, imgsz=args.imgsz or 640, conf=args.conf,
                                       device=device, quantize=16 if fast else None, verbose=False)[0]
                predictor = model.predictor
                if fast:
                    import torch
                    with torch.inference_mode():
                        prepare_graph(predictor.preprocess([frame]))
            else:
                import torch
                with torch.inference_mode():
                    predictor.args.conf = args.conf
                    batch = predictor.preprocess([frame])
                    if fast and geometry != batch.shape:
                        prepare_graph(batch)
                    output = (replay or predictor.inference)(batch)
                    result = predictor.postprocess(output, batch, [frame])[0]
            for x1, y1, x2, y2, score, index in result.boxes.data.cpu().tolist():
                yield result.names[int(index)], score, (x1, y1, x2, y2)
    else:
        import cv2
        from rfdetr import RFDETR
        model = RFDETR.from_checkpoint(str(path), device=device)
        shape = (args.imgsz, args.imgsz) if args.imgsz else None
        if fast and shape is None:
            import torch
            import warnings
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", torch.jit.TracerWarning)
                    model = model.inference(dtype="float16", compile_backend="cudagraph")
            except (RuntimeError, ValueError, TypeError, AttributeError) as exc:
                print(f"CUDA graph unavailable, using standard inference: {exc}", flush=True)

        target = None
        if fast and not getattr(args, "headless", False) and hasattr(model, "runtime_info"):
            target = shape or model.runtime_info["default_shape"]
        small = rgb = None

        def predict(frame):
            nonlocal small, rgb
            height, width = frame.shape[:2]
            if target and height * width > target[0] * target[1]:
                small = cv2.resize(frame, (target[1], target[0]), dst=small)
                frame = small
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB, dst=rgb)
            result = model.predict(rgb, threshold=args.conf, shape=shape, include_source_image=False)
            if frame is small:
                result.xyxy *= [width / target[1], height / target[0]] * 2
            for label, score, box in zip(result.data["class_name"], result.confidence, result.xyxy):
                yield str(label), float(score), box
    return predict
