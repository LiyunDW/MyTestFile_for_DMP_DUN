from __future__ import annotations

import argparse
import copy
import csv
import importlib
import os
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

import warnings
warnings.filterwarnings("ignore")

IMAGE_SUFFIXES = {
    ".bmp",
    ".jpg",
    ".jpeg",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="A simplified test script for DMP-DUN."
    )
    parser.add_argument(
        "--model-name",
        "--model_name",
        dest="model_name",
        type=str,
        default="DMP_DUN_plus_4step", # DMP_DUN_plus_4step or  DMP_DUN_plus_2step
        help="Config name under ./configs.",
    )
    parser.add_argument(
        "--cs-ratio",
        "--cs_ratio",
        dest="cs_ratio", # 0.01, 0.04, 0.1, 0.25, 0.5
        type=str,
        default="0.1",
        help="Compressive sensing ratio, for example 0.25 or 0.1.",
    )
    parser.add_argument(
        "--input-path",
        "--input_path",
        dest="input_path",
        type=str,
        default="./datasets/Set11",
        help="A single image or a directory. Directories are scanned recursively.",
    )
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        dest="output_dir",
        type=str,
        default="./simpledmp_results",
        help="Root directory used to save reconstructed images and summaries.",
    )
    parser.add_argument(
        "--checkpoint-path",
        "--checkpoint_path",
        dest="checkpoint_path",
        type=str,
        default=None,
        help="Optional explicit checkpoint path. If omitted, the newest net_*.pt is used.",
    )
    parser.add_argument(
        "--gpu-id",
        "--gpu_id",
        dest="gpu_id",
        type=int,
        default=0,
        help="GPU id. Use -1 to force CPU inference.",
    )
    parser.add_argument(
        "--max-images",
        "--max_images",
        dest="max_images",
        type=int,
        default=None,
        help="Optionally limit how many images are tested.",
    )
    return parser.parse_args()


def normalize_cs_ratio(cs_ratio: str) -> str:
    return format(float(cs_ratio), "g")


def resolve_device(gpu_id: int) -> torch.device:
    if gpu_id < 0:
        return torch.device("cpu")

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    if torch.cuda.is_available():
        torch.backends.cudnn.enabled = True
        torch.backends.cudnn.benchmark = True
        return torch.device("cuda:0")

    print("[WARN] CUDA is unavailable, falling back to CPU.")
    return torch.device("cpu")


def load_cfg(model_name: str, cs_ratio: str) -> dict:
    try:
        cfg_module = importlib.import_module(f"configs.{model_name}")
    except ModuleNotFoundError as exc:
        raise FileNotFoundError(
            f"Cannot find config file for model '{model_name}' under ./configs."
        ) from exc

    return cfg_module.cfg_gen(img_channels=1, cs_ratio=cs_ratio, name=model_name)


def resolve_checkpoint_path(
    model_name: str,
    cs_ratio: str,
    checkpoint_path: str | None,
) -> Path:
    if checkpoint_path is not None:
        path = Path(checkpoint_path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint does not exist: {path}")
        return path.resolve()

    log_dir = Path("save") / model_name / f"C1R{cs_ratio}" / "log"
    if not log_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {log_dir}")

    checkpoints = list(log_dir.glob("net_*_epoch-*.pt"))
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoint file was found under: {log_dir}")

    return max(checkpoints, key=lambda path: path.stat().st_mtime).resolve()


def strip_module_prefix(state_dict: dict) -> dict:
    return {
        key[7:] if key.startswith("module.") else key: value
        for key, value in state_dict.items()
    }


def load_state_dict(model: torch.nn.Module, checkpoint_path: Path) -> None:
    state_dict = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(state_dict, dict) and "state_dict" in state_dict and isinstance(
        state_dict["state_dict"], dict
    ):
        state_dict = state_dict["state_dict"]

    candidate_state_dicts = [state_dict, strip_module_prefix(state_dict)]
    for candidate in candidate_state_dicts:
        try:
            model.load_state_dict(candidate, strict=True)
            return
        except RuntimeError:
            continue

    missing_keys, unexpected_keys = model.load_state_dict(
        candidate_state_dicts[-1], strict=False
    )
    if missing_keys:
        print(f"[WARN] Missing keys when loading checkpoint: {len(missing_keys)}")
    if unexpected_keys:
        print(f"[WARN] Unexpected keys when loading checkpoint: {len(unexpected_keys)}")


def build_model(cfg: dict, checkpoint_path: Path, device: torch.device) -> torch.nn.Module:
    net_class = cfg["base_config"]["Net"]
    net_kwargs = copy.deepcopy(cfg["base_config"]["net_kwargs"])

    if device.type == "cpu":
        net_kwargs["model_kwargs"]["use_fp16"] = False

    model = net_class(**net_kwargs)
    load_state_dict(model, checkpoint_path)
    model = model.to(device)
    model.eval()
    return model


def collect_image_paths(input_path: Path, max_images: int | None) -> list[Path]:
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    if input_path.is_file():
        image_paths = [input_path]
    else:
        image_paths = sorted(
            path
            for path in input_path.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )

    if not image_paths:
        raise FileNotFoundError(f"No image files were found under: {input_path}")

    if max_images is not None:
        image_paths = image_paths[:max_images]

    return image_paths


def load_image(image_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, torch.Tensor]:
    bgr_image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr_image is None:
        raise ValueError(f"Failed to read image: {image_path}")

    ycrcb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2YCrCb)
    y_channel = ycrcb_image[:, :, 0].astype(np.float32) / 255.0
    input_tensor = torch.from_numpy(y_channel).unsqueeze(0).unsqueeze(0)

    return bgr_image, ycrcb_image, y_channel, input_tensor


@torch.no_grad()
def reconstruct(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    device: torch.device,
) -> tuple[np.ndarray, float]:
    input_tensor = input_tensor.to(device)

    start_time = perf_counter()
    pred_tensor = model(input_tensor)
    elapsed = perf_counter() - start_time

    pred_y = pred_tensor.detach().cpu().squeeze(0).squeeze(0).numpy()
    pred_y = np.clip(pred_y, 0.0, 1.0)
    return pred_y, elapsed


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    y_true_255 = y_true.astype(np.float64) * 255.0
    y_pred_255 = y_pred.astype(np.float64) * 255.0

    psnr_value = peak_signal_noise_ratio(y_true_255, y_pred_255, data_range=255.0)
    ssim_value = structural_similarity(y_true_255, y_pred_255, data_range=255.0)
    return float(psnr_value), float(ssim_value)


def build_reconstructed_image(ycrcb_image: np.ndarray, pred_y: np.ndarray) -> np.ndarray:
    output_ycrcb = ycrcb_image.copy()
    output_ycrcb[:, :, 0] = np.clip(np.rint(pred_y * 255.0), 0, 255).astype(np.uint8)

    # Keep original chroma channels and only replace the reconstructed luminance.
    return cv2.cvtColor(output_ycrcb, cv2.COLOR_YCrCb2BGR)


def save_result_image(
    output_root: Path,
    input_root: Path,
    image_path: Path,
    reconstructed_bgr: np.ndarray,
    psnr_value: float,
    ssim_value: float,
) -> Path:
    if input_root.is_file():
        relative_parent = Path()
    else:
        relative_parent = image_path.relative_to(input_root).parent

    save_dir = output_root / relative_parent
    save_dir.mkdir(parents=True, exist_ok=True)

    save_path = save_dir / (
        f"{image_path.stem}_PSNR_{psnr_value:.2f}_SSIM_{ssim_value:.4f}.png"
    )
    cv2.imwrite(str(save_path), reconstructed_bgr)
    return save_path.resolve()


def write_summary(
    output_root: Path,
    model_name: str,
    cs_ratio: str,
    checkpoint_path: Path,
    device: torch.device,
    input_path: Path,
    results: list[dict],
) -> tuple[Path, Path]:
    output_root.mkdir(parents=True, exist_ok=True)

    csv_path = output_root / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["image", "psnr", "ssim", "time_sec", "output_path"])
        for result in results:
            writer.writerow(
                [
                    result["image"],
                    f"{result['psnr']:.6f}",
                    f"{result['ssim']:.6f}",
                    f"{result['time_sec']:.6f}",
                    result["output_path"],
                ]
            )

    avg_psnr = np.mean([result["psnr"] for result in results])
    avg_ssim = np.mean([result["ssim"] for result in results])
    avg_time = np.mean([result["time_sec"] for result in results])

    summary_lines = [
        f"model_name: {model_name}",
        f"cs_ratio: {cs_ratio}",
        f"device: {device}",
        f"input_path: {input_path.resolve()}",
        f"checkpoint_path: {checkpoint_path}",
        "metric_note: PSNR and SSIM are computed on the Y channel.",
        "",
        f"image_count: {len(results)}",
        f"avg_psnr: {avg_psnr:.4f}",
        f"avg_ssim: {avg_ssim:.6f}",
        f"avg_time_sec: {avg_time:.6f}",
    ]

    summary_path = output_root / "summary.txt"
    summary_path.write_text("\n".join(summary_lines), encoding="utf-8")
    return summary_path.resolve(), csv_path.resolve()


def main() -> None:
    args = parse_args()
    cs_ratio = normalize_cs_ratio(args.cs_ratio)
    input_path = Path(args.input_path)
    # output_root = Path(args.output_dir) / args.model_name / f"C1R{cs_ratio}"
    output_root = Path(args.output_dir) / args.model_name / args.input_path.split("/")[-1] / f"C1R{cs_ratio}"

    device = resolve_device(args.gpu_id)
    cfg = load_cfg(args.model_name, cs_ratio)
    checkpoint_path = resolve_checkpoint_path(
        model_name=args.model_name,
        cs_ratio=cs_ratio,
        checkpoint_path=args.checkpoint_path,
    )

    print(f"Using checkpoint: {checkpoint_path}")
    print(f"Running on device: {device}")

    model = build_model(cfg, checkpoint_path, device)
    image_paths = collect_image_paths(input_path, args.max_images)

    print(f"Found {len(image_paths)} image(s) under: {input_path.resolve()}")
    print("")

    results: list[dict] = []
    for index, image_path in enumerate(image_paths, start=1):
        _, ycrcb_image, y_true, input_tensor = load_image(image_path)
        pred_y, elapsed = reconstruct(model, input_tensor, device)

        if pred_y.shape != y_true.shape:
            raise RuntimeError(
                f"Output size mismatch for {image_path}: "
                f"pred={pred_y.shape}, true={y_true.shape}"
            )

        psnr_value, ssim_value = compute_metrics(y_true, pred_y)
        reconstructed_bgr = build_reconstructed_image(ycrcb_image, pred_y)
        output_path = save_result_image(
            output_root=output_root,
            input_root=input_path,
            image_path=image_path,
            reconstructed_bgr=reconstructed_bgr,
            psnr_value=psnr_value,
            ssim_value=ssim_value,
        )

        results.append(
            {
                "image": str(image_path.resolve()),
                "psnr": psnr_value,
                "ssim": ssim_value,
                "time_sec": elapsed,
                "output_path": str(output_path),
            }
        )

        print(
            f"[{index:03d}/{len(image_paths):03d}] "
            f"{image_path.name} | "
            f"PSNR: {psnr_value:.2f} | "
            f"SSIM: {ssim_value:.4f} | "
            f"Time: {elapsed:.4f}s"
        )

    summary_path, csv_path = write_summary(
        output_root=output_root,
        model_name=args.model_name,
        cs_ratio=cs_ratio,
        checkpoint_path=checkpoint_path,
        device=device,
        input_path=input_path,
        results=results,
    )

    avg_psnr = np.mean([result["psnr"] for result in results])
    avg_ssim = np.mean([result["ssim"] for result in results])
    avg_time = np.mean([result["time_sec"] for result in results])

    print("")
    print(f"Average PSNR: {avg_psnr:.2f} dB")
    print(f"Average SSIM: {avg_ssim:.4f}")
    print(f"Average Time: {avg_time:.4f} s/image")
    print(f"Summary saved to: {summary_path}")
    print(f"CSV saved to: {csv_path}")


if __name__ == "__main__":
    main()
