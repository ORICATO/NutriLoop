"""YOLO11n five-class fine tuning with exact step accounting and EMA inference weights."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from nutri.train.common import (
    indices,
    load_pointer,
    lr_at,
    publish_state,
    record_resume,
    require_worker,
    resume_metadata,
    summarize,
    validate_resume,
)
from nutri.train.preprocess import augment_det, detector_view, project_back
from scripts.assets import HOME, INDEX, validate


def component_values(parts):
    """Preserve names on current Ultralytics and ordered values on earlier versions."""
    if isinstance(parts, dict):
        return {
            name: float(value.item() if hasattr(value, "item") else value)
            for name, value in parts.items()
        }
    if hasattr(parts, "detach"):
        parts = parts.detach().float().cpu()
    return np.asarray(parts).tolist()


def build(device):
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    from ultralytics.nn.tasks import DetectionModel

    weights = HOME / INDEX["models"][0]["path"]
    if not validate(weights, INDEX["models"][0]):
        raise ValueError("YOLO 起点摘要不一致")
    parent = YOLO(str(weights)).model.float()
    net = DetectionModel(parent.yaml.copy(), nc=5, verbose=False)
    net.args = get_cfg()
    target = net.state_dict()
    transfer = {
        k: v for k, v in parent.state_dict().items() if k in target and target[k].shape == v.shape
    }
    if len(transfer) < 150:
        raise ValueError("骨干网络迁移不完整")
    net.load_state_dict(transfer, strict=False)
    net.names = dict(enumerate(("table", "basis", "name", "amount", "reference_pct")))
    net = net.float().to(device)
    return net


def train(snapshot, recipe):
    require_worker(recipe["binding"])
    from functools import lru_cache

    import torch

    from scripts.probe import optimizer_signature

    torch.set_num_threads(recipe["threads"])
    cv2.setNumThreads(recipe["threads"])
    torch.cuda.set_device(0)
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(recipe["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    net = build("cuda:0")
    before = {k: v.detach().clone() for k, v in net.named_parameters() if v.requires_grad}
    optimizer = torch.optim.AdamW(net.parameters(), lr=recipe["lr"], weight_decay=recipe["decay"])
    folder = Path(recipe["folder"])
    path, start = load_pointer(folder, recipe["binding"])
    resume_s = 0.0
    history = []
    if path:
        tic = time.perf_counter()
        saved = torch.load(path, map_location="cpu", weights_only=True)
        history = validate_resume(saved, start, recipe)
        net.load_state_dict(saved["net"])
        optimizer.load_state_dict(saved["optimizer"])
        if saved["optimizer_hash"] != optimizer_signature(optimizer.state_dict()["state"]):
            raise ValueError("YOLO 优化器恢复失败")
        ema = {k: v.to("cuda:0") for k, v in saved["ema"].items()}
        del saved
        resume_s = time.perf_counter() - tic
        record_resume(folder, recipe["binding"], start, resume_s)
    else:
        ema = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.train()
    root = Path(snapshot)
    ids = recipe["ids"]

    @lru_cache(maxsize=10)
    def read(uid):
        img = cv2.imread(str(root / "images" / (uid + ".png")))
        h, w = img.shape[:2]
        lab = np.loadtxt(root / "labels" / (uid + ".txt"), ndmin=2, dtype="float32")
        xy = lab[:, 1:3] * [w, h]
        half = lab[:, 3:5] * [w / 2, h / 2]
        return img, np.column_stack((lab[:, 0], xy - half, xy + half)).astype("float32")

    for step in range(start, recipe["until"]):
        require_worker(recipe["binding"])
        t = time.perf_counter()
        seed = recipe["seed"]
        torch.manual_seed(seed + step)
        rng = np.random.default_rng([seed, step, 1])
        batch_indices = indices(len(ids), recipe["batch"], step, seed)
        imgs, labels, owners = [], [], []
        for n, i in enumerate(batch_indices):
            raw, b = read(ids[i])
            inp, lab = augment_det(
                raw, b, recipe["size"], rng, recipe["view_probability"], recipe["max_degrees"]
            )
            imgs.append(inp[:, :, ::-1].transpose(2, 0, 1))
            labels.append(lab)
            owners.extend([n] * len(lab))
        labels = torch.from_numpy(np.concatenate(labels)).cuda()
        batch = dict(
            img=torch.from_numpy(np.ascontiguousarray(np.stack(imgs))).cuda().float() / 255,
            batch_idx=torch.tensor(owners, device="cuda"),
            cls=labels[:, 0:1],
            bboxes=labels[:, 1:].contiguous(),
        )
        lr = lr_at(step, recipe["steps"], recipe["lr"])
        for p in optimizer.param_groups:
            p["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        losses, parts = net(batch)
        loss = losses.sum()
        if not torch.isfinite(loss):
            raise ValueError("YOLO 损失无效")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0, error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            factor = min(recipe["ema"], (step + 1) / (step + 10))
            for k, v in net.state_dict().items():
                if v.is_floating_point():
                    ema[k].lerp_(v.detach(), 1 - factor)
                else:
                    ema[k].copy_(v)
        torch.cuda.synchronize()
        row = dict(
            step=step + 1,
            lr=lr,
            loss=float(loss.item()),
            parts=component_values(parts),
            ms=(time.perf_counter() - t) * 1000,
            save_s=0.0,
        )
        history.append(row)
        if step == 0 or (step + 1) % 20 == 0:
            print("YOLO", step + 1, round(row["loss"], 4), round(row["ms"], 1), "ms", flush=True)
        if (step + 1) % recipe["interval"] == 0 or step + 1 == recipe["until"]:
            t = time.perf_counter()
            state = dict(
                **resume_metadata(step + 1, recipe),
                net=net.state_dict(),
                ema=ema,
                optimizer=optimizer.state_dict(),
                optimizer_hash=optimizer_signature(optimizer.state_dict()["state"]),
                history=history,
            )
            publish_state(folder, ".pt", torch.save, state, recipe["binding"])
            row["save_s"] = time.perf_counter() - t
    if recipe["until"] < recipe["steps"]:
        return {"pause": recipe["until"]}
    changed = sum(not torch.equal(v, before[k]) for k, v in net.named_parameters() if k in before)
    target = folder / "yolo11n.pt"
    tmp = target.with_suffix(".tmp")
    torch.save({k: v.cpu() for k, v in ema.items()}, tmp)
    tmp.replace(target)
    net.load_state_dict(torch.load(target, map_location="cpu", weights_only=True))
    return summarize(
        folder, recipe, history, target, start, resume_s, torch.cuda.max_memory_allocated(), changed
    )


class Detector:
    def __init__(self, weights, config, device="cuda:0"):
        import torch

        self.device = device
        self.cfg = config
        self.net = build(device)
        self.net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.net.eval()
        self.size = config["size"]

    def view(self, im):
        import torch
        from torchvision.ops import batched_nms

        h, w = im.shape[:2]
        arr, m = detector_view(im, self.size)
        x = torch.from_numpy(np.ascontiguousarray(arr[:, :, ::-1].transpose(2, 0, 1))).to(
            self.device
        )
        with torch.inference_mode():
            raw = self.net(x.unsqueeze(0).float() / 255)
            y = (raw[0] if isinstance(raw, tuple) else raw)[0].T
            if y.shape[1] != 9:
                raise ValueError(f"期望五类输出却得到 {tuple(y.shape)}")
            scores, labels = y[:, 4:].max(1)
            good = scores >= min(0.01, self.cfg["table_score"])
            scores, labels, xywh = scores[good], labels[good], y[good, :4]
            b = torch.cat([xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2], dim=1)
            keep = batched_nms(b, scores, labels, self.cfg["nms_iou"])[: self.cfg["max_regions"]]
            kept = (
                torch.cat((b[keep], labels[keep, None].float(), scores[keep, None]), 1)
                .cpu()
                .numpy()
            )
        result = []
        for a, b, c, d, k, s in kept:
            box = project_back([a, b, c, d], m, w, h)
            if box[2] - box[0] >= 3 and box[3] - box[1] >= 3:
                result.append(dict(kind=int(k), box=box, confidence=float(s)))
        return result
