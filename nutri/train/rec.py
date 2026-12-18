"""Fine-tune the official mobile PP-OCRv5 CTC branch and use its matched dictionary."""

from __future__ import annotations

import time
import unicodedata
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
from nutri.train.preprocess import rec_view
from scripts.assets import HOME, INDEX, sha, validate
from scripts.probe import VENDOR, optimizer_signature, paddle_recognizer
from scripts.read_cells import decode


def build(paddle, seed=17):
    paddle.seed(seed)
    if not validate(HOME / INDEX["models"][1]["path"], INDEX["models"][1]):
        raise ValueError("PaddleOCR 初始权重不一致")
    for path, h in INDEX["paddle_files"].items():
        if sha(VENDOR / path) != h:
            raise ValueError("字典或官方配置不一致")
    with paddle.utils.unique_name.guard():
        return paddle_recognizer(paddle)


def train(snapshot, recipe):
    require_worker(recipe["binding"])
    import paddle

    paddle.set_device("gpu:0")
    cv2.setNumThreads(recipe["threads"])
    model, vocab = build(paddle, recipe["seed"])
    enc = {c: i for i, c in enumerate(vocab)}
    texts = []
    root = Path(snapshot)
    for line in (root / "rec_train.txt").read_text().splitlines():
        rel, text = line.split("\t")
        text = "".join(unicodedata.normalize("NFKC", text).split())
        if not text or any(c not in enc for c in text):
            raise ValueError(f"无法编码的训练图块 {rel}")
        data = cv2.imread(str(root / rel))
        if data is None:
            raise ValueError("文字图片缺失")
        texts.append((data, [enc[ch] for ch in text]))
    width = max(len(y) for _, y in texts)
    before = {k: v.detach().clone() for k, v in model.named_parameters() if not v.stop_gradient}
    opt = paddle.optimizer.Adam(
        learning_rate=recipe["lr"],
        parameters=model.parameters(),
        grad_clip=paddle.nn.ClipGradByGlobalNorm(float(recipe["grad_clip"])),
    )
    folder = Path(recipe["folder"])
    path, start = load_pointer(folder, recipe["binding"])
    resume_s = 0.0
    history = []
    if path:
        t = time.perf_counter()
        state = paddle.load(str(path))
        history = validate_resume(state, start, recipe)
        missing, extra = model.set_state_dict(state["net"])
        if missing or extra:
            raise ValueError("PaddleOCR 恢复缺少参数")
        if optimizer_signature(state["opt"]) != state["optimizer_hash"]:
            raise ValueError("Paddle 优化器摘要不匹配")
        opt.set_state_dict(state["opt"])
        resume_s = time.perf_counter() - t
        record_resume(folder, recipe["binding"], start, resume_s)
    criterion = paddle.nn.CTCLoss(blank=0, reduction="none")
    model.train()
    # Retain the pretrained population moments on a very small corpus.
    if recipe["batch_norm"] == "frozen":
        for layer in model.sublayers():
            if "BatchNorm" in type(layer).__name__:
                layer.eval()
    for step in range(start, recipe["until"]):
        require_worker(recipe["binding"])
        t = time.perf_counter()
        paddle.seed(recipe["seed"] + step)
        rng = np.random.default_rng([recipe["seed"], step, 2])
        idx = indices(len(texts), recipe["batch"], step, recipe["seed"])
        imgs = np.stack([rec_view(texts[i][0], rng) for i in idx])
        labels = [texts[i][1] for i in idx]
        lengths = paddle.to_tensor([len(s) for s in labels], dtype="int64")
        target = paddle.to_tensor([s + [0] * (width - len(s)) for s in labels], dtype="int32")
        lr = lr_at(step, recipe["steps"], recipe["lr"])
        opt.set_lr(lr)
        logits = model(paddle.to_tensor(imgs)).transpose([1, 0, 2])
        loss = criterion(
            logits, target, paddle.full([len(labels)], logits.shape[0], dtype="int64"), lengths
        ).mean()
        val = float(loss.item())
        if not np.isfinite(val):
            raise ValueError("OCR 损失无效")
        loss.backward()
        opt.step()
        opt.clear_grad()
        paddle.device.cuda.synchronize()
        row = dict(step=step + 1, lr=lr, loss=val, ms=(time.perf_counter() - t) * 1000, save_s=0.0)
        history.append(row)
        if step == 0 or (step + 1) % 20 == 0:
            print("PP-OCR", step + 1, round(val, 4), round(row["ms"], 1), "ms", flush=True)
        if (step + 1) % recipe["interval"] == 0 or step + 1 == recipe["until"]:
            t = time.perf_counter()
            checkpoint = dict(
                **resume_metadata(step + 1, recipe),
                net=model.state_dict(),
                opt=opt.state_dict(),
                history=history,
                optimizer_hash=optimizer_signature(opt.state_dict()),
            )
            publish_state(folder, ".pd", paddle.save, checkpoint, recipe["binding"])
            row["save_s"] = time.perf_counter() - t
    if recipe["until"] < recipe["steps"]:
        return {"pause": recipe["until"]}
    changed = sum(
        not bool(paddle.equal_all(v, before[k]).item())
        for k, v in model.named_parameters()
        if k in before
    )
    target = folder / "ppocrv5.pdparams"
    tmp = folder / "writing.pdparams"
    paddle.save(model.state_dict(), str(tmp))
    tmp.replace(target)
    missing, extra = model.set_state_dict(paddle.load(str(target)))
    if missing or extra:
        raise ValueError("OCR 最终重载失败")
    return summarize(
        folder,
        recipe,
        history,
        target,
        start,
        resume_s,
        paddle.device.cuda.max_memory_allocated(),
        changed,
    )


class Reader:
    def __init__(self, weights, device="gpu:0"):
        import paddle

        paddle.set_device(device)
        self.model, self.vocab = build(paddle)
        missing, extra = self.model.set_state_dict(paddle.load(str(weights)))
        if missing or extra:
            raise ValueError("OCR 加载不完整")
        self.model.eval()

    def read(self, images, batch_size=16):
        import paddle

        output = []
        for i in range(0, len(images), batch_size):
            batch = np.stack([rec_view(x) for x in images[i : i + batch_size]])
            with paddle.no_grad():
                response = self.model(paddle.to_tensor(batch)).numpy()
            if not np.isfinite(response).all():
                raise ValueError("OCR 非数值输出")
            output.extend(decode(probs, self.vocab) for probs in response)
        return output
