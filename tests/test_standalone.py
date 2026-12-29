"""Checks that require no MOT16 download or pretrained weights."""

import json
import math
import sys
from pathlib import Path

import pytest
import torch
import yaml
from PIL import Image

from engine.inference import decode_student_outputs
from engine.trainer import LossRampSchedule
from models.backbone_mobilenetv3 import build_backbone
from tools import cache_teacher_outputs, eval_detection, train_student
from utils.config import load_yaml
from utils.device import resolve_device


ROOT = Path(__file__).resolve().parents[1]


def test_device_selection(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert resolve_device() == "mps"
    assert resolve_device("cpu") == "cpu"
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert resolve_device("auto") == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device("auto") == "cuda"
    assert resolve_device("cuda:1") == "cuda:1"


def test_default_splits_and_schedule():
    config = load_yaml(ROOT / "configs/student_distill_resnet50.yaml")
    dataset = load_yaml(ROOT / config["dataset"]["config"])["dataset"]
    assert dataset["val_sequences"] == ["MOT16-05", "MOT16-10"]
    assert set(dataset["train_sequences"]).isdisjoint(dataset["val_sequences"])
    schedule = LossRampSchedule(config["loss_schedule"])
    for key, start in {"feat": 9, "box_kd": 13, "emb": 23, "id": 26}.items():
        assert schedule.for_epoch(start - 1)[key] == 0
        assert schedule.for_epoch(start)[key] > 0


def test_mobilenet_freeze_stages():
    student = load_yaml(ROOT / "configs/student_distill_mobilenetv3_large.yaml")["student"]
    backbone = build_backbone(student["backbone_name"], pretrained=False)
    for name in student["freeze_backbone_stages"]:
        assert isinstance(getattr(backbone, name), torch.nn.Module)
    assert len(backbone.state_dict()) == len(backbone.features.state_dict())


def test_decode_keeps_the_correct_embedding():
    # The higher-scoring cell is the second one. Its center is (12, 4) at stride 8.
    outputs = {
        "cls": {"p3": torch.tensor([[[[-8.0, 8.0]]]])},
        "box": {"p3": torch.full((1, 4, 1, 2), 0.5)},
        "emb": {"p3": torch.eye(2).reshape(1, 2, 1, 2)},
        "obj": {"p3": torch.full((1, 1, 1, 2), -20.0)},
    }
    detections = decode_student_outputs(outputs, {"p3": 8}, score_threshold=0.5)[0]
    assert len(detections) == 1
    assert detections[0]["bbox_xyxy"].tolist() == [8, 0, 16, 8]
    assert detections[0]["embedding"].tolist() == [0, 1]
    assert detections[0]["score"] == pytest.approx(0.99966, abs=1e-4)


def _synthetic_teacher(images):
    """Supply three levels with the same interface as the frozen teacher."""
    batch = len(images)
    levels = {"p3": 8, "p4": 4, "p5": 2}
    features = {name: torch.randn(batch, 8, n, n) for name, n in levels.items()}
    return {
        "features": features,
        "logits": {name: torch.zeros(batch, 1, n, n) for name, n in levels.items()},
        "raw_boxes": {name: torch.zeros(batch, 4, n, n) for name, n in levels.items()},
        "boxes": [torch.tensor([[8., 8., 32., 56.]]) for _ in images],
        "scores": [torch.tensor([0.9]) for _ in images],
        "spatial_feat": features["p3"],
    }


def test_cached_epoch_and_checkpoint(tmp_path, monkeypatch):
    """Train and reload a real small student using two synthetic camera sequences."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    torch.manual_seed(2026)
    for sequence in ("A", "B"):
        folder = Path("MOT16/train") / sequence
        (folder / "img1").mkdir(parents=True)
        (folder / "gt").mkdir()
        for frame in (1, 2):
            Image.new("RGB", (64, 64), (40 * frame, 80, 120)).save(folder / "img1" / f"{frame:06}.jpg")
        (folder / "gt/gt.txt").write_text("1,1,8,8,24,48,1,1,1\n2,2,8,8,24,48,1,1,1\n")
        (folder / "seqinfo.ini").write_text("[Sequence]\nimWidth=64\nimHeight=64\n")

    data = {"dataset": {"root": "MOT16", "input_size": [64, 64], "num_workers": 0,
                        "train_sequences": ["A"], "val_sequences": ["B"]},
            "augmentation": {"mosaic_prob": 1.0}}
    Path("data.yaml").write_text(yaml.safe_dump(data))
    config = load_yaml(ROOT / "configs/student_distill_mobilenetv3_large_smoke.yaml")
    config["dataset"].update(config="data.yaml", batch_size=2)
    config["teacher"].update(device="cpu", feature_channels={"p3": 8, "p4": 8, "p5": 8})
    config["student"].update(backbone_name="mobilenetv3_small", pretrained_backbone=False,
                             emb_dim=8, fpn_channels=32)
    config["sampler"]["balance_sequences"] = False
    config["training"].update(device="cpu", epochs=1, output_dir="trial")
    Path("student.yaml").write_text(yaml.safe_dump(config))

    monkeypatch.setattr(cache_teacher_outputs, "TeacherWrapper", lambda **kwargs: _synthetic_teacher)
    for split in ("train", "val"):
        monkeypatch.setattr(sys, "argv", ["cache", "--config", "student.yaml", "--split", split])
        assert cache_teacher_outputs.main() == 0
    monkeypatch.setattr(sys, "argv", ["train", "--config", "student.yaml", "--use-cache"])
    assert train_student.main() == 0
    history = json.loads(Path("trial/history.json").read_text())
    assert history[0]["epoch"] == 1
    for phase in ("train", "val"):
        assert all(math.isfinite(value) for value in history[0][phase].values())
        assert history[0][phase]["id_loss"] > 0
    checkpoint = torch.load("trial/last.pt", map_location="cpu", weights_only=True)
    assert checkpoint["optimizer"]["state"]
    assert checkpoint["teacher_roi_projector"]
    monkeypatch.setattr(sys, "argv", ["eval", "--config", "student.yaml", "--checkpoint", "trial/last.pt"])
    assert eval_detection.main() == 0
