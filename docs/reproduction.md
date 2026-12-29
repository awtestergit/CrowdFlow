# Running CrowdFlow

Open [the gallery](../demo.html) locally for the submitted demos or read the [experiment records](../results/README.md). Both work from an extracted copy of this folder. The following steps are for running the Python implementation. Run all commands from the project root.

## Environment

Use Python 3.11 or 3.12. A fresh environment avoids import conflicts with other packages named `datasets` or `models`.

```bash
conda create -n crowdflow python=3.11 pip
conda activate crowdflow
python -m pip install -r requirements-core.txt
python -m pytest -q tests
```

The tests need no external data or checkpoints. They cover backbone shapes, assignment, person filtering, box decoding, embedding selection, the loss schedule and an offline training check. The last check generates tiny sequences and synthetic teacher tensors, runs a real student optimization step, reloads the checkpoint and evaluates detections. Synthetic scores have no benchmark meaning.

For the detector, trackers and export tools, install the full dependencies in the same environment.

```bash
python -m pip install -r requirements.txt
python -m pip check
```

The supplied configs use `device: auto`. Single-process commands use CUDA on NVIDIA systems, MPS on supported Macs, and CPU otherwise. Set `training.device` explicitly for the student or use `--device` where available. On macOS, set `export PYTORCH_ENABLE_MPS_FALLBACK=1` before launching Python to let unsupported operations fall back to CPU. The [shell shortcuts](../QUICK_START.sh) set this flag by default. Use `bash QUICK_START.sh help` to list them. On smaller machines, lower the student batch size in its YAML and reduce `dataset.num_workers` in the [dataset settings](../configs/dataset_mot16.yaml).

The dependency files target PyTorch 2.10 and TorchVision 0.25. The [Ultralytics detection head](https://github.com/ultralytics/ultralytics/blob/v8.4.21/ultralytics/nn/modules/head.py) exposes the one-to-many predictions used by the wrapper. [BoxMOT 18](https://pypi.org/project/boxmot/18.0.0/) is a compatibility target from the time of the project. The original submission did not pin its version. Check both libraries before a long run.

```bash
python -c "from ultralytics import YOLO; from boxmot.trackers.strongsort.strongsort import StrongSort; from boxmot.reid.backbones.osnet import osnet_x0_25; from boxmot.reid.core.registry import ReIDModelRegistry"
```

## Data and model files

Download the full [MOT16 archive](https://motchallenge.net/data/MOT16/) and place the extracted `MOT16` directory at the project root. The images and annotations for the seven labeled sequences must be under `MOT16/train/`. The labels-only archive lacks images.

```text
MOT16/
  train/
    MOT16-02/
      seqinfo.ini
      gt/gt.txt
      img1/000001.jpg
      ...
    MOT16-04/   MOT16-05/   MOT16-09/   MOT16-10/   MOT16-11/   MOT16-13/
weights/
  yolo26x.pt
  osnet_x0_25_msmt17.pt
```

- **Teacher.** Use the [Ultralytics YOLO26x detection weights](https://docs.ultralytics.com/models/yolo26/) at `weights/yolo26x.pt`. For example, run `mkdir -p weights` and then `(cd weights && python -c "from ultralytics import YOLO; YOLO('yolo26x.pt')")`. TorchVision may also download ImageNet weights on the first student training run.
- **Student.** The submitted student checkpoints are absent. Train a student below or supply a compatible checkpoint containing the `student` state dictionary. Use the same YAML that produced it. The generic configuration has 256 pyramid channels, while the ResNet50 experiment has 384.
- **Appearance model.** StrongSORT and the OSNet experiment use `weights/osnet_x0_25_msmt17.pt`. See [OSNet setup](../reid_tools/README.md). This file is unnecessary for student training and detection evaluation.

Keep these files local. The [ignore rules](../.gitignore) exclude weights, datasets, generated caches and new runs. Load checkpoints only from trusted sources.

## Train and evaluate ResNet50

The [ResNet50 configuration](../configs/student_distill_resnet50.yaml) runs YOLO26x on the same augmented images as the student. The frozen detector supplies scores, boxes and features. Its trainable region projector receives identity supervision later in the schedule. The student receives ground-truth detection, classification distillation, box distillation, feature alignment, region embedding alignment, identity classification and dense embedding alignment. The dense term has half the region embedding weight.

To try the setup, the first command runs two full passes over the data. The second launches the 60-epoch experiment independently.

```bash
python tools/train_student.py --config configs/student_distill_resnet50_smoke.yaml
python tools/train_student.py --config configs/student_distill_resnet50.yaml
```

The trainer writes `train.log`, `history.json`, `last.pt`, periodic checkpoints and the best checkpoint to `runs/student_distill_resnet50/`. It selects `best.pt` when the running mean of up to three validation F1 scores improves above its initial value of zero. If a short trial never scores a positive F1, use `last.pt`. Detection F1 and identity quality are separate objectives.

```bash
python tools/eval_detection.py --config configs/student_distill_resnet50.yaml --checkpoint runs/student_distill_resnet50/best.pt
python tools/eval_detection.py --config configs/student_distill_resnet50.yaml --checkpoint runs/student_distill_resnet50/best.pt --sweep-threshold
python tools/eval_detection.py --config configs/student_distill_resnet50.yaml --model-type teacher --score-threshold 0.50
```

The teacher fine-tuning script is optional. `python tools/train_teacher.py --config configs/teacher_finetune.yaml` converts the labeled sequences to person-only YOLO format and runs one epoch by default. To use its output, set `teacher.ckpt_path` in the student YAML to the actual `weights/best.pt` path printed by Ultralytics. Training the teacher does not change the student config.

## Track a sequence

This path passes dense student embeddings to StrongSORT. BoxMOT still initializes its appearance backend, so place the OSNet weights as above. For the **separate crop-based comparison** in the results table, follow [the OSNet commands](../reid_tools/README.md).

```bash
python tools/eval_tracking.py \
  --config configs/student_distill_resnet50.yaml \
  --tracker-config configs/tracker.yaml \
  --checkpoint runs/student_distill_resnet50/best.pt \
  --sequence-dir MOT16/train/MOT16-10 \
  --output outputs/MOT16-10.txt \
  --output-video outputs/MOT16-10.mp4
```

For student embedding reports, use `bash QUICK_START.sh eval_with_tracking --sequences MOT16-05,MOT16-10`. Use `--tracker-config configs/tracker_deepsort.yaml` to select DeepSORT. A [YOLO and BoT-SORT baseline](../tracking_eval/README.md) is also available.

The optional `bash QUICK_START.sh export` command exports the trained student’s raw head outputs to ONNX. Decoding, non-maximum suppression and tracking remain outside the exported graph.

## Reproduction limits

- Use one process for the documented experiments. The original distributed path partitions validation while only rank zero runs the final detection pass. This can produce partial checkpoint scores or mismatched synchronization. The original `--resume` argument restores model weights, while the optimizer and epoch schedule restart.
- Live distillation is the default. Optional `--use-cache` needs both training and validation caches generated with [the cache tool](../tools/cache_teacher_outputs.py). In this edition cache mode uses deterministic frames, so it cannot represent the same augmentation experiment. Rebuild caches if weights, image size or data change.
- The student’s tiny-box assignment permits some positive cells outside the annotated box. These cells can have negative target distances while the box head predicts nonnegative distances. This is a limitation of the class model. Also, validation identities are indexed independently of training identities, so validation classification loss is unsuitable as an identity retrieval score.
- The submission includes no trained models, full environment lock or complete set of training logs. The [saved results](../results/README.md) document the class runs. New runs can differ with checkpoint choice, library version, sampling and device.


## Changes for this standalone edition

The classroom code originally assumed a particular Linux server and included several redundant launchers and intermediate test outputs. The current shortcuts default to a single device and use project-relative paths. They keep the ResNet50 training recipe, student architecture and loss formulas. The MobileNetV3-Large configuration can refer to the first feature block as its stem. Optional caching now stores spatial features for the trainable projector and disables mismatched student augmentation. The student report starts a fresh tracker for each sequence. Frame-limited student and OSNet reports restrict ground truth to the processed frames. These changes apply to new runs. Archived numbers and the submitted slide deck remain unchanged.

[Back to the project](../README.md)
