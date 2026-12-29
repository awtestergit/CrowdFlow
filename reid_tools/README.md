# OSNet appearance experiment

The [student tracking adapter](../trackers/strongsort_adapter.py) supplies embeddings directly. The OSNet experiment below gives StrongSORT the detections and the original frame, allowing its appearance model to extract a descriptor from each crop. This is the path for comparing pretrained and fine-tuned OSNet weights.

## Prepare the inputs

Follow the [environment and data setup](../docs/reproduction.md). Use the pretrained `osnet_x0_25_msmt17.pt` model distributed through [BoxMOT](https://github.com/mikel-brostrom/boxmot). Place it in `weights/` at the project root. If BoxMOT already downloaded the file, copy it from its model directory. The original class checkpoints are not bundled.

The training loader uses sequences 02, 04, 09, 11 and 13. It retains marked pedestrians and riders (classes 1 and 2) with a positive track ID, visibility of at least 0.25 and a valid crop. Each identity is keyed by sequence and track ID. Sequences 05 and 10 are reserved for validation.

## Train and evaluate retrieval

Run from the project root. The default training run combines identity classification with batch-hard triplet loss and selects the checkpoint with the highest validation retrieval mAP.

```bash
python reid_tools/train_osnet_reid.py --pretrained weights/osnet_x0_25_msmt17.pt --data-root MOT16
python reid_tools/eval_reid.py --weights weights/osnet_x0_25_msmt17.pt
python reid_tools/eval_reid.py --weights runs/reid_osnet_x0_25_mot16/osnet_x0_25_mot16_best.pt
```

For each identity with at least two samples, retrieval uses the first crop as a query and the remaining crops as gallery entries. View the [original retrieval log](../results/reid_osnet_x0_25_mot16/train_log.jsonl).

## Compare tracking with the same student

The following commands hold the detector checkpoint, sequences and tracker settings constant. Each writes `metrics.json` and MOT-format files under its own output directory.

```bash
python reid_tools/eval_strongsort_osnet.py \
  --student-config configs/student_distill_resnet50.yaml \
  --checkpoint runs/student_distill_resnet50/best.pt \
  --sequences MOT16-05,MOT16-10 \
  --reid-weights weights/osnet_x0_25_msmt17.pt \
  --output-dir outputs/osnet-pretrained

python reid_tools/eval_strongsort_osnet.py \
  --student-config configs/student_distill_resnet50.yaml \
  --checkpoint runs/student_distill_resnet50/best.pt \
  --sequences MOT16-05,MOT16-10 \
  --reid-weights runs/reid_osnet_x0_25_mot16/osnet_x0_25_mot16_best.pt \
  --output-dir outputs/osnet-finetuned
```

Compare the pooled `OVERALL` values for `num_switches`, `idf1` and `mota`. The [archived comparison](../results/strongsort/comparison.json) preserves the two original sets of metrics. It uses classes 1 and 2 for matching, whereas the student embedding report uses class 1.

[Back to the project](../README.md)
