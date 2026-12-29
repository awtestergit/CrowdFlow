# Reading the class results

These files were selected from the [submitted project](https://github.com/jainilpatel98/crowdflow-mot16-tracking/tree/ed7a1f4943b5bd45e21a7c9fd660d38f7673e61f). New training and evaluation commands write elsewhere, so rerunning the code leaves these records intact.

## Experiment design

We split the seven labeled [MOT16](https://motchallenge.net/data/MOT16/) sequences by camera sequence. Training used 02, 04, 09, 11 and 13. Validation used 05 and 10, totaling 1,491 frames. The [storefront demo](../media/mot16-09.mp4) illustrates behavior on training footage. The two night clips show the same validation sequence from different tracking runs or views. Neither clip adds another validation sequence.

## Tracking with the ResNet50 student

The [StrongSORT comparison](strongsort/comparison.json) uses OSNet to extract appearance from cropped detections. IDF1 measures identity consistency over detections. MOTA accounts for misses, false positives and switches relative to the number of ground-truth objects. A lower switch count can come with lower IDF1 or MOTA.

| Sequence | OSNet weights | ID switches ↓ | IDF1 ↑ | MOTA ↑ | False positives | Misses |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| MOT16-05 | [Pretrained](strongsort/pretrained/MOT16-05.txt) | 201 | 0.5452 | 0.3246 | 1,794 | 2,610 |
| MOT16-05 | [Fine-tuned](strongsort/finetuned/MOT16-05.txt) | 200 | 0.4869 | 0.3134 | 1,935 | 2,546 |
| MOT16-10 | [Pretrained](strongsort/pretrained/MOT16-10.txt) | 153 | 0.3940 | 0.2241 | 1,795 | 7,610 |
| MOT16-10 | [Fine-tuned](strongsort/finetuned/MOT16-10.txt) | 146 | 0.4099 | 0.2203 | 1,869 | 7,589 |
| Both | Pretrained | 354 | 0.4553 | 0.2599 | 3,589 | 10,220 |
| Both | Fine-tuned | 346 | 0.4413 | 0.2535 | 3,804 | 10,135 |

The linked text files contain predictions in MOT format. Each row gives the frame, track ID, left, top, width, height, confidence and three unused fields. Coordinates are in the original frame. Track IDs are local to each run and sequence. For example, track 2 in the [fine-tuned night run](strongsort/finetuned/MOT16-10.txt) appears on 506 frames between frames 3 and 551. The [single-track clip](../media/mot16-10-track-2.mp4) spans that interval, including gaps.

In a separate [YOLO and BoT-SORT comparison](yolo_botsort_comparison.json), fine-tuning reduced ID switches from 220 to 214. IDF1 changed from 0.5486 to 0.5514 and MOTA from 0.4570 to 0.4579. The detector and tracker both differ from the student experiment. Their difference cannot isolate the effect of distillation.

## Detection and retrieval

- The [class presentation](../docs/presentation.pdf), slide 10, reports ResNet50 detection F1 of 0.5649 at epoch 9 and 0.5129 at epoch 60. The [60-epoch log](student_distill_resnet50/history.json) independently shows minimum validation detection loss at epoch 9. It records losses only. Per-epoch F1 and AP cannot be reconstructed from it. Slide 11 is a separate threshold comparison.
- The [OSNet training log](reid_osnet_x0_25_mot16/train_log.jsonl) peaks at epoch 2 with validation retrieval mAP of 0.6225 and rank-1 accuracy of 0.9042. The [metadata](reid_osnet_x0_25_mot16/metadata.json) records 327 training identities and 14,910 validation crops. Retrieval ranks crops of known people within this split. It does not measure the full tracker or establish generalization to unseen cameras.
- Additional loss histories cover [ResNeXt50](student_distill_resnext50/history.json), [a second ResNeXt50 run](student_distill_resnext50_run19_code/history.json) and [ResNeXt101](student_distill_resnext101/history.json). Loss weights change during training, so comparing total loss across stages can be misleading.

## Interpretation limits

- The student’s detection score can peak before its identity losses activate. In the ResNet50 schedule, embedding alignment first has positive weight at epoch 23 and identity classification at epoch 26. The teacher’s identity projector also relies on that classification loss. A detection checkpoint alone cannot establish how well the dense embedding head was trained.
- The original slide deck contains additional experiments. In particular, the seven-sequence table on slide 15 includes training sequences. Use the two-sequence table above for the held-out comparison on slide 14.
- The saved OSNet comparison uses person classes 1 and 2 and pooled metrics. The student embedding report uses class 1 and averages metrics across sequences. These protocols are different. The figures here are local validation results, without an official MOTChallenge test submission.
- There is no matching undistilled control or hardware timing log in this bundle. These results alone do not establish a causal gain from knowledge distillation or a real-time speedup.

[Back to the project](../README.md) · [Run the experiments](../docs/reproduction.md)
