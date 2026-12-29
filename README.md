# CrowdFlow

**Knowledge distillation for pedestrian tracking on MOT16**

We trained a ResNet50 student to detect pedestrians using a frozen YOLO26x teacher. We then tested how well StrongSORT keeps track of each person as people cross paths or disappear behind one another.

[Presentation (PDF)](docs/presentation.pdf) · [Demo videos](#watch-the-demos) · [Results and limitations](results/README.md) · [Training guide](docs/reproduction.md)

[![Animated crop of the MOT16-09 demo. Colored boxes and track numbers follow pedestrians as a crowd crosses a storefront.](media/preview.webp)](media/mot16-09.mp4)

*ResNet50 and StrongSORT on MOT16-09. The number after “ID” is a temporary track identifier within this video. The decimal is the detection score.*

## Watch the demos

| Video | Duration | What to look for |
| --- | ---: | --- |
| [Storefront · MOT16-09](media/mot16-09.mp4) | 17.5 s | Watch the overlapping boxes as a group crosses the frame around 9 seconds. This sequence was used for training. |
| [Night street · MOT16-10](media/mot16-10.mp4) | 21.8 s | A moving camera follows several people at different distances. This sequence was held out for validation. |
| [One pedestrian · MOT16-10](media/mot16-10-track-2.mp4) | 18.3 s | The yellow box isolates track 2 from the fine-tuned OSNet run. Watch where the tracker loses and recovers the track. |

All three videos are silent 1080p MP4s. On GitHub, follow a video link and choose **Download raw file** if the player is unavailable. For an offline gallery, download the repository, extract it and open [demo.html](demo.html) in a browser. The player and the [17-slide presentation](docs/presentation.pdf) need no server, dataset or model weights.

## What we found

We kept the ResNet50 detector and StrongSORT tracker fixed and changed the OSNet model used to compare pedestrian crops. These are the [recorded results](results/strongsort/comparison.json) on **MOT16-05 and MOT16-10**.

| Appearance model | ID switches ↓ | IDF1 ↑ | MOTA ↑ |
| --- | ---: | ---: | ---: |
| Pretrained OSNet | 354 | **0.4553** | **0.2599** |
| OSNet fine-tuned on MOT16 | **346** | 0.4413 | 0.2535 |

The fine-tuned model recorded eight fewer ID switches, seven of them on the night street. It also produced 215 more false positives and 85 fewer misses. The extra false positives explain the drop in MOTA. IDF1 rose on MOT16-10 and fell on MOT16-05.

These are validation results from a class project. Both sequences come from the labeled training portion of MOT16. See the [experiment notes](results/README.md) for the individual sequences, retrieval scores, comparison with YOLO and limitations.

## How it works

1. **Distill the detector.** The frozen YOLO26x detector and the student see the same augmented frame. The student learns from annotated boxes, teacher scores, matched teacher boxes and three scales of feature maps.
2. **Learn appearance.** During training, ROI Align pools features for each annotated person. Identity classification and cosine losses supervise appearance. A separate loss trains the student’s dense embedding head to match its region embeddings.
3. **Track pedestrians.** At inference the student predicts boxes, confidence scores and 128-dimensional embeddings. StrongSORT associates detections across frames. The [student adapter](trackers/strongsort_adapter.py) passes dense embeddings directly. The [OSNet evaluation](reid_tools/eval_strongsort_osnet.py) instead extracts appearance from image crops for the comparison above.

The [ResNet50 configuration](configs/student_distill_resnet50.yaml) specifies the 60-epoch schedule. The [model code](models/student_jde.py) also supports MobileNetV3, ResNeXt and SE-ResNet backbones.

## Inspect a training run

Print the final losses and the epoch with the lowest validation detection loss using only the Python standard library.

```bash
python monitor_training.py results/student_distill_resnet50
```

## Run the offline tests

Use Python 3.11 or 3.12 from the project root. Once the dependencies are installed, the tests run locally with synthetic data and randomly initialized weights.

```bash
python -m pip install -r requirements-core.txt
python -m pytest -q tests
```

To train or evaluate real models, follow the [setup and reproduction guide](docs/reproduction.md). The full MOT16 dataset and trained checkpoints are external. The [saved logs, comparison files and predicted tracks](results/) are included so you can inspect the experiments without rerunning them.

## Authors and attribution

**Xinran Wang and Jainil Patel** · Deep Learning group project, Spring 2026 · University of Missouri–Kansas City

This standalone edition is based on the [original group repository](https://github.com/jainilpatel98/crowdflow-mot16-tracking/tree/ed7a1f4943b5bd45e21a7c9fd660d38f7673e61f). It preserves the submitted presentation and selected experiment records. The setup paths, examples and demo files have been adapted for a fresh checkout.

The videos, preview and stills are adaptations of [MOTChallenge, MOT16](https://motchallenge.net/data/MOT16/), sequences 09 and 10. We added predicted boxes, scores and track IDs, isolated one track, and cropped or re-encoded the previews. These media are shared under [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). Please credit the dataset creators and project authors when reusing them. This notice applies to the MOT16 media. The group repository contains no separate software license.
