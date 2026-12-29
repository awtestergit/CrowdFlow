# YOLO26x and BoT-SORT baseline

This script runs Ultralytics tracking directly on labeled MOT16 sequences. It is independent of the distilled student and the [StrongSORT appearance experiment](../reid_tools/README.md).

Install the [full dependencies](../docs/reproduction.md) and put the YOLO26x detector at `weights/yolo26x.pt`. From the project root, run the following command.

```bash
python tracking_eval/run_mot16_tracker_report.py \
  --model weights/yolo26x.pt \
  --split train \
  --sequences MOT16-05,MOT16-10 \
  --run-name yolo26x_botsort_val
```

The validation videos are part of MOT16’s labeled training split. To check the setup quickly, add `--max-frames 60 --no-save-previews`. To supply a custom tracker YAML, pass `--tracker path/to/tracker.yaml`. Otherwise the script uses the [BoT-SORT configuration shipped with Ultralytics](https://github.com/ultralytics/ultralytics/blob/v8.4.21/ultralytics/cfg/trackers/botsort.yaml).

Under `tracking_eval/runs/`, each run gets a timestamped directory containing its settings, track files, optional previews, metrics and a Markdown report. This baseline evaluates marked pedestrians (class 1). The [archived YOLO comparison](../results/yolo_botsort_comparison.json) used two custom ReID settings and classes 1 and 2. Those custom files were absent from the submitted code, so the command above runs the standard baseline.

[Back to the project](../README.md)
