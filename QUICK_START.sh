#!/usr/bin/env bash
# Run from any directory. Use the active Conda environment, or set PYTHON.
set -euo pipefail
cd -- "$(dirname -- "$0")"
python_bin="${PYTHON:-python}"
export PYTORCH_ENABLE_MPS_FALLBACK="${PYTORCH_ENABLE_MPS_FALLBACK:-1}"
model="configs/student_distill_resnet50.yaml"
command_name="${1:-help}"
if [ "$#" -gt 0 ]; then shift; fi
case "$command_name" in
  test)    exec "$python_bin" -m pytest -q tests "$@" ;;
  teacher) exec "$python_bin" tools/train_teacher.py --config configs/teacher_finetune.yaml "$@" ;;
  smoke)   exec "$python_bin" tools/train_student.py --config configs/student_distill_resnet50_smoke.yaml "$@" ;;
  train)   exec "$python_bin" tools/train_student.py --config "$model" "$@" ;;
  eval)    exec "$python_bin" tools/eval_detection.py --config "$model" "$@" ;;
  track)   exec "$python_bin" tools/eval_tracking.py --config "$model" \
               --sequence-dir MOT16/train/MOT16-10 --output outputs/MOT16-10.txt \
               --output-video outputs/MOT16-10.mp4 "$@" ;;
  eval_with_tracking) exec "$python_bin" tools/eval_student_tracking.py --config "$model" "$@" ;;
  export)  exec "$python_bin" tools/export_onnx.py --config "$model" "$@" ;;
  monitor) exec "$python_bin" monitor_training.py "$@" ;;
  help|-h|--help)
    cat <<'HELP'
Run bash QUICK_START.sh COMMAND [options] from this folder.

  test                 Run the offline tests with requirements-core.txt
  teacher              Fine-tune YOLO26x on MOT16 (optional)
  smoke                Run two epochs with MOT16 and a teacher checkpoint
  train                Train the ResNet50 student on one device
  eval                 Evaluate detection, optionally with --sweep-threshold
  track                Write tracks and video for MOT16-10
  eval_with_tracking   Evaluate student embeddings on MOT16-05 and MOT16-10
  export               Export the trained student to ONNX
  monitor              Inspect the latest training history

Additional flags pass through to the Python command. See docs/reproduction.md
for the required data, weights and the separate OSNet evaluation.
HELP
    ;;
  *) echo "Unknown command '$command_name'. Run bash QUICK_START.sh help." >&2; exit 2 ;;
esac
