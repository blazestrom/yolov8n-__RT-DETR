# Implementation Checklist

- [x] Create the script `src/combined_show.py`
  - [x] Implement model loaders for both YOLO and Faster R-CNN
  - [x] Implement preprocessing and inference for both models
  - [x] Implement Bounding Box IoU matching
  - [x] Implement the hybrid distance heuristics (Size + Bottom Y-coordinate)
  - [x] Implement visualization modes (`both` for overlay and `combined` for resolved output)
- [x] Test the script on a test video
- [x] Document the results
- [x] Implement the unified benchmarking script `src/benchmark.py`
  - [x] Load and validate YOLOv8n on validation set
  - [x] Load and validate Faster R-CNN on validation set
  - [x] Measure frame-by-frame inference latencies on `deshcam1.mp4` for both models
  - [x] Format and save the results into `benchmark_report.md`
- [x] Execute the benchmarks and verify the comparison table
