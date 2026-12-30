# Vehicle Speed Estimation
Minimal vehicle speed estimation from a fixed monocular camera, based on Su et al., [Calibration-Free Vehicle Speed Estimation: A Monocular Keypoint-Template Approach](https://arxiv.org/abs/2608.16785) (keypoints + per-facet homography + optical flow).

Uses 14-point keypoint model from https://github.com/kiselyovd/vehicle-keypoints

_Code generated using Claude_

Run: `uv run python speed_estimation.py video.mov -o speeds.csv --debug-video debug.mp4`
