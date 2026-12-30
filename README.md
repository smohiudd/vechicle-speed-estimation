# Vehicle Speed Estimation
Minimal vehicle speed estimation from a fixed monocular camera, based on Su et al., [Calibration-Free Vehicle Speed Estimation: A Monocular Keypoint-Template Approach](https://arxiv.org/abs/2608.16785) (keypoints + per-facet homography + optical flow).

Uses 14-point keypoint model from https://github.com/kiselyovd/vehicle-keypoints

### Limitations

- The paper fits a homography per planar facet, but the CarFusion keypoints used to train the keypoints model (wheel centres, light corners, roof corners) are not coplanar on a real car. I.e. lights wrap around the corners and the roof is inset from the side panel. The side facet is an approximation, and the 4-point roof facet was too noisy to use, so facets need at least 5 keypoints and only the left and right sides are used in practice.
- Keypoint positions are proportions scaled by a fixed `WHEELBASE = 3.0` m. Wheelbase is used because it is easy to look up in open datasets such as the [Canadian Vehicle Specifications](https://open.canada.ca/data/en/dataset/913f8940-036a-45f2-a5f2-19bde76c1252)
- There is no template for each vehicle type (sedan, SUV, truck, etc.) and this will be covered in future work, e.g. a vehicle-type classifier on each crop to pick the template and wheelbase.

_Code generated using Claude_

Run Speed Estimation:
```bash
uv run python speed_estimation.py video.mov -o speeds.csv --debug-video debug.mp4`
```