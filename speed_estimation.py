"""Minimal vehicle speed estimation from a single fixed camera.

A bare-bones walk-through of the method in "Calibration-Free Vehicle Speed Estimation:
A Monocular Keypoint-Template Approach" (Su, Li, Sengupta & Kockelman).

Sumamry:
    We don't know the camera's position or lens, so we can't turn pixels into meters
    directly. But we do know roughly how big a car is. If we find points on the car
    (wheels, lights, roof corners) and know where those points are on a real car in
    meters, we can fit a homography: a 3x3 matrix that maps pixels on one flat side of
    the car to meters on that side. Then we follow pixels on the car from one frame to
    the next with optical flow, map both positions to meters, and divide the distance
    by the time between frames. That's the speed.

Run:
    uv run python speed_estimation.py car-test-2.mov -o speeds.csv --debug-video debug.mp4
"""

import argparse
import csv

import cv2
import numpy as np
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

WHEELBASE = 3.0   # assumed distance between front and rear axle, in meters
WIDTH = 960       # frames are resized to this width so inference is fast
KPT_CONF = 0.5    # ignore keypoints the model is less sure about than this
STRIDE = 2     # frame stride


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("-o", "--output", default="speeds_minimal.csv")
    parser.add_argument("--debug-video", help="optional .mp4 showing boxes, facets, speeds")
    args = parser.parse_args()

    # ------------------------------------------------------------------------------
    # Step 0: the vehicle template (paper: "vehicle metric template").
    #
    # The keypoint model finds 14 points on a car (CarFusion layout):
    #   0 right front wheel   1 left front wheel    2 right back wheel   3 left back wheel
    #   4 right front light   5 left front light    6 right back light   7 left back light
    #   8 exhaust             9 right front roof   10 left front roof   11 right back roof
    #  12 left back roof     13 center
    #
    # The car is treated as flat panels ("facets"): right side, left side and roof.
    # For each facet we write down where its keypoints sit on a real car, in meters.
    # Side facets: x = meters behind the front axle, y = meters above the ground.
    # Roof facet:  x = meters behind the front axle, y = meters across the roof.
    # Everything is scaled from the wheelbase, using rough SUV proportions.
    # ------------------------------------------------------------------------------
    L = WHEELBASE
    h = 0.11 * L  # wheel-centre height
    side = [(0.0, h), (L, h), (-0.19 * L, h + 0.19 * L), (1.23 * L, h + 0.26 * L),
            (0.47 * L, h + 0.48 * L), (1.15 * L, h + 0.48 * L)]
    template = {
        #        wheels front/back, lights front/back, roof front/back
        "right": dict(zip([0, 2, 4, 6, 9, 11], side)),
        "left": dict(zip([1, 3, 5, 7, 10, 12], side)),
        "top": {9: (0.47 * L, 0.0), 11: (1.15 * L, 0.0),
                10: (0.47 * L, 0.43 * L), 12: (1.15 * L, 0.43 * L)},
    }

    # ------------------------------------------------------------------------------
    # Models.
    #   detector:  general YOLO model; finds and tracks vehicles (paper: "MOT module").
    #   keypoints: YOLO pose model trained to find the 14 car keypoints.
    # ------------------------------------------------------------------------------
    detector = YOLO("yolo26n.pt")
    keypoint_model = YOLO(hf_hub_download(
        repo_id="kiselyovd/vehicle-keypoints", filename="weights.pt",
        revision="d277c2d8c9b5ee49d9fed85fe43bdd72b16a0f06"))

    video = cv2.VideoCapture(args.video)
    fps = (video.get(cv2.CAP_PROP_FPS) or 30.0)/STRIDE
    dt = 1/fps

    prev_gray = None
    prev_facets = {}  # track id -> {facet name: (homography, keypoint outline)}
    rows = []
    frame_idx = -1
    debug_writer = None

    while True:
        ok, frame = video.read()
        if not ok:
            break
        frame_idx += 1
        if frame_idx % STRIDE != 0:
            continue  # skip frames so consecutive processed frames are dt apart
        frame = cv2.resize(frame, None, fx=WIDTH / frame.shape[1], fy=WIDTH / frame.shape[1])
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)  # optical flow works on brightness

        # --------------------------------------------------------------------------
        # Step 1: speed for the PREVIOUS frame (paper Eq. 4-6).
        #
        # For each facet fitted on the previous frame, take a grid of pixels inside
        # its keypoint outline, find where each pixel moved to in this frame (sparse
        # Lucas-Kanade optical flow), map old and new positions to meters with that
        # facet's homography, and divide the distance by dt.
        # --------------------------------------------------------------------------
        speeds = {}  # track id -> km/h, for the debug video
        if prev_gray is not None:
            for track_id, facets in prev_facets.items():
                facet_speeds = []
                for H, outline in facets.values():
                    # Grid of pixels (every 4 px) that fall inside the outline.
                    mask = np.zeros(gray.shape, np.uint8)
                    cv2.fillConvexPoly(mask, outline.astype(np.int32), 1)
                    ys, xs = np.nonzero(mask[::4, ::4])
                    p0 = np.stack([xs * 4, ys * 4], axis=1).astype(np.float32).reshape(-1, 1, 2)
                    if len(p0) < 5:
                        continue

                    # Where did each pixel go? (status == 1 means it was found)
                    p1, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None)
                    good = status.ravel() == 1
                    if good.sum() < 5:
                        continue

                    # Pixels -> meters on the facet, then distance / time.
                    m0 = cv2.perspectiveTransform(p0[good], H)
                    m1 = cv2.perspectiveTransform(p1[good], H)
                    point_speeds = np.linalg.norm((m1 - m0).reshape(-1, 2), axis=1) / dt

                    # Paper uses the mean; the median ignores bad flow points better.
                    facet_speeds.append(np.median(point_speeds))

                if facet_speeds:
                    speed = float(np.median(facet_speeds))  # combine facets
                    rows.append([frame_idx - STRIDE, track_id, round(speed * 3.6, 2)])
                    speeds[track_id] = speed * 3.6

        # --------------------------------------------------------------------------
        # Step 2: find and track vehicles in this frame.
        # COCO classes 2, 5, 7 = car, bus, truck. persist=True keeps track ids stable.
        # --------------------------------------------------------------------------
        result = detector.track(frame, persist=True, classes=[2, 5, 7], verbose=False)[0]
        facets_now = {}
        if result.boxes.id is not None:
            for box, track_id in zip(result.boxes.xyxy.tolist(), result.boxes.id.int().tolist()):
                x1, y1, x2, y2 = box

                # ----------------------------------------------------------------------
                # Skip parked cars. The camera is fixed, so pixels inside a parked car's
                # box don't move between frames. Median optical flow of a pixel grid in
                # the box below 1% of the box width counts as parked.
                # ----------------------------------------------------------------------
                if prev_gray is None:
                    continue  # first frame: no motion to measure yet
                ys, xs = np.mgrid[int(y1):int(y2):8, int(x1):int(x2):8]
                p0 = np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float32).reshape(-1, 1, 2)
                p1, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None)
                flow = (p1 - p0).reshape(-1, 2)[status.ravel() == 1]
                if len(flow) == 0 or np.linalg.norm(np.median(flow, axis=0)) < 0.01 * (x2 - x1):
                    continue

                # ----------------------------------------------------------------------
                # Step 3: keypoints. Crop the vehicle (paper: "ROI") with a small margin
                # and run the keypoint model on the crop only.
                # ----------------------------------------------------------------------
                pad_x, pad_y = 0.15 * (x2 - x1), 0.15 * (y2 - y1)
                cx1, cy1 = int(max(0, x1 - pad_x)), int(max(0, y1 - pad_y))
                cx2, cy2 = int(x2 + pad_x), int(y2 + pad_y)
                crop = frame[cy1:cy2, cx1:cx2]
                kp_result = keypoint_model.predict(crop, verbose=False)[0]
                if kp_result.keypoints is None or len(kp_result.boxes) == 0:
                    continue
                kpts = kp_result.keypoints.data[0].cpu().numpy()  # (14, 3): x, y, conf
                kpts[:, 0] += cx1  # crop coordinates -> frame coordinates
                kpts[:, 1] += cy1

                # ----------------------------------------------------------------------
                # Step 4: homography per facet (paper Eq. 1-3).
                # Needs 5+ confident keypoints (4 is the math minimum, but 4-point fits are
                # noisy and this also drops the 4-point roof facet). RANSAC ignores a
                # bad point or two.
                #
                # Occlusion: a nearer vehicle (box bottom lower in the image) can hide part
                # of this car, giving wrong keypoints and flow. Drop any facet whose outline
                # is more than 15% covered by nearer boxes, parked cars included.
                # ----------------------------------------------------------------------
                nearer = np.zeros(gray.shape, np.uint8)
                for bx1, by1, bx2, by2 in result.boxes.xyxy.tolist():
                    if by2 > y2:
                        nearer[int(by1):int(by2), int(bx1):int(bx2)] = 1
                facets = {}
                for name, points in template.items():
                    ids = [i for i in points if kpts[i, 2] >= KPT_CONF]
                    if len(ids) < 5:
                        continue
                    pixels = kpts[ids, :2].astype(np.float32)
                    meters = np.array([points[i] for i in ids], np.float32)
                    H, _ = cv2.findHomography(pixels, meters, cv2.RANSAC, 0.15)
                    if H is None:
                        continue
                    outline = cv2.convexHull(pixels)
                    mask = np.zeros(gray.shape, np.uint8)
                    cv2.fillConvexPoly(mask, outline.astype(np.int32), 1)
                    if (mask & nearer).sum() <= 0.15 * mask.sum():
                        facets[name] = (H, outline)
                if facets:
                    facets_now[track_id] = facets

        # This frame's homographies are used with the NEXT frame's flow (paper: one-
        # frame latency; the homography is re-fitted every frame).
        prev_gray, prev_facets = gray, facets_now

        # --------------------------------------------------------------------------
        # Debug video (optional): white = every detected box, green = facet outlines
        # used for speed, yellow = speed measured since the previous processed frame.
        # --------------------------------------------------------------------------
        if args.debug_video:
            for x1, y1, x2, y2 in result.boxes.xyxy.int().tolist():
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            for track_id, facets in facets_now.items():
                for _, outline in facets.values():
                    cv2.polylines(frame, [outline.astype(np.int32)], True, (0, 255, 0), 2)
                if track_id in speeds:
                    x, y = outline.min(axis=(0, 1)).astype(int)
                    cv2.putText(frame, f"{speeds[track_id]:.1f} km/h", (x, y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
            if debug_writer is None:
                debug_writer = cv2.VideoWriter(args.debug_video, cv2.VideoWriter_fourcc(*"mp4v"),
                                               fps, (frame.shape[1], frame.shape[0]))
            debug_writer.write(frame)

    with open(args.output, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "track_id", "speed_kmh"])
        writer.writerows(rows)
    if debug_writer is not None:
        debug_writer.release()
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
