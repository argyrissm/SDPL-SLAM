---
venue: IROS
year: 2024
repo: argyrissm__SDPL-SLAM
url: https://github.com/argyrissm/SDPL-SLAM
commit: 11f6f54
paper: "SDPL-SLAM: Introducing Lines in Dynamic Visual SLAM and Multi-Object Tracking"
languages: C++
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/run_demo.sh, docker/fetch_data.sh
base_image: ubuntu:18.04
gpu_required: "no"
data: downloaded authors' preprocessed KITTI raw 2011_09_26 drive 0013 (RGB, depth, PWC-Net flow, Mask R-CNN masks, camera/object GT; 654 MB zip, 144 frames)
demo: runs example/sdpl_slam (points + lines, flow-optimized, local + full batch BA) on KITTI 0926-0013 under Xvfb and prints camera / object relative motion errors from Tracking::GetMetricError
run_command: docker build --progress=plain -t osrr/argyrissm__sdpl-slam:demo . && docker/fetch_data.sh <data> && docker run --rm --name osrr_sdpl -v <data>:/data osrr/argyrissm__sdpl-slam:demo
result: success
result_detail: "KITTI 0926-0013, 143 frames in 54 s CPU: camera Et 0.0731 m / ER 0.0582 deg, objects Et 1.465 m / ER 0.353 deg (paper Table I w. FO: 0.074/0.058, 1.465/0.355); exit 0, [demo] RESULT: PASS"
fixes: "apt OpenCV 3.2 lacks cv::SOLVEPNP_AP3P and xfeatures2d -> OpenCV 3.4.16 + contrib from source (nonfree, reduced BUILD_LIST incl. photo/objdetect for legacy opencv/cv.h); unused cv::viz::Viz3d member in Tracking.h removed in image copy (no VTK); missing #include <fstream> in System.cc added in image copy; prebuilt committed .so/binary discarded and rebuilt; cv::imshow windows -> xvfb-run; Results/ dir must exist in CWD for Metrix_error.txt"
image_size: 732 MB
build_minutes: 9
work_minutes: 40
date: "2026-12-06"
---

## Summary
SDPL-SLAM (VDO-SLAM extended with static and dynamic line features, flow-based line matching and line terms in camera, object-motion, local and full batch optimization) builds in Docker on Ubuntu 18.04 with OpenCV 3.4.16 + contrib compiled from source, and runs headless (Xvfb) on the authors' preprocessed KITTI raw sequence 0926-0013 (the only KITTI sequence linked from the README). No neural network is run: depth, PWC-Net flow and Mask R-CNN masks are part of the download. The run takes 54 s on CPU for 143 frames, and the final metrics (after full batch optimization) match the paper's Table I row 0926-0013 "Ours (w. FO)" to the third decimal: camera Et 0.073 m vs 0.074, ER 0.058 deg vs 0.058; objects Et 1.465 m vs 1.465, ER 0.353 deg vs 0.355.

## Repository
- C++11 CMake project (`libObjSLAM.so` + `example/sdpl_slam`), modified g2o in `dependencies/g2o`, custom LSD/LBD in `3rdparty/line_descriptor`; `build.sh` builds the three in order.
- The repo also commits prebuilt binaries (`lib/libObjSLAM.so`, `example/sdpl_slam`, built on Ubuntu 16.04 with OpenCV 3.4 incl. `viz`); they are deleted and rebuilt inside the image.
- Input: `image_0/`, `depth/`, `flow/*.flo`, `semantic/*.txt`, `times.txt`, `pose_gt.txt`, `object_pose.txt`. Data links (Google Drive) for KITTI 0926-0013 and OMD swinging_4_unconstrained are in the README.
- No upstream Docker, no tests. Lines are enabled by a `#define USE_LINE` in `Tracking.cc` (default on, i.e. the paper's "w. FO" configuration).

## Steps
1. Read README/CMake/source. Dependencies: OpenCV >= 3 with contrib (`optflow`, `line_descriptor`, `xfeatures2d`), Eigen3, CSparse. Ends by printing `average error (Camera)` / `(Over All Objects)` from `Tracking::GetMetricError` at the last frame (before and after full batch BA for KITTI).
2. Downloaded the KITTI sequence with gdown (Drive id 1zdgelbpe0O4MDkLi6HvDUnFfUedEz_l0, `kitti_0013.zip`, 654 MB; 145 images, 144 flows). It is KITTI raw 2011_09_26 drive 0013 (paper row 0926-0013).
3. Build 1: ubuntu:18.04 with apt `libopencv-dev libopencv-contrib-dev` (3.2):
   `Tracking.cc:2779: error: 'SOLVEPNP_AP3P' is not a member of 'cv'`, `Frame.cc:9: fatal error: opencv2/xfeatures2d.hpp: No such file`.
   -> Build OpenCV 3.4.16 + contrib from source (the authors' 3.4 line), `OPENCV_ENABLE_NONFREE=ON`, reduced `BUILD_LIST`, no CUDA/IPP/OpenCL, `make -j3`.
4. Build 2: `/usr/local/include/opencv/cv.h:65: fatal error: opencv2/photo/photo_c.h` -> added `photo,objdetect,videoio` to the module list.
5. Build 3: `Tracking.h:180: error: 'viz' in namespace 'cv' does not name a type` and `System.cc:74: aggregate 'std::ofstream save_objmot' has incomplete type`. `cv::viz::Viz3d mWindow` is never used; `<fstream>` came transitively via viz/VTK headers in the authors' build. Rather than adding VTK, the Dockerfile seds the image copy: comment out the member and add `#include <fstream>` to System.cc (upstream files untouched).
6. Build 4 succeeded (OpenCV layer ~7 min, SDPL ~1.5 min at -j3). Image 732 MB.
7. Demo script: `xvfb-run` for the `cv::imshow` windows; creates `Results/` in the CWD (otherwise `Metrix_error.txt` is silently not written); greps both metric blocks; PASS if exit 0 and both camera and object averages are printed.

## Result
```
[demo] sequence: /data/kitti_0013  config: /opt/sdpl/example/kitti.yaml
[demo] sdpl_slam exit code 0, 54 s, frames processed: 143
[demo] ---- metric errors (relative motion error per frame, t: m, R: deg) ----
[demo] block 1 = after tracking + local batch BA; block 2 = after full batch optimization (KITTI only)
average error (Camera): t: 0.073156 R: 0.058351
average error (Over All Objects): t: 0.152168 R: 0.769082
average error of Object 1:  t: 0.137952 R: 0.731709 TrackCount: 58
average error of Object 2:  t: 0.156819 R: 0.792405 TrackCount: 32
average error of Object 8:  t: 0.127027 R: 0.516401 TrackCount: 5
average error of Object 9:  t: 0.184157 R: 0.770318 TrackCount: 7
average error of Object 10:  t: 0.296555 R: 1.438088 TrackCount: 4
average error (Camera): t: 0.073149 R: 0.058209
average error (Over All Objects): t: 1.465421 R: 0.353063
average error of Object 1:  t: 1.496867 R: 0.326815 TrackCount: 58
...
[demo] RESULT: PASS
```

Comparison with paper Table I, row 0926-0013 (Et [m], ER [deg]):

| | Camera Et | Camera ER | Objects Et | Objects ER |
|---|---|---|---|---|
| Paper, Ours (w. FO) | 0.074 | 0.058 | 1.465 | 0.355 |
| Paper, VDO-SLAM | 0.076 | 0.059 | 0.139 | 0.390 |
| This run, after full batch BA | 0.0731 | 0.0582 | 1.465 | 0.353 |
| This run, before full batch BA | 0.0732 | 0.0584 | 0.152 | 0.769 |

The log shows 142 line-based camera pose optimizations and 8 partial (sliding window) batch optimizations with lines; about 600-700 lines detected per image.

## How to reproduce
```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/argyrissm__SDPL-SLAM.git
cd argyrissm__SDPL-SLAM
docker build --progress=plain -t osrr/argyrissm__sdpl-slam:demo .
docker/fetch_data.sh $PWD/data    # -> data/kitti_0013 (gdown)
docker run --rm --name osrr_sdpl -v $PWD/data:/data:ro \
  -v $PWD/out:/tmp/sdpl_out osrr/argyrissm__sdpl-slam:demo
```
Full log and outputs (g2o graphs, `Results/Metrix_error.txt`, `feat.png`) land in the mounted `/tmp/sdpl_out`. OMD: fetch Drive id 1vNSPRcxiDF4f7gsgFkDubGbqQjy1lPdJ and run with `-e SEQ=/data/<omd_dir> -e CONFIG=/opt/sdpl/example/omd.yaml` (not run here).

## Limitations / notes
- Only one sequence (KITTI 0926-0013) was run; the other 12 KITTI sequences and OMD are not provided preprocessed by the authors in the README (OMD has a link; not run, time box / one sequence requested).
- CPU only; no GPU is needed by this code. Host was shared (load ~10 on 16 cores).
- The paper's object Et 1.465 m for 0926-0013 (10x VDO-SLAM's 0.139) is reproduced exactly, and the log shows it comes from the full batch optimization step: before it, object Et is 0.152 m. So the paper's reported object translation error for this sequence reflects a degradation introduced by the full BA with lines (the paper attributes 0013's worse object result to non-rigid cyclists).
- The near-exact match suggests the run is essentially deterministic given the precomputed inputs (a time-seeded cv::RNG exists in Tracking but did not change the numbers noticeably); only one run was made.
- Image-copy patches (viz member, `<fstream>`) do not affect the algorithm. `-march=native` from upstream CMake is kept, so the image is tied to the build host CPU family.
