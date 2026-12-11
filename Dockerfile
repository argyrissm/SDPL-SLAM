# SDPL-SLAM (IROS 2024) - headless replication image
#
# Ubuntu 18.04 + OpenCV 3.4.16 with contrib (optflow, line_descriptor, xfeatures2d) built from
# source (apt OpenCV 3.2 lacks SOLVEPNP_AP3P and xfeatures2d; authors used 3.4), Eigen 3.3, CSparse. Builds 3rdparty/line_descriptor, the bundled modified g2o
# and libObjSLAM + example/sdpl_slam from source (the committed prebuilt .so/binary are discarded).
# Build-time patches on the image copy only: drop the unused cv::viz::Viz3d member (no VTK) and add a
# missing #include <fstream> in System.cc.
#
# Build:
#   docker build --progress=plain -t osrr/argyrissm__sdpl-slam:demo .
# Data (KITTI raw 2011_09_26 drive 0013, 144 frames, preprocessed by the authors: depth, PWC-Net flow, Mask R-CNN masks, GT; 654 MB zip):
#   docker/fetch_data.sh /path/to/data        # -> /path/to/data/kitti_0013
# Run (CPU only, OpenCV windows go to Xvfb, prints camera/object errors and [demo] RESULT):
#   docker run --rm --name osrr_sdpl -v /path/to/data:/data osrr/argyrissm__sdpl-slam:demo
#   (optional: -e SEQ=/data/<seq> -e CONFIG=/opt/sdpl/example/omd.yaml for the OMD sequence)
FROM ubuntu:18.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake pkg-config \
      wget ca-certificates unzip libgtk2.0-dev libpng-dev libjpeg-dev libtiff-dev \
      libeigen3-dev libsuitesparse-dev \
      xvfb xauth \
    && rm -rf /var/lib/apt/lists/*

ARG JOBS=3
ARG OPENCV_VERSION=3.4.16
RUN mkdir -p /tmp/cv && cd /tmp/cv \
    && wget -q https://github.com/opencv/opencv/archive/${OPENCV_VERSION}.tar.gz -O cv.tgz \
    && wget -q https://github.com/opencv/opencv_contrib/archive/${OPENCV_VERSION}.tar.gz -O cvc.tgz \
    && tar xzf cv.tgz && tar xzf cvc.tgz && mkdir build && cd build \
    && cmake ../opencv-${OPENCV_VERSION} -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/usr/local \
         -DOPENCV_EXTRA_MODULES_PATH=/tmp/cv/opencv_contrib-${OPENCV_VERSION}/modules \
         -DBUILD_LIST=core,imgproc,photo,objdetect,videoio,imgcodecs,highgui,features2d,calib3d,video,optflow,ximgproc,line_descriptor,xfeatures2d,flann,ml,shape \
         -DOPENCV_ENABLE_NONFREE=ON -DWITH_CUDA=OFF -DWITH_IPP=OFF -DWITH_OPENCL=OFF -DWITH_VTK=OFF -DWITH_GTK=ON \
         -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_opencv_apps=OFF -DBUILD_opencv_python2=OFF -DBUILD_opencv_python3=OFF \
    && make -j${JOBS} && make install && ldconfig && rm -rf /tmp/cv
COPY . /opt/sdpl
WORKDIR /opt/sdpl
# Drop the prebuilt artifacts shipped in the repo (built against OpenCV 3.4 on 16.04).
RUN rm -f lib/*.so example/sdpl_slam 3rdparty/line_descriptor/lib/*.so dependencies/g2o/lib/*.so \
    && rm -rf build 3rdparty/line_descriptor/build dependencies/g2o/build \
    && sed -i 's|^\(\s*cv::viz::Viz3d mWindow;\)|// [osrr] unused member, OpenCV built without viz/VTK: \1|' include/Tracking.h \
    && sed -i 's|^#include <thread>|#include <thread>\n#include <fstream>  // [osrr] was pulled in transitively by opencv viz headers|' src/System.cc \
    && mkdir -p 3rdparty/line_descriptor/build && cd 3rdparty/line_descriptor/build \
    && cmake .. -DCMAKE_BUILD_TYPE=Release && make -j${JOBS} \
    && mkdir -p /opt/sdpl/dependencies/g2o/build && cd /opt/sdpl/dependencies/g2o/build \
    && cmake .. -DCMAKE_BUILD_TYPE=Release && make -j${JOBS} \
    && mkdir -p /opt/sdpl/build && cd /opt/sdpl/build \
    && cmake .. -DCMAKE_BUILD_TYPE=Release && make -j${JOBS} \
    && ls -la /opt/sdpl/example/sdpl_slam

COPY docker/run_demo.sh /usr/local/bin/run_demo.sh
RUN chmod +x /usr/local/bin/run_demo.sh
ENV SEQ=/data/kitti_0013 CONFIG=/opt/sdpl/example/kitti.yaml
CMD ["/usr/local/bin/run_demo.sh"]
