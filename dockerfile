# ---- 0. ベースイメージ -------------------------------------------------------
FROM nvidia/cuda:11.8.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive

# ---- 0.5. APT ソースを HTTPS に切り替え ----------------------------------------
RUN sed -i 's|http://archive.ubuntu.com/ubuntu|https://archive.ubuntu.com/ubuntu|g' /etc/apt/sources.list && \
    sed -i 's|http://security.ubuntu.com/ubuntu|https://security.ubuntu.com/ubuntu|g' /etc/apt/sources.list

# ---- 1. 共通ツール + OpenGL/GLX ライブラリ -----------------------------------
    RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        apt-transport-https \
        ca-certificates \
        build-essential \
        git \
        cmake \
        wget \
        unzip \
        patchelf \
        python3 \
        python3-pip \
        python3-dev \
        libgl1-mesa-glx \
        libgl1-mesa-dri \
        libglu1-mesa \
        libglfw3-dev \
        libglew-dev \
        libxi6 \
        libxi-dev \
        libxrender1 \
        libxrandr2 \
        libxrandr-dev \
        libx11-dev \
        libxext-dev \
        libxinerama-dev \
        libxcursor-dev \
        libxfixes-dev \
        libxmu-dev \
        libxpm-dev \
        libyaml-cpp-dev \
        libboost-all-dev \
        xvfb \
        gnupg \
        lsb-release \
        mesa-utils \
        vim \
    && update-ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# ---- 1.5. ROS2 Humble リポジトリとインストール -----------------------------
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      curl \
      gnupg \
      lsb-release \
    && \
    curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
      | gpg --dearmor \
      > /usr/share/keyrings/ros-archive-keyring.gpg \
    && \
    echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] \
      http://packages.ros.org/ros2/ubuntu $(lsb_release -cs) main" \
      > /etc/apt/sources.list.d/ros2.list \
    && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
      ros-humble-rmw-cyclonedds-cpp \
      ros-humble-rosidl-generator-dds-idl \
      python3-colcon-common-extensions \
      ros-humble-common-interfaces \
      ros-humble-ros-base \
    && rm -rf /var/lib/apt/lists/*

# ---- 2. VirtualGL (直接ダウンロード) ----------------------------------------
RUN wget -q https://github.com/VirtualGL/virtualgl/releases/download/3.1.1/virtualgl_3.1.1_amd64.deb && \
    dpkg -i virtualgl_3.1.1_amd64.deb || apt-get install -y -f && \
    rm virtualgl_3.1.1_amd64.deb

# ---- 3. git クローン & ビルド（/opt 配下にソースを残す） ------------------------
# Unitree SDK2
RUN git clone https://github.com/unitreerobotics/unitree_sdk2.git /opt/unitree_sdk2 && \
    mkdir -p /opt/unitree_sdk2/build && \
    cd /opt/unitree_sdk2/build && \
    cmake .. -DCMAKE_INSTALL_PREFIX=/opt/unitree_robotics && \
    make -j$(nproc) && \
    make install && \
    chown -R 1000:1000 /opt/unitree_sdk2

# Unitree ROS2
RUN git clone https://github.com/unitreerobotics/unitree_ros2.git /opt/unitree_ros2 && \
    chown -R 1000:1000 /opt/unitree_ros2 && \
    cd /opt/unitree_ros2/cyclonedds_ws && \
    /bin/bash -c "source /opt/ros/humble/setup.bash && colcon build && source install/setup.bash"

# setup.shファイルの作成
RUN rm -f /opt/unitree_ros2/setup.sh && \
    printf '#!/bin/bash\necho "Setup unitree ros2 environment"\nsource /opt/ros/humble/setup.bash\nsource /opt/unitree_ros2/cyclonedds_ws/install/setup.bash\nexport RMW_IMPLEMENTATION=rmw_cyclonedds_cpp\nexport CYCLONEDDS_URI='"'"'<CycloneDDS><Domain><General><Interfaces>\n                            <NetworkInterface name="lo" priority="default" multicast="default" />\n                        </Interfaces></General></Domain></CycloneDDS>'"'"'\n' > /opt/unitree_ros2/setup.sh && \
    chmod +x /opt/unitree_ros2/setup.sh

# MuJoCo v3.2.7 をクローンしてビルド・インストール
RUN git clone --branch 3.2.7 --depth 1 https://github.com/google-deepmind/mujoco.git /opt/mujoco && \
    mkdir -p /opt/mujoco/build && \
    cd /opt/mujoco/build && \
    cmake .. && \
    make -j$(nproc) && \
    make install && \
    chown -R 1000:1000 /opt/mujoco

# ---- 4. Python バインディング ------------------------------------------------
RUN pip3 install --no-cache-dir mujoco gym lxml onnx onnxruntime onnxruntime-gpu matplotlib

# ---- 5. 環境変数設定 ---------------------------------------------------------
ENV LD_LIBRARY_PATH=/opt/mujoco/lib:$LD_LIBRARY_PATH
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=graphics,utility,compute
ENV LIBGL_ALWAYS_INDIRECT=0
ENV __GLX_VENDOR_LIBRARY_NAME=nvidia
ENV NVIDIA_REQUIRE_CUDA="cuda>=11.8"

# ---- 6. mujoco_menagerie リポジトリのクローンと環境変数設定 (Go1モデル用) --------
RUN git clone https://github.com/google-deepmind/mujoco_menagerie.git /opt/mujoco_menagerie
ENV MJCF_MENAGERIE_PATH=/opt/mujoco_menagerie

# ---- 7. 非 root ユーザ (uid=1000) --------------------------------------------
# mujoco_menagerie の権限を mujoco ユーザーに変更
RUN chown -R 1000:1000 /opt/mujoco_menagerie && \
    useradd -m -u 1000 mujoco && \
    mkdir -p /home/mujoco/projects

USER root
WORKDIR /home/mujoco/projects

# ---- 8. EntryPoint スクリプトの追加 ----------------------------------------
# ホスト側で作成した entrypoint.sh をコンテナ内にコピー
COPY entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh

# 起動時に必ず entrypoint.sh → CMD の順で実行
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["bash"]