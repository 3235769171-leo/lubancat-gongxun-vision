# LubanCat 工训智能物流搬运视觉工程 (`lubancat-gongxun-vision`)

面向中国大学生工程实践与创新能力大赛（工创赛）**智能物流搬运**赛项，运行在 **鲁班猫 4（RK3588S / Linux V4L2）** 上的完整机器视觉与扫码通信套件，配套 STM32F407 下位机（串口通信）。

## 目录结构

```text
lubancat-gongxun-vision/
├── cyqm_vision_gongxun_完整原项目/   # 核心视觉主工程（畸变矫正、转盘/物料/三圆环/叠放位识别、副摄后台扫码）
│   ├── README.md                    # 视觉主工程详细说明
│   └── code/
│       ├── main.py                  # 视觉主程序入口（支持串口指令切换与键盘手动调试）
│       ├── material_pickup_detector.py  # 高位转盘六色物料识别（HSV+自适应LAB防串色、跨颜色NMS、One-Euro测速、外推门控）
│       ├── turntable_detector.py    # 低位转盘外圆亚像素圆心定位
│       ├── ring_station_detector.py # 粗加工/暂存区三圆环工位定位与偏航角计算
│       ├── stacked_ring_detector.py # 第二层码垛（中环 + 上下基准长直线）定位
│       ├── camera_controls.py       # V4L2 曝光、增益与白平衡自动锁定工具
│       ├── vision_io.py             # 无积压最新帧采集线程与副 USB 摄像头热插拔后台扫码器
│       ├── turntable_serial.py      # 非阻塞自重连串口协议（与下位机通信）
│       ├── 颜色标定.py               # 六色 HSV 可视化框选与滑条标定工具（带鼠标实时 HSV 读数）
│       ├── 物料抓取区域标定.py       # 高位活动区与左/右/下抓取区交互标定工具
│       ├── 转盘参数设置.py           # 转盘检测可视化调参工具
│       ├── 叠放位直线标定.py         # 码垛双直线搜索范围标定工具
│       ├── 串口通信协议.md           # 上下位机完整通信帧定义
│       ├── config/                  # 相机内参、V4L2 锁定参数及各模式 JSON 配置
│       └── tests/                   # 离线回归测试套件
├── 工训视觉启动器/                   # 鲁班猫桌面 / 应用菜单统一启动器（单实例锁与设备占用保护）
│   ├── 启动工具.py
│   ├── 桌面图标使用说明.txt
│   └── 桌面快捷方式/
└── usb扫码/                         # 独立 USB 二维码/条形码扫描模块（双摄自动避开主视觉相机）
    ├── scanner.py
    ├── auto_scan.py
    ├── systemd/usb-qr-f407.service
    └── tests/
├── ros2_lidar_navigation/           # ROS 2 Jazzy 二维激光雷达建图、赛场障碍物检测与路径跟踪模块
│   ├── ros_ws/
│   │   ├── src/cspc_lidar_sdk_ros2/ # 二维激光雷达 C++ ROS 2 驱动包（/scan 与 /point_cloud）
│   │   ├── src/field_obstacle/      # 赛场矮柱障碍物检测、路线避障规划、路径跟踪与仿真 ROS 2 包
│   │   ├── rviz-*.rviz              # 雷达、场地模型与建图 RViz2 可视化配置
│   │   └── static-slam.yaml         # 静止建图参数配置
│   ├── 雷达启动/                    # 一键启动/停止雷达、检查误差、仿真放障碍物与打开 RViz 脚本
│   ├── 静止建图/                    # 激光静止建图配置与示例地图
│   ├── 场地模型/                    # 工创赛场地尺寸与参数配置
│   ├── stm32_guide.md               # STM32 底盘开发与通信对接指南
│   └── STM32底盘开发与通信对接文档.docx
```

## 核心特性

1. **全画幅畸变矫正与多模态定位**：基于 `1280×720 @ 30FPS` MJPG 采集与定点 `remap` 畸变矫正，覆盖**转盘圆心（`A`）**、**高位三工位六色物料（`M`）**、**三圆环对位（`R`）**、**码垛中环+双直线（`S`）**与**两点像素测距（`D`）**。
2. **高鲁棒物料识别链路**：
   - 启动时自动通过 `v4l2-ctl` 锁定相机曝光与增益，消除环境光波动引发的阈值漂移；
   - **HSV + 自适应场景 LAB 色度防串色** + **重叠像素色相中心消歧** + **跨颜色空间 NMS 去重**；
   - **One-Euro 自适应低通滤波 + 跨帧时间窗测速 + 短时外推入框门控（Lookahead Gate）**，兼顾静止抗抖与运动零滞后；
   - 右下角实时叠加 **六色分割调试小窗**，标定界面实时显示 **鼠标指向像素 HSV 值**。
3. **双 USB 摄像头即插即用**：
   - 主视觉固定绑定 `HBVCAM` 广角摄像头；
   - 插入第二颗普通免驱 USB 摄像头后，主程序后台线程（`--qr-device auto`）或独立 `usb扫码` 会自动识别副摄进行二维码扫描，并通过共用串口上报 `AA 55 <正文> 55 AA` 及更新车载任务码大屏，互不抢占相机与串口。
4. **ROS 2 Jazzy 激光雷达避障与路径跟踪（`ros2_lidar_navigation`）**：
   - 配套 `d6-ros2` 容器运行 `cspc_lidar_sdk_ros2` 雷达驱动与 `field_obstacle` 赛场障碍物识别/路线规划/路径跟踪节点，支持离线雷达仿真与 RViz2 场地可视化（详见 `ros2_lidar_navigation/雷达启动/使用说明.md` 与 `ros2_lidar_navigation/stm32_guide.md`）。

## 快速使用

```bash
# 1. 通过统一启动器打开主程序或各标定工具（推荐，在鲁班猫桌面环境执行）
DISPLAY=:0 python3 工训视觉启动器/启动工具.py main --run      # 视觉主程序
DISPLAY=:0 python3 工训视觉启动器/启动工具.py color --run     # 六色 HSV 标定
DISPLAY=:0 python3 工训视觉启动器/启动工具.py regions --run   # 物料抓取区域标定
DISPLAY=:0 python3 工训视觉启动器/启动工具.py turntable --run # 转盘参数设置
DISPLAY=:0 python3 工训视觉启动器/启动工具.py stacked --run   # 叠放位直线标定

# 2. 查看或调整锁定的摄像头曝光与增益参数
cd cyqm_vision_gongxun_完整原项目/code
python3 camera_controls.py --status
python3 camera_controls.py --set exposure_time_absolute=260 gain=48 --save

# 3. 运行全部离线单元测试（无需连接摄像头）
python3 -m unittest discover -s cyqm_vision_gongxun_完整原项目/code/tests -p "test_*.py" -v
python3 -m unittest discover -s usb扫码/tests -p "test_*.py" -v
```
