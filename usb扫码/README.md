# USB 摄像头扫码

适用于 Linux（Debian / Ubuntu / 鲁班猫 ARM64），使用 USB 摄像头识别二维码及常见一维条形码，如 Code 128、Code 39、EAN-13、EAN-8、UPC。支持同一画面多个码、识别框、中文内容、重复过滤和 CSV 保存。

## 启动

在本文件所在目录打开终端：

```bash
# 首次部署时安装依赖；当前远程机器的依赖已安装
./install.sh

# 插入 USB 摄像头后查看设备
./start.sh --list-cameras

# 本机图形桌面：显示摄像头画面
./start.sh

# 便携屏：全屏显示摄像头和识别框
./start.sh --fullscreen --fourcc MJPG

# SSH / 远程终端：不显示画面，识别内容输出到终端
./start.sh --no-preview
```

自动选择只考虑 USB 视频采集节点，不会误选 RK3588 的板载 ISP 或统计节点。当前没有可用的 USB 摄像头时，程序提示后退出；插入设备后重新启动即可。

画面中按 `Q` / `Esc` 或关闭窗口退出；终端按 `Ctrl+C` 退出。无图形显示环境时自动关闭预览；远程连接即使存在 `DISPLAY`，也建议明确加 `--no-preview`。

视频下方会显示解析出的实际内容、码类型和时间；码离开画面后，最近一次结果继续保留。Qt 版 OpenCV 配合文泉驿正黑字体可直接显示中文；当前远程设备已具备该环境。多个码分行显示，过长的内容显示预览，完整内容保存在 CSV 中。

## 常用命令

安装图形界面快捷方式：`/usr/bin/python3 install_shortcut.py`。会创建桌面文件和应用列表入口，并加入 GNOME 收藏栏。当前系统的 GNOME 未启用桌面图标扩展，可按 `Super` 键，在收藏栏或应用列表点击“USB扫码”。快捷方式通过 `preview_window.py` 全屏显示后台扫码服务的画面和识别结果，多次点击不会重复打开窗口。关闭窗口后，后台扫码和串口发送继续运行。窗口日志在程序目录的 `preview.log`。

后台服务启用时，查看画面请点击桌面“USB扫码”；需要手动运行 `start.sh` 调试时，先执行 `sudo systemctl stop usb-qr-f407.service` 释放摄像头和串口。

```bash
# 指定 --list-cameras 列出的设备，编号 20 等同于 /dev/video20
./start.sh --camera /dev/video20 --no-preview

# 使用稳定的设备路径（若系统提供，优先选带 video-index0 的视频节点）
./start.sh --camera /dev/v4l/by-id/你的摄像头-video-index0 --no-preview

# 指定分辨率和视频格式；以摄像头实际支持的格式为准
./start.sh --width 640 --height 480 --fourcc YUYV
./start.sh --width 1280 --height 720 --fourcc MJPG

# 首次识别成功后退出，最多运行约 30 秒
./start.sh --no-preview --once --timeout 30

# 同一码每隔 5 秒最多输出一次，指定结果文件
./start.sh --no-preview --cooldown 5 --output ./data/scans.csv

# 识别一张图片，无需摄像头和图形桌面
./start.sh --image ./二维码.png

# 查看全部参数
./start.sh --help
```

`--width` / `--height` / `--fps` 是请求值，程序会打印设备实际采用的分辨率。`--timeout` 在帧读取之间检查，设备驱动阻塞时可能延迟退出。断开摄像头导致连续读取失败时，程序报错退出，不自动重连。

## 输出

终端标准输出每次识别产生一行 JSON；状态和错误信息输出到标准错误，便于接入其他程序。扫码文本只作为数据输出，不会自动执行或打开。

```json
{"timestamp": "2026-10-27T16:00:00+08:00", "type": "QRCODE", "data": "扫码成功", "source": "/dev/video20"}
```

默认追加保存到程序目录的 `results.csv`，字段为 `timestamp,type,data,source`，编码为 UTF-8 BOM，便于表格软件读取中文。每条结果立即刷新；重新运行保留原记录。默认同一类型、同一内容的码在 2 秒内不重复输出，持续出现在画面中时每隔 2 秒可以再次输出。用 `--cooldown 0` 关闭去重。内容优先按 UTF-8 解码，其次尝试 GB18030。

退出码：`0` 正常停止或识别成功；`1` 依赖、设备或运行错误；`2` 参数错误、图片未识别出码或运行超时且没有识别结果。

## 排查

- **没有 USB 设备**：检查连接线、USB 接口和供电；运行 `v4l2-ctl --list-devices`。系统中的 `/dev/video-camera0` 等别名不一定是 USB 摄像头。
- **权限不足**：运行 `ls -l /dev/video*` 和 `id`。若当前用户不在 `video` 组，可由管理员执行 `sudo usermod -aG video "$USER"`，然后重新登录。
- **打开失败**：关闭其他占用摄像头的软件，检查 `--camera` 路径。
- **读取失败**：先用 `v4l2-ctl -d /dev/video20 --list-formats-ext` 查看设备支持的格式，再调整分辨率及 `--fourcc`。
- **图形窗口报错**：远程终端使用 `--no-preview`。
- **识别不稳定**：保证码完整入镜、对焦清楚、亮度足够、减少反光；更小的码可提高分辨率或靠近摄像头。

## 验证

```bash
/usr/bin/python3 -m unittest discover -s tests -v
```

测试使用生成的二维码和 EAN-13 图片验证实际解码，并检查多码、中文、去重、CSV 及 USB 设备选择。摄像头硬件采集仍需插入 USB 摄像头后验证。

依赖参考：[OpenCV VideoCapture](https://docs.opencv.org/4.6.0/d8/dfe/classcv_1_1VideoCapture.html)、[pyzbar 官方说明](https://github.com/NaturalHistoryMuseum/pyzbar)。

## 向 F407 串口发送识别结果

```bash
./start.sh --serial /dev/ttyS9 --baud 115200
# 无显示器时：
./start.sh --no-preview --serial /dev/ttyS9 --baud 115200
```

当前鲁班猫 4 V1 已启用 UART9（`/dev/ttyS9`）。默认 115200、8 数据位、
无校验、1 停止位（8N1）、无流控，F407 配置必须一致。

每次识别发送一帧，格式为：

```text
帧头（2 字节） + 二维码内容（UTF-8，变长） + 帧尾（2 字节）
AA 55         + 内容字节                     + 55 AA
```

帧头、帧尾为实际二进制字节，不是字符串 `"AA55"` 或 `"55AA"`。
例如识别到 `123+321`，发送 11 字节：

```text
AA 55 31 32 33 2B 33 32 31 55 AA
```

不再追加 `\r\n`；F407 原来按换行收包的程序需要改为按帧头和帧尾收包。
中文按 UTF-8 发送，长度按字节计算。这个版本没有长度字段或校验和。
同一码默认每 2 秒最多发送一次，可用 `--cooldown 5` 调整。
`--serial-format json` 将内容部分换为完整的 UTF-8 JSON 记录，使用相同的帧头和帧尾；
F407 先拆帧，再解析 JSON 的 `data` 字段。默认 `text` 模式直接传输二维码内容，
内容中的换行也属于数据，不作为帧结束标记。
串口打开或发送失败会报错退出；没有自动重连、ACK 或重传机制。成功写入不代表 F407 已确认收到。
原有 CSV 和终端输出继续保留。开机服务自动启用 UART9 发送；桌面快捷方式显示同一服务的识别画面，不额外打开摄像头或串口。

鲁班猫 4 V1 的 40Pin 接线（编号均为物理引脚号）：

| 鲁班猫 | F407 |
|---|---|
| 35 脚：UART9 TX | 接收程序使用的 USART RX |
| 34 脚：GND | GND |
| 22 脚：UART9 RX（可选，仅回传时使用） | 同一 USART TX |

只发送二维码数据时，连接 TX → RX 和 GND → GND 两根线即可。
两端使用 3.3V TTL 电平，各自供电，无需连接 5V 引脚。
引脚参考：[野火官方 40Pin 文档](https://doc.embedfire.com/linux/rk3588/quick_start/zh/latest/quick_start/40pin/40pin.html)。

F407 应使用中断或 DMA 连续接收：先寻找 `AA 55`，再累计内容到 `55 AA`，
去掉帧头和帧尾后得到二维码内容。应支持半帧、连续多帧，并在缓冲区溢出或
半帧超时时清空当前帧并重新寻找帧头。结束标记 `55 AA` 不会出现在有效 UTF-8 内容中。
串口无权限时检查 `ls -l /dev/ttyS9`，Debian/Ubuntu 通常需要加入 dialout 组并重新登录。

## 开机自动扫码并发送到 F407

本机使用系统服务 `usb-qr-f407.service`，以 `cat` 用户在后台运行，无需登录桌面，
默认不弹出窗口；点击桌面“USB扫码”可查看全屏预览，关闭窗口不影响自动发送。USB 摄像头和 UART9 就绪后自动开始识别，通过
`/dev/ttyS9` 以 115200、8N1 发送 `AA 55 + UTF-8 内容 + 55 AA`。
同一码持续入镜时，默认每隔 2 秒发送一次。

`auto_scan.py` 每 3 秒等待 USB 摄像头和串口；设备未接入时不会反复刷错误日志。
运行中摄像头断开、串口发送报错或程序退出后，systemd 等待 3 秒重启，
重新查找 USB 摄像头。服务独占 `.preview.lock` 并负责采集和发送；桌面窗口使用
独立的 `.preview-window.lock`，通过 `/run/usb-qr-f407/preview.json` 获取图像和识别结果。
摄像头使用 MJPG 请求 1280×720、30 帧/秒；仅在窗口打开时发布预览，每秒最多 30 帧，
实际帧率取决于摄像头、识别处理和桌面绘图速度，避免后台无人查看时的图像编码开销。

在本目录安装和启用（本机部署时执行一次）：

```bash
sudo install -m 644 systemd/usb-qr-f407.service /etc/systemd/system/usb-qr-f407.service
sudo systemctl daemon-reload
sudo systemctl enable --now usb-qr-f407.service
```

常用管理命令：

```bash
# 状态：缺少摄像头时显示“等待 USB 摄像头接入”
systemctl status usb-qr-f407.service --no-pager

# 实时查看识别结果及错误
journalctl -u usb-qr-f407.service -f

# 临时停止；停止后可手动启动带预览的扫码程序
sudo systemctl stop usb-qr-f407.service

# 恢复后台运行
sudo systemctl start usb-qr-f407.service

# 取消开机自启并停止
sudo systemctl disable --now usb-qr-f407.service
```

识别结果仍追加保存到本目录 `results.csv`。终端日志中的识别记录不代表
F407 已确认接收，F407 需要按上述帧格式实现串口接收程序。
