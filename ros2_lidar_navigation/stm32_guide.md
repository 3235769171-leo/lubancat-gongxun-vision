# 27工创赛麦轮小车：STM32 底盘开发与鲁班猫通信对接文档

## 一、整体架构与分工

在本方案中，**鲁班猫 4（RK3588，跑 ROS 2）**负责高层感知与规划，**STM32 下位机**负责底层运动执行与里程计反馈。两者通过一根串口线（UART / USB-TTL，115200 波特率）以 **50 Hz（每 20 ms 一帧）** 双向通信。

| 模块 | 负责端 | 具体工作内容 |
|---|---|---|
| 雷达扫描与障碍物识别 | 鲁班猫 (ROS 2) | 读取 D6 激光雷达 `/scan`，识别随机障碍物坐标，判断 9 路口 12 路段的通行状态 |
| 任务状态机与路径规划 | 鲁班猫 (ROS 2) | 按“扫码 → 原料区 → 粗加工 → 暂存区 → … → 回启停区”顺序规划绕障路线 |
| 麦轮轨迹跟踪控制 | 鲁班猫 (ROS 2) | 根据目标航点与当前位置偏差，以 50 Hz 算出车体目标速度 `(vx, vy, wz)` 下发给 STM32 |
| **串口解析与安全看门狗** | **STM32** | 接收鲁班猫的速度与动作指令；**若超过 200 ms 未收到新指令，立即将 4 个电机停转** |
| **麦轮逆运动学解算** | **STM32** | 将车体目标速度 `(vx, vy, wz)` 解算为左前、右前、左后、右后 4 个轮子的目标线速度 |
| **四轮编码器测速与 PID** | **STM32** | 定时读取 4 路编码器脉冲，做速度环 PID 闭环，输出 PWM 驱动电机 |
| **IMU + 编码器里程计积分** | **STM32** | 用编码器算车体瞬时位移、**用陀螺仪 (IMU) 算航向角 yaw**，积分得到全场坐标 `(x, y, yaw)` |
| **状态回传与拨码开关** | **STM32** | 读取车上的启停区拨码开关（启停区 1 或 2）及机械臂完成标志，随里程计一起以 50 Hz 发回鲁班猫 |

## 二、坐标系与轮子编号约定（全队统一）

为了和 ROS 2 直接对接，**车体坐标系必须采用右手系**（站在车后方朝车头看）：

| 物理量 | 正方向定义 | 单位（协议传输） | 说明 |
|---|---|---|---|
| **车体 $+x$（前后速度 $v_x$）** | **车头正前方为正**，后退为负 | `mm/s`（整数） | 例如 `+350` 代表向前 `0.35 m/s` |
| **车体 $+y$（左右横移 $v_y$）** | **车体正左方为正**，向右横移为负 | `mm/s`（整数） | 例如 `-200` 代表向右横移 `0.20 m/s` |
| **车体 $+\omega_z$（旋转角速度）** | **从上往下看，逆时针旋转为正** | `mrad/s`（0.001 rad/s） | 例如 `+1000` 代表逆时针 `1.0 rad/s`（约 57.3°/s） |
| **全场航向角 `yaw`** | 开局车头所指方向（或赛场 $+x$ 轴），**逆时针为正** | `mrad`（0.001 rad） | 范围 `-3142 ~ +3142`（即 $-\pi \sim +\pi$） |
| **单个车轮转速 $v_{wheel}$** | **推动车体向前走时的轮子旋转方向为正** | `mm/s` | 4 个轮子均以“向前转”为正方向 |

**4 个麦克纳姆轮编号与安装检查（X 型布置）**：
- `FL`：左前轮（Front-Left）
- `FR`：右前轮（Front-Right）
- `RL`：左后轮（Rear-Left）
- `RR`：右后轮（Rear-Right）
- **安装核对**：从车底往上看，4 个轮子与地面接触的辊子轴线应组成一个 **X 形**（或从车顶往下看，4 个轮子最顶部的辊子延长线围成一个菱形/正方形）。如果装成 O 型，车将无法原地旋转或无法横移。

## 三、鲁班猫与 STM32 串口通信协议

- **物理接口**：UART（推荐 115200 波特率，8 位数据位，1 位停止位，无奇偶校验 `8N1`）
- **字节序**：小端序（Little-Endian，STM32 与 ARM64 鲁班猫原生一致，可直接用结构体接收）
- **通信周期**：双向均为 **50 Hz（20 ms）**

### 3.1 下行帧：鲁班猫 → STM32（定长 12 字节）

| 字节偏移 | 字段名 | C 类型 | 取值/单位 | 说明 |
|---|---|---|---|---|
| 0 | `head1` | `uint8_t` | `0xAA` | 固定帧头 1 |
| 1 | `head2` | `uint8_t` | `0x55` | 固定帧头 2 |
| 2~3 | `vx_mm_s` | `int16_t` | `mm/s` | 目标前后速度（前正后负，范围约 -600 ~ +600） |
| 4~5 | `vy_mm_s` | `int16_t` | `mm/s` | 目标左右速度（左正右负，范围约 -600 ~ +600） |
| 6~7 | `wz_mrad_s` | `int16_t` | `0.001 rad/s` | 目标旋转角速度（逆时针为正，范围约 -3000 ~ +3000） |
| 8 | `action_cmd` | `uint8_t` | `0 ~ 5` | 工位动作指令：`0`=正常行驶，`1`=扫码，`2`=原料区抓料，`3`=粗加工区放取，`4`=暂存区第一轮放料，`5`=暂存区第二轮码垛 |
| 9 | `seq` | `uint8_t` | `0 ~ 255` | 递增帧序号 |
| 10 | `checksum` | `uint8_t` | `sum & 0xFF` | 字节 0 ~ 字节 9 共 10 个字节累加和的低 8 位 |
| 11 | `tail` | `uint8_t` | `0x0D` | 固定帧尾 `'\r'` |

### 3.2 上行帧：STM32 → 鲁班猫（定长 16 字节）

| 字节偏移 | 字段名 | C 类型 | 取值/单位 | 说明 |
|---|---|---|---|---|
| 0 | `head1` | `uint8_t` | `0x55` | 固定帧头 1 |
| 1 | `head2` | `uint8_t` | `0xAA` | 固定帧头 2 |
| 2~3 | `x_mm` | `int16_t` | `mm` | 相对出发点的累计 X 位移（或赛场绝对 X 坐标） |
| 4~5 | `y_mm` | `int16_t` | `mm` | 相对出发点的累计 Y 位移（或赛场绝对 Y 坐标） |
| 6~7 | `yaw_mrad` | `int16_t` | `0.001 rad` | IMU 测得的当前航向角（-3142 ~ +3142） |
| 8~9 | `vx_mm_s` | `int16_t` | `mm/s` | 编码器正运动学算出的实测车体 $v_x$ |
| 10~11 | `vy_mm_s` | `int16_t` | `mm/s` | 编码器正运动学算出的实测车体 $v_y$ |
| 12 | `start_zone` | `uint8_t` | `1` 或 `2` | 车载拨码开关状态：`1`=从右上启停区1出发，`2`=从右下启停区2出发 |
| 13 | `action_state` | `uint8_t` | `0 / 1 / 2` | 工位动作反馈：`0`=空闲，`1`=机械臂正在执行，`2`=本工位动作已完成（鲁班猫收到 `2` 后开往下一站） |
| 14 | `checksum` | `uint8_t` | `sum & 0xFF` | 字节 0 ~ 字节 13 共 14 个字节累加和的低 8 位 |
| 15 | `tail` | `uint8_t` | `0x0A` | 固定帧尾 `'\n'` |

## 四、STM32 端核心算法与 C 代码模板

下面代码可直接放入 STM32 工程（如 `chassis_ctrl.h` / `chassis_ctrl.c`），不依赖特殊库。

### 4.1 数据结构与机械参数定义

```c
#include <stdint.h>
#include <string.h>
#include <math.h>

// ====== 按实际车体尺寸修改 ======
#define HALF_WHEELBASE_A_MM   110.0f   // 半轴距 a (前后轮中心距离的一半, mm)
#define HALF_TRACK_B_MM       105.0f   // 半轮距 b (左右轮中心距离的一半, mm)
#define MECANUM_K_M           ((HALF_WHEELBASE_A_MM + HALF_TRACK_B_MM) * 0.001f) // (a+b) 单位: m

#define WHEEL_RADIUS_MM       37.5f    // 麦轮半径 r (mm)，直径 75mm 则半径 37.5mm
#define ENCODER_PPR           1320.0f  // 轮子转一圈对应的编码器总脉冲数 (线数 × 减速比 × 4倍频)
#define CTRL_DT_SEC           0.02f    // 控制周期 20ms (50Hz)
#define CMD_TIMEOUT_MS        200      // 串口看门狗超时时间 200ms

#pragma pack(push, 1)
typedef struct {
    uint8_t  head1;        // 0xAA
    uint8_t  head2;        // 0x55
    int16_t  vx_mm_s;
    int16_t  vy_mm_s;
    int16_t  wz_mrad_s;
    uint8_t  action_cmd;
    uint8_t  seq;
    uint8_t  checksum;
    uint8_t  tail;         // 0x0D
} RxCmdFrame_t;

typedef struct {
    uint8_t  head1;        // 0x55
    uint8_t  head2;        // 0xAA
    int16_t  x_mm;
    int16_t  y_mm;
    int16_t  yaw_mrad;
    int16_t  vx_mm_s;
    int16_t  vy_mm_s;
    uint8_t  start_zone;
    uint8_t  action_state;
    uint8_t  checksum;
    uint8_t  tail;         // 0x0A
} TxOdomFrame_t;
#pragma pack(pop)
```

### 4.2 串口接收状态机与看门狗保护

在串口接收中断 `USARTx_IRQHandler`（或 DMA 回调）中逐字节调用 `Chassis_OnUartByte(byte, current_tick_ms)`：

```c
static uint8_t      s_rx_buf[sizeof(RxCmdFrame_t)];
static uint8_t      s_rx_idx = 0;
static RxCmdFrame_t s_latest_cmd = {0};
static uint32_t     s_last_cmd_tick_ms = 0;

static uint8_t Calc_Checksum(const uint8_t *buf, uint8_t len) {
    uint8_t sum = 0;
    for (uint8_t i = 0; i < len; i++) {
        sum += buf[i];
    }
    return sum;
}

void Chassis_OnUartByte(uint8_t byte, uint32_t now_ms) {
    if (s_rx_idx == 0) {
        if (byte == 0xAA) s_rx_buf[s_rx_idx++] = byte;
    } else if (s_rx_idx == 1) {
        if (byte == 0x55) s_rx_buf[s_rx_idx++] = byte;
        else s_rx_idx = (byte == 0xAA) ? 1 : 0;
    } else {
        s_rx_buf[s_rx_idx++] = byte;
        if (s_rx_idx >= sizeof(RxCmdFrame_t)) {
            s_rx_idx = 0;
            if (s_rx_buf[11] == 0x0D && Calc_Checksum(s_rx_buf, 10) == s_rx_buf[10]) {
                memcpy(&s_latest_cmd, s_rx_buf, sizeof(RxCmdFrame_t));
                s_last_cmd_tick_ms = now_ms;
            }
        }
    }
}
```

### 4.3 麦轮逆运动学（车体速度 → 四轮目标线速度）

```c
// 输入: vx_mm_s (前+), vy_mm_s (左+), wz_rad_s (逆时针+, 单位 rad/s)
// 输出: target_v[4] 依次为 FL, FR, RL, RR 四个轮子的目标线速度 (mm/s)
void Mecanum_InverseKinematics(float vx_mm_s, float vy_mm_s, float wz_rad_s, float target_v[4]) {
    // 旋转分量线速度 (mm/s) = (a + b)_mm * wz_rad_s
    float v_rot = (HALF_WHEELBASE_A_MM + HALF_TRACK_B_MM) * wz_rad_s;

    target_v[0] = vx_mm_s - vy_mm_s - v_rot;  // FL 左前
    target_v[1] = vx_mm_s + vy_mm_s + v_rot;  // FR 右前
    target_v[2] = vx_mm_s + vy_mm_s - v_rot;  // RL 左后
    target_v[3] = vx_mm_s - vy_mm_s + v_rot;  // RR 右后
}
```

### 4.4 四轮速度环增量式 PID

```c
typedef struct {
    float kp;
    float ki;
    float kd;
    float err_prev1;
    float err_prev2;
    float pwm_out;
    float pwm_limit;
} WheelPID_t;

float WheelPID_Step(WheelPID_t *pid, float target_mm_s, float measured_mm_s) {
    float err = target_mm_s - measured_mm_s;
    float delta = pid->kp * (err - pid->err_prev1)
                + pid->ki * err
                + pid->kd * (err - 2.0f * pid->err_prev1 + pid->err_prev2);

    pid->pwm_out += delta;
    if (pid->pwm_out >  pid->pwm_limit) pid->pwm_out =  pid->pwm_limit;
    if (pid->pwm_out < -pid->pwm_limit) pid->pwm_out = -pid->pwm_limit;

    // 目标为 0 且误差很小时清零输出，防止电机原地嗡嗡响
    if (fabsf(target_mm_s) < 1.0f && fabsf(measured_mm_s) < 5.0f) {
        pid->pwm_out = 0.0f;
    }

    pid->err_prev2 = pid->err_prev1;
    pid->err_prev1 = err;
    return pid->pwm_out;
}
```

### 4.5 麦轮正运动学 + IMU 里程计积分（非常关键）

> **重要提醒**：麦轮横移时辊子打滑严重，**绝对不要用 4 个轮子的差速去积分航向角 `yaw`**，否则横移一次角度就偏十几度！航向角 `yaw` 必须直接读取 **IMU（陀螺仪，如 JY61P / BMI088 / MPU6050 DMP）** 的角度，轮子编码器只用来算平移速度 $v_x, v_y$。

```c
static float s_odom_x_mm = 0.0f;
static float s_odom_y_mm = 0.0f;

// 输入: 4 个轮子实测线速度 meas_v[4] (mm/s), IMU 当前航向角 imu_yaw_rad (弧度, 逆时针+)
// 输出: 实测车体速度 out_vx_mm_s, out_vy_mm_s，并更新全局坐标 s_odom_x_mm, s_odom_y_mm
void Mecanum_UpdateOdometry(const float meas_v[4], float imu_yaw_rad,
                            float *out_vx_mm_s, float *out_vy_mm_s) {
    // 1. 正运动学求车体坐标系下的瞬时速度 (mm/s)
    float vx_body = 0.25f * (meas_v[0] + meas_v[1] + meas_v[2] + meas_v[3]);
    float vy_body = 0.25f * (-meas_v[0] + meas_v[1] + meas_v[2] - meas_v[3]);

    // 2. 用 IMU 航向角把车体速度旋转到地图坐标系并积分
    float c = cosf(imu_yaw_rad);
    float s = sinf(imu_yaw_rad);
    float vx_world = c * vx_body - s * vy_body;
    float vy_world = s * vx_body + c * vy_body;

    s_odom_x_mm += vx_world * CTRL_DT_SEC;
    s_odom_y_mm += vy_world * CTRL_DT_SEC;

    *out_vx_mm_s = vx_body;
    *out_vy_mm_s = vy_body;
}
```

### 4.6 50 Hz（20 ms）定时中断主循环与状态回传

```c
void Chassis_ControlLoop_20ms(uint32_t now_ms, float imu_yaw_rad,
                              const int32_t enc_delta_ticks[4],
                              uint8_t dip_start_zone, uint8_t arm_action_state) {
    // 1. 编码器脉冲数转实测轮速 (mm/s)
    const float mm_per_tick = (2.0f * 3.1415926f * WHEEL_RADIUS_MM) / ENCODER_PPR;
    float meas_v[4];
    for (int i = 0; i < 4; i++) {
        meas_v[i] = (enc_delta_ticks[i] * mm_per_tick) / CTRL_DT_SEC;
    }

    // 2. 检查串口超时看门狗 (超过 200ms 没收到鲁班猫指令则急停)
    float cmd_vx = 0.0f, cmd_vy = 0.0f, cmd_wz = 0.0f;
    if (now_ms - s_last_cmd_tick_ms <= CMD_TIMEOUT_MS) {
        cmd_vx = (float)s_latest_cmd.vx_mm_s;
        cmd_vy = (float)s_latest_cmd.vy_mm_s;
        cmd_wz = (float)s_latest_cmd.wz_mrad_s * 0.001f;
    }

    // 3. 麦轮逆解 + 四轮速度 PID -> 输出电机 PWM
    float target_v[4];
    Mecanum_InverseKinematics(cmd_vx, cmd_vy, cmd_wz, target_v);
    for (int i = 0; i < 4; i++) {
        float pwm = WheelPID_Step(&g_wheel_pids[i], target_v[i], meas_v[i]);
        Motor_SetPWM(i, (int16_t)pwm);
    }

    // 4. 更新里程计
    float body_vx = 0.0f, body_vy = 0.0f;
    Mecanum_UpdateOdometry(meas_v, imu_yaw_rad, &body_vx, &body_vy);

    // 5. 打包 16 字节上行帧发回鲁班猫
    TxOdomFrame_t tx;
    tx.head1        = 0x55;
    tx.head2        = 0xAA;
    tx.x_mm         = (int16_t)s_odom_x_mm;
    tx.y_mm         = (int16_t)s_odom_y_mm;
    tx.yaw_mrad     = (int16_t)(imu_yaw_rad * 1000.0f);
    tx.vx_mm_s      = (int16_t)body_vx;
    tx.vy_mm_s      = (int16_t)body_vy;
    tx.start_zone   = dip_start_zone;
    tx.action_state = arm_action_state;
    tx.checksum     = Calc_Checksum((const uint8_t *)&tx, 14);
    tx.tail         = 0x0A;

    UART_SendBytes((const uint8_t *)&tx, sizeof(TxOdomFrame_t));
}
```

## 五、STM32 上车联调必做的 5 步检查表

在与鲁班猫联调前，**必须把小车架空（四个轮子悬空离开地面）**，按顺序完成以下 5 项检查：

| 步骤 | 检查项目 | 操作方法 | 合格标准 |
|---|---|---|---|
| **1** | **单轮转向与编码器极性** | 不开 PID，分别给 FL、FR、RL、RR 轮 `+20%` 正向占空比 PWM，打印 4 路编码器读数 | 4 个轮子都朝**车头前方**旋转，且 4 路编码器增量**全部为正数**（若某路为负，调换编码器 A/B 相或在代码里取反，否则一开 PID 就会满速疯转） |
| **2** | **三轴合成方向（架空）** | 开启 PID：① 只给 `vx = +200`；② 只给 `vy = +200`；③ 只给 `wz = +1000` | ① 四轮同向往前转；<br>② 左前、右后反转，右前、左后正转（推动车往左移）；<br>③ 左前、左后反转，右前、右后正转（推动车逆时针转） |
| **3** | **平移里程计标定（落地）** | 车放在地上，用手或发指令让车沿直线往前走 **1000 mm**，再往左横移 **1000 mm** | STM32 回传的 `x_mm` 和 `y_mm` 变化量均在 **980 ~ 1020 mm** 以内；若有固定比例偏差，微调 `WHEEL_RADIUS_MM` |
| **4** | **IMU 航向角方向与零漂** | 车静止放 1 分钟看 `yaw_mrad` 漂移；再把车逆时针转 90° | 1 分钟静止漂移 `< 15 mrad`（约 1°）；逆时针转 90° 时 `yaw_mrad` 变为 **`+1571`** 左右（必须为正！） |
| **5** | **断线急停看门狗测试** | 架空车轮，让鲁班猫发速度指令使轮子转起来，然后**直接拔掉串口线** | 拔线后 **0.2 秒内** 4 个轮子必须全部停止转动 |
