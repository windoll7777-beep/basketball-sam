# Pocket3 程序化云台控制调研(2026-08-07)

> 目标:让 basketball-sam 程序控制大疆 Osmo Pocket3 的云台物理转动。
> 结论:**目前无任何已验证的开源方案让 Pocket3 程序转动;CosmoStreamer AOA 路仅 Pocket1/2 代验证可用,Pocket3 适配未知 = 花钱前必须验证的关键风险。**

## 调研覆盖的路径与结论

| 路径 | 结论 | 证据 |
|------|------|------|
| 官方 SDK / Cloud API | ❌ 不可行 | DJI SDK 仅支持无人机/机场(Dock),明确排除 Osmo 手持系列 |
| 蓝牙逆向(lib-osmo-ble) | ❌ 电机被忽略 | 协议逆向成功(配对✅取流✅遥测✅),但电机指令被 Pocket3 静默忽略;2026-02 最新 PROTOCOL.md 仍无电机验证日志 |
| ADB / USB 调试 | ❌ 不可行 | Pocket3 不开放 ADB |
| WiFi 控制接口 | ❌ 不存在 | 仅 RTMP 推流,无控制 API |
| ActiveTrack 程序触发 | ❌ 不可行 | 仅支持手动屏幕点选 |
| Febon USB 摇杆方案 | ⚠️ 不适用 | 外接物理摇杆手动控制,非程序控制,实验阶段 |
| CosmoStreamer (AOA/USB) | 🟡 **唯一希望,但 Pocket3 适配未知** | Pocket1/2 代成熟;Pocket3 不在支持列表 |

## CosmoStreamer 方案详情

- 原理:树莓派4B 通过 USB 用 Android AOA 协议模拟"Mimo app 连接",拿到 Pocket 的原生码流 + 控制权限(包括云台电机),对外暴露 HTTP/RTSP/RTMP API。
- 成本:树莓派4B(4G)¥300-500 + 软件 key $150(≈¥1100)+ Pocket3 ¥2299 + 电源线材 ¥200 ≈ **¥4000-4500**
- 先例:腾讯云开发者文章(2021, Pocket1代)证实"已经可以编程控制"且作者做了物体追踪库 CosmoTracker。
- **关键风险**:官网产品页 10 个产品中,Pocket3/Pocket4 不在支持列表。Pocket1/2 代验证可用,Pocket3 用新固件,AOA 控制是否仍开放 = 未知,需联系作者或实测。

## CosmoStreamer 联系方式(验证用)

- 官网:https://cosmostreamer.com/products/
- Telegram: t.me/cosmostreamer_group
- Discord: discord.gg/Z25EVHDx2s
- Email: info@cosmostreamer.com
- 公司:加拿大 Ottawa

## ⚠️ 2026-08-08 修正:扩大搜索后推翻"USB 控不了"的结论

之前结论"Pocket3 USB 控不了电机"是基于窄搜索(WebSearch 美国 + web-search-prime)的错误判断。扩大到中文社区(B站/知乎/台湾厂商)后发现反证:

### 反证 1:Febon(台湾)已做出 Pocket3 USB 摇杆控云台(实测存在)
- B站:BV19uHEzyEWr、YouTube:gVJBcYH8M8A、商品页 febon.com.tw
- 机制:Pocket3 的 USB-C 口复用——UVC 接口走视频,存储接口走摇杆输入(私有固件,面向手动摇杆,非程序 API,要邮件联系买)
- **意义:证明 Pocket3 的 USB 通道确实能控云台**(硬件层确证),推翻"被固件锁死"推断

### 反证 2(更重要):Windows 原生能控 Pocket3 云台(免费、Reddit 实测)
- Reddit r/dji: "PSA: DJI Pocket3 Webcam - Gimbal Control via Windows"(connect as Webcam to W11 → control gimbal without control stick)
- 推测机制:UVC 扩展单元(Extension Unit, XU)——厂商私有控制通道藏在标准 UVC 设备里,Windows 相机 App 知道怎么调
- **未验证关键点**:Windows UI 能控 ≠ Python 脚本能控(私有 XU 的 GUID/协议大疆不公开)

### 修正后的确定性

| 路 | 之前判断 | 修正后 |
|----|---------|--------|
| 蓝牙 lib-osmo-ble 控电机 | 死路 | ✅ 仍死(确定,作者铁证) |
| ~~USB 控不了~~ | ❌ 错误 | USB 硬件层能控(Febon + Windows 实证) |
| 开源有现成程序接口 | 无 | ✅ 仍无现成的,但有 Windows 原生路可实测 |
| CosmoStreamer 支持 Pocket3 | 官网无 | ✅ 仍需问作者,但技术可行性比想象高 |

### 下一步实测(待用户做,免费)

1. **第一步(用户,10分钟)**:Pocket3 USB 连电脑进网络摄像头模式 → Windows 相机 App 看能否控云台。能控=Reddit 属实,进第二步;不能=此路也死。
2. **第二步(我写代码,用户跑)**:若第一步成,写 Python 脚本(pyusb/OpenCV)枚举 Pocket3 UVC 扩展单元,尝试发 pan/tilt 指令。验证"代码可程序化控云台"。

### 教训
不要凭窄搜索(单一英文源)的零结果下"全网没有/确定不行"。必须扩到中文社区、视频站、厂商页、深层论坛,再下结论。
