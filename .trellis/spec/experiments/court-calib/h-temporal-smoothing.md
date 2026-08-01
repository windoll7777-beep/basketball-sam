# 单应矩阵 H 时序平滑合同

> 适用范围:`courtstate/experiments/hota_eval/court_project_tracklets.py` 的 opt-in
> H 时序平滑(`CP_H_SMOOTH=1`)与纯函数模块 `court_h_temporal_smoothing.py`。
> H 估计本身(KaliCalib 逐帧估计)不在本合同范围内,不得改动。

## 1. Scope / Trigger

- KaliCourtEstimator 逐帧 H 成功率已达标,但存在偶发单帧 H 抖(世界坐标跳
  100–400cm)与短 id 出框外推飞,需要在进 tracks_court 前做 shot 内时序后处理。
- 默认行为必须逐字节兼容;平滑是显式 opt-in,下游(associate_global_motion /
  court_kalman)默认路径零变化。

## 2. Signatures

```text
court_project_tracklets.py(env 驱动,沿用既有 CP_* 风格)
  CP_H_SMOOTH=1                 # 开启 shot 内 H 时序平滑(opt-in,默认 0)
  CP_H_SMOOTH_SAMPLES=15        # 平滑模式每 shot 采样帧数
  CP_H_SMOOTH_MIN_VALID=3       # 平滑所需最少有效 H;不足 fail-closed 回退
  CP_H_SMOOTH_MAD_FACTOR=6.0    # median+MAD 剔除系数
  CP_H_SMOOTH_MIN_PX=8.0        # 剔除阈值下限(像素)

court_h_temporal_smoothing.py(纯标准库,可单测)
  smooth_shot_homographies(samples, *, mad_factor=6.0,
                           min_displacement_px=8.0, min_valid=3) -> dict
```

## 3. Contracts

- 采样复用既有 `sample_H_per_shot` 路径;平滑模式(collect_all)记录全部采样帧
  (含估计失败帧,H=None),代表 H 选择逻辑不变。
- 判据(稳健,不用均值):对 FIBA 模板固定参考点(四角 + 中圈,cm)经各帧 H
  投影到像素平面;共识取 per-point 中位数;各帧位移 = 参考点欧氏距离的中位数;
  剔除条件为 `displacement_px > median(d) + max(mad_factor*1.4826*MAD(d),
  min_displacement_px)`。单帧外推只能拉爆自己,无法污染中位数共识。
- 插值/回退:被剔除或估计失败的帧用时间最近的有效 H 填充(等距取更早帧,
  保证确定性),`h_source=interpolated` 并记录 `source_frame_idx`;有效帧
  `h_source=sampled`。
- fail-closed:整 shot 有效 H < min_valid 时不硬造共识,返回
  `status=fallback_insufficient_valid`,投影回退到既有代表 H 行为,行级
  provenance 标 `h_source=representative_fallback`;整 shot H 全失败时沿用旧行为
  (court_x/court_y 写 null、court_region=unknown),不编造 H。
- 输出 schema 只增不改:tracklets_court.jsonl 仅在平滑开启时增加 `h_source`
  (枚举 sampled|interpolated|representative_fallback);court_H.jsonl 仅在平滑开启
  时增加 `smoothing` 对象(status、n_sampled、n_valid、n_outliers、
  n_interpolated、threshold_px、params、frames)。默认(未开 CP_H_SMOOTH)输出
  与改动前逐字节一致。
- 确定性:无时间戳、按 frame_idx 稳定排序、等距取更早帧;相同输入双跑逐字节
  一致。
- 标定无效时安全降级:任一帧 H 为 None 不参与共识与判据,只作为待插值帧;
  参数非法(mad_factor/min_displacement_px 非正、min_valid<2、env 非数值)直接
  ValueError 失败关闭,不降级为静默默认。

## 4. Validation & Error Matrix

- 有效 H 不足 min_valid -> fallback_insufficient_valid,回退代表 H,不插值。
- 单帧位移超过 median + k*MAD(下限 min_displacement_px)-> 剔除并插值。
- H 非 3x3 或非数值、参考点被投到无穷远(denominator=0)-> ValueError。
- CP_H_SMOOTH_* 非数值或越界 -> ValueError,主流程失败关闭。
- 平滑未开启 -> 输出不得出现 h_source / smoothing 字段。

## 5. Good / Base / Bad Cases

- Good:10 帧采样中 1 帧跳 400px -> 剔除,用最近有效帧插值,共识偏差 <1px。
- Base:连续 3 帧估计失败 -> 分别用两侧最近有效帧插值,等距取更早帧。
- Base:仅 2 帧有效(min_valid=3)-> 整 shot 回退代表 H,行为等同改动前。
- Bad:用均值/标准差判据,单帧外推把阈值拉爆导致异常帧漏检。
- Bad:有效不足时按时间外推硬造 H,或在默认路径加字段破坏下游逐字节兼容。

## 6. Tests Required

- 干净序列无剔除、共识与逐元素中位数一致;单帧 400px 爆掉被剔除且插值、
  provenance 与 source_frame_idx 正确;连续失败帧最近邻插值、等距取早帧。
- 有效不足 fail-closed 回退;参数非法失败关闭;默认 select_h 与旧内联语义
  逐帧一致且不写 h_source;env 参数解析与非法值;双跑逐字节一致。

## 7. Wrong vs Correct

```text
Wrong:  均值判据 + 时间外推硬造 H;默认输出加字段;有效不足仍插值
Correct: median+MAD 剔除、最近有效填充;opt-in 才加字段;不足即回退代表 H
```
