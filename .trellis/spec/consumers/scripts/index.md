# 脚本约定

`consumers/` 下每个 `.py` 都是独立可运行脚本。本规范约束它们的共同工作模式。

---

## 触发方式：env vars vs argparse

仓库里有两种范本：

| 范本 | 文件 | 适用场景 |
|------|------|----------|
| **env vars** | `overlay_tracks.py:19-22` | 快速复现同一组参数；CI/批处理；不想每次敲 flag |
| **argparse** | `sam3_overlay.py:149-163` | 正式运行；需要 help 文档；参数会变化 |

### 选 env vars 当：
- 脚本是"一次性复现旧结果"的工具（把 env 写到 shell script / README 即可）
- 参数集合小（≤4 个），且固定
- 同一组参数会被多次复用

### 选 argparse 当：
- 参数 ≥5 个，或参数会演进（如 `sam3_overlay` 已加 `--smooth` / `--temporal` / `--area-outlier-mult` 等 5+ flags）
- 需要 `--help` 文档给协作者
- 单次运行参数频繁变化

### 反模式
- 同一个脚本既读 env 又读 argparse（容易混淆优先级）
- 用 argparse 但把所有 flag 当 bool（应该用 `store_true` / `store_false`）

---

## main() + sys.exit 模式

**必须**遵循：

```python
def main() -> int:
    # ...
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

证据：`overlay_tracks.py:52-95`、`sam3_overlay.py:148-204`。

为什么：
- `main() -> int` 让函数可被测试（assert `main() == 0`）
- `sys.exit()` 让 shell 能拿到 exit code
- `if __name__ == "__main__"` 让脚本可被 import 而不执行副作用

### 反模式
- 模块级裸 `print()` / `os.system()` / `cv2.VideoCapture()`——import 时就跑
- `main()` 返回 `None` 或无 return——shell 拿不到退出码

---

## print vs logging

仓库现状：**全部用 `print()`，没有 logging 模块**。本规范不强制迁移（避免一次性改动蔓延），但约束新代码：

### 何时用 `print(..., flush=True)`（当前约定）
- 状态行（如 `sam3_overlay.py:145`、`sam3_overlay.py:189`）
- 用户能直接看到的进度（"loaded 1234 detections"）
- 必须 `flush=True`（避免缓冲，让 tail -f 实时看到）

### 何时应该用 `logging`（未来方向）
- 多模块脚本、需要分级（DEBUG/INFO/WARNING）
- 重复运行需要 log 文件归档
- 想关掉某类输出（`logging.getLogger().setLevel`）

### 反模式
- 调试 print 残留（`print("DEBUG: x =", x)`）——必须删或换 logging
- f-string 拼路径 print 到 stdout 然后又写文件——选其一

---

## 类型注解

**必须**给所有函数签名加类型注解（包括 `__init__`）。

证据（完整标注）：`tracks_writer.py:9-44`、`sam3_overlay.py:44`、`sam3_overlay.py:104`。
证据（部分标注）：`overlay_tracks.py:33-49`（已有但不完全）——继续保持完整。

### 反模式
- 函数返回 `dict` 但不说 key 是什么——至少 docstring 写清楚
- 用 `Any` 逃课——只在确实动态类型时用，且必须注释说明

---

## 长路径 / 默认值

**不要**硬编码 `/Users/xxx/...`（仓库已发现 `sam3_overlay.py:5-7` docstring 残留他人路径——必须清掉）。

### 模式
```python
VIDEO = Path(os.environ.get("OVERLAY_VIDEO", "/tmp/refs/.../input_video/testing.mp4"))
```

env vars 缺省值用 `/tmp/` 路径（运行时覆盖即可）。

### argparse 模式
```python
ap.add_argument("--video", required=True, type=Path)
```
`required=True` 强制用户显式给路径，避免"忘改默认值跑错文件"。

### 反模式
- 默认值是 `/Users/zhangwendong/Desktop/...`——别人机器跑不动
- 默认值是 `None` 但代码假设非 None——直接 raise

---

## 资源管理

`cv2.VideoCapture` / `cv2.VideoWriter` 必须 `release()`：

证据：`overlay_tracks.py:88-89`、`sam3_overlay.py:143-144`。

### 改进方向（ponytail）
当前用 `cap.release() / writer.release()` 在 `try / except` 之外。**升级路径**：改 `with contextlib.closing(cv2.VideoCapture(...)):` 上下文管理器。

---

## 一次性脚本 vs 长期工具

判断标准：
- **一次性**：`if __name__ == "__main__"` 写满逻辑 → 应该挪进 `def main()`，方便测试
- **长期工具**：拆 `load_*` / `render_*` / `main()` 三段（`sam3_overlay.py:27,37,44,104,148` 是好范本）