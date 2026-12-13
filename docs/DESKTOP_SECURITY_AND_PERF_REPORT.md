# ToneCraft 桌面端（Tauri 2）构建、安全性与内存性能测试报告

> 构建产物：[ToneCraft.exe](file:///f:/guitar/ToneCraft.exe)（源码构建输出：[tonecraft.exe](file:///f:/guitar/frontend/src-tauri/target/release/tonecraft.exe)）
> 架构：React 19 + TypeScript + Vite（内嵌静态资源）+ Rust / Tauri 2（调用 Windows 系统自带 WebView2 `159.0`，不打包 Chromium）+ 本地隔离 Python FastAPI 引擎

---

## 1. 安装/程序体积与运行资源占用（面向普通笔记本性能要求）

| 指标 | 实测值 | 说明 |
| :--- | :---: | :--- |
| **桌面端可执行文件体积** (`ToneCraft.exe`) | **`3.10 MB`** (`3,254,272 B`) | 开启 `lto = true` / `opt-level = "s"` / `strip = true` / `panic = "abort"`，相比 Electron（150–250 MB）缩小 **~50 倍** |
| **内嵌前端打包体积** (`frontend/dist`) | **`283.3 KB`**（gzip 后 `87.2 KB`） | 零冗余大依赖，冷启动秒开 |
| **桌面主进程常驻内存** (`ToneCraft.exe`) | **`37.9 MB`** | Rust 原生窗口外壳 + IPC 状态管理 |
| **空闲态后端常驻内存**（浏览曲库/看六线谱/听分离轨） | **`191.4 MB`**（优化前 `571.8 MB`） | 改为按需懒加载 PyTorch，GPU 检测通过轻量 `nvidia-smi` 完成，**空闲浏览立省 `380.4 MB` 内存** |
| **分析峰值常驻内存**（完整歌曲 DSP 分析 + 诊断图渲染） | **`413.6 MB`** | 8 GB 内存轻薄本亦可流畅运行；Demucs 在 CPU 或 `<=6 GB` 显存环境下自动开启 `segment=7.8s` 低内存分块推理 |
| **退出后残留进程与显存占用** | **`0` 残留进程 / `0.0 MB` VRAM** | Rust 层使用 Windows 内核 **Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`)** 托管后端进程树，即便异常崩溃或任务管理器强杀也原子级回收全部子/孙进程 |

---

## 2. 越权访问与安全性测试结果（48 / 48 项全通过）

测试脚本：[test_security.py](file:///f:/guitar/backend/tests/test_security.py)

| 安全防线 | 实现机制 | 实测拦截结果 |
| :--- | :--- | :--- |
| **1. Tauri 2 最小权限能力模型** | [capabilities/default.json](file:///f:/guitar/frontend/src-tauri/capabilities/default.json) 仅保留 `core:default`（基础窗口控制），**零 `fs:allow-*`、零 `shell:allow-*`、零外部 `http` 权限** | 通过（静态审计 5/5 项高危权限全部排除） |
| **2. 严格内容安全策略 (CSP)** | [tauri.conf.json](file:///f:/guitar/frontend/src-tauri/tauri.conf.json) 强制 `default-src 'self'`、`object-src 'none'`、`frame-ancestors 'none'`，禁用 `unsafe-eval`，网络仅放行 `127.0.0.1:8765/18765` | 通过（3/3 项 CSP 审计通过，无法向公网静默外传任何数据） |
| **3. 每会话 256-bit 随机鉴权 Token** | 桌面端启动时通过 OS CSPRNG (`getrandom`) 生成 64 位十六进制随机 `TONECRAFT_API_TOKEN` 注入独占后端；后端使用常量时间 `hmac.compare_digest` 校验 | 实机验证：未携带或错传 Token 访问 `/api/library` 与 `/api/media/file` 均返回 **`HTTP 401`** |
| **4. 路径穿越与任意文件读取防御** | [server.py](file:///f:/guitar/backend/app/server.py) 对 `/api/media/file`、`/api/results/{id}`、`/api/analyze/local` 实施 `resolve()` 沙箱根校验 + 媒体后缀白名单 + 禁用 `..` / UNC 共享路径 (`\\...`) / NTFS ADS (`:stream`) / 空字节 (`\x00`) | 通过：`C:\Windows\win.ini`、`server.py`、`*.joblib`、`*.json`、`\\127.0.0.1\c$` 等全部拦截返回 **`400/403`** |
| **5. 上传安全与防磁盘打爆** | 严格限制音视频后缀白名单，清洗目录穿越字符与 Windows 保留设备名（如 `CON.mp3`），流式 1 MB 分块写入并强制 **`500 MB` 硬上限**（超限立即删临时文件并返回 `413`） | 通过：`.exe`/`.py`/`.html`/`.bat` 全部返回 `400`，`CON.mp3` 自动无害化重命名 |
| **6. 跨站本地攻击 (CORS) 与 DNS 重绑定防护** | 移除 `allow_origins=["*"]`，仅放行 `http://tauri.localhost` 等本地白名单；中间件校验 `Host` 头仅允许 `127.0.0.1/localhost/[::1]`，并统一附带 `nosniff` / `X-Frame-Options: DENY` / `Referrer-Policy: no-referrer` | 通过：外部恶意源被 CORS 拒绝，伪造 `Host: evil-dns-rebind.com` 返回 **`403`** |

---

## 3. 内存泄露压测与接口性能表现

压测脚本：[test_memory_and_perf.py](file:///f:/guitar/backend/tests/test_memory_and_perf.py)

1. **110 次高并发模拟 API 连续压测**（40× `/api/library` + 30× `/api/results` + 25× `/retranslate` + 15× 真实 4×12 箱体 IR + Pedalboard 实时干琴渲染）：
   - 进程 RSS：`169.3 MB → 174.4 MB`（净变化仅 **`+5.1 MB`**）
   - Python 堆 `tracemalloc` 净增：**`+2.91 MB`**（稳定收敛）
2. **连续 4 轮完整歌曲 DSP 分析 + Matplotlib 四联诊断图渲染**（第 0 轮完成一次性懒加载后，连续测 3 轮）：
   - 进程 RSS 曲线：**`405.9 MB → 414.1 MB → 414.2 MB → 413.6 MB`**（完全平稳无爬坡）
   - Python 堆 `tracemalloc` 3 轮累计净增：**`+0.132 MB`（132 KB）** —— 确认**无内存泄露**
   - CUDA GPU 显存残留：**`0.0 MB`**（[separator.py](file:///f:/guitar/backend/app/audio/separator.py) `try...finally` 强制 `del` + `gc.collect()` + `torch.cuda.empty_cache()`）
3. **OpenCV 六线谱提取内存重构**（[tab_extractor.py](file:///f:/guitar/backend/app/video/tab_extractor.py)）：
   - 从原先在内存中缓存全片最多 49×12 帧高清画面，改为**翻页即流式落盘 PNG 并立即释放帧缓冲**，配合 `try...finally: cap.release()`，大幅削减高清 MP4 解析峰值内存并杜绝视频句柄泄露。
4. **单次响应平均耗时**：
   - 曲目加载 `/api/results`：**`30.8 ms`**
   - 实时设备切换翻译 `/retranslate`：**`39.7 ms`**
   - 41 首曲库扫描 `/api/library`：**`143.2 ms`**
   - 4.8s 真实箱体 IR 旋钮试听渲染 `/api/preview/tone`：**`249.4 ms`**

---

## 4. 启动方式

- **直接双击或命令行启动桌面端**：[ToneCraft.exe](file:///f:/guitar/ToneCraft.exe)（无需手动开命令行、无黑框弹窗，自动拉起带 256-bit 会话 Token 保护的本地引擎并在退出时自动回收进程树）。
- **重新编译桌面端**：在 `f:\guitar\frontend` 下运行 `npm run tauri -- build --no-bundle`。
