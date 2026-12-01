# web-ski

[English](README.md) · **中文**

在本地分析跟拍滑雪视频：逐帧识别滑雪者骨骼，在识别出错的地方手动修正，计算速度 / 坡度 / 内倾 / 弯型等指标，
最后渲染带遥测叠加层（骨骼、人物框、速度仪表盘、雷达图）的视频。

所有处理都在你自己的电脑上进行。网页不上传任何内容，仓库里也不会有视频或元数据（见[隐私](#隐私)）。

```
web/        分析网页：打开视频、识别、标注、导出元数据（无需构建）
server/     网页的本地服务器（npm start）：video/ 文件夹、人物档案、训练任务
pipeline/   Python 工具：目标跟踪、长视频 / 4K 骨骼识别、GoPro 遥测、叠加层、合成、调色、音乐卡点剪辑、录屏片头、配乐
tools/      姿态规则报告（从你的标注中学习）、留出法评估求解器、仓库清洁检查
video/      你的视频和对应的 <名称>.json 元数据        （不提交到 git）
record/     人物档案及每个人的训练数据 / 模型          （不提交到 git）
```

## 环境要求

| 用途 | 需要 |
|---|---|
| 分析网页 | Chrome 或 Edge（File System Access API：视频旁的 json 自动读取 / 保存；其他浏览器可手动导入导出） |
| pipeline | [ffmpeg](https://ffmpeg.org) ≥ 6（含 ffprobe）、[uv](https://docs.astral.sh/uv/)（每个脚本自带依赖声明） |
| tools、本地服务器（`npm start`） | Node.js ≥ 20 |

macOS 上用 VideoToolbox 硬件解码 / HEVC 编码，其他系统自动改用软件编码（libx265）。

## 快速开始

```bash
git clone https://github.com/shishiv30/web-ski.git && cd web-ski
```

```bash
npm start
```

这条命令启动 `server/server.mjs`（Node，无依赖），然后打开 <http://localhost:8080>。它只监听 127.0.0.1。
视频放在 `video/` 文件夹（例如 `video/run.MP4` 和 `video/run.json`）。*Open video* 会列出这个文件夹，里面的
*Upload video…* 可以把本地文件复制进来。`npm run static` 仍然只提供网页（没有 `video/`、人物档案和训练，
网页改为通过浏览器读写视频旁的文件，见第 2 步）。

## 工作流程

### 1. 得到逐帧骨骼

**短片或 ≤ 4K，在网页里：** *Open video* → *Select target*（框住滑雪者）→ *Analyze all*。MediaPipe Pose 在网页内运行，
逐帧（或按 *Step* 隔帧）识别。

**长视频 / 5.3K，用 Python（更快）：**

```bash
uv run pipeline/track.py ~/Videos/run.MP4 --box 2431,862,134,174@236
```

`--box x,y,w,h@秒` 是该时刻框住滑雪者的一个框，单位为原视频像素。也可以不给 `--box`，这时会用你在网页里画的框作为种子。
输出 `run.track.json`：YOLO 每秒找 5 次画面中的人，保留衣服颜色和位置都与种子最接近的那一个。

```bash
uv run pipeline/pose.py ~/Videos/run.MP4
```

这一步在跟踪到的位置裁剪画面，逐帧运行 MediaPipe Pose。输出 `run.json`；如果 `run.json` 已存在，则输出 `run.pose.json`
（原文件不会被覆盖，其中的标注会复制进新文件）。在网页导入它，再导出保存。模型只下载一次，存到 `~/.cache/web-ski`。

**GoPro（HERO5 及以上）遥测**：GPS 速度 / 海拔 / 距离、IMU 振动，按帧对齐：

```bash
uv run pipeline/telemetry.py ~/Videos/run.MP4
```

这一步给 `run.json` 添加 `tele` 字段，写入前会先保留一份 `run.json.bak`。从 GoPro 视频剪出的片段会丢失遥测轨道，
可以从原视频读取，并给出片段在原视频中的起点（秒）：

```bash
uv run pipeline/telemetry.py video/clip.mp4 --source video/full.MP4 --offset 60.027
```

**没有 GPS 时的速度**：速度来源的优先级：
1. 相机 GPS（按实测）：只要视频有 GPS 数据就始终使用，雪道长度不会再缩放它；
2. 你标注的**速度关键帧**（某一帧滑雪者的速度）：点遥测面板里的速度仪表盘、按 **S**，或双击时间轴的 Speed 轨道。
   输入框预填当前估计值，留空则删除这一帧的关键帧。关键帧在 Speed 轨道上显示为白色菱形；
3. 没有 GPS 时的后备：**雪道长度**（Trail settings，单位米），即滑雪者在 Run range 起止之间滑过的距离，平均速度 = 长度 / 时间。
   速度关键帧仍会在局部修正它；
4. 以上都没有时按 15 km/h 粗估，状态栏会提示。

### 2. 在视频旁自动读写

用 `npm start` 时，从 `video/` 打开的视频会自动读取 `video/<名称>.json`，*Export metadata* 也写回那里
（上一版保留为 `<名称>.json.bak`），无需额外设置。
json 的文件名始终与视频一致：切换视频时页面会先清空，再自动读取新视频的 json。*Import metadata* 列出 `video/` 里的 json，
只能导入到它所属的视频（属于其他视频的 json 会连同那个视频一起打开）；服务器也拒绝把一个视频的数据存成另一个视频的 json。

不经服务器打开本地文件时：点一次 **📁 Grant video folder** 授权视频所在文件夹。之后打开 `run.MP4` 时会自动读取同目录的 `run.json`，*Export metadata*
会直接覆盖保存到那里。标注也会自动存在浏览器里，没来得及导出也不会丢。

### 3. 标注与调优

识别器最弱的是又小、又远、背对镜头的滑雪者，尤其是脚。你的修正被当作真值：求解器从不移动它们，只会把它们之间的帧拉向它们。

- **框**：在漏识别或识别到别人的地方画框。框会引导重新识别（*Re-detect in boxes*），没有识别结果时也用框来放置骨骼。
- **骨骼关键帧**：🦴 *Edit skeleton*（E）拖动关节，方向键微调；左右识别反了用 ⇄ *Swap L/R*。修改会按 *Influence ± s*
  扩散到相邻帧。
- **复查列表**：时间轴会标出突变（姿态、倾角、左右翻转）和没有识别的空档，逐个跳过去，把错的改掉。
- **姿态规则**（设置面板）：作用于识别帧和补间帧，从不改动你的关键帧。
  - **Heel below toe**（开）：从背后看，脚后跟在画面中低于脚尖。不满足的脚会以脚踝为基准，按你标注的典型脚形重建。
  - **Hip › knee › ankle**（开）：原始识别中髋、膝、踝上下顺序错乱的腿，这一帧不采用。
  - **Side: facing side lower**（关）：侧面时，面朝一侧的肩和髋更低。测试中没有带来改进，见下表。
  - **Final check**（开）：在最终平滑后的骨骼上再检查一次脚跟 / 脚尖规则。
- 每次标注后导出元数据。

### 4. 让标注反过来改进识别算法

你的关键帧就是带标签的数据，下面两个工具会用到它们。

用你的标注检验每条规则：它成立的比例、原始识别违反它的次数、你修正了多少次。同时学习脚跟 / 脚尖相对脚踝的典型偏移（*pose prior*）：

```bash
node tools/pose_rules.mjs ~/Videos/run.json --out run.prior.json
```

在网页 *Prior* 处加载 `run.prior.json`；也可以从多个视频一起学习，并把结果设为内置默认值：

```bash
node tools/pose_rules.mjs a.json b.json --write-default
```

衡量求解器是否更接近你的标注：隐藏一部分关键帧，重新求解，再按每种规则组合比较结果和你的标注：

```bash
node tools/eval_pose.mjs ~/Videos/run.json --sparse 10
```

`--sparse 10` 只保留每 10 个关键帧中的 1 个，模拟标注很少的新视频；`--block` 隐藏连续的大段；不加参数则是 5 折留出。

只有降低留出误差的规则才默认打开。第一条标注过的滑行（906 个关键帧）上的结果：

| 规则 | 在你的关键帧中成立 | 原始识别违反 | 稀疏留出误差 | 长空档留出 |
|---|---|---|---|---|
| 背面：脚后跟低于脚尖 | 88 % | 968 只脚，你修正了 851 | −0.5 %，跟/尖顺序 77 % → 99 % | −0.5 %，顺序 28 % → 98 % |
| 髋 › 膝 › 踝 | 100 % | 55 条腿 | ±0 | −2.1 % |
| 侧面：面朝一侧更低 | 80–85 % | 20–29 | +1.0 %（变差） | +0.6 %（变差） |

关键帧很密时（约每 11 帧一个），这些规则都不起作用：求解器已经紧跟你的标注了。

### 5. 渲染带叠加层的视频

叠加层单独画成一段透明视频，帧率和尺寸与原视频一致（最宽 3840），再用一次 ffmpeg 叠加到原视频上：

```bash
uv run pipeline/overlay.py ~/Videos/run.MP4 --lang zh
```

这一步按 10 秒一块并行绘制叠加层。

```bash
uv run pipeline/composite.py ~/Videos/run.MP4 --lang zh --from 130 --to 160 --preview 1280x720
```

这是快速检查用的片段。

```bash
uv run pipeline/composite.py ~/Videos/run.MP4 --lang zh --bgm music.mp3 --bgm-vol 0.5 --cam-vol 0.5 --fade 3
```

这是成片 `run_final_zh_bgm.mp4`。

为什么快：

- **绘制时完全不解码视频**：叠加层只依赖元数据。
- **并行**：每个核一个绘制进程 + 一个编码器（`-j`）。12 核上，一段 5.3K GoPro 视频（346 秒、10374 帧，输出 4K）
  的叠加层 9.2 分钟画完（18.8 fps），原来在视频循环里逐帧绘制约 5 fps；之后合成用时 3.3 分钟（1.7 倍实时）。
- **增量**：每块文件名是其全部输入数据的哈希。改了几个关键帧并重新导出后，只重画受影响的块；`--dry-run`
  会列出它们。改一帧只需重画 35 块中的 2 块。
- **合成很轻**：硬件解码 + 硬件编码；不混音乐时，机位原声直接复制不重编码。

其他选项：

- `--panel`：只画仪表盘。
- `--lang zh`：中文标签。
- `--codec prores`：输出 ProRes 4444 透明层，可以放进 Final Cut / Resolve 里剪，而不在这里合成。

可选：

- 雪景调色：`uv run pipeline/grade.py run.MP4 scan`，然后 `still 50 120`（前后对比图），再 `render`。合成时加
  `--base run_graded.mp4`。
- 音乐卡点精彩剪辑（虚拟跟拍镜头 + 慢动作）：`uv run pipeline/beats.py music.mp3`，然后
  `uv run pipeline/edit.py run.MP4 --music music.mp3 [--length 230] plan|render`。
- 录屏片头：录下分析网页播放这段视频的屏幕，让录屏无缝切进成片。`measure` 自动找出视频在录屏里的位置和缩放、
  以及两者的时间差；`render` 把录屏平滑移到与成片完全重合的位置，再交叉淡入成片：

  ```bash
  uv run pipeline/intro.py run_final.mp4 --rec screen.mov measure
  ```

  ```bash
  uv run pipeline/intro.py run_final.mp4 --rec screen.mov render --from 36 --to 42
  ```

  第二条只输出切换前后的测试片段；去掉 `--from` / `--to` 输出完整版（`run_final_intro.mp4`）。`--cut` 指定切换时刻
  （默认在录屏结束处）。
- 给任意成片配乐（比如带片头的版本），音乐结束后机位原声回到 100 %：

  ```bash
  uv run pipeline/mix.py run_final_intro.mp4 --bgm music.mp3 --bgm-vol 0.2 --cam-vol 0.8 --from 14 --fade 3
  ```

### 6. 人物档案与专属骨骼模型

顶部的 **＋ Skier**（需 `npm start`）创建人物档案：姓名、性别、年龄、身高、体重、双板/单板、板长、水平、备注，
保存为 `record/<姓名>/profile.json`。页面用选中人物档案里的身高把人体大小换算成距离（不再有单独的身高输入框）；未选人物时用 json 里保存的身高，没有则用 1.75 米。

选中人物后出现 **🏋 Train**，用你修正过的骨骼关键帧作为标签，为这个人训练骨骼识别模型：

1. 选择 `video/` 里的视频和对应 json，再选关键帧（全部 / 只要完整骨骼 / 每 n 帧取一帧；点帧号可跳转）。
   勾选 *Save page annotations first* 会先把页面上的标注写进 json，再开始训练。
2. 每个关键帧裁成只包含人物的正方形图（骨骼外框 × 1.25，缩放到设定尺寸），存到 `record/<姓名>/training/crops/`，
   并在 `training/metadata.json` 中记录原图框和归一化关键点。
3. 以 Ultralytics YOLO11-pose（33 个 MediaPipe 关键点）微调，有 Apple GPU（MPS）时自动使用。每 5 个 3 秒片段留出 1 个
   作为验证集，相邻帧不会同时出现在训练和验证里。
4. 在验证关键帧上分别评估新模型和 MediaPipe（误差 / 躯干长度、脚部、PCK），结果显示在对话框并写入
   `training/report.json`；模型为 `training/model.pt`。

之后用它做姿态识别（模型没把握的帧仍由 MediaPipe 兜底）：

```bash
uv run pipeline/pose.py video/run.MP4 --person 姓名
```

对话框里的 *Run pose with this skier's model* 做的是同一件事，并提示导入结果。命令行训练：

```bash
uv run pipeline/train_person.py --person 姓名 --video video/run.MP4 --json video/run.json --epochs 80
```

先看报告再决定是否使用：关键帧或训练轮数太少时，模型会比 MediaPipe 差。

#### 选中已训练人物时的 Analyze all：MediaPipe + 人物模型融合

按钮始终只有一个 **⚡ Analyze all**。没选人物、或人物还没有训练好的模型时，它和以前一样只用 MediaPipe。选中已训练的人物后，
每一帧还会在网页里跑这个人的模型（`training/model.onnx`，onnxruntime-web / WebGPU，裁图方式与训练截图一致），
再把两份结果融合（`web/js/fuse.js`）：

- **认成不同的人**（两者髋部中心相距超过一个躯干长）：选能延续前几帧运动的那个。
- **左右**：两者都对齐到前几帧，MediaPipe 的左右翻转会被纠正。
- **逐关节**：两者接近（< τ × 躯干长）时按置信度和 *MediaPipe ⟷ 人物模型* 权重取加权平均；相差大时选更接近运动预测的那个，
  在 τ 到 2τ 之间从平均值平滑过渡到胜出者。
- **默认值**：权重和 τ 在训练时用留出关键帧为每个人自动调好（`report.json` → `fusion`）。
- **始终跟住同一个人**（每次 Analyze all 都生效，不论是否有训练模型）：衣服颜色（躯干颜色直方图，从最初几帧学到）必须相符，
  髋部必须在画面内，两帧之间身体不能跳得太远，大小也不能突变。人物丢失一段时间后，重新找回需要更接近的颜色匹配。
  这样追踪不会跳到路过的人、树林里的“幽灵骨骼”或摄影者自己的影子上。

每帧的两份原始结果都会保存（json 里的 `frames[].cand`）。骨骼面板中的 **Fusion** 一行可以即时重新融合，不需要重新识别：
拖动权重滑块、改 τ、勾选 *Show both detections*（MediaPipe 蓝色、人物模型粉色），或对当前帧 ± 影响范围强制使用
*MediaPipe* / *Skier model*。你手动修正的骨骼关键帧始终优先。

```bash
node tools/eval_fusion.mjs record/姓名/training/eval_candidates.json
node tools/eval_fusion.mjs video/run.json
```

第一条对照留出标注评估准确度；第二条在用已训练人物分析过的视频上，在相同裁图下比较 MediaPipe、人物模型和融合结果的稳定性：
抖动、骨长一致性、左右翻转和跳变。不重新训练、只重新导出并评估：`uv run pipeline/train_person.py --person 姓名 --eval-only`。

## 元数据格式（`<视频名>.json`）

| 字段 | 内容 |
|---|---|
| `format`、`version` | `"ski-telemetry"`、1 |
| `video` | 原视频的 `width`、`height`、`fps`、`frames`、`duration`；与文件不符时渲染会拒绝执行 |
| `settings` | 雪道名称与长度、滑雪者身高、物理限制、相机视场角、姿态规则开关、pose prior |
| `annotations` | 你的真值：`pose`（关键帧 `{i, p:{关节:[x,y]}, swap, mv}`）、`boxes`（`{i, box:[x,y,w,h]}`）、`speed`、`slope`、`jumps`（已复查） |
| `frames[]` | 每帧：`src`（det / small / none）、`q`（det / interp / hold / none）、`box`、`lm`（原始 33 点 `[x,y,可见度]`）、`pose`（求解后的骨骼）、`metrics`（速度、坡度、内倾、弯型、下蹲、重心…） |
| `tele` | GoPro GPS / IMU 逐帧数据（可选） |
| `ego` | 光流得到的逐帧相机运动（可选） |
| `stats` | 峰值 / 平均速度、全程平均雷达值 |

坐标为原视频像素。关节编号沿用 MediaPipe Pose（11/12 肩，23/24 髋，25–28 膝与踝，29/30 脚后跟，31/32 脚尖；奇数为左）。

## 隐私

`.gitignore` 排除了所有视频、音频和图片格式，所有 `*.json` / `*.csv`（元数据、跟踪结果、prior、剪辑表）、模型权重和渲染目录，以及整个 `video/` 和 `record/` 文件夹（人物档案、训练截图和模型）。推送前运行：

```bash
npm run check
```

只要有看起来像素材、元数据或超过 2 MB 的文件被跟踪，它就会报错。

## 常见问题

- **网页提示 “Cannot decode video”**：Chrome 可能无法解码 HEVC / 5.3K。先转一个代理文件
  （`ffmpeg -i run.MP4 -vf scale=1920:-2 -c:v libx264 -crf 18 run_1080.mp4`），或改用 `pipeline/pose.py`。
  元数据坐标是你分析的那个文件的像素坐标。
- **“metadata is for WxH but the video is …” / 帧率不符**：元数据属于另一个文件或重新编码过的副本，请用分析时的同一个文件渲染。
- **合成时提示叠加块 “missing or out of date”**：用相同的 `--lang` / `--panel` / `--size` 再运行一次 `overlay.py`，只会重画过期的块。

## 许可

MIT
