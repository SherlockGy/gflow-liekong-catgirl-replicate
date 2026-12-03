# 裂空现影跨材质视频复刻实战（`gflow-cli` + 本机 `RealESRGAN` 超分）

本项目参考 [gflow-stairwell-gothic-replicate](https://github.com/SherlockGy/gflow-stairwell-gothic-replicate) 工程化管线，以 1080p 3D 白模裂空现影视频为底稿，将无材质光头白模替换为电影级日韩半写实 CG 紫发异瞳猫娘角色，历经 1 轮 360p 探路与 4 轮 720p 逐帧精修，最终经本机 `RealESRGAN_x4plus` 稳态超分与响度合规合流，交付通过硬指标终检与 1 帧步长连续性核验的 1080p 成片。

---

## 一、核心成果与仓库边界

| 对比维度 | 原始参考视频 | 最终交付成片（v4） |
|---|---|---|
| 文件路径 | [duoma_liekong_white_1080p.mp4](assets/source/duoma_liekong_white_1080p.mp4) | [liekong_gemini_catgirl_1080p_realesrgan_v4_final.mp4](deliverables/liekong_gemini_catgirl_1080p_realesrgan_v4_final.mp4) |
| 分辨率 / 帧率 / 时长 | 1920×1080，30 fps，154 帧，5.133 s | 1920×1080，24 fps，124 帧，5.167 s |
| 文件体积 | 889 KB | 4.34 MB |
| 主体与画面质量 | 3D 光头白模 + 白 T 恤 + 底部半透明水印 | 日韩半写实 CG 紫发异瞳猫娘（无水印、单镜头无硬切、物理遮挡与同一只左手连贯） |
| 编码与播放兼容 | H.264 / `yuv420p` / 最大 GOP 5.13 s / 响度 -7.66 LUFS（+1.81 dBTP 削顶告警） | H.264 High、`yuv420p`、`bt709`、`+faststart`、最大 GOP 1.0 s、响度 -16.1 LUFS（-6.61 dBTP，零告警） |
| 云端视频积分消耗 | — | 65 积分（360p 探路 5 积分 + 720p v1/v2/v3/v4 各 15 积分；`image i2i` 不耗视频积分，本机超分 0 积分） |

### 仓库目录结构（仅收录最终参与资产与关键排雷图证）

- **随仓库上传**：原始参考视频、最终交付成片（v4）、实际参与的原始角色图与衍生参考图、最终使用的 3 份提示词（2 份衍生图 + 1 份视频重绘）、本机超分脚本、终检与排雷对照图证。
- **通过 `.gitignore` 仅留本地（不上传）**：`work/` 目录下的静音中间片、360p/720p 中间母带、数百张中间序列帧 PNG、未参与最终版的废弃图/历史成片与本地模型权重。

```text
.
├── README.md                                                # 全流程复盘、成功与失败经验及复现指南
├── .gitignore                                               # 隔离本地 work/、权重与系统临时文件
├── assets/
│   ├── source/                                              # 原始素材（仅保留实际参与项）
│   │   ├── duoma_liekong_white_1080p.mp4                    # 原始 1080p 3D 白模参考底稿
│   │   └── 01-人物半身像-v1.png                              # 原始半身定妆基准（日韩半写实紫发猫娘）
│   ├── derived/                                             # 最终 v4 实际使用的衍生抽帧与定妆图
│   │   ├── src_frame-01-f0.png                              # 原视频 0.00s 开场持布抽帧
│   │   ├── src_frame-05-f135.png                            # 原视频 4.50s 裂空现影直视抽帧
│   │   ├── ref_scene_cloth.jpg                              # 开场持布同场景定妆图（v1 入选）
│   │   └── ref_scene_rift_v2.jpg                            # 不透明下沿裂空现影定妆图（v2 入选）
│   └── audit/                                               # 终检、超分与 4 项失败排雷图证
│       ├── final_1080p_realesrgan_v4_audit.png              # 最终 v4 成品 24 格综合体检联络表
│       ├── cmp_720p_vs_1080p_realesrgan_v4_f116.png         # 最终 v4 720p 母带 vs 1080p 本机超分对照
│       ├── cmp_v1_vs_v2_cloth_f25.png                       # 排雷图证 1：盖布猫耳穿模修复前后
│       ├── cmp_v1_vs_v2_rift_f101.png                       # 排雷图证 2：裂缝下沿半透明虚影修复前后
│       ├── cmp_v2_vs_v3_hand_f45.png                        # 排雷图证 3：破次元初始右手翻转定位
│       └── cmp_v3_vs_v4_f55_continuity.png                  # 排雷图证 4：中间帧白模直通硬切 vs 单镜头左袖撕裂
├── deliverables/
│   └── liekong_gemini_catgirl_1080p_realesrgan_v4_final.mp4 # 最终 1080p 交付成片
├── prompts/                                                 # 最终使用的 3 份完整提示词
│   ├── 01_scene_cloth_v1_selected.txt                       # 开场持布衍生图提示词
│   ├── 02_scene_rift_v2_selected.txt                        # 不透明裂空衍生图提示词
│   └── 03_video_edit_720p_v4_selected.txt                   # 最终 720p v4 视频重绘提示词
└── scripts/
    └── upscale_seq_mps.py                                   # 本机 PyTorch MPS RealESRGAN 分块羽化超分脚本
```

---

## 二、底稿选型与素材筛选

### 1. 两支【裂空】参考视频对比结论

| 评估维度 | 朵妈学AI（1080p 白模底稿） | 窗边小汐（540p 二创成片） | 决策 |
|---|---|---|---|
| 分辨率与画幅 | `1920×1080`（标准 16:9），30 fps，5.133 s | `940×540`（非标比例），30 fps，5.067 s | `朵妈学AI` 清晰度与比例占优 |
| 角色头身比例 | 全程成人 3D 比例，与 7.1 头身目标角色直接对齐 | 前半段为 2.5 头身 2D Q 版小人，角色资产库无 Q 版设定且规范禁止幼态比例 | `朵妈学AI` 无比例冲突 |
| 画风污染风险 | 纯灰白 3D 体积光，无 2D 描边与高饱和色彩残留 | 高饱和水蓝 2D 动漫且地面残留蓝色鲨鱼斗篷，易引发色偏与 2D 残留 | `朵妈学AI` 跨材质更稳 |
| 底部水印 | 底部正中有浅灰水印 `朵妈学AI / AIGC` | 无水印 | 可通过无水印参考图与提示词彻底清除 |

### 2. 原始角色资产筛选

- **仅使用 [01-人物半身像-v1.png](assets/source/01-人物半身像-v1.png)**：本片两段镜头均为腰部以上取景，`01` 已完整定义日韩半写实脸型、左玫红/右金黄异色瞳、紫粉渐变波浪发、猫耳、单侧四角星发饰及深靛蓝星法师上装与宽袖。
- **排除 `02-全身三视图`、`03-服装细节`、`04-道具细节`**：三视图正面带灰底无脸遮罩，且本片不涉及下半身或浮空拆解道具，不传入可避免挤占参考槽位与引入无脸干扰。

---

## 三、端到端管线架构

```text
[assets/source/duoma_liekong_white_1080p.mp4]
   ├── ffmpeg (-c:v copy -an) ────────> work/duoma_muted.mp4（去音轨规避版权音频拦截）
   ├── ffmpeg (-vn -c:a copy) + media.py audio loudnorm (-16 LUFS) ──> work/orig_bgm_norm.m4a
   └── 抽 2 关键帧：f=0 (0.00s 开场持布) / f=135 (4.50s 裂空直视)
                │
                ▼
[assets/source/01-人物半身像-v1.png] ──> gflow-cli image i2i (nano-pro, 16:9, -n 2, 0 视频积分)
                │                         ├── assets/derived/ref_scene_cloth.jpg   (开场持布定妆)
                │                         └── assets/derived/ref_scene_rift_v2.jpg (不透明下沿裂空定妆)
                ▼
[work/duoma_muted.mp4 + ref_scene_cloth + ref_scene_rift_v2 + 01-人物半身像]
                │
                └──> gflow-cli video edit (omni-1.2, 16:9, 720p, 15 积分) ──> 124 帧单镜头定稿母带
                                │
                                ▼
                     ffmpeg 无损拆 124 帧 PNG ──> scripts/upscale_seq_mps.py (RealESRGAN_x4plus, 85/15 融合)
                                │
                                ▼
                     media.py image check-seq ──> video deliver --seq-dir (合流 orig_bgm_norm.m4a) ──> video cuts & video audit
                                │
                                ▼
                     [deliverables/liekong_gemini_catgirl_1080p_realesrgan_v4_final.mp4]
```

---

## 四、成功经验总结（可复用方法论）

1. **三图黄金组合（首场景定妆 + 尾场景定妆 + 纯净身份图）**：
   - 只给 `omni-1.2 video edit` 喂入两张首尾场景锚点图（[ref_scene_cloth.jpg](assets/derived/ref_scene_cloth.jpg)、[ref_scene_rift_v2.jpg](assets/derived/ref_scene_rift_v2.jpg)）与一张纯净半身身份图（[01-人物半身像-v1.png](assets/source/01-人物半身像-v1.png)），即可保持全片单镜头连续（`video cuts = 1`），不触发硬切或原视频直通拷贝。
2. **视觉歧义必须在 0 视频积分的 `image i2i` 阶段提前解完**：
   - 裂缝下沿是否不透明、顶部猫耳是否留白、底部水印是否归零、异色瞳左右锁定与星饰单侧锁定，先在 `nano-pro image i2i` 里做到一眼无歧义，再交给 `video edit`，成本远低于在视频阶段反复抽卡。
3. **无声原视频重绘 + 响度合规原 BGM 后期合流**：
   - 去音轨提交规避音频版权拦截；提取原 BGM 后先测响度（原片 `-7.66 LUFS` / `+1.81 dBTP` 过响且削顶告警），通过 `media.py audio loudnorm --target -16` 做二遍线性标准化至 `-16.01 LUFS` / `-6.57 dBTP`，保住 `2.00s` 裂空鼓点同步同时消除音轨告警。
4. **物理遮挡与身体连续性要写“具体到部位与时钟方位”的强规则**：
   - 写清“厚实不透明白布全遮盖头、脸、双猫耳、呆毛、发包，严禁任何部位穿布”与“角色本人带白边深靛蓝宽袖的左手（掌心朝镜头、大拇指在左侧 9 点方向）从裂口伸出直接划开裂口”，比泛泛写“自然过渡”有效得多。
5. **本机 MPS `RealESRGAN_x4plus` 85/15 融合超分**：
   - 720p 无损拆帧后走本机 FP16 分块羽化 4× 超分并缩回 `1920×1080`，与原帧 Lanczos 基底按 85%/15% 混合，规避云端超分切块清晰度断层与丢帧，同时兼顾发丝星饰锐度与半写实丝绒肤质。

| 开场抽帧基准（`f=0`） | 开场持布定妆图（已选用） | 裂空抽帧基准（`f=135`） | 不透明裂空定妆图 v2（已选用） |
| :---: | :---: | :---: | :---: |
| ![src_cloth](assets/derived/src_frame-01-f0.png) | ![ref_cloth](assets/derived/ref_scene_cloth.jpg) | ![src_rift](assets/derived/src_frame-05-f135.png) | ![ref_rift](assets/derived/ref_scene_rift_v2.jpg) |

| 最终 v4 720p 母带 vs 本机 RealESRGAN 1080p 实拍对照（`f=116`） |
| :---: |
| ![cmp_upscale_v4](assets/audit/cmp_720p_vs_1080p_realesrgan_v4_f116.png) |

---

## 五、失败与踩坑经验全复盘（附实拍图证）

本次共经历 4 类典型失败，每一类都暴露了容易被低密抽帧掩盖的隐蔽问题：

| 轮次 | 暴露问题与时段 | 根因分析 | 修正手段与验证门禁 | 实拍图证 |
|---|---|---|---|---|
| **360p 探路** | `0.75s–1.50s` 二次抛布未盖头，随后在 `1.75s` 硬切消失 | 模型过度保护参考图中的正脸，拒绝让下落的白布盖住人脸 | 提示词拆出显式 3 段时序，强制单次抛布盖头并塌落出底边 | — |
| **720p v1（缺陷 A）** | `0.67s–1.25s`（`f=16–30`）白布盖头时猫耳、呆毛、发包穿透布面露出 | 提示词全局强调猫耳与发饰，未对盖布时段写明“不透明织物物理全遮挡” | 增加盖布期厚实不透明遮挡硬规则，禁止任何猫耳尖或发饰穿出布面 | [cmp_v1_vs_v2_cloth_f25.png](assets/audit/cmp_v1_vs_v2_cloth_f25.png) |
| **720p v1（缺陷 B）** | `2.50s–5.12s`（`f=60–123`）裂缝下沿实心外墙透出腹部与紫色腰带半透明虚影 | v1 裂空定妆图下沿雾气偏薄，且 `01` 半身像露腰特征强，模型将腰腹半透明叠印在裂缝外墙上 | 重出不透明下沿定妆图 [ref_scene_rift_v2.jpg](assets/derived/ref_scene_rift_v2.jpg) + 裂缝内外双重不透明约束 | [cmp_v1_vs_v2_rift_f101.png](assets/audit/cmp_v1_vs_v2_rift_f101.png) |
| **720p v2** | `1.58s–1.83s`（`f=38–44`）破次元起手为大拇指朝右（3 点方向）的右手，`2.00s` 接左臂时翻成大拇指朝左的左手 | 提示词未锁定大拇指时钟方位，模型在无手部锚点时随机抽中翻转右手 | 在提示词中锁死掌心朝镜头且大拇指始终在左侧 7–9 点方向 | [cmp_v2_vs_v3_hand_f45.png](assets/audit/cmp_v2_vs_v3_hand_f45.png) |
| **720p v3（反面教材）** | `f=40–54` 漏出原白模灰白手与光头人脸，`f=54→55` 单帧硬切跳变成角色另一只手 | **核心教训**：为修正 v2 手部翻转，额外喂入了一张像素贴合原白模白雾的 `1.80s` 撕裂手图作为第 4 张 `--ref`，反而诱发模型在该时段直接拷贝原白模视频，直到现身帧才硬切回角色；且只看隔帧抽查恰好跨过了 `f=54→55` 硬切点 | **撤掉第 4 张中间帧参考图**，回归 3 图单镜头架构，改由提示词让角色本人带深靛蓝白边宽袖的左手在 `1.55s` 直接破空撕裂；**验收必须加 `video cuts --threshold 0.15`（硬要求 1 个镜头）+ 过渡段 1 帧步长逐帧核查** | [cmp_v3_vs_v4_f55_continuity.png](assets/audit/cmp_v3_vs_v4_f55_continuity.png) |

| 缺陷 1 修复：盖布猫耳穿模（`f=25`） | 缺陷 2 修复：裂缝下沿半透明虚影（`f=101`） |
| :---: | :---: |
| ![fix_cloth](assets/audit/cmp_v1_vs_v2_cloth_f25.png) | ![fix_rift](assets/audit/cmp_v1_vs_v2_rift_f101.png) |

| 缺陷 3 定位：v2 初始右手翻转（`f=45`） | 缺陷 4 修复：v3 白模漏帧硬切 vs v4 单镜头左袖撕裂（`f=55`） |
| :---: | :---: |
| ![fix_hand](assets/audit/cmp_v2_vs_v3_hand_f45.png) | ![fix_cut](assets/audit/cmp_v3_vs_v4_f55_continuity.png) |

---

## 六、最终提示词索引与 CLI 复现流程

仓库 `prompts/` 目录仅保留最终参与出片的 3 份提示词：

1. [prompts/01_scene_cloth_v1_selected.txt](prompts/01_scene_cloth_v1_selected.txt) — 开场持布定妆图（产出 `assets/derived/ref_scene_cloth.jpg`）
2. [prompts/02_scene_rift_v2_selected.txt](prompts/02_scene_rift_v2_selected.txt) — 不透明下沿裂空现影定妆图（产出 `assets/derived/ref_scene_rift_v2.jpg`）
3. [prompts/03_video_edit_720p_v4_selected.txt](prompts/03_video_edit_720p_v4_selected.txt) — 最终单镜头 720p v4 视频重绘提示词

```bash
# 1. 创建 Flow 项目并准备静音底稿、响度合规 BGM 与关键抽帧
gflow-cli project create --name "liekong-gemini-catgirl-replicate" --json
mkdir -p work/frames_720p work/frames_1080p work/scene_cloth work/scene_rift work/derived

ffmpeg -v error -i assets/source/duoma_liekong_white_1080p.mp4 -c:v copy -an work/duoma_muted.mp4
ffmpeg -v error -i assets/source/duoma_liekong_white_1080p.mp4 -vn -c:a copy work/orig_bgm.m4a
uv run <media-tools>/scripts/media.py audio loudnorm --input work/orig_bgm.m4a --output work/orig_bgm_norm.m4a --target -16
uv run <media-tools>/scripts/media.py video frames \
  --input assets/source/duoma_liekong_white_1080p.mp4 --frames 0,135 --out-dir work/derived --prefix src_frame

# 2. 生成 2 张 16:9 同场景定妆参考图（0 视频积分），各出 2 张候选后择优拷入 assets/derived/
gflow-cli image i2i "<prompts/01_scene_cloth_v1_selected.txt 正文>" \
  --ref assets/derived/src_frame-01-f0.png \
  --ref assets/source/01-人物半身像-v1.png \
  --model nano-pro --aspect 16:9 -n 2 --project <PROJECT_ID> --out work/scene_cloth --json

gflow-cli image i2i "<prompts/02_scene_rift_v2_selected.txt 正文>" \
  --ref assets/derived/src_frame-05-f135.png \
  --ref assets/source/01-人物半身像-v1.png \
  --model nano-pro --aspect 16:9 -n 2 --project <PROJECT_ID> --out work/scene_rift --json

# 从 work/scene_cloth 与 work/scene_rift 各选 1 张通过目检的候选图，保存为：
#   assets/derived/ref_scene_cloth.jpg
#   assets/derived/ref_scene_rift_v2.jpg

# 3. 3 图联锁提交 Omni 1.2 720p 重绘（15 积分）
gflow-cli video edit work/duoma_muted.mp4 "<prompts/03_video_edit_720p_v4_selected.txt 正文>" \
  --ref assets/derived/ref_scene_cloth.jpg \
  --ref assets/derived/ref_scene_rift_v2.jpg \
  --ref assets/source/01-人物半身像-v1.png \
  --model omni-1.2 --aspect 16:9 --resolution 720p --max-credits 60 \
  --project <PROJECT_ID> --out-file work/liekong_720p_v4.mp4 --json

# 4. 关键验收门禁：硬切检测（必须为 1 个镜头）+ 过渡段 1 帧步长抽查
uv run <media-tools>/scripts/media.py video cuts --input work/liekong_720p_v4.mp4 --threshold 0.15 --min-shot 0.1
uv run <media-tools>/scripts/media.py video frames --input work/liekong_720p_v4.mp4 --frames 38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59 --output work/hand_step1.png

# 5. 无损拆帧并运行本机 MPS RealESRGAN_x4plus 稳态超分
ffmpeg -v error -i work/liekong_720p_v4.mp4 -fps_mode passthrough work/frames_720p/frame_%05d.png
uv run scripts/upscale_seq_mps.py \
  --model /path/to/RealESRGAN_x4plus.pth \
  --in-dir work/frames_720p --out-dir work/frames_1080p \
  --width 1920 --height 1080 --esrgan-weight 0.85

# 6. 序列帧体检、合规编码合流原 BGM 与终检
uv run <media-tools>/scripts/media.py image check-seq --in-dir work/frames_1080p --expected-count 124 --size 1920x1080 --check-black
uv run <media-tools>/scripts/media.py video deliver \
  --seq-dir work/frames_1080p --fps 24 --pattern "frame_%05d.png" \
  --audio work/orig_bgm_norm.m4a \
  --output deliverables/liekong_gemini_catgirl_1080p_realesrgan_v4_final.mp4 --preset web-1080p
uv run <media-tools>/scripts/media.py video audit \
  --input deliverables/liekong_gemini_catgirl_1080p_realesrgan_v4_final.mp4 \
  --sheet assets/audit/final_1080p_realesrgan_v4_audit.png --roi 0,0,1,1
```

---

## 七、最终成品硬指标终检清单（v4）

| 验收维度 | 验收标准 | 终检实测值 | 状态 |
|---|---|---|---|
| 序列帧完整性 | 124 帧连续无缺帧、无损坏、无全黑帧 | 124/124（`1920×1080`）校验通过 | 通过 |
| 规格与兼容 | 1920×1080、24 fps、H.264 `yuv420p`、`bt709`、`+faststart` | 1920×1080、24 fps、`yuv420p`、`bt709`、`+faststart` | 通过 |
| 码率与拖动体验 | 无滑窗码率暴涨（< 3.5× 均值），最大 GOP ≤ 1.0 s | 均值 6.52 Mbps / 峰值 9.73 Mbps（1.49×），最大 GOP 1.0 s | 通过 |
| 镜头连续性 | 过渡段无硬切、无白模漏帧、同一只左手连贯撕裂 | `video cuts = 1`，`f=38–59` 1 帧步长复核无跳变 | 通过 |
| 画面异常与物理遮挡 | 死帧/黑帧/白闪/水印均为 0，盖布无穿模、裂缝下沿无透明虚影 | 死帧 0、黑帧 0、白闪 0、零水印、物理遮挡达标 | 通过 |
| 音轨健康与同步 | 响度接近 -16 LUFS、真峰值 ≤ -0.5 dBTP、音画差 ≈ 0 | `-16.1 LUFS`、`-6.61 dBTP`、音画差 `0.000 s` | 通过 |

![final_audit_v4](assets/audit/final_1080p_realesrgan_v4_audit.png)

---

## 【说人话】

- 这类“白模换角色”视频最容易翻车在三个物理细节：白布盖头时猫耳穿模、裂缝下沿透出半透明肚子、以及破次元那只手前后左右手翻转或直接硬切换手。
- 最值钱的一条反面经验：千万不要为了修中间几帧的动作，给 `video edit` 额外喂一张“贴着原白模轮廓改的中间过渡图”（本片 v3 的 `ref_scene_tear.jpg`），模型会直接偷懒抄原白模视频再硬切回新角色；稳妥做法是只保留“首景 + 尾景 + 身份”3 张图，把动作和遮挡规则写死在提示词里，并用 `video cuts` 和 1 帧步长检查过渡段。
- 整条管线跑通后，720p 母带只花 15 积分，本机 MPS RealESRGAN 超分 124 帧耗时约 8 分钟且零积分，交付成片各项技术指标与主观连贯度均一次过审。
