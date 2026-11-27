#let navy = rgb("#15324B")
#let teal = rgb("#087E8B")
#let orange = rgb("#E58A2B")
#let ink = rgb("#243746")
#let muted = rgb("#617482")
#let surface = rgb("#F2F6F8")
#let border = rgb("#D8E2E8")

#set page(width: 13.333in, height: 7.5in, margin: (x: 42pt, y: 34pt))
#set text(
    font: ((name: "Lato", covers: "latin-in-cjk"), "Noto Serif CJK SC"),
    size: 17pt,
    fill: ink,
    lang: "zh",
    region: "cn",
)
#set par(leading: 0.72em)

#let page-title(kicker, title, subtitle) = [
    #text(size: 11pt, weight: "bold", fill: teal, tracking: 0.08em)[#kicker]
    #v(6pt)
    #text(size: 27pt, weight: "bold", fill: navy)[#title]
    #v(5pt)
    #text(size: 13pt, fill: muted)[#subtitle]
    #v(17pt)
]

#let card(title, body) = block(
    width: 100%,
    fill: surface,
    stroke: 0.8pt + border,
    inset: 14pt,
    radius: 7pt,
)[
    #text(size: 14pt, weight: "bold", fill: navy)[#title]
    #v(8pt)
    #body
]

#let metric(value, label, color: teal) = [
    #text(size: 30pt, weight: "bold", fill: color)[#value]
    #linebreak()
    #text(size: 12pt, fill: muted)[#label]
]

#align(center)[
    #v(72pt)
    #text(size: 34pt, weight: "bold", fill: navy)[TriNDet]
    #v(10pt)
    #text(size: 22pt, fill: ink)[可见光、红外与深度融合目标检测]
    #v(28pt)
    #line(length: 64pt, stroke: 2pt + orange)
    #v(24pt)
    #text(size: 16pt, fill: muted)[12 类目标 · 三模态输入 · 多模型融合]
    #v(59pt)
    #text(size: 13pt, fill: muted)[彭靖轩 · 202400130242]
]

#pagebreak()
#page-title("01 / 任务与数据", [让三种传感器共同定位目标], [空间对齐的可见光、红外和深度图像，识别 12 个前景类别。])
#grid(
    columns: (1fr, 1fr, 1fr),
    gutter: 14pt,
    card([数据规模], [
        #metric("2,000", [标注训练帧])
        #v(9pt)
        #metric("1,000", [无标注测试帧], color: orange)
        #v(9pt)
        固定随机种子留出 200 帧验证，其余 1,800 帧训练。
    ]),
    card([输入模态], [
        - 可见光保留 RGB 三通道
        - 红外转为灰度
        - 深度保留原始位深读取
        #v(8pt)
        三种图像按同一几何尺寸缩放，保证像素空间对齐。
    ]),
    card([关键清洗], [
        - 深度仅对正值做百分位截断归一化，零值保留为无效值
        - 框裁切到图像边界
        - 移除非法类别、退化框与重复框
        #v(8pt)
        训练时同步翻转三模态与框，并随机屏蔽单一模态。
    ]),
)

#pagebreak()
#page-title("02 / 基线模型", [从五通道 FCOS 建立基线], [统一输入与训练流程，按留出集 mAP 保存最佳权重。])
#grid(
    columns: (1fr, 1fr),
    gutter: 16pt,
    card([检测器结构], [
        - 5 通道早期融合输入
        - 随机初始化 ResNet-18 主干
        - 128 通道 P3–P7 特征金字塔
        - 多尺度位置预测类别、边界框和中心度
        #v(8pt)
        损失由焦点分类、GIoU 定位和中心度 BCE 组成。
    ]),
    card([训练配置], [
        - AdamW，权重衰减 0.01
        - 训练 80 轮，批量大小 4
        - 最大学习率 5 × 10⁻⁴，线性预热后余弦衰减
        - 梯度裁剪范数 10，硬件支持时使用 BF16
        #v(8pt)
        最佳基础权重来自第 54 轮。
    ]),
)
#v(14pt)
#block(fill: navy, inset: 14pt, radius: 7pt)[
    #text(size: 14pt, weight: "bold", fill: white)[基线留出集 mAP]
    #h(14pt)
    #text(size: 23pt, weight: "bold", fill: white)[0.2931]
    #h(10pt)
    #text(size: 13pt, fill: white)[960 px 输入 · FCOS]
]

#pagebreak()
#page-title("03 / 迭代一", [提高分辨率，补足小目标细节], [在基础 FCOS 权重上微调高分辨率模型，再融合两种尺度预测。])
#grid(
    columns: (1fr, 1fr, 1fr),
    gutter: 14pt,
    card([960 px 基础 FCOS], [
        #metric("0.2931", [留出集 mAP])
        #v(12pt)
        #text(size: 13pt, fill: muted)[平台分数 0.286]
    ]),
    card([加入 1440 px FCOS], [
        #metric("0.3528", [融合后留出集 mAP], color: orange)
        #v(12pt)
        #text(size: 13pt, fill: muted)[平台分数 0.327]
    ]),
    card([微调方式], [
        - 从基础权重初始化
        - 1440 px 长边输入
        - 微调 6 轮，批量大小 2
        - 学习率 1 × 10⁻⁴
        #v(8pt)
        每个尺度都评估原图与水平翻转图。
    ]),
)
#v(16pt)
#block(fill: rgb("#FFF5E9"), stroke: 0.8pt + rgb("#F1D7B8"), inset: 14pt, radius: 7pt)[
    #text(size: 15pt, weight: "bold", fill: navy)[结果]
    #h(8pt)
    留出集 mAP 提升 #text(weight: "bold", fill: orange)[0.0597]；平台分数提升 #text(weight: "bold", fill: orange)[0.041]。
]

#pagebreak()
#page-title("04 / 迭代二", [加入 P2，强化小目标检测], [多尺度 FCOS 与 Faster R-CNN 融合，配合稀有类抽样和聚焦裁剪。])
#grid(
    columns: (1fr, 1fr),
    gutter: 12pt,
    card([P2 的作用], [
        对约 16 px 宽的目标，P3 步长 8 px 约覆盖 2 个网格，P2 步长 4 px 约覆盖 4 个网格。更细网格提供更多定位位置。
    ]),
    card([训练增强], [
        - Faster R-CNN 训练 32 轮，批量大小 4
        - 稀有类加权抽样，最高权重 3 倍
        - 小目标聚焦裁剪，三模态与标注同步变换
        - 使用 EMA 权重评估
    ]),
)
#v(12pt)
#grid(
    columns: (1fr, 1fr),
    gutter: 12pt,
    card([加入前 · 双尺度 FCOS], [
        #metric("0.3528", [留出集 mAP])
        #text(size: 12pt, fill: muted)[平台分数 0.327]
    ]),
    card([最终 · 三模型融合], [
        #metric("0.5720", [留出集 mAP], color: orange)
        #text(size: 12pt, fill: muted)[平台分数 0.556]
    ]),
)

#pagebreak()
#page-title(
    "05 / 推理与融合",
    [先对齐坐标，再融合检测结果],
    [三组模型覆盖不同分辨率与检测结构，每个模型同时处理原图和翻转图。],
)
#grid(
    columns: (1fr, 1fr, 1fr),
    gutter: 14pt,
    card([01 · 坐标还原], [
        - 翻转预测映射回原图
        - 不同分辨率的框缩放到统一坐标系
        - 保留类别与置信度
    ]),
    card([02 · 框融合], [
        - 同类别框互为最佳匹配
        - IoU 至少 0.55 时合并
        - 按置信度加权融合坐标与分数
    ]),
    card([03 · 输出控制], [
        - 按类别执行 NMS，IoU 阈值 0.60
        - 每帧最多输出 100 个框
        - ZIP 内每个测试帧都有对应文本文件
    ]),
)
#v(16pt)
#block(fill: surface, stroke: 0.8pt + border, inset: 14pt, radius: 7pt)[
    #text(size: 14pt, weight: "bold", fill: navy)[评估口径]
    #h(10pt)
    COCO 风格 mAP：对 12 类目标，在 IoU 0.50–0.95（步长 0.05）上计算 AP 并取平均。
]

#pagebreak()
#page-title("06 / 结果与总结", [逐步迭代，获得稳定提升], [留出集与平台分数随两轮迭代同步上升。])
#grid(
    columns: (1fr, 1fr, 1fr),
    gutter: 10pt,
    card([基础 FCOS], [
        #text(size: 24pt, weight: "bold", fill: navy)[0.2931]
        #linebreak()
        #text(size: 11pt, fill: muted)[平台 0.286]
    ]),
    card([双尺度 FCOS], [
        #text(size: 24pt, weight: "bold", fill: orange)[0.3528]
        #linebreak()
        #text(size: 11pt, fill: muted)[平台 0.327]
    ]),
    card([三模型融合], [
        #text(size: 24pt, weight: "bold", fill: teal)[0.5720]
        #linebreak()
        #text(size: 11pt, fill: muted)[平台 0.556]
    ]),
)
#v(12pt)
#card([实验体会], [
    小目标对坐标误差敏感。边长 16 px 的正方形框水平偏移 2 px，IoU 约降至 0.78。训练增强同步变换图像与框，推理融合前还原翻转和缩放坐标。
])
#v(8pt)
#align(center)[#text(size: 11pt, fill: muted)[后续方向：模态消融 · 分支特征融合 · 置信度校准]]
