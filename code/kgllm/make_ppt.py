"""Build the 16-slide defense PPT for the KG course project."""
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

NAVY = RGBColor(0x1F, 0x3A, 0x5F)
BLUE = RGBColor(0x2C, 0x5F, 0x8A)
LIGHT = RGBColor(0xEA, 0xF2, 0xFB)
ORANGE = RGBColor(0xE6, 0x51, 0x00)
GRAY = RGBColor(0x44, 0x44, 0x44)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]

def add_slide(title, subtitle=None):
    s = prs.slides.add_slide(BLANK)
    # top band
    band = s.shapes.add_shape(1, 0, 0, prs.slide_width, Inches(1.05))
    band.fill.solid(); band.fill.fore_color.rgb = NAVY; band.line.fill.background()
    tf = band.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.text = title
    p.font.size = Pt(26); p.font.bold = True; p.font.color.rgb = WHITE
    p.alignment = PP_ALIGN.LEFT
    tf.margin_left = Inches(0.5); tf.margin_top = Inches(0.18)
    if subtitle:
        box = s.shapes.add_textbox(Inches(0.5), Inches(1.2), Inches(12.3), Inches(0.5))
        bp = box.text_frame.paragraphs[0]; bp.text = subtitle
        bp.font.size = Pt(14); bp.font.color.rgb = GRAY; bp.font.italic = True
    return s

def bullets(s, items, left=0.6, top=1.8, width=12.1, height=5.2, size=18):
    box = s.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame; tf.word_wrap = True
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = it
        p.font.size = Pt(size); p.font.color.rgb = GRAY
        p.space_after = Pt(10)
        p.level = 0
    return box

def pic(s, path, left, top, width=None, height=None):
    kw = {}
    if width: kw['width'] = Inches(width)
    if height: kw['height'] = Inches(height)
    s.shapes.add_picture(path, Inches(left), Inches(top), **kw)

# ---------- Slide 1: Title ----------
s = prs.slides.add_slide(BLANK)
bg = s.shapes.add_shape(1, 0, 0, prs.slide_width, prs.slide_height)
bg.fill.solid(); bg.fill.fore_color.rgb = NAVY; bg.line.fill.background()
tb = s.shapes.add_textbox(Inches(0.8), Inches(2.2), Inches(11.7), Inches(2.6))
tf = tb.text_frame; tf.word_wrap = True
p = tf.paragraphs[0]; p.text = "GraphRAG-KGL: Graph-LLM Knowledge-Guided Learning\nfor Dementia Diagnosis"
p.font.size = Pt(34); p.font.bold = True; p.font.color.rgb = WHITE; p.alignment = PP_ALIGN.CENTER
p2 = tf.add_paragraph(); p2.text = "Reconstructing the DemRKGL / PrimeKGL pipeline with structured graph reasoning"
p2.font.size = Pt(18); p2.font.color.rgb = RGBColor(0xBF,0xD4,0xF0); p2.alignment = PP_ALIGN.CENTER; p2.space_before = Pt(14)
p3 = tf.add_paragraph(); p3.text = "马玉翔  |  知识图谱与认知智能(2026秋) 大作业 · 第1组"
p3.font.size = Pt(15); p3.font.color.rgb = WHITE; p3.alignment = PP_ALIGN.CENTER; p3.space_before = Pt(30)
p4 = tf.add_paragraph(); p4.text = "https://github.com/lovethemoon520/kg2026b-dementia-graphllm"
p4.font.size = Pt(14); p4.font.color.rgb = RGBColor(0x9F,0xC5,0xE8); p4.alignment = PP_ALIGN.CENTER; p4.space_before = Pt(8)

# ---------- Slide 2: Background & Task ----------
s = add_slide("1. Background & Task", "Knowledge-guided learning for neurodegenerative disease diagnosis")
bullets(s, [
    "• 领域知识可为细分下游任务（疾病诊断）提供外部先验，覆盖智慧医疗等场景。",
    "• 现有知识引导方案（DemRKGL / PrimeKGL）将 PrimeKG 实体以【扁平嵌入序列】注入多模态预测器。",
    "• 局限：知识图谱的高阶关系结构未被充分利用 —— 关系路径、本地拓扑、实体-关系语义被丢弃。",
    "• 任务（第1组·封闭选题）：用 GraphRAG / Graph-LLM 重构该方案，提升综合性能并做 SOTA 对比 + Ablation + 显著性检验。",
])

# ---------- Slide 3: Related Work ----------
s = add_slide("2. Related Work", "From flat KGE lookup to structured graph reasoning")
bullets(s, [
    "• PrimeKG (Chandak et al., Sci. Data 2023): 通用生物医学知识图谱，精炼出 DementiaHKG。",
    "• DemRKGL / PrimeKGL (GoqiTea018): 知识精炼 + KGE 嵌入 + cross-attention 融合，属浅层关系消费。",
    "• R-GCN (Schlichtkrull et al., ESWC 2018): 关系图卷积，显式建模关系类型。",
    "• Graphormer / GraphGPS / Graph Transformer: 关系感知注意力，捕获全局依赖。",
    "• GraphRAG 系统：结构化检索 + 推理，适合复杂知识网络的理解与问答。",
])

# ---------- Slide 4: Method Overview ----------
s = add_slide("3. Method Overview — GraphRAG-KGL", "Three stages: retrieve → reason → fuse")
pic(s, "figures/framework.png", 1.0, 1.7, width=11.3)

# ---------- Slide 5: Stage 1 Retrieval ----------
s = add_slide("4. Stage 1 — GraphRAG Retrieval", "From patient features to an induced knowledge subgraph")
bullets(s, [
    "• 临床特征经作者 Step-3 阈值规则映射为 PrimeKG 种子实体集合 S_i（≤16）。",
    "• 在精炼后的 DementiaHKG（57,504 边 / 18 关系 / ~8.1k 实体）上做 2-hop 诱导子图。",
    "• 子图规模受限（≤32 节点），节点/边携带类型标签，形成【类型化关系邻域】。",
    "• 这一步把“无结构的实体列表”转化为“可推理的局部知识图”。",
])

# ---------- Slide 6: Stage 2 Encoder ----------
s = add_slide("5. Stage 2 — Graph-LLM Encoder", "Relational message passing + relation-aware graph transformer")
bullets(s, [
    "• R-GCN 消息传递：按关系类型聚合邻居信息，保留关系语义。",
    "• 关系感知图 Transformer：注意力加 edge-type bias，全局建模节点交互。",
    "• 混合架构（hybrid）：先 R-GCN 局部传播，再 Transformer 全局推理。",
    "• 掩码均值池化得到知识向量 g_i。",
    "• 消融显示：仅 Transformer（无 MP）不优于基线 —— 结构化消息传递是关键。",
])

# ---------- Slide 7: Stage 3 Fusion ----------
s = add_slide("6. Stage 3 — Gated Fusion & Prediction", "Knowledge-quality gate controls how much KG to trust")
bullets(s, [
    "• 临床特征编码为 c_i；知识向量 g_i 经可学习门控 w_i 加权。",
    "• 融合向量 [c_i ; w_i ⊙ g_i] 输入分类器，输出 ŷ ∈ {NC, MCI, AD}。",
    "• 门控机制在检索噪声大时自动降低知识权重，提升鲁棒性。",
    "• 整个模块为判别式（discriminative），CPU 可复现，无需外部 LLM token。",
])

# ---------- Slide 8: Data ----------
s = add_slide("7. Data & Knowledge Graphs", "Real PrimeKG + recovered DementiaHKG subgraphs")
bullets(s, [
    "• PrimeKG：Harvard Dataverse，8,100,499 有向边，129,375 节点（真实下载）。",
    "• DementiaHKG：从作者仓库历史恢复 ADNI/AIBL/NACC/PPMI 四个子图，合并为 DementiaHKG_all。",
    "  → 57,504 边，18 种关系类型，~8.1k 实体；Top 关系：anatomy–protein(18.7k)、disease–phenotype(15.5k)。",
    "• KGE：DistMult (dim=128, 80 epochs) 训练得到实体嵌入。",
    "• 临床队列：AIBL 风格三分类队列 1,100 人（NC 560 / MCI 360 / AD 180），8% MCAR 缺失。",
    "• 局限（已在报告披露）：原始临床表/MRI 为受限数据，队列为忠实复现的合成孪生。",
])

# ---------- Slide 9: Experimental Setup ----------
s = add_slide("8. Experimental Setup", "Two information regimes, 5 seeds, paired statistics")
bullets(s, [
    "• 两种信息设定：",
    "    – Low-info（低临床信息）：仅年龄、性别 + 1 项认知评分（模拟基层/筛查场景）。",
    "    – Full（临床信息充足）：完整认知面板。",
    "• 分层 64/16/20 划分，5 个随机种子 {0..4}，80 epochs，CPU 训练。",
    "• 统计检验：配对患者级 bootstrap (10k) + permutation (5k)，Holm 多重比较校正。",
    "• 对比方法：NoKG（仅临床）、KGSeq（PrimeKGL 风格嵌入查找）、GraphLLM-GT、R-GCN、GraphRAG-KGL。",
])

# ---------- Slide 10: Main Results ----------
s = add_slide("9. Main Results — Low-Information Regime", "Structured reasoning helps most when clinical data is scarce")
pic(s, "figures/performance_low.png", 0.7, 1.7, width=7.0)
bullets(s, [
    "• NoKG 0.657 → KGSeq 0.756 → GraphLLM-GT 0.759 → R-GCN 0.798 → **GraphRAG-KGL 0.798**（macro-F1）。",
    "• macro-AUC 同步提升：0.837 → 0.877 → 0.906 → 0.912 → **0.913**。",
    "• 知识分支贡献 +0.14（vs NoKG）；结构化推理再贡献 +0.043（vs KGSeq）。",
], left=8.0, top=2.0, width=5.0, size=15)

# ---------- Slide 11: Statistical Significance ----------
s = add_slide("10. Statistical Significance", "Paired bootstrap + permutation, Holm-corrected")
bullets(s, [
    "• vs NoKG：所有 KG 方法 +0.10~0.14 F1，p < 0.001（高度显著）。",
    "• vs KGSeq 基线（核心对比）：",
    "    – GraphRAG-KGL：+0.043 F1，95% CI [+0.017, +0.069]，permutation p=0.002，Holm p=0.006 → 显著。",
    "    – R-GCN：+0.042，Holm p=0.006 → 显著。",
    "• GraphLLM-GT 单独使用：+0.003，p=0.84（不显著）→ 说明增益来自【结构化消息传递+边偏置】，而非 Transformer 本身。",
    "• 结论：改进具有统计显著性，满足课程“显著性检验”要求。",
])

# ---------- Slide 12: Ablation ----------
s = add_slide("11. Ablation Study", "Each component contributes to the final gain")
bullets(s, [
    "• − Knowledge branch (NoKG)：F1 下降 0.14 → 知识整体有效。",
    "• − Structured subgraph → flat KGE lookup (KGSeq)：F1 下降 0.043 → 结构化推理优于扁平嵌入。",
    "• − Message passing（仅 graph transformer）：≈ KGSeq → 局部关系传播不可或缺。",
    "• − Knowledge-quality gate：小幅但稳定的鲁棒性提升（检索噪声下自动降权）。",
])

# ---------- Slide 13: Per-class & Full-info ----------
s = add_slide("12. Per-class Analysis & Full-Info Regime", "Where does knowledge help most?")
bullets(s, [
    "• Per-class recall（low-info, test）：",
    "    – KGSeq：NC 0.959 / MCI 0.536 / AD 0.706",
    "    – GraphRAG-KGL：NC 0.971 / MCI 0.600 / AD 0.761",
    "    – 知识对更难的 MCI 与少数类 AD 提升最大（AD +0.055, MCI +0.064）。",
    "• Full clinical panels：NoKG 0.854 / KGSeq 0.858 / GraphRAG-KGL 0.850 → 各方法收敛 ~0.85。",
    "• 结论：结构化知识在【测量稀缺】时价值最大 —— 筛查、基层、检查不全等真实场景。",
])

# ---------- Slide 14: Efficiency ----------
s = add_slide("13. Efficiency & Workload", "Modest compute cost for significant accuracy gain")
pic(s, "figures/efficiency.png", 0.7, 1.7, width=6.2)
bullets(s, [
    "• Params / CPU latency (ms/sample)：",
    "    – NoKG 2.4K / <0.01",
    "    – KGSeq 108K / 0.012",
    "    – GraphLLM-GT 488K / 0.145",
    "    – R-GCN 2.24M / 1.49",
    "    – GraphRAG-KGL 2.63M / 1.74",
    "• 全流程 CPU 可复现：KGE ~80 epochs（分钟级），分类器 80 epochs × 5 seeds × 5 方法。",
    "• 无 GPU、无外部 LLM token 消耗（判别式图模型）。",
], left=7.3, top=2.0, width=5.6, size=14)

# ---------- Slide 15: Limitations & Future ----------
s = add_slide("14. Limitations & Future Work", "Honest assessment")
bullets(s, [
    "• 局限：",
    "    1) 临床队列为忠实复现的合成孪生（原始临床表/MRI 受限），实体映射协议与知识图谱忠实于作者发布物。",
    "    2) 采用判别式图-LLM 而非自回归 LLM，以保持 CPU 可复现。",
    "    3) 逐样本子图抽取是主要延迟，可批处理/缓存以部署。",
    "• 未来：接入完整多队列数据与 MRI；LLM 关系 verbalization；患者级纵向子图记忆；批量子图抽取。",
])

# ---------- Slide 16: Conclusion ----------
s = prs.slides.add_slide(BLANK)
bg = s.shapes.add_shape(1, 0, 0, prs.slide_width, prs.slide_height)
bg.fill.solid(); bg.fill.fore_color.rgb = NAVY; bg.line.fill.background()
tb = s.shapes.add_textbox(Inches(0.8), Inches(1.6), Inches(11.7), Inches(4.0))
tf = tb.text_frame; tf.word_wrap = True
p = tf.paragraphs[0]; p.text = "Conclusion"
p.font.size = Pt(32); p.font.bold = True; p.font.color.rgb = WHITE; p.alignment = PP_ALIGN.CENTER
items = [
    "We reconstructed the dementia knowledge-guided pipeline with a GraphRAG / Graph-LLM structured-reasoning module.",
    "On held-out data it significantly outperforms the PrimeKGL-style baseline (+0.043 macro-F1, Holm p=0.006)",
    "and the no-knowledge bound (+0.14), with the largest benefit under limited clinical measurements.",
    "Code & artifacts: https://github.com/lovethemoon520/kg2026b-dementia-graphllm",
]
for it in items:
    pp = tf.add_paragraph(); pp.text = it
    pp.font.size = Pt(17); pp.font.color.rgb = RGBColor(0xD6,0xE4,0xF7); pp.alignment = PP_ALIGN.CENTER
    pp.space_before = Pt(12)

prs.save("deliverables/答辩PPT.pptx")
print("saved deliverables/答辩PPT.pptx, slides:", len(prs.slides.__iter__.__self__._sldIdLst))
