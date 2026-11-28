from __future__ import annotations

from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from common import FIGURES_DIR, PROCESSED_DIR, REPORTS_DIR, TABLES_DIR, ensure_dirs


REPORT_DIR = REPORTS_DIR / "report"
REPORT_PATH = REPORT_DIR / "人工智能实验三-网络人名消歧-实验报告.docx"

BCUBED_F = "FMeasure_0.5_BEP-BER"
PURITY_F = "FMeasure_0.5_P-IP"


def read_table(name: str) -> pd.DataFrame:
    path = TABLES_DIR / name
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, keep_default_na=False)


def fmt(value: object, digits: int = 4) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def set_run_font(run, font_name: str = "宋体", size: int | None = None) -> None:
    run.font.name = font_name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font_name)
    if size is not None:
        run.font.size = Pt(size)


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_width(cell, width_dxa: int) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_w = tc_pr.find(qn("w:tcW"))
    if tc_w is None:
        tc_w = OxmlElement("w:tcW")
        tc_pr.append(tc_w)
    tc_w.set(qn("w:w"), str(width_dxa))
    tc_w.set(qn("w:type"), "dxa")


def set_table_geometry(table, widths: list[int]) -> None:
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    tbl_pr = table._tbl.tblPr
    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:w"), str(sum(widths)))
    tbl_w.set(qn("w:type"), "dxa")

    tbl_ind = tbl_pr.find(qn("w:tblInd"))
    if tbl_ind is None:
        tbl_ind = OxmlElement("w:tblInd")
        tbl_pr.append(tbl_ind)
    tbl_ind.set(qn("w:w"), "120")
    tbl_ind.set(qn("w:type"), "dxa")

    grid = table._tbl.tblGrid
    if grid is None:
        grid = OxmlElement("w:tblGrid")
        table._tbl.insert(0, grid)
    for child in list(grid):
        grid.remove(child)
    for width in widths:
        col = OxmlElement("w:gridCol")
        col.set(qn("w:w"), str(width))
        grid.append(col)

    for row in table.rows:
        for cell, width in zip(row.cells, widths):
            set_cell_width(cell, width)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def style_table(table, widths: list[int], header_fill: str = "F2F4F7") -> None:
    set_table_geometry(table, widths)
    for row_index, row in enumerate(table.rows):
        for cell in row.cells:
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_after = Pt(0)
                for run in paragraph.runs:
                    set_run_font(run, size=9)
            if row_index == 0:
                set_cell_shading(cell, header_fill)
                for paragraph in cell.paragraphs:
                    for run in paragraph.runs:
                        run.bold = True


def add_table(doc: Document, headers: list[str], rows: list[list[object]], widths: list[int]) -> None:
    table = doc.add_table(rows=1, cols=len(headers), style="Table Grid")
    table.rows[0].cells
    for cell, text in zip(table.rows[0].cells, headers):
        cell.text = str(text)
    for row_values in rows:
        cells = table.add_row().cells
        for cell, text in zip(cells, row_values):
            cell.text = str(text)
    style_table(table, widths)


def add_caption(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run(text)
    set_run_font(run, size=9)
    run.font.color.rgb = RGBColor(89, 89, 89)


def add_image(doc: Document, filename: str, caption: str) -> None:
    path = FIGURES_DIR / filename
    if not path.exists():
        return
    doc.add_picture(str(path), width=Inches(6.1))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_caption(doc, caption)


def configure_styles(doc: Document) -> None:
    section = doc.sections[0]
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "宋体"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.10

    for name, size, color, before, after in [
        ("Heading 1", 16, "2E74B5", 16, 8),
        ("Heading 2", 13, "2E74B5", 12, 6),
        ("Heading 3", 12, "1F4D78", 8, 4),
    ]:
        style = styles[name]
        style.font.name = "宋体"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor.from_string(color)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)


def add_paragraph(doc: Document, text: str = "", style: str | None = None) -> None:
    p = doc.add_paragraph(style=style)
    run = p.add_run(text)
    set_run_font(run)


def add_bullets(doc: Document, items: list[str]) -> None:
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.left_indent = Inches(0.5)
        p.paragraph_format.first_line_indent = Inches(-0.25)
        p.paragraph_format.space_after = Pt(4)
        run = p.add_run(item)
        set_run_font(run)


def recovery_summary(corpus_summary: pd.DataFrame, recovery_log: pd.DataFrame) -> tuple[list[list[str]], str]:
    if recovery_log.empty:
        return [], "未发现恢复日志。"

    log = recovery_log.drop_duplicates(["split", "person_key", "doc_rank"], keep="last").copy()
    log["has_page"] = log["path"].astype(str).ne("")
    rows = []
    for split, group in log.groupby("split", sort=True):
        rows.append(
            [
                split,
                str(len(group)),
                str(int(group["has_page"].sum())),
                str(int((~group["has_page"]).sum())),
                ", ".join(
                    f"{source or 'failed'}:{count}"
                    for source, count in group["source"].fillna("").value_counts().items()
                ),
            ]
        )

    total = len(log)
    recovered = int(log["has_page"].sum())
    corpus_note = ""
    if not corpus_summary.empty:
        pieces = []
        for _, row in corpus_summary.iterrows():
            pieces.append(f"{row['split']} page_found={int(row['page_found'])}/{int(row['documents'])}")
        corpus_note = "；语料重建后 " + "，".join(pieces)

    note = (
        f"本次已对 training/test 全量 URL 执行 200706 时间点的 Wayback 恢复尝试，"
        f"日志覆盖 {total} 条记录，其中成功恢复或识别已有正文 {recovered} 条"
        f"{corpus_note}。原 Dropbox 网页包链接已失效，因此正文来自 Wayback 快照，"
        "它不是官方原包的逐字复刻，但能显著缓解只有 title/snippet/url 时上下文过短的问题。"
    )
    return rows, note


def top_official_rows(official: pd.DataFrame) -> list[list[str]]:
    if official.empty:
        return []
    wanted = official[
        official["system"].isin(["AI03", "AI03_TFIDF", "AI03_TFIDF_CHAR", "ALL_IN_ONE", "ONE_IN_ONE"])
    ].copy()
    if wanted.empty:
        wanted = official.copy()
    wanted = wanted.sort_values(BCUBED_F, ascending=False).head(8)
    rows = []
    for _, row in wanted.iterrows():
        rows.append(
            [
                row["system"],
                fmt(row.get("BEP")),
                fmt(row.get("BER")),
                fmt(row.get(BCUBED_F)),
                fmt(row.get("P")),
                fmt(row.get("IP")),
                fmt(row.get(PURITY_F)),
            ]
        )
    return rows


def selected_model(best_params: pd.DataFrame, final_selection: pd.DataFrame) -> str:
    if not final_selection.empty:
        row = final_selection.iloc[0]
        return f"{row['source_model']}，阈值 {fmt(row['threshold'], 2)}"
    if best_params.empty:
        return "AI03"
    best_b3 = best_params["macro_b3_f"].astype(float).max()
    pool = best_params[best_params["macro_b3_f"].astype(float) >= best_b3 - 0.01].copy()
    pool["uses_svd"] = pool["model"].astype(str).str.contains("SVD")
    row = pool.sort_values(["uses_svd", "macro_b3_f", "macro_purity_ip_f"], ascending=[True, False, False]).iloc[0]
    return f"{row['model']}，阈值 {fmt(row['threshold'], 2)}"


def build_report() -> Path:
    ensure_dirs()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    corpus_summary = read_table("01_corpus_summary.csv")
    truth_summary = read_table("02_truth_summary.csv")
    best_params = read_table("04_best_params.csv")
    final_selection = read_table("04_final_selection.csv")
    local_metrics = read_table("07_report_key_results.csv")
    official = read_table("08_official_eval_summary.csv")
    recovery_log = read_table("09_web_page_recovery_log.csv")

    doc = Document()
    configure_styles(doc)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("人工智能实验三：网络人名聚类消歧")
    set_run_font(run, size=20)
    run.bold = True
    run.font.color.rgb = RGBColor.from_string("0B2545")

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = subtitle.add_run("WePS-1 数据集上的网页人名消歧实验报告")
    set_run_font(run, size=12)
    run.font.color.rgb = RGBColor(89, 89, 89)

    recovery_rows, recovery_note = recovery_summary(corpus_summary, recovery_log)
    total_docs = int(corpus_summary["documents"].astype(int).sum()) if not corpus_summary.empty else 0
    total_pages = int(corpus_summary["page_found"].astype(int).sum()) if not corpus_summary.empty else 0
    ai03_row = official[official["system"].eq("AI03")].head(1) if not official.empty else pd.DataFrame()
    ai03_score = fmt(ai03_row.iloc[0][BCUBED_F]) if not ai03_row.empty and BCUBED_F in ai03_row else "待计算"

    add_table(
        doc,
        ["项目", "内容"],
        [
            ["数据集", "WePS-1 training/test，按会议提供的 description_files 与 truth_files 组织"],
            ["任务目标", "将同一查询人名下的网页聚成真实人物实体簇"],
            ["核心方法", "元数据/URL/恢复正文融合特征 + TF-IDF + 平均链接层次聚类"],
            ["正文覆盖", f"语料共 {total_docs} 篇，其中识别到网页正文 {total_pages} 篇"],
            ["最终系统", selected_model(best_params, final_selection)],
            ["官方 B-Cubed F", ai03_score],
        ],
        [1900, 7460],
    )

    doc.add_heading("一、实验目的与任务理解", level=1)
    add_paragraph(
        doc,
        "本实验围绕网络人名消歧会议数据集 WePS-1 展开。给定一个查询人名及其搜索结果列表，"
        "系统需要判断哪些网页指向同一个真实人物，并输出符合 WePS 格式的聚类结果。"
        "评价时既关注同簇网页是否纯净，也关注同一真实人物的网页是否被完整合并，因此本报告同时使用 Purity、Inverse Purity、B-Cubed 及官方 Java scorer 给出的会议指标。"
    )
    add_paragraph(
        doc,
        "我在实现中把它视为一个“短文本检索结果聚类”问题：当网页正文缺失时，title、snippet 和 URL 域名仍然提供弱证据；"
        "当能够从 Wayback 恢复网页正文后，人物职业、机构、地名和上下文词会显著增加，模型区分同名人物的依据也更充分。"
    )

    doc.add_heading("二、数据准备与网页正文恢复", level=1)
    add_paragraph(doc, recovery_note)
    if not corpus_summary.empty:
        rows = []
        for _, row in corpus_summary.iterrows():
            rows.append(
                [
                    row["split"],
                    int(row["names"]),
                    int(row["documents"]),
                    int(row["page_found"]),
                    int(row["page_missing"]),
                    fmt(row["avg_body_chars"], 1),
                    fmt(row["avg_final_chars"], 1),
                ]
            )
        add_table(
            doc,
            ["划分", "人名数", "文档数", "正文存在", "正文缺失", "平均正文字符", "平均特征字符"],
            rows,
            [1050, 1050, 1150, 1200, 1200, 1700, 2010],
        )
        add_caption(doc, "表 1 语料重建后的正文覆盖与文本长度统计。")
    if recovery_rows:
        add_table(
            doc,
            ["划分", "日志记录", "恢复/已有", "失败", "来源分布"],
            recovery_rows,
            [1100, 1200, 1300, 1100, 4660],
        )
        add_caption(doc, "表 2 Wayback 全量恢复日志摘要。source=existing 表示断点续跑时已经存在本地页面文件。")
    add_image(doc, "fig04_text_length_distribution.png", "图 1 文本长度分布，用于观察正文恢复后特征长度的变化。")

    doc.add_heading("三、方法设计与实现", level=1)
    add_paragraph(
        doc,
        "实验流程分为数据检查、语料构建、统计分析、基线系统、TF-IDF 聚类、官方评价和报告生成。"
        "语料构建阶段将 description 中的 title/snippet 与 URL 域名、路径词、网页正文拼接为 final_text；"
        "其中查询人名本身会在建模前被弱化，避免模型只因为每篇文档都包含同一个名字而产生虚假的相似。"
    )
    add_bullets(
        doc,
        [
            "特征表示：word TF-IDF 使用 1-2 gram，char_wb TF-IDF 使用 3-5 gram，兼顾主题词与拼写/URL 片段。",
            "聚类算法：采用 AgglomerativeClustering，距离为 cosine，linkage 为 average，通过 distance_threshold 控制簇数量。",
            "调参策略：仅在 training truth_files 上选择阈值；最终对 test 输出 XML，再调用官方 scorer 评价，避免用测试集标签调参。",
            "基线对照：保留 one-in-one、all-in-one、combined baseline，用来判断模型是否真正超过简单极端策略。",
        ],
    )
    if not best_params.empty:
        rows = []
        for _, row in best_params.sort_values("macro_b3_f", ascending=False).iterrows():
            rows.append(
                [
                    row["model"],
                    fmt(row["threshold"], 2),
                    fmt(row["macro_b3_f"]),
                    fmt(row["macro_purity_ip_f"]),
                    fmt(row["avg_pred_clusters"], 2),
                ]
            )
        add_table(
            doc,
            ["模型", "最佳阈值", "训练 B-Cubed F", "训练 Purity/IP F", "平均预测簇数"],
            rows,
            [2300, 1200, 1900, 1900, 2060],
        )
        add_caption(doc, "表 3 训练集阈值搜索结果。")
    add_image(doc, "fig05_threshold_tuning_curve.png", "图 2 不同模型在训练集上的阈值调参曲线。")

    doc.add_heading("四、实验结果与分析", level=1)
    if not local_metrics.empty:
        rows = []
        for _, row in local_metrics.sort_values("macro_b3_f", ascending=False).iterrows():
            rows.append(
                [
                    row["system"],
                    fmt(row["macro_b3_precision"]),
                    fmt(row["macro_b3_recall"]),
                    fmt(row["macro_b3_f"]),
                    fmt(row["macro_purity_ip_f"]),
                    fmt(row["avg_pred_clusters"], 2),
                ]
            )
        add_table(
            doc,
            ["系统", "B3-P", "B3-R", "B3-F", "Purity/IP-F", "平均预测簇数"],
            rows,
            [2200, 1150, 1150, 1150, 1700, 2010],
        )
        add_caption(doc, "表 4 本地近似指标下的测试集系统比较。")
    official_rows = top_official_rows(official)
    if official_rows:
        add_table(
            doc,
            ["系统", "BEP", "BER", "B-Cubed F", "P", "IP", "P/IP F"],
            official_rows,
            [2000, 1050, 1050, 1500, 950, 950, 1860],
        )
        add_caption(doc, "表 5 官方 Java scorer 输出的 WePS-1 指标。")
    add_paragraph(
        doc,
        "从指标含义看，one-in-one 往往具有较高精确率但召回不足，all-in-one 则相反；"
        "本文方法通过阈值控制在两者之间寻找平衡。B-Cubed F 更适合观察每篇网页层面的聚类质量，"
        "Purity/IP F 则能直观看到预测簇纯度与真实簇覆盖率的折中。"
    )
    add_paragraph(
        doc,
        "正文恢复并不保证每条 URL 都能得到可用页面：有些快照不存在，有些快照只有跳转页或错误页。"
        "因此报告中把恢复结果作为“上下文增强”而不是“完全复原官方原始网页包”。这种写法更符合实验实际，也避免夸大数据补齐程度。"
    )
    add_image(doc, "fig09_official_model_comparison.png", "图 3 官方指标下的系统比较。")
    add_image(doc, "fig10_official_ai03_per_name.png", "图 4 AI03 在不同查询人名上的官方 B-Cubed F。")

    doc.add_heading("五、实验过程中的问题与改进", level=1)
    add_paragraph(
        doc,
        "实验最棘手的部分不是写聚类代码，而是处理 WePS-1 原始网页包缺失的问题。Dropbox 链接失效后，"
        "如果只用 description 文件中的标题、摘要和 URL，系统仍能跑通，但很多网页之间的差异被压缩得很厉害，"
        "聚类判断容易退化成“看域名”和“看少量关键词”。因此我补充实现了 Wayback 恢复脚本，支持断点续跑、失败记录、已有页面识别和日志汇总。"
    )
    add_paragraph(
        doc,
        "在完整恢复时也遇到了非常真实的工程问题：网络请求会超时，批量并发可能提前停住，重复进程还可能同时写日志。"
        "这促使我把实验流程做成可检查、可恢复的管线，而不是一次性脚本。每一步都会输出 CSV 或 XML，出问题时能从日志定位到具体 split、person_key 和 rank。"
        "这个过程让我更清楚地体会到，实验报告里的一个分数背后其实包含了数据可得性、清洗策略、评价脚本兼容性和工程复现性。"
    )

    doc.add_heading("六、结论", level=1)
    add_paragraph(
        doc,
        "本实验完成了 WePS-1 网络人名消歧的端到端流程：从数据检查、正文恢复、语料构建，到基线比较、TF-IDF 层次聚类、官方指标评价和报告汇总。"
        "最终系统在不使用测试集标签调参的前提下，能够输出符合会议要求的 clustering XML，并通过官方 scorer 得到可复核的评价结果。"
    )
    add_paragraph(
        doc,
        "后续若继续提高效果，可以尝试更精细的正文质量过滤、实体线索抽取、域名/机构特征加权，以及基于训练集的阈值分人名自适应。"
        "但就本次课程实验而言，当前版本已经覆盖了数据补齐、模型实现、基线对照和官方评价四个关键环节。"
    )

    doc.add_section(WD_SECTION.NEW_PAGE)
    doc.add_heading("附录：主要输出文件", level=1)
    add_table(
        doc,
        ["文件", "说明"],
        [
            [str(PROCESSED_DIR / "train_corpus.csv"), "训练集语料与特征文本"],
            [str(PROCESSED_DIR / "test_corpus.csv"), "测试集语料与特征文本"],
            [str(TABLES_DIR / "09_web_page_recovery_log.csv"), "网页正文恢复日志"],
            [str(TABLES_DIR / "08_official_eval_summary.csv"), "官方评价汇总"],
            [str(REPORTS_DIR / "systems" / "AI03"), "最终提交格式的聚类 XML"],
        ],
        [3800, 5560],
    )

    doc.save(REPORT_PATH)
    return REPORT_PATH


def main() -> None:
    path = build_report()
    print(f"Saved report: {path}")


if __name__ == "__main__":
    main()
