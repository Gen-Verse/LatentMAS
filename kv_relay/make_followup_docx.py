import sys
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
OUT = r"D:\Projects\a2i2\KV_RELAY_REPORT_VI_FOLLOWUP.docx"
d = Document()
sec = d.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2.2)
sec.top_margin = sec.bottom_margin = Cm(2.0)
st = d.styles["Normal"]
st.font.name = "Calibri"
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
st.font.size = Pt(11)
st.paragraph_format.space_after = Pt(6)
for name, size in (("Heading 1", 16), ("Heading 2", 13)):
    h = d.styles[name]
    h.font.name = "Calibri"
    h.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    h.font.size = Pt(size)
    h.font.bold = True
    h.font.color.rgb = RGBColor(0x1F, 0x2A, 0x44)
    h.paragraph_format.space_before = Pt(14)
    h.paragraph_format.space_after = Pt(6)
    h.paragraph_format.keep_with_next = True


def para(text, bold_prefix=None, style=None):
    p = d.add_paragraph(style=style)
    if bold_prefix:
        p.add_run(bold_prefix).bold = True
    p.add_run(text)
    return p


def bullets(items):
    for t in items:
        para(t, style="List Bullet")


def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:color"), "auto")
    sh.set(qn("w:fill"), fill)
    tcPr.append(sh)


def table(header, rows, widths):
    t = d.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.autofit = False
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        r = c.paragraphs[0].add_run(h)
        r.bold = True
        r.font.size = Pt(10)
        shade(c, "E8ECF3")
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(v)
            r.font.size = Pt(10)
    for row in t.rows:
        for i, w in enumerate(widths):
            row.cells[i].width = Cm(w)
            row.cells[i].paragraphs[0].paragraph_format.space_after = Pt(2)
    # repeat header row
    trPr = t.rows[0]._tr.get_or_add_trPr()
    th = OxmlElement("w:tblHeader")
    th.set(qn("w:val"), "true")
    trPr.append(th)
    d.add_paragraph().paragraph_format.space_after = Pt(2)


# ---- title -------------------------------------------------------------
def callout(label, text):
    t = d.add_table(rows=1, cols=1)
    t.style = "Table Grid"
    c = t.rows[0].cells[0]
    shade(c, "EEF3FB")
    c.text = ""
    p = c.paragraphs[0]
    r = p.add_run(label + " ")
    r.bold = True
    r.font.size = Pt(10.5)
    r2 = p.add_run(text)
    r2.font.size = Pt(10.5)
    d.add_paragraph().paragraph_format.space_after = Pt(2)


def lead(prefix, text):
    p = d.add_paragraph()
    p.add_run(prefix).bold = True
    p.add_run(text)
    return p

d.add_heading("Báo cáo bổ sung: kết quả chạy follow-up (21/12/2026)", level=1)
para("Báo cáo này chỉ ghi các kết quả mới chạy thêm. Phần thiết lập, giả thuyết và kết quả trước đó không viết lại; xem báo cáo gốc.")
lead("Liên kết tới báo cáo và dữ liệu cũ: ", "")
bullets([
 "Báo cáo chính: KV_RELAY_EXPERIMENT_REPORT_VI.md (các mục 11.4.x) và KV_RELAY_REPORT_VI_v2.docx.",
 "Dữ liệu cũ: kv_relay/runs/phase2/asym_public_4b_nf4_n48 (SQuAD, HotpotQA n=48), asym_public_4b_nf4_controls_n10 (C và Lps40, n=10), asym_4b (synthetic), paper_like_local (H6, GSM8K 0,6B).",
 "Dữ liệu mới: kv_relay/runs/phase2/followup_20261221 (nt_ext_*, nt_ctrl_*, analysis_*.md); script thống kê: kv_relay/followup_analysis.py.",
 "Phần thinking-mode (SQuAD/HotpotQA) chưa đưa vào báo cáo này theo yêu cầu; job HotpotQA thinking vẫn đang chạy.",
])
callout("Cách đọc.", "Kết quả để quan sát log, không phải thống kê: mẫu n=100 (benchmark thật), n=48 (synthetic), n=30 (H6, 1 seed). Mô hình: Qwen3-4B nf4 (non-thinking) cho các bảng 1-3; Qwen3-0,6B bf16 cho bảng 4. Khớp mềm là so khớp sau chuẩn hoá (bằng nhau, chứa nhau, hoặc F1 token >= 0,8), chưa phải giám khảo LLM; nó có thể tính nhầm câu trả lời dài và bỏ sót câu diễn đạt khác.")

d.add_heading("1. Mở rộng lên 100 câu cho SQuAD và HotpotQA", level=2)
para("Câu 0-47 lấy từ lần chạy cũ (n48), câu 48-99 chạy mới với cùng cấu hình (id 48 câu đầu đã kiểm tra khớp). Các cấu hình C và Lps40 chạy bổ sung để đủ 100 câu. Tất cả 100 câu cho mọi cấu hình, 0 lỗi.")
table(["Cấu hình","SQuAD EM","SQuAD khớp mềm","HotpotQA EM","HotpotQA khớp mềm"],[
 ["C (chỉ câu hỏi)","6","13","17","19"],
 ["Lps40 (chỉ latent, che prompt)","8","15","18","20"],
 ["D (relay text)","68","85","62","77"],
 ["B0 (chỉ KV prompt)","71","91","62","73"],
 ["B2","70","91","61","73"],
 ["B5","70","91","61","73"],
 ["B10","70","91","62","74"],
 ["B20","70","89","60","73"],
],[5.2,2.6,3.0,2.6,3.0])
callout("Insight 1.","Thông tin đi qua KV của prompt. Bỏ database (C) hoặc che prompt chỉ giữ latent (Lps40) thì tụt về mức không có thông tin; B0 đến B20 gần như bằng nhau.")
callout("Insight 2.","EM chênh khớp mềm tới khoảng 20 điểm ở SQuAD (B0: 71 so với 91) vì mô hình trả lời dài hơn đáp án chuẩn. Mọi khác biệt vài câu giữa B0, B2, B5, B10 nhỏ hơn mức chênh do thước đo.")

d.add_heading("2. Các cấu hình có cho cùng đáp án không (so với B0)", level=2)
para("Với mỗi câu, so đáp án của từng cấu hình với đáp án của B0 theo nghĩa mềm.")
table(["Cấu hình","SQuAD: giống B0 / 100","SQuAD: sửa đúng - làm sai","HotpotQA: giống B0 / 100","HotpotQA: sửa đúng - làm sai"],[
 ["C","11","0 - 78","21","2 - 56"],
 ["Lps40","13","0 - 76","22","2 - 55"],
 ["D","87","0 - 6","86","6 - 2"],
 ["B2","97","0 - 0","99","0 - 0"],
 ["B5","97","0 - 0","98","1 - 1"],
 ["B10","94","0 - 0","97","2 - 1"],
 ["B20","91","1 - 3","99","0 - 0"],
],[2.6,3.4,3.4,3.4,3.6])
para("Cả 5 cấu hình B (B0, B2, B5, B10, B20) cho cùng đáp án mềm ở 89/100 câu SQuAD và 95/100 câu HotpotQA. D khác B0 ở 13-14 câu mỗi benchmark: thấp hơn B0 ở SQuAD (khớp mềm 85 so với 91) và cao hơn ở HotpotQA (77 so với 73), chênh vài câu trên 100 nên chưa kết luận hướng.")
callout("Insight 3.","Thêm bước latent (B2 đến B20) hầu như không đổi đáp án so với chỉ truyền KV prompt (B0). Text relay (D) cho độ chính xác tương đương nhưng đáp án khác B0 nhiều hơn mọi cấu hình B.")

d.add_heading("3. Synthetic 48: đáp án giữa các cấu hình có giống nhau không", level=2)
para("Dùng lại dữ liệu asym_4b (3 bộ x 16 câu) và tính thêm khớp mềm và tương đồng đầu ra. Với benchmark này khớp mềm gần như trùng EM (đáp án ngắn). Số trong bảng: câu đúng / 16 theo khớp mềm.")
table(["Bộ","A","C","D","B0","B10","B40","B80","Lps40","E40"],[
 ["eq_linear","16","0","16","16","16","16","15","0","0"],
 ["eq_compose","16","0","16","16","16","16","11","0","0"],
 ["reg_lookup","16","0","16","15","15","15","14","0","2"],
],[2.6,1.2,1.2,1.2,1.2,1.4,1.4,1.4,1.6,1.4])
para("B0, B10, B40 và D cho cùng đáp án trên cả 16 câu eq_linear và eq_compose (chênh duy nhất là 1 câu về định dạng, khớp mềm vẫn như nhau). B80 là cấu hình duy nhất khác thật: eq_compose giảm từ 16 xuống 11. Số câu mọi cấu hình B cùng đáp án: 11/16 (eq_compose, do B80), 15/16 (eq_linear), 15/16 (reg_lookup). E40 (KV của câu khác) gần như bằng 0, nên cache phải đúng câu mới có tác dụng.")
callout("Insight 4.","Mẫu hình giống hai benchmark bất đối xứng: B0 đến B40 không khác nhau, chỉ latent rất dài (m=80) làm hại. Output giữa các cấu hình không khác đáng kể ngoài B80.")

d.add_heading("4. Judger đóng thinking sớm có do cấu trúc prompt không (H6, Qwen3-0,6B)", level=2)
para("Thí nghiệm: GSM8K, 30 câu, seed 1, chế độ thinking, chỉ truyền KV prompt (m=0 giữa các agent). Thay đổi duy nhất là cách sender dựng prompt: mặc định (thêm thẻ think mở ở cuối), bỏ thẻ (omit), hoặc thẻ think đã đóng sẵn (closed). Số liệu từ preds.jsonl của từng lần chạy trong paper_like_local.")
table(["Điều kiện","Đúng / 30","Judger đóng thinking ngay","Có nhãn Original Plan / Feedback"],[
 ["Baseline (Judger chạy riêng)","20","0","0"],
 ["prompt_kv mặc định (cũ)","1","30","30"],
 ["prompt_kv_sender_omit","19","0","29"],
 ["prompt_kv_sender_closed","17","0","0"],
],[5.6,2.6,4.4,4.4])
callout("Insight 5.","Hiện tượng đóng thinking sớm do cách sender dựng prompt (thẻ think mở ở cuối prompt của sender), không do thiếu thông tin: bỏ hoặc đóng thẻ thì 30/30 chuyển thành 0/30 và độ chính xác phục hồi gần mức baseline. Nhãn Plan/Feedback không phải nguyên nhân (closed không có nhãn mà vẫn đúng 17/30). Cấu hình prompt_kv mặc định trong các kết quả cũ có thể thấp giả tạo vì lỗi này.")

d.add_heading("5. Prompt KV mang gì", level=2)
para("Trong B, Agent 1 nhận prompt đọc gồm database và câu hỏi (Reader agent, không được yêu cầu trả lời); Agent 2 chỉ nhận Question và dòng yêu cầu định dạng \\boxed{}, kèm KV của Agent 1. B0 không có bước latent nên không có đáp án do Agent 1 sinh ra; KV chỉ mang biểu diễn của chính prompt đọc, gồm database. Điều này suy ra từ các đối chứng ở bảng 1 và 3 (C, Lps40, E40 đều hỏng), chưa có phép đo trực tiếp như probe hay đo attention lên token chứa đáp án.")

d.add_heading("6. Giới hạn và việc còn lại", level=2)
bullets([
 "Chưa có giám khảo LLM; khớp mềm thiếu chính xác ở các câu SQuAD trả lời dài.",
 "H6 chỉ thử trên 0,6B, 1 seed, n=30; chưa biết với 4B hay mô hình lớn hơn. Hiệu số 17, 19, 20 câu không đủ để xếp hạng ba điều kiện.",
 "Chưa rõ vì sao D và B0 đổi chiều giữa SQuAD và HotpotQA.",
 "Thinking-mode SQuAD/HotpotQA (n=30) đã chạy, không đưa vào báo cáo này.",
 "Kiểm tra trực tiếp nội dung KV: đổi database giữ câu hỏi, hoặc đo attention. Chưa làm.",
])
d.save(OUT)
print("saved", OUT)
