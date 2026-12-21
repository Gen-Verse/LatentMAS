import sys
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
OUT = r"D:\Projects\a2i2\KV_RELAY_BAO_CAO_TONG_HOP_VI.docx"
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


t=d.add_paragraph(); t.alignment=1
r=t.add_run("KV relay trong LatentMAS: truyền thông tin gì giữa các agent?"); r.bold=True; r.font.size=Pt(18)
t=d.add_paragraph(); t.alignment=1
t.add_run("Báo cáo tổng hợp thực nghiệm và đối chiếu với tài liệu (21/12/2026)").italic=True
t=d.add_paragraph(); t.alignment=1
t.add_run("Nguồn: KV_RELAY_REPORT_VI_v2.docx (báo cáo chính) và KV_RELAY_REPORT_VI_FOLLOWUP.docx (follow-up)").font.size=Pt(10)

d.add_heading("Tóm tắt điều hành", level=1)
bullets([
 "Kênh truyền thông tin là KV của prompt. Khi Agent 2 chỉ có câu hỏi, nó trả lời được (Qwen3-4B nf4, n=100: SQuAD khớp mềm 91/100, HotpotQA 73/100) nhờ KV của prompt Agent 1 chứa database; không có KV thì 13/100 và 19/100.",
 "Latent thêm vào không giúp trong các thiết lập đã thử. Từ 0 đến 20 bước latent, đáp án gần như giống hệt nhau (trùng nhau ở 91–99/100 câu). Chỉ giữ latent, bỏ prompt, thì tụt về mức không có thông tin.",
 "Trên GSM8K (bài suy luận, không bất đối xứng), thêm latent làm giảm độ chính xác: 28/30 (m=0) xuống 7/30 (m=80).",
 "Kết quả bất ngờ nhất: ở 0,6B chế độ thinking, Judger đóng thinking ngay ở 30/30 câu khi sender mặc định, độ chính xác 1/30. Bỏ hoặc đóng sẵn thẻ think của sender đưa lỗi về 0/30 và độ chính xác về 17–19/30 (baseline 20/30). Lỗi do cách dựng prompt, không do thiếu thông tin.",
 "Bằng chứng chưa đủ mạnh để bác bỏ paper: model nhỏ, nf4, một seed, n=30 đến 100, chưa có giám khảo LLM.",
])

d.add_heading("1. Bối cảnh và câu hỏi nghiên cứu", level=1)
para("LatentMAS (arXiv 2511.20639) cho các agent LLM trao đổi trực tiếp qua KV cache và các bước suy luận trong không gian latent, thay vì qua văn bản. Paper báo cáo độ chính xác tăng tới 14,6%, dùng ít hơn 70,8–83,7% token và nhanh hơn 4–4,3 lần. Câu hỏi của chúng tôi: KV cache giữa các agent thực sự chứa gì, phần nào giúp agent sau trả lời đúng, và phần latent (các bước m) có đóng góp riêng hay không.")
para("Cache của một agent gồm hai thành phần: P (KV của prompt) và Z (KV của m bước latent). Cache chuyển tới agent sau có dạng [P_planner | Z_planner | P_critic | Z_critic | ...].")

d.add_heading("2. Thiết lập và phương pháp", level=1)
bullets([
 "Mô hình: Qwen3-4B nf4 (non-thinking) cho các thí nghiệm chính; Qwen3-0,6B bf16 cho thí nghiệm thinking. Máy: GTX 1650 4 GB.",
 "Benchmark bất đối xứng (do chúng tôi dựng): Agent 1 thấy database hoặc đoạn văn, Agent 2 chỉ thấy câu hỏi. Nhờ vậy, nếu Agent 2 đúng thì thông tin đã đi qua kênh relay. Bộ dữ liệu: synthetic (48), SQuAD và HotpotQA (100 câu mỗi bộ).",
 "Cấu hình so sánh: A (Agent 2 thấy database), C (chỉ câu hỏi), D (text relay: Agent 1 viết ghi chú), B0 (chỉ KV prompt), B-m (KV prompt + m bước latent), E (KV của câu khác, đối chứng), Lps (chỉ latent, che prompt).",
 "Chấm điểm: EM sau chuẩn hoá và khớp mềm (bằng nhau, chứa nhau hoặc F1 token >= 0,8). Khớp mềm chưa phải giám khảo LLM.",
 "Lưu ý: mọi số liệu chỉ để quan sát log. Cỡ mẫu 30–100, một seed, không có khoảng tin cậy.",
])

d.add_heading("3. Giả thuyết", level=1)
table(["Mã","Giả thuyết","Kết luận hiện tại"],[
 ["H-A","Thông tin database đi qua prompt KV","Được ủng hộ (B0 so với C, E, Lps)"],
 ["H-B","Latent bổ sung thông tin ngoài prompt KV","Chưa thấy ở m=2–40; m=80 làm hại"],
 ["H-C","Nhiều bước latent giúp suy luận (GSM8K)","Bị bác trong thiết lập này (28 xuống 7 câu)"],
 ["H-D","Text relay tương đương KV relay","Độ chính xác gần nhau, đáp án khác nhau nhiều hơn"],
 ["H6","Judger đóng thinking sớm do cấu trúc prompt","Được ủng hộ ở 0,6B (1 seed, n=30)"],
 ["H0–H5","Agent sau có dùng latent, slot nào quan trọng, phụ thuộc role/câu hỏi","Chi tiết ở báo cáo chính mục 3"],
],[1.6,7.0,8.0])

d.add_heading("4. Kết quả thí nghiệm", level=1)
d.add_heading("4.1 Kênh truyền thông tin (synthetic, 48 câu, 4B nf4)", level=2)
table(["Cấu hình","Đúng/48"],[["A: thấy database","48"],["C: không có thông tin","0"],["D: text relay","47"],["B0: chỉ prompt KV","47"],["B40: prompt KV + 40 latent","46"],["Lps40: chỉ latent, che prompt","0"]],[8,3])
d.add_heading("4.2 Dữ liệu thật, 100 câu (4B nf4, non-thinking)", level=2)
table(["Cấu hình","SQuAD EM","SQuAD khớp mềm","HotpotQA EM","HotpotQA khớp mềm"],[
 ["C","6","13","17","19"],["Lps40","8","15","18","20"],["D","68","85","62","77"],["B0","71","91","62","73"],["B2","70","91","61","73"],["B5","70","91","61","73"],["B10","70","91","62","74"],["B20","70","89","60","73"]],[3,2.6,3.2,2.8,3.4])
para("Mức giống đáp án so với B0: B2, B5, B10 trùng 94–99/100; cả 5 cấu hình B cùng đáp án ở 89/100 (SQuAD) và 95/100 (HotpotQA). D khác B0 ở 13–14 câu mỗi bộ. Synthetic: B0, B10, B40, D cho cùng đáp án trên toàn bộ eq_linear và eq_compose, chỉ B80 khác (eq_compose 16 xuống 11).")
d.add_heading("4.3 Suy luận GSM8K khi tăng số bước latent (4B nf4, 30 câu)", level=2)
table(["m","0","10","20","40","80"],[["Số câu đúng","28","26","21","18","7"]],[3,2,2,2,2,2])
d.add_heading("4.4 Judger đóng thinking sớm (0,6B bf16, thinking, GSM8K, 30 câu, 1 seed)", level=2)
table(["Điều kiện","Đúng/30","Đóng thinking ngay"],[["Baseline","20","0"],["Prompt KV mặc định","1","30"],["Sender bỏ thẻ think (omit)","19","0"],["Sender thẻ think đóng sẵn (closed)","17","0"]],[8,3,4])

d.add_heading("5. Các insight chính và lý giải", level=1)
lead("Insight 1. Prompt KV là kênh duy nhất mang thông tin. ","B0 gần bằng A, trong khi C, Lps và E (KV của câu khác) đều gần 0. Lý giải: KV của các token database chứa biểu diễn theo ngữ cảnh của đoạn văn, Agent 2 attend vào chúng như đang đọc đoạn văn đó. B0 không có bước latent và Agent 1 không sinh gì, nên không thể có đáp án sinh ra trước. Đây là suy luận từ các đối chứng, chưa đo trực tiếp (probe hoặc attention).")
lead("Insight 2. Latent không thêm gì khi thông tin nằm sẵn trong prompt. ","Từ B0 đến B20 đáp án gần như giống nhau; khác biệt vài câu nhỏ hơn mức nhiễu của thước đo. Lý giải: không có suy luận nào để Agent 1 nén vào latent, nên các bước chỉ thêm KV không mang thông tin mới.")
lead("Insight 3. Latent dài làm hại. ","GSM8K giảm 28 xuống 7 khi m tăng; synthetic giảm ở m=80. Lý giải còn là giả thuyết: latent không được giải mã nên các slot sai tích luỹ; ở m=80 không thấy slot có norm bất thường (H5). Kiểm tra: cắt slot theo độ chính xác, chưa làm.")
lead("Insight 4. Thước đo có thể lớn hơn khác biệt giữa cấu hình. ","EM chênh khớp mềm tới 20 điểm ở SQuAD vì mô hình trả lời dài. Cần giám khảo LLM trước khi so sánh cấu hình ở mức vài câu.")
lead("Insight 5. Cấu trúc prompt của sender quyết định hành vi của Judger. ","Thẻ think mở ở cuối prompt của sender làm Judger đóng thinking ngay. Chỉ cần bỏ hoặc đóng sẵn thẻ, độ chính xác phục hồi gần baseline. Nhãn Plan/Feedback không phải nguyên nhân. Ý nghĩa: các kết quả relay ở chế độ thinking có thể bị lỗi định dạng che mờ; cấu hình mặc định cũ có thể thấp giả tạo.")
lead("Insight 6. Text relay ngang KV relay về độ chính xác nhưng khác về đáp án và chi phí. ","Text relay cần ít token (khoảng 99 token cho Agent 2 ở reg_lookup so với 939–1019 token KV) nhưng chậm hơn trên SQuAD/HotpotQA (8–12 s so với 3–6 s) vì Agent 1 phải sinh text. Hướng so sánh D và B0 đổi giữa hai benchmark, chưa giải thích được.")

d.add_heading("6. Đối chiếu với các paper", level=1)
para("Nguồn: LatentMAS (arXiv 2511.20639); When Does Latent Communication Pay? A Causal Audit of Relayed KV Caches (arXiv 2608.04893, tôi đọc bản HTML, phụ lục chưa kiểm tra); When Less Latent Leads to Better Relay (arXiv 2604.13349, mới đọc tóm tắt và phần mở đầu).")
table(["Chủ đề","Paper công bố","Kết quả của chúng tôi","Đánh giá"],[
 ["Hiệu quả của KV relay","LatentMAS: tăng độ chính xác tới 14,6% so với baseline. Audit: khi người gửi có thông tin cần thiết (calibrated) KV relay tăng mạnh (LatentMAS +75 điểm)","Bất đối xứng: B0 gần bằng A, rất xa C (SQuAD 91 so với 13 khớp mềm)","Khớp về hướng: relay chuyển được thông tin khi người gửi biết thông tin"],
 ["Relay có ích khi tự nhiên (không ép bất đối xứng)","Audit: 8/9 ô tự nhiên tương đương với đối chứng derangement, tức không phát hiện lợi ích","GSM8K: thêm latent không giúp, còn giảm độ chính xác","Khớp: lợi ích phụ thuộc việc người gửi có thông tin mà người nhận không có"],
 ["Đối chứng derangement","Audit: thay cache bằng cache của câu khác để tách tác dụng nội dung khỏi tác dụng cấu trúc","E (KV của câu khác) gần 0 ở synthetic, tương đương đối chứng này","Khớp: tác dụng nằm ở nội dung của đúng câu, không phải có cache là đủ"],
 ["Số bước latent tối ưu","LatentMAS: tối ưu trong khoảng 40–80 bước (Hình 8)","GSM8K giảm đơn điệu khi m tăng, m=0 tốt nhất","Khác. Nguyên nhân có thể: model nhỏ, nf4, non-thinking, một seed, n=30, khác thiết lập paper (nhiệt độ 0,6, trung bình 3 lần chạy, 2.048 token)"],
 ["Latent mang ngữ nghĩa","LatentMAS: latent biểu diễn ngữ nghĩa (Hình 5), định lý biểu đạt và lossless","Lps40 (chỉ latent) bằng không có thông tin; align và decode+embed lệch hướng (cos 0,26)","Khác về mức độ: latent không mang thông tin dùng được khi tách khỏi prompt. Định lý của paper là cận dưới, không đảm bảo thực tế"],
 ["Ít latent hơn thì tốt hơn","OBF (2604.13349): nén latent giúp relay tốt hơn (từ tóm tắt)","Latent dài hại, B0 đến B20 bằng nhau","Cùng chiều, chưa thể so sâu vì chưa đọc toàn bộ paper"],
 ["Căn chỉnh W_a","LatentMAS: tăng 2,3–5,3%","Qwen3 0,6B/1,7B/4B dùng embedding gắn nên W_a gần ma trận đơn vị","Khác về điều kiện: lợi ích này có thể không áp dụng cho các model có embedding gắn"],
 ["Hiệu quả token và tốc độ","LatentMAS: ít hơn 70,8–83,7% token, nhanh hơn 4–4,3 lần","Text relay ít token hơn ở reg_lookup (99 so với 939–1019 token KV); KV relay nhanh hơn ở SQuAD/HotpotQA","Cần định nghĩa lại 'token': paper đếm token văn bản, không đếm token trong KV"],
 ["Chế độ thinking","Paper không nêu rõ; repo có cờ --think","Thẻ think của sender làm Judger đóng thinking ngay (0,6B)","Điểm mới: chưa thấy tài liệu nào nêu"],
],[2.8,4.6,4.6,4.6])

d.add_heading("7. Điểm đặc biệt của kết quả", level=1)
bullets([
 "Bất đối xứng: các benchmark của paper (GSM8K, AIME, GPQA...) đều tự giải được, nên không tách được vai trò của relay. Benchmark bất đối xứng cho thấy tách riêng: KV prompt mang thông tin, latent thì không.",
 "Tách P và Z: chúng tôi tách KV của prompt khỏi KV của latent (B0, Lps, E). Paper không có ablation này. Đây là phần đóng góp mới nhất.",
 "Phát hiện lỗi cấu trúc thinking: nó làm vô hiệu hoá kênh KV ở 0,6B và có thể ảnh hưởng đến các kết quả chế độ thinking đã báo cáo.",
 "Phân tích đầu ra giữa các cấu hình (không chỉ độ chính xác): các cấu hình B cho cùng đáp án, nên khác biệt vài câu là nhiễu.",
])

d.add_heading("8. Giới hạn", level=1)
bullets([
 "Model nhỏ (0,6B; 4B nf4), một seed, n=30–100, không có khoảng tin cậy, không tái hiện đầy đủ thiết lập paper (8 x A100, 3 lần chạy, model 4B/8B/14B).",
 "Chưa có giám khảo LLM; khớp mềm có sai số cả hai phía.",
 "H6 chỉ thử ở 0,6B; chưa biết ở 4B. Thinking-mode 4B (SQuAD n=30) đã chạy nhưng không đưa vào báo cáo này; HotpotQA vẫn đang chạy.",
 "Kết luận về nội dung KV là suy luận từ đối chứng, chưa đo trực tiếp.",
 "Phần so sánh với paper OBF dựa trên tóm tắt; phụ lục của paper Audit chưa kiểm tra. Số liệu các paper lấy từ bản đã đọc, cần đối chiếu lại trước khi trích dẫn chính thức.",
])

d.add_heading("9. Hướng tiếp theo", level=1)
bullets([
 "Chạy lại với nhiều seed, thiết lập gần paper (nhiệt độ 0,6, 2.048 token) và model 4B bf16 trên server.",
 "Kiểm tra trực tiếp nội dung KV: đổi database giữ câu hỏi, đo attention lên token chứa đáp án.",
 "Cắt slot latent theo độ chính xác để kiểm tra giả thuyết slot gây hại.",
 "Thêm giám khảo LLM cho các đáp án EM sai.",
 "Sau đó mới thử nén KV (giai đoạn 3).",
])
d.save(OUT)
print("saved",OUT)
