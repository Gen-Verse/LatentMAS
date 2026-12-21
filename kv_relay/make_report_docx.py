"""Build the Vietnamese LatentMAS KV-relay report as .docx (with m-sweep chart)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.shared import Pt, Cm, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

OUT = r"D:\Projects\a2i2\KV_RELAY_REPORT_VI_v2.docx"
PNG = r"D:\Projects\a2i2\kv_relay\msweep_chart.png"

# ---- chart -------------------------------------------------------------
ms, cs = [0, 10, 20, 40, 80], [28, 26, 21, 18, 7]
fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=200)
cols = ["#b9b9ae"] * 4 + ["#2a74d5"]
ax.bar([f"m = {m}" for m in ms], cs, color=cols, width=0.5)
for i, c in enumerate(cs):
    ax.text(i, c + 0.5, str(c), ha="center", fontsize=10)
ax.axhline(26, ls="--", color="#888", lw=1)
ax.text(4.4, 26.6, "solo (không relay): 26", ha="right", fontsize=9, color="#555")
ax.set_ylim(0, 31)
ax.set_ylabel("Số câu đúng / 30")
ax.set_title("Số câu GSM8K đúng giảm từ 28 xuống 7 khi tăng m", fontsize=11, loc="left")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(PNG)

# ---- doc helpers -------------------------------------------------------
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


t = d.add_paragraph()
r = t.add_run("Báo cáo LatentMAS: KV relay truyền thông tin gì giữa các agent")
r.bold = True
r.font.size = Pt(20)
r.font.color.rgb = RGBColor(0x1F, 0x2A, 0x44)
para("Cập nhật 2026-12-21.").runs[0].italic = True

# ---- 1 -----------------------------------------------------------------
d.add_heading("1. Câu hỏi trung tâm của nghiên cứu", 1)
para("Chúng ta muốn hiểu LatentMAS thực sự truyền được thông tin gì giữa các agent, và thông tin đó có giúp "
     "agent tiếp theo giải bài tốt hơn không?")
para("Trong LatentMAS, mỗi agent đóng góp hai phần vào KV cache.")
table(["Thành phần", "Nội dung"], [
    ["P — Prompt KV", "Biểu diễn của câu hỏi và hướng dẫn dành cho agent"],
    ["Z — Latent KV", "Biểu diễn được tạo qua các bước suy luận trong không gian latent"],
], [4.5, 12])
para("Tham số m quy định số bước latent của mỗi agent gửi. Khi m = 0, vẫn có thể truyền prompt KV nếu bật tùy chọn "
     "relay tương ứng (--relay_kv_at_m0).")

# ---- 2 -----------------------------------------------------------------
d.add_heading("2. Các thí nghiệm chính giải quyết vấn đề gì?", 1)
d.add_heading("X1 — Latent thought có tương đương với suy luận bằng văn bản không?", 2)
para("So sánh hai cách tạo đầu vào cho bước tiếp theo.")
bullets([
    "Align: sử dụng hidden state theo phương pháp LatentMAS.",
    "Decode + Embed: chuyển hidden state thành token rồi lấy embedding.",
])
callout("Insight:", "Hai phương pháp tạo ra vector khác nhau về hướng (cos ≈ 0,26) và token kế tiếp trùng nhau chỉ 0–38%. "
        "Đo trên Qwen3-0.6B, 8 mẫu mỗi bộ, chỉ ở bước latent đầu; chưa kiểm tra trên model lớn hơn.")

d.add_heading("X2 — KV cache có truyền được thông tin không?", 2)
para("Sử dụng asymmetric benchmark, trong đó Agent 1 biết thông tin ẩn (database hoặc đoạn văn) còn Agent 2 cần "
     "trả lời câu hỏi dựa trên thông tin đó.")
lead("Kết quả Qwen3-4B NF4 trên 48 mẫu (bộ synthetic):", "")
table(["Setting", "Agent 2 nhận", "Đúng"], [
    ["Full Knowledge", "Database", "48/48"],
    ["No Knowledge", "Chỉ câu hỏi", "0/48"],
    ["Text Relay", "Ghi chú từ Agent 1", "47/48"],
    ["Prompt KV", "KV cache, m = 0", "47/48"],
    ["Full KV", "KV cache, m = 40", "46/48"],
    ["Latent-only", "40 latent slots và system prefix", "0/48"],
], [4, 8, 4.5])
lead("Kết quả trên dữ liệu văn bản thật (SQuAD, HotpotQA; 48 câu mỗi bộ):", "")
table(["Setting", "SQuAD EM", "SQuAD khớp mềm", "HotpotQA EM", "HotpotQA khớp mềm"], [
    ["Prompt KV (B0)", "31/48", "42/48", "33/48", "39/48"],
    ["B0 + 2 latent", "30/48", "42/48", "32/48", "39/48"],
    ["B0 + 5 latent", "30/48", "42/48", "32/48", "39/48"],
    ["B0 + 10 latent", "30/48", "42/48", "33/48", "39/48"],
    ["B0 + 20 latent", "31/48", "42/48", "31/48", "39/48"],
    ["Text Relay", "30/48", "40/48", "30/48", "38/48"],
    ["No Knowledge (10 câu đầu)", "0/10", "1/10", "1/10", "2/10"],
    ["Latent-only (10 câu đầu)", "0/10", "1/10", "1/10", "2/10"],
], [5, 2.7, 3, 2.8, 3])
callout("Insight:", "Prompt KV đã đủ để truyền thông tin cần thiết trong các benchmark này. Thêm latent (40 bước ở bộ "
        "synthetic, 2–20 bước ở SQuAD/HotpotQA) chưa cải thiện accuracy: so với B0, mỗi cấu hình có latent sửa đúng 0–1 "
        "câu và làm sai 1–2 câu trong 48. Latent-only ngang No Knowledge. No Knowledge và Latent-only chỉ chạy 10 câu đầu "
        "do quy tắc dừng sớm (cả hai kém hẳn B0, B0 đúng 6/10).")
lead("Tại sao cần asymmetric benchmark? ", "Vì Agent 2 không thể tự biết dữ kiện trong database hoặc đoạn văn. "
     "Nếu trả lời đúng, chúng ta có bằng chứng rằng thông tin từ Agent 1 thực sự hữu ích.")
lead("Tại sao chọn SQuAD và HotpotQA? ", "(lý do của chúng tôi, không phải của paper) SQuAD: đọc hiểu một đoạn Wikipedia "
     "(≤ 220 từ), đáp án là cụm ngắn trong đoạn. HotpotQA: cần ghép hai đoạn văn, kèm hai đoạn gây nhiễu (≤ 450 từ). "
     "Cả hai là văn bản thật, đáp án ngắn dễ chấm, có sẵn offline và chạy được trên GPU 4 GB. Paper dùng benchmark khác "
     "(GSM8K, AIME, GPQA, MedQA, ARC, mã) và không có bộ nào bất đối xứng.")

d.add_heading("P1 — Nhiều bước latent có giúp suy luận tốt hơn không?", 2)
para("Kết quả GSM8K, Qwen3-4B NF4, non-thinking, 30 câu:")
d.add_picture(PNG, width=Cm(15))
d.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
callout("Insight:", "Accuracy giảm khi tăng số bước latent trong thiết lập này. Hiện tượng giảm cùng chiều cũng xuất hiện "
        "trên Qwen3-0.6B BF16 (15/30 → 12/30 ở m = 40), nên lượng tử hóa NF4 không phải điều kiện cần của hiện tượng; "
        "mức giảm nhỏ và n = 30, nên chưa kết luận nf4 có làm nặng thêm hay không.")

# ---- 3 -----------------------------------------------------------------
d.add_heading("3. Giả thuyết và bằng chứng hiện có", 1)
lead("Quy ước. ", "Mọi số liệu chỉ để quan sát log, mẫu 30 câu hoặc 48 item, mỗi điều kiện chạy một lần. "
     "“Chưa xác minh” nghĩa là chưa có thí nghiệm kiểm soát.")
table(["Giả thuyết", "Thí nghiệm kiểm tra", "Điều kiện và n", "Kết luận", "Mức chắc chắn"], [
    ["H0. Agent sau có dùng latent?", "Che latent rồi so đầu ra và độ chính xác", "4B nf4, non-thinking, gsm8k, 30 câu",
     "Có dùng, nhưng làm giảm độ chính xác. Cắt toàn bộ Z_P đổi mạnh đầu ra ở 13/30 câu. Judger đúng 18/30 với m = 40, so với 28/30 khi không có latent",
     "Trung bình. Một model, một cấu hình"],
    ["H1. Chỉ vài slot latent có ảnh hưởng lớn?", "Cắt top-k slot theo attention", "Như trên",
     "Có, với ảnh hưởng gây hại. Ở 13 câu bị ảnh hưởng, cắt 1 slot tạo 57% hiệu ứng, 4 slot tạo 70%. Chưa thấy slot “có ích”",
     "Trung bình. KL đo vị trí quan trọng chứ không đo có lợi hay hại"],
    ["H2. Vị trí quan trọng phụ thuộc role?", "Mặt nạ top-4 của Critic áp lên Judger", "Như trên",
     "Chưa được ủng hộ. Spearman giữa hai role median 0,88. Mặt nạ của Critic cho KL 0,90, gần mặt nạ của Judger (1,17)",
     "Trung bình. Hai role đọc chung một cache nên không ngạc nhiên"],
    ["H3. Phụ thuộc câu hỏi?", "Dùng mặt nạ của câu trước", "Như trên",
     "Được ủng hộ. KL 0,15, gần ngẫu nhiên (0,075)", "Trung bình"],
    ["H4. Latent về sau lặp lại?", "Độ giống nhau của K/V giữa các bước", "4B nf4, 12 câu",
     "Chưa thấy. cos đã trừ trung bình ≈ 0 ở các bước muộn", "Thấp. Chỉ đo K/V"],
    ["H5. Slot gây hại có norm bất thường?", "So ‖K‖, ‖V‖ với attention", "4B nf4, 30 câu",
     "Bị bác ở dạng “norm lớn”. Norm K của slot được chú ý nhiều (27,3) thấp hơn trung bình (27,8). Hướng của vector chưa được kiểm tra",
     "Trung bình"],
    ["H6. Prompt KV làm Judger đổi chế độ reasoning?", "Relay chỉ prompt KV ở chế độ thinking", "0.6B bf16, thinking, 1 seed, 30 câu",
     "Có dấu hiệu rõ, chưa biết nguyên nhân. Judger đóng thinking ngay ở 30/30 câu, đúng 1/30",
     "Thấp. Chưa có thí nghiệm kiểm soát thẻ thinking, mới một seed"],
], [2.8, 3.1, 2.6, 5.0, 3.0])

# ---- 4 -----------------------------------------------------------------
d.add_heading("4. Những điều rút ra được", 1)
d.add_heading("4.1 Kênh truyền thông tin là prompt KV, không phải latent", 2)
para("Qwen3-4B nf4, non-thinking, bất đối xứng, 48 item synthetic:")
table(["Setting", "Đúng"], [
    ["Agent 2 thấy database", "48/48"], ["Không có thông tin", "0/48"], ["Text relay", "47/48"],
    ["Prompt KV (m = 0)", "47/48"], ["KV đầy đủ (m = 40)", "46/48"], ["Chỉ giữ 40 latent và system prefix", "0/48"],
], [9, 4])
para("Prompt KV đã đủ chuyển database. Thêm 40 bước latent không giúp. Latent đứng một mình không chứa thông tin dùng được. "
     "Kết quả cùng chiều trên SQuAD/HotpotQA (mục 2, X2). Đáp án sau chuẩn hoá của các cấu hình có latent trùng B0 ở "
     "41–44/48 câu SQuAD và 45–46/48 câu HotpotQA, nên khác biệt giữa các m chủ yếu là nhiễu.")
para("Lưu ý chấm điểm: EM chấm hụt vì model hay trả lời cả câu hoặc diễn đạt khác gold; khớp mềm là quy tắc chuỗi của "
     "chúng tôi, đếm cả câu dài dòng và bỏ sót khớp đúng nghĩa (“8” với “eight”). Giá trị ngữ nghĩa thật nằm giữa hai số. "
     "Chưa có giám khảo LLM.")

d.add_heading("4.2 Trên gsm8k, thêm latent làm giảm độ chính xác", 2)
para("Qwen3-4B nf4, non-thinking, 30 câu:")
table(["m", "0", "10", "20", "40", "80"], [["Số câu đúng", "28", "26", "21", "18", "7"]], [3.5, 2.5, 2.5, 2.5, 2.5, 2.5])
para("Kiểm định dấu giữa full (m = 40) và m = 0 là 0:10 (p = 0,002), một seed.")
para("Về vai trò của lượng tử hoá: trên Qwen3-0.6B, độ chính xác cũng đi xuống khi m tăng, ở bf16 nhỏ hơn nf4:")
table(["Cấu hình", "m = 0", "m = 40", "m = 80"], [
    ["0.6B bf16", "15/30", "12/30", "9/30"], ["0.6B nf4", "12/30", "7/30", "8/30"],
], [5, 3, 3, 3])
para("Hiện tượng cùng chiều ở cả hai độ chính xác, nên nf4 không phải điều kiện cần. nf4 có làm nặng thêm hay không thì "
     "chưa kết luận được: chênh vài câu, n = 30, và nf4 không đơn điệu (m = 80 cao hơn m = 40).")

d.add_heading("4.3 Chế độ thinking là biến số chưa được kiểm soát", 2)
para("Qwen3-0.6B bf16, thinking, seed 1, gsm8k, 30 câu:")
table(["Điều kiện", "Đúng", "Đúng và có \\boxed"], [
    ["Baseline", "20/30", "19/30"], ["Judger riêng (m = 0)", "20/30", "20/30"],
    ["Chỉ prompt KV", "1/30", "1/30"], ["LatentMAS m = 10", "20/30", "18/30"], ["LatentMAS m = 40", "16/30", "12/30"],
], [6, 3.5, 4.5])
para("Khi chỉ có prompt KV, Judger đóng thinking ngay ở 30/30 câu và độ chính xác rơi từ 20/30 xuống 1/30. Đây là dấu hiệu "
     "của lỗi định dạng, không phải thiếu thông tin, nhưng nguyên nhân chưa xác minh. Khi có 10 bước latent, Judger lại suy "
     "luận bình thường (20/30); ở m = 40 giảm còn 16/30.")
para("Giả thuyết nguyên nhân (chưa xác minh): KV mang theo thẻ thinking đã đóng của agent trước. Cần thí nghiệm đổi thẻ "
     "thinking của sender.")
para("Hệ quả: các số non-thinking của 4B và các số thinking của 0.6B không so sánh trực tiếp được.")

d.add_heading("4.4 Thiết lập của chúng tôi chưa khớp với paper", 2)
para("Paper không nêu chế độ thinking. Repo chính thức có cờ --think, mặc định tắt, thêm <think> vào prompt của Judger. "
     "Paper dùng nhiệt độ 0,6, giới hạn 2.048 token, trung bình 3 lần chạy, model 4B/8B/14B, 8×A100. Chúng tôi dùng model "
     "nhỏ hơn và nf4, greedy hoặc nhiệt độ rất thấp, một lần chạy cho mỗi điều kiện, nên chưa thể kết luận mâu thuẫn "
     "hay tái hiện paper.")
para("Giai đoạn tái hiện chưa xong: TextMAS local lỗi hết bộ nhớ sau 5/30 câu, và các kết quả thinking mới chỉ có một seed.")

d.add_heading("4.5 Về X1 (align và decode + embed)", 2)
para("Trên Qwen3-0.6B, 8 mẫu mỗi bộ: vector align khác khá xa embedding của từ decode (cos ≈ 0,26). Token kế tiếp trùng "
     "với cách decode + embed chỉ 0–38%, nên hai cách cho bước tiếp theo khác nhau trên model này. Qwen3 0.6B/1.7B/4B dùng "
     "embedding gắn, nên align gần như chỉ co lại theo chuẩn. Chưa kiểm tra trên model lớn hơn hoặc không gắn embedding.")

d.add_heading("4.6 Lưu ý khi đọc", 2)
para("Attention và KL cho biết slot nào ảnh hưởng đến đầu ra, không cho biết ảnh hưởng có lợi hay hại. KL trên 40 token "
     "đầu còn dự báo kém thiệt hại về đáp án. Số đáng tin là độ chính xác đầu-cuối.")
para("Với asymmetric benchmark, text relay đạt cùng độ chính xác với 99 token cho Agent 2 (reg_lookup), trong khi KV relay "
     "cần 939–1019 token; trên SQuAD/HotpotQA, KV relay 3–6 giây mỗi câu, text relay 8–12 giây. Nên so nén KV với cả "
     "baseline text relay.")

# ---- 5 -----------------------------------------------------------------
d.add_heading("5. Kết luận hiện tại", 1)
para("KV relay truyền được thông tin, và kênh mang thông tin là prompt KV. Latent chưa cho thấy lợi ích nào ở các thiết lập "
     "đã thử, và làm giảm độ chính xác ở gsm8k khi m lớn. Hiệu quả phụ thuộc nội dung prompt (kể cả thẻ thinking), chế độ "
     "reasoning và số bước latent. Cần làm rõ ba điều này trước khi nén.")
para("Giới hạn: model nhỏ (0.6B, 4B nf4), một lần chạy, n = 48 / 30 / 10, chưa có giám khảo LLM.")

# ---- 6 -----------------------------------------------------------------
d.add_heading("6. Việc tiếp theo", 1)
table(["Thí nghiệm", "Câu hỏi", "Trạng thái"], [
    ["Đổi thẻ thinking của sender (--sender_think_mode)", "Judger đóng thinking sớm có do cấu trúc prompt không?", "Chưa chạy"],
    ["Quét m = 1, 2, 5", "Có m nhỏ nào giúp không?", "Chưa chạy"],
    ["Cắt top-k slot, đo bằng độ chính xác", "Bỏ slot gây hại có đưa về mức m = 0 không?", "Chưa chạy"],
    ["Asymmetric khó hơn (SQuAD, HotpotQA)", "Latent có ích khi dữ kiện phức tạp hơn không?", "Xong n = 48: chưa thấy lợi ích; chưa có giám khảo LLM"],
    ["Chạy lại trên server, nhiều seed, thiết lập gần paper", "Hiện tượng có lặp lại không?", "Chưa chạy (18 job đã chuẩn bị)"],
    ["Nén KV cache", "Giảm dung lượng mà vẫn giữ độ chính xác?", "Chưa bắt đầu"],
], [5.5, 6.5, 4.5])

d.save(OUT)
print("saved", OUT)
