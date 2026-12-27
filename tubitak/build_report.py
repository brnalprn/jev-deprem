"""Fill the official 2204-A report template (2026-2027) with the project draft.

Every number is read from results/ so the report never drifts from the experiments.
Placeholders that the student must complete are written as [[...]] and rendered with a yellow highlight.
usage: python tubitak/build_report.py
"""
import json
import re
import sys
from pathlib import Path

import docx
import numpy as np
import pandas as pd
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from docx.text.paragraph import Paragraph

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from common import DESCRIPTIONS_TR, LABELS, _load  # noqa: E402

RES = ROOT / "results"
TEMPLATE = HERE / "kaynak" / "proje_yazma_sablonu_2026-2027.docx"
OUT = HERE / "2204A_proje_raporu_TASLAK.docx"

M = json.loads((RES / "metrics.json").read_text(encoding="utf-8"))
TIM = json.loads((RES / "timing.json").read_text(encoding="utf-8"))
LC = {r["n_labelled"]: r for r in json.loads((RES / "learning_curve.json").read_text(encoding="utf-8"))}
VARIANTS = json.loads((RES / "laya_variant.json").read_text(encoding="utf-8"))
H2H = M["head_to_head"]["scores"]
THINK = M["think_vs_nothink"]["scores"]
DIFF = M["think_vs_nothink"]["think_minus_nothink"]
N_H2H, N_THINK = M["head_to_head"]["n_messages"], M["think_vs_nothink"]["n_messages"]
# Colab step (fine-tuning and distillation)
COLAB = json.loads((RES / "colab_results_colab.json").read_text(encoding="utf-8"))
TEACH = COLAB["teacher"]
PAIR = M["paired_macro_f1"]
ACT_FT = M["laya_ft_act_head"]
FULL = M["full_test_supervised"]
POL = json.loads((RES / "policy.json").read_text(encoding="utf-8"))  # app decision policy on the whole test split
PT, PB = POL["tfidf_lr"], POL["berturk_own"]
LEAK = POL["leakage"]  # near copies between training and test messages
# automatic error with no volunteer hand-off: only messages with no need found go to people (as in the app)
CAP0_T, CAP0_B = ({x["human_share_target"]: x for x in POL[k]["capacity_curve"]}[0.0] for k in ("tfidf_lr", "berturk_own"))
VMR = POL["rules"]["val_missed_rescue"]  # rescue requests the keyword rule misses on the validation split
CW = json.loads((RES / "tfidf_class_weight.json").read_text(encoding="utf-8"))  # check_class_weight.py
_c80 = PT["coverage_80"]
HUMAN_SHARE_OF_ERRORS = ((1 - _c80["share_automatic_on_test"]) * _c80["error_rate_human_queue"]) / PT["overall_error_rate"]
SIM = json.loads((RES / "simulation_summary.json").read_text(encoding="utf-8"))  # disaster-day simulation
SIM_SEL = json.loads((RES / "simulation_select.json").read_text(encoding="utf-8"))
SIM_W = SIM["human_weight"]
_SIM1 = json.loads((RES / "simulation_w1.json").read_text(encoding="utf-8"))  # same runs with weight 1 (robustness)
SIM1 = {f"{st}/{cap}": float(np.mean([_SIM1[f"{st}/{cap}/{k}"]["curve"][-1]["macro_f1"] for k in range(3)]))
        for st in ("random", "uncertain") for cap in (0.1, 0.2, 0.4)}
_NOISE = json.loads((RES / "simulation_noise.json").read_text(encoding="utf-8"))  # volunteers who make mistakes
SIMP = json.loads((RES / "simulation_paired.json").read_text(encoding="utf-8"))["comparisons"]  # paired_test.py
SIMT = json.loads((RES / "simulation_time.json").read_text(encoding="utf-8"))  # stream in the 2023 labelling order
LOC = json.loads((RES / "location_check.json").read_text(encoding="utf-8"))  # place extraction and its AI reading
NEED = json.loads((RES / "need_magnitude.json").read_text(encoding="utf-8"))  # check_need.py: delays the messages write
SIL = json.loads((RES / "silence.json").read_text(encoding="utf-8"))  # check_silence.py: who was heard, who was not
POP11 = sum(p["population"] for p in json.loads((ROOT / "app" / "veri" / "provinces.json").read_text(encoding="utf-8"))
            if p["name"] in {"Kahramanmaraş", "Hatay", "Gaziantep", "Malatya", "Adıyaman", "Osmaniye", "Diyarbakır",
                             "Şanlıurfa", "Adana", "Kilis", "Elazığ"})
SB = {row["il"]: row for row in SIL["balance"]["rows"]}  # province: share of requests, share of collapsed buildings
SPR, SA, STB, SC = SIL["provinces"], SIL["hatay_antakya"], SIL["stability"], SIL["scouting_top20"]
SEXP = json.loads((RES / "silence_experiment.json").read_text(encoding="utf-8"))  # check_silence_experiment.py
W1_DIFF = {cap: [_SIM1[f"uncertain/{cap}/{k}"]["curve"][-1]["macro_f1"] - _SIM1[f"random/{cap}/{k}"]["curve"][-1]["macro_f1"]
                 for k in range(3)] for cap in (0.1, 0.2, 0.4)}
W1_ALL_POSITIVE = all(d > 0 for v in W1_DIFF.values() for d in v)
assert _NOISE["weight"] == SIM_W
NOISE = {st: [_NOISE[f"{st}/0.2/{k}"]["curve"][-1]["macro_f1"] for k in range(3)] for st in ("uncertain", "random")}
assert SIM_W == SIM_SEL["chosen_weight"], "simülasyon, doğrulama kümesinde seçilen ağırlıkla çalıştırılmalı"

TITLE = "Deprem Mesajlarını Sınıflandıran, Gönüllülerden Öğrenen ve Ekiplere Görev Öneren Çevrim Dışı Bir Sistem"
assert len(TITLE.split()) <= 15, "başlık en fazla 15 kelime"


# ----------------------------------------------------------------------------- number formatting (Turkish)
def f(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


def thousands(n):
    return f"{int(round(n)):,}".replace(",", ".")


def sec(key):
    return TIM[key]["seconds_per_msg"]


S_TFIDF, S_BERT, S_OWN = sec("tfidf_lr/test"), sec("deprem_bert_2023/test"), sec("berturk_own/test")
S_LAYA, S_LLM, S_THINK = sec("laya_zeroshot/test_small"), sec("llm_qwen3-8b_nothink/test_small"), sec(
    "llm_qwen3-8b_think/test_small")


def duration(seconds):
    if seconds < 0.001:
        return f"{f(seconds * 1000, 1)} ms"
    if seconds < 1:
        return f"{f(seconds * 1000, 0)} ms"
    if seconds < 120:
        return f"{f(seconds, 1)} sn"
    if seconds < 7200:
        return f"{f(seconds / 60, 1)} dk"
    if seconds < 3 * 86400:
        return f"{f(seconds / 3600, 1)} saat"
    return f"{f(seconds / 86400, 1)} gün"


def r(key, v="raw", block=H2H):
    return block[f"{key}/{v}"]


def sig(d):
    """Is a paired difference (point, low, high) significant, i.e. does its 95% interval exclude 0?"""
    return d[1] > 0 or d[2] < 0


def neg(d):
    """The same paired comparison read the other way round (b - a)."""
    return {"diff": -d["diff"], "ci95": [-d["ci95"][1], -d["ci95"][0]]}


def ci_sim(d):
    """Paired difference with its 95% interval from paired_test.py."""
    sign = lambda v: ("+" if v >= 0 else "−") + f(abs(v), 3)  # noqa: E731
    return f"{sign(d['diff'])}; %95 GA: {sign(d['ci95'][0])}, {sign(d['ci95'][1])}"


def ci(d):
    sign = lambda v: ("+" if v >= 0 else "−") + f(abs(v), 2)  # noqa: E731
    return f"{sign(d[0])}; %95 GA: {sign(d[1])}, {sign(d[2])}"


# ----------------------------------------------------------------------------- docx helpers
def style_run(run, bold=False, italic=False, size=12, highlight=False, mono=False):
    font = "Courier New" if mono else "Times New Roman"
    run.font.name, run.font.size, run.bold, run.italic = font, Pt(size), bold, italic
    run.font.color.rgb = RGBColor(0, 0, 0)
    rpr = run._element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.insert(0, fonts)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        fonts.set(qn(a), font)
    if highlight:
        run.font.highlight_color = WD_COLOR_INDEX.YELLOW


TOKEN = re.compile(r"(\*\*.+?\*\*|\*.+?\*|\[\[.+?\]\])")


def add_text(p, text, size=12, bold=False, mono=False):
    """**bold**, *italic*, [[placeholder]] (yellow)."""
    for part in TOKEN.split(text):
        if not part:
            continue
        if part.startswith("**"):
            style_run(p.add_run(part[2:-2]), bold=True, size=size, mono=mono)
        elif part.startswith("[["):
            style_run(p.add_run(part[2:-2]), bold=bold, size=size, highlight=True, mono=mono)
        elif part.startswith("*"):
            style_run(p.add_run(part[1:-1]), italic=True, bold=bold, size=size, mono=mono)
        else:
            style_run(p.add_run(part), bold=bold, size=size, mono=mono)


ALIGN = {"justify": WD_ALIGN_PARAGRAPH.JUSTIFY, "center": WD_ALIGN_PARAGRAPH.CENTER, "left": WD_ALIGN_PARAGRAPH.LEFT}


def fmt(p, align="justify", after=6, before=0, keep_next=False, indent=None, hanging=None):
    pf = p.paragraph_format
    pf.line_spacing, pf.space_after, pf.space_before = 1.0, Pt(after), Pt(before)
    pf.keep_with_next = keep_next
    if indent is not None:
        pf.left_indent = Cm(indent)
    if hanging is not None:
        pf.left_indent, pf.first_line_indent = Cm(hanging), Cm(-hanging)
    p.alignment = ALIGN[align]


def shade(cell, fill="E7E6E6"):
    tcpr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcpr.append(shd)


class Cursor:
    """Inserts blocks one after another, starting right after a template paragraph.

    Sections are filled in document order, so the table and figure counters are shared by every cursor.
    """
    fig = 0
    tab = 0
    label = ""  # "E" in the supplementary document: Tablo E1, Şekil E1

    @classmethod
    def _next(cls, kind):
        setattr(cls, kind, getattr(cls, kind) + 1)
        return f"{cls.label}{getattr(cls, kind)}" if cls.label else getattr(cls, kind)

    def __init__(self, doc, anchor):
        self.doc, self.el, self.parent = doc, anchor._p, anchor._parent

    def _new_p(self):
        p_el = OxmlElement("w:p")
        self.el.addnext(p_el)
        self.el = p_el
        return Paragraph(p_el, self.parent)

    def p(self, text, **kw):
        p = self._new_p()
        size = kw.pop("size", 12)
        bold = kw.pop("bold", False)
        mono = kw.pop("mono", False)
        fmt(p, **kw)
        add_text(p, text, size=size, bold=bold, mono=mono)
        return p

    def sub(self, text):  # sub-heading inside a template section
        return self.p(f"**{text}**", after=4, before=6, keep_next=True)

    def items(self, lines, indent=0.63, numbered=False):
        for i, line in enumerate(lines, 1):
            self.p(f"{i}. {line}" if numbered else line, indent=indent, after=3)

    def table(self, caption, rows, widths, size=10, left_cols=(0,)):
        num = self._next("tab")
        self.p(f"**Tablo {num}.** {caption}", after=3, before=6, keep_next=True, align="left")
        t = self.doc.add_table(rows=len(rows), cols=len(rows[0]))
        t.style = self.doc.styles["Table Grid"]
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        # Word honours the grid, not the cell widths: fixed layout, explicit grid and table width
        tbl_pr = t._tbl.tblPr
        layout = OxmlElement("w:tblLayout")
        layout.set(qn("w:type"), "fixed")
        tbl_pr.append(layout)
        tbl_w = tbl_pr.find(qn("w:tblW"))
        tbl_w.set(qn("w:type"), "dxa")
        tbl_w.set(qn("w:w"), str(int(sum(widths) * 567)))
        for gc, w in zip(t._tbl.tblGrid.gridCol_lst, widths):
            gc.w = Cm(w)
        for i, row in enumerate(rows):
            tr_pr = t.rows[i]._tr.get_or_add_trPr()
            tr_pr.append(OxmlElement("w:cantSplit"))
            for j, val in enumerate(row):
                cell = t.cell(i, j)
                cell.width = Cm(widths[j])
                p = cell.paragraphs[0]
                fmt(p, align="left" if j in left_cols else "center", after=0,
                    keep_next=i < len(rows) - 1)  # keep the whole table on one page
                add_text(p, str(val), size=size, bold=(i == 0))
                if i == 0:
                    shade(cell)
        self.el.addnext(t._tbl)
        self.el = t._tbl
        self.p("", after=4)
        return num

    def figure(self, path, caption, width=15.5):
        num = self._next("fig")
        p = self._new_p()
        fmt(p, align="center", after=2, before=6, keep_next=True)
        p.add_run().add_picture(str(path), width=Cm(width))
        self.p(f"**Şekil {num}.** {caption}", align="center", after=8, size=11)
        return num


class EkCursor(Cursor):
    """Writes the supplementary document (EK BELGELER), which has its own table and figure numbers."""
    fig = 0
    tab = 0
    label = "E"


def new_supplement():
    d = docx.Document()
    for s in d.sections:
        s.top_margin = s.bottom_margin = s.left_margin = s.right_margin = Cm(2.5)
    d.styles["Normal"].font.name, d.styles["Normal"].font.size = "Times New Roman", Pt(12)
    return d


def inde(x):
    """A percentage with the possessive locative suffix: %99,6'sında, %94,0'ında, %86,9'unda."""
    last = {"0": "ında", "1": "inde", "2": "sinde", "3": "ünde", "4": "ünde", "5": "inde", "6": "sında", "7": "sinde",
            "8": "inde", "9": "unda"}
    return f"%{f(x * 100, 1)}'" + last[f(x * 100, 1)[-1]]


_ONES = {"0": "sıfır", "1": "bir", "2": "iki", "3": "üç", "4": "dört", "5": "beş", "6": "altı", "7": "yedi", "8": "sekiz",
         "9": "dokuz"}
_TENS = {1: "on", 2: "yirmi", 3: "otuz", 4: "kırk", 5: "elli", 6: "altmış", 7: "yetmiş", 8: "seksen", 9: "doksan"}


def sfx(number, kind):
    """Turkish suffix, with its apostrophe, for a number written in digits: by the last word read aloud.
    sfx("5,2", "poss") -> "'si", sfx(30, "loc") -> "'da". kind: poss -(s)I, loc -DA, abl -DAn, gen -(n)In, dat -(y)A, cop -DIr."""
    text = str(number).replace(".", ",")
    if "," in text:
        word = _ONES[text[-1]]
    else:
        n = int(text)
        word = ("sıfır" if n == 0 else _ONES[str(n % 10)] if n % 10 else _TENS[(n % 100) // 10] if n % 100
                else "yüz" if n % 1000 else "bin")
    vowel = next(ch for ch in reversed(word) if ch in "aıoueiöü")
    after_vowel = word[-1] in "aıoueiöü"
    four = {"a": "ı", "ı": "ı", "o": "u", "u": "u", "e": "i", "i": "i", "ö": "ü", "ü": "ü"}[vowel]
    two = "a" if vowel in "aıou" else "e"
    hard = "t" if word[-1] in "çfhkpsşt" else "d"
    return "'" + {"poss": ("s" if after_vowel else "") + four, "loc": hard + two, "abl": hard + two + "n",
                  "gen": ("n" if after_vowel else "") + four + "n", "dat": ("y" if after_vowel else "") + two,
                  "cop": hard + four + "r"}[kind]


def pc(x, d=0):
    """A share as a percentage number: pc(0.6865) -> "69", pc(0.0126, 1) -> "1,3"."""
    return f(x * 100, d)


def de(n):
    """Turkish locative suffix after a number: 3'te, 6'da, 8'de."""
    last = {0: "da", 1: "de", 2: "de", 3: "te", 4: "te", 5: "te", 6: "da", 7: "de", 8: "de", 9: "da"}
    return "'" + ("da" if n % 100 == 10 else last[n % 10])


def delete(p):
    p._p.getparent().remove(p._p)


def keep_label_only(p, label, value):
    """Template lines like 'Kullanılan araçlar: <red hint>': keep the runs that spell the label, replace the rest."""
    runs, acc, keep = p.runs, "", 0
    for i, run in enumerate(runs):
        acc += run.text
        keep = i + 1
        if label in acc:
            break
    for run in runs[keep:]:
        run._element.getparent().remove(run._element)
    add_text(p, " " + value)


# ----------------------------------------------------------------------------- content
doc = docx.Document(str(TEMPLATE))
for s in doc.sections:  # the template footer already numbers the pages
    s.top_margin = s.bottom_margin = s.left_margin = s.right_margin = Cm(2.5)

P = list(doc.paragraphs)  # template paragraphs, indices from the 2026-2027 template
old_table = doc.tables[0]
for i in (6, 21, 26, 29, 32, 35, 38, 41, 44, 47, 50):  # section headings stay with their first line
    P[i].paragraph_format.keep_with_next = True

# başlık bilgileri
add_text(P[0], " Yazılım")
add_text(P[1], " Yapay Zekâ")
add_text(P[2], " " + TITLE)

# Yapay zekâ araçları kullanım beyanı (şablonun 6–20. paragrafları). Öğrencinin 27.12.2026'da verdiği cevaplara göre; yapılanla aynı kalmalı.
assert P[6].text.startswith("Yapay Zeka Araçları") and not P[20].text.strip()
c = Cursor(doc, P[6])
c.p("**Kullanılan araçlar:** Claude (Claude Code; Haiku 5.5 ve Opus 5.6 dahil), Eylül–Aralık 2026.", after=2)
c.p("**Kullanım amacı:** Kod yazımı, deneylerin kurulması ve çözümlenmesi, literatür taraması, tablo, şekil ve rapor "
    "metninin hazırlanması.", after=2)
c.p("**Kullanım kapsamı:** Bütün bölümler; kodun, tabloların ve metin taslağının büyük bölümü ÜYZ ile üretilmiştir. "
    "Maliyet oranları, etiket tanımları ve anahtar kelime listeleri ÜYZ önerisidir; hata analizi, konum ve gecikme "
    "denetimlerindeki örnek mesajları da ÜYZ okumuştur.", after=2)
c.p("**İnsan müdahalesi:** Proje fikri (sessizlik radarı dahil), deneylerin ve model eğitiminin çalıştırılması, "
    "uygulamanın denenmesi ve kaynakların kontrolü öğrenciye aittir. Özet, Amaç, Giriş, Yöntem ve Bulgular bölümlerinin "
    "bazı yerlerini öğrenci kendi cümleleriyle yazmıştır.", after=6)
for i in (4, 5, *range(7, 21)):
    delete(P[i])

# ---- Özet
lc = {n: float(np.mean(LC[n]["macro_f1_h2h"])) for n in LC}
C80 = PT["coverage_80"]
U20, R20, F20, C20 = (SIM[f"{k}/0.2"] for k in ("uncertain", "random", "fixed", "cold"))
ozet = (
    "6 Şubat 2023 depremlerinden sonra yardım mesajları gönüllüler tarafından büyük ölçüde elle okunmuştur. Bu "
    "projede AFAD gibi kurumların koordinasyon merkezlerine ve gönüllü ekiplere yardımcı olacak, sıradan bir "
    "bilgisayarda internet olmadan çalışan bir sistem geliştirilmiştir. Sistemin merkezindeki model mesajlardaki 10 "
    "ihtiyaç türünü ve alakasız mesajları belirler; sistem kurtarma taleplerini kaçırmamaya öncelik verir, emin "
    "olmadığı mesajları gönüllü kapasitesine göre insana devreder, gönüllülerin düzeltmelerinden öğrenir ve "
    "talepleri uygun ekiplere önerir. Özgün parçası sessizlik radarıdır: mesaj gelmeyen mahalle ve köyleri bulup "
    "keşif görevi önerir. Açık bir veri "
    f"setinin aynı {N_H2H} test mesajında, yalnızca eğitim kümesiyle eğitilen BERTurk modeli "
    f"{f(r('berturk_own')['macro_f1'], 2)} makro-F1 değerine mesaj başına {f(S_OWN * 1000, 0)} milisaniyede ulaşmış, "
    f"sekiz milyar parametreli dil modeli ise {f(r('llm_qwen3-8b_nothink')['macro_f1'], 2)} değerinde kalmış ve mesaj "
    f"başına {f(S_LLM, 0)} saniye harcamıştır. Bütün test kümesinde (2.028 mesaj) maliyete dayalı eşikler "
    f"kaçırılan kurtarma talebini {PT['threshold_0.5']['missed_rescue_messages']}'ten "
    f"{PT['cost_based']['missed_rescue_messages']}'a, insana devretme otomatik kararlardaki hatalı mesaj "
    f"oranını %{f(CAP0_T['auto_error_rate'] * 100, 0)}'den %{f(C80['error_rate_automatic'] * 100, 0)}'ye indirmiştir. "
    "Etiketli veri olmadan başlayan afet günü simülasyonunda, gönüllüler her turda mesajların %20'sini kontrol "
    "ettiğinde, modelin emin olmadığı mesajların düzeltilmesi makro-F1 değerini "
    f"{f(U20['macro_f1_start'], 2)}'den {f(U20['macro_f1_end'], 2)}'ye çıkarmış, rastgele düzeltme "
    f"{f(R20['macro_f1_end'], 2)}'da kalmıştır. Başlangıç etiketi bir takas yaratmıştır: kurallar makro-F1'i, dil "
    "modeli kurtarma taleplerinin korunmasını artırmış, ikisinin birleşimi ikisini dengelemiştir. Mesajlar hasarı eşit "
    f"yansıtmamaktadır: Malatya'nın payı yıkık yapılarda %{pc(SB['Malatya']['agirlik_payi'])} iken taleplerde "
    f"%{pc(SB['Malatya']['talep_payi'])}{sfx(pc(SB['Malatya']['talep_payi']), 'cop')}; Antakya'nın payı Hatay "
    f"nüfusunda %{pc(SIL['hatay_antakya']['share_of_hatay_population'])} iken taleplerde "
    f"%{pc(SIL['hatay_antakya']['share_of_hatay_requests'])}"
    f"{sfx(pc(SIL['hatay_antakya']['share_of_hatay_requests']), 'cop')}. Radarın sessiz dediği yerlerin "
    f"%{pc(SIL['stability']['listed_still_silent'])}{sfx(pc(SIL['stability']['listed_still_silent']), 'poss')} "
    "mesajların diğer yarısında da sessiz kalmıştır (nüfusla orantılı olsaydı "
    f"%{pc(SIL['stability']['listed_if_proportional'])}). Sonuçlar, gönüllülerle öğrenen, internetsiz bir triyajın "
    "simülasyonda çalıştığını gösterir; sistem gerçek ekiplerle denenmemiştir."
)
n_words = len(re.sub(r"\[\[.+?\]\]", "", ozet).split())
assert 150 <= n_words <= 250, f"özet {n_words} kelime"
c = Cursor(doc, P[21])
delete(P[22])
c.p(ozet)

# anahtar kelimeler
keep_label_only(P[24], "Kelimeler:", "afet yönetimi, triyaj, metin sınıflandırma, aktif öğrenme, bilgi damıtma")

# ---- Amaç
c = Cursor(doc, P[26])
delete(P[27])
c.p("6 Şubat 2023 Kahramanmaraş merkezli depremler 11 ili etkilemiştir; bu illerde yaşayan yaklaşık "
    f"{f(POP11 / 1e6, 1)} milyon kişiden (Özdemir, 2025) 50.096 kişi yaşamını yitirmiş, 107.204 kişi yaralanmış, 26.032 "
    "yıkık yapıda arama-kurtarma çalışması yapılmıştır (Anadolu Ajansı, 2023). Yardım talepleri telefon hatlarının "
    "yanı sıra sosyal medya üzerinden de iletilmiştir: 6–7 Şubat'ta 559 bin kullanıcı depremle ilgili 52 milyon "
    "paylaşım yapmış, bunların 21,4 milyonu \"yardım\", 18,4 milyonu \"enkaz altı\" kategorisinde sayılmıştır "
    "(Habertürk, 2023). Süre kritiktir: ezilme sendromlu 962 hastada enkazda kalma süresinin ortancası hafif–orta "
    "grupta 10, ağır–kritik grupta 18 saattir ve süre uzadıkça ağırlık artmaktadır (Turgutalp vd., 2026). Buna rağmen "
    "ekipler geç ulaşmıştır: Hatay'da görev alan itfaiyecilere göre yıkımın boyutu bilinmediği için ilk günlerde "
    "yeterli personel gitmemiş, etki analizi tam yapılamamıştır (Kozyel ve Köymen, 2025). Mesajlar gönüllüler "
    "tarafından büyük ölçüde elle okunmuştur: bu projede kullanılan veri setindeki mesajların her biri de üç gönüllü "
    "tarafından ayrı ayrı okunup etiketlenmiştir (deprem-ml, 2023a). Bölgedeki 8.900 baz istasyonunun 1.400'den "
    "fazlası depremde çalışamaz hâle gelmiş, 11 Şubat'ta bile %10'u hizmet dışıdır (m-TOD, 2023). Bu yüzden mesajları "
    "işleyecek bir sistemin beş özelliği taşıması gerekir: doğru olmalı; sıradan bir bilgisayarda, bağlantı "
    "kesildiğinde de çalışmalı ve hızlı olmalı; kurtarma taleplerini kaçırmamaya öncelik vermeli; emin olmadığı "
    "mesajları bir insana devretmeli ve gönüllülerin düzeltmelerinden öğrenmelidir.")
c.p("Bu tür metin görevleri için bugün en çok konuşulan araç büyük dil modelleridir. Bu modeller göreve özel eğitim "
    "almadan mesajları sınıflandırabilir, ancak cevaplarını kelime kelime ürettikleri için yavaştır ve güçlü donanım ya "
    "da bulut hizmeti gerektirir. Göreve özel eğitilmiş küçük modeller ise hızlıdır ve sıradan bir bilgisayarda "
    "çalışır, ancak etiketli veri ister. Benzer bir depremde geçmiş afetin verisi kullanılabilir; yeni türde bir "
    "afette ya da yeni bir ihtiyaç listesinde ise etiketli veri yoktur. Gönüllüler mesajları "
    "okurken aslında etiket üretmektedir, fakat bu emek modele geri dönmemektedir. Metin üretmeden tek adımda olasılık "
    "veren tipli karar modelleri gibi yeni model sınıfları da hız ve güvenilir olasılık vaat etmektedir (TypeSafe AI, "
    "2026). Afet anında hangi yaklaşımın kullanılması gerektiği Türkçe veri üzerinde bağımsız olarak ölçülmemiştir.")
c.p("Projenin amacı, AFAD gibi kurumların koordinasyon merkezlerine ve gönüllü ekiplere yardımcı olacak, sıradan bir "
    "bilgisayarda internet olmadan çalışan bir sistem geliştirmektir. Sistemin merkezinde mesajları sınıflandıran model "
    "vardır: kurtarma taleplerini kaçırmamaya öncelik verir, emin olmadığı mesajları gönüllü kapasitesine göre insana "
    "devreder ve gönüllülerin düzeltmelerinden öğrenir; ihtiyacı belli talepler uygun ekiplere önerilir. Sistemin hangi "
    "modelle ve hangi karar kurallarıyla kurulması gerektiği ölçümle belirlenmiştir. Proje şu araştırma sorularına (AS) cevap "
    "aramaktadır:")
c.items([
    "**AS1.** Göreve özel eğitilmiş küçük modeller, büyük dil modeli ve tipli karar modelleri arasında doğruluk, hız ve "
    "olasılık güvenilirliği açısından afet anına en uygun olanı hangisidir?",
    "**AS2.** Karar eşiklerini hata maliyetlerine göre seçmek ve emin olunmayan mesajları insana devretmek, kaçırılan "
    "kurtarma taleplerini ve otomatik kararlardaki hatayı ne kadar azaltır?",
    "**AS3.** Etiketli veri olmadan, dil modelinin ya da anahtar kelime kurallarının etiketleriyle başlatılan sistem, "
    "gönüllülerin düzelttiği mesajlarla güncellendiğinde ne kadar iyileşir ve hangi mesajların düzeltilmesi daha "
    "yararlıdır?",
    "**AS4.** Mesajlar hasarı ve nüfusu ne kadar orantılı yansıtır; mesaj gelmeyen yerler bir sistem tarafından "
    "bulunup ekiplerin keşfine önerilebilir mi?",
])
c.p("Bu sorulara karşılık gelen hipotezler şunlardır:", before=4)
c.items([
    "**H1.** Göreve özel eğitilmiş küçük bir model, büyük dil modelinden daha yüksek makro-F1 değerine en az 100 kat "
    "daha kısa sürede ulaşır.",
    "**H2.** Maliyete dayalı eşikler, 0,5 eşiğine göre kaçırılan kurtarma talebi sayısını en az yarıya indirir; "
    "belirsiz mesajların insana devredilmesi otomatik kararlardaki hata oranını düşürür.",
    "**H3.** Modelin emin olmadığı mesajların düzeltmeleriyle güncellenen model, aynı sayıda rastgele mesajın "
    "düzeltmeleriyle güncellenen modelden daha yüksek makro-F1 değerine ulaşır (aktif öğrenme; Settles, 2009).",
    "**H4.** (Veriler incelendikten sonra eklenmiştir.) Mesajlar bir ilçe içinde bile nüfusla orantılı gelmez: nüfusa "
    "göre en az 3 mesaj beklenen bir yer, mesajların rastgele yarısında sessizse diğer yarıda da çoğunlukla (%50'den "
    "fazla) sessizdir; orantılı gelselerdi bu oran %5'in altında olurdu.",
])
c.p("Projenin ölçülebilir hedefleri şunlardır: sistemleri aynı test mesajlarında makro-F1 (%95 güven aralığıyla, GA), "
    "kalibrasyon hatası ve mesaj başına süreyle karşılaştırmak; kurtarma taleplerindeki duyarlılığı, kaçırılan talep "
    "sayısını ve devredilen payın otomatik kararlardaki hataya etkisini ölçmek; öğrenme döngüsünü bir afet günü "
    "simülasyonuyla sınamak; mesajların hasar ve nüfusla ilişkisini ve mesaj gelmeyen yerlerin kararlılığını ölçmek ve "
    "bütün bunları çevrim dışı çalışan bir uygulamada bir araya getirmek. Projenin Ar-Ge katkısı, insana devretmeyi ve "
    "öğrenmeyi tek bir kuyrukta birleştirmesidir: model emin olmadığı mesajları gönüllüye bırakır, gönüllünün "
    "düzelttiği bu mesajlar da modelin öğrenmesi için en yararlı olması beklenen eğitim verisi olur; bu döngü, kurtarma "
    "önceliği ve gönüllü kapasitesine göre ayarlanan insan payıyla internetsiz çalışan bir uygulamada bir araya "
    "getirilmiştir. Etiketli veri olmadan başlama durumu bulutta üretilen 3.000 dil modeli etiketiyle, dizüstünde "
    "üretilebilecek 300 etiketle ve anahtar kelime kurallarıyla ayrıca sınanmıştır. Özgün ikinci parça sessizlik "
    "radarıdır: yardım isteyenler yalnız telefonu ve sinyali olanlardır; radar, nüfusa göre beklenen mesajı gelmeyen "
    "mahalle ve köyleri bulup ekiplerin keşfine önerir.",
    before=4)

# ---- Giriş
c = Cursor(doc, P[29])
delete(P[30])
c.p("Arama-kurtarmanın ne kadar zaman ve ekip istediği tek bir binada bile görülmektedir: 21 Aralık 2026'da Konya'nın "
    "Karatay ilçesinde güçlendirme çalışması yapılan altı katlı bir bina çökmüş, enkazdaki son kişiye yaklaşık 18 saat "
    "sonra ulaşılmış, üç kişi yaşamını yitirmiştir (Takvim, 2026). Büyük bir depremde ise binlerce enkazda aynı anda "
    "çalışmak gerekir; ekiplerin önce nereye gideceğine karar vermek için yardım mesajları hızlı okunmalıdır.")
c.p("Afetlerde sosyal medya mesajlarının otomatik işlenmesi kriz bilişimi olarak adlandırılan bir araştırma alanıdır. "
    "Imran vd. (2015) bu alandaki çalışmaları derlemiş; mesajların filtrelenmesi, insani yardım kategorilerine göre "
    "sınıflandırılması ve özetlenmesi gibi temel görevleri tanımlamıştır. Alam vd. (2021) 19 afete ait yaklaşık 77.000 "
    "İngilizce mesajı insani yardım kategorilerine göre etiketleyen HumAID veri setini yayımlamış ve derin öğrenme "
    "modelleriyle karşılaştırmalı sonuçlar vermiştir. 6 Şubat 2023 depremlerinden sonra Türkiye'de gönüllü yazılımcılar "
    "mesajlardaki ihtiyaçları ve adresleri çıkaran modeller geliştirmiş, anonimleştirilmiş veri setlerini ve eğitilmiş "
    "modelleri açık olarak paylaşmıştır (deprem-ml, 2023a, 2023b). Bu proje söz konusu açık veriyi kullanmaktadır.")
c.p("2023 depremlerinden sonra bu mesajlar üzerine başka çalışmalar da yapılmıştır. Işık vd. (2023) deprem tweet'lerini "
    "hem insanlarla hem de ticari bir büyük dil modeliyle etiketleyerek DepremKit veri setini oluşturmuştur. Toraman vd. "
    "(2023) yardım çağrısı içeren tweet'leri ayıran, mesajlardaki adres ve kişi adlarını çıkarıp harita üzerinde gösteren "
    "etkileşimli bir araç geliştirmiştir. Utku ve Can (2024) yaklaşık "
    "500 tweet'i enkaz altındakilerin ve temel ihtiyaç isteyenlerin mesajları olarak ikiye ayıran klasik makine "
    "öğrenmesi yöntemlerini karşılaştırmıştır. Üniversite öğrencilerinin geliştirdiği DASAP projesi mesajları büyük dil "
    "modelleriyle sınıflandırmakta, konumlarını ayırmakta ve benzer mesajları gruplamaktadır (NNC Haber, 2024). Dil "
    "modellerinin kriz mesajlarını eğitimsiz ya da az örnekle sınıflandırma başarısı da ölçülmüştür (McDaniel vd., 2024; "
    "Sánchez vd., 2025).")
c.p("Metin sınıflandırmada klasik yaklaşım, kelime ve karakter parçalarının ağırlıklandırılmış sıklıklarına (TF-IDF) "
    "dayanan doğrusal modellerdir (Salton ve Buckley, 1988). Transformer tabanlı kodlayıcı modeller, metnin bağlamını "
    "öğrenerek bu başarıyı artırmıştır (Devlin vd., 2019). Türkçe için eğitilmiş BERTurk modelleri (Schweter, 2020) "
    "Türkçe görevlerde yaygın olarak kullanılmaktadır.")
c.p("Büyük dil modelleri cevap vermeden önce düşünme metni yazdığında çok adımlı problemlerde daha başarılı olmakta "
    "(Wei vd., 2022), ancak her adım ek süre gerektirmektedir. Bu raporda Kahneman'ın (2011) ayrımına benzetilerek "
    "metin üreterek karar veren modellere Sistem 2, tek adımda olasılık verenlere (tipli karar modelleri dahil; TypeSafe "
    "AI, 2026) Sistem 1 denmektedir. Bir modelin %80 emin olduğu kararların yaklaşık %80'i doğru çıkıyorsa model "
    "kalibredir; modern derin ağlar aşırı özgüvenlidir (Guo vd., 2017) ve sıcaklık ya da Platt (1999) ölçeklemesiyle "
    "düzeltilir. Kalibre olasılıklar, modelin emin olmadığı örneklerde kararı insana bırakmasını sağlar (Geifman ve "
    "El-Yaniv, 2017); afet gibi yüksek riskli durumlarda bu özellik kritik önemdedir.")
c.p("Büyük bir modelin bilgisini küçük bir modele aktarmaya bilgi damıtma denir (Hinton vd., 2015). Dil modelleri metin "
    "etiketlemede kitle kaynaklı etiketleyicilerle yarışabilmiş (Gilardi vd., 2023), etiketleriyle eğitilen "
    "sınıflandırıcılar insan etiketleriyle eğitilenlere yakın başarı göstermiştir (Pangakis ve Wolken, 2024). "
    "Etiketlenecek örnekleri modelin seçmesine aktif öğrenme denir; model en emin olmadığı örneklerin etiketlenmesini "
    "ister (Settles, 2009). AIDR platformu gönüllü etiketleriyle sınıflandırıcıları sürekli yeniden eğitmiş (Imran vd., "
    "2014), Hanny vd. (2024) sel ve yangın mesajlarında belirsizlik örneklemesinin anahtar kelime filtresinden daha iyi "
    "olduğunu göstermiştir. Bu projede aynı fikir afet koşullarına uyarlanmıştır: modelin emin olmadığı için insana "
    "devrettiği mesajlar, gönüllü onları düzelttiğinde modelin eğitim verisi olur. Hataların bedeli eşit olmadığında "
    "karar eşiği 0,5 olmamalıdır: olasılıklar kalibre ise bir etiketi \"var\" saymanın en ucuz olduğu eşik, yanlış "
    "alarm maliyetinin toplam maliyete oranıdır (Elkan, 2001); enkaz altındaki birini kaçırmak yanlış alarmdan çok "
    "daha ağır olduğundan kurtarma için eşik düşük tutulmalıdır.")
c.p("Ek Belge 1'de (E19) özetlendiği gibi, taranan çalışmalarda kurtarma önceliğini, gönüllü kapasitesine göre insana devretmeyi ve devredilen mesajlardan "
    "öğrenmeyi tek bir karar döngüsünde birleştiren, internet olmadan sıradan bir bilgisayarda çalışan bir Türkçe afet "
    "mesajı triyaj sistemine rastlanmamıştır. Böyle bir sistemi kurmak için küçük modellerin, büyük dil modellerinin ve "
    "tipli karar modellerinin bağımsız bir karşılaştırması da yapılmamıştır. Bu proje bu boşluğu doldurmayı "
    "amaçlamaktadır.")

# ---- Yöntem
c_sub = Cursor(doc, P[32])
delete(P[33])
c = c_sub
c.sub("Yazılım geliştirme süreci ve gereksinimler")
c.p("Sistem artırımlı (incremental) yazılım geliştirme modeliyle, her biri ölçümle sınanan üç döngüde geliştirilmiştir: "
    "(1) model seçimi için aday modellerin aynı test mesajlarında karşılaştırılması, (2) karar politikasının (maliyete "
    "dayalı eşikler ve insana devretme) tasarlanıp ölçülmesi, (3) arayüzün, gönüllü kapasitesi ayarının ve kullanıcı "
    "düzeltmeleriyle modeli güncelleyen döngünün eklenmesi ve bu döngünün afet günü simülasyonuyla sınanması. "
    "Gereksinimler 2023 depremlerindeki gönüllü çalışmalarından ve afet koşullarından "
    "türetilmiştir:")
c.items([
    "**G1. Çevrim dışı:** Mesajlar bir kez bilgisayara aktarıldıktan sonra (sosyal medya, SMS ya da çağrı merkezi "
    "kayıtlarından, toplu olarak) işlenmeleri için internet ve bulut hizmeti gerekmemeli; bağlantı kesildiğinde sistem "
    "sıradan bir dizüstü bilgisayarda çalışmaya devam etmeli.",
    "**G2. Hız:** Bir mesaj 100 milisaniyeden kısa sürede işlenmeli; on binlerce mesaj dakikalar içinde bitmeli.",
    "**G3. Kurtarma önceliği:** Enkaz altındaki birini bildiren mesajlar en az kaçırılacak biçimde işaretlenmeli ve "
    "listenin başına alınmalı.",
    "**G4. İnsana devretme:** Model emin olmadığı mesajları otomatik işlememeli, bir gönüllüye göstermeli.",
    "**G5. Gizlilik:** Telefon numarası gibi kişisel veriler gizlenmeli, mesajlar bilgisayardan çıkmamalı.",
    "**G6. Öğrenme:** Gönüllülerin düzelttiği etiketler kaydedilmeli ve model bunlarla güncellenebilmeli.",
    "**G7. Ekip yönlendirme:** İhtiyacı belli talepler uygun ve yakın bir ekibe önerilmeli, öneri insan onayıyla "
    "gönderilmeli ve görevin durumu izlenebilmeli.",
    "**G8. Sessiz yerleri bulma:** Mesaj gelmeyen yerler listelenmeli ve ekiplerin keşfine önerilebilmeli.",
])

c.sub("Geliştirilen sistem")
c.p("Sistem Python ile yazılmış yerel bir sunucu ve tarayıcıda açılan bir arayüzden oluşur (Şekil 1). Gelen mesajlar "
    "önce temizlenir ve kişisel verileri gizlenir. Ardından seçilen model her mesaj için 11 ihtiyacın olasılığını "
    "hesaplar. Karar politikası bu olasılıkları dört adımda karara çevirir:")
c.items([
    "**Maliyete dayalı eşik:** Her ihtiyaç için bir kaçırma/yanlış alarm maliyet oranı r belirlenmiş ve eşik "
    "1 / (1 + r) olarak hesaplanmıştır (Elkan, 2001). Kurtarma için r = 9 (eşik 0,10), sağlık için r = 4 (0,20), "
    "arama ekipmanı için r = 3 (0,25), diğer ihtiyaçlar için r = 2 (0,33) seçilmiştir. \"Alakasız\" etiketinde pahalı "
    "hata, gerçek bir talebi alakasız saymaktır; bu yüzden eşiği 0,80'dir.",
    "**Güven ve insana devretme:** Bir mesajın güveni, 11 karar içinden eşiğine en yakın olanın olasılığının eşiğe uzaklığıdır. Güveni "
    "belirli bir düzeyin altında kalan ya da hiçbir ihtiyaç bulunmayan mesajlar \"insan kontrolü\" kuyruğuna gider.",
    "**Gönüllü kapasitesi:** Kullanıcı gönüllü sayısını, bir gönüllünün saatte kontrol edebildiği mesaj sayısını ve "
    "saatte gelen mesaj sayısını girer. İnsana giden pay, gönüllülerin toplam kapasitesinin gelen mesaj sayısına "
    "oranıdır (örneğin 5 gönüllü × 60 mesaj / 1.500 mesaj = %20). Güven düzeyi, doğrulama kümesinde bu payı verecek "
    "biçimde seçilir. Böylece maliyet oranı gibi soyut bir ayar yerine sahada bilinen sayılar kullanılır.",
    "**Öncelik ve kopyalar:** Otomatik işlenen mesajlar kurtarma, sağlık, arama ekipmanı, su, yemek sırasıyla "
    "listelenir ve en acil ihtiyacın rengiyle gösterilir (kurtarma kırmızı, sağlık turuncu, ekipman sarı). Aynı talebin paylaşım kopyaları (karakter parçalarına dayalı benzerliği 0,90 ve üzeri olan mesajlar) "
    "tek kartta birleştirilir.",
])
c.p("İnsan kontrolündeki mesajlarda gönüllü doğru etiketleri işaretleyip onaylar; düzeltme bir dosyaya kaydedilir ve "
    "\"modeli güncelle\" düğmesiyle hızlı model bu düzeltmeler eklenerek yaklaşık 30 saniyede yeniden eğitilir. Arayüzde "
    "hızlı model (TF-IDF) ile daha doğru model (BERTurk) arasında seçim yapılabilir; sonuçlar CSV olarak indirilebilir. "
    "Ekip yönlendirmesi için her mesajda il, ilçe, mahalle ve adres ipucu (sokak, apartman), Türkiye'nin 81 il, 973 "
    "ilçe ve yaklaşık 50 bin mahalle ve köyünü içeren açık bir listeyle (Özdemir, 2025) ve kalıplarla çıkarılır; açık "
    "kurtarma talepleri ilçeye göre sayılır ve her talebin durumu (bekliyor, ekip "
    "yönlendirildi, tamamlandı) işaretlenebilir. Ekranda gösterilen ve kaydedilen metinlerde parantezli yazılmış telefon "
    "numaraları da ikinci bir kalıpla gizlenir. Uygulama istenirse dizüstünün kendi Wi-Fi ağında internet olmadan da "
    "açılır; bu ağa bağlanan telefonlar yalnız bir talep formuna ve ekip sayfasına erişebilir. Ekip atama bölümünde "
    "uygulama her talep için gereken beceriye sahip, boşta olan en yakın ekibi (aynı mahalle, aynı posta bölgesi, aynı "
    "ilçe, aynı il sırasıyla) önerir; öneri "
    "koordinatör onaylamadan ekibe gitmez, saha ekibi görevini telefonda görüp durum bildirir (Ek Belge 1, E13).")
c.p("**Sessizlik radarı.** Yardım isteyenler yalnızca telefonu, sinyali ve vakti olanlardır; bir talep kuyruğu kimin "
    "seslendiğini gösterir, kimin seslenemediğini göstermez. Radar bunu tersine çevirir. Her talebin il, ilçe ve "
    "mahallesi sayılır; bir ilçeden gelen mesaj sayısı o ilçenin mahalle ve köylerine nüfuslarıyla orantılı "
    "dağıtılır ve beklenen mesaj sayısı en az 3 olduğu hâlde hiç mesaj gelmeyen yerler \"sessiz\" diye listelenir; "
    "ilçeler için aynı hesap nüfusa göre yapılır (gözlenen talep beklenenin dörtte birinden azsa \"az duyulan\"). "
    "Koordinatör sessiz bir yeri keşif görevi yapabilir: görev, \"keşif\" becerisi olan en yakın boş ekibe önerilir, "
    "gerçek taleplerden sonra gelir ve ekip yerinde durumu görüp bildirir. Radar yalnız bilgi olmayan yerleri "
    "gösterir; sessizlik hasarsızlık demek değildir.")
c.figure(ROOT / "results" / "fig_uygulama.png", "Geliştirilen uygulamanın arayüzü (uydurma örnek mesajlar; görüntü kırpılmıştır). "
         "Arayüz Mesajlar, Sıralama, Kontrol ve Ekipler sekmelerinden oluşur. Solda Sıralama sekmesi: en acil "
         "ihtiyacın rengindeki nokta ve kenarla sıralanan otomatik kararlar, mahalle, ilçe ve il, ekip durumu; sağda "
         "telefonda insan kontrolü sekmesi",
         width=13.5)
c.p("Uygulamanın model seçimi ve karar politikası aşağıdaki deneylerle belirlenmiş ve sınanmıştır. Her sistem aynı "
    "test mesajlarında, aynı ölçütlerle ve aynı bilgisayarda değerlendirilmiştir.")

c.sub("Veri seti")
tr = pd.read_parquet(ROOT / "data" / "train.parquet")
te = pd.read_parquet(ROOT / "data" / "test.parquet")
count = lambda df, l: int(sum(l in set(ls) for ls in df["label"]))  # noqa: E731
_tr_texts, _te_texts = _load("train")[0], set(_load("test")[0])  # load_splits drops training texts also in test
N_OVERLAP = int(sum(t in _te_texts for t in _tr_texts))
N_OVERLAP_TEXTS = len({t for t in _tr_texts if t in _te_texts})
names = {"Enkaz Kaldirma": "Enkaz kaldırma (kurtarma)", "Barınma": "Barınma", "Alakasiz": "Alakasız",
         "Yemek": "Yemek", "Isinma": "Isınma", "Giysi": "Giysi", "Arama Ekipmani": "Arama ekipmanı",
         "Saglik": "Sağlık", "Su": "Su", "Elektrik Kaynagi": "Elektrik kaynağı", "Lojistik": "Lojistik",
         "Tuvalet": "Tuvalet", "Cenaze": "Cenaze"}
c.p(f"Çalışmada 2023 depremlerinden sonra gönüllü bir ekip tarafından paylaşılan, anonimleştirilmiş ve insanlar "
    f"tarafından etiketlenmiş iki veri seti kullanılmıştır (deprem-ml, 2023a): {thousands(len(tr))} mesajlık eğitim ve "
    f"{thousands(len(te))} mesajlık test kümesi. Her mesaj bir ya da birden fazla ihtiyaç etiketi taşır (çok etiketli "
    f"sınıflandırma). On üç etiketten, test kümesinde çok az örneği olan Tuvalet ({count(te, 'Tuvalet')}) ve Cenaze "
    f"({count(te, 'Cenaze')}) çıkarılmış, kalan 11 etiket kullanılmıştır; etiketler dengesizdir: kurtarma talebi testte "
    f"{thousands(count(te, 'Enkaz Kaldirma'))} mesajda bulunurken elektrik ve lojistik {count(te, 'Elektrik Kaynagi')} ve "
    f"{count(te, 'Lojistik')} mesajdadır (Ek Belge 1, E14). Eğitim kümesinden, test kümesinde de bulunan {N_OVERLAP} "
    f"mesaj ({N_OVERLAP_TEXTS} farklı metin) çıkarılmış, kalan mesajların %15'i (1.210 mesaj) doğrulama kümesi "
    f"olmuştur. Dil modeli yavaş olduğundan test kümesinden sabit tohumla rastgele 300 mesaj seçilmiş, bütün sistemler "
    f"bunların ilk {N_H2H}'sinde karşılaştırılmış, düşünme deneyi ilk {N_THINK}'ında yapılmıştır.")
cells = []
for l in list(names):
    mark = " (çıkarıldı)" if l in ("Tuvalet", "Cenaze") else ""
    cells.append([names[l] + mark, thousands(count(tr, l)), thousands(count(te, l))])
half = (len(cells) + 1) // 2  # two labels per row keeps the table short
rows = [["Etiket", "Eğitim", "Test", "Etiket", "Eğitim", "Test"]]
rows += [cells[i] + (cells[i + half] if i + half < len(cells) else ["", "", ""]) for i in range(half)]
LABEL_ROWS = rows  # shown in the supplement (E14)

c.sub("Veri temizleme ve gizlilik")
c.p("Veri setinde kişi adları maskelenmiş olsa da telefon numaraları, bağlantılar ve kullanıcı adları metinlerde "
    "kalmıştır. Kişisel verilerin korunması için bunlar düzenli ifadelerle \"<tel>\", \"<url>\" ve \"@kullanici\" "
    "biçiminde büyük ölçüde maskelenmiştir (kalan diziler Bulgular bölümünde ölçülmüştür). Raporda gerçek mesajlara yer verilmemiş, örnekler uydurma metinlerle gösterilmiştir. "
    "Örneğin \"Binamız yıkıldı, enkaz altından iki kişinin sesi geliyor, iş makinesi ve battaniye lazım\" gibi bir mesaj "
    "Enkaz kaldırma, Arama ekipmanı ve Giysi etiketlerini taşır.")

c.sub("Karşılaştırılan sistemler")
c.p("Sistemlerin türü, parametre sayısı ve göreve özel eğitimi Ek Belge 1'de özetlenmiştir (E18).")
c.p("**TF-IDF + lojistik regresyon.** Mesajlar 2–5 karakterlik ve 1–2 kelimelik parçaların TF-IDF ağırlıklarıyla "
    "101.778 boyutlu vektörlere çevrilmiş, her etiket için ayrı bir lojistik regresyon eğitilmiştir; düzenleme "
    "katsayısı doğrulama kümesinde {1, 4, 16} arasından seçilmiştir (C = 16).")
c.p("**Anahtar kelime kuralı.** Eğitim gerektirmeyen en basit yöntem: her ihtiyaç için yazım çeşitleri dahil 28–49 kök "
    "(örneğin \"enkaz\", \"ses geliyor\", \"çadır\"), veri setine bakılmadan, etiket tanımlarından ve alan bilgisinden iki "
    "ayrı Üretken Yapay Zekâ (ÜYZ) oturumunda önerilip birleştirilmiş ve veride ayarlanmamıştır. Kökü geçen bütün ihtiyaçlar verilir, "
    "hiçbiri geçmezse mesaj alakasız sayılır; evet/hayır kararı verdiği için güven skoru ve insana devretme "
    "uygulanamaz.")
c.p("**BERTurk (bu projede eğitildi).** 128.000 kelimelik sözlüğe sahip, 12 katmanlı önceden eğitilmiş BERTurk modeli "
    "(Schweter, 2020) yalnızca eğitim kümesindeki 6.857 mesajla, her ihtiyaç için ayrı bir çıkışla eğitilmiştir (3 tur, "
    "öğrenme hızı 5·10⁻⁵, grup büyüklüğü 32, en fazla 128 token, grafik işlemcisi yok, kelime tablosu dondurulmuş). En "
    "iyi tur ve etiket eşikleri doğrulama kümesinde seçilmiş, test mesajları eğitimde hiç kullanılmamıştır. Eğitim "
    f"yaklaşık {f(TIM['berturk_own/test'].get('train_minutes', 75), 0)} dakika sürmüştür.")
c.p("**deprem-ml BERT (2023).** Depremden sonra gönüllülerin aynı temel modelle eğittiği model (deprem-ml, 2023b) "
    "değiştirilmeden kullanılmıştır. Model kartındaki değerlendirme tablosunun örnek sayıları bu projedeki test "
    "kümesiyle birebir aynıdır; yani test kümesi modelin değerlendirilmesinde (olasılıkla seçiminde de) kullanılmıştır, "
    "sonuçları iyimser kabul edilmelidir.")
c.p("**Tipli karar modeli.** Laya-multilingual; çok dilli bir kodlayıcı ve karar katmanından oluşan, 322 milyon "
    "parametreli açık kaynaklı bir model (Convai Innovations, 2026). Her etiket için \"Bu deprem mesajı ... olduğunu "
    "söylüyor mu?\" biçiminde evet/hayır sorusu tanımlanmış (Ek Belge 1, E7) ve model her mesaj için 11 soruya olasılık "
    "vermiştir; soru biçimi yalnızca doğrulama kümesindeki 100 mesajda seçilmiştir (E9).")
c.p("**Büyük dil modeli.** Açık kaynaklı, 8 milyar parametreli Qwen3-8B (Qwen Team, 2025), 4 bitlik sıkıştırılmış "
    "hâliyle yerel olarak çalıştırılmıştır. Tipli modelle aynı etiket tanımlarını içeren yönerge, her etiket için 0–1 "
    "olasılık içeren bir JSON yazmasını istemiştir (Ek Belge 1, E8); sıcaklık 0'dır. Üç biçim denenmiştir: doğrudan "
    "cevap (düşünmeden), cevaptan önce düşünme metni (düşünerek) ve Türkçe yönerge ile eğitim kümesinden sabit "
    "tohumla, test mesajlarına bakılmadan seçilen 12 örnek (örnekli yönerge).")
c.p("**Donanım ve yazılım.** Ölçümler grafik işlemcisi olmayan bir dizüstü bilgisayarda (14 çekirdekli işlemci, "
    "15,4 GB bellek) yapılmıştır. Python 3.14, PyTorch 2.11, Transformers 5.16, scikit-learn 1.8 (Pedregosa vd., 2011) "
    "ve dil modeli için Ollama 0.34 kullanılmış; ince ayar ve damıtma ücretsiz bir bulut not defterinde T4 grafik "
    "işlemcisiyle yapılmıştır.")

c.sub("Ölçütler ve istatistik")
c.items([
    "**Makro-F1:** Her etiket için F1 (kesinlik ve duyarlılığın harmonik ortalaması) etiketler arasında ortalanmıştır; "
    "seyrek etiketler de eşit ağırlık taşısın diye ana ölçüttür, mikro-F1 de raporlanmıştır. Aksi belirtilmedikçe "
    "olasılığı 0,5 ve üzeri etiketler \"var\" kabul edilmiş, karar politikası ve simülasyonda maliyete dayalı eşikler "
    "kullanılmıştır.",
    "**Makro-AUROC:** Eşikten bağımsız sıralama başarısı için etiket başına ROC eğrisi altındaki alanın ortalaması.",
    "**Beklenen kalibrasyon hatası (ECE) ve Brier skoru:** Kararlar olasılıklarına göre 15 aralığa ayrılmış, her "
    "aralıkta ortalama olasılık ile gerçekleşme oranı arasındaki fark karar payıyla ağırlıklandırılarak toplanmıştır; "
    "Brier skoru olasılık ile gerçek değer farkının karelerinin ortalamasıdır. İkisinde de düşük değer iyidir.",
    "**Süre:** Mesajlar tek tek işlenerek mesaj başına ortalama süre ölçülmüştür.",
    "**Karar politikası:** Kurtarma etiketinin duyarlılığı, kesinliği ve kaçırılan kurtarma talebi sayısı; seçilen "
    "otomatik payda otomatik kararlardaki ve insan kuyruğundaki hatalı mesaj oranı (bütün test kümesinde, 2.028 mesaj). "
    "Kurtarma için r değeri 1, 2, 4, 9, 19 ve 49 alınmış, insana giden pay %0 ile %60 arasında değiştirilmiştir.",
    "**İş yükü:** Mesajlar geliş sırasıyla (200 rastgele sıralamanın ortalaması) ya da kurtarma olasılığına göre "
    "okunduğunda kurtarma taleplerinin %50, %90 ve %99'una ulaşmak için okunması gereken mesaj sayısı; ayrıca eğitim "
    "mesajlarından benzerliği 0,90 ve üzeri kopyası bulunanların oranı.",
    "**Hata analizi:** BERTurk ve TF-IDF hataları etiket bazında sayılmış (fazladan etiket, eksik etiket, ikisi birden) "
    "ve en sık karışan etiket çiftlerinden rastgele seçilen mesajlar bir ÜYZ oturumunda okunmuştur.",
    "**İhtiyacın büyüklüğü:** 10.140 mesaj (benzer kopyalar birleştirilince 9.265 talep) kurallarla taranmış; bekleme "
    "süresi (\"4 gündür\", \"91 saattir\"), ekibin durumu (\"ekip yok\", \"çalışmayı bırakmışlar\", \"ekip yetersiz\") "
    "ve yaşam belirtisi sayılmıştır. Her ipucundan rastgele seçilen 40 talep (toplam 200) bir ÜYZ oturumunda "
    "okunmuştur. İpuçları mesajı yazanın beyanıdır.",
    "**Sessizlik radarı:** İllerin talep payı Çevre Bakanlığı hasar tespitindeki yıkık yapı payıyla (Ağın Gözükızıl ve "
    "Tezcan, 2024), Hatay'ın ilçelerinin talep payı nüfus payıyla karşılaştırılmıştır. Sessizliğin yerin özelliği "
    "mi örneklemin rastlantısı mı olduğunu sınamak için mesajlar 30 kez rastgele iki yarıya bölünmüş; bir yarıda "
    "radarın listelediği yerlerin diğer yarıda da sessiz kalma oranı, mesajlar nüfusla orantılı gelseydi beklenecek "
    "orana (Poisson dağılımı) karşılaştırılmıştır.",
    "**İstatistik:** Makro-F1 ve ECE için 1.000 tekrarlı önyükleme (bootstrap) ile %95 güven aralığı hesaplanmıştır "
    "(Efron ve Tibshirani, 1993). Sistem karşılaştırmaları aynı mesajlar üzerinde 2.000 tekrarlı eşleştirilmiş "
    "önyükleme ile sınanmıştır.",
])

c.sub("Afet günü simülasyonu")
c.p("Uygulamadaki düzeltme ve güncelleme döngüsünün afet anında işe yarayıp yaramadığını ölçmek için, etiketli verinin "
    "henüz bulunmadığı bir afet günü canlandırılmıştır. Eğitim kümesinden ayrılan 3.000 mesaj, etiketli verinin henüz "
    "olmadığı ilk mesajları temsil eder; bu mesajlar dil modeliyle ya da anahtar kelime kurallarıyla etiketlenerek "
    f"başlangıç verisi olmuştur. Kalan {thousands(SIM['uncertain/0.2']['stream_messages'])} eğitim mesajı rastgele bir "
    "sırayla 250'lik turlar hâlinde sisteme gelmiştir. Her turda o anki model gelen mesajları sınıflandırmış, "
    "gönüllüler turdaki mesajların yalnızca bir kısmını (%10, %20 ya da %40) kontrol edebilmiştir; kontrol edilen "
    "mesajların etiketi olarak veri setindeki insan etiketi kullanılmış, bu etiketler eğitim verisine eklenmiş ve model "
    "bir sonraki turdan önce yeniden eğitilmiştir. Ana karşılaştırma üç stratejiyledir: güncelleme yok, rastgele "
    "düzeltme ve belirsizleri düzeltme (uygulamadaki döngü; başlangıç verisi 3.000 dil modeli etiketi). Belirsizleri "
    "düzeltme döngüsü ayrıca beş başlangıç verisiyle denenmiştir: 300 dil modeli etiketi (3.000 etiket bulutta "
    f"üretilmiştir; dizüstünde ölçülen hızla {duration(S_LLM * 3000)}, 300 etiket {duration(S_LLM * 300)} sürerdi), "
    "anahtar kelime kuralı etiketleri, dil modeli ve kural etiketlerinin ortalaması (ortalama ile en büyük değer "
    "arasındaki seçim doğrulama kümesinde yapılmıştır), 300 dil modeli etiketi ile kalan 2.700 mesajda kural etiketleri "
    "(dizüstü) ve başlangıç etiketi olmayan, ilk turda boş model (etiketsiz başlangıç; ana koşularda gönüllü "
    "etiketleri ağırlık 1 ile eğitilmiş, diğer stratejilerle aynı ağırlıkla (30) ayrı bir duyarlılık koşusu "
    "yapılmıştır).")
c.p("Her turdan sonra model test kümesinde maliyete dayalı eşiklerle ölçülmüştür. Uygulamadaki gibi, hiçbir ihtiyacın "
    "eşiğini geçmediği mesajlar otomatik işlenmez; gönüllülerin o turda kontrol edemediği bu mesajlar kuyrukta bekler. "
    "Akış boyunca otomatik kararlardaki hatalar, otomatik kararlarda kaçan kurtarma talepleri ve kuyrukta bekleyen "
    "kurtarma talepleri ayrı ayrı sayılmış, gönüllünün kontrol ettiği mesajların doğru işlendiği kabul edilmiştir. Her "
    "strateji üç farklı akış sırasıyla tekrarlanmıştır; ayrıca akış, mesajların 2023'te gönüllülerce etiketlendiği gerçek "
    "sırayla da çalıştırılmıştır (belirsizleri düzelt, rastgele düzelt, güncelleme yok): bu sırada kurtarma "
    f"taleplerinin payı ilk turda %{f(SIMT['uncertain/0.2']['round_rescue_share'][0] * 100, 0)} iken son turlarda "
    f"%{f(min(SIMT['uncertain/0.2']['round_rescue_share'][-4:]) * 100, 0)}–"
    f"%{f(max(SIMT['uncertain/0.2']['round_rescue_share'][-4:]) * 100, 0)} düzeyine inmektedir, yani etiket dağılımı "
    "akış boyunca değişmektedir (bu sıra mesajların paylaşılma sırası değildir). Bütün mesajlar aynı depremden "
    "geldiği için başka bir afete aktarım sınanmamıştır. Bir gönüllü etiketinin bir dil modeli etiketine göre ağırlığı "
    "(1, 3, 10, 30 ya da 100) test kümesine bakılmadan, doğrulama kümesinde seçilmiştir "
    f"(seçilen ağırlık: {SIM_W}). Simülasyonda TF-IDF modeli kullanılmıştır; BERTurk'ün işlemcide yeniden eğitimi "
    "(yaklaşık 85 dakika) turlar arasına sığmamaktadır.")
c.p("**Simülasyon istatistiği:** Ana ölçüt son turdan sonraki makro-F1 farkıdır; öğrenme hızı için 1–16. turların "
    "ortalama makro-F1 değeri (öğrenme eğrisi altındaki alan) de karşılaştırılmıştır. Stratejiler aynı test "
    "mesajlarında 2.000 tekrarlı eşleştirilmiş önyüklemeyle karşılaştırılmış, her örnekte akış sıralarının ortalama farkı "
    "alınmıştır; önyükleme yalnız test mesajlarından gelen belirsizliği ölçtüğünden akış sırasından gelen değişkenlik, "
    "her sıra bir gözlem sayılarak tek yönlü eşleştirilmiş t testiyle sınanmıştır (değişkenliğin büyük olduğu %10 "
    "kapasitede 10 akış sırasıyla). H3'ün altı önyükleme testi Holm yöntemiyle düzeltilmiş, t testi p değerleri "
    "düzeltilmemiştir.")

c.sub("Etik")
c.p("Kullanılan veri kamuya açıktır ve kişi adları anonimleştirilmiştir; telefon numaraları, bağlantılar ve kullanıcı "
    "adları ayrıca maskelenmiştir. Model girdisinde mesajların küçük bir kısmında telefon benzeri dizi kalmıştır; "
    "uygulama ekranda ve kayıtta ikinci bir kalıp kullanır. Raporda gerçek mesaj gösterilmemiştir. Çalışmada insan "
    "katılımcı bulunmamaktadır. Araştırma ve yayın etiği kurallarına uyulmuş, "
    "yararlanılan bütün kaynaklar ve açık modeller belirtilmiştir.")

# ---- İş-zaman çizelgesi
c = Cursor(doc, P[35])
delete(P[36])
old_table._tbl.getparent().remove(old_table._tbl)
nxt = Cursor.tab + 1
c.p(f"Projenin Eylül 2026 – Ocak 2027 dönemindeki iş-zaman çizelgesi Tablo {nxt}{de(nxt)} verilmiştir.")
c.table("Proje iş-zaman çizelgesi", [
    ["İşin adı", "Eylül", "Ekim", "Kasım", "Aralık", "Ocak"],
    ["Literatür taraması", "X", "X", "", "", ""],
    ["Veri setinin hazırlanması ve temizlenmesi", "X", "", "", "", ""],
    ["Pilot deneyler (işlemci üzerinde)", "X", "", "", "", ""],
    ["Triyaj uygulamasının geliştirilmesi ve testi", "X", "X", "X", "", ""],
    ["İnce ayar ve damıtma deneyleri (grafik işlemcisi)", "", "X", "", "", ""],
    ["Afet günü simülasyonu ve kapasite analizi", "X", "X", "", "", ""],
    ["Ek deneyler ve tekrarlar", "", "X", "X", "", ""],
    ["Verilerin analizi ve görselleştirme", "X", "X", "X", "", ""],
    ["Proje raporunun yazımı", "", "", "X", "X", ""],
    ["Başvuru", "", "", "", "", "X"],
], [8.0, 1.6, 1.6, 1.6, 1.6, 1.6], size=9)

# ---- Bulgular
c = Cursor(doc, P[38])
delete(P[39])
c.sub("İhtiyacın büyüklüğü ve gecikmeler")
NW, NT, NL = NEED["waited"], NEED["team_share"], NEED["life_signs"]
NS = NEED["day_stamps"]
c.p(f"İhtiyaç büyüktür, mesajlar ise bu büyüklüğün küçük bir örneğidir: veri setinin {thousands(NEED['messages'])} "
    f"mesajı (benzer kopyalar birleştirilince {thousands(NEED['requests'])} talep, "
    f"{thousands(NEED['rescue_requests'])}{sfx(NEED['rescue_requests'], 'poss')} kurtarma talebi) 6–7 Şubat'taki 52 "
    f"milyon paylaşımın on binde ikisinden azdır ve etiketler depremden "
    f"{f(NEED['labelled_after_quake_days']['min'], 1)}–{f(NEED['labelled_after_quake_days']['max'], 1)} gün sonra "
    "verilmiştir. Mesajlardaki gecikme ipuçları kurallarla sayılmıştır (Ek Belge 1, E15). Kurtarma taleplerinin "
    f"%{pc(NW['share'], 1)}{sfx(pc(NW['share'], 1), 'poss')} ({NW['n']} talep) ne kadar beklediğini yazmaktadır: ortanca "
    f"{f(NW['median_hours'], 0)} saat (çeyrekler arası {f(NW['q1_hours'], 0)}–{f(NW['q3_hours'], 0)}), "
    f"%{pc(NW['share_72h_or_more'])}{sfx(pc(NW['share_72h_or_more']), 'poss')} 72 saatin üzerindedir. "
    "Hastaneye ulaşan ezilme sendromlu hastalarda enkazda kalma süresinin ortancası 10–18 "
    "saattir (Turgutalp vd., 2026); yardım isteyen mesajlar ise henüz kurtarılmamış kişileri anlatır. Talepler ekibin "
    f"durumunu da yazar: %{pc(NT['gelmedi'], 1)}{sfx(pc(NT['gelmedi'], 1), 'poss')} ekip ya da yardımın gelmediğini, "
    f"%{pc(NT['yarida'], 1)}{sfx(pc(NT['yarida'], 1), 'poss')} ekibin gelip çalışmayı yarıda bıraktığını, "
    f"%{pc(NT['yetersiz'], 1)}{sfx(pc(NT['yetersiz'], 1), 'poss')} ekip ya da makinenin yetersiz olduğunu belirtir; "
    f"%{pc(NL['share'])}{sfx(pc(NL['share']), 'poss')} yaşam belirtisi (ses, ısı, nefes, telefon) bildirir. Bunlar "
    "yazanın beyanıdır; kuralların okunan 200 örnekteki hatası "
    f"{sum(NEED['check']['wrong'].values())} yanlış, {sum(NEED['check']['borderline'].values())} tartışmalı okumadır. "
    "Gecikmeyi yazan talepler azdır; bu yüzden uygulama bekleme süresini ve ekip durumunu karta not olarak ekler, "
    "sıralamayı değiştirmez.")

c.sub("Doğruluk ve hız")
t_main = Cursor.tab + 1
ob, ol = PAIR["own_berturk_vs_2023_bert"], PAIR["own_berturk_vs_llm"]
c.p(f"Tablo {t_main} ve Ek Belge 1'deki E20 grafiğinde görüldüğü gibi göreve özel eğitilmiş küçük modeller en doğru "
    f"sistemlerdir; anahtar kelime kuralı dışında en hızlıları da bunlardır. Bu projede yalnızca eğitim kümesiyle eğitilen BERTurk modeli {f(r('berturk_own')['macro_f1'])} "
    f"makro-F1 değerine mesaj başına {duration(S_OWN)}, TF-IDF modeli {f(r('tfidf_lr')['macro_f1'])} değerine "
    f"{duration(S_TFIDF)} sürede ulaşmıştır. BERTurk modeli ile 2023 modeli arasındaki fark istatistiksel olarak anlamlı "
    f"değildir (fark {ci(ob)}); bütün test kümesinde de iki model benzerdir ({f(LEAK['berturk_own']['macro_f1_all'])} ve "
    f"{f(LEAK['deprem_bert_2023']['macro_f1_all'])}). Bu, test kümesinin 2023 modelinin geliştirilmesinde (eğitim ya da "
    "model seçimi) kullanılmış olma olasılığını dışlamaz; yalnızca test mesajlarını görmeyen bir modelin de aynı düzeye ulaşabildiğini gösterir. Test mesajlarının "
    f"%{f(LEAK['share_test_with_near_copy'] * 100, 1)}'sinin eğitim kümesinde neredeyse aynı bir kopyası (benzerlik "
    "0,90 ve üzeri) bulunmaktadır; bunlar çıkarıldığında sonuçlar çok az değişir (örneğin TF-IDF'te "
    f"{f(LEAK['tfidf_lr']['macro_f1_all'])} değerinden {f(LEAK['tfidf_lr']['macro_f1_clean'])} değerine). Veri setine "
    f"hiç bakılmadan yazılan anahtar kelime kuralı {f(r('rules')['macro_f1'])} makro-F1 ile eğitimsiz dil modelinin "
    f"sayısal olarak önündedir (fark {ci(PAIR['rules_vs_llm'])}; anlamlı değildir); ancak bütün test kümesinde kurtarma "
    f"taleplerinin %{f((1 - POL['rules']['rescue_recall']) * 100, 0)}'sini kaçırmaktadır. Dil modeli "
    f"eğitim almadan {f(r('llm_qwen3-8b_nothink')['macro_f1'])} makro-F1 elde etmiş (BERTurk ile fark {ci(ol)}), ancak "
    f"mesaj başına {duration(S_LLM)} harcamıştır: TF-IDF modelinden yaklaşık {thousands(round(S_LLM / S_TFIDF, -2))}, "
    f"BERTurk modelinden yaklaşık {thousands(round(S_LLM / S_OWN, -1))} kat uzun. Türkçe yönerge ve 12 örnek mesajla "
    f"makro-F1 {f(r('llm_qwen3-8b_fewshot')['macro_f1'])} değerine çıkmış (eğitimsiz yönergeye göre fark "
    f"{ci(PAIR['fewshot_vs_zeroshot_llm'])}), ancak BERTurk'ün "
    + ("anlamlı biçimde " if sig(PAIR['own_berturk_vs_fewshot_llm']) else "sayısal olarak ")
    + f"gerisinde kalmıştır (fark {ci(PAIR['own_berturk_vs_fewshot_llm'])}); TF-IDF modeliyle farkı "
    + ("anlamlıdır" if sig(PAIR['tfidf_vs_fewshot_llm']) else "anlamlı değildir")
    + f" (fark {ci(PAIR['tfidf_vs_fewshot_llm'])}). Tipli karar modeli eğitimsiz {f(r('laya_zeroshot')['macro_f1'])} "
    f"makro-F1 ile en düşük başarıyı göstermiş ve mesaj başına {duration(S_LAYA)} sürmüştür (Tablo {t_main}{de(t_main)}ki "
    "değerler 0,5 eşiğindedir; halkalar, elmaslar ve ayrıntılar: Ek Belge 1, E5 ve E20).")
assert t_main == c.table(f"Aynı {N_H2H} test mesajında sistemlerin başarısı ve hızı", [
    ["Sistem", "Makro-F1 [%95 GA]", "Mikro-F1", "Makro-AUROC", "ECE", "Süre / mesaj"],
    *[[name, f"{f(r(k)['macro_f1'])} [{f(r(k)['macro_f1_ci95'][0], 2)}–{f(r(k)['macro_f1_ci95'][1], 2)}]",
       f(r(k)["micro_f1"]), f(r(k)["macro_auroc"]), f(r(k)["ece"]), duration(sec(s))]
      for name, k, s in [("TF-IDF + lojistik regresyon", "tfidf_lr", "tfidf_lr/test"),
                         ("BERTurk (bu projede eğitildi)", "berturk_own", "berturk_own/test"),
                         ("deprem-ml BERT (2023)", "deprem_bert_2023", "deprem_bert_2023/test"),
                         ("Anahtar kelime kuralı", "rules", "rules/test"),
                         ("Tipli karar modeli (eğitimsiz)", "laya_zeroshot", "laya_zeroshot/test_small"),
                         ("Dil modeli, düşünmeden", "llm_qwen3-8b_nothink", "llm_qwen3-8b_nothink/test_small"),
                         ("Dil modeli, örnekli yönerge", "llm_qwen3-8b_fewshot", "llm_qwen3-8b_fewshot/test_small")]],
], [5.0, 3.3, 1.8, 2.1, 1.5, 2.3])

c.sub("Kalibrasyon")
act = M["laya_act_head"]
c.p(f"Eşik hesabında kullanılan iki küçük modelin ECE değeri düşüktür (TF-IDF {f(r('tfidf_lr')['ece'])}, BERTurk "
    f"{f(r('berturk_own')['ece'])}; kurtarma eşiği çevresindeki kalibrasyon ayrıca ölçülmemiştir); dil modelinde "
    f"{f(r('llm_qwen3-8b_nothink')['ece'])}, 2023 BERT modelinde {f(r('deprem_bert_2023')['ece'])}'dır. Tipli karar modeli "
    f"çok aşırı özgüvenlidir (ECE {f(r('laya_zeroshot')['ece'])}): verdiği olasılık 0,9'a çıksa da gerçekleşme oranı "
    "0,2'nin altında kalır (Ek Belge 1, E1, E6, E11).")


c.sub("Karar politikası ve insana devretme")
t_pol = Cursor.tab + 1
c.p(f"Maliyete dayalı eşikler kurtarma taleplerini neredeyse hiç kaçırmamayı sağlamıştır (Tablo {t_pol}). TF-IDF "
    f"modelinde kaçırılan kurtarma talebi {PT['threshold_0.5']['missed_rescue_messages']}'ten "
    f"{PT['cost_based']['missed_rescue_messages']}'a, BERTurk modelinde {PB['threshold_0.5']['missed_rescue_messages']} "
    f"değerinden {PB['cost_based']['missed_rescue_messages']} değerine inmiştir; bedeli kurtarma kesinliğindeki "
    f"düşüştür (TF-IDF: {f(PT['threshold_0.5']['rescue_precision'])} değerinden "
    f"{f(PT['cost_based']['rescue_precision'])} değerine), yani bazı yanlış alarmlar da kurtarma olarak işaretlenir. "
    "Afet anında bir talebi kaçırmak, bir yanlış alarmı kontrol etmekten çok daha pahalı olduğundan bu takas bilinçli "
    f"seçilmiştir. Anahtar kelime kuralı {POL['rules']['missed_rescue_messages']} kurtarma talebini kaçırır; "
    f"doğrulama kümesinde kaçırdığı {VMR['missed']} talebin {VMR['no_stem']}'inde listedeki köklerin hiçbiri geçmez "
    "(yalnızca bir adres ya da \"ses vermiş\", \"içeride can var\" gibi ifadeler), "
    f"{VMR['equipment_only']}'sında ise yalnızca bir ekipman isteği (örneğin termal kamera) vardır.")
assert t_pol == c.table("Karar politikasının bütün test kümesindeki (2.028 mesaj, 919 kurtarma talebi) etkisi", [
    ["Model ve eşik", "Makro-F1", "Kurtarma duyarlılığı", "Kurtarma kesinliği", "Kaçırılan kurtarma talebi"],
    *[[f"{mn}, {pn}", f(P_[pk]["macro_f1"]), f(P_[pk]["rescue_recall"]), f(P_[pk]["rescue_precision"]),
       str(P_[pk]["missed_rescue_messages"])]
      for mn, P_ in (("TF-IDF", PT), ("BERTurk", PB))
      for pn, pk in (("0,5 eşik", "threshold_0.5"), ("maliyete dayalı eşik", "cost_based"))],
    ["Anahtar kelime kuralı", f(POL["rules"]["macro_f1"]), f(POL["rules"]["rescue_recall"]),
     f(POL["rules"]["rescue_precision"]), str(POL["rules"]["missed_rescue_messages"])],
], [5.4, 2.0, 2.9, 2.7, 3.0], size=9.5)
c.p(f"İnsana devretme, hataları insan kuyruğunda toplamaktadır (Şekil {Cursor.fig + 1}, sağda). Gönüllüye hiç mesaj "
    f"bırakılmadığında (yalnız hiçbir ihtiyaç bulunmayan %{f(CAP0_T['human_share_test'] * 100, 1)}'lik kısım kuyruğa "
    f"gider) otomatik kararların %{f(CAP0_T['auto_error_rate'] * 100, 1)}'sında en az bir etiket yanlıştır. Mesajların "
    f"yaklaşık %{f((1 - PT['coverage_80']['share_automatic_on_test']) * 100, 0)}'si insana devredildiğinde bu oran "
    f"%{f(CAP0_T['auto_error_rate'] * 100, 1)} değerinden %{f(PT['coverage_80']['error_rate_automatic'] * 100, 1)} "
    f"değerine düşmekte, insan kuyruğundaki mesajlarda ise model %{f(PT['coverage_80']['error_rate_human_queue'] * 100, 0)} "
    f"oranında yanılmaktadır. Yani model, yanılacağı mesajların yarısından fazlasını (%{f(HUMAN_SHARE_OF_ERRORS * 100, 0)}) "
    "önceden tanıyıp gönüllüye bırakmaktadır. Bu ayarda 919 kurtarma talebinden yalnızca "
    f"{PT['coverage_80']['missed_rescue_in_automatic']} tanesi otomatik kararlarda kaçmaktadır. BERTurk modelinde aynı "
    f"ayarda otomatik kararlardaki hata oranı %{f(CAP0_B['auto_error_rate'] * 100, 1)} değerinden "
    f"%{f(PB['coverage_80']['error_rate_automatic'] * 100, 1)} değerine inmektedir.")
sens_t = {x["r"]: x for x in PT["rescue_cost_sensitivity"]}
sens_v = {x["r"]: x for x in PT["rescue_cost_sensitivity_val"]}


def sv_cost(a, b):
    """Extra false alarms per avoided miss on the validation split when r goes from a to b."""
    return (sens_v[b]["false_alarms"] - sens_v[a]["false_alarms"]) / (sens_v[a]["missed"] - sens_v[b]["missed"])
cap_t = {x["human_share_target"]: x for x in PT["capacity_curve"]}
cap_b = {x["human_share_target"]: x for x in PB["capacity_curve"]}
f_pol = c.figure(RES / "fig_politika.png", "Solda kurtarma maliyet oranı r değiştiğinde kaçırılan kurtarma talebi ile "
                 "yanlış alarm sayısı; sağda insana giden pay arttıkça otomatik kararlardaki hatalı mesaj oranı", width=13.5)
c.p(f"Maliyet oranının seçimi bir takastır (Şekil {f_pol}, solda): TF-IDF modelinde r = 1 (0,5 eşik) iken "
    f"{sens_t[1]['missed']} kurtarma talebi kaçmakta, {sens_t[1]['false_alarms']} yanlış alarm verilmektedir; r = 9 "
    f"iken {sens_t[9]['missed']} ve {sens_t[9]['false_alarms']}, r = 49 iken {sens_t[49]['missed']} ve "
    f"{sens_t[49]['false_alarms']}. r = 9 uygulamada baştan konmuş bir varsayımdır, test kümesine bakılarak "
    "seçilmemiştir; doğrulama kümesinde r 9'dan 19'a çıkarıldığında kaçırılmayan her ek talep için yaklaşık "
    f"{f(sv_cost(9, 19), 0)}, 19'dan 49'a çıkarıldığında yaklaşık {f(sv_cost(19, 49), 0)} yanlış alarm eklenir. Doğru "
    "oran, kurtarma ekiplerinin yanlış alarm kontrol kapasitesine bağlıdır ve afet yönetimi uzmanlarıyla "
    "belirlenmelidir. Sağdaki eğriye göre doğrulamada hedeflenen insan payı %10 iken (testte TF-IDF'te "
    f"%{f(cap_t[0.1]['human_share_test'] * 100, 0)}) otomatik kararlardaki hatalı mesaj oranı TF-IDF'te "
    f"%{f(cap_t[0.1]['auto_error_rate'] * 100, 1)}, BERTurk'te %{f(cap_b[0.1]['auto_error_rate'] * 100, 1)}; %40 iken "
    f"sırasıyla %{f(cap_t[0.4]['auto_error_rate'] * 100, 1)} ve %{f(cap_b[0.4]['auto_error_rate'] * 100, 1)} olmaktadır. "
    "Uygulama bu eğriyi kullanarak girilen gönüllü sayısı için beklenen hata oranını gösterir.")

reach_t, dup = PT["rescue_reach"], POL["near_duplicates"]
c.p("**Gönüllü iş yükü.** Öncelik sırası, kurtarma taleplerine ulaşmayı hızlandırmaktadır. Test kümesindeki 2.028 mesaj geliş sırasıyla "
    f"okunduğunda kurtarma taleplerinin %90'ına ulaşmak için ortalama {thousands(reach_t['90']['arrival'])} mesaj "
    f"okumak gerekirken, TF-IDF modelinin kurtarma olasılığına göre sıralandığında {thousands(reach_t['90']['priority'])} "
    f"mesaj yetmektedir (yaklaşık {f(reach_t['90']['arrival'] / reach_t['90']['priority'], 1)} kat erken). Talebin "
    f"yarısına ulaşmak için gereken mesaj sayısı {thousands(reach_t['50']['arrival'])} değerinden "
    f"{thousands(reach_t['50']['priority'])} değerine inmektedir (test kümesinde mesajların %45'i kurtarma talebi "
    "olduğundan kazanç sınırlıdır). Ayrıca eğitim mesajlarının "
    f"%{f(dup['share_with_near_copy'] * 100, 1)}'inin neredeyse aynı bir kopyası bulunmaktadır; uygulama bu kopyaları "
    "tek kartta birleştirerek gönüllülerin aynı talebi tekrar tekrar okumasını önler.")

c.sub("Gereksinimlerin karşılanması")
MSK = POL["masking"]
LCOV, LV, LV1 = LOC["coverage_on_test_rescue"], LOC["check"]["verdicts"], LOC["v1"]["coverage_on_test_rescue"]
t_req = Cursor.tab + 1
c.p(f"Uygulama sekiz gereksinimin dördünü ölçümle karşılamaktadır (Tablo {t_req}). Gizlilikte, mevcut temizleme "
    f"telefon benzeri dizi içeren mesajları {thousands(MSK['raw']['phone_like'])}'dan {MSK['clean']['phone_like']}'e "
    "indirmiş; kalanlar çoğunlukla parantezli yazılmış numaralardır. Uygulamaya eklenen ikinci kalıp bu sayıyı ekranda "
    f"ve kayıtta {MSK['app']['phone_like']}'e düşürmüştür; kalanlar hatalı yazılmış (fazla haneli) numaralar ve posta "
    "kodlarıdır. Öğrenme döngüsü yalnız hızlı modelde turlar arasına sığmaktadır. Ekip yönlendirmesi için eklenen konum "
    f"çıkarma, test kümesindeki {LOC['n_test_rescue']} kurtarma talebinin {inde(LCOV['province'])} il, "
    f"{inde(LCOV['district'])} ilçe, {inde(LCOV['neighbourhood'])} mahalle bulmuştur; doğrulama kümesinden rastgele "
    f"seçilen 100 talebin bir ÜYZ okumasında il {LV['province'].get('correct', 0)}, ilçe "
    f"{LV['district'].get('correct', 0)}, mahalle {LV['neighbourhood'].get('correct', 0)} talepte doğrudur (Ek Belge 1, "
    "E13); bu bir insan değerlendirmesinin yerini tutmaz.")
assert t_req == c.table("Uygulamanın gereksinimleri ve ölçülen karşılığı", [
    ["Gereksinim", "Ölçüm", "Sonuç", "Durum"],
    ["G1. Çevrim dışı", "Dış bağlantı", "Yerel sunucu; dış kaynak yüklenmez; mesajlar dosyadan, yapıştırılarak ya da "
     "dizüstünün yerel Wi-Fi ağındaki formdan alınır",
     "Karşılandı"],
    ["G2. Hız", "Mesaj başına süre (işlemci)", f"TF-IDF {duration(S_TFIDF)} (10.000 mesaj {duration(S_TFIDF * 10000)}), "
     f"BERTurk {duration(S_OWN)} ({duration(S_OWN * 10000)})", "Karşılandı"],
    ["G3. Kurtarma önceliği", "Kaçırılan kurtarma talebi (919 talep)",
     f"{PT['threshold_0.5']['missed_rescue_messages']} → {PT['cost_based']['missed_rescue_messages']} (TF-IDF)", "Karşılandı"],
    ["G4. İnsana devretme", f"Hedef %20 (testte %{f((1 - PT['coverage_80']['share_automatic_on_test']) * 100, 0)}) "
     "devredildiğinde otomatik kararlarda hatalı mesaj",
     f"%{f(CAP0_T['auto_error_rate'] * 100, 1)} → %{f(PT['coverage_80']['error_rate_automatic'] * 100, 1)} (TF-IDF)",
     "Karşılandı"],
    ["G5. Gizlilik", f"Telefon benzeri rakam dizisi kalan mesaj ({thousands(MSK['n_messages'])} mesaj)",
     f"{thousands(MSK['raw']['phone_like'])} → {MSK['clean']['phone_like']} (model girdisi) → {MSK['app']['phone_like']} "
     "(ekran ve kayıt); bağlantı ve kullanıcı adı kalmıyor", "Kısmen"],
    ["G6. Öğrenme", "Düzeltmelerle yeniden eğitim", "TF-IDF yaklaşık 30 saniye; BERTurk yaklaşık 85 dakika", "Kısmen"],
    ["G7. Ekip yönlendirme", "Uydurma ekip ve taleplerle senaryo", "Beceri ve mahalle–ilçe yakınlığına göre öneri, koordinatör onayı, "
     "saha durumu (Ek Belge 1, E13)", "Kısmen"],
    ["G8. Sessiz yerleri bulma", "Radarın listelediği yerlerin diğer yarı örneklemde de sessiz kalma oranı "
     "(nüfusla orantılı olsaydı)", f"%{pc(STB['listed_still_silent'])} (%{pc(STB['listed_if_proportional'], 1)}); "
     "keşif görevi önerisi (Ek Belge 1, E16)", "Kısmen"],
], [3.2, 4.3, 6.6, 2.0], size=9, left_cols=(0, 1, 2))

c.sub("Hata analizi")
EB, ET = PB["errors"], PT["errors"]
names_short = {"Enkaz Kaldirma": "Kurtarma (enkaz)", "Barınma": "Barınma", "Alakasiz": "Alakasız", "Yemek": "Yemek",
               "Isinma": "Isınma", "Giysi": "Giysi", "Arama Ekipmani": "Arama ekipmanı", "Saglik": "Sağlık",
               "Su": "Su", "Elektrik Kaynagi": "Elektrik", "Lojistik": "Lojistik"}
irr_to_rescue_b = EB["top_swaps"].get("Alakasiz -> Enkaz Kaldirma", 0)
irr_to_rescue_t = ET["top_swaps"].get("Alakasiz -> Enkaz Kaldirma", 0)
c.p(f"BERTurk modelinde en az bir etiketi yanlış olan mesajların (%{f(EB['share_wrong'] * 100, 1)}) çoğunda hata fazladan "
    f"işaretlenen etikettir. En sık hata, veri setinde alakasız etiketli bir mesajın kurtarma talebi olarak "
    f"işaretlenmesidir ({irr_to_rescue_b} mesaj; TF-IDF modelinde {irr_to_rescue_t}); bu mesajların çoğu yalnızca bir "
    "adres ya da açık bir ihtiyaç belirtmeyen bir ifade içerir ve düşük kurtarma eşiği (0,10) onları bilinçli olarak "
    "kurtarma adayı yapar. Etiketler üç gönüllünün çoğunluk oyudur: test mesajlarının "
    f"%{f(PB['annotator_agreement']['share_messages_split_vote'] * 100, 1)}'inde en az bir etiket 2'ye 1 oyla "
    f"verilmiştir; BERTurk bu mesajların %{f(PB['annotator_agreement']['error_rate_split_vote'] * 100, 1)}'sinde, "
    f"oybirliğiyle etiketlenenlerin %{f(PB['annotator_agreement']['error_rate_unanimous'] * 100, 1)}'sinde "
    f"yanılmakta, hatalarının %{f(PB['annotator_agreement']['share_of_errors_on_split_vote'] * 100, 0)}'ü bu grupta "
    "toplanmaktadır; gerçek kullanımda etiket tanımları gönüllülerle birlikte netleştirilmelidir (etiket bazında "
    "hatalar ve ayrıntılar: Ek Belge 1, E10).")

c.sub("Afet günü simülasyonu")
U40 = SIM["uncertain/0.4"]


def seed_span(k):
    """Smallest and largest number of rescue requests missed in automatic decisions over the stream orders (%20)."""
    v = [_W30_RUNS[f"{k}/0.2/{s_}"]["auto_missed_rescue"] for s_ in range(3)]
    return f"{min(v)}–{max(v)}"


_W30_RUNS = json.loads((RES / "simulation_w30.json").read_text(encoding="utf-8"))
_W30 = json.loads((RES / "simulation_w30.json").read_text(encoding="utf-8"))
AUTO_ERR = {k: np.mean([[c_["auto_wrong"] / max(c_["auto"], 1) for c_ in _W30[f"{k}/0.2/{s_}"]["curve"][1:]]
                        for s_ in range(3)], 0) for k in ("uncertain", "uncertain-llmrules")}  # per round, %20
f_sim, t_sim = Cursor.fig + 1, Cursor.tab + 1
full_f1 = PT["cost_based"]["macro_f1"]
c.p(f"Gönüllü düzeltmeleriyle güncellenen modelin makro-F1 değeri akış boyunca, turlar arasındaki küçük "
    f"dalgalanmalarla birlikte, genel olarak artmıştır (Şekil {f_sim}, Tablo {t_sim}). %20 kapasitede modelin emin "
    f"olmadığı {thousands(U20['human_labels'])} mesajın düzeltilmesi makro-F1 değerini {f(U20['macro_f1_start'])} "
    f"değerinden {f(U20['macro_f1_end'])} değerine çıkarmış, aynı sayıda rastgele mesajın düzeltilmesi "
    f"{f(R20['macro_f1_end'])} değerinde kalmıştır. Güncelleme yapılmayan model {f(F20['macro_f1_end'])} değerinde "
    f"kalmıştır. %40 kapasitede ({thousands(U40['human_labels'])} gönüllü etiketi) model {f(U40['macro_f1_end'])} "
    f"değerine ulaşmış, bütün eğitim kümesiyle (6.857 insan etiketi) eğitilen modelin ({f(full_f1)}) yaklaşık "
    f"%{f(U40['macro_f1_end'] / full_f1 * 100, 0)}'ına gelmiştir.")
STRAT = [("Belirsizleri düzelt; 3.000 dil modeli etiketi (ana koşu)", "uncertain"),
         ("Rastgele düzelt; 3.000 dil modeli etiketi", "random"), ("Güncelleme yok", "fixed"),
         ("Belirsizleri düzelt; 300 dil modeli etiketi", "uncertain-llm300"),
         ("Belirsizleri düzelt; anahtar kelime kuralı", "uncertain-rules"),
         ("Belirsizleri düzelt; dil modeli + kural etiketi", "uncertain-llmrules"),
         ("Belirsizleri düzelt; 300 dil modeli + kural etiketi", "uncertain-llm300rules"),
         ("Belirsizleri düzelt; etiketsiz", "cold")]
def ci_cell(v):
    return "{:+.3f} [{:+.3f}, {:+.3f}]".format(v["diff"], *v["ci95"]).replace(".", ",").replace("-", "−")


def seed_cell(v):
    """How many stream orders favour the uncertain strategy, and the smallest and largest difference."""
    d = v["seed_test"]["per_seed"] if "seed_test" in v else v["per_random_seed"]
    rng_ = "{:+.3f} – {:+.3f}".format(min(d), max(d)).replace(".", ",").replace("-", "−")
    return f"{sum(x > 0 for x in d)}/{len(d)} ({rng_})"


SIM_ROWS = [("%10, 3 akış sırası", SIMP["uncertain-random/0.1"]), ("%10, 10 akış sırası", SIMP["uncertain-random/0.1/10seeds"]),
            ("%20, 3 akış sırası", SIMP["uncertain-random/0.2"]), ("%40, 3 akış sırası", SIMP["uncertain-random/0.4"]),
            ("%20, gönüllü hatalı", SIMP["noise:uncertain-random/0.2"]),
            ("%20, 2023 etiketleme sırası", SIMP["time:uncertain-random/0.2"])]
U01, U01_10 = SIMP["uncertain-random/0.1"], SIMP["uncertain-random/0.1/10seeds"]
SEC20 = SIMP["uncertain-random/0.2"]["secondary"]
holm_max = max(SIMP[f"uncertain-random/{cap}"][kind]["holm_p_6_tests"] for cap in (0.1, 0.2, 0.4) for kind in ("final", "aulc"))
rare_gain = [SEC20["label_f1_final"][k] for k in ("Lojistik", "Saglik", "Elektrik Kaynagi")]
w1 = [sum(W1_DIFF[cap]) / 3 for cap in (0.1, 0.2, 0.4)]
L20, K20 = SIM["uncertain-llm300/0.2"], SIM["uncertain-rules/0.2"]
B20 = SIM["uncertain-llmrules/0.2"]
c.p("Eşleştirilmiş önyüklemeye göre belirsizleri düzeltmenin üstünlüğü her kapasitede anlamlıdır (Ek Belge 1, E17); "
    "2.000 önyükleme örneğinin hiçbirinde rastgele düzeltme önde değildir (Holm düzeltmesiyle p ≤ "
    f"{f(holm_max, 3)}) ve öğrenme eğrisi altındaki alan da daha büyüktür, yani model daha hızlı öğrenir. %20 ve %40 "
    "kapasitede fark bütün akış sıralarında +0,05 dolayındadır; %10 kapasitede küçük ve değişkendir: 10 akış sırasıyla "
    f"ortalama fark {f(U01_10['final']['diff'], 3).replace('0,', '+0,', 1)} (t testi p = "
    f"{f(U01_10['final']['seed_test']['p_one_sided'], 3)}), ancak 10 sıranın birinde rastgele düzeltme önde "
    "kalmıştır. Kazanç en çok seyrek ihtiyaçlardadır: %20 kapasitede lojistik, sağlık ve elektrik etiketlerinin F1 "
    f"değeri {f(min(rare_gain), 2)}–{f(max(rare_gain), 2)} artarken kurtarma etiketinde "
    f"{f(SEC20['label_f1_final']['Enkaz Kaldirma'], 2)} artmıştır; test kümesinde kaçırılan kurtarma talebi "
    "sayısında iki strateji arasında anlamlı fark yoktur. H3 desteklenmiştir. Gönüllü etiketinin ağırlığı bu strateji "
    f"için seçildiğinden farkı büyütmüş olabilir: ağırlık 1 alındığında fark küçülmekte ({f(w1[0], 3)}, {f(w1[1], 3)} ve "
    f"{f(w1[2], 3)}), "
    + ("ancak dokuz akış sırası–kapasite çiftinin hepsinde pozitif kalmaktadır. " if W1_ALL_POSITIVE else
       "bazı akış sıralarında farkın yönü değişmektedir. ")
    + f"Üstünlük, gönüllüler kontrol ettikleri mesajların %{f(_NOISE['noise'] * 100, 0)}'sinde bir etiketi yanlış "
    f"işaretlediğinde (fark {ci_sim(SIMP['noise:uncertain-random/0.2']['final'])}) ve mesajlar 2023'teki etiketleme "
    "sırasıyla aktığında da korunmuştur (%10, %20 ve %40'ta fark "
    f"{f(SIMP['time:uncertain-random/0.1']['final']['diff'], 3)}, "
    f"{f(SIMP['time:uncertain-random/0.2']['final']['diff'], 3)} ve {f(SIMP['time:uncertain-random/0.4']['final']['diff'], 3)}; "
    "Ek Belge 1, E12).")
assert f_sim == c.figure(RES / "fig_simulasyon.png", "Afet günü simülasyonu (gönüllüler her turda mesajların %20'sini kontrol "
                 "ediyor; çizgi üç akış sırasının ortalaması, gölge en düşük ve en yüksek değer): solda test kümesinde "
                 "makro-F1, sağda akış boyunca otomatik kararlarda kaçan ya da kuyrukta bekleyen kurtarma talebi", width=13.5)
assert t_sim == c.table("Afet günü simülasyonunun sonuçları (üç akış sırasının ortalaması; makro-F1 son turdan sonra test "
                f"kümesinde, diğer sütunlar %20 kapasitede akış boyunca, {thousands(U20['stream_rescue'])} kurtarma talebi "
                "içinde)", [
    ["Strateji ve başlangıç verisi", "Makro-F1, %10", "Makro-F1, %20", "Makro-F1, %40", "Otomatikte kaçan kurtarma",
     "Kuyrukta bekleyen kurtarma", "Hatalı otomatik karar"],
    *[[n, *[f(SIM[f"{k}/{cap}"]["macro_f1_end"]) for cap in (0.1, 0.2, 0.4)],
       f(SIM[f"{k}/0.2"]["stream_auto_missed_rescue"], 0), f(SIM[f"{k}/0.2"]["stream_backlog_rescue"], 0),
       f"%{f(SIM[f'{k}/0.2']['stream_auto_error_rate'] * 100, 0)}"]
      for n, k in STRAT],
], [4.6, 1.6, 1.6, 1.6, 2.1, 2.1, 1.9], size=9)


c.p(f"Başlangıç verisinin seçimi, makro-F1 ile kurtarma talepleri arasında bir takas yaratmıştır (Tablo {t_sim}, Şekil "
    f"{f_sim} sağda). %20 kapasitede akıştaki {thousands(U20['stream_rescue'])} kurtarma talebinden, 3.000 dil modeli "
    f"etiketiyle başlayan sistemde {f(U20['stream_auto_missed_rescue'], 0)} talep (akış sıralarına göre "
    f"{seed_span('uncertain')}) otomatik kararlarda kaçmış, {f(U20['stream_backlog_rescue'], 0)} talep kuyrukta "
    f"beklemiştir; etiketsiz başlayan sistemde kaçan talep az ({f(C20['stream_auto_missed_rescue'], 0)}) ama model ilk "
    f"turda boş olduğundan {f(C20['stream_backlog_rescue'], 0)} talep kuyrukta beklemiştir "
    f"({f(C20['stream_backlog_rescue_round1'], 0)}'ü ilk turda): etiketsiz başlamak talepleri kaçırmamakta, "
    "geciktirmektedir. Anahtar kelime kurallarıyla başlayan sistem yüksek makro-F1 değerlerine ulaşmış "
    f"(%10, %20 ve %40 kapasitede {f(SIM['uncertain-rules/0.1']['macro_f1_end'])}, {f(K20['macro_f1_end'])} ve "
    f"{f(SIM['uncertain-rules/0.4']['macro_f1_end'])}; %20'de 3.000 dil modeli etiketine göre fark "
    f"{ci_sim(neg(SIMP['llm3000-vs-rules/0.2']['final']))}) ancak {f(K20['stream_auto_missed_rescue'], 0)} kurtarma "
    "talebini otomatik kararlarda kaçırmıştır; olası neden, kuralların kök geçmeyen ya da yalnızca ekipman isteği "
    "içeren talepleri kurtarma saymaması ve modelin bunları başlangıç verisinden öğrenememesidir. Dizüstünde "
    f"{duration(S_LLM * 300)} sürecek 300 dil modeli etiketiyle başlamak kurtarma taleplerini büyük ölçüde korumuş "
    f"({f(L20['stream_auto_missed_rescue'], 0)} kaçan, {f(L20['stream_backlog_rescue'], 0)} bekleyen) ama makro-F1 "
    f"{f(L20['macro_f1_end'])} kalmıştır ve son turdan sonra test kümesinde kaçırdığı kurtarma talebi 3.000 etiketle "
    f"başlayan sistemin yaklaşık {f(L20['test_missed_rescue_end'] / U20['test_missed_rescue_end'], 1)} katıdır. Dil "
    "modeliyle başlamanın bedeli yanlış alarmdır: hatalı otomatik karar oranı "
    f"%{f(U20['stream_auto_error_rate'] * 100, 0)} (etiketsiz başlayan sistemde %{f(C20['stream_auto_error_rate'] * 100, 0)}). "
    "Dil modelinin etiketleri insan etiketleriyle ancak "
    f"{f(TEACH['agreement_with_humans_on_train_macro_f1'], 2)} makro-F1 düzeyinde örtüştüğünden gönüllü etiketleri "
    f"ağır tutulmuştur (doğrulamada seçilen ağırlık {SIM_W}); etiketsiz başlayan sistem aynı ağırlıkla (30) "
    "eğitildiğinde de 3.000 etiketle başlamak öndedir (son turda fark "
    f"{f(SIMP['uncertain-cold30/0.1']['final']['diff'], 2)}, {f(SIMP['uncertain-cold30/0.2']['final']['diff'], 2)} ve "
    f"{f(SIMP['uncertain-cold30/0.4']['final']['diff'], 2)}).")
c.p("Dil modeli ve kural etiketlerinin ortalamasıyla başlamak iki yaklaşımın güçlü yanlarını kısmen birleştirmiştir: "
    f"%20 kapasitede makro-F1 {f(B20['macro_f1_end'])} ile kural başlangıcından farksızdır (fark "
    f"{ci_sim(SIMP['llmrules-vs-rules/0.2']['final'])}), %10 ve %40'ta biraz gerisindedir (fark "
    f"{ci_sim(SIMP['llmrules-vs-rules/0.1']['final'])} ve {ci_sim(SIMP['llmrules-vs-rules/0.4']['final'])}); otomatik "
    f"kararlarda kaçan kurtarma talebi kural başlangıcındaki {f(K20['stream_auto_missed_rescue'], 0)} yerine "
    f"{f(B20['stream_auto_missed_rescue'], 0)}'tür (akış sıralarına göre {seed_span('uncertain-llmrules')}), 3.000 dil "
    f"modeli etiketiyle başlayan sistemdekinden ({f(U20['stream_auto_missed_rescue'], 0)}) yüksektir. Dizüstünde "
    "üretilebilecek 300 dil modeli etiketi kalan 2.700 mesajın kural etiketleriyle birleştirildiğinde %20 kapasitede "
    f"makro-F1 {f(SIM['uncertain-llm300rules/0.2']['macro_f1_end'])} ile en yüksek değere ulaşmış, ancak kaçan kurtarma "
    f"talebi {f(SIM['uncertain-llm300rules/0.2']['stream_auto_missed_rescue'], 0)} olmuştur; kurtarma taleplerini "
    "korumak için çok sayıda dil modeli etiketi gerekmektedir.")

c.sub("Sessizlik radarı")
f_sil = Cursor.fig + 1
c.p(f"Mesajlar hasarı ve nüfusu eşit yansıtmamaktadır (Şekil {f_sil}). İllerin kurtarma talebi payının yıkık yapı payına "
    f"oranı Hatay'da {f(SB['Hatay']['oran'], 2)}, Adıyaman'da {f(SB['Adıyaman']['oran'], 2)}, Kahramanmaraş'ta "
    f"{f(SB['Kahramanmaraş']['oran'], 2)}, Malatya'da {f(SB['Malatya']['oran'], 2)}{sfx(f(SB['Malatya']['oran'], 2), 'cop')}: "
    f"Malatya yıkık yapıların %{pc(SB['Malatya']['agirlik_payi'])} payına karşılık taleplerin yalnız "
    f"%{pc(SB['Malatya']['talep_payi'])} payını göndermiştir (yıkık yapı payı: Ağın Gözükızıl ve Tezcan, 2024). İl içinde "
    f"de dağılım orantısızdır: Antakya'nın Hatay nüfusundaki payı %{pc(SA['share_of_hatay_population'])}, kurtarma "
    f"taleplerindeki payı %{pc(SA['share_of_hatay_requests'])}{sfx(pc(SA['share_of_hatay_requests']), 'cop')}. İhtiyaç "
    f"bildiren taleplerde ses gelen mahalle ve köy sayısı Hatay'da {SPR['Hatay']['mahalle_duyulan']}/"
    f"{SPR['Hatay']['mahalle_toplam']} (nüfusun %{pc(SPR['Hatay']['nufus_duyulan'])}"
    f"{sfx(pc(SPR['Hatay']['nufus_duyulan']), 'poss')}), Malatya'da {SPR['Malatya']['mahalle_duyulan']}/"
    f"{SPR['Malatya']['mahalle_toplam']} (%{pc(SPR['Malatya']['nufus_duyulan'])}), Gaziantep'te "
    f"{SPR['Gaziantep']['mahalle_duyulan']}/{SPR['Gaziantep']['mahalle_toplam']} "
    f"(%{pc(SPR['Gaziantep']['nufus_duyulan'])}) olmuştur (Ek Belge 1, E16).")
assert c.figure(RES / "fig_sessizlik.png", "Mesajlar kimden geldi? Solda illerin kurtarma talebi payı ve yıkık yapı payı "
                "(sayı: talep payının yapı payına oranı), sağda Hatay'ın ilçelerinin talep ve nüfus payları "
                "(benzer kopyalar birleştirilmiş kurtarma talepleri)", width=14) == f_sil
c.p(f"Sessizlik rastlantı mı, yerin özelliği mi? Mesajlar bir ilçe içinde nüfusla orantılı gelseydi, ilçenin mesaj hızına "
    "göre en az 3 mesaj beklenen bir yerin rastgele iki yarıdan birinde sessiz kalıp diğerinde de sessiz kalma "
    f"olasılığı %{pc(STB['listed_if_proportional'], 1)} olurdu; gözlenen oran "
    f"%{pc(STB['listed_still_silent'])}{sfx(pc(STB['listed_still_silent']), 'cop')} (radarın ilk 20 yeri için "
    f"%{pc(STB['top20_still_silent'])} ve %{pc(STB['top20_if_proportional'], 2)}; {STB['splits']} bölme). Yani sessiz "
    "yerlerin çoğu rastgele boşluk değil, sistematik olarak az duyulan yerlerdir (H4). Radarın ilk 20 sessiz yeri "
    f"{thousands(round(SC['population'], -3) / 1000)} bin kişilik, toplam {thousands(SC['expected_messages'])} beklenen "
    "mesajlık küçük bir keşif listesidir. Radar sessizliğin nedenini bilmez: yıkım azdır, internet yoktur ya da "
    "mesaj yazılmamıştır olabilir; bu yüzden yer yalnız keşif görevine önerilir, talep sıralaması değişmez. "
    "Kriz verisinde bu ayrım bilinen bir sorundur: veri izi bırakmayan yerler veri gölgesi kavramıyla anlatılır (Shelton vd., 2014); kriz verisinin sınırları analitik ve etik açıdan tartışılmıştır (Crawford ve Finn, 2015).")

c.sub("Ek deneylerin özeti")
c.p("Ek Belge 1'deki ek deneyler: dil modelinin düşünmesi, aynı "
    f"{N_THINK} mesajda süreyi {f(S_LLM, 0)} saniyeden {f(S_THINK, 0)} saniyeye çıkarmış, makro-F1 artışı anlamlı "
    f"olmamıştır (E2); tipli karar modeli insan etiketleriyle eğitildiğinde makro-F1 {f(r('laya_zeroshot')['macro_f1'])} "
    f"değerinden {f(r('laya_ft_human')['macro_f1'])} değerine çıkmıştır (E5); dil modelinin etiketleriyle eğitilen "
    f"TF-IDF modeli insan etiketleriyle eğitilenin anlamlı biçimde gerisinde kalmıştır (fark "
    f"{ci(PAIR['llm_labels_vs_human_labels'])}), yani Pangakis ve Wolken'in (2024) bulgusu bu görevde "
    "desteklenmemiştir (E5); dengeli sınıf ağırlıklı TF-IDF modeli dil modelini 800 ile 1.600 arasında insan etiketiyle "
    "geçmektedir (E4).")


def tuned(k):
    v = r(k).get("macro_f1_tuned_threshold")
    return "–" if v is None else f(v)


def full(k, key="macro_f1"):
    return f(FULL[k][key]) if k in FULL else "–"


def full_tuned(k):
    v = COLAB.get(k, {}).get("full_test_tuned_threshold", {}).get("macro_f1")
    return "–" if v is None else f(v)


# ---- Sonuç ve Tartışma
c = Cursor(doc, P[41])
delete(P[42])
c.p("Bu projede afet koordinasyonuna yardımcı, çevrim dışı bir sistem geliştirilmiş ve merkezindeki modelin hangi "
    "yaklaşımla kurulması gerektiği ölçümle belirlenmiştir. Uygulama sekiz gereksinimin dördünü ölçümle karşılamakta; "
    f"gizlilik, öğrenme, ekip yönlendirme ve sessiz yerleri bulma gereksinimlerini kısmen karşılamaktadır (Tablo {t_req}).")
c.p(f"**H1** hipotezi desteklenmiştir: bu projede eğitilen BERTurk modeli denenen dil modelinden hem eğitimsiz hem "
    f"de örnekli yönergeyle daha doğrudur ({f(r('berturk_own')['macro_f1'])}; dil modeli "
    f"{f(r('llm_qwen3-8b_nothink')['macro_f1'])} ve {f(r('llm_qwen3-8b_fewshot')['macro_f1'])}). TF-IDF modeli "
    f"({f(r('tfidf_lr')['macro_f1'])}) eğitimsiz dil modelinin "
    + ("anlamlı biçimde " if sig(PAIR['tfidf_vs_llm']) else "sayısal olarak ")
    + "önündedir, örnekli yönergeyle farkı ise "
    + ("anlamlıdır" if sig(PAIR['tfidf_vs_fewshot_llm']) else "anlamlı değildir")
    + f". Küçük modeller {thousands(round(S_LLM / S_OWN, -1))}–{thousands(round(S_LLM / S_TFIDF, -2))} kat daha hızlıdır. Bu, 2204-A proje rehberinde vurgulanan düşük işlem gücüyle çalışabilme "
    "özelliğine karşılık gelmektedir. Bu projede eğitilen BERTurk modeli ile 2023'te gönüllülerin eğittiği model "
    "arasında anlamlı bir fark bulunmamıştır; test mesajlarını görmeyen bir model de 2023 modelinin düzeyine "
    "ulaşabilmektedir.")
c.p(f"**H2** hipotezi desteklenmiştir: maliyete dayalı eşikler kaçırılan kurtarma talebini TF-IDF modelinde "
    f"{PT['threshold_0.5']['missed_rescue_messages']}'ten {PT['cost_based']['missed_rescue_messages']}'a indirmiş "
    f"(yaklaşık %{f((1 - PT['cost_based']['missed_rescue_messages'] / PT['threshold_0.5']['missed_rescue_messages']) * 100, 0)} "
    "azalma), belirsiz mesajların insana devredilmesi de otomatik kararlardaki hata oranını "
    f"%{f(CAP0_T['auto_error_rate'] * 100, 0)}'den %{f(PT['coverage_80']['error_rate_automatic'] * 100, 0)}'ye "
    "düşürmüştür. Olasılıkların kalibre olması bu politikanın ön koşuludur; TF-IDF modelinin genel ECE değeri düşüktür "
    f"({f(r('tfidf_lr')['ece'])}), ancak kurtarma eşiği çevresindeki kalibrasyon ayrıca ölçülmemiştir.")
c.p(f"**H3** hipotezi desteklenmiştir: afet günü simülasyonunda modelin emin olmadığı mesajların düzeltilmesi, aynı "
    f"sayıda rastgele mesajın düzeltilmesine göre her kapasitede ortalamada daha yüksek makro-F1 ve daha hızlı öğrenme "
    f"sağlamıştır (%20 kapasitede {f(U20['macro_f1_end'])} ve {f(R20['macro_f1_end'])}; fark "
    f"{ci_sim(SIMP['uncertain-random/0.2']['final'])}); kazanç en çok seyrek ihtiyaçlardadır ve %10 kapasitede her akış "
    "sırasında görülmemiştir. İnsan kontrolü kuyruğu böylece iki işi birden görür: modelin yanılacağı mesajları "
    "gönüllüye bırakarak hatayı önler, gönüllünün düzelttiği mesajlarla modeli rastgele seçime göre daha hızlı "
    "iyileştirir; üstünlük, mesajlar 2023'teki etiketleme sırasıyla aktığında da korunmuştur. Başlangıçta kurallar daha "
    "yüksek makro-F1 sağlamış ama kurtarma taleplerini kaçırmış, dil modeli etiketleri kurtarma taleplerini korumuş, "
    "ikisinin birleşimi %20 kapasitede kuralların makro-F1 değerine ulaşırken kaçan talebi büyük ölçüde azaltmıştır; "
    "etiketsiz başlamak ise ilk turda kurtarma taleplerinin kuyrukta beklemesine yol açmıştır. Benzer bir depremde 2023 "
    "verisiyle eğitilmiş modelle başlamak beklenir (afetler arası deneme yapılmamıştır); etiketsiz başlangıç yeni türde "
    "bir afette ya da yeni bir ihtiyaç listesinde gereklidir. Projenin özgün yanı parçaların kendisi değil, afet "
    "koşullarına göre tek bir döngüde birleştirilmesi ve sessizlik radarıdır.")
c.p(f"**H4** hipotezi (veriler incelendikten sonra eklenmiştir) desteklenmiştir: radarın listelediği yerlerin "
    f"%{pc(STB['listed_still_silent'])}{sfx(pc(STB['listed_still_silent']), 'poss')} mesajların diğer yarısında da sessiz "
    f"kalmıştır; mesajlar ilçe içinde nüfusla orantılı gelseydi bu oran %{pc(STB['listed_if_proportional'])} olurdu. "
    f"Mesajlar illere göre de hasarı eşit yansıtmamıştır (Malatya: yıkık yapıların %{pc(SB['Malatya']['agirlik_payi'])} "
    f"payı, taleplerin %{pc(SB['Malatya']['talep_payi'])} payı). Talep kuyruğu tek başına yeterli değildir; sessiz yerlere "
    "keşif ekibi göndermek, etki analizinin eksik kaldığı ilk saatlerde (Kozyel ve Köymen, 2025) bu boşluğu "
    "kapatmanın bir yoludur. Bu bir öneridir: sessiz yerlerin gerçekten yardım gerektirip gerektirmediği "
    "ölçülmemiştir.")
c.p("Ek bulgulara göre denenen tipli karar modeli eğitimsiz kullanıldığında başarısız ve aşırı özgüvenli olmuş, "
    "göreve özel eğitimden sonra iyi kalibre hâle gelmiştir; düşünen dil modeli ise aynı 40 mesajda BERT modellerinin "
    "gerisinde kalmıştır. Pratik açıdan fark büyüktür: 10.000 mesaj bu bilgisayarda TF-IDF modeliyle yaklaşık "
    f"{duration(S_TFIDF * 10000)}, BERTurk modeliyle {duration(S_OWN * 10000)}, dil modeliyle yaklaşık "
    f"{duration(S_LLM * 10000)} sürmektedir.")
c.p("Çalışmanın sınırlılıkları şunlardır:")
c.items(numbered=True, lines=[
    f"Dil modeli deneyleri {N_H2H} ve {N_THINK} mesajla sınırlıdır ve süreler yalnız işlemcide ölçülmüştür. Dil "
    "modelinin yönergesi ayarlanmamış, yalnız bir örnekli sürümü denenmiş; tipli modelin soru biçimi ise doğrulamada "
    "seçilmiştir (bu asimetri tipli modelin lehinedir).",
    "Maliyet oranları ÜYZ'nin önerisiyle belirlenmiştir; afet yönetimi uzmanlarıyla birlikte belirlenmesi "
    "eşikleri değiştirebilir.",
    "Uygulama gerçek bir afet koordinasyon ortamında ve gönüllülerle henüz denenmemiştir; ekip atama bölümü yalnız "
    "uydurma ekip ve taleplerle sınanmıştır.",
    "Eğitimsiz sistemlere verilen etiket tanımları ve anahtar kelime listeleri ÜYZ ile yazılmıştır; veri setinin etiketleme "
    "kuralları bilinmemektedir.",
    "Simülasyonda gönüllü etiketi yerine veri setindeki insan etiketi kullanılmış, gönüllü hataları mesajın "
    f"zorluğundan bağımsız %{f(_NOISE['noise'] * 100, 0)} hata olarak sınanmıştır; oysa modelin emin olmadığı mesajlar "
    "gönüllüler için de zordur. Gerçek etiketleme sırası (paylaşılma sırası değil) yalnız üç stratejiyle denenmiş, "
    "başka bir afete aktarım sınanmamıştır. Yalnız TF-IDF modeli ve çoğunlukla üç akış sırası kullanılmış; gönüllü "
    "etiketinin ağırlığı yalnız belirsizleri düzeltme stratejisi için seçilmiştir.",
    f"Öğretmen dil modelinin cevaplarının %{f(TEACH['violation_rate'] * 100, 1)}'sinde etiket eksikti; eksik etiketler 0 "
    "kabul edildiğinden başlangıç verisi gürültülüdür (Ek Belge 1, E5).",
    "Tek bir afete ait tek bir veri seti kullanılmıştır. Konum çıkarmanın kuralları test mesajlarına bakılarak "
    "yazılmış, doğruluğu insan yerine bir ÜYZ okumasıyla ve 100 talepte denetlenmiştir.",
    "Mesajlar tek bir gönüllü işlem hattının örneğidir; etiketler depremden "
    f"{f(NEED['labelled_after_quake_days']['min'], 1)}–{f(NEED['labelled_after_quake_days']['max'], 1)} gün sonra "
    "verilmiş, bir ilin ya da mahallenin sessiz görünmesi örneklemden de gelebilir. Sessizlik radarı hasar bilgisi "
    "yerine nüfusu kullanır, konum bulmadaki eksikler yüzünden bazı yerleri gerçekte olduğundan sessiz gösterebilir ve "
    "gerçek ekiplerle denenmemiştir. H4 ve radarın eşikleri (beklenen en az 3 mesaj) verilere bakıldıktan sonra "
    "belirlenmiştir. "
    f"Sentetik bir deneyde (Ek Belge 1, E21), ihtiyacın yerden yere değiştiği ve yazabilmenin eşit olduğu bir senaryoda "
    f"nüfusa dayalı beklenen sayıyla sessiz yerlerin yalnızca %{pc(SEXP['synthetic_priors']['tau0.0_nufus']['precision']['mean'], 0)}'i "
    f"ihtiyacı yüksek olanlardı; nüfus yerine kaba bir hasar tahmini kullanıldığında bu oran "
    f"%{pc(SEXP['synthetic_priors']['tau0.0_hasar_s1.0']['precision']['mean'], 0)}'e çıktı. "
    "Gecikme ipuçları mesajı yazanın beyanıdır; kurallarını yalnız bir ÜYZ oturumu denetlemiştir.",
])

# ---- Öneriler
c = Cursor(doc, P[44])
delete(P[45])
c.items([
    "Etiketli veri bulunduğunda, denenen dil modeli yerine bu veriyle eğitilmiş küçük modeller tercih edilmelidir; "
    "geçmiş bir afetin verisiyle eğitilen modelin yeni bir afetteki başarısı ayrıca sınanmalıdır. Dil modelleri etiket üretmek ve belirsiz mesajları incelemek için yardımcı olarak "
    "kullanılabilir.",
    "Kurtarma talebini kaçırmanın bedeli yanlış alarmdan çok daha yüksek olduğundan karar eşikleri etiket bazında, "
    "maliyete göre belirlenmelidir.",
    "Benzer bir depremde başlangıç olarak 2023 verisiyle eğitilmiş model denenmelidir. Etiketli veri yoksa dil "
    "modelinin etiketleri ile anahtar kelime kuralları birlikte kullanılmalıdır: simülasyonda bu birleşim %20 "
    "kapasitede kuralların makro-F1 değerine ulaşırken kuralların kaçırdığı kurtarma taleplerinin çoğunu yakalamıştır "
    "(bulutta üretilen 3.000 etiketle; dizüstünde üretilebilecek 300 etiketle kaçan talep yalnız "
    f"{f(SIM['uncertain-rules/0.2']['stream_auto_missed_rescue'], 0)}'dan "
    f"{f(SIM['uncertain-llm300rules/0.2']['stream_auto_missed_rescue'], 0)}'ya inmiştir). Gönüllüler önce modelin emin "
    "olmadığı mesajları düzeltmeli, model her turda güncellenmeli, gönüllü etiketleri dil modeli etiketlerinden çok "
    "daha ağır tutulmalıdır.",
    "Denenen tipli karar modeli eğitimsiz kullanıldığında başarısız olmuştur; bu tür modeller göreve özel eğitimden "
    "sonra ve kalibrasyonları ölçülerek kullanılmalıdır. Benzer çalışmalar doğruluğun yanında süreyi ve kalibrasyonu da "
    "raporlamalıdır.",
    "Uygulama, maliyet oranları afet yönetimi uzmanlarıyla birlikte belirlenerek gönüllü ekiplerle bir tatbikatta "
    "denenmeli; konum çıkarma ve maskeleme gönüllülerin etiketlediği mesajlarla ölçülmelidir. Sessizlik radarının "
    "listelediği yerlerde keşif ekiplerinin ne bulduğu ölçülmeli, hasar verisi varsa beklenen mesaj sayısı nüfus "
    "yerine hasara göre hesaplanmalıdır. İnternet ve GSM olmadan "
    "saha ekipleriyle haberleşmek için düşük güçlü, uzun menzilli bir radyo ağı (LoRa) uygulamanın yerel ağına "
    "bağlanabilir; yararı sahada ölçülecek menzil ve teslim oranıyla sınanmalıdır.",
    "Çalışma sel ve yangın gibi başka afetlere ve başka dillere genişletilebilir.",
], indent=0, numbered=True)

# ---- Kaynaklar (APA 7)
c = Cursor(doc, P[47])
delete(P[48])
REFS = [
    "Ağın Gözükızıl, C., & Tezcan, S. (2024). 06 Şubat 2023 Kahramanmaraş depremlerinin mekansal dağılımına dair "
    "parametre ve hesaplama tartışmaları. *Eksen Dokuz Eylül Üniversitesi Mimarlık Fakültesi Dergisi, 5*(1), 36–51. "
    "https://doi.org/10.58317/eksen.1491704",
    "Alam, F., Qazi, U., Imran, M., & Ofli, F. (2021). HumAID: Human-annotated disaster incidents data from Twitter "
    "with deep learning benchmarks. *Proceedings of the International AAAI Conference on Web and Social Media, 15*(1), "
    "933–942.",
    "Anadolu Ajansı. (2023, 20 Mart). *Kahramanmaraş merkezli depremlerde hayatını kaybedenlerin sayısı 50 bin 96 "
    "oldu*. https://www.aa.com.tr/tr/asrin-felaketi/kahramanmaras-merkezli-depremlerde-hayatini-kaybedenlerin-sayisi-"
    "50-bin-96-oldu/2850716",
    "Convai Innovations. (2026). *Laya-multilingual* [Model kartı]. Hugging Face. "
    "https://huggingface.co/convaiinnovations/laya-multilingual",
    "Crawford, K., & Finn, M. (2015). The limits of crisis data: Analytical and ethical challenges of using social and "
    "mobile data to understand disasters. *GeoJournal, 80*, 491–502. https://doi.org/10.1007/s10708-014-9597-z",
    "deprem-ml. (2023a). *intent_train_v13_anonymized ve intent_test_v13_anonymized* [Veri seti]. Hugging Face "
    "(deprem-private). https://huggingface.co/datasets/deprem-private/intent_train_v13_anonymized ve "
    "https://huggingface.co/datasets/deprem-private/intent_test_v13_anonymized",
    "deprem-ml. (2023b). *deprem_bert_128k_v13_beta* [Model]. Hugging Face. "
    "https://huggingface.co/deprem-ml/deprem_bert_128k_v13_beta",
    "Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers "
    "for language understanding. In *Proceedings of NAACL-HLT 2019* (pp. 4171–4186). Association for Computational "
    "Linguistics.",
    "Efron, B., & Tibshirani, R. J. (1993). *An introduction to the bootstrap*. Chapman & Hall.",
    "Elkan, C. (2001). The foundations of cost-sensitive learning. In *Proceedings of the 17th International Joint "
    "Conference on Artificial Intelligence* (pp. 973–978).",
    "Geifman, Y., & El-Yaniv, R. (2017). Selective classification for deep neural networks. *Advances in Neural "
    "Information Processing Systems, 30*.",
    "Gilardi, F., Alizadeh, M., & Kubli, M. (2023). ChatGPT outperforms crowd workers for text-annotation tasks. "
    "*Proceedings of the National Academy of Sciences, 120*(30), e2305016120.",
    "Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. In "
    "*Proceedings of the 34th International Conference on Machine Learning* (pp. 1321–1330). PMLR.",
    "Habertürk. (2023, 9 Şubat). *Twitter Kahramanmaraş depreminin sesi oldu! 52 milyon paylaşım*. "
    "https://www.haberturk.com/twitter-deprem-bolgesinin-sesi-oldu-3564115-teknoloji",
    "Hanny, D., Schmidt, S., & Resch, B. (2024). Active learning for identifying disaster-related tweets: A "
    "comparison with keyword filtering and generic fine-tuning. In *Intelligent Systems and Applications (IntelliSys "
    "2024)*. Springer. https://doi.org/10.1007/978-3-031-66428-1_8",
    "Hinton, G., Vinyals, O., & Dean, J. (2015). *Distilling the knowledge in a neural network*. arXiv. "
    "https://arxiv.org/abs/1503.02531",
    "Imran, M., Castillo, C., Lucas, J., Meier, P., & Vieweg, S. (2014). AIDR: Artificial intelligence for disaster "
    "response. In *Proceedings of the 23rd International Conference on World Wide Web* (pp. 159–162). ACM.",
    "Imran, M., Castillo, C., Diaz, F., & Vieweg, S. (2015). Processing social media messages in mass emergency: A "
    "survey. *ACM Computing Surveys, 47*(4), 1–38.",
    "Işık, R., Yılmaz, M. N., Tanrısever, Ö., Duru, H. A., & Bardak, B. (2023). DepremKit: Human and ChatGPT labeled "
    "Turkish earthquake dataset. In *2023 31st Signal Processing and Communications Applications Conference (SIU)*. "
    "IEEE. https://ieeexplore.ieee.org/document/10223824",
    "Kahneman, D. (2011). *Thinking, fast and slow*. Farrar, Straus and Giroux.",
    "Kozyel, M., & Köymen, İ. (2025). 6 Şubat 2023 depreminde Hatay iline müdahale eden itfaiye personelinin "
    "karşılaştığı zorluklar üzerine nitel bir inceleme. *Afet ve Risk Dergisi, 8*(1), 340–355. "
    "https://doi.org/10.35341/afet.1526390",
    "m-TOD (Mobil Telekomünikasyon Operatörleri Derneği). (2023, 11 Şubat). *Deprem bilgilendirme: Operatörlerin ortak "
    "açıklaması*. https://www.m-tod.org/deprem-bilgilendirme-11022023/",
    "McDaniel, E., Scheele, S., & Liu, J. (2024). *Zero-shot classification of crisis tweets using "
    "instruction-finetuned large language models*. arXiv. https://arxiv.org/abs/2410.00182",
    "NNC Haber. (2024, 13 Şubat). *İEÜ öğrencileri afet sonrası için kolları sıvadı*. "
    "https://www.nnchaber.com/ieu-ogrencileri-afet-sonrasi-icin-kollari-sivadi",
    "Özdemir, U. E. (2025). *TurkiyeAPI: Türkiye il, ilçe, mahalle ve köy verileri* (2025 veri seti) [Veri seti]. "
    "GitHub. https://github.com/ubeydeozdmr/turkiye-api",
    "Pangakis, N., & Wolken, S. (2024). Knowledge distillation in automated annotation: Supervised text classification "
    "with LLM-generated training labels. In *Proceedings of the Sixth Workshop on Natural Language Processing and "
    "Computational Social Science*. https://arxiv.org/abs/2406.17633",
    "Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., "
    "Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. "
    "(2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.",
    "Platt, J. C. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood "
    "methods. In A. J. Smola, P. Bartlett, B. Schölkopf, & D. Schuurmans (Eds.), *Advances in large margin "
    "classifiers* (pp. 61–74). MIT Press.",
    "Qwen Team. (2025). *Qwen3 technical report*. arXiv. https://arxiv.org/abs/2505.09388",
    "Salton, G., & Buckley, C. (1988). Term-weighting approaches in automatic text retrieval. *Information Processing & "
    "Management, 24*(5), 513–523.",
    "Sánchez, C., Abeliuk, A., & Poblete, B. (2025). Large language models in crisis informatics for zero and few-shot "
    "classification. *ACM Transactions on the Web, 19*(4). https://doi.org/10.1145/3736160",
    "Schweter, S. (2020). *BERTurk: BERT models for Turkish* (Version 1.0.0) [Computer software]. Zenodo. "
    "https://doi.org/10.5281/zenodo.3770924",
    "Settles, B. (2009). *Active learning literature survey* (Computer Sciences Technical Report 1648). University of "
    "Wisconsin–Madison.",
    "Shelton, T., Poorthuis, A., Graham, M., & Zook, M. (2014). Mapping the data shadows of Hurricane Sandy: Uncovering "
    "the sociospatial dimensions of 'big data'. *Geoforum, 52*, 167–179.",
    "Takvim. (2026, 23 Aralık). *Konya'da bina çöktü: 3 ölü, 10 yaralı! 6 kişi gözaltında*. "
    "https://www.takvim.com.tr/guncel/2026/12/23/canli-konyada-6-katli-bina-coktu",
    "Toraman, C., Kucukkaya, I. E., Ozcelik, O., & Sahin, U. (2023). *Tweets under the rubble: Detection of messages "
    "calling for help in earthquake disaster* (arXiv:2302.13403). arXiv. https://doi.org/10.48550/arXiv.2302.13403",
    "Turgutalp, K., Ozturk, S., Koc, N. S., vd. (2026). Impact of crush syndrome severity on clinical outcomes after the "
    "earthquakes in southeastern Türkiye. *BMC Nephrology, 27*, Article 156. https://doi.org/10.1186/s12882-026-04757-9",
    "TypeSafe AI. (2026). *Introducing System One models & Jev* [Blog yazısı]. "
    "https://typesafe.ai/blog/introducing-system-one-models-and-jev",
    "Utku, A., & Can, Ü. (2024). Machine learning based a comparative analysis for detecting tweets of earthquake "
    "victims asking for help in the 2023 Turkey-Syria earthquake. *Journal of Soft Computing and Artificial "
    "Intelligence, 4*(2), 55–62. https://doi.org/10.55195/jscai.1365639",
    "Wei, J., Wang, X., Schuurmans, D., Bosma, M., Ichter, B., Xia, F., Chi, E., Le, Q., & Zhou, D. (2022). "
    "Chain-of-thought prompting elicits reasoning in large language models. *Advances in Neural Information Processing "
    "Systems, 35*, 24824–24837.",
]
for ref in REFS:
    c.p(ref, hanging=1.27, after=4, align="left")

# ---- Ekler
c = Cursor(doc, P[50])
for i in (51, 52, 53):
    delete(P[i])
c.sub("Ek 1. Kodlar, uygulama ve ek belge")
c.p("Bütün deneyler sabit rastgele tohumlarla tekrarlanabilir; veri ve model sürümleri sabitlenmiştir. Sistemler "
    "run_*.py ve train_berturk.py, ölçümler evaluate.py ve evaluate_policy.py, simülasyon simulate.py ve paired_test.py "
    "ile yeniden üretilir; çalıştırma sırası depodaki README dosyasındadır. Kod deposu: "
    "https://github.com/brnalprn/jev-deprem. Tanıtım sitesi: https://afet-koordinasyon-demo.vercel.app (hızlı modeli "
    "bulutta çalıştıran, uydurma ekiplerle hazırlanmış bir deneme sürümüdür). Asıl uygulama "
    "internetsiz çalışır: \"python app/server.py\" komutundan sonra tarayıcıda http://localhost:8765 açılır; adrese "
    "\"?demo\" eklenirse uydurma örnek mesajlar yüklenir. Rapora sığmayan ek deneyler, etiket tanımları ve yönergeler "
    "(E1–E21) başvuru sisteminde EK BELGELER bölümüne \"Ek Belge 1. Ek deneyler ve ayrıntılı sonuçlar\" adıyla "
    "yüklenmiştir.")

# ---- EK BELGE: experiments that do not fit into the 20-page report; uploaded under EK BELGELER
ek = new_supplement()
head = ek.add_paragraph()
fmt(head, align="center", after=10)
add_text(head, "**Ek Belge 1. Ek deneyler ve ayrıntılı sonuçlar**", size=14)
c = EkCursor(ek, head)
c.p(f"Proje: {TITLE}. Bu belge, proje raporunun 20 sayfa sınırına sığmayan ek deneyleri, tabloları ve şekilleri "
    "içerir. Bütün sayılar raporla aynı sonuç dosyalarından üretilmiştir. Tablo ve şekil numaralarındaki E harfi, "
    "bu belgeye ait olduklarını gösterir.")
c.sub("E1. Kalibrasyon düzeltmesi")
c.p("Eğitimsiz kullanılan sistemlerin olasılıkları Platt (1999) ölçeklemesiyle düzeltilmiştir. Mesajlar beş parçaya "
    "bölünmüş, dört parçada öğrenilen düzeltme beşinci parçaya uygulanmıştır (5 katlı çapraz uydurma). Düzeltme, "
    "olasılığın logitine uygulanan bir eğimden ve her etiket için bir sabitten oluşur.")
t_cal = c.table("Kalibrasyon düzeltmesinin (Platt ölçeklemesi) etkisi", [
    ["Sistem", "ECE, ham", "ECE, düzeltilmiş", "Makro-F1, ham", "Makro-F1, düzeltilmiş"],
    *[[n, f(r(k)["ece"]), f(r(k, "calibrated")["ece"]), f(r(k)["macro_f1"]), f(r(k, "calibrated")["macro_f1"])]
      for n, k in [("Tipli karar modeli (eğitimsiz)", "laya_zeroshot"), ("Dil modeli, düşünmeden", "llm_qwen3-8b_nothink")]],
], [5.2, 2.3, 2.9, 2.6, 3.0])
c.p(f"Kalibrasyon düzeltmesi olasılıkları gerçekleşme oranlarına yaklaştırmıştır (Tablo {t_cal}): tipli modelde ECE "
    f"{f(r('laya_zeroshot')['ece'])} değerinden {f(r('laya_zeroshot', 'calibrated')['ece'])} değerine, dil modelinde "
    f"{f(r('llm_qwen3-8b_nothink')['ece'])} değerinden {f(r('llm_qwen3-8b_nothink', 'calibrated')['ece'])} değerine "
    "inmiştir. Ancak 0,5 eşiğindeki makro-F1 düşmüştür. Bunun nedeni, seyrek etiketlerde kalibre olasılıkların nadiren "
    "0,5'i geçmesidir. Karar eşiği, yanlış alarmın ve kaçırılan talebin maliyetine göre seçilmelidir.")

c.sub("E2. Düşünmenin etkisi")
out_n, out_t = M["llm_qwen3-8b_nothink_output"], M["llm_qwen3-8b_think_output"]
t_think = c.table(f"Aynı {N_THINK} test mesajında düşünmenin etkisi", [
    ["Sistem", "Makro-F1", "Mikro-F1", "ECE", "Süre / mesaj", "Çıktı tokeni"],
    ["Dil modeli, düşünmeden", f(r("llm_qwen3-8b_nothink", block=THINK)["macro_f1"]),
     f(r("llm_qwen3-8b_nothink", block=THINK)["micro_f1"]), f(r("llm_qwen3-8b_nothink", block=THINK)["ece"]),
     duration(S_LLM), thousands(out_n["mean_output_tokens"])],
    ["Dil modeli, düşünerek", f(r("llm_qwen3-8b_think", block=THINK)["macro_f1"]),
     f(r("llm_qwen3-8b_think", block=THINK)["micro_f1"]), f(r("llm_qwen3-8b_think", block=THINK)["ece"]),
     duration(S_THINK), thousands(out_t["mean_output_tokens"])],
    ["deprem-ml BERT (2023)", f(r("deprem_bert_2023", block=THINK)["macro_f1"]),
     f(r("deprem_bert_2023", block=THINK)["micro_f1"]), f(r("deprem_bert_2023", block=THINK)["ece"]),
     duration(S_BERT), "–"],
], [5.0, 2.0, 2.0, 1.8, 2.6, 2.6])
dm, dmi = DIFF["macro_f1"], DIFF["micro_f1"]
c.p(f"Aynı {N_THINK} mesajda dil modelinin cevaptan önce düşünmesi makro-F1 değerini "
    f"{f(r('llm_qwen3-8b_nothink', block=THINK)['macro_f1'])} değerinden {f(r('llm_qwen3-8b_think', block=THINK)['macro_f1'])} "
    f"değerine, mikro-F1 değerini {f(r('llm_qwen3-8b_nothink', block=THINK)['micro_f1'])} değerinden "
    f"{f(r('llm_qwen3-8b_think', block=THINK)['micro_f1'])} değerine çıkarmıştır (Tablo {t_think}). Eşleştirilmiş "
    f"önyüklemeye göre mikro-F1 artışı anlamlıdır (+{f(dmi[0])}; %95 GA: +{f(dmi[1], 2)}, +{f(dmi[2], 2)}); makro-F1 "
    f"artışı ise bu küçük örneklemde anlamlı değildir (+{f(dm[0])}; %95 GA: {f(dm[1], 2).replace('-', '−')}, +{f(dm[2], 2)}). Düşünme, "
    f"mesaj başına çıktı uzunluğunu {thousands(out_n['mean_output_tokens'])} tokenden "
    f"{thousands(out_t['mean_output_tokens'])} tokene, süreyi {f(S_LLM, 0)} saniyeden {f(S_THINK, 0)} saniyeye "
    f"çıkarmıştır. Düşünen dil modeli bile aynı mesajlarda deprem-ml BERT (2023) modelinin "
    f"({f(r('deprem_bert_2023', block=THINK)['macro_f1'])}) gerisinde kalmıştır.")

c.sub("E3. Çıktı biçimi hataları")
c.p("**Şema ihlali:** Dil modeli çıktısında JSON bulunmaması, etiket eksikliği ya da sayı olmayan veya 0–1 dışındaki "
    "değerler ihlal sayılmış, eksik etiketler 0 kabul edilmiştir.")
c.p(f"Dil modelinin {out_n['n']} cevabının {round(out_n['violation_rate'] * out_n['n'])}'unda "
    f"(%{f(out_n['violation_rate'] * 100, 1)}), düşünerek verdiği {out_t['n']} cevabın "
    f"{round(out_t['violation_rate'] * out_t['n'])}'ünde (%{f(out_t['violation_rate'] * 100, 1)}) en az bir etiket eksik "
    "bırakılmıştır. Tipli modellerde cevap alanı önceden tanımlandığından bu tür hata oluşmaz. Ancak bu, cevabın doğru "
    "olduğu anlamına gelmez: tipli karar modelinin bütün cevapları geçerli tipte olduğu hâlde çoğu yanlıştır.")

c.sub("E4. Etiket sayısı deneyi")
c.p("Küçük modelin kaç insan etiketine ihtiyaç duyduğunu ölçmek için TF-IDF + lojistik regresyon modeli 25'ten "
    "6.857'ye kadar dokuz farklı sayıda etiketli mesajla eğitilmiştir. Etiketsiz metin kolay bulunduğu için TF-IDF "
    "sözlüğü tüm eğitim metinlerinden çıkarılmıştır. Az veriyle seyrek etiketlerin hiç tahmin edilmemesini önlemek için "
    "sınıf ağırlıkları dengelenmiş, 6.857'den küçük her sayı üç farklı rastgele örneklemle tekrarlanmıştır.")
f_lc = c.figure(RES / "fig_etiket_egrisi.png", "Küçük modelin insan etiketli mesaj sayısına göre makro-F1 değeri (gölge: üç "
         "tekrarın en düşük ve en yüksek değeri) ve eğitimsiz sistemlerin düzeyi")
t_lc = c.table("Etiketli mesaj sayısına göre küçük modelin makro-F1 değeri (dengeli sınıf ağırlığı)", [
    ["Etiketli mesaj", f"Makro-F1, {N_H2H} mesaj", "Makro-F1, tüm test"],
    *[[thousands(n), f(float(np.mean(LC[n]["macro_f1_h2h"]))), f(float(np.mean(LC[n]["macro_f1_full_test"])))]
      for n in sorted(LC)],
], [4.0, 4.0, 4.0], left_cols=())
c.p(f"Şekil {f_lc} ve Tablo {t_lc}'te görüldüğü gibi küçük model 400 etiketle {f(lc[400], 2)}, 800 etiketle {f(lc[800], 2)}, "
    f"1.600 etiketle {f(lc[1600], 2)} makro-F1 değerine ulaşmıştır. Tipli karar modelini yaklaşık 250, dil modelini ise "
    "800 ile 1.600 arasında etiketle geçmektedir. Bütün eğitim kümesiyle (6.857 mesaj) dengeli ağırlıklı model aynı "
    f"{N_H2H} mesajda {f(lc[6857], 2)}, bütün test kümesinde {f(float(np.mean(LC[6857]['macro_f1_full_test'])), 2)} "
    "makro-F1 elde etmiştir. Raporun ana TF-IDF modelinde ise sınıf ağırlığı kullanılmamıştır. Dengeli ağırlık 0,5 "
    f"eşiğinde doğrulama kümesindeki makro-F1 değerini {f(CW['None']['0.5']['val_macro'])} değerinden "
    f"{f(CW['balanced']['0.5']['val_macro'])} değerine çıkarmaktadır; ancak uygulamadaki maliyete dayalı eşiklerle iki "
    f"model doğrulama kümesinde aynı düzeydedir ({f(CW['None']['cost']['val_macro'])} ve "
    f"{f(CW['balanced']['cost']['val_macro'])}; test kümesinde {f(CW['None']['cost']['test_macro'])} ve "
    f"{f(CW['balanced']['cost']['test_macro'])}), kaçırılan kurtarma talebi ({CW['None']['cost']['missed_rescue']} ve "
    f"{CW['balanced']['cost']['missed_rescue']}) ve kalibrasyon hatası da benzerdir. Bu yüzden ana model "
    "değiştirilmemiştir.")

c.sub("E5. Tipli karar modelinin ince ayarı ve dil modelinden damıtma")
c.p("Tipli karar modelinin göreve özel veriyle başarısını ölçmek için model, eğitim kümesinin insan etiketleriyle bir "
    "tur eğitilmiştir (ince ayar). Kayıp fonksiyonu olarak uygun bir skorlama kuralı olan log skoru kullanılmış, "
    "modelin \"harekete geç / insana devret\" katmanı da kendi hatalarını işaretleyecek şekilde birlikte eğitilmiştir. "
    "Kelime tablosu dondurulmuş, diğer ağırlıklar güncellenmiştir. Sıcaklık (1 parametre, bulunan değer "
    f"{f(COLAB['laya_ft_human']['temperature'], 2)}) ve etiket eşikleri doğrulama kümesinde seçilmiştir.")
c.p(f"Damıtma deneyinde dil modeli {thousands(TEACH['n_train_labelled'])} eğitim mesajını etiketlemiştir. Bunların "
    f"{thousands(TEACH['n_train_labelled'] * 0.9)}'ü öğrenci modellerin eğitiminde, {thousands(TEACH['n_train_labelled'] * 0.1)}'ü "
    "sıcaklık ve eşik seçiminde kullanılmıştır. Öğrenci modeller dil modelinin olasılıklarıyla (yumuşak etiket) eğitilmiştir: "
    "TF-IDF modelinde her mesaj bir kez \"var\" etiketiyle olasılık ağırlığında, bir kez \"yok\" etiketiyle kalan "
    "ağırlıkta kullanılmış, tipli karar modelinde ise olasılıklar doğrudan hedef alınmıştır. Bu senaryoda hiç insan etiketi "
    "kullanılmamıştır. Karşılaştırma için aynı mesajlarla insan etiketiyle eğitilmiş bir TF-IDF modeli de kurulmuştur. "
    "Öğretmen dil modeli bulut ortamında yerel deneyle aynı model ve yönergeyle çalıştırılmış; aynı 150 test mesajında "
    f"{f(TEACH['h2h_on_colab']['macro_f1'])} makro-F1 alarak yerel ölçümle ({f(r('llm_qwen3-8b_nothink')['macro_f1'])}) "
    "yakın sonuç vermiştir; ancak eksik etiketli cevap oranı bulutta daha yüksektir "
    f"(%{f(TEACH['violation_rate'] * 100, 1)}'ye karşı %{f(M['llm_qwen3-8b_nothink_output']['violation_rate'] * 100, 1)}). "
    f"Öğretmenin eğitim mesajlarındaki etiketleri insan etiketleriyle "
    f"{f(TEACH['agreement_with_humans_on_train_macro_f1'])} makro-F1 düzeyinde örtüşmüş, cevaplarının "
    f"%{f(TEACH['violation_rate'] * 100, 1)}'sinde en az bir etiket eksik kalmıştır.")
c.p("**Ayarlı eşik:** İnce ayar ve damıtma modellerinde her etiketin karar eşiği yalnızca eğitim verisinden "
    "seçilmiştir: ince ayarda doğrulama kümesinden, damıtmada öğretmen etiketli mesajların %10'undan. Test verisi eşik "
    "seçiminde kullanılmamış, bu sonuçlar 0,5 eşiğindeki sonuçlarla birlikte ayrıca raporlanmıştır.")


t_ft = c.table(f"İnce ayar ve damıtma sonuçları (makro-F1; ECE {N_H2H} mesajda)", [
    ["Sistem", "İnsan etiketi", f"{N_H2H} mesaj, 0,5 eşik", f"{N_H2H} mesaj, ayarlı eşik", "Tüm test, 0,5 eşik",
     "Tüm test, ayarlı eşik", "ECE"],
    *[[n, lab, f(r(k)["macro_f1"]), tuned(k), full(k), full_tuned(k), f(r(k)["ece"])] for n, k, lab in [
        ("Tipli karar modeli, eğitimsiz", "laya_zeroshot", "0"),
        ("Tipli karar modeli + insan etiketi (ince ayar)", "laya_ft_human", "6.857"),
        ("TF-IDF + insan etiketi (aynı 2.700 mesaj)", "tfidf_human_same_msgs", "2.700"),
        ("Dil modeli (öğretmen, yerel ölçüm)", "llm_qwen3-8b_nothink", "0"),
        ("TF-IDF + dil modeli etiketi (damıtma)", "tfidf_llm_soft", "0"),
        ("Tipli karar modeli + dil modeli etiketi", "laya_ft_llm", "0")]],
], [5.0, 1.7, 2.0, 2.0, 1.9, 1.9, 1.5], size=9)
fe, fv, sv, lh = PAIR["finetune_effect"], PAIR["finetuned_typed_vs_tfidf"], PAIR["student_vs_teacher"], PAIR[
    "llm_labels_vs_human_labels"]


c.p(f"İnce ayar tipli karar modelini tamamen değiştirmiştir (Tablo {t_ft}; raporda Şekil 2). Makro-F1 değeri "
    f"{f(r('laya_zeroshot')['macro_f1'])} değerinden {f(r('laya_ft_human')['macro_f1'])} değerine, eğitim verisinden "
    f"seçilen eşiklerle {tuned('laya_ft_human')} değerine çıkmıştır (eşleştirilmiş fark {ci(fe)}). ECE ise "
    f"{f(r('laya_zeroshot')['ece'])} değerinden {f(r('laya_ft_human')['ece'])} değerine inmiş; model tüm test kümesinde "
    f"{full('laya_ft_human', 'ece')} ile bütün sistemler içinde kalibrasyon hatası en düşük model olmuştur. İnce ayarlı model aynı "
    f"mesajlarda, ayarlı eşikle ({tuned('laya_ft_human')}), 0,5 eşikli TF-IDF modelinden ({f(r('tfidf_lr')['macro_f1'])}) "
    f"anlamlı biçimde farklı değildir (fark {ci(fv)}), ancak BERT modellerinin gerisindedir. "
    "\"Harekete geç / insana devret\" katmanı da artık doğru ve yanlış kararları ayırabilmektedir (AUROC "
    f"{f(ACT_FT['auroc_act_prob_vs_correct'], 2)}); ne var ki bu, kalibre olasılığın kendisinden elde edilen güvenle "
    f"(AUROC {f(ACT_FT['auroc_confidence_vs_correct'], 2)}) benzerdir.")
c.p("Damıtmada, hiç insan etiketi kullanılmadan dil modelinin etiketleriyle eğitilen TF-IDF modeli, eşikler öğretmen "
    f"etiketlerinden seçildiğinde {tuned('tfidf_llm_soft')} makro-F1 elde etmiştir. Bu değer aynı dil modelinin yerel "
    f"ölçümünden ({f(r('llm_qwen3-8b_nothink')['macro_f1'])}; bulutta {f(TEACH['h2h_on_colab']['macro_f1'])}) "
    f"istatistiksel olarak anlamlı biçimde farklı değildir (fark {ci(sv)}); üstelik mesaj "
    f"başına {duration(S_LLM)} yerine {duration(S_TFIDF)} sürmektedir. Aynı 2.700 mesaj insan etiketleriyle "
    f"kullanıldığında başarı {f(r('tfidf_human_same_msgs')['macro_f1'])} değerine çıkmaktadır; insan etiketlerinin katkısı "
    f"anlamlıdır (dil modeli etiketi ile insan etiketi farkı {ci(lh)}). Dil modeli etiketleriyle eğitilen tipli karar "
    f"modeli ise {tuned('laya_ft_llm')} değerinde kalmıştır. Öğretmenin cevaplarının bir kısmında etiket eksik olması "
    "bu öğrencinin eğitim verisini gürültülü hâle getirmiş olabilir.")

c.sub("E6. Bütün sistemlerde kapsam–hata eğrisi")
c.p("Bir mesajın güveni, 11 karar içinden en belirsiz olanın güveni kabul edilmiştir. Mesajlar en güvenilirden "
    "başlanarak otomatik işlendiğinde, otomatik işlenenler içinde en az bir etiketi yanlış olan mesajların oranı "
    "hesaplanmıştır. Örneğin %80 kapsam, mesajların en belirsiz %20'sinin insana yönlendirildiği durumdur. Eğitimsiz "
    "tipli karar modelinde güven ile doğruluk arasında ters bir ilişki vardır: güven skorunun doğru ve yanlış kararları "
    f"ayırma başarısı (AUROC) {f(act['auroc_confidence_vs_correct'], 2)}'tür. Modelin kendi \"harekete geç / insana "
    f"devret\" katmanı bütün kararlarda \"harekete geç\" demiştir (ortalama olasılık {f(act['mean_act_prob'], 2)}).")
f_rc = c.figure(RES / "fig_kapsam_hata.png", "En belirsiz mesajlar insana yönlendirildiğinde otomatik işlenen mesajlardaki "
         "hata oranı")
c.p(f"Şekil {f_rc}, aynı {N_H2H} test mesajında ve 0,5 eşiğinde, en az emin olunan mesajlar insana yönlendirildiğinde "
    "otomatik işlenen mesajlardaki hata oranını göstermektedir. Mesajların %20'si insana yönlendirildiğinde (%80 kapsam) hatalı mesaj oranı bu projede eğitilen BERTurk modelinde "
    f"{f(r('berturk_own')['error_at_80pct'], 2)}, 2023 BERT modelinde {f(r('deprem_bert_2023')['error_at_80pct'], 2)}, TF-IDF modelinde {f(r('tfidf_lr')['error_at_80pct'], 2)}, dil "
    f"modelinde {f(r('llm_qwen3-8b_nothink')['error_at_80pct'], 2)} ve tipli karar modelinde "
    f"{f(r('laya_zeroshot')['error_at_80pct'], 2)} olmuştur. Kalibre modellerde insana yönlendirme hatayı belirgin "
    "biçimde azaltırken tipli karar modelinde neredeyse hiç azaltmamaktadır.")

c.sub("E7. Etiket tanımları")
c.p("Eğitimsiz sistemlere verilen etiket tanımlarının Türkçesi aşağıdadır. Tipli karar modeline ve dil modeline aynı "
    "tanımların İngilizcesi verilmiştir; tipli modele her etiket için \"Does this earthquake message say that "
    f"<tanım>?\" sorusu sorulmuştur (Tablo {EkCursor.label}{EkCursor.tab + 1}).")
c.table("Etiket tanımları", [["Etiket", "Tanım"], *[[names[l], DESCRIPTIONS_TR[l]] for l in LABELS]],
        [4.0, 12.0], left_cols=(0, 1))
c.sub("E8. Dil modeline verilen yönerge")
c.p("Aşağıdaki yönergede <etiket listesi> yerine E7'deki 11 etiketin adı ve İngilizce tanımı yer alır. Mesajın kendisi "
    "ayrı bir kullanıcı mesajı olarak verilmiştir.")
c.p("You are a disaster-response triage classifier. Read a Turkish message posted after the 2023 earthquakes in "
    "Turkey. For every label, give the probability (0 to 1) that the label applies. Labels can co-occur. 'Alakasiz' "
    "means the message is not an aid request. Labels: <etiket listesi>. Answer with one JSON object only, mapping every "
    "label name above to a number between 0 and 1.", mono=True, size=9, indent=0.63, align="left")
c.p("Örnekli yönergede aynı içerik Türkçe verilmiş, etiket tanımları E7'deki Türkçe tanımlardır. Yönergeden sonra "
    "eğitim kümesinden seçilen 12 mesaj, her biri kendi doğru cevabıyla (etiket adı → 0 ya da 1) birer örnek konuşma "
    "olarak eklenmiştir: her etiketten yalnız o etiketi taşıyan bir mesaj ve kurtarma ile arama ekipmanı etiketlerini "
    "birlikte taşıyan bir mesaj. Mesajlar 40–200 karakter arasındakilerden sabit bir rastgele tohumla seçilmiştir; "
    "gerçek mesaj oldukları için burada gösterilmemiştir (run_llm_fewshot.py). Bu sürümde mesaj başına süre ortanca "
    f"{duration(sec('llm_qwen3-8b_fewshot/test_small'))} olmuş, "
    + ("hiçbir cevapta etiket eksik kalmamıştır." if M['llm_qwen3-8b_fewshot_output']['violation_rate'] == 0 else
       f"cevapların %{f(M['llm_qwen3-8b_fewshot_output']['violation_rate'] * 100, 1)} kadarında en az bir etiket eksik kalmıştır."))
c.sub("E9. Tipli karar modelinin soru biçimi seçimi")
c.p(f"Soru biçimleri doğrulama kümesindeki 100 mesajda karşılaştırılmış, en yüksek makro-AUROC'u veren biçim "
    f"seçilmiştir (Tablo {EkCursor.label}{EkCursor.tab + 1}).")
c.table("Doğrulama kümesindeki 100 mesajda soru biçimlerinin makro-AUROC değeri", [
    ["Soru biçimi", "Makro-AUROC"],
    ["İngilizce, evet/hayır (seçildi)", f(VARIANTS["noul_en"])],
    ["İngilizce, iki seçenek (A: hayır, B: evet)", f(VARIANTS["choice_en"])],
    ["Türkçe, evet/hayır", f(VARIANTS["noul_tr"])],
    ["Türkçe, iki seçenek (A: hayır, B: evet)", f(VARIANTS["choice_tr"])],
], [10.0, 4.0])

c.sub("E10. Etiket bazında hatalar")
c.p(f"Raporun Hata analizi bölümündeki etiket bazında sonuçlar Tablo {EkCursor.label}{EkCursor.tab + 1}'de verilmiştir.")
t_err_ek = c.table("Etiket bazında hatalar (bütün test kümesi, uygulamadaki eşikler)", [
    ["Etiket", "Test örneği", "F1, TF-IDF", "F1, BERTurk", "BERTurk yanlış alarm", "BERTurk kaçırma"],
    *[[names_short[l], thousands(EB["per_label"][l]["n"]), f(ET["per_label"][l]["f1"], 2), f(EB["per_label"][l]["f1"], 2),
       str(EB["per_label"][l]["false_alarms"]), str(EB["per_label"][l]["missed"])] for l in LABELS],
], [4.0, 2.2, 2.2, 2.4, 2.8, 2.6], size=9.5)

c.p(f"BERTurk modelinde en az bir etiketi yanlış olan mesajların (%{f(EB['share_wrong'] * 100, 1)}) çoğunda hata fazladan "
    f"işaretlenen etikettir (yalnız fazladan %{f(EB['share_only_extra'] * 100, 1)}, yalnız eksik "
    f"%{f(EB['share_only_missing'] * 100, 1)}, ikisi birden %{f(EB['share_both'] * 100, 1)}). En sık hata, veri "
    f"setinde alakasız etiketli bir mesajın kurtarma talebi olarak işaretlenmesidir ({irr_to_rescue_b} mesaj; TF-IDF "
    f"modelinde {irr_to_rescue_t}); bu gruptan rastgele seçilen 8 mesajın 7'si yalnızca bir adres ya da açık bir "
    "ihtiyaç belirtmeyen bir ifade içerir. Düşük kurtarma eşiği (0,10) bu mesajları bilinçli olarak kurtarma adayı "
    "yapar; enkaz altında kalmış olabilecek birini bildiren bir mesajda bu davranış istenen yöndedir. Kurtarma ve "
    "alakasız dışında en çok hata arama ekipmanındadır: kaçırılan taleplerin bir kısmında ekipman adı geçmez, yalnızca "
    "\"enkazda ses var, acil ekip lazım\" denir; en düşük F1 değerleri alakasız, arama ekipmanı ve lojistik "
    "etiketlerindedir (Ek Belge 1, E10). Etiketler üç gönüllünün çoğunluk oyudur: test mesajlarının "
    f"%{f(PB['annotator_agreement']['share_messages_split_vote'] * 100, 1)}'inde en az bir etiket 2'ye 1 oyla "
    f"verilmiştir; BERTurk bu mesajların %{f(PB['annotator_agreement']['error_rate_split_vote'] * 100, 1)}'sinde, "
    f"oybirliğiyle etiketlenenlerin %{f(PB['annotator_agreement']['error_rate_unanimous'] * 100, 1)}'sinde "
    f"yanılmakta, hatalarının %{f(PB['annotator_agreement']['share_of_errors_on_split_vote'] * 100, 0)}'ü bu grupta "
    "toplanmaktadır. Hataların önemli bölümü etiketleyicilerin de anlaşamadığı mesajlarda toplandığından, gerçek "
    "kullanımda etiket tanımları gönüllülerle birlikte netleştirilmelidir.")

c.sub("E11. Kalibrasyon eğrileri")
c.figure(RES / "fig_kalibrasyon.png", "Kalibrasyon eğrileri (aynı 150 test mesajı): yatay eksen modelin verdiği "
         "olasılık, dikey eksen o olasılıktaki kararların gerçekleşme oranı; kesikli çizgi mükemmel kalibrasyonu "
         "gösterir", width=16)

c.sub("E12. Gerçek etiketleme sırasıyla simülasyon")
c.p("Ana simülasyonda mesajlar rastgele sırayla akmıştır. Bu ek denemede akış, mesajların 2023'te gönüllülerce "
    "etiketlendiği sırayla (veri setindeki etiketleme zamanı) çalıştırılmıştır. Bu sırada belirsizleri düzeltme ve "
    "güncelleme yok stratejileri rastgele bir seçim içermediğinden birer kez, rastgele düzeltme ise üç farklı rastgele "
    "seçimle çalıştırılmıştır. Bu sıra mesajların paylaşılma sırası değildir, ancak etiket dağılımının akış boyunca "
    "değiştiği gerçek bir sıradır.")
c.figure(RES / "fig_zaman_sirasi.png", "Gerçek etiketleme sırasıyla simülasyon (%20 kapasite): solda turlara göre kurtarma "
         "talebi payı, sağda test kümesinde makro-F1", width=16)
t_time = c.table("Gerçek etiketleme sırasında son turdan sonraki makro-F1 ve belirsizleri düzeltme ile rastgele "
                 "düzeltme farkı (2.000 tekrarlı eşleştirilmiş önyükleme)", [
    ["Kapasite", "Belirsizleri düzelt", "Rastgele düzelt", "Güncelleme yok", "Fark [%95 GA]"],
    *[[f"%{int(cap * 100)}", f(SIMT[f'uncertain/{cap}']['macro_f1_end']), f(SIMT[f'random/{cap}']['macro_f1_end']),
       f(SIMT[f'fixed/{cap}']['macro_f1_end']), ci_cell(SIMP[f'time:uncertain-random/{cap}']['final'])]
      for cap in (0.1, 0.2, 0.4)],
], [2.2, 3.0, 3.0, 3.0, 4.6])
c.p(f"Belirsizleri düzeltmenin üstünlüğü gerçek sırada da her kapasitede görülmüştür (Tablo {t_time}). Fark %10 "
    "kapasitede ana simülasyondakine yakın, %40 kapasitede biraz daha büyüktür.")

c.sub("E13. Yerel ağ ve ekip atama")
c.p("Uygulama yerel ağ seçeneğiyle başlatıldığında dizüstünün kendi Wi-Fi ağında (internet olmadan) da açılır. Bu ağa "
    "bağlanan telefonlar yalnız iki sayfaya erişebilir: talep formu ve saha ekibi sayfası. Mesaj panosu, düzeltmeler ve "
    "ekip yönetimi yalnız koordinatörün bilgisayarından açılır; başka cihazlardan gelen bu tür istekler reddedilir. "
    "Formdan gelen talepler panodaki gelen kutusuna düşer.")
c.p("Ekip atama bölümünde koordinatör ekipleri il, ilçe, mahalle, beceri (arama-kurtarma, iş makinesi ve ekipman, sağlık, "
    "lojistik, araç) ve aynı anda üstlenebilecekleri görev sayısıyla kaydeder. İhtiyacı belli olan her talep (otomatik "
    "karar ya da gönüllünün onayladığı düzeltme) bir görev olur. Görevin gerektirdiği beceri talepteki en acil ihtiyaca "
    "göre belirlenir: kurtarma için arama-kurtarma, sağlık için sağlık ekibi, su, gıda ve barınma için lojistik. Görevler "
    "öncelik sırasıyla ele alınır ve her biri için bu beceriye sahip, boşta olan en yakın ekip önerilir: önce aynı "
    "mahalle, sonra aynı posta bölgesi (PTT bir posta kodunu komşu mahallelerden oluşan bir gruba verir; Antakya'da "
    "31030 Akevler, Cebrail, Ekinci ve Odabaşı dahil on mahalleyi kapsar), sonra aynı ilçe ve aynı il, eşitlikte açık "
    "görevi en az olan ekip. Uygun ekip yoksa görev bekler. Öneri koordinatör onaylamadan "
    "ekibe gitmez; koordinatör bir öneriyi reddederse aynı ekip o görev için yeniden önerilmez. Saha ekibi telefonda kendi "
    "koduyla yalnız kendi görevlerini görür (nereden, nereye, ne yapılacak, mesaj) ve \"yola çıktık\", \"ek ekip lazım\", "
    "\"tamamlandı\" diye durum bildirir.")
c.figure(RES / "fig_ekip_atama.png", "Ekip atama: solda koordinatör ekranının Ekipler sekmesi (önerilen görevler ve ekipler), "
         "sağda saha ekibinin telefondan gördüğü görev sayfası (uydurma mesajlar ve ekipler)", width=16)
c.p("Atama mantığı uydurma ekip ve taleplerden oluşan bir senaryoyla sınanmıştır (check_dispatch.py): kurtarma "
    "talepleri aynı mahalledeki, o yoksa aynı posta bölgesindeki arama-kurtarma ekiplerine önerilmiş, kapasitesi dolan ekibe yeni görev önerilmemiş, görevini tamamlayan ekip bekleyen "
    "göreve önerilmiş; başka bir ekibin koduyla ya da yerel ağdan yapılan koordinatör işlemleri reddedilmiştir. Sistem "
    "gerçek ekiplerle denenmemiştir. Mahalleler arasındaki gerçek uzaklık bilinmez, yakınlık posta koduyla "
    "kestirilir; çevrim dışı harita, mesafe ve yol tarifi yoktur. Telefon "
    "numaraları ekranda gizlendiği için ekiplere iletilmez; talep sahibine geri dönüş koordinatör üzerinden yapılır.")

c.p(f"Konum bulma (app/location.py): test kümesindeki {LOC['n_test_rescue']} kurtarma talebinin {inde(LCOV['province'])} il, "
    f"{inde(LCOV['district'])} ilçe, {inde(LCOV['neighbourhood'])} mahalle bulunmuştur (yalnız deprem bölgesindeki 11 "
    f"ili tanıyan ilk sürümde il %{f(LV1['province'] * 100, 1)}, ilçe %{f(LV1['district'] * 100, 1)}). Kurallar "
    "yazıldıktan sonra doğrulama kümesinden rastgele seçilen 100 kurtarma talebi, insan yerine bir Üretken Yapay Zekâ (ÜYZ) oturumunda "
    f"okunmuştur: il {LV['province'].get('correct', 0)}, ilçe {LV['district'].get('correct', 0)} talepte doğrudur "
    f"(ilçe adı geçmeyen {LV['district'].get('correct_none', 0)} talepte ilçe verilmemiş, "
    f"{LV['district'].get('missed', 0)} talepte eksik); mahalle {LV['neighbourhood'].get('correct', 0)} talepte doğru, "
    f"{LV['neighbourhood'].get('wrong', 0)} talepte yanlış, {LV['neighbourhood'].get('missed', 0)} talepte eksiktir. Bu "
    "bir insan değerlendirmesinin yerini tutmaz.")

c.sub("E14. Etiketlerin dağılımı")
c.table("Etiketlerin eğitim ve test kümelerindeki mesaj sayıları (eğitim sütunu doğrulama kümesi dahil 8.112 mesajlık "
        "sürümdür; bir mesaj birden fazla etiket taşıyabilir)",
        LABEL_ROWS, [4.6, 1.7, 1.7, 4.6, 1.7, 1.7], left_cols=(0, 3))

c.sub("E15. İhtiyacın büyüklüğü ve gecikme ipuçları")
c.p("Bu bölüm raporun Amaç ve Bulgular bölümlerindeki sayıların dayandığı ölçümleri verir (check_need.py). Önce dış "
    "kaynaklardaki büyüklükler, sonra mesajlardan kurallarla sayılan gecikme ipuçları gelir. Mesajlardaki ipuçları "
    "yazanın beyanıdır. Bir ÜYZ oturumu her ipucundan rastgele seçilen 40 talebi (toplam 200) okuyup ipucunun "
    "söylendiği gibi okunup okunmadığına bakmıştır; bu bir insan denetimi değildir, aynı örnekler öğrenci tarafından "
    "yeniden okunabilir (README).")
c.table("İhtiyacın büyüklüğü: dış kaynaklardaki sayılar", [
    ["Büyüklük", "Değer", "Kaynak"],
    ["Etkilenen 11 ilin nüfusu", f"{f(POP11 / 1e6, 2)} milyon", "Özdemir (2025), 2025 veri seti"],
    ["Can kaybı; yaralı (20 Mart 2023)", "50.096; 107.204", "Anadolu Ajansı (2023)"],
    ["Arama-kurtarma yapılan yıkık yapı", "26.032", "Anadolu Ajansı (2023)"],
    ["Depremle ilgili paylaşım, 6–7 Şubat", "51,98 milyon (559.060 kullanıcı); \"yardım\" 21,4 milyon, \"enkaz altı\" "
     "18,4 milyon", "Habertürk (2023), Adba Analytics verisi"],
    ["Ezilme sendromlu 962 hastada enkazda kalma süresi (45 merkez)", "Ortanca 10 saat (hafif–orta; çeyrekler 6–33), "
     "18 saat (ağır–kritik; 8–40)", "Turgutalp vd. (2026)"],
    ["Bölgedeki 8.900 baz istasyonu", "1.400'den fazlası çalışamaz hâle gelmiş; 11 Şubat'ta %90'ı hizmette",
     "m-TOD (2023)"],
    ["Ekiplerin ulaşması", "Hatay'a ilk giden ekipten 24 saat sonra İstanbul ekipleri gelmiş; etki analizi tam "
     "yapılamamış", "Kozyel ve Köymen (2025), 26 görüşme"],
], [4.6, 6.4, 4.6], size=9, left_cols=(0, 1, 2))
NR = NEED["rescue_requests"]
NC = NEED["check"]
c.table(f"Mesajlardaki gecikme ipuçları ({thousands(NR)} kurtarma talebinde; benzer kopyalar birleştirilmiş)", [
    ["İpucu", "Talep", "Pay (%)", "Okunan 40 talepte yanlış / tartışmalı"],
    ["Ne kadar beklediği yazılı (\"4 gündür\", \"91 saattir\")", NW["n"], pc(NW["share"], 1),
     f"{NC['wrong']['waited']} / {NC['borderline']['waited']}"],
    ["Ekip ya da yardım gelmemiş (\"ekip yok\", \"yardım gitmemiş\")", NEED["team"]["gelmedi"], pc(NT["gelmedi"], 1),
     f"{NC['wrong']['gelmedi']} / {NC['borderline']['gelmedi']}"],
    ["Ekip gelip çalışmayı bırakmış (\"çalışmayı bırakmışlar\")", NEED["team"]["yarida"], pc(NT["yarida"], 1),
     f"{NC['wrong']['yarida']} / {NC['borderline']['yarida']}"],
    ["Ekip ya da makine yetersiz (\"ekip yetersiz\")", NEED["team"]["yetersiz"], pc(NT["yetersiz"], 1),
     f"{NC['wrong']['yetersiz']} / {NC['borderline']['yetersiz']}"],
    ["Yaşam belirtisi (ses, ısı, nefes, telefon)", NL["n"], pc(NL["share"], 1),
     f"{NC['wrong']['alive']} / {NC['borderline']['alive']}"],
], [7.2, 1.6, 1.8, 5.0], size=9, left_cols=(0,))
c.p(f"Yazılı bekleme süreleri ({NW['n']} talep): ortanca {f(NW['median_hours'], 0)} saat, çeyrekler "
    f"{f(NW['q1_hours'], 0)} ve {f(NW['q3_hours'], 0)} saat, en uzun {f(NW['max_hours'], 0)} saat; "
    f"%{pc(NW['stated_in_days'])}{sfx(pc(NW['stated_in_days']), 'poss')} gün olarak yazıldığı için değerler 96 ve 120 saatte "
    f"toplanır. Süreler gönderenin yuvarlamasıdır. Mesajların kendi yazdığı gün incelendiğinde ({NS['n']} talep) "
    f"{NS['by_day']['10']} tanesi 10 Şubat'a, {NS['by_day']['12']} tanesi 12 Şubat'a aittir; 10 Şubat, depremden "
    f"yaklaşık 100 saat sonradır ve ortanca bekleme süresiyle uyumludur. Etiketler depremden "
    f"{f(NEED['labelled_after_quake_days']['min'], 1)}–{f(NEED['labelled_after_quake_days']['max'], 1)} gün sonra "
    f"(ortanca {f(NEED['labelled_after_quake_days']['median'], 1)}) verilmiştir; yani etiketleme mesajların yazılmasından "
    "günler sonra yapılmış ve ihtiyacın o anki büyüklüğünü değil, birikmiş mesajları görmüştür. Kuralların okuma "
    "örneğindeki tartışmalı durumlar: \"ekip var ama araç yok\" gibi bir mesajın \"gelmedi\" sayılması, \"ekip bir kez "
    "geldi, sonra gelmedi\" gibi bir mesajın ayrımı; yanlış durum: \"ilk gün ekip gitmiş\" (ekip gitmiş, yarıda "
    "bırakmamış) mesajının \"yarıda\" sayılması.")

c.sub("E16. Sessizlik radarı")
c.p(f"Radar (app/silence.py) her talepte bulunan il, ilçe ve mahalleyi sayar. Bir ilçenin mahalle ve köylerine, ilçeden "
    "gelen mesaj sayısı nüfuslarıyla orantılı dağıtılarak beklenen mesaj sayısı verilir; beklenen sayısı en az 3 olduğu "
    "hâlde hiç mesaj gelmeyen yer \"sessiz\" sayılır ve beklenen sayıya göre sıralanır (en az 10 mesaj gelmiş ilçeler "
    "taranır). Bir ilçe, ili içindeki nüfus payına göre beklenen sayının dörtte birinden az talep gönderiyorsa "
    "(beklenen en az 5) \"az duyulan\" sayılır; en az 20 talep gelen iller değerlendirilir. Aynı ada sahip iki yer "
    "(50.437 yerin 244'ü) bir sayılır. Hesap ihtiyaç bildiren "
    f"{thousands(SIL['need_requests'])} talep üzerinden yapılmıştır; kurtarma taleplerinin "
    f"%{pc(SIL['located']['neighbourhood'], 1)}{sfx(pc(SIL['located']['neighbourhood'], 1), 'poss')} mahalleye yerleştirilebilmiştir, "
    "yerleştirilemeyenler yüzünden bazı yerler gerçekte olduğundan sessiz görünür.")
c.table("Kurtarma taleplerinin illere dağılımı ile yıkık yapı payı (yıkık yapı payı: Ağın Gözükızıl ve Tezcan, 2024)", [
    ["İl", "Talep payı (%)", "Yıkık yapı payı (%)", "Oran"],
    *[[row["il"] if row["il"] != "diğer" else "Diğer iller", pc(row["talep_payi"], 1), pc(row["agirlik_payi"], 1),
       f(row["oran"], 2)] for row in SIL["balance"]["rows"]],
], [4.6, 3.4, 3.8, 2.2], size=9, left_cols=(0,))
HD = SIL["hatay_districts"]
c.table("Hatay'ın ilçelerinde kurtarma talebi ve nüfus payı", [
    ["İlçe", "Talep", "Talep payı (%)", "Nüfus payı (%)"],
    *[[d["ilce"], d["talep"], pc(d["talep_payi"], 1), pc(d["nufus_payi"], 1)] for d in HD[:6]],
    [f"Diğer {len(HD) - 6} ilçe", sum(d["talep"] for d in HD[6:]), pc(sum(d["talep_payi"] for d in HD[6:]), 1),
     pc(sum(d["nufus_payi"] for d in HD[6:]), 1)],
], [4.6, 2.4, 3.4, 3.4], size=9, left_cols=(0,))
c.table("Mahalle ve köylerin duyulma durumu (ihtiyaç bildiren talepler)", [
    ["İl", "Talep", "Mahalle ve köy", "Mesaj gelen", "Nüfusun duyulan payı (%)", "Mesajların ilk 5 mahalleden payı (%)"],
    *[[il, v["talep"], v["mahalle_toplam"], v["mahalle_duyulan"], pc(v["nufus_duyulan"], 1), pc(v["ilk5_pay"], 1)]
      for il, v in SIL["provinces"].items()],
], [2.8, 1.6, 2.4, 2.2, 3.0, 3.6], size=9, left_cols=(0,))
c.table("Radarın ilk 8 sessiz yeri (nüfusa göre beklenen mesaj sayısına göre)", [
    ["Mahalle ya da köy", "İlçe, il", "Nüfus", "Beklenen mesaj"],
    *[[x["mahalle"], f"{x['ilce']}, {x['il']}", thousands(x["nufus"]), f(x["beklenen"], 1)]
      for x in SIL["silent_places"][:8]],
], [5.2, 4.6, 2.2, 2.8], size=9, left_cols=(0, 1))
c.table("Az duyulan ilçeler (ilk 6; beklenen sayı yalnız nüfusa dayanır)", [
    ["İlçe", "İl", "Talep", "Beklenen"],
    *[[x["ilce"], x["il"], x["talep"], f(x["beklenen"], 0)] for x in SIL["under_heard_districts"][:6]],
], [3.6, 3.6, 2.4, 2.4], size=9, left_cols=(0, 1))
c.p(f"Kararlılık: mesajlar {STB['splits']} kez rastgele iki yarıya bölünmüştür. Radarın bir yarıda listelediği "
    f"yerlerin diğer yarıda da sessiz kalma oranı %{pc(STB['listed_still_silent'], 1)}, mesajlar ilçe içinde nüfusla "
    f"orantılı gelseydi beklenen oran (Poisson, e üzeri eksi beklenen) %{pc(STB['listed_if_proportional'], 1)}'dir; ilk 20 "
    f"yer için %{pc(STB['top20_still_silent'], 1)} ve %{pc(STB['top20_if_proportional'], 2)}. Bir yarıda mesajı gelen "
    f"yerlerin %{pc(STB['heard_in_a_silent_in_b'], 1)}{sfx(pc(STB['heard_in_a_silent_in_b'], 1), 'poss')} diğer yarıda "
    f"sessizdir; bir yarıda sessiz olanların %{pc(STB['silent_in_both'], 1)}{sfx(pc(STB['silent_in_both'], 1), 'poss')} diğerinde de "
    "sessizdir, ancak bu sayıyı küçük yerler şişirir; asıl ölçü yukarıdaki beklenen sayısı en az 3 olan yerlerdir. İlk 20 "
    f"sessiz yer {thousands(SC['population'])} kişilik, {f(SC['expected_messages'], 0)} beklenen mesajlık bir keşif listesidir "
    f"({', '.join(SC['districts'])} ilçeleri). Keşif görevi, gerçek taleplerden sonra, \"keşif\" becerisi olan en yakın "
    "boş ekibe önerilir; ekip \"ek ekip lazım\" derse görev koordinatörün dikkatine çıkar. Radarın bulduğu yerlerde ne "
    "çıktığı ölçülmemiştir.")

c.sub("E17. Belirsizleri düzeltme ile rastgele düzeltmenin karşılaştırması")
c.table("Belirsizleri düzeltme ile rastgele düzeltmenin karşılaştırması (makro-F1 farkı; güven aralığı 2.000 tekrarlı "
        "eşleştirilmiş önyüklemeden; son satırda tek sıra, rastgele düzeltmenin üç tekrarıyla karşılaştırılmıştır)", [
    ["Kapasite", "Son turda fark [%95 GA]", "Farkın pozitif olduğu akış sırası (en düşük – en yüksek fark)",
     "Öğrenme eğrisi altındaki alan farkı [%95 GA]"],
    *[[lab, ci_cell(v["final"]), seed_cell(v["final"]), ci_cell(v["aulc"])] for lab, v in SIM_ROWS],
], [3.6, 3.9, 4.3, 4.2], size=9, left_cols=(0,))

c.sub("E18. Karşılaştırılan sistemler")
c.table("Karşılaştırılan sistemler", [
    ["Sistem", "Tür", "Parametre", "Göreve özel eğitim", "Çıktı"],
    ["TF-IDF + lojistik regresyon", "Sistem 1", "1,1 milyon", "6.857 etiketli mesaj", "11 olasılık, tek adım"],
    ["BERTurk (bu projede eğitildi)", "Sistem 1", "184 milyon", "6.857 etiketli mesaj", "11 olasılık, tek adım"],
    ["deprem-ml BERT (2023)", "Sistem 1", "184 milyon", "gönüllü etiketleri (2023)", "13 olasılık, tek adım"],
    ["Anahtar kelime kuralı", "Kural", "–", "yok", "11 evet/hayır kararı"],
    ["Tipli karar modeli (açık kaynaklı)", "Sistem 1", "322 milyon", "yok", "soru başına olasılık, tek adım"],
    ["Dil modeli, düşünmeden", "Sistem 2", "8 milyar", "yok", "JSON metni, kelime kelime"],
    ["Dil modeli, örnekli yönerge", "Sistem 2", "8 milyar", "yok (12 örnek)", "JSON metni, kelime kelime"],
    ["Dil modeli, düşünerek", "Sistem 2", "8 milyar", "yok", "düşünme metni ve JSON"],
], [4.2, 1.8, 2.1, 3.7, 4.2], size=9.5)

c.sub("E19. Benzer çalışmalar ve bu proje")
c.table("Benzer çalışmalar ve bu proje", [
    ["Çalışma", "Veri ve görev", "Yöntem", "Not"],
    ["AIDR (Imran vd., 2014)", "Kriz tweet'leri, insani yardım sınıfları",
     "Gönüllü etiketiyle sürekli yeniden eğitilen sınıflandırıcı", "İnternet üzerinden çalışan platform"],
    ["deprem-ml (2023a, 2023b)", "2023 depremi, çok etiketli ihtiyaç", "BERT ince ayarı",
     "2023'te gönüllülerin kullandığı model"],
    ["DepremKit (Işık vd., 2023)", "2023 depremi, Türkçe tweet'ler", "İnsan ve dil modeli etiketleri, üç görev",
     "Veri seti ve sınıflandırma deneyleri"],
    ["Toraman vd. (2023)", "2023 depremi, yardım çağrısı var mı", "İkili sınıflandırma, adres çıkarma, harita",
     "Çevrim içi araç; ihtiyaç türü yok"],
    ["Utku ve Can (2024)", "Yaklaşık 500 tweet, iki sınıf", "Klasik makine öğrenmesi", "Tek etiketli, küçük örneklem"],
    ["DASAP (NNC Haber, 2024)", "Afet sonrası sosyal medya", "Büyük dil modeliyle sınıflandırma, konum, gruplama",
     "Bulut tabanlı dil modeli"],
    ["Hanny vd. (2024)", "Sel ve orman yangını tweet'leri, afetle ilgili mi", "Belirsizlik örneklemeli aktif öğrenme",
     "İkili görev, Türkçe değil"],
    ["Shelton vd. (2014)", "Sandy Kasırgası tweet'leri", "Tweet yoğunluğu ile hasarın karşılaştırılması",
     "Sessizlik (veri gölgesi) bulgusu; triyaj sistemi yok"],
    ["Bu proje", "2023 depremi, 11 etiket, çok etiketli",
     "Küçük model, maliyete dayalı eşik, kapasiteye göre devretme, belirsizlerden öğrenme, ekip önerisi, sessiz yerleri "
     "bulma", "Uygulama internetsiz; dil modeli yalnız etiketsiz başlangıçta (simülasyonda)"],
], [3.6, 3.9, 4.8, 3.9], size=9)

c.sub("E20. Süre ve doğruluk")
c.figure(RES / "fig_hiz_dogruluk.png", f"Aynı {N_H2H} test mesajında sistemlerin mesaj başına süresi (logaritmik ölçek) "
         "ve makro-F1 değeri; halkalar eğitim verisinden seçilen eşiklerle elde edilen sonuçlar, elmaslar dil modelinin "
         "etiketleriyle eğitilen modellerdir", width=13)

# ---- E21: the two tests of the radar (check_silence_experiment.py, results/silence_experiment.json)
G, PR, RM = SEXP["synthetic_grid"], SEXP["synthetic_priors"], SEXP["real_extraction_misses"]
c.sub("E21. Sessizlik radarı: iki sınama")
c.p("Radar, sessiz yerleri nüfusa göre beklenen mesaj sayısına kıyaslar. Bu kural, sessizliğin ihtiyaçtan mı yoksa "
    "yazamamaktan mı geldiğini ayırt edemez. İki sınama bunu sayıyla ölçer. Radarın kendi kuralı kullanılmıştır "
    "(app/silence.py değiştirilmedi; kuralın üretim radarıyla 16 tekrarda birebir aynı çıktı verdiği kontrol edildi). "
    "Kod check_silence_experiment.py, sonuçlar results/silence_experiment.json dosyasındadır.")
c.p("A. Sentetik deney. Beş ildeki 3.388 mahalle ve köyün her biri için bir ihtiyaç ve bir yazabilme oranı bilinerek "
    "üretilmiştir. Mesaj sayısı nüfus, ihtiyaç ve yazabilme oranının çarpımıyla orantılıdır; bir mesajda mahalle adının "
    "bulunma olasılığı %84'tür ve toplam 7.000 mesaj üretilir. İhtiyaç ilçeler arasında (σ = 0,5) ve ilçe içinde (σ, 0 ile "
    "1,5 arasında) değişir; yazabilme oranı (τ) ya eşittir ya da değişkendir. Her koşul 30 kez tekrarlanmıştır. İsabet, "
    "radarın sessiz dediği yerlerden ihtiyacı medyanın üstünde olanların payıdır; karşılaştırma, aynı yerler arasından "
    "rastgele seçimdir.")
rows = []
for key, v in G.items():
    sig, tau = key.replace("sigma", "").split("_tau")
    rows.append([f"σ = {sig}, τ = {tau}", f(v["flagged"]["mean"], 0), f(v["precision"]["mean"], 2),
                 f"{f(v['precision']['p2.5'], 2)}–{f(v['precision']['p97.5'], 2)}", f(v["base"]["mean"], 2),
                 f(v["lift"]["mean"], 2)])
c.table("Sessiz yerlerde ihtiyacı yüksek olanların payı (isabet) ve rastgele seçimle karşılaştırma", [
    ["Koşul", "Sessiz yer (ortalama)", "İsabet", "İsabet [%95 aralık]", "Rastgele seçim", "Oran"],
    *rows,
], [3.4, 2.4, 1.8, 3.2, 2.4, 1.6], size=9, left_cols=(0,))
c.p("Bulgular. İhtiyaç herkeste eşitse (σ = 0), radarın sessiz dediği yerler rastgele seçimden ayrılmaz (oran "
    f"{f(G['sigma0.0_tau0.0']['lift']['mean'], 2)}, yazabilme değişkense {f(G['sigma0.0_tau1.0']['lift']['mean'], 2)}). "
    "İhtiyaç yerden yere değiştiğinde ve yazabilme eşitse (σ = 1, τ = 0), sessiz yerlerin yalnızca "
    f"%{pc(PR['tau0.0_nufus']['precision']['mean'], 0)}'i ihtiyacı yüksek olanlardı; rastgele seçimde bu oran "
    f"%{pc(PR['tau0.0_nufus']['base']['mean'], 0)}'tı. Bu koşulda radar en az ihtiyacı olan yerlere keşif gönderebilir: "
    "sessizlik ihtiyacın yokluğu da olabilir. Yazabilme de değişkense (σ = 1, τ = 1) isabet "
    f"%{pc(PR['tau1.0_nufus']['precision']['mean'], 0)}'te kalır ve rastgele seçimin "
    f"(%{pc(PR['tau1.0_nufus']['base']['mean'], 0)}) altındadır.")
c.p("Nüfus yerine bir hasar tahmini kullanıldığında (tahminin ihtiyaçtan sapması log ölçeğinde s ile gösterilir; s = 0 "
    "mükemmel tahmindir) aynı sessiz yerler yeniden seçilmiştir; her tahmin aynı tekrarları paylaşır (σ = 1).")
prow = []
for label, key in [("Nüfus (radarın bugünkü kuralı)", "nufus"), ("Hasar tahmini, s = 0 (mükemmel)", "hasar_mukemmel_s0"),
                   ("Hasar tahmini, s = 0,3", "hasar_s0.3"), ("Hasar tahmini, s = 1,0", "hasar_s1.0")]:
    a, b = PR[f"tau0.0_{key}"], PR[f"tau1.0_{key}"]
    prow.append([label, f(a["precision"]["mean"], 2), f(b["precision"]["mean"], 2), f(a["flagged"]["mean"], 0),
                 f(b["flagged"]["mean"], 0)])
c.table("Sessiz yerlerde isabet: beklenen mesajın dayanağına göre", [
    ["Beklenen mesajın dayanağı", "İsabet, yazabilme eşit (τ = 0)", "İsabet, yazabilme değişken (τ = 1)",
     "Sessiz yer, τ = 0", "Sessiz yer, τ = 1"],
    *prow,
], [4.6, 2.9, 3.0, 2.2, 2.2], size=9, left_cols=(0,))
c.p("Mükemmel tahmin (s = 0) ile s = 0,3 arasındaki küçük fark gürültüdür: iki durumda da işaretlenen yer sayısı beş "
    "veya daha azdır ve güven aralıkları çok geniştir. Önemli olan, tahminin ihtiyaçla ilişkili olmasının nüfustan çok "
    "daha iyi isabet sağlamasıdır.")
c.p("B. Gerçek veri. Konum çıkarmadaki kaçırmaları taklit etmek için 6.431 konumlu talebin mahalle adları rastgele silinmiştir "
    "(her oran 30 kez). Konum denetiminde (100 talep; bir yapay zekâ okuması, insan değil) 84 mahalle doğru, 4 kaçırılmış, "
    "1 yanlış bulunmuştur; yani kaçırma oranı yaklaşık %5'tir.")
mrows = [["Hiçbiri (taban çizgisi)", f(RM["silent_base"], 0), "–", "–", "1,00", "1,00"]]
for p_miss in ("0.05", "0.1", "0.2", "0.3"):
    m = RM["miss"][p_miss]
    mrows.append([f"%{pc(float(p_miss), 0)}", f(m["silent_mean"], 1), f(m["new_silent_mean"], 1), f(m["lost_mean"], 1),
                  f(m["jaccard_mean"], 2), f(m["top20_overlap_mean"], 2)])
c.table("Mahalle adları silindiğinde sessiz listenin değişmesi (30 tekrarın ortalaması)", [
    ["Silinen ad oranı", "Sessiz yer", "Yeni sessiz yer", "Kaybolan", "Örtüşme (Jaccard)", "İlk 20'nin örtüşmesi"],
    *mrows,
], [3.4, 2.2, 2.6, 2.2, 2.9, 3.0], size=9, left_cols=(0,))
c.p(f"Sonuç: adların %5'i silindiğinde sessiz listenin %{pc(RM['miss']['0.05']['jaccard_mean'], 0)}'i aynı kalıyor, ilk 20 yerin "
    f"%{pc(RM['miss']['0.05']['top20_overlap_mean'], 0)}'i değişmiyor ve her çalıştırmada ortalama "
    f"{f(RM['miss']['0.05']['new_silent_mean'], 0)} yeni sessiz yer çıkıyor. Oran %10'a çıktığında örtüşme "
    f"{f(RM['miss']['0.1']['jaccard_mean'], 2)}'ye, %30'da {f(RM['miss']['0.3']['jaccard_mean'], 2)}'ye düşüyor. Mevcut "
    "konum çıkarma kalitesinde liste büyük ölçüde kararlıdır; yine de keşif için listenin tamamı yerine ilk 20 yere bakmak "
    "daha güvenlidir.")
c.p("Sınırlar. İhtiyaç ve yazabilme oranı sentetik olarak bağımsız çekilmiştir; gerçekte ikisi bağlı olabilir (hasarlı yerde "
    "ihtiyaç artar, iletişim kesilebilir). Deney gerçek bir hasar haritasıyla sınanmamıştır. Kapsama, yani ihtiyacı yüksek ve "
    "sessiz yerlerin listeye girme payı en fazla "
    f"%{pc(max(v['recall']['mean'] for v in list(G.values()) + list(PR.values())), 0)} kalmıştır: radar bir kapsama aracı "
    "değil, bir keşif listesidir. Gerçek ekiplerle sınanmamıştır.")

EK_OUT = HERE / "2204A_ek_belge_TASLAK.docx"
ek.save(str(EK_OUT))

doc.save(str(OUT))
print(f"yazıldı: {OUT.name} | başlık {len(TITLE.split())} kelime | özet {n_words} kelime")
