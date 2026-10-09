"""Keyword-rule baseline: the kind of keyword filter volunteers used before machine-learning models.

The stems were proposed by two independent assistants from the label definitions and general knowledge only, without
looking at any message of the data set, and merged as a union. The rules are NOT tuned on the data; the only edit is
removing the stem "tır " because it fires on the Turkish "-tır" suffix (pointed out by the proposers themselves).
A message gets every label whose stem occurs in it; "Alakasiz" is given only when no other label fires.
"""
import numpy as np

from common import LABELS

RULES = {
    "Enkaz Kaldirma": ["enkaz", "göçük", "gocuk", "altında kal", "altinda kal", "ses geliyor", "sesi geliyor", "sesler geliyor", "sesimizi", "sesi var", "ses var", "mahsur", "kurtarıl", "kurtaril", "kurtarma ekib", "arama kurtarma", "yıkıl", "yikil", "çöktü", "coktu", "çöken", "coken", "ulaşılamıyor", "ulasilamiyor", "haber alınamıyor", "haber alinamiyor", "canlı var", "canli var", "yaşıyor", "yasiyor", "afad", "akut", "altında kaldı", "arama-kurtarma", "kurtarılmay", "kurtarilmay", "kurtarın", "kurtarin", "ses veriyor", "sıkışmış", "sıkıştı", "bina çök", "bina cok", "yardım bekliyor", "yardim bekliyor", "hayatta"],
    "Barınma": ["çadır", "cadir", "konteyner", "container", "barınma", "barinma", "barınak", "barinak", "kalacak yer", "kalacak yerimiz", "kalacak yeri", "sokakta kal", "sokakta", "dışarıda kal", "disarida kal", "açıkta kal", "acikta kal", "evsiz", "misafir edebil", "konaklama", "yurt", "tente", "branda", "çadir", "cadır", "konteynır", "konteynir", "barın", "barin", "kalacak bir yer", "yatacak yer", "sığınak", "siginak", "prefabrik"],
    "Yemek": ["yemek", "gıda", "gida", "erzak", "ekmek", "aç kal", "ac kal", "açız", "aciz", "yiyecek", "mama", "bebek maması", "bebek mamasi", "konserve", "kumanya", "sıcak çorba", "corba", "çorba", "bisküvi", "biskuvi", "aç insan", "yiyeceğ", "yiyeceg", "beslenme", "açlık", "aclik", "maması", "mamasi", "makarna", "kuru gıda", "kuru gida", "sıcak yemek", "sicak yemek", "süt ihtiya", "sut ihtiya"],
    "Isinma": ["ısıtıcı", "isitici", "ısınma", "isinma", "ısın", "soba", "odun", "kömür", "komur", "yakıt", "yakit", "mazot", "tüp", "tup gaz", "elektrikli ısıt", "üşüyor", "usuyor", "üşüyoruz", "usuyoruz", "donuyor", "donacak", "soğuk", "soguk", "ateş yak", "ates yak", "termos", "ısıt", "isit", "yakacak", "ısınacak", "isinacak", "ısınamı", "isinami", "üşüme", "usume", "donmak", "tüp gaz", "mangal"],
    "Giysi": ["battaniye", "giysi", "kıyafet", "kiyafet", "elbise", "mont", "kaban", "bot ", "çorap", "corap", "eldiven", "bere", "atkı", "atki", "iç çamaşır", "ic camasir", "uyku tulumu", "yorgan", "polar", "hırka", "hirka", "ayakkabı", "ayakkabi", "giyecek", "battaniy", "kazak", "çamaşır", "camasir", "uyku tulum", "termal içlik", "bere ", "atkı ", "bebek kıyafet"],
    "Arama Ekipmani": ["kepçe", "kepce", "vinç", "vinc", "iş makine", "is makine", "ekskavatör", "ekskavator", "dozer", "kırıcı", "kirici", "hilti", "kriko", "projektör", "projektor", "aydınlatma", "aydinlatma", "fener", "termal kamera", "dinleme cihaz", "kesici", "spiral", "balyoz", "levye", "forklift", "hidrolik", "ekipman", "alet", "jcb", "el feneri", "kafa feneri", "ışık", "ses dinleme", "dedektör", "dedektor", "matkap", "loder", "kazma", "kürek", "kurek"],
    "Saglik": ["ilaç", "ilac", "insülin", "insulin", "ambulans", "doktor", "hekim", "hemşire", "hemsire", "yaralı", "yarali", "sağlık", "saglik", "tıbbi", "tibbi", "hastane", "diyaliz", "oksijen", "pansuman", "ilk yardım", "ilkyardim", "ilk yardim", "kan ihtiya", "kan bağış", "ateşi", "tansiyon", "kalp hasta", "şeker hasta", "seker hasta", "kırık", "kirik", "ped", "bebek bezi", "hijyen", "medikal", "sedye", "ilkyardım", "kanama", "kan bagis", "ameliyat", "hasta", "ateş"],
    "Su": ["içme suy", "icme suy", " su ", "su,", "su.", "su lazım", "su lazim", "su ihtiya", "suya ihtiya", "suyu yok", "su yok", "susuz", "damacana", "şişe su", "sise su", "pet su", "içecek su", "icecek su", "içme suyu", "icme suyu", "su gerek", "pet şişe", "suyu", "suya", "suyun", "temiz su", "içme su", "icme su"],
    "Elektrik Kaynagi": ["jeneratör", "jenerator", "şarj", "sarj", "powerbank", "power bank", "elektrik yok", "elektrik kesik", "elektrikler", "elektrik ihtiya", "elektriğ", "elektrig", "enerji", "batarya", "akü", "aku ", "telefonlar kapan", "telefonu kapan", "şarjı bit", "sarji bit", "güneş paneli", "gunes paneli", "jenaratör", "jenarator", "elektrik", "pil ihtiya", "piller", "güç kaynağı", "guc kaynagi", "solar panel", "priz", "kablo"],
    "Lojistik": ["araç", "arac ", "araca", "aracı", "şoför", "sofor", "tırla", "tirla", "kamyon", "kamyonet", "minibüs", "minibus", "otobüs", "otobus", "nakliye", "taşıma", "tasima", "taşıyacak", "tasiyacak", "lojistik", "tahliye", "götürecek", "goturecek", "ulaştır", "ulastir", "kargo", "dağıtım", "dagitim", "depo", "gönüllü sürücü", "sürücü", "surucu", "yol kapalı", "yol kapali", "ulaşım", "ulasim", "arac", "şöför", "soför", "tır lazım", "tir lazim", "taşınma", "tasinma", "sevkiyat", "koli", "yardım malzeme", "yardim malzeme", "helikopter", "benzin"],
}


def normalise(text):
    """Turkish lowercase (I -> ı, İ -> i) and a space on both sides, so stems ending in a space also match at the end."""
    return " " + text.replace("I", "ı").replace("İ", "i").lower() + " "


def predict_rules(texts):
    """Binary label matrix (n, 11)."""
    out = np.zeros((len(texts), len(LABELS)), dtype=int)
    irr = LABELS.index("Alakasiz")
    for i, t in enumerate(texts):
        t = normalise(t)
        for label, stems in RULES.items():
            if any(s in t for s in stems):
                out[i, LABELS.index(label)] = 1
        if not out[i].any():
            out[i, irr] = 1
    return out
