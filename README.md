# Jev tarzı karar modeli ile düşünen LLM: deprem yardım mesajları

Bu klasör, TÜBİTAK 2204-A proje fikri için yapılan pilot deneyi içerir. Soru şu:
kısa ve tipli bir karar için (bu mesajda hangi yardım ihtiyaçları var?) kelimelerle
düşünen bir dil modeli mi, yoksa tek geçişte tipli ve olasılıklı cevap veren bir
"Sistem 1" modeli mi daha iyi?

Tanıtım sitesi: https://afet-koordinasyon-demo.vercel.app (hızlı model, uydurma ekipler; `web_demo/build.py` üretir).

## Sistemler

| sistem | tür | açıklama |
|---|---|---|
| TF-IDF + lojistik regresyon | Sistem 1, eğitimli | Karakter ve kelime n-gramları, her etiket için ayrı sınıflandırıcı. `C` doğrulama kümesinde seçildi. |
| BERTurk (bizim) | Sistem 1, eğitimli | `dbmdz/bert-base-turkish-128k-uncased`, yalnız eğitim kümesiyle ince ayar (`train_berturk.py`, CPU'da 3 tur, yaklaşık 85 dk). En iyi tur ve etiket eşikleri doğrulama kümesinde seçildi. Model `~/jev-deprem-models/berturk_deprem` altında. |
| deprem-ml BERT (2023) | Sistem 1, eğitimli | `deprem-ml/deprem_bert_128k_v13_beta`. Şubat 2023'te gönüllülerin sahada kullandığı çok etiketli model. Hangi veriyle eğitildiği tam belgelenmemiş; test kümesiyle çakışma ihtimali var. |
| Laya-multilingual (açık Jev) | Sistem 1, sıfır atış | `convaiinnovations/laya-multilingual`, Apache-2.0. mmBERT kodlayıcı + tipli karar başlığı, RLCD ile eğitilmiş. Metin üretmez; her soru için olasılık verir. Çıkarım kodu `vendor/laya/` altında, model deposundan alındı. |
| Qwen3-8B düşünmeden | Sistem 2, sıfır atış | Ollama ile yerelde. Mesajı okuyup her etiket için olasılık içeren JSON yazar. |
| Qwen3-8B düşünerek | Sistem 2, sıfır atış | Aynı model, önce düşünme zinciri yazar. |

Sıfır atış sistemlerin hepsi aynı etiket tanımlarını (`common.py` içindeki `DESCRIPTIONS`) görür.

## Veri

- Eğitim: `deprem-private/intent_train_v13_anonymized` (8.112 mesaj). %15'i doğrulama kümesi olarak ayrıldı.
- Test: `deprem-private/intent_test_v13_anonymized` (2.028 mesaj).
- 11 etiket kullanıldı. Tuvalet (testte 10) ve Cenaze (testte 2) puanlama için fazla seyrek.
- Yavaş sistemler (Laya, LLM) testten sabit tohumla seçilen 300 mesajlık alt kümede çalıştı. LLM bu alt kümenin ilk 150 mesajında (düşünerek: ilk 40) koştu. Kafa kafaya tablolar her sistemi aynı mesajlarda puanlar.

**Gizlilik:** "anonimleştirilmiş" sürümde isimler maskeli ama telefon numaraları ve adresler duruyor.
`common.clean()` telefon, bağlantı ve kullanıcı adlarını maskeler; adresler görevin parçası olduğu için kalır.
Rapor ve videoda gerçek mesaj gösterme, uydurma örnek kullan. Verinin lisansı belirtilmemiş.

## Ölçümler

- **makro-F1 / mikro-F1:** 0,5 eşiğinde, insan etiketine göre. Makro-F1 yalnız o mesajlarda geçen etiketler üzerinden. Makro-F1 için 1.000 örnekli bootstrap ile %95 güven aralığı.
- **makro-AUROC:** eşikten bağımsız sıralama kalitesi.
- **ECE ve Brier:** olasılıkların dürüstlüğü (kalibrasyon). Her (mesaj, etiket) kararı ayrı sayılır.
- **Kapsam–hata:** en az emin olunan mesajlar insana gönderilirse, otomatik işlenenlerde kaç mesaj hatalı kalır? Bir mesaj, 11 etiket kararından biri bile yanlışsa hatalıdır.
- **sn/mesaj:** bu bilgisayarın CPU'sunda (GPU yok), mesajları tek tek işleyerek.
- **Şema ihlali:** LLM çıktısında JSON yok, etiket eksik, sayı değil, aralık dışı ya da bilinmeyen etiket.
- **Kalibrasyon:** sıfır atış sistemler için 5 katlı çapraz uydurma ile hafif Platt ölçeklemesi (logit eğimi + etiket başına sabit). Her kat, modelin görmediği mesajlarda uygulanır.

## Çalıştırma

```bash
python run_supervised.py
python run_laya.py select
python run_laya.py test small
python run_llm.py qwen3:8b nothink 150
python run_llm.py qwen3:8b think 40
python train_berturk.py train
python evaluate.py
python evaluate_policy.py
python simulate.py select
python simulate.py run 30
python run_rules.py
python check_class_weight.py
python paired_test.py
python app/build_model.py
python app/server.py
python app/server.py --yerel-ag
python app/lora_kopru.py --deneme
python run_llm_fewshot.py qwen3:8b 150
python check_location.py
python check_dispatch.py
python check_need.py
python check_silence.py
```

`app/server.py` triyaj uygulamasını `http://127.0.0.1:8765` adresinde açar. `?demo` uydurma örnek mesajları yükler,
`?model=bert` BERTurk modelini seçer. Sol paneldeki gönüllü sayısı, kişi başı saatlik kontrol ve saatlik
gelen mesaj sayısı insana giden payı belirler. Neredeyse aynı mesajlar (benzerlik ≥ 0,90) tek kartta birleşir.

LLM için Ollama çalışıyor olmalı ve `qwen3:8b` modeli yüklü olmalı. `run_llm.py` yarıda kalırsa kaldığı yerden devam eder.

## Sonuçlar

Ham tablolar: `results/tables.md`. Tüm sayılar: `results/metrics.json`.

### Aynı 150 test mesajında

| sistem | makro-F1 [%95 GA] | ECE | %80 kapsamda hata | mesaj başına süre |
|---|---|---|---|---|
| TF-IDF + LR (eğitimli) | 0,769 [0,68–0,87] | 0,014 | 0,22 | 3 ms |
| BERTurk, bizim (eğitimli) | 0,892 [0,79–0,94] | 0,023 | 0,12 | 58 ms |
| deprem-ml BERT 2023 (eğitimli) | 0,889 [0,82–0,94] | 0,090 | 0,14 | 45 ms |
| Laya, açık Jev (sıfır atış) | 0,228 [0,19–0,28] | 0,416 | 0,95 | 1,5 sn |
| Qwen3-8B düşünmeden (sıfır atış) | 0,620 [0,53–0,71] | 0,060 | 0,52 | 27 sn |

![Hız ve doğruluk](results/fig_hiz_dogruluk.png)

Bu bilgisayarda 10.000 mesaj işlemek: TF-IDF yaklaşık 30 sn, BERT yaklaşık 7,5 dk, Laya yaklaşık 4 saat,
Qwen3-8B düşünmeden yaklaşık 3 gün, düşünerek yaklaşık 12 gün sürer.

### Düşünme etkisi (40 test mesajı)

- Qwen3-8B düşünerek: makro-F1 0,744, mikro-F1 0,813. Düşünmeden: 0,611 ve 0,667.
- Eşleştirilmiş bootstrap farkı: mikro-F1 +0,146 [+0,03, +0,28], makro-F1 +0,134 [−0,04, +0,36].
  Mikro-F1 artışı bu küçük örnekte anlamlı, makro-F1 artışı değil.
- Bedeli: mesaj başına 27 sn yerine 102 sn, 128 yerine ortalama 628 çıktı tokenı.
- Aynı 40 mesajda eğitimli BERT: 0,904. Düşünen LLM bile eğitimli küçük modelin gerisinde.

### Kalibrasyon ve "insana sor"

![Kalibrasyon](results/fig_kalibrasyon.png)

- Laya ham haliyle çok aşırı özgüvenli (ECE 0,416). Güveni doğrulukla ters ilişkili:
  güven skorunun doğru kararı ayırma AUROC'u 0,34. Yani en emin olduğu kararlarda daha sık yanılıyor.
- Laya'nın "harekete geç / insana devret" başlığı her mesajda "harekete geç" diyor (ortalama 1,0). Bu veride insana devretme sinyali üretmiyor.
- Hafif Platt kalibrasyonu olasılıkları dürüstleştiriyor (Laya ECE 0,416'dan 0,012'ye, Qwen 0,060'tan 0,029'a).
  Ama 0,5 eşiğinde F1 düşüyor, çünkü seyrek etiketlerde dürüst olasılık nadiren 0,5'i geçiyor.
  Karar eşiği maliyete göre seçilmeli: kurtarma talebini kaçırmak, yanlış alarmdan çok daha pahalı.

![Kapsam ve hata](results/fig_kapsam_hata.png)

### Kaç etiket gerekiyor?

![Etiket eğrisi](results/fig_etiket_egrisi.png)

Dengeli sınıf ağırlıklı TF-IDF, aynı 150 mesajda:

| etiketli mesaj | makro-F1 |
|---|---|
| 400 | 0,33 |
| 800 | 0,51 |
| 1.600 | 0,70 |
| 6.857 (hepsi) | 0,80 |

Yaklaşık 250 etiketle Laya'yı, 1.000–1.600 etiketle sıfır atış LLM'i geçiyor.
Tüm testte dengeli ağırlıklı TF-IDF 0,816 makro-F1 alıyor, ağırlıksız hali 0,754 (0,5 eşiğinde).
Ana model ağırlıksız kaldı: uygulamadaki maliyete dayalı eşiklerle iki model doğrulamada aynı (0,759), testte 0,767 ve 0,780,
kaçırılan kurtarma 9 ve 9, ECE ikisinde de yaklaşık 0,01 (`python check_class_weight.py`, `results/tfidf_class_weight.json`).

### Şema ihlali

- Qwen3-8B düşünmeden: 150 cevabın 10'unda (%6,7) etiket eksik.
- Qwen3-8B düşünerek: 40 cevabın 4'ünde (%10) etiket eksik.
- Tipli modellerde şema ihlali tanım gereği yok. Ama geçerli tipte yanlış cevap var: Laya'nın hatalarının hepsi geçerli tipte.

### İnce ayar ve damıtma (Colab, T4)

Aynı 150 test mesajında. "Ayarlı eşik" yalnız eğitim verisinden seçildi: ince ayarda doğrulama kümesinden,
damıtmada öğretmen etiketli mesajların %10'undan.

| sistem | insan etiketi | makro-F1, 0,5 eşik | makro-F1, ayarlı eşik | ECE |
|---|---|---|---|---|
| Laya, sıfır atış | 0 | 0,228 | – | 0,416 |
| Laya + insan etiketi (ince ayar) | 6.857 | 0,729 | 0,778 | 0,012 |
| TF-IDF + insan etiketi, aynı 2.700 mesaj | 2.700 | 0,745 | – | 0,018 |
| Qwen3-8B, öğretmen | 0 | 0,620 | – | 0,060 |
| TF-IDF + LLM etiketi (damıtma) | 0 | 0,427 | 0,600 | 0,042 |
| Laya + LLM etiketi | 0 | 0,127 | 0,408 | 0,050 |

- İnce ayar Laya'yı dönüştürdü: fark +0,55 [+0,44, +0,63]. Tüm testte ECE 0,006 ile en iyi kalibre model.
  TF-IDF ile arasındaki fark anlamlı değil (+0,01 [−0,11, +0,11]); BERT'in gerisinde.
- "İnsana devret" başlığı artık çalışıyor (AUROC 0,92), ama kalibre olasılığın güveniyle aynı düzeyde (0,92).
- Damıtılan TF-IDF, 0 insan etiketiyle öğretmenden ayırt edilemiyor: −0,02 [−0,10, +0,07].
  Mesaj başına 27 sn yerine 3 ms sürüyor.
- Aynı mesajlarda insan etiketi LLM etiketinden anlamlı olarak daha iyi: fark 0,145 [0,08, 0,21].
- Öğretmen 3.000 eğitim mesajının %14,7'sinde etiket eksik bıraktı. Colab'da aynı 150 test mesajında 0,640 aldı (yerelde 0,620).

### Bizim BERTurk ile 2023 modeli

Yalnız eğitim kümesiyle eğitilen BERTurk, bütün test kümesinde (2.028 mesaj) makro-F1 0,852, ECE 0,014 aldı.
2023 modeli 0,859, ECE 0,093. Aynı 150 mesajda, ikisi de 0,5 eşiğinde, eşleştirilmiş fark +0,003 [−0,09, +0,07], anlamlı değil.
Test mesajlarını görmeyen bir model aynı düzeye çıktığı için 2023 modelinin puanında test sızıntısına işaret yok.

### Triyaj uygulaması ve karar politikası

`app/` çevrim dışı çalışan bir triyaj uygulamasıdır. Politika `app/policy.py` içinde:
maliyete dayalı eşik t = 1 / (1 + r), eşiğe göre güven, doğrulama kümesinde ayarlanan insana devretme, öncelik sırası.
`evaluate_policy.py` politikayı bütün test kümesinde ölçer (`results/policy.json`):

| model, eşik | makro-F1 | kurtarma duyarlılığı | kurtarma kesinliği | kaçırılan kurtarma (919 içinde) |
|---|---|---|---|---|
| TF-IDF, 0,5 | 0,753 | 0,931 | 0,906 | 63 |
| TF-IDF, maliyete dayalı | 0,767 | 0,990 | 0,778 | 9 |
| BERTurk, 0,5 | 0,853 | 0,951 | 0,928 | 45 |
| BERTurk, maliyete dayalı | 0,836 | 0,984 | 0,814 | 15 |

%80 otomatik payda otomatik kararlardaki hatalı mesaj oranı TF-IDF'te %29,1'den %16,9'a, BERTurk'te %22,9'dan %10,9'a iner.

### Kapasite, maliyet oranı ve iş yükü

`evaluate_policy.py` ayrıca kurtarma maliyet oranını (r = 1–49) ve insana giden payı (%0–60) tarar (`results/fig_politika.png`).
TF-IDF'te r = 1'de 63 kaçan talep ve 89 yanlış alarm, r = 9'da 9 ve 260, r = 49'da 1 ve 468.
Kurtarma olasılığına göre okuma, taleplerin %90'ına 1.826 yerine 894 mesajda ulaşıyor.
Eğitim mesajlarının %13,8'inin neredeyse aynı bir kopyası var.

### Afet günü simülasyonu

`simulate.py`: dil modelinin etiketlediği 3.000 mesajla başla, kalan 3.857 eğitim mesajı 250'lik turlarla aksın.
Her turda gönüllüler mesajların bir kısmını kontrol eder (gerçek etiket gönüllü yerine geçer), model yeniden eğitilir,
test kümesinde ölçülür. Gönüllü etiketinin ağırlığı doğrulama kümesinde seçildi (1, 3, 10, 30, 100 içinden 30).

| strateji | makro-F1 %10 | %20 | %40 | %20'de akışta kaçan kurtarma (1.799) |
|---|---|---|---|---|
| belirsizleri düzelt (uygulama) | 0,562 | 0,617 | 0,688 | 11 |
| rastgele düzelt | 0,529 | 0,563 | 0,632 | 13 |
| güncelleme yok | 0,484 | 0,484 | 0,484 | 4 |
| dil modeli etiketi olmadan | 0,348 | 0,493 | 0,619 | 121 |

Belirsizleri düzeltmek her kapasitede ve her akış sırasında rastgeleden iyi; ağırlık 1 ile de aynı
(`results/simulation_w1.json`). Gönüllüler kontrol ettikleri mesajların %20'sinde bir etiketi yanlış işaretlese de
(`python simulate.py noise 30`) belirsizleri düzeltme 0,578–0,587, rastgele 0,533–0,554.
Dil modeliyle başlamak kurtarma taleplerini koruyor ama yanlış alarm çok: %20 kapasitede otomatik kararların
%46'sında fazladan, %30'unda eksik etiket (dil modeli olmadan %17 ve %43).

### Eşleştirilmiş test (`paired_test.py`)

`python simulate.py preds 30` her koşunun her turdaki test tahminlerini `results/sim_preds/` altına kaydeder.
Koşular kayıtlı sonuçları birebir tekrarlamazsa işlem durur. `python simulate.py extra 30` ise iki ek koşu grubu ekler:
%10 kapasitede 7 ek akış sırası (toplam 10) ve aynı ağırlıkla (30) dil modelsiz başlangıç.
`python paired_test.py` hepsini aynı 2.028 test mesajında eşleştirilmiş bootstrap ile (2.000 örnek) karşılaştırır.
Ayrıca akış sıralarını birim alan tek yönlü t testi yapar; sonuç `results/simulation_paired.json` dosyasına yazılır.

| belirsizleri − rastgele | son tur [%95 GA] | akış sıraları (en düşük–en yüksek) | öğrenme eğrisi alanı [%95 GA] |
|---|---|---|---|
| %10, 3 sıra | +0,033 [+0,017, +0,048] | +0,021 – +0,046 | +0,016 [+0,007, +0,026] |
| %10, 10 sıra | +0,034 [+0,025, +0,044] | −0,015 – +0,078 (t testi p = 0,001) | +0,024 [+0,017, +0,031] |
| %20 | +0,054 [+0,037, +0,071] | +0,051 – +0,056 | +0,031 [+0,021, +0,040] |
| %40 | +0,056 [+0,043, +0,069] | +0,054 – +0,057 | +0,033 [+0,025, +0,042] |
| %20, gönüllü hatalı | +0,038 [+0,023, +0,054] | +0,024 – +0,050 | +0,024 [+0,014, +0,034] |

Kazanç en çok seyrek etiketlerde: lojistik, sağlık ve elektrik +0,10–0,14, kurtarma +0,02.
Kaçırılan kurtarma talebinde iki strateji arasında fark yok.
Ağırlık 1 ile fark +0,027 / +0,045 / +0,041; 9 sıra–kapasite çiftinin hepsinde pozitif.
Dil modelsiz başlangıç da 30 ağırlıkla eğitilince dil modeliyle başlamanın farkı %10, %20 ve %40'ta sırasıyla
+0,24 / +0,10 / +0,03; %40'ta küçülüyor ama anlamlı kalıyor.
Sonuçlar dört bağımsız ajanla denetlendi: bağımsız yeniden hesaplama birebir tuttu, abartılı ifadeler düzeltildi.

### Anahtar kelime kuralı, başlangıç verisi ve yakın kopyalar (`rules.py`, `run_rules.py`)

Anahtar kelime kuralının kelime kökleri iki ayrı yapay zekâ oturumunda, veriye bakılmadan, yalnız etiket tanımlarından
önerildi ve veride ayarlanmadı. Bütün testte makro-F1 0,676 (150 mesajda 0,674), yani eğitimsiz dil modelinden (0,620)
iyi. Ancak 919 kurtarma talebinden 202'sini kaçırıyor; kaçırdıkları yalnız adres ya da yalnız ekipman isteği içeren mesajlar.

Simülasyon artık uygulamadaki kuralı izliyor: hiçbir ihtiyacın eşiği geçmezse mesaj otomatik işlenmez, kuyrukta bekler.
%20 kapasitede, başlangıç verisine göre:

| başlangıç | son makro-F1 | otomatikte kaçan kurtarma | kuyrukta bekleyen kurtarma |
|---|---|---|---|
| 3.000 dil modeli etiketi | 0,617 | 7 | 4 |
| 300 dil modeli etiketi (dizüstünde ~2,3 saat) | 0,548 | 6 | 19 |
| anahtar kelime kuralı | 0,661 | 69 | 43 |
| dil modeli + kural (ortalama; doğrulamada seçildi) | 0,661 | 13 | 12 |
| etiketsiz | 0,493 | 4 | 117 |

Birleşik başlangıç (`python simulate.py combine 30`, sonra `combineruns 30`) %20 kapasitede kuralın makro-F1 değerini koruyor, kurtarma
taleplerinin çoğunu yakalıyor (69 yerine 13; dil modelinde 7). %10 ve %40 kapasitede kuralların biraz gerisinde. Hatalı
otomatik karar oranı akış boyunca düşüyor: 3.000 dil modeli etiketinde ilk turda %63, son tam turda (15.) %50.

Gerçek sıra (`python simulate.py time 30`, `timesummary`): akış, mesajların 2023'teki etiketlenme sırasıyla
(`label_creation_time`) da çalıştırıldı. Kurtarma payı ilk turda %61, son turlarda %35–42. Belirsizleri düzelt − rastgele
düzelt: %10 +0,026, %20 +0,045, %40 +0,062; rastgelenin her tekrarına göre pozitif (`results/simulation_time.json`,
`fig_zaman_sirasi.png`).

Yakın kopya: test mesajlarının %12,2'sinin eğitimde benzerliği 0,90 ve üzeri olan bir kopyası var. Bunlar çıkarılınca
makro-F1 TF-IDF'te 0,753'ten 0,742'ye, BERTurk'te 0,853'ten 0,856'ya değişiyor (`results/policy.json` içinde `leakage`).

### Uygulama: konum, ekip durumu, maskeleme, tatbikat modu

- `app/location.py`: il, ilçe, mahalle ve adres ipucu tüm Türkiye listesiyle (81 il, 973 ilçe, 32.254 mahalle, 18.183
  köy; `app/veri`, TurkiyeAPI 2025, MIT) ve kalıplarla çıkarılır. Satır sonu silinip yapışan kelimeler ("HATAYCumhuriyet")
  ayrılır; kelime anlamı da olan adlar (Kale, Olur, Bodrum) ilin yanında, kişi adı olan ilçeler (Defne, Ceyhan) il ya da
  "-de" ekiyle sayılır; mahalle "mahallesi/mah./köyü" önündeki kelimelerden ya da adres kelimesinin yanındaki nadir
  adlardan okunur; belirsiz adlarda afet bölgesindeki iller (`FOCUS`) öne alınır. Test kümesindeki kurtarma taleplerinin
  %99,6'sında il, %94,0'ında ilçe, %86,9'unda mahalle bulunuyor (ilk sürüm: il %97,8, ilçe %67,4). Doğrulama kümesinden
  100 talep tek bir yapay zekâ oturumunda okundu: il 100, ilçe 95 talepte doğru (4'ünde ilçe yok, 1 eksik); mahalle 84
  doğru, 1 yanlış, 4 eksik. Kurallar test mesajlarına bakılarak yazıldı; insan denetimi yapılmadı. Ölçüm:
  `python check_location.py` (`results/location_check.json`).
- Açık kurtarma talepleri ilçeye göre sayılır; her talep "bekliyor → ekip yönlendirildi → tamamlandı" diye işaretlenir; CSV'de il, ilçe, mahalle, adres, durum.
- Maskeleme (`python evaluate_policy.py masking`): telefon benzeri dizi içeren mesaj ham 4.899, `clean()` sonrası 373,
  uygulamanın ikinci kalıbından (`common.mask_strict`, yalnız ekran ve kayıt) sonra 13. Model girdisi değişmedi.
- `?katilimci=K1`: tatbikat modu. Düzeltmeler `corrections.csv` dosyasına yazılmaz (test mesajları eğitime sızmasın),
  yeniden eğitim kapalıdır; CSV'de sıra, düzeltilen etiketler ve kayıt saniyesi vardır.

### İnternetsiz mesaj girişi, ekip atama ve LoRa

- `python app/server.py --yerel-ag`: uygulama dizüstünün kendi Wi-Fi ağında da açılır (internet gerekmez). Ağdaki
  telefonlar yalnız `/gonder` (talep formu) ve `/ekip` (saha ekibi) sayfalarına erişebilir; pano, düzeltmeler ve ekip
  yönetimi yalnız bu bilgisayardan açılır (başka cihazdan gelen istekler 403). Formdan gelen talepler panodaki
  "Gelen kutusu"na düşer (`app/gelen_kutusu.csv`).
- Ekip atama (`app/dispatch.py`): koordinatör ekipleri il, ilçe, mahalle, beceri ve kapasiteyle kaydeder (mahalle
  listesi `/api/mahalleler`); "ATAMA ÖNER" ihtiyacı belli talepleri öncelik sırasıyla en yakın uygun boş ekibe önerir:
  aynı mahalle, aynı posta bölgesi (PTT bir kodu komşu mahallelere verir; Antakya'da 31030 Akevler, Cebrail, Ekinci,
  Odabaşı…), aynı ilçe, aynı il. Öneri koordinatör onaylamadan ekibe gitmez. Saha ekibi `/ekip?kod=XXXX` sayfasında
  görevini görür, "yola çıktık / ek ekip lazım / tamamlandı" bildirir. Harita, gerçek mesafe ve yol tarifi yok;
  yakınlık posta koduyla kestiriliyor. Sessizlik radarının listelediği yerler "keşif / durum tespiti" becerisi isteyen
  görevler olarak aynı sıraya girer ve talep görevlerinden sonra gelir. Uydurma senaryoyla sınandı
  (`python check_dispatch.py`), gerçek ekiplerle değil.
- Kartlarda mesajın kendi yazdığı gecikme notu görünür ("4 gündür bekliyor · ekip gelmemiş"; `app/gecikme.py`). Not,
  mesajı yazanın beyanıdır; ekip önerisi ve sıralama bu nota göre değişmez.
- Arayüz: beyaz-gri (koyu temada grafit) Liquid Glass. Üst çubuk ve sekme çubuğu saydam cam; Chromium'da SVG
  filtresiyle (backdrop-filter) altındaki sayfayı kenarında mercek gibi büker, Safari ve Firefox'ta buzlu cam olarak
  kalır. Kartlar beyaz buzlu yüzey; renk yalnız anlam taşır (en acil ihtiyacın noktası ve kartın sol kenarı).
- `app/lora_kopru.py`: USB'ye takılı LoRa radyosu (Meshtastic ya da satır yazan seri cihaz) ile uygulama arasında
  köprü. Gelen metin gelen kutusuna, `DURUM <kod> <görev> <durum>` görev durumuna gider; onaylanan görevler kısa mesaj
  olarak radyoya gönderilir (ekip kodu gönderilmez). `--deneme` ile radyosuz sınandı; gerçek radyoyla menzil ölçümü
  öğrencinin deneyi (`tubitak/ogrenci_calismalari/5_lora_menzil_deneyi.md`).

### İhtiyacın büyüklüğü ve gecikmeler (`check_need.py`)

Ulusal rakamlar (kaynaklarıyla) raporun Amaç bölümündedir; `results/need_magnitude.json` yalnız veri setinden sayılanları
tutar. Veri, 6 Şubat 2023 depremlerinden sonra paylaşılan on milyonlarca iletinin gönüllülerce etiketlenmiş küçük bir
örneğidir ve mesajlar depremden 6,8–8,6 gün sonra etiketlenmiştir (medyan 7,5). Yakın kopyalar birleşince 10.140 mesaj
9.265 talep eder; 4.232'si kurtarma talebidir. Buradan kayıp ya da bekleyen insan sayısı çıkarılmaz.

Gecikme ipuçları kurallarla okunur (`app/gecikme.py`). İpuçları mesajı yazanın beyanıdır, doğrulanmış süre değildir:

- Kurtarma taleplerinin %5,2'sinde (220) ne kadar beklendiği yazıyor; medyan 100 saat (çeyrekler 96–120), %88'i 72 saat ve
  üzeri. Süreler çoğunlukla gün olarak yazılmış (%76).
- %5,4'ünde (230) ekip gelmemiş, %2,2'sinde (92) çalışma yarıda kalmış, %2,4'ünde (100) ekip ya da makine yetersiz.
- %36,3'ünde (1.535) yaşam belirtisi (ses, ısı, nefes, nabız) bildiriliyor; bunu da gönderen yazıyor, kimse doğrulamadı.
- Mesajların yalnız 287'sinde gün damgası var ve %80'i 10 Şubat.

Okuma kontrolü: her ipucundan 40 örnek (tohum 2030, toplam 200) tek bir yapay zekâ oturumunda okundu; 1 yanlış (ilk gün
gelip giden ekip "yarıda bıraktı" sayılmış), 5 sınırda. Bu insan kontrolü değildir. Öğrencinin aynı 200 örneği okuması için
`tubitak/ogrenci_calismalari/gecikme_kontrol.py` ve `6_gecikme_ve_sessizlik_kontrolu.md`.

### Sessizlik radarı (`app/silence.py`, `check_silence.py`)

Yardım isteyenler yalnız telefonu, şarjı ve sinyali olanlardır. Radar mesaj gelmeyen yerleri bulur ve ekiplerin keşfine
önerir. Bir ilçede mahallesi bulunan taleplerin sayısı ilçenin nüfusuna göre mahallelere bölünür. Beklenen mesajı en az 3
olup hiç mesaj gelmeyen mahalle ya da köy "sessiz"dir; gözlenen mesajı beklenenin %25'inden az olan ilçe "az duyulan"dır
(beklenen en az 5). İl en az 20, ilçe en az 10, yer en az 3 talep olunca hesaplanır. Sessizlik hasarsızlık demek değildir,
yalnız bilgi yok demektir. Taban çizgisi hasar değil nüfustur; Dörtyol ve Reyhanlı gibi az hasarlı ilçeler de "az duyulan"
çıkabilir. Uygulamada Sıralama sekmesinde görünür; `?demo` uydurma bir yer dağılımı ekler, çünkü uydurma örnek mesajlar
radarı göstermeye yetmez. "Keşif görevi ekle" ilk 5 sessiz yeri göreve çevirir (aynı yer için ikinci görev açılmaz).

Ölçüm (`results/silence.json`, `results/fig_sessizlik.png`), 5 afet ilinde:

- İllerin mesaj payı ile yıkılan bina ağırlıklı pay (Ağın Gözükızıl ve Tezcan, 2024) karşılaştırıldı: Hatay %61 (bina payı
  %43), Kahramanmaraş %19 (%23), Adıyaman %13 (%11), Malatya %1 (%16). Malatya'dan neredeyse hiç mesaj yok; bu örnek o ili
  göstermiyor (örnekleme ya da erişim farkı olabilir).
- Hatay'ın taleplerinin %87'si Antakya'dan, nüfusun %19'u Antakya'da.
- Mahalle ve köylerin ses çıkarma oranı: Hatay 599'da 299 (nüfusun %78'i), Kahramanmaraş 721'de 175 (%53), Adıyaman 612'de 78
  (%57), Malatya 719'da 92 (%51), Gaziantep 737'de 98 (%39).
- Kararlılık: talepler 30 kez rastgele ikiye bölündü. Bir yarıda "sessiz" listelenen yerlerin %69'u öbür yarıda da sessiz
  kaldı; mesajlar nüfusla orantılı gelseydi bu oran %1,3 olurdu. En sessiz 20 yerde %67'ye karşı %0,06. "En az 3 mesaj
  beklenen" eşiği 1, 2, 3, 5 ve 10 yapılınca oran %66–71'de kalıyor (orantılı gelseydi %15'ten sıfıra iner); eşik yalnız
  listenin uzunluğunu değiştiriyor (yarım örneklemde 176 yerden 11'e). `stability_by_min_place`.
- En sessiz 20 yer 158.385 kişilik; toplam yaklaşık 388 mesaj beklenirdi (Antakya, Hassa, Onikişubat, Türkoğlu gibi ilçelerde).

Sınırlar: radar gerçek ekiplerle denenmedi; yer adı çıkarmadaki kaçırmalar sessizliği şişirir (öğrenci kontrolü
`6_gecikme_ve_sessizlik_kontrolu.md`); nüfus 2025 verisidir, yani insanların bölgeden ayrılmasından sonraki durumu gösterir.

### Hata analizi

`results/policy.json` içindeki `errors`: BERTurk'ün en sık hatası veri setinde "Alakasız" etiketli mesajı kurtarma saymak
(117 mesaj, TF-IDF'te 187). Rastgele 8 örneğin 7'si yalnız adres ya da "haber alamıyorum" içeriyor; düşük kurtarma eşiği
bunları bilerek işaretliyor. Arama ekipmanı kaçırmalarının bir kısmında yalnız "ekip lazım" yazıyor.

Etiketler üç gönüllünün çoğunluk oyu (güven 2/3 ya da 3/3). Test mesajlarının %30,8'inde bir etiket 2'ye 1 verilmiş;
BERTurk bunlarda %40,2, oybirliği olanlarda %15,2 yanılıyor; hatalarının %54'ü bu grupta (`annotator_agreement`).

Maliyet oranı r = 9 baştan konmuş bir varsayım. `rescue_cost_sensitivity_val` aynı takası doğrulama kümesinde gösteriyor.

### Öğrencinin yapacağı çalışmalar

`tubitak/ogrenci_calismalari/`: kendi etiketlemen (kappa), uzman görüşmesi (maliyet oranları), kullanıcı tatbikatı (el ve
uygulama, karşı dengeli), SUS anketi, onam formu taslakları ve hesap betikleri. Jüri değerlendirmelerinde en çok puan
kaybettiren iki eksik (sahiplik, gerçek kullanıcı kanıtı) bunlarla kapatılır.

## Hipotezler

- **H1, Sistem 1 düşünen LLM'e yakın doğruluğu çok daha hızlı verir:** eğitimli Sistem 1 için doğrulandı, hatta LLM'i geçti.
  Sıfır atış açık Jev (Laya) için reddedildi. İnce ayarlı Laya doğrulukta geçti, ama CPU'da yalnız 18 kat hızlı.
- **H2, Sistem 1 daha iyi kalibre olur:** sıfır atış Laya için reddedildi, ince ayardan sonra doğrulandı.
  Jev tarzı mimari kendiliğinden kalibrasyon getirmiyor; kalibrasyon göreve özel veriyle eğitimden geliyor.
- **H3, düşünme bu kısa kararda işe yaramaz:** desteklenmedi. Düşünme mikro-F1'i artırdı, ama süreyi yaklaşık 4 katına çıkardı.
- **H4, LLM etiketiyle eğitilen öğrenci öğretmene ulaşır:** TF-IDF öğrencisi için desteklendi, Laya öğrencisi için reddedildi.

## Sınırlar

- Örnekler küçük: 150 ve 40 mesaj. Güven aralıkları geniş.
- deprem-ml BERT'in eğitim verisi belgelenmemiş. Bizim BERTurk aynı düzeye çıktığı için sızıntı işareti yok, ama kesin kanıt da değil.
- Sıfır atış etiket tanımlarını ben yazdım. Veri setinin etiketleme kuralları bilinmiyor.
  Bu uyumsuzluk sıfır atış sistemleri cezalandırıyor, en çok "Alakasiz" etiketinde.
- Laya için 4 soru biçimi doğrulamada denendi; LLM istemi ayarlanmadı. Bu asimetri Laya'nın lehine, yine de geride kaldı.
- Süreler yalnız CPU'da ölçüldü. GPU'da oranlar değişir: Laya model kartı T4'te 10 soru için 72 ms diyor.
- LLM'in sözle verdiği olasılıklar kaba: 0,05 adımlı.

## Colab adımı: ince ayar ve damıtma

`colab/jev_colab.ipynb` iki deneyi GPU'da yapar:

- **A. İnce ayar:** Laya, eğitim kümesinin insan etiketleriyle bir tur eğitilir. Kayıp log skoru (uygun bir skorlama kuralı).
  "Harekete geç / insana devret" başlığı, modelin kendi hatalarını işaretlemesi için birlikte eğitilir.
  Sıcaklık ve eşik doğrulama kümesinde seçilir.
- **B. Damıtma:** Qwen3-8B, yerel deneyle aynı model ve istemle, 3.000 eğitim mesajını etiketler.
  TF-IDF ve Laya bu olasılıklarla eğitilir. Hiç insan etiketi kullanılmaz: sıcaklık ve eşik de öğretmen etiketli mesajların %10'undan seçilir.
  Karşılaştırma için aynı mesajlarla, insan etiketiyle bir TF-IDF de eğitilir.

Adımlar:

1. colab.research.google.com > Dosya > Not defteri yükle > `colab/jev_colab.ipynb`.
2. Çalışma zamanı > Çalışma zamanı türünü değiştir > **T4 GPU**.
3. Çalışma zamanı > Tümünü çalıştır. Drive iznini ver.
4. Bitince Drive'daki `jev-deprem-colab/` klasörünü indir, bu klasöre `colab_results/` adıyla koy.
5. `python import_colab.py`, sonra `python evaluate.py`. Yeni sistemler tablolara ve grafiklere eklenir.

Notlar:

- Not defteri yerelde birkaç mesajla (`SMOKE = True`) baştan sona denendi. GPU'da tam koşu henüz yapılmadı.
- Laya kodu, Laya ağırlıkları ve veri, bu deneyde okunan sürümlere sabitlendi.
- `SAVE_MODEL = True`, ince ayarlı modeli Drive'a kaydeder (yaklaşık 1,3 GB). Model yerelde `vendor/laya` koduyla çalışır.
- Süreler yerel CPU ölçümüne göre raporlanır. İnce ayarlı Laya aynı mimari olduğu için sıfır atış Laya'nın süresini,
  TF-IDF öğrencileri de TF-IDF'in süresini alır. Colab'daki GPU süreleri bu tablolarla karşılaştırılamaz.
- `colab/jev_colab.py` kaynaktır. Değiştirirsen `python colab/build_notebook.py` ile not defterini yeniden üret.

## TÜBİTAK 2204-A raporu

`tubitak/2204A_proje_raporu_TASLAK.docx`, resmî 2026-2027 proje yazma şablonuna yazılmış taslaktır.
20 sayfaya sığmayan ek deneyler `tubitak/2204A_ek_belge_TASLAK.docx` dosyasındadır (E1–E21, 14 sayfa; başvuruda EK BELGELER
bölümüne yüklenir). Rapor Word'de tam 20 sayfadır ve sayfa 20'de yaklaşık dört satır boşluk kalır: yeni metin eklersen
taşar, önce Ek Belge'ye taşı.
`python tubitak/build_report.py` taslağı sonuç dosyalarından yeniden üretir; bütün sayılar `results/` klasöründen okunur.
Sarı vurgulu yerler öğrencinin dolduracağı ya da Colab sonuçlarıyla güncellenecek kısımlardır.
Resmî şablon, rehber, çağrı metni ve ön değerlendirme ölçütleri `tubitak/kaynak/` altındadır.

Taslak bir iskelettir. Çağrı metnine göre proje, öğrencinin kendi bilgi ve becerisiyle yapılmış olmalıdır.
Değerlendirme formuna göre çalışmanın proje ekibince geliştirilmediği anlaşılırsa proje elenir.
Metni kendi cümlelerinle yeniden yaz, kodları kendin çalıştır.
Yapay Zekâ Araçları Kullanım Beyanı `build_report.py` içindedir: kodun, tabloların ve metin taslağının büyük bölümü ÜYZ ile
üretildi; öğrencinin yaptıkları "İnsan müdahalesi" kısmında yazar. Bunlar değişirse beyanı da güncelle; jüriye söylediğinle
beyan aynı olmalı.

## Sonraki adımlar

1. Düşünme deneyini GPU'da 300 mesaja çıkar.
2. Simülasyona gönüllü hatası (etiket gürültüsü) ve zamanla değişen ihtiyaç dağılımı ekle.
3. Sessizlik radarını gerçek bir ekiple dene: listelenen yerlere keşif gönderip gerçekten sessiz olup olmadıklarına bak.
4. Jüri hazırlığı: `tubitak/juri_hazirlik.md`.
