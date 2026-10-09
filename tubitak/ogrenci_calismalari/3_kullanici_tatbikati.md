# 3. Kullanıcı tatbikatı

## Amaç

Jürilerin ortak sorusu şuydu: "Bu uygulama gerçek bir gönüllünün işini kolaylaştırıyor mu?" Bu tatbikatta 6–10 kişi aynı türden mesajları önce elle, sonra uygulamayla işler. Ya da sıra tersine çevrilir. Ölçülenler şunlar:

- mesaj başına süre,
- bulunan ve kaçırılan kurtarma talebi,
- yanlış kurtarma alarmı,
- bütün etiketleri doğru olan mesaj oranı,
- tatbikat sonunda SUS kullanılabilirlik puanı (`4_sus_anketi.md`).

Bu, simülasyondaki "gönüllü" varsayımını gerçek insanlarla sınar. Rapordaki en güçlü yeni kanıt bu olur.

## Hazırlık (1 akşam)

1. Katılımcı bul: 6–10 kişi (sınıf arkadaşları, öğretmenler; mümkünse bir izci, AKUT ya da afet kulübü gönüllüsü).
2. İzin ve onamları al (`README.md` ve `onam_formlari.md`): gönüllü katılım formu ve 18 yaş altındakiler için veli onam formu. Okulda yapılıyorsa okul yönetimine ve danışman öğretmene haber ver.
3. Mesaj setlerini üret:

   ```bash
   python tubitak/ogrenci_calismalari/tatbikat_setleri.py 60
   ```

   İki set çıkar: A ve B. Her birinde 60 mesaj ve 30 kurtarma talebi var. Cevap anahtarını kimseye gösterme. Mesajlar veri setindeki gerçek mesajlardır; kişisel bilgiler maskelenmiştir. Yine de kopya dağıtma, iş bitince dosyaları sil.
4. Uygulamayı internet kapalıyken açıp dene: `python app/server.py`, sonra tarayıcıda `http://localhost:8765/?katilimci=K1`. Adresteki `katilimci` kodu tatbikat modunu açar. Bu modda düzeltmeler modelin eğitim dosyasına yazılmaz; yalnız indirilen CSV dosyasına girer.

## Uygulama (kişi başına yaklaşık 35 dakika)

Yarı katılımcılar şu sırayı izler:

| Grup | Önce | Sonra |
|---|---|---|
| 1 (K1, K3, K5…) | A seti elle | B seti uygulamayla |
| 2 (K2, K4, K6…) | B seti elle | A seti uygulamayla |

Böylece set ve sıra etkisi dengelenir (karşı dengeleme).

**Elle koşulu.** Katılımcı `tatbikat_A_el.csv` (ya da B) dosyasını Excel'de açar. Her mesaja uyan etiketlerin altına 1 yazar. Hiçbir ihtiyaç yoksa "alakasiz" sütununa 1 yazar; tamamen boş bırakılan satır "karar verilmedi" sayılır. Başlangıçta ve bitişte kronometreyle süreyi tut. Dosyayı `K1_A_el.csv` adıyla kaydet.

**Uygulama koşulu.** Katılımcı `http://localhost:8765/?katilimci=K1` adresinde "Dosyadan yükle" ile `tatbikat_B.txt` dosyasını açar. Önce insan kontrolü kuyruğundaki mesajları düzeltip "Onayla ve kaydet"e basar, sonra otomatik kararlara göz atar. Bittiğinde "Sonuçları CSV indir"e basar. Dosya `tatbikat_K1.csv` adıyla iner. Süreyi yine kronometreyle tut.

Önce her katılımcıya 2 dakikalık bir alıştırma yaptır (uygulamada `?demo` ile uydurma mesajlar). Etiket tanımlarını iki koşulda da aynı kâğıtla ver; yani senin `1_kendi_etiketlemen.md` kılavuzunla.

Sonunda SUS anketini doldurt ve kısa bir açık soru sor: "En çok neyi beğendin, neyi değiştirirdin?"

## Puanlama

`tatbikat_sureler.csv` dosyasını doldur:

```
katilimci;kosul;set;dosya;dakika
K1;el;A;K1_A_el.csv;14,5
K1;uygulama;B;tatbikat_K1.csv;6,0
```

Sonra şunu çalıştır:

```bash
python tubitak/ogrenci_calismalari/tatbikat_puanla.py tatbikat_sureler.csv
```

Her katılımcı ve koşul için ölçüler, en altta da iki koşulun ortalaması ve farkı çıkar. 5 ve daha fazla katılımcı varsa Wilcoxon işaretli sıralar testi de yapılır.

## Dürüst yorum

- Katılımcı sayısı az olduğu için sonuç bir **ön deneme**dir. Raporda böyle yaz.
- Uygulama koşulunda model kararı veriyor, katılımcı yalnız belirsizleri düzeltiyor. Bu yüzden "tam doğru mesaj oranı" uygulamada daha düşük çıkabilir; bunu sakla değil, tartış.
- Asıl soru şu: Uygulama, kurtarma taleplerini kaçırmadan zamanı ne kadar kısaltıyor?
- Katılımcıların gerçek bir afet ortamında olmadığını ve mesajların sınıf ortamında işlendiğini sınırlılıklara yaz.

## Rapora nasıl girer?

Yöntem bölümüne bir paragraf: katılımcı sayısı, kim oldukları, karşı dengeleme, iki set, izin ve onamların alındığı. Bulgular bölümüne bir tablo (koşul × ölçü) ve SUS puanı. Bu bölüm, sınırlılıklardaki "uygulama gerçek gönüllülerle denenmemiştir" maddesinin yerini alır.
