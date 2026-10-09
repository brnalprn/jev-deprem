# 6. Gecikme ipuçlarını ve sessiz yerleri kendin kontrol et

## Amaç

Raporun "ihtiyacın büyüklüğü ve gecikmeler" ile "sessizlik radarı" bölümleri iki varsayıma dayanıyor:

1. Kuralların mesajlardan okuduğu ipuçları ("4 gündür", "ekip gelmedi", "çalışmayı bırakmışlar", "ses geliyor") mesajın gerçekten
   söylediği şeydir.
2. Radarın "mesaj gelmeyen" dediği yerler gerçekten mesaj gelmeyen yerlerdir; yani yer adı çıkarılırken kaçırılmamış,
   başka biçimde yazılmamış, yerleşim olmayan bir yer değildir.

Şu an birincisini yalnız bir yapay zekâ oturumu 200 örnekte okuyarak kontrol etti (1 yanlış, 5 sınırda). Bu insan kontrolü
değildir ve raporda böyle yazıyor. İkincisi hiç kontrol edilmedi; radar gerçek ekiplerle de denenmedi. Jüri bunları sorarsa
"kendim baktım, şu kadar yanlış çıktı" diyebilmen için iki küçük kontrol var.

## A. Gecikme ipuçları (yaklaşık 2 saat)

```bash
python tubitak/ogrenci_calismalari/gecikme_kontrol.py ornek
```

Proje klasöründe `gecikme_ornek.csv` oluşur: her ipucundan 40 rastgele mesaj (bekleme süresi, ekip gelmedi, çalışma yarıda
kaldı, ekip yetersiz, yaşam belirtisi), toplam 200 satır. Yapay zekâ oturumunun okuduğu örneklerin aynısıdır. Her satırda
kodun ne okuduğu ("120 saattir bekliyor", "ekip gelmemiş"), mesajın o kısmı ve tamamı var.

- `dogru_mu` sütununa **e** (kodun okuduğu doğru), **h** (yanlış) ya da **s** (sınırda) yaz.
- Yanlış: mesaj söylenenin tersini ya da başka bir şeyi söylüyor ("ekip gitmiş" gibi ilk gün gelip ayrılan değil,
  yarıda bırakan ekip sayılmış; "6 saat sonra" gelecekteki bir zaman olmuş).
- Sınırda: iki türlü okunabilir ("ekip var ama araç yok, hiçbir yardım yok" gibi).
- Önce kendin oku, kodun okuduğuna bakmadan karar ver; sonra karşılaştır.

```bash
python tubitak/ogrenci_calismalari/gecikme_kontrol.py puanla
```

Her ipucu için yanlış sayısını ve %95 güven aralığını, yanında yapay zekâ oturumunun sayılarını yazar. Yanlış oranı yüksek çıkan
ipucunu raporda "yaklaşık" diye anmak ya da kuralı düzeltmek gerekir (`app/gecikme.py`; düzeltince `python check_need.py` ile
sayıları yeniden üret, rapor sayıları `results/need_magnitude.json` dosyasından okunur).

## B. Sessiz yerler (yaklaşık 1 saat)

```bash
python tubitak/ogrenci_calismalari/gecikme_kontrol.py yerler
```

`sessiz_yerler.csv` radarın en sessiz bulduğu 20 yeri listeler (il, ilçe, mahalle, nüfus, beklenen mesaj). Her yer için:

- `haritada_var`: Google Haritalar'da ya da bir harita sitesinde bu adla bir mahalle veya köy var mı? (e/h)
- `yerlesim_mi`: orası bugün de yerleşim yeri mi (sanayi alanı, boş arazi, bir mahalle birleşmesi değil)? (e/h)
- `baska_yazilis`: mesajlarda bu yerin adı başka biçimde yazılmış olabilir (Serinyol / Seriniyol gibi). Veri dosyasında adın
  bir bölümünü ara; buluyorsan yazılışı yaz. Bu, radarın "yanlış sessiz" demesinin en olası nedenidir.

Sonra `puanla` komutu sayıları yazar. Başka yazılış bulursan `app/location.py` bunu tanımıyordur (takma ad listesi şu an yalnız
il ve ilçe için var; mahalle için eklemek gerekir). Düzelttikten sonra `python check_silence.py` ile sessiz yer listesini yeniden
üret ve değişen sayıları rapora işle.

## Ne kazandırır

- Gecikme ve sessizlik bölümlerindeki "yalnız yapay zekâ okudu" sınırlılığı, "öğrenci 200 örneği okudu, şu kadar yanlış çıktı"
  olur; sahiplik ve doğrulama kanıtı sağlar.
- Radarın en zayıf noktası (yer adı çıkarmada kaçırma) ölçülmüş olur.

## Sonuçları rapora koyarken

- Okuma kontrolünün yapıldığını ve kimin yaptığını yaz; Yapay Zekâ Araçları Kullanım Beyanı'nı güncelle.
- Sonuçlar bu klasördeki örneklerle sınırlı: 40 mesaj, seyrek ipucunda (yarıda kalmış) güven aralığı geniş.
- Sessiz yerlerin "gerçekten sessiz" olduğunu bu kontrol göstermez; yalnız yer adı ve yerleşim hatalarını eler. Gerçek kontrol,
  ekibin gidip bakmasıdır (radar bunun için keşif görevi önerir).
- `gecikme_ornek.csv` gerçek mesaj içerir: işin bitince sil, rapora ve videoya koyma.
