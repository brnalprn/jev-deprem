# 1. Kendi etiketlemen

## Amaç

Veri setindeki etiketleri üç gönüllü çoğunluk oyuyla vermiş. Test mesajlarının yaklaşık üçte birinde gönüllülerden biri farklı düşünmüş. Raporda, modelin hatalarının yarısından fazlasının bu tartışmalı mesajlarda olduğu yazıyor.

Bu çalışmada mesajları **sen** etiketleyeceksin. Böylece üç şey elde edersin:

1. Kendi yazdığın bir **etiketleme kılavuzu**. Bu, projede senin elinden çıkmış en görünür emek olur.
2. Senin etiketlerinle veri setinin etiketleri arasındaki uyum (**Cohen kappa**). Bu sayı "görev ne kadar belirsiz?" sorusuna cevap verir.
3. İsteğe bağlı olarak ikinci bir etiketleyici (sınıf arkadaşın) ile aranızdaki uyum. Bu, en güçlü sonuçtur.

## Adımlar

1. **Kılavuzu yaz (1 akşam).** `tubitak/` altındaki ek belgede (E7) etiket tanımları var. Onları okumadan önce kendi tanımlarını yaz: her etiket için bir cümle, bir "dahil" örneği, bir "dahil değil" örneği. Özellikle zor durumlara karar ver:
   - Yalnız adres yazan mesaj kurtarma talebi mi?
   - "Haber alamıyorum" diyen mesaj kurtarma talebi mi?
   - Ekipman istemeden ekip isteyen mesaj "arama ekipmanı" mı?

   Örnekleri kendin uydur; gerçek mesaj kopyalama.
2. **Etiketleme dosyasını üret.** Proje klasöründe şunu çalıştır:

   ```bash
   python tubitak/ogrenci_calismalari/etiketleme_dosyasi.py 300
   ```

   Betik, test kümesinden rastgele 300 mesaj seçer ve `etiketleme_300.csv` dosyasını yazar. Dosyada mesaj metni ve 11 boş sütun vardır. Veri setinin etiketleri bu dosyada **yoktur**; böylece cevapları görmeden etiketlersin. Gerçek mesajlar kişisel bilgi içerebilir. Dosyayı kimseyle paylaşma, internete yükleme; iş bitince sil.
3. **Etiketle (2 akşam).** Dosyayı Excel'de aç. Her mesaj için uyan etiketlerin altına 1 yaz. Kendi kılavuzuna uy. Yaklaşık 300 mesaj, mesaj başına 15–20 saniye demektir; bu 1,5 saat eder. Süreni de not et; bu da bir bulgudur.
4. **İkinci etiketleyici (isteğe bağlı).** Bir arkadaşına yalnız kılavuzunu ver, aynı dosyanın bir kopyasını etiketlesin. Önce gönüllü katılım formunu imzalat (bkz. `onam_formlari.md`).
5. **Uyumu hesapla.**

   ```bash
   python tubitak/ogrenci_calismalari/kappa.py etiketleme_300.csv
   python tubitak/ogrenci_calismalari/kappa.py etiketleme_300.csv arkadas_300.csv
   ```

   İlk komut senin etiketlerini veri setiyle, ikincisi arkadaşınınkiyle karşılaştırır. Çıktıda her etiket için kappa değeri ve ortalaması vardır.

## Kappa nasıl okunur?

Kappa, iki etiketleyicinin rastlantının ötesinde ne kadar uyuştuğunu ölçer. 1 tam uyum, 0 rastlantı düzeyidir. Kabaca 0,6–0,8 iyi, 0,8 üstü çok iyi uyum sayılır.

Hesabın mantığını kâğıt üzerinde anlatabilmelisin: gözlenen uyum (p_o) ile rastlantıyla beklenen uyum (p_e) bulunur ve kappa = (p_o − p_e) / (1 − p_e) hesaplanır. Jüri bunu sorabilir.

## Rapora nasıl girer?

Yöntem bölümüne iki cümle, Bulgular'a bir küçük tablo yeter. Örnek:

> "300 test mesajı, öğrencinin yazdığı etiketleme kılavuzuyla ayrıca etiketlenmiştir (yaklaşık X saat). Öğrencinin etiketleri ile veri setinin etiketleri arasındaki ortalama Cohen kappa X'tir; en düşük uyum Y ve Z etiketlerindedir."

Sonra şunu karşılaştır: kappa'nın düşük olduğu etiketler, modelin en çok yanıldığı etiketlerle (ek belge E10) aynı mı? Aynıysa "hatalar etiketleme belirsizliğinden" sonucu güçlenir. Bu karşılaştırmayı kendi cümlelerinle yaz.
