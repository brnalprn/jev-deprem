# 2. Uzman görüşmesi

## Amaç

Uygulamadaki maliyet oranları (kurtarma için r = 9, sağlık için 4, arama ekipmanı için 3, diğer ihtiyaçlar için 2) bir varsayım. Yapay zekâ önerdi, kimse sahada doğrulamadı. Jürilerin hepsi "r = 9'u kim, neye göre seçti?" diye sordu.

Bu görüşmede oranları bir afet uzmanından alacaksın. Ayrıca gereksinimlerin (G1–G6) sahada gerçekten gerekli olup olmadığını öğreneceksin.

## Kime sorulur?

Öncelik sırası:

1. 2023 depreminde arama-kurtarma ya da yardım koordinasyonunda çalışmış biri (AFAD, AKUT, Kızılay, belediye afet birimi, 112).
2. 2023'te sosyal medyadaki yardım mesajlarını ayıklayan gönüllü yazılımcı ekiplerinden biri.
3. Okulundaki afet ve acil durum sorumlusu öğretmen, sivil savunma uzmanı.

Bir kişi yeter, iki ya da üç kişi daha iyi olur. Görüşmeden önce gönüllü katılım formunu imzalat (`onam_formlari.md`). Kurumu adına konuşmuyorsa raporda kurum adı değil görevi yazılır.

## Görüşme (30–45 dakika)

Önce 2 dakikada projeyi anlat: mesajlar otomatik sınıflanıyor, emin olunmayanlar gönüllüye gidiyor, kurtarma taleplerini kaçırmamak için eşik düşük tutuluyor. Uygulamayı göster (`?demo` ile uydurma mesajlar).

**A. İş akışı**

1. 2023'te yardım mesajları size nasıl ulaşıyordu? Kim okuyordu, nasıl ayıklanıyordu?
2. Bir mesajdan ekip yönlendirmeye kadar en çok zaman alan adım neydi? (adres bulma, doğrulama, tekrar eden mesajlar, önceliklendirme…)
3. İnternet ya da elektrik kesildiğinde ne yapıyordunuz?

**B. Maliyet oranları.** Bu bölümü sayıyla cevaplatmak önemli.

4. "Tek bir gerçek enkaz talebini kaçırmamak için kaç yanlış alarmı kontrol etmeye razı olursunuz?"
   - Bu soru, kaçırmanın bedelinin yanlış alarmın bedeline oranını (r) sorar. Cevap 9 ise r = 9 demektir.
   - Cevap doğrudan gelmezse seçenek sun: 2, 5, 10, 20, 50.
5. Aynı soruyu sağlık (ilaç, ambulans), arama ekipmanı (kepçe, projektör) ve barınma ya da gıda için sor.
6. Bir yanlış alarmı kontrol etmek ortalama kaç dakika sürer? Bir ekip bir saatte kaç yanlış alarmı kaldırabilir?

**C. Gereksinimler**

7. Şu altı özelliğin önemini 1–5 arasında puanlar mısınız: çevrim dışı çalışma, hız, kurtarmayı kaçırmama, emin olunmayanı insana bırakma, kişisel verinin gizlenmesi, gönüllü düzeltmesiyle öğrenme.
8. Eksik bir özellik var mı? Örneğin adresin haritada gösterilmesi, talebin "tamamlandı" diye kapatılması, aynı binadan gelen mesajların birleştirilmesi.
9. Bu tür bir aracı hangi birim, hangi aşamada kullanabilir?

## Cevaplar koda nasıl girer?

1. `app/policy.py` içindeki `COST_RATIO` sözlüğünde uzmanın verdiği değerleri yaz. Eşik otomatik olarak 1 / (1 + r) olur.
2. Şunu çalıştır:

   ```bash
   python evaluate_policy.py
   ```

3. `results/policy.json` içinde `cost_based` bölümündeki kaçırılan kurtarma talebi ve kurtarma kesinliği değişir. Eski (r = 9) ve yeni (uzman) değerlerle bir tablo yap.
4. Rapordaki "Maliyet oranları ÜYZ'nin önerisiyle belirlenmiştir" sınırlılığını şöyle değiştir: "Maliyet oranları bir afet koordinasyon uzmanıyla yapılan görüşmede belirlenmiştir."
5. Şekil 3'teki (sol) eğride uzmanın oranını işaretle.

## Rapora nasıl girer?

Yöntem bölümüne bir paragraf yeter: kiminle, hangi tarihte, ne kadar süre görüşüldü, hangi sorular soruldu. Bulgular'a da şunlar girer: verilen oranlar, bu oranlarla kaçırılan talep ve yanlış alarm sayısı, gereksinim puanları. Uzmanın önerdiği eksik özellikleri "Öneriler" bölümüne yaz.
