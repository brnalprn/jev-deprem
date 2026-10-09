# 4. SUS kullanılabilirlik anketi

Sistem Kullanılabilirlik Ölçeği (System Usability Scale, SUS) 10 maddelik kısa bir ankettir (Brooke, 1996). Ücretsiz kullanılabilir; raporda kaynağını göstermek yeterlidir. Aşağıdaki Türkçe metin bir çalışma çevirisidir. Yayımlanmış bir Türkçe uyarlamasını kullanırsan onun kaynağını yaz ve kullanım koşullarını kontrol et (proje rehberi anketler için bunu istiyor).

Tatbikatın sonunda her katılımcıya uygulama için doldurt. Her madde: 1 = kesinlikle katılmıyorum … 5 = kesinlikle katılıyorum.

1. Bu uygulamayı sık sık kullanmak isterim.
2. Uygulamayı gereksiz yere karmaşık buldum.
3. Uygulamanın kullanımı kolaydı.
4. Bu uygulamayı kullanabilmek için teknik bilgisi olan birinin yardımına ihtiyaç duyarım.
5. Uygulamanın çeşitli işlevleri iyi bir şekilde bir araya getirilmiş.
6. Uygulamada çok fazla tutarsızlık olduğunu düşündüm.
7. Çoğu insanın bu uygulamayı çok çabuk öğreneceğini düşünüyorum.
8. Uygulamayı kullanmak çok zahmetliydi.
9. Uygulamayı kullanırken kendimi güvende hissettim.
10. Bu uygulamayı kullanmaya başlamadan önce çok şey öğrenmem gerekti.

## Puan

- Tek numaralı maddeler (1, 3, 5, 7, 9): puan − 1.
- Çift numaralı maddeler (2, 4, 6, 8, 10): 5 − puan.
- Toplamı 2,5 ile çarp. Sonuç 0–100 arasıdır.

Kabaca 68 ortalama sayılır; 80'in üstü iyi kullanılabilirliktir.

Cevapları `sus.csv` dosyasına yaz (`katilimci;s1;s2;…;s10`) ve şunu çalıştır:

```bash
python tubitak/ogrenci_calismalari/sus_puanla.py sus.csv
```

Raporda ortalamayı, en düşük ve en yüksek puanı ve katılımcı sayısını ver. Kaynakçaya şunu ekle:

Brooke, J. (1996). SUS: A "quick and dirty" usability scale. In P. W. Jordan, B. Thomas, B. A. Weerdmeester, & I. L. McClelland (Eds.), *Usability evaluation in industry* (pp. 189–194). Taylor & Francis.
