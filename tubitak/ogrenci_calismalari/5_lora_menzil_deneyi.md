# 5. LoRa menzil deneyi

## Amaç

Jüri "İnternet yokken mesaj bilgisayara nasıl gelecek?" diye soracak. Bu deneyde, internet ve GSM olmadan, düşük güçlü uzun menzilli radyo (LoRa) ile kısa mesajların koordinasyon bilgisayarına ne kadar uzaktan ve ne kadar güvenilir ulaştığını **sen** ölçeceksin. Yazılım tarafı hazır (`app/lora_kopru.py`). Donanımı kurmak ve ölçmek senin işin. Bu, jürinin en çok istediği "öğrencinin kendi emeği" kanıtına da birebir uyar.

LoRa, depremzede için değildir; onların elinde bu cihaz olmaz. LoRa'nın yeri şu iki bağlantıdır:

- mahalledeki gönüllü ya da muhtarlık ile koordinasyon bilgisayarı arasındaki hat,
- koordinasyon bilgisayarı ile sahadaki ekip arasındaki hat.

## Malzeme

- 3 adet LoRa radyolu ESP32 kartı ve antenleri. Kart üzerinde LoRa çipi olan hazır kartlar en kolayıdır. Elindeki ESP32'ye ayrı bir LoRa modülü (SX1276 ya da SX1262) bağlamak da mümkün.
- Kartlara açık kaynaklı Meshtastic yazılımı yüklenir (bir kez, internetli bir bilgisayardan, web tabanlı yükleyiciyle).
- Bir dizüstü (uygulama ve köprü bunda çalışır), bir telefon (Meshtastic uygulaması, Bluetooth ile karta bağlanır), powerbank.

**Mevzuat.** Türkiye'de kısa mesafe telsiz cihazları için 868 MHz bandı kullanılabilir, ama bant ve görev döngüsü (yayın süresi) sınırları vardır. Kartları bu banda ve bölge ayarına (EU_868) göre kur. BTK'nın kısa mesafe erişimli telsiz cihazları kurallarını oku ve raporda bunu belirt. Kartın frekansını satın almadan önce kontrol et.

## Kurulum

1. İki kartı aynı kanal ve aynı bölge ayarıyla kur. Biri dizüstüne USB ile bağlı "ağ geçidi", diğeri sahada "saha kartı".
2. Dizüstünde uygulamayı ve köprüyü çalıştır:

   ```bash
   python app/server.py --yerel-ag
   ```

   ```bash
   pip install meshtastic
   ```

   ```bash
   python app/lora_kopru.py --meshtastic COM5
   ```

   COM numarasını Aygıt Yöneticisi'nden bul.
3. Telefondaki Meshtastic uygulamasından saha kartıyla bir mesaj gönder. Mesaj uygulamanın gelen kutusunda "[LoRa]" etiketiyle görünmeli.
4. Panoda bir ekibe görev ata ve onayla. Görev saha kartına "GOREV ..." mesajı olarak gelmeli.
5. Saha kartından `DURUM <ekip kodu> <görev no> tamamlandi` yaz. Görevin durumu panoda değişmeli.

## Ölçüm

Ağ geçidini sabit bir yere koy (evinin ya da okulun üst katı). Saha kartıyla şu noktalara git:

- 100 m, 250 m, 500 m, 1 km, 2 km ve sonrası;
- en az iki ortamda: açık alan ve binaların arası.

Her noktada:

- 20 numaralı mesaj gönder (`TEST 1`, `TEST 2`, …),
- kaç tanesinin geldiğini, gecikmeyi ve RSSI ile SNR değerlerini not et (köprü RSSI'yi yazar),
- noktanın konumunu ve ortamı (bina, ağaç, tepe) not et.

Üçüncü kartı aradaki yüksek bir noktaya koyup (aktarıcı) menzilin ne kadar arttığını da ölç. Meshtastic mesajları kartlar arasında aktarır.

## Rapora nasıl girer?

- Bir tablo: mesafe × ortam × gelen mesaj oranı × ortalama RSSI.
- Bir grafik: mesafeye göre teslim oranı.
- Bir paragraf: kısa mesajlar kaç metreye kadar güvenilir ulaştı, aktarıcı ne kadar fark yarattı, en uzun talep kaç bayta sığdı.
- Sınırlılık: Enkaz bölgesinde binalar ve parazit menzili düşürür. Ölçümün yapıldığı ortamı dürüstçe yaz.

Bu deney yapılmadan raporda LoRa için bir sonuç iddia etme. Şu an LoRa raporda yalnız "öneri" olarak geçiyor.
