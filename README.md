# LuminaCam — Ücretsiz Native iPad/iOS Pro FaceCam Sistemi

iPad'inizi (özellikle **iPad 10. nesil / iPadOS 27** ve tüm modern iPad/iPhone modelleri) yıllık ücretli geliştirici hesabı veya abonelik ödemeden **4K / 1080p 60 FPS** stüdyo kalitesinde FaceCam'e dönüştüren native Swift + Windows Studio sistemi.

## Öne Çıkan Özellikler
- **Yüksek Kalite Donanım Kodlaması (VideoToolbox):** 4K 30/60 FPS ve 1080p 60 FPS, **60 Mbps'e kadar** düşük gecikmeli H.264 High Profile akış.
- **USB-C Kablolu & Wi-Fi Bağlantı:** USB-C kablosuyla sıfıra yakın gecikme ve düşük pil tüketimi (artı Wi-Fi desteği).
- **Tam Pro Kamera Kontrolleri (PC'den Canlı Yönetim):**
  - Ön Ultra Geniş (Center Stage) & Arka 4K Lens seçimi
  - Manuel / Kilitli **ISO, Enstantane, Pozlama EV, Odak ve Beyaz Dengesi (Kelvin/Tint)**
  - **Portre Arka Plan Bulanıklığı (Bokeh)** (Apple Vision Neural Engine)
  - 6 Sinema/Stüdyo Renk Profili + Parlaklık, Kontrast, Doygunluk, Keskinlik, Sıcaklık, Vinyet
  - Zoom, Aynalama, Döndürme, Stabilizasyon, 3×3 Kadraj Izgarası
- **Pil & Isınma Koruması (Stealth Mode):** Tek tıkla iPad ekran parlaklığını %0'a indirir ve yerel önizlemeyi durdurur.
- **OBS Studio & Sanal Kamera:** OBS, Discord, Zoom, Meet için doğrudan **OBS Virtual Camera** desteği + `/obs` Browser Source temiz yayını.

---

## 1. Adım: `.ipa` Dosyasını GitHub Actions'tan İndirme
1. Bu depoyu GitHub'da açın ve **Actions** sekmesine girin.
2. **Build LuminaCam iOS IPA** iş akışının tamamlanmasını bekleyin (~2-3 dakika).
3. En alttaki **Artifacts** bölümünden **`LuminaCam-iOS-IPA`** dosyasını indirip ZIP'ten `LuminaCam.ipa` dosyasını çıkarın.

## 2. Adım: Windows'tan iPad'e Ücretsiz Kurulum (Sideloadly veya AltStore)
Ücretsiz standart Apple ID ile kurabilirsiniz:
1. Windows'ta **Sideloadly** (veya **AltStore**) ve **Apple Devices / iTunes** sürücülerini kurun.
2. iPad'inizi USB-C kablosuyla bilgisayara bağlayın ve "Bu Bilgisayara Güven" deyin.
3. Sideloadly'ye `LuminaCam.ipa` dosyasını sürükleyip kendi ücretsiz Apple ID'nizle **Start** deyin.
4. iPad'de **Ayarlar → Genel → VPN ve Aygıt Yönetimi** bölümünden geliştirici profilinize **Güven** verin (Geliştirici Modu isterse **Ayarlar → Gizlilik ve Güvenlik → Geliştirici Modu**'nu açın).

> **Not:** Ücretsiz Apple ID ile imzalanan uygulamalar 7 günde bir yenilenir. **AltStore** kullanırsanız aynı Wi-Fi'da arka planda otomatik yenilenir.

## 3. Adım: Windows'ta LuminaCam Studio'yu Çalıştırma
1. Proje klasöründeki **`start_studio.bat`** dosyasına çift tıklayın (tarayıcıda `http://127.0.0.1:47475` açılır).
2. iPad'de **LuminaCam** uygulamasını açın.
3. **USB-C Kablo** (önerilen) veya **Wi-Fi** (iPad ekranında yazan IP adresi) seçip **Bağlan**'a tıklayın.
4. Üstten **Sanal Kamera** butonunu açarak OBS/Discord'da doğrudan kullanın veya OBS'e `http://127.0.0.1:47475/obs` Browser Source ekleyin.
