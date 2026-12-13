---
title: "ESP32-P4XとESP32-P4のIOの違い ─ Pin 54が電源ピンに変わった"
emoji: "🔌"
type: "tech"
topics: ["esp32", "esp32p4", "マイコン", "電子工作", "ハードウェア"]
published: false
---

ESP32-P4は2026年にチップリビジョンv3.x（通称 **ESP32-P4X**）へ移行しました。別チップのような名前ですが、中身はESP32-P4のリビジョン違いです。とはいえ **ピン定義が1本変わっていて、基板の作り直しが必要になる** など、ハードウェア設計者には見逃せない変更があります。

この記事では、Espressifの公式資料（PCN・v3.xユーザーガイド）をもとに、**IO関連の違い** をまとめます。

## 前提：P4Xとは

- ESP32-P4 rev v1.x → 旧品（v1.3はEOL予定）
- ESP32-P4 rev v3.x → **ESP32-P4X**（型番末尾に `X`。例：ESP32-P4NRW16X / ESP32-P4NRW32X）
- 開発ボードも `ESP32-P4X-Function-EV-Board` などのP4X版に置き換わっています
- パッケージ（QFN104, 10×10 mm）とGPIO数（55本）は **変わっていません**

変更点は大きく「基板の設計変更が必要なもの」と「チップ側の機能追加・修正」に分かれます。

```mermaid
%%{init: {'theme':'base','themeVariables':{'lineColor':'#475569','fontFamily':'Noto Sans CJK JP, sans-serif','fontSize':'15px'},'flowchart':{'padding':14,'nodeSpacing':50,'rankSpacing':60,'curve':'linear'}}}%%
flowchart LR
    A("ESP32-P4<br/>rev v1.x"):::gray --> B("ESP32-P4X<br/>rev v3.x"):::amber
    B --> C("基板変更が必要<br/>Pin 54 / USB_DP / DCDC"):::red
    B --> D("機能追加・修正<br/>IOホールド / USB / MIPI / I2S"):::blue
    B --> E("変更なし<br/>GPIO 55本 / QFN104"):::green
    classDef blue fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#111827
    classDef amber fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#111827
    classDef gray fill:#f3f4f6,stroke:#6b7280,stroke-width:2px,color:#111827
    classDef green fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#111827
    classDef red fill:#fee2e2,stroke:#dc2626,stroke-width:2px,color:#111827
```

## IO関連の違い一覧

| 項目 | ESP32-P4（v1.x） | ESP32-P4X（v3.x） | 影響 |
|---|---|---|---|
| Pin 54 | NC（未接続） | **VDD_HP_1（HP電源ピン）** | 基板変更 |
| USB_DPピン | 1 MΩ抵抗を接続 | 抵抗を削除 | 基板変更 |
| DCDC周辺回路 | 実装しない | 499 kΩ×2 + 22 pF の接続が必須 | 基板変更 |
| Deep-sleep中のIOホールド | 一部のIOのみ | 全IO（Pad 0〜56）をホールド可能 | 機能追加 |
| GPIOマトリクス | — | EMAC PPS / パラレルTX_CS信号を出力可能 | 機能追加 |
| USB 2.0 OTG | — | Low-speedモードビット、PHYのプルアップ/プルダウン制御、PHYステータスレジスタを追加 | 機能追加 |
| MIPI CSI / CAM | — | 受信前の色変換（RGB888→RGB565、YUV422→YUV420）とバイトスワップ、DMAフロー制御 | 機能追加 |
| MIPI DSI | — | APLLをPHY参照クロックに追加、YUV420・グレースケール対応 | 機能追加 |
| I2S | — | 160 MHzクロック源を追加 | 機能追加 |
| タッチセンサ | ベースライン更新にバグあり | 検出方式を変更し、バグを修正 | 修正 |
| MSPI（Flash/PSRAM） | PSRAMの非アライメントDMA読み出しで古いデータが返るバグ | 修正、Flash電源の急速放電を追加 | 修正 |
| その他 | デバッグプローブポートあり | 削除、BODしきい値変更 | 変更 |

※「—」はv3.x資料に新しい側の変更点しか書かれておらず、旧版の挙動が明記されていない項目です。ADC・SDIO・LP GPIOのピン割り当てについては変更の記載はありませんでした。

## ハードウェア設計で注意すること

### 1. Pin 54が電源ピンになった

最大の変更点です。v1.xではNCだったPin 54が、v3.xでは **VDD_HP_1** というHPドメインの電源ピンになりました。v1.x向けに設計した基板では、ここが未接続のままか、別の配線とつながっている可能性があります。

### 2. USB_DPの1 MΩ抵抗を外す

v1.xのリファレンス回路にあったUSB_DP（D+）の1 MΩ抵抗は、v3.xでは不要（NC）になりました。

### 3. DCDC周りに部品を追加

v1.xのリファレンス回路で「実装しないでください」とされていた499 kΩ抵抗2個と22 pFコンデンサ1個が、v3.xでは **実装必須** になりました。

この3点のため、**v1.x向けの基板はそのままではv3.xチップで使えず、改版か改造が必要** になる場合があります。詳細は最新の「ESP32-P4 ハードウェア設計ガイドライン」を確認してください。

## ソフトウェアで注意すること

- v3.xには **ESP-IDF v5.5.3以降、またはv6.0以降** が必要です
- `CONFIG_ESP32P4_SELECTS_REV_LESS_V3` は `n` にします（一部のIDFバージョンで `y` になっていると、書き込みや起動に失敗します）
- **v1.xとv3.xのファームウェアイメージには互換性がありません**。両方のリビジョンを扱う製品ではビルドを分ける必要があります

## リビジョンの見分け方

チップ表面の製造コードで判別できます。

- Rev 3.0：`XFXX`
- Rev 3.1：`XGXX`

市販ボードは「ESP32-P4」とだけ書かれてv1チップが載っていることもあるので、購入前にリビジョンを確認しておくと安心です。

## まとめ

- P4Xは「P4のrev v3.x」。パッケージとGPIO数は同じ
- **Pin 54、USB_DPの抵抗、DCDC周辺回路の3点で基板変更が必要**
- IOホールド、GPIOマトリクス、USB OTG、MIPI、I2Sなどの機能が追加され、タッチやMSPIのバグも修正
- ファームウェアはESP-IDF v5.5.3以降で、リビジョン別にビルドする

## 参考資料

- [ESP32-P4 Chip Revision v3.x User Guide（Espressif）](https://documentation.espressif.com/esp32-p4-chip-revision-v3.x_user_guide_en.pdf)
- [PCN202600801 ESP32-P4 Chip Revision v3.2 Upgrade（Espressif）](https://documentation.espressif.com/en/PCN202600801_ESP32-P4_Chip_Revision_v3.2_Upgrade_Chip_Revision_v1.3_Demand_Collection_and_EOL_Plan_Description.html)
- [ESP32-P4 系列芯片技术规格书（Espressif）](https://documentation.espressif.com/esp32-p4_datasheet_cn.pdf)
- [ESP32-P4 revision 3.0 gains new power rail, requires new PCB design and firmware（CNX Software）](https://www.cnx-software.com/2026/03/23/esp32-p4-revision-3-0-gains-new-power-rail-requires-new-pcb-design-and-firmware/)
