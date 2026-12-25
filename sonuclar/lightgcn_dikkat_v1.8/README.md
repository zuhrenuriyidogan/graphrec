# LightGCN-dikkat (v1.8, Kaggle A hesabı)

Seçilen ayar: baz (`optuna_000`; d 64, 2 katman, lr 0,001, l2 0,0001, τ 14). K33: en iyi denemenin val 3 seed
ortalaması (0,01172) bazı (0,01135) 0,001'den fazla geçmedi.

## sabit_epoch (K35)

`ana` en iyi epoch: val 12 / 7 / 15, cv1 7, cv2 15. Alt medyan: **`sabit_epoch = 12`**.

## Karışım (§21, val/cv)

Seçim: `config/karisim_secim_lightgcn_dikkat.json` (β = 8, γ = 4, `sayi`), sha256
`58d6ac85d7ce7d69381796f5964128473684aaa8ab107a07342ec42762b61149`.
