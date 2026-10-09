## Kafa kafaya (150 test mesajı)
| sistem | grup | makro-F1 [%95 GA] | ayarlı eşikle | mikro-F1 | makro-AUROC | ECE | Brier | %80 kapsamda hata | sn/mesaj |
|---|---|---|---|---|---|---|---|---|---|
| TF-IDF + LR | Sistem 1 · eğitimli | 0.769 [0.68–0.87] | – | 0.851 | 0.984 | 0.014 | 0.027 | 0.22 | 0.003 |
| deprem-ml BERT (2023) | Sistem 1 · eğitimli | 0.889 [0.82–0.94] | – | 0.888 | 0.985 | 0.090 | 0.031 | 0.14 | 0.045 |
| BERTurk (bizim) | Sistem 1 · eğitimli | 0.892 [0.79–0.94] | 0.864 | 0.908 | 0.987 | 0.023 | 0.020 | 0.12 | 0.058 |
| Anahtar kelime kuralı | Kural · eğitimsiz | 0.674 [0.61–0.76] | – | 0.743 | 0.891 | 0.072 | 0.072 | 0.53 | 0.000 |
| Tipli model (eğitimsiz) | Sistem 1 · sıfır atış | 0.228 [0.19–0.28] | – | 0.241 | 0.610 | 0.416 | 0.421 | 0.95 | 1.486 |
| Tipli model (eğitimsiz) + kalibrasyon | Sistem 1 · sıfır atış | 0.036 [0.03–0.05] | – | 0.180 | – | 0.012 | 0.097 | 0.94 | 1.486 |
| Dil modeli (düşünmeden) | Sistem 2 · dil modeli | 0.620 [0.53–0.71] | – | 0.688 | 0.855 | 0.060 | 0.070 | 0.52 | 27.119 |
| Dil modeli (düşünmeden) + kalibrasyon | Sistem 2 · dil modeli | 0.279 [0.21–0.36] | – | 0.603 | – | 0.029 | 0.064 | 0.47 | 27.119 |
| Dil modeli (örnekli yönerge) | Sistem 2 · dil modeli | 0.690 [0.60–0.76] | – | 0.732 | 0.862 | 0.073 | 0.073 | 0.59 | 30.195 |
| Dil modeli (örnekli yönerge) + kalibrasyon | Sistem 2 · dil modeli | 0.581 [0.49–0.67] | – | 0.742 | – | 0.019 | 0.049 | 0.44 | 30.195 |
| Tipli model + insan etiketi | Sistem 1 · eğitimli | 0.729 [0.66–0.83] | 0.778 | 0.829 | 0.967 | 0.012 | 0.034 | 0.23 | 1.486 |
| TF-IDF, aynı mesajlar insan etiketiyle | Sistem 1 · eğitimli | 0.745 [0.66–0.86] | – | 0.837 | 0.979 | 0.018 | 0.031 | 0.25 | 0.003 |
| TF-IDF + dil modeli etiketi | Sistem 1 · eğitimli (0 insan etiketi) | 0.427 [0.31–0.51] | 0.600 | 0.611 | 0.905 | 0.042 | 0.062 | 0.61 | 0.003 |
| TF-IDF + dil modeli etiketi (dengeli) | Sistem 1 · eğitimli (0 insan etiketi) | 0.435 [0.38–0.51] | 0.489 | 0.535 | 0.879 | 0.200 | 0.126 | 0.68 | 0.003 |
| Tipli model + dil modeli etiketi | Sistem 1 · eğitimli (0 insan etiketi) | 0.127 [0.08–0.18] | 0.408 | 0.319 | 0.788 | 0.050 | 0.085 | 0.85 | 1.486 |

## Düşünme etkisi (40 test mesajı)
| sistem | grup | makro-F1 [%95 GA] | ayarlı eşikle | mikro-F1 | makro-AUROC | ECE | Brier | %80 kapsamda hata | sn/mesaj |
|---|---|---|---|---|---|---|---|---|---|
| TF-IDF + LR | Sistem 1 · eğitimli | 0.651 [0.52–0.81] | – | 0.829 | 0.973 | 0.026 | 0.033 | 0.25 | 0.003 |
| deprem-ml BERT (2023) | Sistem 1 · eğitimli | 0.904 [0.78–0.97] | – | 0.926 | 0.990 | 0.102 | 0.027 | 0.09 | 0.045 |
| BERTurk (bizim) | Sistem 1 · eğitimli | 0.880 [0.82–0.99] | 0.869 | 0.957 | 0.985 | 0.030 | 0.015 | 0.06 | 0.058 |
| Anahtar kelime kuralı | Kural · eğitimsiz | 0.684 [0.61–0.83] | – | 0.806 | 0.870 | 0.057 | 0.057 | 0.47 | 0.000 |
| Tipli model (eğitimsiz) | Sistem 1 · sıfır atış | 0.279 [0.23–0.37] | – | 0.256 | 0.602 | 0.423 | 0.426 | 0.97 | 1.486 |
| Tipli model (eğitimsiz) + kalibrasyon | Sistem 1 · sıfır atış | 0.013 [0.00–0.04] | – | 0.033 | – | 0.028 | 0.113 | 1.00 | 1.486 |
| Dil modeli (düşünmeden) | Sistem 2 · dil modeli | 0.611 [0.43–0.79] | – | 0.667 | 0.885 | 0.074 | 0.076 | 0.59 | 27.119 |
| Dil modeli (düşünmeden) + kalibrasyon | Sistem 2 · dil modeli | 0.286 [0.20–0.43] | – | 0.557 | – | 0.045 | 0.075 | 0.50 | 27.119 |
| Dil modeli (örnekli yönerge) | Sistem 2 · dil modeli | 0.709 [0.63–0.85] | – | 0.774 | 0.876 | 0.064 | 0.064 | 0.59 | 30.195 |
| Dil modeli (örnekli yönerge) + kalibrasyon | Sistem 2 · dil modeli | 0.669 [0.59–0.81] | – | 0.804 | – | 0.024 | 0.048 | 0.44 | 30.195 |
| Dil modeli (düşünerek) | Sistem 2 · dil modeli | 0.744 [0.65–0.89] | – | 0.813 | 0.882 | 0.043 | 0.045 | 0.34 | 102.288 |
| Dil modeli (düşünerek) + kalibrasyon | Sistem 2 · dil modeli | 0.502 [0.33–0.67] | – | 0.717 | – | 0.051 | 0.054 | 0.41 | 102.288 |
| Tipli model + insan etiketi | Sistem 1 · eğitimli | 0.685 [0.56–0.86] | 0.671 | 0.835 | 0.960 | 0.017 | 0.035 | 0.22 | 1.486 |
| TF-IDF, aynı mesajlar insan etiketiyle | Sistem 1 · eğitimli | 0.648 [0.51–0.82] | – | 0.828 | 0.983 | 0.031 | 0.035 | 0.25 | 0.003 |
| TF-IDF + dil modeli etiketi | Sistem 1 · eğitimli (0 insan etiketi) | 0.371 [0.25–0.55] | 0.606 | 0.557 | 0.949 | 0.064 | 0.067 | 0.59 | 0.003 |
| TF-IDF + dil modeli etiketi (dengeli) | Sistem 1 · eğitimli (0 insan etiketi) | 0.504 [0.41–0.65] | 0.480 | 0.541 | 0.925 | 0.209 | 0.130 | 0.69 | 0.003 |
| Tipli model + dil modeli etiketi | Sistem 1 · eğitimli (0 insan etiketi) | 0.073 [0.03–0.12] | 0.390 | 0.189 | 0.732 | 0.046 | 0.095 | 0.94 | 1.486 |

## Tüm test (2028 mesaj, sadece eğitimli modeller)
| sistem | makro-F1 | mikro-F1 | makro-AUROC | ECE |
|---|---|---|---|---|
| TF-IDF + LR | 0.754 | 0.854 | 0.979 | 0.010 |
| deprem-ml BERT (2023) | 0.859 | 0.900 | 0.987 | 0.093 |
| BERTurk (bizim) | 0.852 | 0.905 | 0.983 | 0.014 |
| Anahtar kelime kuralı | 0.676 | 0.736 | 0.884 | 0.071 |
| Tipli model + insan etiketi | 0.714 | 0.823 | 0.958 | 0.006 |
| TF-IDF, aynı mesajlar insan etiketiyle | 0.723 | 0.830 | 0.967 | 0.010 |
| TF-IDF + dil modeli etiketi | 0.359 | 0.629 | 0.887 | 0.038 |
| TF-IDF + dil modeli etiketi (dengeli) | 0.449 | 0.563 | 0.857 | 0.190 |
| Tipli model + dil modeli etiketi | 0.138 | 0.339 | 0.778 | 0.043 |
